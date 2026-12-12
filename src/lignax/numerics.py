"""Pure array-level float32 quantization arithmetic and dynamic range estimation."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from lignax import formats
from lignax.rounding import (
    _E8M0_DTYPE,
    _canonicalize_zero_f32,
    _check_real_floating,
    _hard_clip,
    _validate_rounding,
    round_to,
)
from lignax.spec import (
    AbsMax,
    BlockedViewSpec,
    Encoding,
    Fixed,
    Learned,
    MinMax,
    QSpec,
    compute_blocked_view,
    normalize_float_dtype_name,
    scale_to_blocked_view_shape,
)

if TYPE_CHECKING:
    from jax import Array
    from jax.typing import DTypeLike

_FP8_E4M3_SCALE_MIN = 2.0**-9
_FP8_E4M3_SCALE_MAX = 448.0
_FP8_E4M3_FORMAT = formats.get("fp8_e4m3fn")


def _check_scale_floating(scale: Array, *, allow_e8m0: bool, name: str) -> None:
    if not jnp.issubdtype(scale.dtype, jnp.floating):
        msg = f"{name} must have a floating dtype, got {scale.dtype}"
        raise TypeError(msg)
    if not allow_e8m0 and scale.dtype == _E8M0_DTYPE:
        msg = f"{name} cannot use float8_e8m0fnu unless encoding scale_dtype is 'float8_e8m0fnu'"
        raise ValueError(msg)


def _quantize_e8m0_scale(amax: Array, qmax: float) -> Array:
    """OCP MX v1.0 floor-exponent E8M0 scale extraction (0x00=2^-127, 0xFE=2^127, 0xFF=NaN).

    Evaluated purely on uint32 bits so x86 XLA CPU Denormals-Are-Zero (DAZ) cannot flush
    float32 subnormals, and +Inf clamps to 0xFE (2^127) rather than treating biased_exp=255 as +128.
    """
    qmax_exp = math.floor(math.log2(qmax))
    bits = jax.lax.bitcast_convert_type(amax.astype(jnp.float32), jnp.uint32)
    mag = bits & jnp.uint32(0x7FFFFFFF)
    biased_exp = ((mag >> jnp.uint32(23)) & jnp.uint32(0xFF)).astype(jnp.int32)
    mant = mag & jnp.uint32(0x007FFFFF)
    # For subnormal mant != 0: unbiased_exp = -149 + (31 - clz(mant)) = -118 - clz(mant),
    # so e8m0 biased (+127) before subtracting qmax_exp is 9 - clz(mant).
    sub_biased = jnp.int32(9) - jax.lax.clz(mant).astype(jnp.int32)
    eff_biased = jnp.where(biased_exp == jnp.int32(0), sub_biased, biased_exp)
    e8m0_code = jnp.clip(eff_biased - jnp.int32(qmax_exp), jnp.int32(0), jnp.int32(254))
    e8m0_code = jnp.where(mag == jnp.uint32(0), jnp.int32(0), e8m0_code)
    e8m0_code = jnp.where(mag == jnp.uint32(0x7F800000), jnp.int32(254), e8m0_code)
    e8m0_code = jnp.where(mag > jnp.uint32(0x7F800000), jnp.int32(255), e8m0_code)
    return jax.lax.bitcast_convert_type(e8m0_code.astype(jnp.uint8), jnp.float8_e8m0fnu)


@jax.custom_jvp
def _mul_primal_only(x: Array, factor: Array) -> Array:
    """Multiply primal by ``factor`` with unit tangent for ``pre_mul * post_mul == 1`` pairs."""
    return x * factor


@_mul_primal_only.defjvp
def _mul_primal_only_jvp(
    primals: tuple[Array, Array],
    tangents: tuple[Array, Array],
) -> tuple[Array, Array]:
    x, factor = primals
    dx, _df = tangents
    out = x * factor
    return out, jnp.broadcast_to(dx, out.shape)


def _decode_e8m0_scale_parts(scale_e8m0: Array) -> tuple[Array, Array, Array, Array]:
    """Decode float8_e8m0fnu scale without float32 subnormal DAZ/FTZ flushing at code 0x00 (2^-127).

    For code 0x00, factors 2^-127 = (2^-63) * (2^-64) (both normal float32); for codes 0x01..0xFF,
    s_hi = scale.astype(float32) with unit pre/post factors (0-ULP identical to direct float32 math).
    """
    u8 = jax.lax.bitcast_convert_type(scale_e8m0, jnp.uint8)
    is_min = u8 == jnp.uint8(0)
    s_hi = jnp.where(is_min, jnp.float32(2.0**-63), scale_e8m0.astype(jnp.float32))
    pre_mul = jnp.where(is_min, jnp.float32(2.0**64), jnp.float32(1.0))
    post_mul = jnp.where(is_min, jnp.float32(2.0**-64), jnp.float32(1.0))
    return is_min, s_hi, pre_mul, post_mul


def _quantize_e4m3_scale(raw_scale: Array) -> Array:
    """Nearest-even FP8 E4M3FN positive scale clamped to [2^-9, 448.0]."""
    raw = raw_scale.astype(jnp.float32)
    clamped = _hard_clip(
        raw, jnp.float32(_FP8_E4M3_SCALE_MIN), jnp.float32(_FP8_E4M3_SCALE_MAX)
    )
    snapped = _FP8_E4M3_FORMAT.quantize_elements(clamped, "nearest", None)
    return _FP8_E4M3_FORMAT.encode(snapped)


def _reduce_blocked_absmax(x_f32: Array, view: BlockedViewSpec) -> Array:
    x_view = x_f32.reshape(view.x_view_shape)
    amax = (
        jnp.max(jnp.abs(x_view), axis=view.view_reduce_axes, keepdims=True)
        if view.view_reduce_axes
        else jnp.abs(x_view)
    )
    return amax.reshape(view.scale_shape)


def _reduce_blocked_minmax(x_f32: Array, view: BlockedViewSpec) -> tuple[Array, Array]:
    x_view = x_f32.reshape(view.x_view_shape)
    if view.view_reduce_axes:
        r_min = jnp.minimum(
            jnp.min(x_view, axis=view.view_reduce_axes, keepdims=True),
            jnp.float32(0.0),
        )
        r_max = jnp.maximum(
            jnp.max(x_view, axis=view.view_reduce_axes, keepdims=True),
            jnp.float32(0.0),
        )
    else:
        r_min = jnp.minimum(x_view, jnp.float32(0.0))
        r_max = jnp.maximum(x_view, jnp.float32(0.0))
    return r_min.reshape(view.scale_shape), r_max.reshape(view.scale_shape)


def estimate_absmax(
    x_f32: Array,
    encoding: Encoding,
    eps: float,
) -> tuple[Array, Array | None, Array | None]:
    """Compute dynamic absmax scales (single-level or two-level NVFP4)."""
    inner = encoding.scales[0]
    inner_view = compute_blocked_view(inner.granularity, x_f32.shape)
    amax_b = _reduce_blocked_absmax(x_f32, inner_view)

    if len(encoding.scales) == 2:
        outer = encoding.scales[1]
        outer_view = compute_blocked_view(outer.granularity, x_f32.shape)
        # Inner Block/Block2D partitions x_f32 and outer is Tensor(), so max(amax_b) == max(|x_f32|).
        amax_g = jnp.max(amax_b, axis=outer_view.view_reduce_axes, keepdims=True)
        max_fmt = jnp.float32(encoding.format.qmax)
        max_scale_fmt = jnp.float32(_FP8_E4M3_SCALE_MAX)
        raw_global = amax_g / (max_fmt * max_scale_fmt)
        s_global = jnp.where(
            amax_g == jnp.float32(0.0),
            jnp.float32(1.0),
            jnp.maximum(raw_global, jnp.float32(eps)),
        )
        s_block = _quantize_e4m3_scale(amax_b / (max_fmt * s_global))
        return s_block, None, s_global

    if inner.scale_dtype == "float8_e8m0fnu":
        return _quantize_e8m0_scale(amax_b, encoding.format.qmax), None, None
    if inner.scale_dtype == "float8_e4m3fn":
        raw_s = amax_b / jnp.float32(encoding.format.qmax)
        return _quantize_e4m3_scale(raw_s), None, None

    raw_scale = amax_b / jnp.float32(encoding.format.qmax)
    scale = jnp.where(
        raw_scale == jnp.float32(0.0),
        jnp.float32(1.0),
        jnp.maximum(raw_scale, jnp.float32(eps)),
    )
    return scale, None, None


def estimate_minmax(
    x_f32: Array,
    encoding: Encoding,
    eps: float,
) -> tuple[Array, Array, None]:
    """Compute overflow-safe zero-inclusive asymmetric minmax (scale, zero_point)."""
    inner = encoding.scales[0]
    inner_view = compute_blocked_view(inner.granularity, x_f32.shape)
    r_min, r_max = _reduce_blocked_minmax(x_f32, inner_view)

    qmin = jnp.float32(encoding.format.qmin)
    qmax = jnp.float32(encoding.format.qmax)
    span = jnp.float32(encoding.format.qmax - encoding.format.qmin)
    raw_scale = r_max / span - r_min / span
    scale = jnp.where(
        raw_scale == jnp.float32(0.0),
        jnp.float32(1.0),
        jnp.maximum(raw_scale, jnp.float32(eps)),
    )
    zp_f32 = _canonicalize_zero_f32(
        jnp.clip(jnp.rint(qmin - r_min / scale), qmin, qmax)
    )
    zp = encoding.format.encode(zp_f32)
    return scale, zp, None


def _estimate_dynamic(
    x_f32: Array,
    spec: QSpec,
) -> tuple[Array, Array | None, Array | None]:
    if isinstance(spec.range, (Fixed, Learned)):
        msg = f"scale must be explicitly supplied when spec.range is {type(spec.range).__name__}"
        raise ValueError(msg)
    if isinstance(spec.range, AbsMax):
        scale, zp, gs = estimate_absmax(x_f32, spec.encoding, spec.eps)
    elif isinstance(spec.range, MinMax):
        scale, zp, gs = estimate_minmax(x_f32, spec.encoding, spec.eps)
    else:
        scale, zp, gs = spec.range.estimate(x_f32, spec.encoding, spec.eps)
    _validate_external_scales(spec.encoding, zp, gs)
    return scale, zp, gs


def _validate_external_scales(
    encoding: Encoding,
    zero_point: Array | None,
    global_scale: Array | None,
) -> None:
    if encoding.scales[0].symmetric:
        if zero_point is not None:
            msg = "zero_point must be None for symmetric encoding"
            raise ValueError(msg)
    elif zero_point is None:
        msg = "zero_point is required for asymmetric encoding"
        raise ValueError(msg)

    if len(encoding.scales) == 2:
        if global_scale is None:
            msg = "global_scale is required for two-level encoding"
            raise ValueError(msg)
    elif global_scale is not None:
        msg = "global_scale must be None for single-level encoding (only valid for two-level encodings)"
        raise ValueError(msg)


def _validate_encoding_views(
    encoding: Encoding, shape: tuple[int, ...]
) -> BlockedViewSpec:
    inner_view = compute_blocked_view(encoding.scales[0].granularity, shape)
    if len(encoding.scales) == 2:
        compute_blocked_view(encoding.scales[1].granularity, shape)
    return inner_view


def _reshape_params_for_view(
    encoding: Encoding,
    x_shape: tuple[int, ...],
    x_view_shape: tuple[int, ...],
    scale: Array,
    zero_point: Array | None,
    global_scale: Array | None,
    *,
    validate_dtypes: bool = True,
) -> tuple[tuple[int, ...], Array | None, Array | None, Array | None]:
    if validate_dtypes:
        allow_e8m0 = encoding.scales[0].scale_dtype == "float8_e8m0fnu"
        _check_scale_floating(scale, allow_e8m0=allow_e8m0, name="scale")
    gran = encoding.scales[0].granularity
    s_view_shape = scale_to_blocked_view_shape(gran, scale.shape)
    if jnp.broadcast_shapes(x_view_shape, s_view_shape) != x_view_shape:
        msg = f"scale shape {scale.shape} is not broadcast-compatible into target shape {x_shape}"
        raise ValueError(msg)
    scale_view: Array | None = (
        None
        if scale.dtype == _E8M0_DTYPE
        else scale.astype(jnp.float32).reshape(s_view_shape)
    )

    zp_view: Array | None = None
    if zero_point is not None:
        zp_view_shape = scale_to_blocked_view_shape(gran, zero_point.shape)
        if jnp.broadcast_shapes(x_view_shape, zp_view_shape) != x_view_shape:
            msg = f"zero_point shape {zero_point.shape} is not broadcast-compatible into target shape {x_shape}"
            raise ValueError(msg)
        zp_view = zero_point.astype(jnp.float32).reshape(zp_view_shape)

    gs_view: Array | None = None
    if global_scale is not None:
        if validate_dtypes:
            _check_scale_floating(global_scale, allow_e8m0=False, name="global_scale")
        if jnp.broadcast_shapes(x_shape, global_scale.shape) != x_shape:
            msg = f"global_scale shape {global_scale.shape} is not broadcast-compatible into target shape {x_shape}"
            raise ValueError(msg)
        gs_f32 = global_scale.astype(jnp.float32)
        if gs_f32.ndim < len(x_shape):
            gs_f32 = gs_f32.reshape(
                (*((1,) * (len(x_shape) - gs_f32.ndim)), *gs_f32.shape)
            )
        gs_view_shape = scale_to_blocked_view_shape(gran, gs_f32.shape)
        gs_view = gs_f32.reshape(gs_view_shape)

    return s_view_shape, scale_view, zp_view, gs_view


def _fake_quant_view(
    x_view: Array,
    scale: Array,
    s_view_shape: tuple[int, ...],
    scale_view: Array | None,
    zp_view: Array | None,
    gs_view: Array | None,
    *,
    spec: QSpec,
    key: Array | None,
    out_dtype_name: str,
) -> Array:
    if scale.dtype == _E8M0_DTYPE:
        _is_min, s_hi, pre_mul, post_mul = _decode_e8m0_scale_parts(scale)
        x_hat_f32 = _mul_primal_only(
            spec.estimator(
                _mul_primal_only(x_view, pre_mul.reshape(s_view_shape)),
                s_hi.reshape(s_view_shape),
                None,
                spec.encoding.format,
                spec.rounding,
                key,
                jnp.float32,
            ),
            post_mul.reshape(s_view_shape),
        )
        return x_hat_f32.astype(jnp.dtype(out_dtype_name))
    assert scale_view is not None
    return spec.estimator(
        x_view,
        scale_view,
        zp_view,
        spec.encoding.format,
        spec.rounding,
        key,
        jnp.dtype(out_dtype_name),
        global_scale=gs_view,
    )


def _dequantize_view(
    q_view: Array,
    scale: Array,
    s_view_shape: tuple[int, ...],
    scale_view: Array | None,
    zp_view: Array | None,
    gs_view: Array | None,
    *,
    out_dtype_name: str,
) -> Array:
    if scale.dtype == _E8M0_DTYPE:
        _is_min, s_hi, _pre_mul, post_mul = _decode_e8m0_scale_parts(scale)
        out_f32 = (q_view * s_hi.reshape(s_view_shape)) * post_mul.reshape(s_view_shape)
        return out_f32.astype(jnp.dtype(out_dtype_name))
    assert scale_view is not None
    delta = q_view if zp_view is None else (q_view - zp_view)
    out_f32 = (
        (delta * scale_view) if gs_view is None else (delta * scale_view) * gs_view
    )
    return out_f32.astype(jnp.dtype(out_dtype_name))


def representable_range(
    encoding: Encoding,
    scale: Array,
    zero_point: Array | None = None,
    *,
    global_scale: Array | None = None,
) -> tuple[Array, Array]:
    """Return float32 representable bounds ``(lo, hi)`` for ``encoding`` and its scale leaves."""
    _validate_external_scales(encoding, zero_point, global_scale)
    allow_e8m0 = encoding.scales[0].scale_dtype == "float8_e8m0fnu"
    _check_scale_floating(scale, allow_e8m0=allow_e8m0, name="scale")
    if global_scale is not None:
        _check_scale_floating(global_scale, allow_e8m0=False, name="global_scale")

    qmin = jnp.float32(encoding.format.qmin)
    qmax = jnp.float32(encoding.format.qmax)
    if scale.dtype == _E8M0_DTYPE:
        _is_min, s_hi, _pre_mul, post_mul = _decode_e8m0_scale_parts(scale)
        return (qmin * s_hi) * post_mul, (qmax * s_hi) * post_mul

    eff_scale = (
        scale.astype(jnp.float32)
        if global_scale is None
        else scale.astype(jnp.float32) * global_scale.astype(jnp.float32)
    )
    if zero_point is None:
        return qmin * eff_scale, qmax * eff_scale
    zp_f32 = zero_point.astype(jnp.float32)
    return (qmin - zp_f32) * eff_scale, (qmax - zp_f32) * eff_scale


def fake_quant(
    x: Array,
    spec: QSpec,
    *,
    scale: Array | None = None,
    zero_point: Array | None = None,
    global_scale: Array | None = None,
    key: Array | None = None,
    out_dtype: DTypeLike | None = None,
) -> Array:
    """Differentiable float32 fake quantization with optional external scale parameters."""
    _check_real_floating(x, name="x")
    _validate_rounding(spec.rounding, key)
    out_dtype_name = normalize_float_dtype_name(
        x.dtype if out_dtype is None else out_dtype
    )
    encoding = spec.encoding
    inner_view = _validate_encoding_views(encoding, x.shape)

    x_f32 = x.astype(jnp.float32)
    if scale is None:
        if zero_point is not None or global_scale is not None:
            msg = "zero_point and global_scale require scale to also be provided"
            raise ValueError(msg)
        scale, zero_point, global_scale = _estimate_dynamic(x_f32, spec)
        scale = jax.lax.stop_gradient(scale)
        if zero_point is not None:
            zero_point = jax.lax.stop_gradient(zero_point)
        if global_scale is not None:
            global_scale = jax.lax.stop_gradient(global_scale)
    else:
        _validate_external_scales(encoding, zero_point, global_scale)

    x_view = x_f32.reshape(inner_view.x_view_shape)
    s_view_shape, scale_view, zp_view, gs_view = _reshape_params_for_view(
        encoding,
        x.shape,
        inner_view.x_view_shape,
        scale,
        zero_point,
        global_scale,
    )
    return _fake_quant_view(
        x_view,
        scale,
        s_view_shape,
        scale_view,
        zp_view,
        gs_view,
        spec=spec,
        key=key,
        out_dtype_name=out_dtype_name,
    ).reshape(x.shape)


def quantize_raw(
    x: Array,
    spec: QSpec,
    *,
    scale: Array | None = None,
    zero_point: Array | None = None,
    global_scale: Array | None = None,
    key: Array | None = None,
) -> tuple[Array, Array, Array | None, Array | None]:
    """Quantize floating ``x`` into ``(codes, scale, zero_point, global_scale)``."""
    _check_real_floating(x, name="x")
    _validate_rounding(spec.rounding, key)
    encoding = spec.encoding
    inner = encoding.scales[0]
    inner_view = _validate_encoding_views(encoding, x.shape)

    x_f32 = x.astype(jnp.float32)
    validate_dtypes = True
    if scale is None:
        if zero_point is not None or global_scale is not None:
            msg = "zero_point and global_scale require scale to also be provided"
            raise ValueError(msg)
        scale, zero_point, global_scale = _estimate_dynamic(x_f32, spec)
    else:
        _validate_external_scales(encoding, zero_point, global_scale)
        _check_scale_floating(
            scale, allow_e8m0=(inner.scale_dtype == "float8_e8m0fnu"), name="scale"
        )
        if inner.scale_dtype == "float32":
            scale = scale.astype(jnp.float32)
        elif scale.dtype != jnp.dtype(inner.scale_dtype):
            msg = f"External scale dtype {scale.dtype} must match encoding scale_dtype {inner.scale_dtype!r}"
            raise ValueError(msg)
        if global_scale is not None:
            _check_scale_floating(global_scale, allow_e8m0=False, name="global_scale")
            global_scale = global_scale.astype(jnp.float32)
        validate_dtypes = False

    x_view = x_f32.reshape(inner_view.x_view_shape)
    s_view_shape, scale_view, zp_view, gs_view = _reshape_params_for_view(
        encoding,
        x.shape,
        inner_view.x_view_shape,
        scale,
        zero_point,
        global_scale,
        validate_dtypes=validate_dtypes,
    )

    fmt = encoding.format
    if scale.dtype == _E8M0_DTYPE:
        _is_min, s_hi, pre_mul, _post_mul = _decode_e8m0_scale_parts(scale)
        v = (x_view * pre_mul.reshape(s_view_shape)) / s_hi.reshape(s_view_shape)
    else:
        assert scale_view is not None
        eff_scale = scale_view if gs_view is None else scale_view * gs_view
        v = x_view / eff_scale

    if isinstance(fmt, formats.CodebookFormat):
        codes = fmt._encode_scaled(v, spec.rounding, key)
        return codes.reshape(x.shape), scale, None, global_scale

    if zp_view is None:
        q_f32 = fmt.quantize_elements(v, spec.rounding, key)
        if not fmt.is_floating:
            q_f32 = _canonicalize_zero_f32(q_f32)
    else:
        q_f32 = round_to(v, spec.rounding, key=key) + zp_view
        q_f32 = _canonicalize_zero_f32(
            _hard_clip(q_f32, jnp.float32(fmt.qmin), jnp.float32(fmt.qmax))
        )

    codes = fmt.encode(q_f32.reshape(x.shape))
    zp_out: Array | None = None
    if zero_point is not None:
        native_dt = jnp.dtype(fmt.native_dtype)
        zp_out = (
            zero_point
            if zero_point.dtype == native_dt
            else fmt.encode(zero_point.astype(jnp.float32))
        )
    return codes, scale, zp_out, global_scale


def dequantize(
    codes: Array,
    scale: Array,
    zero_point: Array | None = None,
    *,
    encoding: Encoding,
    out_dtype: DTypeLike,
    global_scale: Array | None = None,
) -> Array:
    """Decode ``codes`` to float32, subtract optional ``zero_point``, multiply by scale(s), and cast."""
    out_dtype_name = normalize_float_dtype_name(out_dtype)
    expected_code_dt = jnp.dtype(encoding.format.native_dtype)
    if codes.dtype != expected_code_dt:
        msg = f"codes.dtype ({codes.dtype}) does not match encoding native_dtype ({expected_code_dt})"
        raise TypeError(msg)
    _validate_external_scales(encoding, zero_point, global_scale)
    inner_view = _validate_encoding_views(encoding, codes.shape)

    q_f32 = encoding.format.decode(codes)
    q_view = q_f32.reshape(inner_view.x_view_shape)
    s_view_shape, scale_view, zp_view, gs_view = _reshape_params_for_view(
        encoding,
        codes.shape,
        inner_view.x_view_shape,
        scale,
        zero_point,
        global_scale,
    )
    return _dequantize_view(
        q_view,
        scale,
        s_view_shape,
        scale_view,
        zp_view,
        gs_view,
        out_dtype_name=out_dtype_name,
    ).reshape(codes.shape)


__all__ = [
    "dequantize",
    "estimate_absmax",
    "estimate_minmax",
    "fake_quant",
    "quantize_raw",
    "representable_range",
]
