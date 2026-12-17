"""Pure array-level float32 quantization arithmetic and dynamic range estimation."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

import jax
import jax.numpy as jnp
import numpy as np

from lignax import formats
from lignax.rounding import (
    _E8M0_DTYPE,
    _canonicalize_zero_f32,
    _check_real_floating,
    _finite_grid_overflow,
    _grid_divide,
    _hard_clip,
    _scale_input,
    _ste_decoupled,
    _validate_rounding,
    round_to,
)
from lignax.spec import (
    _VALID_E8M0_ROUNDING,
    AbsMax,
    BlockedViewSpec,
    Encoding,
    Fixed,
    Granularity,
    Learned,
    MinMax,
    QSpec,
    _require_pos_finite_float,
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


def _peak_scale(peak: Array, limit: float) -> Array:
    """Round the scale once, including at a representable halfway input."""
    peak = jnp.where(jnp.isfinite(peak), peak, jnp.float32(jnp.nan))
    if limit == 1.0:
        return peak
    # XLA can multiply by a rounded FP32 reciprocal. For example, 2.84375
    # divided by 448 then lands one ULP above its exact value. Widen only
    # the reduced peaks, leaving the full tensor and stored scales in FP32.
    with jax.enable_x64(True):
        return (peak.astype(jnp.float64) / limit).astype(jnp.float32)


def _check_scale_floating(scale: Array, *, allow_e8m0: bool, name: str) -> None:
    if not jnp.issubdtype(scale.dtype, jnp.floating):
        msg = f"{name} must have a floating dtype, got {scale.dtype}"
        raise TypeError(msg)
    if not allow_e8m0 and scale.dtype == _E8M0_DTYPE:
        msg = f"{name} cannot use float8_e8m0fnu unless encoding scale_dtype is 'float8_e8m0fnu'"
        raise ValueError(msg)


def _validate_e8m0_rounding(e8m0_rounding: str, encoding: Encoding) -> None:
    if type(e8m0_rounding) is not str or e8m0_rounding not in _VALID_E8M0_ROUNDING:
        msg = (
            f"Invalid e8m0_rounding {e8m0_rounding!r}; "
            f"expected one of {sorted(_VALID_E8M0_ROUNDING)}"
        )
        raise ValueError(msg)
    if e8m0_rounding == "ceil" and encoding.scales[0].scale_dtype != "float8_e8m0fnu":
        msg = (
            "e8m0_rounding='ceil' requires encoding scale_dtype='float8_e8m0fnu', "
            f"got {encoding.scales[0].scale_dtype!r}"
        )
        raise ValueError(msg)


def _quantize_e8m0_scale_with_clamp(
    amax: Array,
    qmax: float,
    *,
    rounding: Literal["floor", "ceil"] = "floor",
) -> tuple[Array, Array]:
    """DAZ/FTZ-immune pure-uint32 E8M0 scale extraction with [2^-127, 2^127] clamping flag."""
    if type(rounding) is not str or rounding not in _VALID_E8M0_ROUNDING:
        msg = (
            f"Invalid E8M0 rounding {rounding!r}; "
            f"expected one of {sorted(_VALID_E8M0_ROUNDING)}"
        )
        raise ValueError(msg)
    bits = jax.lax.bitcast_convert_type(amax.astype(jnp.float32), jnp.uint32)
    mag = bits & jnp.uint32(0x7FFFFFFF)
    biased_exp = ((mag >> jnp.uint32(23)) & jnp.uint32(0xFF)).astype(jnp.int32)
    mant = mag & jnp.uint32(0x007FFFFF)
    clz_mant = jax.lax.clz(mant)
    # For subnormal mant != 0: unbiased_exp = -149 + (31 - clz(mant)) = -118 - clz(mant),
    # so e8m0 biased (+127) before subtracting qmax_exp is 9 - clz(mant).
    sub_biased = jnp.int32(9) - clz_mant.astype(jnp.int32)
    eff_biased = jnp.where(biased_exp == jnp.int32(0), sub_biased, biased_exp)
    if rounding == "floor":
        qmax_exp = math.floor(math.log2(qmax))
        unclamped_code = eff_biased - jnp.int32(qmax_exp)
    else:
        qmax_bits = int(np.float32(qmax).view(np.uint32))
        qmax_exp = ((qmax_bits >> 23) & 0xFF) - 127
        qmax_mant = qmax_bits & 0x007FFFFF
        sub_shift = jnp.where(
            mant == jnp.uint32(0), jnp.uint32(0), clz_mant - jnp.uint32(8)
        )
        sub_norm_mant = (mant << sub_shift) & jnp.uint32(0x007FFFFF)
        norm_mant = jnp.where(biased_exp == jnp.int32(0), sub_norm_mant, mant)
        ceil_bump = (norm_mant > jnp.uint32(qmax_mant)).astype(jnp.int32)
        unclamped_code = eff_biased - jnp.int32(qmax_exp) + ceil_bump
    is_zero = mag == jnp.uint32(0)
    # OCP MX §6.3 assigns the NaN scale to a whole block with any
    # infinity or NaN, including when private FP8 values saturate.
    invalid = biased_exp == 255
    clamped = (~is_zero) & (~invalid) & ((unclamped_code < 0) | (unclamped_code > 254))
    e8m0_code = jnp.clip(unclamped_code, 0, 254)
    e8m0_code = jnp.where(is_zero, 0, jnp.where(invalid, 255, e8m0_code))
    return (
        jax.lax.bitcast_convert_type(e8m0_code.astype(jnp.uint8), jnp.float8_e8m0fnu),
        clamped,
    )


def _quantize_e8m0_scale(
    amax: Array,
    qmax: float,
    *,
    rounding: Literal["floor", "ceil"] = "floor",
) -> Array:
    """Bitwise E8M0 scale extraction (0x00=2^-127, 0xFE=2^127, 0xFF=NaN).

    Evaluated purely on uint32 bits so x86 XLA CPU Denormals-Are-Zero (DAZ) cannot flush
    float32 subnormals. Nonfinite peaks select the NaN scale (0xFF).
    """
    return _quantize_e8m0_scale_with_clamp(amax, qmax, rounding=rounding)[0]


def _decode_e8m0_scale_parts(scale_e8m0: Array) -> tuple[Array, Array, Array, Array]:
    """Decode float8_e8m0fnu scale without float32 subnormal DAZ/FTZ flushing at code 0x00 (2^-127).

    For code 0x00, factors 2^-127 = (2^-63) * (2^-64) (both normal float32); for codes 0x01..0xFF,
    s_hi = scale.astype(float32) with unit pre/post factors (0-ULP identical to direct float32 math).
    """
    u8 = jax.lax.bitcast_convert_type(scale_e8m0, jnp.uint8)
    is_min = u8 == jnp.uint8(0)
    return is_min, *_e8m0_scale_factors(scale_e8m0.astype(jnp.float32), is_min)


def _e8m0_scale_factors(scale_f32: Array, is_min: Array) -> tuple[Array, Array, Array]:
    """Split the smallest E8M0 scale into two normal FP32 factors."""
    s_hi = jnp.where(is_min, jnp.float32(2.0**-63), scale_f32)
    pre_mul = jnp.where(is_min, jnp.float32(2.0**64), jnp.float32(1.0))
    post_mul = jnp.where(is_min, jnp.float32(2.0**-64), jnp.float32(1.0))
    return s_hi, pre_mul, post_mul


def _quantize_e4m3_scale(raw_scale: Array, *, native_float_rtn: bool = False) -> Array:
    """Nearest-even FP8 E4M3FN positive scale clamped to [2^-9, 448.0]."""
    raw = raw_scale.astype(jnp.float32)
    clamped = _hard_clip(
        raw, jnp.float32(_FP8_E4M3_SCALE_MIN), jnp.float32(_FP8_E4M3_SCALE_MAX)
    )
    if native_float_rtn:
        return _FP8_E4M3_FORMAT.encode(clamped)
    snapped = _FP8_E4M3_FORMAT.quantize_elements(clamped, "nearest", None)
    return _FP8_E4M3_FORMAT.encode(snapped)


def _abs_for_amax(x: Array) -> Array:
    """Map all nonfinite observations to the same invalid peak."""
    # XLA CPU and ONNX Runtime can drop an isolated NaN in a vectorized
    # max. Infinity survives both block and tensor reductions. Scale
    # extraction converts any nonfinite peak to a NaN scale.
    return jnp.where(jnp.isfinite(x), jnp.abs(x), jnp.asarray(jnp.inf, x.dtype))


def _reduce_blocked_absmax(x_f32: Array, view: BlockedViewSpec) -> Array:
    amax = _abs_for_amax(x_f32.reshape(view.x_view_shape))
    if view.view_reduce_axes:
        amax = jnp.max(amax, axis=view.view_reduce_axes, keepdims=True)
    return amax.reshape(view.scale_shape)


def _reduce_blocked_minmax(x_f32: Array, view: BlockedViewSpec) -> tuple[Array, Array]:
    x_view = x_f32.reshape(view.x_view_shape)
    x_view = jnp.where(jnp.isnan(x_view), jnp.float32(jnp.inf), x_view)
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


def _two_level_grid(
    block_peak: Array, tensor_peak: Array, qmax: float, eps: float, zero_scale: float
) -> tuple[Array, Array, Array]:
    """Return unencoded block scales, the tensor scale and its value before flooring."""
    raw_global = _peak_scale(tensor_peak, qmax * _FP8_E4M3_SCALE_MAX)
    s_global = jnp.where(
        tensor_peak == 0,
        jnp.float32(zero_scale),
        jnp.maximum(raw_global, jnp.float32(eps)),
    )
    # Round the FP32 denominator before division. Its reciprocal can move
    # a block peak across an E4M3 midpoint even when the peak is exact.
    raw_inner = _grid_divide(block_peak, jnp.float32(qmax) * s_global)
    return raw_inner, s_global, raw_global


def _absmax_grid(
    x_f32: Array, encoding: Encoding, eps: float
) -> tuple[Array, Array | None]:
    """Estimate unencoded scales. E8M0 needs the peak before any division."""
    inner = encoding.scales[0]
    inner_view = compute_blocked_view(inner.granularity, x_f32.shape)
    amax_b = _reduce_blocked_absmax(x_f32, inner_view)

    if len(encoding.scales) == 2:
        # The outer Tensor scale reduces across all block peaks.
        inner_scale, s_global, _ = _two_level_grid(
            amax_b, jnp.max(amax_b, keepdims=True), encoding.format.qmax, eps, 1.0
        )
        return inner_scale, s_global

    if inner.scale_dtype == "float8_e8m0fnu":
        return amax_b, None

    raw_scale = _peak_scale(amax_b, encoding.format.qmax)
    if inner.scale_dtype == "float8_e4m3fn":
        return raw_scale, None
    scale = jnp.where(
        amax_b == jnp.float32(0.0),
        jnp.float32(1.0),
        jnp.maximum(raw_scale, jnp.float32(eps)),
    )
    return scale, None


def _estimate_absmax(
    x_f32: Array,
    encoding: Encoding,
    eps: float,
    *,
    e8m0_rounding: Literal["floor", "ceil"] = "floor",
    native_float_rtn: bool = False,
) -> tuple[Array, Array | None, Array | None]:
    _validate_e8m0_rounding(e8m0_rounding, encoding)
    scale, global_scale = _absmax_grid(x_f32, encoding, eps)
    scale_dtype = encoding.scales[0].scale_dtype
    if scale_dtype == "float8_e8m0fnu":
        scale = _quantize_e8m0_scale(
            scale, encoding.format.qmax, rounding=e8m0_rounding
        )
    elif scale_dtype == "float8_e4m3fn":
        scale = _quantize_e4m3_scale(scale, native_float_rtn=native_float_rtn)
    return scale, None, global_scale


def estimate_absmax(
    x_f32: Array,
    encoding: Encoding,
    eps: float,
    *,
    e8m0_rounding: Literal["floor", "ceil"] = "floor",
) -> tuple[Array, Array | None, Array | None]:
    """Compute dynamic absmax scales (single-level or two-level NVFP4)."""
    return _estimate_absmax(
        x_f32, encoding, eps, e8m0_rounding=e8m0_rounding, native_float_rtn=False
    )


def _affine_params(
    low: Array, high: Array, fmt: formats.Format, eps: float, zero_scale: float
) -> tuple[Array, Array, Array]:
    """Share the zero-inclusive affine grid across dynamic and calibrated ranges."""
    span = fmt.qmax - fmt.qmin
    raw = _peak_scale(high, span) - _peak_scale(low, span)
    scale = jnp.where(
        low == high, jnp.float32(zero_scale), jnp.maximum(raw, jnp.float32(eps))
    )
    zp = jnp.clip(
        jnp.rint(jnp.float32(fmt.qmin) - _grid_divide(low, scale)),
        jnp.float32(fmt.qmin),
        jnp.float32(fmt.qmax),
    )
    return scale, zp, raw


def _minmax_grid(x_f32: Array, encoding: Encoding, eps: float) -> tuple[Array, Array]:
    """Estimate affine parameters before encoding the zero point."""
    view = compute_blocked_view(encoding.scales[0].granularity, x_f32.shape)
    r_min, r_max = _reduce_blocked_minmax(x_f32, view)
    scale, zp, _ = _affine_params(r_min, r_max, encoding.format, eps, 1.0)
    return scale, _canonicalize_zero_f32(zp)


def estimate_minmax(
    x_f32: Array,
    encoding: Encoding,
    eps: float,
) -> tuple[Array, Array, None]:
    """Compute overflow-safe zero-inclusive asymmetric minmax (scale, zero_point)."""
    scale, zp = _minmax_grid(x_f32, encoding, eps)
    return scale, encoding.format.encode(zp), None


def scales_from_range(
    r_min: Array,
    r_max: Array,
    encoding: Encoding,
    *,
    eps: float = 1e-7,
    zero_fallback_scale: float | None = None,
    centered_zero_point: bool = False,
    global_amax: Array | None = None,
    e8m0_rounding: Literal["floor", "ceil"] = "floor",
) -> tuple[Array, Array | None, Array | None, Array, Array]:
    """Derive ``(scale, zero_point, global_scale, eps_clamped, scale_clamped)`` from range bounds."""
    if not isinstance(encoding, Encoding):
        msg = f"encoding must be an Encoding, got {type(encoding).__name__}"
        raise ValueError(msg)
    _validate_e8m0_rounding(e8m0_rounding, encoding)
    _check_real_floating(r_min, name="r_min")
    _check_real_floating(r_max, name="r_max")
    if tuple(r_min.shape) != tuple(r_max.shape):
        msg = f"r_min shape {tuple(r_min.shape)} must match r_max shape {tuple(r_max.shape)}"
        raise ValueError(msg)
    eps_f = _require_pos_finite_float(eps, "eps")

    if zero_fallback_scale is None:
        sub_raw = 1.0
    else:
        if (
            isinstance(zero_fallback_scale, bool)
            or not isinstance(zero_fallback_scale, (int, float))
            or not 0.0 <= zero_fallback_scale <= float(np.finfo(np.float32).max)
        ):
            msg = f"zero_fallback_scale must be a non-negative finite float or None, got {zero_fallback_scale!r}"
            raise ValueError(msg)
        sub_raw = float(zero_fallback_scale)

    if type(centered_zero_point) is not bool:
        msg = f"centered_zero_point must be a bool, got {centered_zero_point!r}"
        raise ValueError(msg)

    if global_amax is not None and len(encoding.scales) != 2:
        msg = "global_amax is only valid for two-level encodings"
        raise ValueError(msg)

    r_min_f32 = jnp.asarray(r_min, dtype=jnp.float32)
    r_max_f32 = jnp.asarray(r_max, dtype=jnp.float32)
    scale_shape = tuple(r_min_f32.shape)
    fmt = encoding.format
    inner = encoding.scales[0]

    sub_eps = sub_raw < eps_f
    sub_floored = max(sub_raw, eps_f)

    if len(encoding.scales) == 2:
        amax_b = jnp.maximum(jnp.abs(r_min_f32), jnp.abs(r_max_f32))
        if global_amax is None:
            amax_g = jnp.max(amax_b, keepdims=True)
        else:
            _check_real_floating(global_amax, name="global_amax")
            if (
                jnp.broadcast_shapes(scale_shape, tuple(global_amax.shape))
                != scale_shape
            ):
                msg = (
                    f"global_amax shape {tuple(global_amax.shape)} is not broadcast-compatible "
                    f"with range shape {scale_shape}"
                )
                raise ValueError(msg)
            amax_g = jnp.abs(jnp.asarray(global_amax, dtype=jnp.float32))
            if amax_g.ndim < len(scale_shape):
                amax_g = amax_g.reshape(
                    (*((1,) * (len(scale_shape) - amax_g.ndim)), *amax_g.shape)
                )

        raw_inner, s_global, raw_global = _two_level_grid(
            amax_b, amax_g, fmt.qmax, eps_f, sub_floored
        )
        outer_eps = jnp.where(
            amax_g == 0, jnp.bool_(sub_eps), raw_global < jnp.float32(eps_f)
        )

        is_zero_b = amax_b == jnp.float32(0.0)
        eff_inner = jnp.where(is_zero_b, jnp.float32(sub_floored), raw_inner)
        s_block = _quantize_e4m3_scale(eff_inner)
        eps_clamped = jnp.broadcast_to(outer_eps, scale_shape) | jnp.where(
            is_zero_b, jnp.bool_(sub_eps), jnp.bool_(False)
        )
        scale_clamped = (eff_inner < jnp.float32(_FP8_E4M3_SCALE_MIN)) | (
            eff_inner > jnp.float32(_FP8_E4M3_SCALE_MAX)
        )
        return s_block, None, s_global, eps_clamped, scale_clamped

    if inner.symmetric:
        amax = jnp.maximum(jnp.abs(r_min_f32), jnp.abs(r_max_f32))
        is_zero = amax == jnp.float32(0.0)

        if inner.scale_dtype == "float8_e8m0fnu":
            m_64, e_64 = math.frexp(sub_floored)
            if e8m0_rounding == "ceil":
                sub_unclamped_code = ((e_64 - 1) if m_64 == 0.5 else e_64) + 127
            else:
                sub_unclamped_code = (e_64 - 1) + 127
            sub_sc_clamped = (sub_unclamped_code < 0) or (sub_unclamped_code > 254)
            sub_code = min(max(sub_unclamped_code, 0), 254)
            sub_e8m0 = jax.lax.bitcast_convert_type(
                jnp.uint8(sub_code), jnp.float8_e8m0fnu
            )
            s_nz, clamped_nz = _quantize_e8m0_scale_with_clamp(
                amax, fmt.qmax, rounding=e8m0_rounding
            )
            scale = jnp.where(is_zero, sub_e8m0, s_nz)
            eps_clamped = jnp.where(is_zero, jnp.bool_(sub_eps), jnp.bool_(False))
            scale_clamped = jnp.where(is_zero, jnp.bool_(sub_sc_clamped), clamped_nz)
            return scale, None, None, eps_clamped, scale_clamped

        if inner.scale_dtype == "float8_e4m3fn":
            raw_s = _peak_scale(amax, fmt.qmax)
            eff_raw = jnp.where(is_zero, jnp.float32(sub_floored), raw_s)
            scale = _quantize_e4m3_scale(eff_raw)
            eps_clamped = jnp.where(is_zero, jnp.bool_(sub_eps), jnp.bool_(False))
            scale_clamped = (eff_raw < jnp.float32(_FP8_E4M3_SCALE_MIN)) | (
                eff_raw > jnp.float32(_FP8_E4M3_SCALE_MAX)
            )
            return scale, None, None, eps_clamped, scale_clamped

        raw_s = _peak_scale(amax, fmt.qmax)
        scale = jnp.where(
            is_zero, jnp.float32(sub_floored), jnp.maximum(raw_s, jnp.float32(eps_f))
        )
        eps_clamped = jnp.where(is_zero, jnp.bool_(sub_eps), raw_s < jnp.float32(eps_f))
        scale_clamped = jnp.zeros(scale_shape, dtype=jnp.bool_)
        return scale, None, None, eps_clamped, scale_clamped

    r_min_z = jnp.minimum(r_min_f32, jnp.float32(0.0))
    r_max_z = jnp.maximum(r_max_f32, jnp.float32(0.0))
    scale, zp_normal, raw_s = _affine_params(r_min_z, r_max_z, fmt, eps_f, sub_floored)
    is_zero = r_min_z == r_max_z
    eps_clamped = jnp.where(is_zero, jnp.bool_(sub_eps), raw_s < jnp.float32(eps_f))
    scale_clamped = jnp.zeros(scale_shape, dtype=jnp.bool_)

    if centered_zero_point:
        is_signed = isinstance(fmt, formats.IntFormat) and fmt.signed
        centered_val = 0.0 if is_signed else float(round((fmt.qmin + fmt.qmax) / 2.0))
        zp_f32 = _canonicalize_zero_f32(
            jnp.where(is_zero, jnp.float32(centered_val), zp_normal)
        )
    else:
        zp_f32 = _canonicalize_zero_f32(zp_normal)
    zp = fmt.encode(zp_f32)
    return scale, zp, None, eps_clamped, scale_clamped


def _estimate_dynamic(
    x_f32: Array,
    spec: QSpec,
    *,
    native_float_rtn: bool = False,
) -> tuple[Array, Array | None, Array | None]:
    if isinstance(spec.range, (Fixed, Learned)):
        msg = f"scale must be explicitly supplied when spec.range is {type(spec.range).__name__}"
        raise ValueError(msg)
    if isinstance(spec.range, AbsMax):
        scale, zp, gs = _estimate_absmax(
            x_f32,
            spec.encoding,
            spec.eps,
            e8m0_rounding=spec.range.e8m0_rounding,
            native_float_rtn=native_float_rtn,
        )
    elif isinstance(spec.range, MinMax):
        scale, zp, gs = estimate_minmax(x_f32, spec.encoding, spec.eps)
    else:
        scale, zp, gs = spec.range.estimate(x_f32, spec.encoding, spec.eps)
    _validate_external_scales(spec.encoding, zp, gs)
    return scale, zp, gs


def _encode_zero_point(fmt: formats.Format, zero_point: Array) -> Array:
    if zero_point.dtype == jnp.dtype(fmt.native_dtype):
        return zero_point
    return fmt.encode(formats._widen_codes(zero_point).astype(jnp.float32))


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
    encoding: Encoding,
    shape: tuple[int, ...],
    *,
    granularity: Granularity | None = None,
) -> BlockedViewSpec:
    if granularity is None:
        granularity = encoding.scales[0].granularity
    inner_view = compute_blocked_view(granularity, shape)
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
    native_float_rtn: bool = False,
    granularity: Granularity | None = None,
) -> tuple[tuple[int, ...], Array | None, Array | None, Array | None]:
    if validate_dtypes:
        allow_e8m0 = encoding.scales[0].scale_dtype == "float8_e8m0fnu"
        _check_scale_floating(scale, allow_e8m0=allow_e8m0, name="scale")
    gran = encoding.scales[0].granularity if granularity is None else granularity
    s_view_shape = scale_to_blocked_view_shape(gran, scale.shape)
    if jnp.broadcast_shapes(x_view_shape, s_view_shape) != x_view_shape:
        msg = f"scale shape {scale.shape} is not broadcast-compatible into target shape {x_shape}"
        raise ValueError(msg)
    if scale.dtype == _E8M0_DTYPE:
        scale_view: Array | None = None
    elif native_float_rtn and scale.dtype != jnp.float32:
        # Guard narrow float scale widening so XLA simplify-fp-conversions cannot elide
        # the f32 -> narrow -> f32 round-trip while leaving the returned scale unbarriered.
        scale_view = (
            jax.lax.optimization_barrier(scale)
            .astype(jnp.float32)
            .reshape(s_view_shape)
        )
    else:
        scale_view = scale.astype(jnp.float32).reshape(s_view_shape)

    zp_view: Array | None = None
    if zero_point is not None:
        zp_view_shape = scale_to_blocked_view_shape(gran, zero_point.shape)
        if jnp.broadcast_shapes(x_view_shape, zp_view_shape) != x_view_shape:
            msg = f"zero_point shape {zero_point.shape} is not broadcast-compatible into target shape {x_shape}"
            raise ValueError(msg)
        zp_view = (
            formats._widen_codes(zero_point).astype(jnp.float32).reshape(zp_view_shape)
        )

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
        fmt = spec.encoding.format
        # The two factors cancel. Pass unit tangents around any estimator
        # and distinguish finite overflow even in the initial 2^64 multiply.
        pre = _finite_grid_overflow(x_view, x_view * pre_mul.reshape(s_view_shape), fmt)
        decoded = spec.estimator(
            _ste_decoupled(x_view, pre),
            s_hi.reshape(s_view_shape),
            None,
            fmt,
            spec.rounding,
            key,
            jnp.float32,
        )
        x_hat_f32 = _ste_decoupled(decoded, decoded * post_mul.reshape(s_view_shape))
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
    zp_f32 = formats._widen_codes(zero_point).astype(jnp.float32)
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


def _quantize_raw(
    x: Array,
    spec: QSpec,
    *,
    scale: Array | None = None,
    zero_point: Array | None = None,
    global_scale: Array | None = None,
    key: Array | None = None,
    native_float_rtn: bool = False,
) -> tuple[Array, Array, Array | None, Array | None]:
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
        scale, zero_point, global_scale = _estimate_dynamic(
            x_f32, spec, native_float_rtn=native_float_rtn
        )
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
        native_float_rtn=native_float_rtn,
    )

    fmt = encoding.format
    if scale.dtype == _E8M0_DTYPE:
        _is_min, s_hi, pre_mul, _post_mul = _decode_e8m0_scale_parts(scale)
        v = _scale_input(
            x_view,
            s_hi.reshape(s_view_shape),
            fmt,
            pre_mul=pre_mul.reshape(s_view_shape),
        )
    else:
        assert scale_view is not None
        eff_scale = scale_view if gs_view is None else scale_view * gs_view
        v = _scale_input(x_view, eff_scale, fmt)

    if isinstance(fmt, formats.CodebookFormat):
        codes = fmt._encode_scaled(v, spec.rounding, key)
        return codes.reshape(x.shape), scale, None, global_scale

    if type(fmt) is formats.IntFormat:
        # The integer encoder clamps and sanitizes before the cast. Unlike
        # floating grids, these codes cannot retain the sign of zero.
        q_f32 = round_to(v, spec.rounding, key=key)
        if zp_view is not None:
            q_f32 = q_f32 + zp_view
    elif zp_view is not None:
        q_f32 = round_to(v, spec.rounding, key=key) + zp_view
        q_f32 = _canonicalize_zero_f32(
            _hard_clip(q_f32, jnp.float32(fmt.qmin), jnp.float32(fmt.qmax))
        )
    elif (
        native_float_rtn
        and spec.rounding == "nearest"
        and isinstance(fmt, formats.FloatFormat)
    ):
        q_f32 = v
    else:
        q_f32 = fmt.quantize_elements(v, spec.rounding, key)
        if not fmt.is_floating:
            q_f32 = _canonicalize_zero_f32(q_f32)

    # Cast before collapsing blocks so the compiler can fuse rounding and
    # encoding without materializing a full float32 tensor.
    codes = fmt.encode(q_f32).reshape(x.shape)
    zp_out = None if zero_point is None else _encode_zero_point(fmt, zero_point)
    return codes, scale, zp_out, global_scale


# Fuse scaling, rounding and encoding so eager conversion does not retain
# multiple full-size FP32 copies of a low-precision table.
@jax.jit(static_argnames="spec", inline=True)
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
    return _quantize_raw(
        x,
        spec,
        scale=scale,
        zero_point=zero_point,
        global_scale=global_scale,
        key=key,
        native_float_rtn=False,
    )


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
    return _decode(
        codes,
        scale,
        zero_point,
        global_scale,
        encoding,
        out_dtype_name,
        encoding.scales[0].granularity,
    )


def _decode(
    codes: Array,
    scale: Array,
    zero_point: Array | None,
    global_scale: Array | None,
    encoding: Encoding,
    out_dtype_name: str,
    granularity: Granularity,
) -> Array:
    """Apply the original encoding arithmetic with the current view's grouping."""
    inner_view = _validate_encoding_views(
        encoding, codes.shape, granularity=granularity
    )

    q_f32 = encoding.format.decode(codes)
    q_view = q_f32.reshape(inner_view.x_view_shape)
    s_view_shape, scale_view, zp_view, gs_view = _reshape_params_for_view(
        encoding,
        codes.shape,
        inner_view.x_view_shape,
        scale,
        zero_point,
        global_scale,
        granularity=granularity,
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
    "scales_from_range",
]
