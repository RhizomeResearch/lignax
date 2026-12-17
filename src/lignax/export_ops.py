"""Provisional jax2onnx trace-time lowering seam (Layer 4.1, Import Slot 1.5).

Functions in this module must NEVER be decorated with ``@jax.jit`` at import time
so exporters can intercept calls via ``lowering_context`` or module-attribute lookup.
"""

from __future__ import annotations

import math
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import jax
import jax.core
import jax.extend.core
import jax.numpy as jnp
from jax.interpreters import batching, mlir

from lignax import formats, numerics
from lignax.formats import FloatFormat, IntFormat
from lignax.rounding import (
    _E8M0_DTYPE,
    GradientEstimator,
    _check_real_floating,
    _hard_clip,
    _is_real_float_dtype,
    _scale_input,
    ste_clipped,
)
from lignax.spec import (
    AbsMax,
    Block,
    Channel,
    Encoding,
    MinMax,
    QSpec,
    ScaleLevel,
    Tensor,
    compute_blocked_view,
    fixed,
    normalize_float_dtype_name,
)

if TYPE_CHECKING:
    from jax import Array

_POWER_OF_TWO_INT_BITS: frozenset[int] = frozenset({2, 4, 8, 16})
_VALID_LOWERING_MODES: frozenset[str] = frozenset({"default", "plain_onnx", "qdq"})
_VALID_ONNX_SCALE_DTYPES: frozenset[str] = frozenset({"float32", "float8_e8m0fnu"})

MIN_ONNX_OPSET: dict[str, int] = {
    "int8": 18,
    "uint8": 18,
    "float8_e4m3fn": 19,
    "float8_e5m2": 19,
    "float16_out": 19,
    "bfloat16_out": 19,
    "int4": 21,
    "uint4": 21,
    "int16": 21,
    "uint16": 21,
    "block_size": 21,
    "float4_e2m1fn": 23,
    "float8_e8m0fnu": 24,
    "int2": 25,
    "uint2": 25,
}


@dataclass(frozen=True)
class _LoweringState:
    mode: str = "default"


_DEFAULT_LOWERING_STATE = _LoweringState()
_LOWERING_STATE: ContextVar[_LoweringState | None] = ContextVar(
    "lignax_export_ops_lowering_state",
    default=None,
)


def _get_lowering_state() -> _LoweringState:
    state = _LOWERING_STATE.get()
    return _DEFAULT_LOWERING_STATE if state is None else state


@contextmanager
def lowering_context(
    mode: Literal["default", "plain_onnx", "qdq"] = "default",
) -> Generator[None]:
    """Configure trace-time ONNX export lowering mode (``default``, ``plain_onnx``, or ``qdq``)."""
    if type(mode) is not str or mode not in _VALID_LOWERING_MODES:
        msg = f"Unknown lowering mode {mode!r}; expected one of {sorted(_VALID_LOWERING_MODES)}"
        raise ValueError(msg)
    token = _LOWERING_STATE.set(_LoweringState(mode=mode))
    try:
        yield
    finally:
        _LOWERING_STATE.reset(token)


def onnx_lowering_params(
    encoding: Encoding,
    ndim: int,
    *,
    rounding: str = "nearest",
    is_activation: bool = False,
    scale_ndim: int | None = None,
) -> tuple[bool, int | None, int | None, tuple[int, ...]]:
    """Determine ONNX export eligibility and canonical ``(axis, block_size, squeeze_axes)``."""
    if rounding != "nearest" or len(encoding.scales) != 1:
        return False, None, None, ()
    scale_level = encoding.scales[0]
    if scale_level.scale_dtype not in _VALID_ONNX_SCALE_DTYPES:
        return False, None, None, ()

    fmt = encoding.format
    if isinstance(fmt, IntFormat):
        if fmt.bits not in _POWER_OF_TWO_INT_BITS:
            return False, None, None, ()
        if is_activation and fmt.narrow:
            return False, None, None, ()
    elif not isinstance(fmt, FloatFormat):
        return False, None, None, ()

    gran = scale_level.granularity
    if isinstance(gran, Tensor):
        if gran.reduce_axes is None:
            return True, None, None, ()
        return False, None, None, ()
    if isinstance(gran, Channel):
        s_ndim = ndim if scale_ndim is None else scale_ndim
        if type(s_ndim) is not int or s_ndim < 1 or s_ndim > ndim:
            return False, None, None, ()
        if len(gran.reduce_axes) != s_ndim - 1:
            return False, None, None, ()
        s_norm_reduce = tuple(sorted(s_ndim + ax for ax in gran.reduce_axes))
        if any(ax < 0 for ax in s_norm_reduce):
            return False, None, None, ()
        kept = [i for i in range(s_ndim) if i not in set(s_norm_reduce)]
        neg_kept = kept[0] - s_ndim
        return True, ndim + neg_kept, None, s_norm_reduce
    if isinstance(gran, Block):
        if is_activation or gran.reduce_axes:
            return False, None, None, ()
        norm_axis = ndim + gran.axis
        if norm_axis < 0:
            return False, None, None, ()
        return True, norm_axis, gran.size, ()
    return False, None, None, ()


def to_onnx_canonical_param(
    arr: Array,
    encoding: Encoding,
    squeeze_axes: tuple[int, ...],
) -> Array:
    """Convert a Lignax keepdims scale/zero_point leaf to ONNX-canonical shape using explicit axes."""
    gran = encoding.scales[0].granularity
    if isinstance(gran, Tensor):
        if arr.ndim == 0:
            return arr
        if not isinstance(arr, jax.core.Tracer):
            with jax.ensure_compile_time_eval():
                return jnp.reshape(arr, ())
        return jnp.reshape(arr, ())
    if isinstance(gran, Channel):
        if not squeeze_axes:
            return arr
        if not isinstance(arr, jax.core.Tracer):
            with jax.ensure_compile_time_eval():
                return jnp.squeeze(arr, axis=squeeze_axes)
        return jnp.squeeze(arr, axis=squeeze_axes)
    return arr


def _onnx_shapes_match(
    encoding: Encoding,
    logical_shape: tuple[Any, ...],
    scale: Array,
    zero_point: Array | None,
) -> bool:
    gran = encoding.scales[0].granularity
    if isinstance(gran, Tensor) and gran.reduce_axes is None:
        return scale.size == 1 and (zero_point is None or zero_point.size == 1)
    if isinstance(gran, Channel):
        ndim = len(logical_shape)
        s_ndim = scale.ndim
        if s_ndim < 1 or s_ndim > ndim or len(gran.reduce_axes) != s_ndim - 1:
            return False
        s_norm_reduce = {s_ndim + ax for ax in gran.reduce_axes}
        if any(ax < 0 for ax in s_norm_reduce):
            return False
        for i in range(s_ndim):
            if i in s_norm_reduce:
                if scale.shape[i] != 1:
                    return False
            else:
                logical_dim = logical_shape[ndim + (i - s_ndim)]
                if type(logical_dim) is not int or scale.shape[i] != logical_dim:
                    return False
        return zero_point is None or tuple(zero_point.shape) == tuple(scale.shape)
    try:
        view = compute_blocked_view(gran, logical_shape)
    except ValueError:
        return False
    if tuple(scale.shape) != view.scale_shape:
        return False
    return zero_point is None or tuple(zero_point.shape) == view.scale_shape


def _prepare_onnx_lowering(
    encoding: Encoding,
    logical_shape: tuple[Any, ...],
    scale: Array,
    zero_point: Array | None,
    *,
    rounding: str = "nearest",
    is_activation: bool = False,
) -> tuple[Array, Array | None, int | None, int | None] | None:
    """Return ONNX-canonical ``(scale, zero_point, axis, block_size)`` when export-eligible, else ``None``."""
    eligible, axis, block_size, squeeze_axes = onnx_lowering_params(
        encoding,
        len(logical_shape),
        rounding=rounding,
        is_activation=is_activation,
        scale_ndim=scale.ndim,
    )
    if not eligible or not _onnx_shapes_match(
        encoding, logical_shape, scale, zero_point
    ):
        return None
    s_onnx = to_onnx_canonical_param(scale, encoding, squeeze_axes)
    zp_onnx = (
        None
        if zero_point is None
        else to_onnx_canonical_param(zero_point, encoding, squeeze_axes)
    )
    return s_onnx, zp_onnx, axis, block_size


def _validate_onnx_canonical_shapes(
    x_shape: tuple[Any, ...],
    expected_code_dtype: jnp.dtype[Any],
    scale_shape: tuple[Any, ...],
    zero_point_shape: tuple[Any, ...] | None,
    zero_point_dtype: jnp.dtype[Any] | None,
    *,
    axis: int | None,
    block_size: int | None,
) -> None:
    ndim = len(x_shape)
    if zero_point_shape is not None:
        if zero_point_shape != scale_shape:
            msg = f"zero_point shape {zero_point_shape} must match scale shape {scale_shape}"
            raise ValueError(msg)
        if zero_point_dtype != expected_code_dtype:
            msg = f"zero_point dtype {zero_point_dtype} must match code dtype {expected_code_dtype}"
            raise ValueError(msg)

    if axis is None and block_size is None:
        if scale_shape != ():
            msg = (
                f"Per-tensor ONNX scale must be a 0D scalar (), got shape {scale_shape}"
            )
            raise ValueError(msg)
        return

    if axis is None:
        msg = "block_size requires a non-None axis"
        raise ValueError(msg)
    if type(axis) is not int or not (0 <= axis < ndim):
        msg = f"axis must satisfy 0 <= axis < ndim ({ndim}), got {axis!r}"
        raise ValueError(msg)

    if block_size is None:
        x_dim = x_shape[axis]
        if type(x_dim) is not int:
            msg = f"Per-channel ONNX axis={axis} requires a concrete int dimension, got {x_dim!r}"
            raise ValueError(msg)
        expected_s_shape = (x_dim,)
        if scale_shape != expected_s_shape:
            msg = f"Per-channel ONNX scale must have 1D shape {expected_s_shape} for axis={axis}, got {scale_shape}"
            raise ValueError(msg)
        return

    if type(block_size) is not int or block_size < 2:
        msg = f"block_size must be an int >= 2, got {block_size!r}"
        raise ValueError(msg)
    blk = Block(axis=axis - ndim, size=block_size)
    view = compute_blocked_view(blk, x_shape)
    if scale_shape != view.scale_shape:
        msg = f"Blockwise ONNX scale must have shape {view.scale_shape}, got {scale_shape}"
        raise ValueError(msg)


def _plain_parameter(param: Array) -> Array:
    """Widen a fixed parameter before an ONNX Reshape can see its storage type."""
    if isinstance(param, jax.core.Tracer):
        return param
    with jax.ensure_compile_time_eval():
        return formats._widen_codes(param).astype(jnp.float32)


def _from_onnx_canonical(
    x_shape: tuple[Any, ...],
    expected_code_dtype: jnp.dtype[Any],
    scale: Array,
    zero_point: Array | None,
    *,
    axis: int | None,
    block_size: int | None,
    mode: str,
) -> tuple[Tensor | Channel | Block | None, Array, Array | None]:
    _validate_onnx_canonical_shapes(
        x_shape,
        expected_code_dtype,
        tuple(scale.shape),
        None if zero_point is None else tuple(zero_point.shape),
        None if zero_point is None else jnp.dtype(zero_point.dtype),
        axis=axis,
        block_size=block_size,
    )
    if mode == "plain_onnx":
        scale = _plain_parameter(scale)
        if zero_point is not None:
            zero_point = _plain_parameter(zero_point)

    ndim = len(x_shape)
    if axis is None and block_size is None:
        target_shape = (1,) * ndim
        s_kd = jnp.reshape(scale, target_shape)
        zp_kd = None if zero_point is None else jnp.reshape(zero_point, target_shape)
        return Tensor(reduce_axes=None), s_kd, zp_kd

    assert axis is not None
    if block_size is None:
        if ndim == 1:
            return None, scale, zero_point
        target_shape = tuple(x_shape[axis] if i == axis else 1 for i in range(ndim))
        reduce_axes = tuple(i - ndim for i in range(ndim) if i != axis)
        s_kd = jnp.reshape(scale, target_shape)
        zp_kd = None if zero_point is None else jnp.reshape(zero_point, target_shape)
        return Channel(reduce_axes=reduce_axes), s_kd, zp_kd

    blk = Block(axis=axis - ndim, size=block_size)
    return blk, scale, zero_point


def _plain_e8m0_factors(scale: Array) -> tuple[Array, Array, Array]:
    # 0x00 is the only scale below 2^-126, even if FP32 flushes it to zero.
    # This comparison avoids a BitCast and leaves the invalid 0xFF as NaN.
    return numerics._e8m0_scale_factors(scale, scale < jnp.float32(2.0**-126))


def _dequantize_linear_eager(
    codes: Array,
    scale: Array,
    zero_point: Array | None,
    *,
    axis: int | None,
    block_size: int | None,
    out_dtype: str,
    mode: str,
) -> Array:
    out_dtype_name = normalize_float_dtype_name(out_dtype)
    fmt = formats.from_native_dtype(codes.dtype.name)
    gran, s_kd, zp_kd = _from_onnx_canonical(
        tuple(codes.shape),
        jnp.dtype(codes.dtype),
        scale,
        zero_point,
        axis=axis,
        block_size=block_size,
        mode=mode,
    )
    check_gran = Tensor() if gran is None else gran
    enc = Encoding(fmt, (ScaleLevel(check_gran, scale.dtype.name, zero_point is None),))

    if mode == "plain_onnx" and scale.dtype == _E8M0_DTYPE:
        q_f32 = fmt.decode(codes)
        scale_f32 = s_kd.astype(jnp.float32)
        if isinstance(gran, Block):
            view = compute_blocked_view(gran, codes.shape)
            q_f32 = q_f32.reshape(view.x_view_shape)
            scale_f32 = scale_f32.reshape(view.scale_view_shape)
        s_hi, _, post = _plain_e8m0_factors(scale_f32)
        return (
            ((q_f32 * s_hi) * post)
            .reshape(codes.shape)
            .astype(jnp.dtype(out_dtype_name))
        )

    if gran is None:
        q_f32 = fmt.decode(codes)
        scale_view = None if scale.dtype == _E8M0_DTYPE else s_kd.astype(jnp.float32)
        zp_view = (
            None if zp_kd is None else formats._widen_codes(zp_kd).astype(jnp.float32)
        )
        return numerics._dequantize_view(
            q_f32,
            s_kd,
            s_kd.shape,
            scale_view,
            zp_view,
            None,
            out_dtype_name=out_dtype_name,
        )

    return numerics.dequantize(
        codes,
        s_kd,
        zp_kd,
        encoding=enc,
        out_dtype=out_dtype_name,
    )


def _power_of_two_floor(target: Array, lower: Array, bits: int) -> Array:
    """Round down to a power of two within the grid, using exact comparisons."""
    step = lower
    for bit in reversed(range(bits)):
        candidate = step * jnp.float32(2.0 ** (1 << bit))
        step = jnp.where(target >= candidate, candidate, step)
    return step


def _plain_float_round(x: Array, fmt: FloatFormat) -> Array:
    """Round to the E2M1, E4M3 or E5M2 grid with standard FP32 arithmetic."""
    v = _hard_clip(x, fmt.qmin, fmt.qmax)
    if fmt.has_inf:
        v = jnp.where(jnp.isfinite(x), v, x)
    # Subnormals and the lowest normal interval share the same spacing.
    target = jnp.abs(v) * jnp.float32(2.0**-fmt.m)
    step = _power_of_two_floor(
        target, jnp.float32(2.0 ** (1 - fmt.bias - fmt.m)), fmt.e
    )
    return jnp.rint(v / step) * step


def _plain_e8m0_scale(peak: Array, qmax: float, rounding: str) -> Array:
    """Choose MX scale powers without tracing a BitCast or a logarithm."""
    # Split the search at 1 so the largest multiplier stays below 2^128.
    lower = jnp.where(peak >= 1.0, jnp.float32(1.0), jnp.float32(2.0**-126))
    power = _power_of_two_floor(peak, lower, 7)
    q_power = 2.0 ** math.floor(math.log2(qmax))
    scale = power * jnp.float32(1.0 / q_power)
    if rounding == "ceil":
        bump = peak > power * jnp.float32(qmax / q_power)
        scale = jnp.where(bump, power * jnp.float32(2.0 / q_power), scale)
    if qmax == 1:
        # A signed two-bit grid can reach both extremes of E8M0.
        minimum = jnp.float32(2.0**-127)
        tiny = peak <= minimum if rounding == "ceil" else peak < jnp.float32(2.0**-126)
        scale = jnp.where(tiny, minimum, jnp.minimum(scale, jnp.float32(2.0**127)))
    # OCP MX 1.1 §6.3 invalidates the block even under saturating conversion.
    return jnp.where(jnp.isfinite(peak), scale, jnp.float32(jnp.nan))


def _plain_scaled_grid(
    x: Array,
    scale: Array,
    encoding: Encoding,
    *,
    global_scale: Array | None,
    out_dtype: str,
) -> Array:
    fmt = encoding.format
    level = encoding.scales[0]
    view = compute_blocked_view(level.granularity, x.shape)
    x_view = x.astype(jnp.float32).reshape(view.x_view_shape)
    _, s_view, _, global_scale = numerics._reshape_params_for_view(
        encoding,
        x.shape,
        view.x_view_shape,
        scale.astype(jnp.float32),
        None,
        global_scale,
    )
    assert s_view is not None
    if level.scale_dtype == "float8_e8m0fnu":
        s_view, pre, post = _plain_e8m0_factors(s_view)
        v = _scale_input(x_view, s_view, fmt, pre_mul=pre)
    else:
        post = global_scale
        effective_scale = s_view if global_scale is None else s_view * global_scale
        v = _scale_input(x_view, effective_scale, fmt)
    q = (
        _plain_float_round(v, fmt)
        if isinstance(fmt, FloatFormat)
        else fmt.quantize_elements(v, "nearest", None)
    )
    out = q * s_view
    if post is not None:
        out = out * post
    return out.reshape(x.shape).astype(jnp.dtype(out_dtype))


def _plain_fake_quant(
    x: Array,
    spec: QSpec,
    *,
    scale: Array | None = None,
    zero_point: Array | None = None,
    global_scale: Array | None = None,
    key: Array | None = None,
    out_dtype: Any = None,
) -> Array:
    """Trace dynamic or noncanonical inference grids using portable operators."""
    fmt = spec.encoding.format
    level = spec.encoding.scales[0]
    if (
        spec.rounding == "nearest"
        and (
            isinstance(fmt, FloatFormat)
            or level.scale_dtype == "float8_e4m3fn"
            or (isinstance(fmt, IntFormat) and level.scale_dtype == "float8_e8m0fnu")
        )
        and (scale is not None or isinstance(spec.range, AbsMax))
    ):
        _check_real_floating(x, name="x")
        if scale is None:
            assert isinstance(spec.range, AbsMax)
            scale, global_scale = numerics._absmax_grid(
                x.astype(jnp.float32), spec.encoding, spec.eps
            )
            if level.scale_dtype == "float8_e8m0fnu":
                scale = _plain_e8m0_scale(scale, fmt.qmax, spec.range.e8m0_rounding)
            elif level.scale_dtype == "float8_e4m3fn":
                scale_fmt = numerics._FP8_E4M3_FORMAT
                assert isinstance(scale_fmt, FloatFormat)
                scale = _plain_float_round(
                    jnp.maximum(scale, jnp.float32(numerics._FP8_E4M3_SCALE_MIN)),
                    scale_fmt,
                )
        else:
            scale = _plain_parameter(scale)
        return _plain_scaled_grid(
            x,
            scale,
            spec.encoding,
            global_scale=global_scale,
            out_dtype=normalize_float_dtype_name(
                x.dtype if out_dtype is None else out_dtype
            ),
        )

    if isinstance(fmt, IntFormat) and fmt.bits <= 4:
        if scale is None and isinstance(spec.range, MinMax):
            scale, zero_point = numerics._minmax_grid(
                x.astype(jnp.float32), spec.encoding, spec.eps
            )
        elif zero_point is not None:
            zero_point = _plain_parameter(zero_point)
    return numerics.fake_quant(
        x,
        spec,
        scale=scale,
        zero_point=zero_point,
        global_scale=global_scale,
        key=key,
        out_dtype=out_dtype,
    )


def _quantize_dequantize_linear_eager(
    x: Array,
    scale: Array,
    zero_point: Array | None,
    *,
    qmin: float,
    qmax: float,
    code_dtype: str,
    axis: int | None,
    block_size: int | None,
    out_dtype: str | None,
    estimator: GradientEstimator,
    mode: str,
) -> Array:
    _check_real_floating(x, name="x")
    out_dtype_name = normalize_float_dtype_name(
        x.dtype if out_dtype is None else out_dtype
    )
    fmt = formats.from_native_dtype(code_dtype, qmin=qmin, qmax=qmax)
    gran, s_kd, zp_kd = _from_onnx_canonical(
        tuple(x.shape),
        jnp.dtype(fmt.native_dtype),
        scale,
        zero_point,
        axis=axis,
        block_size=block_size,
        mode=mode,
    )
    check_gran = Tensor() if gran is None else gran
    enc = Encoding(fmt, (ScaleLevel(check_gran, scale.dtype.name, zero_point is None),))
    spec = QSpec(enc, fixed, rounding="nearest", estimator=estimator)

    if mode == "plain_onnx" and (fmt.is_floating or scale.dtype == _E8M0_DTYPE):
        return _plain_scaled_grid(
            x,
            s_kd,
            enc,
            global_scale=None,
            out_dtype=out_dtype_name,
        )

    if gran is None:
        x_f32 = x.astype(jnp.float32)
        scale_view = None if scale.dtype == _E8M0_DTYPE else s_kd.astype(jnp.float32)
        zp_f32 = (
            None if zp_kd is None else formats._widen_codes(zp_kd).astype(jnp.float32)
        )
        return numerics._fake_quant_view(
            x_f32,
            s_kd,
            s_kd.shape,
            scale_view,
            zp_f32,
            None,
            spec=spec,
            key=None,
            out_dtype_name=out_dtype_name,
        )

    return numerics.fake_quant(
        x,
        spec,
        scale=s_kd,
        zero_point=zp_kd,
        out_dtype=out_dtype_name,
    )


# ---------------------------------------------------------------------------
# JAX primitives for lowering_context(mode="qdq")
# ---------------------------------------------------------------------------

dequantize_linear_p = jax.extend.core.Primitive("lignax.dequantize_linear")


def _dequantize_linear_p_impl(
    *args: Array,
    has_zero_point: bool,
    axis: int | None,
    block_size: int | None,
    out_dtype: str,
) -> Array:
    codes, scale = args[0], args[1]
    zero_point = args[2] if has_zero_point else None
    return _dequantize_linear_eager(
        codes,
        scale,
        zero_point,
        axis=axis,
        block_size=block_size,
        out_dtype=out_dtype,
        mode="default",
    )


def _dequantize_linear_p_abstract_eval(
    *avals: Any,
    has_zero_point: bool,
    axis: int | None,
    block_size: int | None,
    out_dtype: str,
) -> jax.core.ShapedArray:
    expected_n = 3 if has_zero_point else 2
    if len(avals) != expected_n:
        msg = (
            f"lignax.dequantize_linear expects {expected_n} operands, got {len(avals)}"
        )
        raise ValueError(msg)
    out_dtype_name = normalize_float_dtype_name(out_dtype)
    codes_aval, scale_aval = avals[0], avals[1]
    zp_aval = avals[2] if has_zero_point else None
    formats.from_native_dtype(codes_aval.dtype.name)
    _validate_onnx_canonical_shapes(
        tuple(codes_aval.shape),
        jnp.dtype(codes_aval.dtype),
        tuple(scale_aval.shape),
        None if zp_aval is None else tuple(zp_aval.shape),
        None if zp_aval is None else jnp.dtype(zp_aval.dtype),
        axis=axis,
        block_size=block_size,
    )
    return jax.core.ShapedArray(codes_aval.shape, jnp.dtype(out_dtype_name))


def _dequantize_linear_p_batcher(
    vector_arg_values: tuple[Any, ...],
    batch_axes: tuple[Any, ...],
    *,
    has_zero_point: bool,
    axis: int | None,
    block_size: int | None,
    out_dtype: str,
) -> tuple[Any, Any]:
    c_bdim, s_bdim = batch_axes[0], batch_axes[1]
    zp_bdim = batch_axes[2] if has_zero_point else None
    if s_bdim is not None or zp_bdim is not None:
        msg = (
            "lignax.dequantize_linear under lowering_context(mode='qdq') does not support "
            "batched scale or zero_point operands"
        )
        raise ValueError(msg)
    if c_bdim is None:
        out = dequantize_linear_p.bind(
            *vector_arg_values,
            has_zero_point=has_zero_point,
            axis=axis,
            block_size=block_size,
            out_dtype=out_dtype,
        )
        return out, None
    new_axis = None if axis is None else (axis + 1 if c_bdim <= axis else axis)
    out = dequantize_linear_p.bind(
        *vector_arg_values,
        has_zero_point=has_zero_point,
        axis=new_axis,
        block_size=block_size,
        out_dtype=out_dtype,
    )
    return out, c_bdim


dequantize_linear_p.def_impl(_dequantize_linear_p_impl)
dequantize_linear_p.def_abstract_eval(_dequantize_linear_p_abstract_eval)
mlir.register_lowering(
    dequantize_linear_p,
    mlir.lower_fun(_dequantize_linear_p_impl, multiple_results=False),
)
batching.primitive_batchers[dequantize_linear_p] = _dequantize_linear_p_batcher


quantize_dequantize_linear_p = jax.extend.core.Primitive(
    "lignax.quantize_dequantize_linear"
)


def _quantize_dequantize_linear_p_impl(
    *args: Array,
    has_zero_point: bool,
    qmin: float,
    qmax: float,
    code_dtype: str,
    axis: int | None,
    block_size: int | None,
    out_dtype: str,
) -> Array:
    x, scale = args[0], args[1]
    zero_point = args[2] if has_zero_point else None
    return _quantize_dequantize_linear_eager(
        x,
        scale,
        zero_point,
        qmin=qmin,
        qmax=qmax,
        code_dtype=code_dtype,
        axis=axis,
        block_size=block_size,
        out_dtype=out_dtype,
        estimator=ste_clipped,
        mode="default",
    )


def _quantize_dequantize_linear_p_abstract_eval(
    *avals: Any,
    has_zero_point: bool,
    qmin: float,
    qmax: float,
    code_dtype: str,
    axis: int | None,
    block_size: int | None,
    out_dtype: str,
) -> jax.core.ShapedArray:
    expected_n = 3 if has_zero_point else 2
    if len(avals) != expected_n:
        msg = f"lignax.quantize_dequantize_linear expects {expected_n} operands, got {len(avals)}"
        raise ValueError(msg)
    x_aval, scale_aval = avals[0], avals[1]
    zp_aval = avals[2] if has_zero_point else None
    if not _is_real_float_dtype(x_aval.dtype):
        msg = f"x must have a real floating dtype, got {x_aval.dtype}"
        raise TypeError(msg)
    out_dtype_name = normalize_float_dtype_name(out_dtype)
    fmt = formats.from_native_dtype(code_dtype, qmin=qmin, qmax=qmax)
    _validate_onnx_canonical_shapes(
        tuple(x_aval.shape),
        jnp.dtype(fmt.native_dtype),
        tuple(scale_aval.shape),
        None if zp_aval is None else tuple(zp_aval.shape),
        None if zp_aval is None else jnp.dtype(zp_aval.dtype),
        axis=axis,
        block_size=block_size,
    )
    return jax.core.ShapedArray(x_aval.shape, jnp.dtype(out_dtype_name))


def _quantize_dequantize_linear_p_batcher(
    vector_arg_values: tuple[Any, ...],
    batch_axes: tuple[Any, ...],
    *,
    has_zero_point: bool,
    qmin: float,
    qmax: float,
    code_dtype: str,
    axis: int | None,
    block_size: int | None,
    out_dtype: str,
) -> tuple[Any, Any]:
    x_bdim, s_bdim = batch_axes[0], batch_axes[1]
    zp_bdim = batch_axes[2] if has_zero_point else None
    if s_bdim is not None or zp_bdim is not None:
        msg = (
            "lignax.quantize_dequantize_linear under lowering_context(mode='qdq') does not support "
            "batched scale or zero_point operands"
        )
        raise ValueError(msg)
    if x_bdim is None:
        out = quantize_dequantize_linear_p.bind(
            *vector_arg_values,
            has_zero_point=has_zero_point,
            qmin=qmin,
            qmax=qmax,
            code_dtype=code_dtype,
            axis=axis,
            block_size=block_size,
            out_dtype=out_dtype,
        )
        return out, None
    new_axis = None if axis is None else (axis + 1 if x_bdim <= axis else axis)
    out = quantize_dequantize_linear_p.bind(
        *vector_arg_values,
        has_zero_point=has_zero_point,
        qmin=qmin,
        qmax=qmax,
        code_dtype=code_dtype,
        axis=new_axis,
        block_size=block_size,
        out_dtype=out_dtype,
    )
    return out, x_bdim


quantize_dequantize_linear_p.def_impl(_quantize_dequantize_linear_p_impl)
quantize_dequantize_linear_p.def_abstract_eval(
    _quantize_dequantize_linear_p_abstract_eval
)
mlir.register_lowering(
    quantize_dequantize_linear_p,
    mlir.lower_fun(_quantize_dequantize_linear_p_impl, multiple_results=False),
)
batching.primitive_batchers[quantize_dequantize_linear_p] = (
    _quantize_dequantize_linear_p_batcher
)


def dequantize_linear(
    codes: Array,
    scale: Array,
    zero_point: Array | None,
    *,
    axis: int | None,
    block_size: int | None,
    out_dtype: str,
) -> Array:
    """Flat unpacked ONNX DequantizeLinear lowering boundary."""
    state = _get_lowering_state()
    if state.mode == "qdq":
        out_dtype_name = normalize_float_dtype_name(out_dtype)
        operands: tuple[Array, ...] = (
            (codes, scale) if zero_point is None else (codes, scale, zero_point)
        )
        return dequantize_linear_p.bind(
            *operands,
            has_zero_point=zero_point is not None,
            axis=axis,
            block_size=block_size,
            out_dtype=out_dtype_name,
        )
    return _dequantize_linear_eager(
        codes,
        scale,
        zero_point,
        axis=axis,
        block_size=block_size,
        out_dtype=out_dtype,
        mode=state.mode,
    )


def quantize_dequantize_linear(
    x: Array,
    scale: Array,
    zero_point: Array | None,
    *,
    qmin: float,
    qmax: float,
    code_dtype: str,
    axis: int | None,
    block_size: int | None,
    out_dtype: str | None = None,
    estimator: GradientEstimator = ste_clipped,
) -> Array:
    """Flat unpacked ONNX QuantizeLinear + DequantizeLinear lowering boundary."""
    state = _get_lowering_state()
    if state.mode == "qdq":
        _check_real_floating(x, name="x")
        out_dtype_name = normalize_float_dtype_name(
            x.dtype if out_dtype is None else out_dtype
        )
        operands: tuple[Array, ...] = (
            (x, scale) if zero_point is None else (x, scale, zero_point)
        )
        return quantize_dequantize_linear_p.bind(
            *operands,
            has_zero_point=zero_point is not None,
            qmin=float(qmin),
            qmax=float(qmax),
            code_dtype=code_dtype,
            axis=axis,
            block_size=block_size,
            out_dtype=out_dtype_name,
        )
    return _quantize_dequantize_linear_eager(
        x,
        scale,
        zero_point,
        qmin=qmin,
        qmax=qmax,
        code_dtype=code_dtype,
        axis=axis,
        block_size=block_size,
        out_dtype=out_dtype,
        estimator=estimator,
        mode=state.mode,
    )


__all__ = [
    "MIN_ONNX_OPSET",
    "dequantize_linear",
    "dequantize_linear_p",
    "lowering_context",
    "onnx_lowering_params",
    "quantize_dequantize_linear",
    "quantize_dequantize_linear_p",
    "to_onnx_canonical_param",
]
