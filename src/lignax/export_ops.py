"""Provisional jax2onnx trace-time lowering seam (Layer 4.1, Import Slot 1.5).

Functions in this module must NEVER be decorated with ``@jax.jit`` at import time
so exporters can intercept calls via ``lowering_context`` or module-attribute lookup.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp

from lignax import formats, numerics
from lignax.formats import FloatFormat, IntFormat
from lignax.rounding import (
    _E8M0_DTYPE,
    GradientEstimator,
    _check_real_floating,
    _hard_clip,
    ste_clipped,
)
from lignax.spec import (
    Block,
    Channel,
    Encoding,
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
_VALID_LOWERING_MODES: frozenset[str] = frozenset({"default", "plain_onnx"})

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
    "float8_e8m0fnu": 23,
    "int2": 25,
    "uint2": 25,
}


@dataclass(frozen=True)
class _LoweringState:
    dequantize: Callable[..., Any] | None = None
    qdq: Callable[..., Any] | None = None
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
    *,
    dequantize: Callable[..., Any] | None = None,
    qdq: Callable[..., Any] | None = None,
    mode: str = "default",
) -> Generator[None]:
    """Configure trace-time lowering hooks or plain ONNX export mode."""
    if type(mode) is not str or mode not in _VALID_LOWERING_MODES:
        msg = f"Unknown lowering mode {mode!r}; expected one of {sorted(_VALID_LOWERING_MODES)}"
        raise ValueError(msg)
    if dequantize is not None and not callable(dequantize):
        msg = "lowering_context dequantize hook must be callable or None"
        raise TypeError(msg)
    if qdq is not None and not callable(qdq):
        msg = "lowering_context qdq hook must be callable or None"
        raise TypeError(msg)
    if mode == "plain_onnx" and qdq is not None:
        msg = "mode='plain_onnx' cannot be combined with a custom qdq hook"
        raise ValueError(msg)
    token = _LOWERING_STATE.set(
        _LoweringState(dequantize=dequantize, qdq=qdq, mode=mode)
    )
    try:
        yield
    finally:
        _LOWERING_STATE.reset(token)


def onnx_lowering_params(
    encoding: Encoding,
    ndim: int,
    *,
    rounding: str = "nearest",
) -> tuple[bool, int | None, int | None, tuple[int, ...]]:
    """Determine ONNX export eligibility and canonical ``(axis, block_size, squeeze_axes)``."""
    if rounding != "nearest" or len(encoding.scales) != 1:
        return False, None, None, ()
    fmt = encoding.format
    if isinstance(fmt, IntFormat):
        if fmt.bits not in _POWER_OF_TWO_INT_BITS:
            return False, None, None, ()
    elif not isinstance(fmt, FloatFormat):
        return False, None, None, ()

    gran = encoding.scales[0].granularity
    if isinstance(gran, Tensor):
        if gran.reduce_axes is None:
            return True, None, None, ()
        return False, None, None, ()
    if isinstance(gran, Channel):
        if len(gran.reduce_axes) != ndim - 1:
            return False, None, None, ()
        norm_reduce = tuple(sorted(ndim + ax for ax in gran.reduce_axes))
        if any(ax < 0 for ax in norm_reduce):
            return False, None, None, ()
        kept = [i for i in range(ndim) if i not in set(norm_reduce)]
        return True, kept[0], None, norm_reduce
    if isinstance(gran, Block):
        if gran.reduce_axes:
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
        return jnp.reshape(arr, ())
    if isinstance(gran, Channel):
        return jnp.squeeze(arr, axis=squeeze_axes) if squeeze_axes else arr
    return arr


def _onnx_shapes_match(
    encoding: Encoding,
    logical_shape: tuple[int, ...],
    scale: Array,
    zero_point: Array | None,
) -> bool:
    gran = encoding.scales[0].granularity
    if isinstance(gran, Tensor) and gran.reduce_axes is None:
        return scale.size == 1 and (zero_point is None or zero_point.size == 1)
    try:
        view = compute_blocked_view(gran, logical_shape)
    except ValueError:
        return False
    if tuple(scale.shape) != view.scale_shape:
        return False
    return zero_point is None or tuple(zero_point.shape) == view.scale_shape


def _prepare_onnx_lowering(
    encoding: Encoding,
    logical_shape: tuple[int, ...],
    scale: Array,
    zero_point: Array | None,
    *,
    rounding: str = "nearest",
) -> tuple[Array, Array | None, int | None, int | None] | None:
    """Return ONNX-canonical ``(scale, zero_point, axis, block_size)`` when export-eligible, else ``None``."""
    eligible, axis, block_size, squeeze_axes = onnx_lowering_params(
        encoding,
        len(logical_shape),
        rounding=rounding,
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


def _from_onnx_canonical(
    x_shape: tuple[int, ...],
    expected_code_dtype: jnp.dtype[Any],
    scale: Array,
    zero_point: Array | None,
    *,
    axis: int | None,
    block_size: int | None,
) -> tuple[Tensor | Channel | Block | None, Array, Array | None]:
    ndim = len(x_shape)
    if zero_point is not None:
        if tuple(zero_point.shape) != tuple(scale.shape):
            msg = f"zero_point shape {tuple(zero_point.shape)} must match scale shape {tuple(scale.shape)}"
            raise ValueError(msg)
        if zero_point.dtype != expected_code_dtype:
            msg = f"zero_point dtype {zero_point.dtype} must match code dtype {expected_code_dtype}"
            raise ValueError(msg)

    if axis is None and block_size is None:
        if tuple(scale.shape) != ():
            msg = f"Per-tensor ONNX scale must be a 0D scalar (), got shape {tuple(scale.shape)}"
            raise ValueError(msg)
        target_shape = (1,) * ndim
        s_kd = jnp.reshape(scale, target_shape)
        zp_kd = None if zero_point is None else jnp.reshape(zero_point, target_shape)
        return Tensor(reduce_axes=None), s_kd, zp_kd

    if axis is None:
        msg = "block_size requires a non-None axis"
        raise ValueError(msg)
    if type(axis) is not int or not (0 <= axis < ndim):
        msg = f"axis must satisfy 0 <= axis < ndim ({ndim}), got {axis!r}"
        raise ValueError(msg)

    if block_size is None:
        expected_s_shape = (x_shape[axis],)
        if tuple(scale.shape) != expected_s_shape:
            msg = f"Per-channel ONNX scale must have 1D shape {expected_s_shape} for axis={axis}, got {tuple(scale.shape)}"
            raise ValueError(msg)
        if ndim == 1:
            return None, scale, zero_point
        target_shape = tuple(x_shape[axis] if i == axis else 1 for i in range(ndim))
        reduce_axes = tuple(i - ndim for i in range(ndim) if i != axis)
        s_kd = jnp.reshape(scale, target_shape)
        zp_kd = None if zero_point is None else jnp.reshape(zero_point, target_shape)
        return Channel(reduce_axes=reduce_axes), s_kd, zp_kd

    if type(block_size) is not int or block_size < 2:
        msg = f"block_size must be an int >= 2, got {block_size!r}"
        raise ValueError(msg)
    blk = Block(axis=axis - ndim, size=block_size)
    view = compute_blocked_view(blk, x_shape)
    if tuple(scale.shape) != view.scale_shape:
        msg = f"Blockwise ONNX scale must have shape {view.scale_shape}, got {tuple(scale.shape)}"
        raise ValueError(msg)
    return blk, scale, zero_point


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
    if state.dequantize is not None:
        return state.dequantize(
            codes,
            scale,
            zero_point,
            axis=axis,
            block_size=block_size,
            out_dtype=out_dtype,
        )

    out_dtype_name = normalize_float_dtype_name(out_dtype)
    fmt = formats.from_native_dtype(codes.dtype.name)
    gran, s_kd, zp_kd = _from_onnx_canonical(
        tuple(codes.shape),
        jnp.dtype(codes.dtype),
        scale,
        zero_point,
        axis=axis,
        block_size=block_size,
    )
    check_gran = Tensor() if gran is None else gran
    enc = Encoding(fmt, (ScaleLevel(check_gran, scale.dtype.name, zero_point is None),))

    if state.mode == "plain_onnx" and scale.dtype == _E8M0_DTYPE:
        q_f32 = fmt.decode(codes)
        scale_f32 = s_kd.astype(jnp.float32)
        if isinstance(gran, Block):
            view = compute_blocked_view(gran, codes.shape)
            q_view = q_f32.reshape(view.x_view_shape)
            s_view = scale_f32.reshape(view.scale_view_shape)
            return (
                (q_view * s_view).reshape(codes.shape).astype(jnp.dtype(out_dtype_name))
            )
        return (q_f32 * scale_f32).astype(jnp.dtype(out_dtype_name))

    if gran is None:
        q_f32 = fmt.decode(codes)
        scale_view = None if scale.dtype == _E8M0_DTYPE else s_kd.astype(jnp.float32)
        zp_view = None if zp_kd is None else zp_kd.astype(jnp.float32)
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
    if state.qdq is not None:
        return state.qdq(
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
        )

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
    )
    check_gran = Tensor() if gran is None else gran
    enc = Encoding(fmt, (ScaleLevel(check_gran, scale.dtype.name, zero_point is None),))
    spec = QSpec(enc, fixed, rounding="nearest", estimator=estimator)

    if state.mode == "plain_onnx" and (fmt.is_floating or scale.dtype == _E8M0_DTYPE):
        x_f32 = x.astype(jnp.float32)
        scale_f32 = s_kd.astype(jnp.float32)
        if isinstance(gran, Block):
            view = compute_blocked_view(gran, x.shape)
            x_view = x_f32.reshape(view.x_view_shape)
            s_view = scale_f32.reshape(view.scale_view_shape)
        else:
            x_view = x_f32
            s_view = scale_f32

        if scale.dtype == _E8M0_DTYPE:
            # Guard XLA CPU DAZ/FTZ flushing of E8M0 0x00 (2^-127 -> 0.0) without emitting BitCast.
            safe_s = jnp.where(s_view == jnp.float32(0.0), jnp.float32(1.0), s_view)
            v = x_view / safe_s
        else:
            v = x_view / s_view
        if fmt.is_floating:
            assert isinstance(fmt, FloatFormat)
            clamped = _hard_clip(v, jnp.float32(qmin), jnp.float32(qmax))
            v_clamped = (
                clamped if not fmt.has_inf else jnp.where(jnp.isfinite(v), clamped, v)
            )
            if not fmt.has_nan:
                v_safe = jnp.where(jnp.isnan(v_clamped), jnp.float32(0.0), v_clamped)
                q_f32 = v_safe.astype(jnp.dtype(code_dtype)).astype(jnp.float32)
                q_f32 = jnp.where(jnp.isnan(v_clamped), v_clamped, q_f32)
            else:
                q_f32 = v_clamped.astype(jnp.dtype(code_dtype)).astype(jnp.float32)
        else:
            q_f32 = fmt.quantize_elements(v, "nearest", None)
        return (q_f32 * s_view).reshape(x.shape).astype(jnp.dtype(out_dtype_name))

    if gran is None:
        x_f32 = x.astype(jnp.float32)
        scale_view = None if scale.dtype == _E8M0_DTYPE else s_kd.astype(jnp.float32)
        zp_f32 = None if zp_kd is None else zp_kd.astype(jnp.float32)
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


__all__ = [
    "MIN_ONNX_OPSET",
    "dequantize_linear",
    "lowering_context",
    "onnx_lowering_params",
    "quantize_dequantize_linear",
    "to_onnx_canonical_param",
]
