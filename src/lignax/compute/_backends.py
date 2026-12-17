"""QuantizeContext implementations, Sylvester RHT, contracting padding, and GEMM backend executors."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from lignax import formats, numerics, rounding
from lignax.compute._capabilities import (
    _block_alignment_error,
    _check_hardware_lowering,
    _compute_contracting_pad,
    _resolve_target_device,
)
from lignax.compute._policy import (
    _FP8_CONTRACTING_ALIGNMENT,
    BackendName,
    GemmClassification,
    GemmRole,
    GemmSpec,
    HighPrecisionPass,
    OperandSpec,
    PassSpec,
    ShardAxes,
    _axis_block_size,
    _derive_role_key,
    classify_gemm_operands,
)
from lignax.errors import ComputeCompatibilityError
from lignax.formats import CodebookFormat, FloatFormat, Format
from lignax.qarray import QArray
from lignax.rounding import (
    _E8M0_DTYPE,
    _canonicalize_zero_f32,
    _validate_rounding,
)
from lignax.spec import Block2D, Channel, Encoding, Tensor

if TYPE_CHECKING:
    from jax import Array
    from jax.typing import DTypeLike


# ---------------------------------------------------------------------------
# QuantizeContext Implementations
# ---------------------------------------------------------------------------


def _resolve_format(fmt: Format | str) -> Format:
    if isinstance(fmt, str):
        return formats.get(fmt)
    return fmt


class _BaseQuantizeContext:
    is_native: bool

    def quantize(
        self,
        x_scaled: Array,
        fmt: Format | str,
        *,
        rounding: str = "nearest",
        key: Array | None = None,
    ) -> Array:
        _validate_rounding(rounding, key)
        fmt_obj = _resolve_format(fmt)
        if (
            self.is_native
            and rounding == "nearest"
            and isinstance(fmt_obj, FloatFormat)
        ):
            return fmt_obj.encode(x_scaled)
        if isinstance(fmt_obj, CodebookFormat):
            return fmt_obj._encode_scaled(x_scaled.astype(jnp.float32), rounding, key)
        q = fmt_obj.quantize_elements(x_scaled, rounding, key)
        if not fmt_obj.is_floating:
            q = _canonicalize_zero_f32(q)
        return fmt_obj.encode(q)

    def decode(self, codes: Array, fmt: Format | str) -> Array:
        fmt_obj = _resolve_format(fmt)
        if self.is_native and isinstance(fmt_obj, FloatFormat):
            return jax.lax.optimization_barrier(codes).astype(jnp.float32)
        return fmt_obj.decode(codes)


class _NativeQuantizeContext(_BaseQuantizeContext):
    is_native: bool = True


class _EmulatedQuantizeContext(_BaseQuantizeContext):
    is_native: bool = False


_NATIVE_CTX = _NativeQuantizeContext()
_EMULATED_CTX = _EmulatedQuantizeContext()


def _get_quantize_context(backend: BackendName) -> _BaseQuantizeContext:
    return _NATIVE_CTX if backend == "native" else _EMULATED_CTX


# ---------------------------------------------------------------------------
# Sylvester Hadamard Transform (Local Contracting-Axis RHT)
# ---------------------------------------------------------------------------

_SYLVESTER_PM1_CACHE: dict[int, np.ndarray] = {}


def _sylvester_pm1(d: int) -> np.ndarray:
    """Return cached unnormalized +-1 Sylvester Hadamard matrix of order ``d``."""
    cached = _SYLVESTER_PM1_CACHE.get(d)
    if cached is not None:
        return cached
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < d:
        h = np.block([[h, h], [h, -h]])
    h.flags.writeable = False
    _SYLVESTER_PM1_CACHE[d] = h
    return h


def _draw_rht_signs(k_rht: Array, block_size: int) -> Array:
    bits = rounding._stochastic_bits_u32(k_rht, (block_size,))
    return jnp.where(
        (bits & jnp.uint32(1)) == jnp.uint32(0), jnp.float32(1.0), jnp.float32(-1.0)
    )


def _apply_rht_operand(
    x_canon: Array,
    signs_f32: Array,
    block_size: int,
    *,
    is_native: bool,
) -> Array:
    """Apply ``(x_blk * signs) @ H_d`` along canonical contracting axis -1."""
    b_flat, free_dim, k_flat = x_canon.shape
    x_blk = x_canon.reshape((b_flat, free_dim, k_flat // block_size, block_size))
    h_pm1 = _sylvester_pm1(block_size)
    inv_sqrt_d = np.float32(1.0 / math.sqrt(block_size))

    if is_native and x_canon.dtype in (jnp.bfloat16, jnp.float16):
        dt = x_canon.dtype
        # Fold +-1 signs into the tiny (d, d) Hadamard matrix to avoid materializing a full
        # signed copy of x_canon (bit-exact since +-1 scaling has zero rounding error).
        h_signed = jnp.asarray(h_pm1, dtype=dt) * signs_f32.astype(dt)[:, None]
        y_f32 = jax.lax.dot_general(
            x_blk,
            h_signed,
            (((3,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        return (y_f32 * jnp.float32(inv_sqrt_d)).reshape(x_canon.shape)

    h_signed_f32 = (
        jnp.asarray(h_pm1 * inv_sqrt_d, dtype=jnp.float32) * signs_f32[:, None]
    )
    y_f32 = jax.lax.dot_general(
        x_blk.astype(jnp.float32),
        h_signed_f32,
        (((3,), (0,)), ((), ())),
        precision=jax.lax.Precision.HIGHEST,
        preferred_element_type=jnp.float32,
    )
    return y_f32.reshape(x_canon.shape)


# ---------------------------------------------------------------------------
# Contracting-Axis Padding & Pre-Quantized QArray Handling
# ---------------------------------------------------------------------------


def _pad_float_operand(x_canon: Array, pad_k: int, *, pad_free: int = 0) -> Array:
    if not (pad_k or pad_free):
        return x_canon
    prefix = ((0, 0),) * (x_canon.ndim - 2)
    return jnp.pad(x_canon, (*prefix, (0, pad_free), (0, pad_k)))


def _pad_native_qarray_contracting(
    q: QArray,
    pad_k: int,
    *,
    gemm: str,
) -> QArray:
    """Zero-pad an unpacked symmetric FloatFormat canonical QArray along contracting axis -1."""
    if pad_k == 0:
        return q
    enc = q.encoding
    inner = enc.scales[0]
    if not isinstance(enc.format, FloatFormat) or not inner.symmetric:
        raise ComputeCompatibilityError(
            "native",
            gemm,
            "native contracting padding on a pre-quantized QArray requires a symmetric FloatFormat",
        )
    q_blk = _axis_block_size(enc, -1)
    k_flat = q.values.shape[-1]
    if type(k_flat) is not int or k_flat % q_blk != 0 or pad_k % q_blk != 0:
        raise ComputeCompatibilityError(
            "native",
            gemm,
            f"pre-quantized QArray contracting dim {k_flat} and pad {pad_k} must be "
            f"multiples of QArray block size {q_blk}",
        )
    vals_pad = jnp.pad(q.values, ((0, 0), (0, 0), (0, pad_k)))
    gran = inner.granularity
    if isinstance(gran, (Tensor, Channel)):
        scale_pad = q.scale
    else:
        pad_blocks = pad_k // q_blk
        if q.scale.dtype == _E8M0_DTYPE:
            pad_val = jax.lax.bitcast_convert_type(jnp.uint8(0), jnp.float8_e8m0fnu)
        else:
            pad_val = jnp.asarray(1.0, dtype=q.scale.dtype)
        scale_pad = jnp.pad(
            q.scale, ((0, 0), (0, 0), (0, pad_blocks)), constant_values=pad_val
        )
    return QArray(
        values=vals_pad,
        scale=scale_pad,
        zero_point=None,
        global_scale=q.global_scale,
        encoding=enc,
        compute_dtype=q.compute_dtype,
        packed=False,
        pad_last=0,
    )


def _dequantize_canonical_qarray(q: QArray, out_dtype: DTypeLike) -> Array:
    """Dequantize a canonical QArray directly via numerics.dequantize (zero export_ops leakage)."""
    return numerics.dequantize(
        q.values,
        q.scale,
        q.zero_point,
        encoding=q.encoding,
        out_dtype=out_dtype,
        global_scale=q.global_scale,
    )


def _expand_block2d_scale(q: QArray) -> Array:
    gran = q.encoding.scales[0].granularity
    if isinstance(gran, Block2D):
        free_blk = _axis_block_size(q.encoding, -2)
        return jnp.repeat(q.scale, free_blk, axis=-2)
    return q.scale


# ---------------------------------------------------------------------------
# Backend GEMM Executors
# ---------------------------------------------------------------------------


def _exec_high_precision(
    lhs_canon: Array,
    rhs_canon: Array,
    *,
    preferred_element_type: DTypeLike,
    precision: Any = None,
) -> Array:
    return jax.lax.dot_general(
        lhs_canon,
        rhs_canon,
        (((2,), (2,)), ((0,), (0,))),
        precision=precision,
        preferred_element_type=preferred_element_type,
    )


def _rescale_product(out: Array, lhs: Array | None, rhs: Array | None) -> Array:
    """Apply the two outer scales after restoring any coalesced rows."""
    if lhs is None:
        return out if rhs is None else out * rhs.astype(jnp.float32)
    if rhs is None:
        return out * lhs.astype(jnp.float32)
    left = lhs.astype(jnp.float32)
    right = rhs.astype(jnp.float32)
    if right.ndim >= 2:
        right = jnp.swapaxes(right, -2, -1)
    # Combine scales above and below one before scaling the accumulator.
    # This avoids overflow for opposite extremes and keeps two tiny scales
    # separate when their product would flush to zero.
    first = jnp.minimum(left, 1) * jnp.maximum(right, 1)
    second = jnp.maximum(left, 1) * jnp.minimum(right, 1)
    return out * first * second


def _exec_xla_fp8(v_lhs: Array, v_rhs: Array) -> Array:
    """Accumulate raw FP8 products in FP32."""
    m_flat = v_lhs.shape[1]
    n_flat = v_rhs.shape[1]
    symbolic = type(m_flat) is not int or type(n_flat) is not int
    # Guard one-row or symbolic-free FP8 products against pre-0.12.1 cast elision.
    if symbolic or m_flat == 1 or n_flat == 1:
        v_lhs = jax.lax.optimization_barrier(v_lhs)
        v_rhs = jax.lax.optimization_barrier(v_rhs)
    # XLA skips its GPU GEMM rewrite below 100 combined input elements.
    # A short dot then multiplies FP8 codes in FP16 (even 448**2 overflows).
    k = v_lhs.shape[-1]
    if k == _FP8_CONTRACTING_ALIGNMENT and (symbolic or k * (m_flat + n_flat) < 100):
        v_lhs = _pad_float_operand(v_lhs, k)
        v_rhs = _pad_float_operand(v_rhs, k)
    return jax.lax.dot_general(
        v_lhs,
        v_rhs,
        (((2,), (2,)), ((0,), (0,))),
        # A float32 output alone still permits reduced-precision accumulation.
        precision=jax.lax.Precision.HIGHEST,
        preferred_element_type=jnp.float32,
    )


def _exec_scaled_matmul(v_lhs: Array, s_lhs: Array, q_rhs: QArray) -> Array:
    return jax.nn.scaled_matmul(
        v_lhs,
        q_rhs.values,
        s_lhs,
        _expand_block2d_scale(q_rhs),
        preferred_element_type=jnp.float32,
    )


def _exec_emulated(
    lhs_q_or_arr: QArray | Array,
    rhs_q_or_arr: QArray | Array,
) -> Array:
    lhs_f32 = (
        _dequantize_canonical_qarray(lhs_q_or_arr, jnp.float32)
        if isinstance(lhs_q_or_arr, QArray)
        else lhs_q_or_arr.astype(jnp.float32)
    )
    rhs_f32 = (
        _dequantize_canonical_qarray(rhs_q_or_arr, jnp.float32)
        if isinstance(rhs_q_or_arr, QArray)
        else rhs_q_or_arr.astype(jnp.float32)
    )
    return jax.lax.dot_general(
        lhs_f32,
        rhs_f32,
        (((2,), (2,)), ((0,), (0,))),
        precision=jax.lax.Precision.HIGHEST,
        preferred_element_type=jnp.float32,
    )


# ---------------------------------------------------------------------------
# Single Canonical GEMM Execution Entry Point & Shared Prep Helpers
# ---------------------------------------------------------------------------


def _validate_free_axis(
    op: HighPrecisionPass | OperandSpec | Encoding,
    free_dim: Any,
    *,
    backend: str,
    gemm: str,
    side: str,
) -> None:
    error = _block_alignment_error(op, free_dim, axis=-2)
    if error is not None:
        raise ComputeCompatibilityError(backend, gemm, f"{side} {error}")


def _resolve_and_classify_pass(
    pass_spec: GemmSpec,
    lhs_in: Array | QArray,
    rhs_in: Array | QArray,
    *,
    gemm: GemmRole,
    backend: BackendName,
    require_hardware: bool,
) -> tuple[
    HighPrecisionPass | OperandSpec | Encoding,
    HighPrecisionPass | OperandSpec | Encoding,
    GemmClassification,
]:
    lhs_is_q = isinstance(lhs_in, QArray)
    rhs_is_q = isinstance(rhs_in, QArray)
    if pass_spec.rht is not None and (lhs_is_q or rhs_is_q):
        raise ComputeCompatibilityError(
            backend,
            gemm,
            "online RHT cannot be used on a pass consuming a frozen QArray",
        )
    lhs_desc: HighPrecisionPass | OperandSpec | Encoding = (
        pass_spec.lhs
        if (not lhs_is_q or isinstance(pass_spec.lhs, HighPrecisionPass))
        else lhs_in.encoding
    )
    rhs_desc: HighPrecisionPass | OperandSpec | Encoding = (
        pass_spec.rhs
        if (not rhs_is_q or isinstance(pass_spec.rhs, HighPrecisionPass))
        else rhs_in.encoding
    )
    cls = classify_gemm_operands(lhs_desc, rhs_desc, backend)
    if cls.lowering == "unsupported":
        raise ComputeCompatibilityError(
            backend, gemm, cls.reason or "unsupported operand configuration"
        )
    if require_hardware and cls.lowering in ("xla_fp8", "scaled_matmul"):
        device = _resolve_target_device(lhs_in, rhs_in, gemm=gemm)
        _check_hardware_lowering(
            cls.lowering, cls.scaled_matmul_format, device, gemm=gemm
        )
    return lhs_desc, rhs_desc, cls


def _prepare_operand_3d(
    op_in: Array | QArray,
    pass_slot: OperandSpec,
    *,
    pad_k: int,
    backend: BackendName,
    gemm: str,
) -> Array | QArray:
    if isinstance(op_in, QArray):
        if backend == "native" and not isinstance(pass_slot, HighPrecisionPass):
            return _pad_native_qarray_contracting(op_in, pad_k, gemm=gemm)
        op_in = _dequantize_canonical_qarray(op_in, jnp.float32)
    return _pad_float_operand(op_in, pad_k)


def _quantize_prepared_3d(
    op_work: Array | QArray,
    pass_slot: OperandSpec,
    *,
    orig_is_q: bool,
    ctx: _BaseQuantizeContext,
    gemm: GemmRole,
    role: Literal["lhs_sr", "rhs_sr"],
    key: Array | None,
    shard_axes: ShardAxes | None,
) -> QArray | Array:
    if isinstance(pass_slot, HighPrecisionPass) or orig_is_q:
        return op_work
    assert not isinstance(op_work, QArray)
    k_op = (
        _derive_role_key(key, gemm, role, shard_axes)
        if pass_slot.requires_key
        else None
    )
    return pass_slot.quantize_operand(op_work, key=k_op, ctx=ctx)


def _execute_canonical_gemm(
    lhs_in: Array | QArray,
    rhs_in: Array | QArray,
    *,
    pass_spec: PassSpec,
    gemm: GemmRole,
    backend: BackendName,
    pad_contracting: bool,
    preferred_element_type: DTypeLike,
    precision: Any = None,
    key: Array | None = None,
    shard_axes: ShardAxes | None = None,
    require_hardware: bool = False,
    return_lhs_xq: bool = False,
) -> tuple[Array, QArray | None]:
    """Execute one canonical ``(B_flat, Free, Contracting)`` GEMM pass."""
    if backend == "emulated" and require_hardware:
        msg = "require_hardware=True cannot be combined with backend='emulated'"
        raise ValueError(msg)

    lhs_is_q = isinstance(lhs_in, QArray)
    rhs_is_q = isinstance(rhs_in, QArray)

    # Full-pass HIGH_PRECISION: dequantize any QArray directly via numerics.dequantize.
    if isinstance(pass_spec, HighPrecisionPass):
        lhs_arr = (
            _dequantize_canonical_qarray(lhs_in, preferred_element_type)
            if lhs_is_q
            else lhs_in
        )
        rhs_arr = (
            _dequantize_canonical_qarray(rhs_in, preferred_element_type)
            if rhs_is_q
            else rhs_in
        )
        out = _exec_high_precision(
            lhs_arr,
            rhs_arr,
            preferred_element_type=preferred_element_type,
            precision=precision,
        )
        return out, None

    assert isinstance(pass_spec, GemmSpec)
    lhs_desc, rhs_desc, cls = _resolve_and_classify_pass(
        pass_spec,
        lhs_in,
        rhs_in,
        gemm=gemm,
        backend=backend,
        require_hardware=require_hardware,
    )

    lhs_shape = lhs_in.values.shape if lhs_is_q else lhs_in.shape
    rhs_shape = rhs_in.values.shape if rhs_is_q else rhs_in.shape
    m_flat, k_flat = lhs_shape[1], lhs_shape[2]
    n_flat = rhs_shape[1]

    pad_k = _compute_contracting_pad(
        k_flat,
        lhs_desc,
        rhs_desc,
        pass_spec.rht,
        cls,
        pad_contracting=pad_contracting,
        backend=backend,
        gemm=gemm,
    )
    _validate_free_axis(lhs_desc, m_flat, backend=backend, gemm=gemm, side="lhs")
    _validate_free_axis(rhs_desc, n_flat, backend=backend, gemm=gemm, side="rhs")

    lhs_work = _prepare_operand_3d(
        lhs_in, pass_spec.lhs, pad_k=pad_k, backend=backend, gemm=gemm
    )
    rhs_work = _prepare_operand_3d(
        rhs_in, pass_spec.rhs, pad_k=pad_k, backend=backend, gemm=gemm
    )

    if cls.lowering == "high_precision":
        assert not isinstance(lhs_work, QArray) and not isinstance(rhs_work, QArray)
        out = _exec_high_precision(
            lhs_work,
            rhs_work,
            preferred_element_type=preferred_element_type,
            precision=jax.lax.Precision.HIGHEST if backend == "emulated" else precision,
        )
        return out, None

    ctx = _get_quantize_context(backend)

    # Optional symmetric contracting-axis Sylvester RHT (shared random +-1 signs).
    if pass_spec.rht is not None:
        assert not isinstance(lhs_work, QArray) and not isinstance(rhs_work, QArray)
        k_rht = _derive_role_key(key, gemm, "rht", shard_axes)
        signs = _draw_rht_signs(k_rht, pass_spec.rht.block_size)
        lhs_work = _apply_rht_operand(
            lhs_work, signs, pass_spec.rht.block_size, is_native=ctx.is_native
        )
        rhs_work = _apply_rht_operand(
            rhs_work, signs, pass_spec.rht.block_size, is_native=ctx.is_native
        )

    lhs_exec = _quantize_prepared_3d(
        lhs_work,
        pass_spec.lhs,
        orig_is_q=lhs_is_q,
        ctx=ctx,
        gemm=gemm,
        role="lhs_sr",
        key=key,
        shard_axes=shard_axes,
    )
    rhs_exec = _quantize_prepared_3d(
        rhs_work,
        pass_spec.rhs,
        orig_is_q=rhs_is_q,
        ctx=ctx,
        gemm=gemm,
        role="rhs_sr",
        key=key,
        shard_axes=shard_axes,
    )

    if cls.lowering == "xla_fp8":
        assert isinstance(lhs_exec, QArray) and isinstance(rhs_exec, QArray)
        out = _exec_xla_fp8(lhs_exec.values, rhs_exec.values)
        out = _rescale_product(out, lhs_exec.scale, rhs_exec.scale)
    elif cls.lowering == "scaled_matmul":
        assert isinstance(lhs_exec, QArray) and isinstance(rhs_exec, QArray)
        out = _exec_scaled_matmul(
            lhs_exec.values,
            _expand_block2d_scale(lhs_exec),
            rhs_exec,
        )
        out = _rescale_product(out, lhs_exec.global_scale, rhs_exec.global_scale)
    else:
        out = _exec_emulated(lhs_exec, rhs_exec)

    cached_xq = lhs_exec if (return_lhs_xq and isinstance(lhs_exec, QArray)) else None
    return out.astype(preferred_element_type), cached_xq
