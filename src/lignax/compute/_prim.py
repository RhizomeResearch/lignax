"""Internal JAX primitives for canonical 3-GEMM execution, vmap coalescing, and reverse-mode AD."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax
import jax.core
import jax.extend.core
import jax.numpy as jnp
from jax.interpreters import ad, batching, mlir

try:
    from jax._src import dispatch as _jax_dispatch
except ImportError:  # pragma: no cover
    _jax_dispatch = None

from lignax import numerics
from lignax.compute._backends import (
    _apply_rht_operand,
    _compute_contracting_pad,
    _dequantize_canonical_qarray,
    _draw_rht_signs,
    _exec_emulated,
    _exec_high_precision,
    _exec_xla_fp8,
    _execute_canonical_gemm,
    _expand_block2d_scale,
    _get_quantize_context,
    _pad_native_qarray_contracting,
    _prepare_operand_3d,
    _quantize_prepared_3d,
    _resolve_and_classify_pass,
    _validate_free_axis_block2d,
)
from lignax.compute._policy import (
    BackendName,
    GemmRole,
    GemmSpec,
    HighPrecisionPass,
    PassSpec,
    ShardAxes,
    VmapAxesMode,
    _block2d_free_and_contract_sizes,
    _derive_role_key,
    _prod_dims,
)
from lignax.errors import ComputeCompatibilityError
from lignax.qarray import QArray
from lignax.spec import Block2D, Encoding

if TYPE_CHECKING:
    from jax import Array


# ---------------------------------------------------------------------------
# Sub-byte Residual Widening & Static Leaf Packing Descriptors
# ---------------------------------------------------------------------------

_BYTE_DTYPES: dict[str, str] = {
    "int2": "int8",
    "uint2": "uint8",
    "int4": "int8",
    "uint4": "uint8",
    "float4_e2m1fn": "float8_e4m3fn",
}


def _to_whole_bytes(arr: Array) -> Array:
    """Widen sub-byte arrays to whole-byte dtypes so CUDA lax.scan can stack residuals."""
    target = _BYTE_DTYPES.get(arr.dtype.name)
    return arr if target is None else arr.astype(jnp.dtype(target))


def _from_whole_bytes(arr: Array, native_dtype: str) -> Array:
    dt = jnp.dtype(native_dtype)
    return arr if arr.dtype == dt else arr.astype(dt)


@dataclass(frozen=True)
class _OperandLeafSpec:
    """Static descriptor for packing an Array or compact QArray into flat primitive args."""

    is_qarray: bool = False
    encoding: Encoding | None = None
    compute_dtype: str = "float32"
    has_zp: bool = False
    has_gs: bool = False
    widened_subbyte: bool = False
    # When True, QArray is stored in its original (non-canonical) shape and must be
    # dequantized via numerics.dequantize before permuting into canonical (B_flat, Free, K).
    raw_qarray_perm: tuple[int, ...] = ()
    raw_qarray_b_ndim: int = 0
    raw_qarray_f_ndim: int = 0

    @property
    def num_leaves(self) -> int:
        if not self.is_qarray:
            return 1
        return 2 + int(self.has_zp) + int(self.has_gs)


@dataclass(frozen=True)
class _IndepBatchAxis:
    """Recorded independent vmap axis for non-coalesced adjoint transpose."""

    size: Any
    lhs_mapped: bool
    rhs_mapped: bool
    key_mapped: bool
    axis_name: Any
    spmd_name: Any


def _pack_operand(
    op: Array | QArray,
    *,
    widen_subbyte: bool = False,
    raw_qarray_perm: tuple[int, ...] = (),
    raw_qarray_b_ndim: int = 0,
    raw_qarray_f_ndim: int = 0,
) -> tuple[list[Array], _OperandLeafSpec]:
    if not isinstance(op, QArray):
        return [op], _OperandLeafSpec(is_qarray=False)
    has_zp = op.zero_point is not None
    has_gs = op.global_scale is not None
    vals = _to_whole_bytes(op.values) if widen_subbyte else op.values
    leaves: list[Array] = [vals, op.scale]
    if has_zp:
        zp = _to_whole_bytes(op.zero_point) if widen_subbyte else op.zero_point
        leaves.append(zp)
    if has_gs:
        leaves.append(op.global_scale)
    spec = _OperandLeafSpec(
        is_qarray=True,
        encoding=op.encoding,
        compute_dtype=op.compute_dtype,
        has_zp=has_zp,
        has_gs=has_gs,
        widened_subbyte=widen_subbyte,
        raw_qarray_perm=raw_qarray_perm,
        raw_qarray_b_ndim=raw_qarray_b_ndim,
        raw_qarray_f_ndim=raw_qarray_f_ndim,
    )
    return leaves, spec


def _unpack_operand(
    leaves: tuple[Array, ...] | list[Array],
    spec: _OperandLeafSpec,
) -> Array | QArray:
    if not spec.is_qarray:
        return leaves[0]
    assert spec.encoding is not None
    native_dt = spec.encoding.format.native_dtype
    idx = 0
    vals = leaves[idx]
    idx += 1
    if spec.widened_subbyte:
        vals = _from_whole_bytes(vals, native_dt)
    scale = leaves[idx]
    idx += 1
    zp: Array | None = None
    if spec.has_zp:
        zp = leaves[idx]
        idx += 1
        if spec.widened_subbyte:
            zp = _from_whole_bytes(zp, native_dt)
    gs: Array | None = None
    if spec.has_gs:
        gs = leaves[idx]
    return QArray(
        values=vals,
        scale=scale,
        zero_point=zp,
        global_scale=gs,
        encoding=spec.encoding,
        compute_dtype=spec.compute_dtype,
        packed=False,
        pad_last=0,
    )


def _materialize_raw_qarray_to_canon_f32(
    q: QArray,
    spec: _OperandLeafSpec,
    *,
    out_dtype: Any = jnp.float32,
) -> Array:
    """Dequantize an original-shape QArray via numerics.dequantize and canonicalize to (B, Free, K)."""
    arr = numerics.dequantize(
        q.values,
        q.scale,
        q.zero_point,
        encoding=q.encoding,
        out_dtype=out_dtype,
        global_scale=q.global_scale,
    )
    perm = spec.raw_qarray_perm
    if perm != tuple(range(arr.ndim)):
        arr = jnp.transpose(arr, perm)
    b_n = spec.raw_qarray_b_ndim
    f_n = spec.raw_qarray_f_ndim
    b_flat = _prod_dims(arr.shape[:b_n])
    f_flat = _prod_dims(arr.shape[b_n : b_n + f_n])
    k_flat = _prod_dims(arr.shape[b_n + f_n :])
    return arr.reshape((b_flat, f_flat, k_flat))


def _canonical_shape_of_operand(
    aval_or_arr: Any, spec: _OperandLeafSpec, batch_ndim: int = 0
) -> tuple[Any, Any, Any]:
    """Return canonical ``(B_flat, Free, Contracting)`` trailing 3D shape of an operand."""
    shape = aval_or_arr.shape[batch_ndim:]
    if spec.is_qarray and spec.raw_qarray_perm:
        perm_shape = tuple(shape[i] for i in spec.raw_qarray_perm)
        b_n = spec.raw_qarray_b_ndim
        f_n = spec.raw_qarray_f_ndim
        return (
            _prod_dims(perm_shape[:b_n]),
            _prod_dims(perm_shape[b_n : b_n + f_n]),
            _prod_dims(perm_shape[b_n + f_n :]),
        )
    return shape[0], shape[1], shape[2]


def _transpose_canonical_qarray(q: QArray) -> QArray:
    """Losslessly swap ``(Free, Contracting)`` on a transposition-invariant canonical QArray."""
    vals_t = jnp.swapaxes(q.values, -2, -1)
    scale_t = jnp.swapaxes(q.scale, -2, -1)
    return QArray(
        values=vals_t,
        scale=scale_t,
        zero_point=None,
        global_scale=q.global_scale,
        encoding=q.encoding,
        compute_dtype=q.compute_dtype,
        packed=False,
        pad_last=0,
    )


def _get_spmd_name(axis_data: Any) -> Any:
    spmd = getattr(axis_data, "spmd_name", None)
    if spmd is not None:
        return spmd
    return getattr(axis_data, "spmd_axis_name", None)


def _vmap_kwargs(axis_name: Any, spmd_name: Any) -> dict[str, Any]:
    kw: dict[str, Any] = {}
    if axis_name is not None and type(axis_name) is not object:
        kw["axis_name"] = axis_name
    if spmd_name is not None:
        kw["spmd_axis_name"] = spmd_name
    return kw


def _is_bdim_mapped(bd: Any) -> bool:
    return type(bd) is int


def _move_batch_leaves(
    leaves: tuple[Array, ...],
    bdims: tuple[Any, ...],
    batch_size: Any,
    *,
    mapped: bool,
) -> tuple[Array, ...]:
    if not mapped:
        return leaves
    moved: list[Array] = []
    for arr, bd in zip(leaves, bdims, strict=True):
        if not _is_bdim_mapped(bd):
            moved.append(jnp.broadcast_to(arr[None, ...], (batch_size, *arr.shape)))
        else:
            moved.append(jnp.moveaxis(arr, bd, 0))
    return tuple(moved)


def _reshape_qarray_leading(
    q: QArray, new_prefix: tuple[Any, ...], old_prefix_ndim: int
) -> QArray:
    """Reshape leading ``old_prefix_ndim`` batch axes of every array leaf in ``q``."""
    return QArray(
        values=q.values.reshape((*new_prefix, *q.values.shape[old_prefix_ndim:])),
        scale=q.scale.reshape((*new_prefix, *q.scale.shape[old_prefix_ndim:])),
        zero_point=(
            None
            if q.zero_point is None
            else q.zero_point.reshape(
                (*new_prefix, *q.zero_point.shape[old_prefix_ndim:])
            )
        ),
        global_scale=(
            None
            if q.global_scale is None
            else q.global_scale.reshape(
                (*new_prefix, *q.global_scale.shape[old_prefix_ndim:])
            )
        ),
        encoding=q.encoding,
        compute_dtype=q.compute_dtype,
        packed=False,
        pad_last=0,
    )


def _dequantize_batched_qarray(
    q_batched: QArray,
    spec: _OperandLeafSpec,
    *,
    b_total: Any,
    n_c: int,
    out_dtype: Any,
) -> Array:
    """Flatten leading ``n_c`` axes to ``b_total`` and vmap-dequantize each lane to canonical 3D."""
    q_flat = _reshape_qarray_leading(q_batched, (b_total,), n_c)

    def _dq_one(q_one: QArray) -> Array:
        if spec.raw_qarray_perm:
            return _materialize_raw_qarray_to_canon_f32(
                q_one, spec, out_dtype=out_dtype
            )
        return _dequantize_canonical_qarray(q_one, out_dtype)

    return jax.vmap(_dq_one)(q_flat)


def _transpose_bwd_peer(
    peer_obj: Array | QArray,
    peer_spec: _OperandLeafSpec,
    *,
    dequantize_hp: bool,
    backend: BackendName,
    eff_pass: PassSpec,
    out_dt: Any,
) -> Array | QArray:
    """Prepare transposed peer operand ``(B, K, Free)`` for backward ``dgrad`` or ``wgrad``."""
    if not isinstance(peer_obj, QArray):
        return jnp.swapaxes(peer_obj, -2, -1)
    if (
        dequantize_hp
        or backend == "emulated"
        or isinstance(eff_pass, HighPrecisionPass)
    ):
        dq_dt = (
            out_dt
            if (dequantize_hp or isinstance(eff_pass, HighPrecisionPass))
            else jnp.float32
        )
        if peer_spec.raw_qarray_perm:
            canon = _materialize_raw_qarray_to_canon_f32(
                peer_obj, peer_spec, out_dtype=dq_dt
            )
        else:
            canon = _dequantize_canonical_qarray(peer_obj, dq_dt)
        return jnp.swapaxes(canon, -2, -1)
    return _transpose_canonical_qarray(peer_obj)


# ---------------------------------------------------------------------------
# Coalesced LHS GEMM Execution (Shared by Coalesced fprop and Coalesced dgrad)
# ---------------------------------------------------------------------------


def _execute_coalesced_lhs_gemm(
    lhs_batched: Array | QArray,
    rhs_unbatched: Array | QArray,
    *,
    lhs_spec: _OperandLeafSpec,
    rhs_spec: _OperandLeafSpec,
    coalesced_batch_dims: tuple[Any, ...],
    pass_spec: PassSpec,
    gemm: GemmRole,
    backend: BackendName,
    pad_contracting: bool,
    preferred_element_type: str,
    precision: Any,
    key: Array | None,
    shard_axes: ShardAxes | None,
    require_hardware: bool,
    return_lhs_xq: bool,
) -> tuple[Array, QArray | None]:
    """Execute one coalesced GEMM for batched ``lhs`` and unmapped ``rhs`` with per-example outer scales."""
    out_dt = jnp.dtype(preferred_element_type)
    b_total = _prod_dims(coalesced_batch_dims)
    n_c = len(coalesced_batch_dims)

    # Materialize any original-shape QArray (emulated or dequantize_hp) per example.
    if isinstance(lhs_batched, QArray) and lhs_spec.raw_qarray_perm:
        dq_dt = jnp.float32 if backend == "emulated" else out_dt
        lhs_4d: Array | QArray = _dequantize_batched_qarray(
            lhs_batched, lhs_spec, b_total=b_total, n_c=n_c, out_dtype=dq_dt
        )
        lhs_is_q = False
    elif isinstance(lhs_batched, QArray):
        lhs_4d = _reshape_qarray_leading(lhs_batched, (b_total,), n_c)
        lhs_is_q = True
    else:
        lhs_4d = lhs_batched.reshape((b_total, *lhs_batched.shape[n_c:]))
        lhs_is_q = False

    if isinstance(rhs_unbatched, QArray) and rhs_spec.raw_qarray_perm:
        dq_dt = jnp.float32 if backend == "emulated" else out_dt
        rhs_3d: Array | QArray = _materialize_raw_qarray_to_canon_f32(
            rhs_unbatched, rhs_spec, out_dtype=dq_dt
        )
        rhs_is_q = False
    else:
        rhs_3d = rhs_unbatched
        rhs_is_q = isinstance(rhs_unbatched, QArray)

    # High-precision pass: flatten (B_total, B_flat, T, K) -> (B_flat, B_total * T, K).
    if isinstance(pass_spec, HighPrecisionPass):
        lhs_f = (
            jax.vmap(lambda q: _dequantize_canonical_qarray(q, out_dt))(lhs_4d)
            if isinstance(lhs_4d, QArray)
            else lhs_4d
        )
        rhs_f = (
            _dequantize_canonical_qarray(rhs_3d, out_dt)
            if isinstance(rhs_3d, QArray)
            else rhs_3d
        )
        _, b_flat, t_dim, k_dim = lhs_f.shape
        n_dim = rhs_f.shape[1]
        lhs_flat = jnp.swapaxes(lhs_f, 0, 1).reshape((b_flat, b_total * t_dim, k_dim))
        out_flat = _exec_high_precision(
            lhs_flat, rhs_f, preferred_element_type=out_dt, precision=precision
        )
        out = jnp.swapaxes(
            out_flat.reshape((b_flat, b_total, t_dim, n_dim)), 0, 1
        ).reshape((*coalesced_batch_dims, b_flat, t_dim, n_dim))
        return out, None

    assert isinstance(pass_spec, GemmSpec)
    lhs_desc, rhs_desc, cls = _resolve_and_classify_pass(
        pass_spec,
        lhs_4d,
        rhs_3d,
        gemm=gemm,
        backend=backend,
        require_hardware=require_hardware,
    )

    lhs_shape4 = lhs_4d.values.shape if isinstance(lhs_4d, QArray) else lhs_4d.shape
    rhs_shape3 = rhs_3d.values.shape if isinstance(rhs_3d, QArray) else rhs_3d.shape
    _, b_flat, t_dim, k_dim = lhs_shape4
    _, n_dim, _ = rhs_shape3

    pad_k = _compute_contracting_pad(
        k_dim,
        lhs_desc,
        rhs_desc,
        pass_spec.rht,
        cls,
        pad_contracting=pad_contracting,
        backend=backend,
        gemm=gemm,
    )
    k_pad = k_dim + pad_k
    _validate_free_axis_block2d(rhs_desc, n_dim, backend=backend, gemm=gemm, side="rhs")

    # Per-example Block2D T-padding along free axis T when T % free_blk != 0.
    pad_t = 0
    if not isinstance(lhs_desc, HighPrecisionPass):
        lhs_enc = lhs_desc if isinstance(lhs_desc, Encoding) else lhs_desc.encoding
        lhs_gran = lhs_enc.scales[0].granularity
        if isinstance(lhs_gran, Block2D):
            free_blk, _ = _block2d_free_and_contract_sizes(lhs_gran)
            if type(t_dim) is not int or t_dim == 0:
                raise ComputeCompatibilityError(
                    backend,
                    gemm,
                    f"lhs Block2D requires positive concrete int T, got {t_dim!r}",
                )
            if t_dim % free_blk != 0:
                if lhs_is_q:
                    raise ComputeCompatibilityError(
                        backend,
                        gemm,
                        f"frozen QArray Block2D free axis {t_dim} is not divisible by {free_blk}",
                    )
                pad_t = (-t_dim) % free_blk
    t_pad = t_dim + pad_t

    # Prepare lhs_4d (dequantize QArray on emulated/HP; pad T and K) and rhs_3d.
    lhs_work: Array | QArray
    if isinstance(lhs_4d, QArray) and (
        backend == "emulated" or isinstance(pass_spec.lhs, HighPrecisionPass)
    ):
        lhs_dq = jax.vmap(lambda q: _dequantize_canonical_qarray(q, jnp.float32))(
            lhs_4d
        )
        lhs_work = (
            jnp.pad(lhs_dq, ((0, 0), (0, 0), (0, pad_t), (0, pad_k)))
            if (pad_t or pad_k)
            else lhs_dq
        )
        lhs_is_preq = False
    elif isinstance(lhs_4d, QArray):
        lhs_work = jax.vmap(
            lambda q: _pad_native_qarray_contracting(q, pad_k, gemm=gemm)
        )(lhs_4d)
        lhs_is_preq = True
    else:
        lhs_work = (
            jnp.pad(lhs_4d, ((0, 0), (0, 0), (0, pad_t), (0, pad_k)))
            if (pad_t or pad_k)
            else lhs_4d
        )
        lhs_is_preq = False

    rhs_work, rhs_is_preq = _prepare_operand_3d(
        rhs_3d, pass_spec.rhs, pad_k=pad_k, backend=backend, gemm=gemm
    )

    ctx = _get_quantize_context(backend)

    # Optional symmetric contracting-axis Sylvester RHT (shared random +-1 signs).
    if pass_spec.rht is not None:
        assert not isinstance(lhs_work, QArray) and not isinstance(rhs_work, QArray)
        k_rht = _derive_role_key(key, gemm, "rht", shard_axes)
        signs = _draw_rht_signs(k_rht, pass_spec.rht.block_size)
        lhs_work = _apply_rht_operand(
            lhs_work.reshape((b_total * b_flat, t_pad, k_pad)),
            signs,
            pass_spec.rht.block_size,
            is_native=ctx.is_native,
        ).reshape((b_total, b_flat, t_pad, k_pad))
        rhs_work = _apply_rht_operand(
            rhs_work, signs, pass_spec.rht.block_size, is_native=ctx.is_native
        )

    # Quantize rhs ONCE (unbatched) and lhs per example (lane-independent outer scales).
    rhs_exec = _quantize_prepared_3d(
        rhs_work,
        pass_spec.rhs,
        is_preq=rhs_is_preq,
        orig_is_q=rhs_is_q,
        ctx=ctx,
        gemm=gemm,
        role="rhs_sr",
        key=key,
        shard_axes=shard_axes,
    )

    lhs_exec_4d: QArray | Array
    if lhs_is_preq or isinstance(pass_spec.lhs, HighPrecisionPass) or lhs_is_q:
        lhs_exec_4d = lhs_work
    else:
        assert not isinstance(lhs_work, QArray)
        k_lhs = (
            _derive_role_key(key, gemm, "lhs_sr", shard_axes)
            if pass_spec.lhs.requires_key
            else None
        )
        lhs_exec_4d = jax.vmap(
            lambda x_i: pass_spec.lhs.quantize_operand(x_i, key=k_lhs, ctx=ctx)
        )(lhs_work)

    # Execute ONE single coalesced hardware GEMM over (B_flat, B_total * T_pad, K_pad).
    if cls.lowering == "xla_fp8":
        assert isinstance(lhs_exec_4d, QArray) and isinstance(rhs_exec, QArray)
        v_flat = jnp.swapaxes(lhs_exec_4d.values, 0, 1).reshape(
            (b_flat, b_total * t_pad, k_pad)
        )
        s4 = lhs_exec_4d.scale  # (B_total, s_b, s_m, 1)
        if s4.shape[2] == 1:
            # Per-example Tensor() outer scale: apply in (B_total, B_flat, T_pad, N) FP32 epilogue.
            q_lhs_flat = QArray(
                values=v_flat,
                scale=jnp.ones((1, 1, 1), dtype=jnp.float32),
                zero_point=None,
                global_scale=None,
                encoding=lhs_exec_4d.encoding,
                compute_dtype=lhs_exec_4d.compute_dtype,
                packed=False,
                pad_last=0,
            )
            out_f32_flat = _exec_xla_fp8(
                q_lhs_flat,
                rhs_exec,
                preferred_element_type=out_dt,
                return_f32=True,
                apply_lhs_scale=False,
            )
            out_4d = jnp.swapaxes(
                out_f32_flat.reshape((b_flat, b_total, t_pad, n_dim)), 0, 1
            )
            out_4d = (out_4d * s4.astype(jnp.float32)).astype(out_dt)
        else:
            # Rowwise Channel((-1,)) scale: flatten s4 to (B_flat, B_total * T_pad, 1).
            s_bcast = (
                jnp.broadcast_to(s4, (b_total, b_flat, t_pad, 1))
                if s4.shape[1] != b_flat
                else s4
            )
            s_flat = jnp.swapaxes(s_bcast, 0, 1).reshape((b_flat, b_total * t_pad, 1))
            q_lhs_flat = QArray(
                values=v_flat,
                scale=s_flat,
                zero_point=None,
                global_scale=None,
                encoding=lhs_exec_4d.encoding,
                compute_dtype=lhs_exec_4d.compute_dtype,
                packed=False,
                pad_last=0,
            )
            out_flat = _exec_xla_fp8(
                q_lhs_flat,
                rhs_exec,
                preferred_element_type=out_dt,
                return_f32=False,
                apply_lhs_scale=True,
            )
            out_4d = jnp.swapaxes(
                out_flat.reshape((b_flat, b_total, t_pad, n_dim)), 0, 1
            )
    elif cls.lowering == "scaled_matmul":
        assert isinstance(lhs_exec_4d, QArray) and isinstance(rhs_exec, QArray)
        v_flat = jnp.swapaxes(lhs_exec_4d.values, 0, 1).reshape(
            (b_flat, b_total * t_pad, k_pad)
        )
        s_exp_4d = jax.vmap(_expand_block2d_scale)(lhs_exec_4d)
        s_flat = jnp.swapaxes(s_exp_4d, 0, 1).reshape(
            (b_flat, b_total * t_pad, s_exp_4d.shape[-1])
        )
        s_rhs_exp = _expand_block2d_scale(rhs_exec)
        out_f32_flat = jax.nn.scaled_matmul(
            v_flat,
            rhs_exec.values,
            s_flat,
            s_rhs_exp,
            preferred_element_type=jnp.float32,
        )
        if rhs_exec.global_scale is not None:
            out_f32_flat = out_f32_flat * rhs_exec.global_scale.astype(jnp.float32)
        out_f32_4d = jnp.swapaxes(
            out_f32_flat.reshape((b_flat, b_total, t_pad, n_dim)), 0, 1
        )
        if lhs_exec_4d.global_scale is not None:
            out_f32_4d = out_f32_4d * lhs_exec_4d.global_scale.astype(jnp.float32)
        out_4d = out_f32_4d.astype(out_dt)
    else:
        # Emulated: honor vmap_axes="coalesce" identically with one FP32 GEMM over (B_flat, B_total * T_pad, K_pad).
        lhs_f32_4d = (
            jax.vmap(lambda q: _dequantize_canonical_qarray(q, jnp.float32))(
                lhs_exec_4d
            )
            if isinstance(lhs_exec_4d, QArray)
            else lhs_exec_4d.astype(jnp.float32)
        )
        lhs_f32_flat = jnp.swapaxes(lhs_f32_4d, 0, 1).reshape(
            (b_flat, b_total * t_pad, k_pad)
        )
        out_flat = _exec_emulated(
            lhs_f32_flat, rhs_exec, preferred_element_type=out_dt, return_f32=False
        )
        out_4d = jnp.swapaxes(out_flat.reshape((b_flat, b_total, t_pad, n_dim)), 0, 1)

    if pad_t > 0:
        out_4d = out_4d[:, :, :t_dim, :]
    out = out_4d.reshape((*coalesced_batch_dims, b_flat, t_dim, n_dim))

    cached_xq = (
        _reshape_qarray_leading(lhs_exec_4d, coalesced_batch_dims, 1)
        if (return_lhs_xq and isinstance(lhs_exec_4d, QArray))
        else None
    )
    return out, cached_xq


# ---------------------------------------------------------------------------
# Primitive 1: compute_fprop_p
# ---------------------------------------------------------------------------

compute_fprop_p = jax.extend.core.Primitive("lignax_compute_fprop")
compute_fprop_p.multiple_results = True


def _split_fprop_args(
    args: tuple[Any, ...],
    lhs_spec: _OperandLeafSpec,
    rhs_spec: _OperandLeafSpec,
    has_key: bool,
) -> tuple[tuple[Any, ...], tuple[Any, ...], tuple[Any, ...]]:
    n_l = lhs_spec.num_leaves
    n_r = rhs_spec.num_leaves
    lhs_leaves = args[:n_l]
    rhs_leaves = args[n_l : n_l + n_r]
    key_leaves = args[n_l + n_r :] if has_key else ()
    return lhs_leaves, rhs_leaves, key_leaves


def _fprop_impl(
    *args: Array,
    lhs_spec: _OperandLeafSpec,
    rhs_spec: _OperandLeafSpec,
    has_key: bool,
    pass_spec: PassSpec,
    gemm: GemmRole,
    backend: BackendName,
    pad_contracting: bool,
    preferred_element_type: str,
    precision: Any,
    shard_axes: ShardAxes | None,
    require_hardware: bool,
    vmap_axes: VmapAxesMode,
    return_lhs_xq: bool,
    xq_spec: _OperandLeafSpec | None,
    coalesced_batch_dims: tuple[Any, ...],
) -> tuple[Array, ...]:
    del vmap_axes
    lhs_leaves, rhs_leaves, key_leaves = _split_fprop_args(
        args, lhs_spec, rhs_spec, has_key
    )
    lhs_obj = _unpack_operand(lhs_leaves, lhs_spec)
    rhs_obj = _unpack_operand(rhs_leaves, rhs_spec)
    key = key_leaves[0] if has_key else None

    if coalesced_batch_dims:
        out, cached_xq = _execute_coalesced_lhs_gemm(
            lhs_obj,
            rhs_obj,
            lhs_spec=lhs_spec,
            rhs_spec=rhs_spec,
            coalesced_batch_dims=coalesced_batch_dims,
            pass_spec=pass_spec,
            gemm=gemm,
            backend=backend,
            pad_contracting=pad_contracting,
            preferred_element_type=preferred_element_type,
            precision=precision,
            key=key,
            shard_axes=shard_axes,
            require_hardware=require_hardware,
            return_lhs_xq=return_lhs_xq,
        )
    else:
        out_dt = jnp.dtype(preferred_element_type)
        if isinstance(lhs_obj, QArray) and lhs_spec.raw_qarray_perm:
            dq_dt = jnp.float32 if backend == "emulated" else out_dt
            lhs_in: Array | QArray = _materialize_raw_qarray_to_canon_f32(
                lhs_obj, lhs_spec, out_dtype=dq_dt
            )
        else:
            lhs_in = lhs_obj
        if isinstance(rhs_obj, QArray) and rhs_spec.raw_qarray_perm:
            dq_dt = jnp.float32 if backend == "emulated" else out_dt
            rhs_in: Array | QArray = _materialize_raw_qarray_to_canon_f32(
                rhs_obj, rhs_spec, out_dtype=dq_dt
            )
        else:
            rhs_in = rhs_obj

        out, cached_xq = _execute_canonical_gemm(
            lhs_in,
            rhs_in,
            pass_spec=pass_spec,
            gemm=gemm,
            backend=backend,
            pad_contracting=pad_contracting,
            preferred_element_type=out_dt,
            precision=precision,
            key=key,
            shard_axes=shard_axes,
            require_hardware=require_hardware,
            return_lhs_xq=return_lhs_xq,
        )

    if not return_lhs_xq:
        return (out,)
    assert cached_xq is not None and xq_spec is not None
    xq_leaves, _ = _pack_operand(cached_xq, widen_subbyte=xq_spec.widened_subbyte)
    return (out, *xq_leaves)


def _union_manual_axis_type(
    avals: tuple[jax.core.ShapedArray, ...],
) -> tuple[Any, Any]:
    """Propagate varying manual axes (VMA) and mesh sharding across ``jax.shard_map(..., check_vma=True)``."""
    base_mat = None
    base_sharding = None
    varying: set[Any] = set()
    for aval in avals:
        mat = getattr(aval, "manual_axis_type", None)
        if mat is not None:
            v = getattr(mat, "varying", ())
            if v:
                if base_mat is None:
                    base_mat = mat
                    base_sharding = getattr(aval, "sharding", None)
                varying.update(v)
    if base_mat is None or not varying:
        return None, None
    return base_mat.update(varying=frozenset(varying)), base_sharding


def _shaped_array(
    shape: tuple[Any, ...],
    dtype: Any,
    avals: tuple[jax.core.ShapedArray, ...],
) -> jax.core.ShapedArray:
    mat, base_sharding = _union_manual_axis_type(avals)
    if mat is None:
        return jax.core.ShapedArray(shape, dtype)
    if base_sharding is not None:
        out_sharding = base_sharding.update(spec=(None,) * len(shape))
        return jax.core.ShapedArray(
            shape, dtype, sharding=out_sharding, manual_axis_type=mat
        )
    return jax.core.ShapedArray(shape, dtype, manual_axis_type=mat)


def _fprop_abstract_eval(
    *avals: jax.core.ShapedArray,
    lhs_spec: _OperandLeafSpec,
    rhs_spec: _OperandLeafSpec,
    has_key: bool,
    pass_spec: PassSpec,
    gemm: GemmRole,
    backend: BackendName,
    pad_contracting: bool,
    preferred_element_type: str,
    precision: Any,
    shard_axes: ShardAxes | None,
    require_hardware: bool,
    vmap_axes: VmapAxesMode,
    return_lhs_xq: bool,
    xq_spec: _OperandLeafSpec | None,
    coalesced_batch_dims: tuple[Any, ...],
) -> tuple[jax.core.ShapedArray, ...]:
    del (
        pass_spec,
        gemm,
        backend,
        pad_contracting,
        precision,
        shard_axes,
        require_hardware,
        vmap_axes,
    )
    lhs_avals, rhs_avals, key_avals = _split_fprop_args(
        avals, lhs_spec, rhs_spec, has_key
    )
    n_c = len(coalesced_batch_dims)
    b_flat, m_flat, k_flat = _canonical_shape_of_operand(
        lhs_avals[0], lhs_spec, batch_ndim=n_c
    )
    _, n_flat, _ = _canonical_shape_of_operand(rhs_avals[0], rhs_spec, batch_ndim=0)
    out_aval = _shaped_array(
        (*coalesced_batch_dims, b_flat, m_flat, n_flat),
        jnp.dtype(preferred_element_type),
        avals,
    )
    if not return_lhs_xq:
        return (out_aval,)
    assert xq_spec is not None and xq_spec.encoding is not None
    layout = xq_spec.encoding.layout(
        (b_flat, m_flat, k_flat), xq_spec.compute_dtype, packed=False
    )
    val_dt = (
        jnp.dtype(_BYTE_DTYPES.get(layout.values.dtype.name, layout.values.dtype.name))
        if xq_spec.widened_subbyte
        else layout.values.dtype
    )
    lhs_src_avals = (*lhs_avals, *key_avals)
    xq_avals = [
        _shaped_array(
            (*coalesced_batch_dims, *layout.values.shape), val_dt, lhs_src_avals
        ),
        _shaped_array(
            (*coalesced_batch_dims, *layout.scale.shape),
            layout.scale.dtype,
            lhs_src_avals,
        ),
    ]
    if xq_spec.has_zp and layout.zero_point is not None:
        zp_dt = (
            jnp.dtype(
                _BYTE_DTYPES.get(
                    layout.zero_point.dtype.name, layout.zero_point.dtype.name
                )
            )
            if xq_spec.widened_subbyte
            else layout.zero_point.dtype
        )
        xq_avals.append(
            _shaped_array(
                (*coalesced_batch_dims, *layout.zero_point.shape),
                zp_dt,
                lhs_src_avals,
            )
        )
    if xq_spec.has_gs and layout.global_scale is not None:
        xq_avals.append(
            _shaped_array(
                (*coalesced_batch_dims, *layout.global_scale.shape),
                layout.global_scale.dtype,
                lhs_src_avals,
            )
        )
    return (out_aval, *xq_avals)


def _fprop_batch(
    axis_data: Any,
    batched_args: tuple[Array, ...],
    batch_dims: tuple[Any, ...],
    **params: Any,
) -> tuple[tuple[Array, ...], tuple[int | None, ...]]:
    lhs_spec: _OperandLeafSpec = params["lhs_spec"]
    rhs_spec: _OperandLeafSpec = params["rhs_spec"]
    has_key: bool = params["has_key"]
    vmap_axes: VmapAxesMode = params["vmap_axes"]
    coalesced_batch_dims: tuple[Any, ...] = params["coalesced_batch_dims"]

    lhs_args, rhs_args, key_args = _split_fprop_args(
        batched_args, lhs_spec, rhs_spec, has_key
    )
    lhs_bdims, rhs_bdims, key_bdims = _split_fprop_args(
        batch_dims, lhs_spec, rhs_spec, has_key
    )
    lhs_mapped = any(_is_bdim_mapped(bd) for bd in lhs_bdims)
    rhs_mapped = any(_is_bdim_mapped(bd) for bd in rhs_bdims)
    key_mapped = any(_is_bdim_mapped(bd) for bd in key_bdims)

    if not (lhs_mapped or rhs_mapped or key_mapped):
        outs = compute_fprop_p.bind(*batched_args, **params)
        return tuple(outs), (None,) * len(outs)

    if vmap_axes == "coalesce" and lhs_mapped and not rhs_mapped:
        if key_mapped:
            msg = (
                "Mapped PRNG key under jax.vmap is incompatible with vmap_axes='coalesce'; "
                "pass an unmapped step key outside jax.vmap or set vmap_axes='independent'"
            )
            raise ValueError(msg)
        moved_lhs = _move_batch_leaves(lhs_args, lhs_bdims, axis_data.size, mapped=True)
        new_params = {
            **params,
            "coalesced_batch_dims": (axis_data.size, *coalesced_batch_dims),
        }
        outs = compute_fprop_p.bind(*moved_lhs, *rhs_args, *key_args, **new_params)
        return tuple(outs), (0,) * len(outs)

    # Independent batched GEMMs: vmap _fprop_impl directly (preserving axis_name & spmd_name).
    spmd_name = _get_spmd_name(axis_data)
    in_axes = tuple(bd if _is_bdim_mapped(bd) else None for bd in batch_dims)
    vmapped = jax.vmap(
        lambda *a: _fprop_impl(*a, **params),
        in_axes=in_axes,
        **_vmap_kwargs(axis_data.name, spmd_name),
    )(*batched_args)
    return tuple(vmapped), (0,) * len(vmapped)


compute_fprop_p.def_impl(_fprop_impl)
compute_fprop_p.def_abstract_eval(_fprop_abstract_eval)
mlir.register_lowering(
    compute_fprop_p, mlir.lower_fun(_fprop_impl, multiple_results=True)
)
if _jax_dispatch is not None and hasattr(
    _jax_dispatch, "prim_requires_devices_during_lowering"
):
    _jax_dispatch.prim_requires_devices_during_lowering.add(compute_fprop_p)
batching.fancy_primitive_batchers[compute_fprop_p] = _fprop_batch
# Intentionally no ad.primitive_jvps[compute_fprop_p]: grad(grad(...)) raises NotImplementedError.


# ---------------------------------------------------------------------------
# Primitive 2: compute_dgrad_adjoint_p
# ---------------------------------------------------------------------------

compute_dgrad_adjoint_p = jax.extend.core.Primitive("lignax_compute_dgrad_adjoint")
compute_dgrad_adjoint_p.multiple_results = False


def _forbid_forward_ad(*_args: Any, **_kwargs: Any) -> Any:
    msg = (
        "Forward-mode AD (jax.jvp / jax.jacfwd) is not supported for lignax.compute ops; "
        "use reverse-mode AD (jax.grad / jax.value_and_grad / jax.vjp)"
    )
    raise TypeError(msg)


def _split_adjoint_args(
    args: tuple[Any, ...],
    peer_spec: _OperandLeafSpec,
    has_key: bool,
) -> tuple[Any, tuple[Any, ...], tuple[Any, ...]]:
    linear_arg = args[0]
    n_p = peer_spec.num_leaves
    peer_leaves = args[1 : 1 + n_p]
    key_leaves = args[1 + n_p :] if has_key else ()
    return linear_arg, peer_leaves, key_leaves


def _dgrad_adjoint_abstract_eval(
    *avals: jax.core.ShapedArray,
    rhs_spec: _OperandLeafSpec,
    has_key: bool,
    pass_spec: PassSpec,
    backend: BackendName,
    pad_contracting: bool,
    preferred_element_type: str,
    lhs_tangent_dtype: str,
    precision: Any,
    shard_axes: ShardAxes | None,
    require_hardware: bool,
    vmap_axes: VmapAxesMode,
    rhs_dequantize_hp: bool,
    coalesced_batch_dims: tuple[Any, ...],
    independent_batch_specs: tuple[_IndepBatchAxis, ...],
) -> jax.core.ShapedArray:
    del (
        pass_spec,
        backend,
        pad_contracting,
        lhs_tangent_dtype,
        precision,
        shard_axes,
        require_hardware,
        vmap_axes,
        rhs_dequantize_hp,
    )
    t_lhs_aval, rhs_avals, _ = _split_adjoint_args(avals, rhs_spec, has_key)
    indep_lhs_ndim = sum(1 for ax in independent_batch_specs if ax.lhs_mapped)
    indep_rhs_ndim = sum(1 for ax in independent_batch_specs if ax.rhs_mapped)
    n_c = len(coalesced_batch_dims)
    b_flat, m_flat, _ = _canonical_shape_of_operand(
        t_lhs_aval, _OperandLeafSpec(is_qarray=False), batch_ndim=indep_lhs_ndim + n_c
    )
    _, n_flat, _ = _canonical_shape_of_operand(
        rhs_avals[0], rhs_spec, batch_ndim=indep_rhs_ndim
    )
    indep_sizes = tuple(ax.size for ax in independent_batch_specs)
    return _shaped_array(
        (*indep_sizes, *coalesced_batch_dims, b_flat, m_flat, n_flat),
        jnp.dtype(preferred_element_type),
        avals,
    )


def _batch_adjoint_primitive(
    prim: jax.extend.core.Primitive,
    axis_data: Any,
    batched_args: tuple[Array, ...],
    batch_dims: tuple[Any, ...],
    params: dict[str, Any],
    *,
    peer_spec_key: str,
    linear_is_lhs: bool,
) -> tuple[Array, int | None]:
    peer_spec: _OperandLeafSpec = params[peer_spec_key]
    has_key: bool = params["has_key"]
    vmap_axes: VmapAxesMode = params["vmap_axes"]
    coalesced_batch_dims: tuple[Any, ...] = params["coalesced_batch_dims"]
    indep_specs: tuple[_IndepBatchAxis, ...] = params["independent_batch_specs"]

    t_lin, peer_args, key_args = _split_adjoint_args(batched_args, peer_spec, has_key)
    t_lin_bd, peer_bdims, key_bdims = _split_adjoint_args(
        batch_dims, peer_spec, has_key
    )
    lin_mapped = _is_bdim_mapped(t_lin_bd)
    peer_mapped = any(_is_bdim_mapped(bd) for bd in peer_bdims)
    key_mapped = any(_is_bdim_mapped(bd) for bd in key_bdims)

    lhs_mapped, rhs_mapped = (
        (lin_mapped, peer_mapped) if linear_is_lhs else (peer_mapped, lin_mapped)
    )

    if not (lhs_mapped or rhs_mapped or key_mapped):
        out = prim.bind(*batched_args, **params)
        return out, None

    if vmap_axes == "coalesce" and not indep_specs and lhs_mapped and not rhs_mapped:
        if key_mapped:
            msg = (
                "Mapped PRNG key under jax.vmap is incompatible with vmap_axes='coalesce'; "
                "pass an unmapped step key outside jax.vmap or set vmap_axes='independent'"
            )
            raise ValueError(msg)
        new_params = {
            **params,
            "coalesced_batch_dims": (axis_data.size, *coalesced_batch_dims),
        }
        if linear_is_lhs:
            moved_t = jnp.moveaxis(t_lin, t_lin_bd, 0)
            out = prim.bind(moved_t, *peer_args, *key_args, **new_params)
        else:
            moved_peer = _move_batch_leaves(
                peer_args, peer_bdims, axis_data.size, mapped=True
            )
            out = prim.bind(t_lin, *moved_peer, *key_args, **new_params)
        return out, 0

    moved_t = jnp.moveaxis(t_lin, t_lin_bd, 0) if lin_mapped else t_lin
    moved_peer = _move_batch_leaves(
        peer_args, peer_bdims, axis_data.size, mapped=peer_mapped
    )
    moved_key = _move_batch_leaves(
        key_args, key_bdims, axis_data.size, mapped=key_mapped
    )
    new_axis = _IndepBatchAxis(
        size=axis_data.size,
        lhs_mapped=lhs_mapped,
        rhs_mapped=rhs_mapped,
        key_mapped=key_mapped,
        axis_name=axis_data.name,
        spmd_name=_get_spmd_name(axis_data),
    )
    new_params = {
        **params,
        "independent_batch_specs": (new_axis, *indep_specs),
    }
    out = prim.bind(moved_t, *moved_peer, *moved_key, **new_params)
    return out, 0


def _run_with_indep_batch_axes(
    ct_y: Array,
    peer_leaves: tuple[Array, ...],
    key_leaves: tuple[Array, ...],
    indep_specs: tuple[_IndepBatchAxis, ...],
    *,
    core_fn: Any,
    linear_is_lhs: bool,
) -> Array:
    if not indep_specs:
        return core_fn(ct_y, peer_leaves, key_leaves)
    head, tail = indep_specs[0], indep_specs[1:]
    peer_mapped = head.rhs_mapped if linear_is_lhs else head.lhs_mapped
    linear_mapped = head.lhs_mapped if linear_is_lhs else head.rhs_mapped
    in_axes = (
        0,
        (0,) * len(peer_leaves) if peer_mapped else (None,) * len(peer_leaves),
        (0,) * len(key_leaves) if head.key_mapped else (None,) * len(key_leaves),
    )
    res = jax.vmap(
        lambda c, pl, kl: _run_with_indep_batch_axes(
            c, pl, kl, tail, core_fn=core_fn, linear_is_lhs=linear_is_lhs
        ),
        in_axes=in_axes,
        **_vmap_kwargs(head.axis_name, head.spmd_name),
    )(ct_y, peer_leaves, key_leaves)
    if not linear_mapped:
        res = jnp.sum(res, axis=0)
    return res


def _dgrad_adjoint_batch(
    axis_data: Any,
    batched_args: tuple[Array, ...],
    batch_dims: tuple[Any, ...],
    **params: Any,
) -> tuple[Array, int | None]:
    return _batch_adjoint_primitive(
        compute_dgrad_adjoint_p,
        axis_data,
        batched_args,
        batch_dims,
        params,
        peer_spec_key="rhs_spec",
        linear_is_lhs=True,
    )


def _dgrad_transpose_core(
    ct_y: Array,
    rhs_leaves: tuple[Array, ...],
    key_leaves: tuple[Array, ...],
    *,
    rhs_spec: _OperandLeafSpec,
    has_key: bool,
    pass_spec: PassSpec,
    backend: BackendName,
    pad_contracting: bool,
    preferred_element_type: str,
    lhs_tangent_dtype: str,
    precision: Any,
    shard_axes: ShardAxes | None,
    require_hardware: bool,
    vmap_axes: VmapAxesMode,
    rhs_dequantize_hp: bool,
    coalesced_batch_dims: tuple[Any, ...],
) -> Array:
    rhs_obj = _unpack_operand(rhs_leaves, rhs_spec)
    eff_pass: PassSpec = pass_spec if not rhs_dequantize_hp else HighPrecisionPass()
    rhs_t = _transpose_bwd_peer(
        rhs_obj,
        rhs_spec,
        dequantize_hp=rhs_dequantize_hp,
        backend=backend,
        eff_pass=eff_pass,
        out_dt=jnp.dtype(preferred_element_type),
    )
    rhs_t_leaves, rhs_t_spec = _pack_operand(rhs_t, widen_subbyte=False)
    (ct_lhs,) = compute_fprop_p.bind(
        ct_y,
        *rhs_t_leaves,
        *key_leaves,
        lhs_spec=_OperandLeafSpec(is_qarray=False),
        rhs_spec=rhs_t_spec,
        has_key=has_key,
        pass_spec=eff_pass,
        gemm="grad_lhs",
        backend=backend,
        pad_contracting=pad_contracting,
        preferred_element_type=lhs_tangent_dtype,
        precision=precision,
        shard_axes=shard_axes,
        require_hardware=require_hardware,
        vmap_axes=vmap_axes,
        return_lhs_xq=False,
        xq_spec=None,
        coalesced_batch_dims=coalesced_batch_dims,
    )
    return ct_lhs


def _dgrad_adjoint_transpose(
    ct_y: Any,
    *args: Any,
    rhs_spec: _OperandLeafSpec,
    has_key: bool,
    pass_spec: PassSpec,
    backend: BackendName,
    pad_contracting: bool,
    preferred_element_type: str,
    lhs_tangent_dtype: str,
    precision: Any,
    shard_axes: ShardAxes | None,
    require_hardware: bool,
    vmap_axes: VmapAxesMode,
    rhs_dequantize_hp: bool,
    coalesced_batch_dims: tuple[Any, ...],
    independent_batch_specs: tuple[_IndepBatchAxis, ...],
) -> tuple[Any, ...]:
    t_lhs_undef, rhs_leaves, key_leaves = _split_adjoint_args(args, rhs_spec, has_key)
    n_rest = len(args) - 1
    if type(ct_y) is ad.Zero:
        return (ad.Zero(t_lhs_undef.aval), *([None] * n_rest))
    ct_lhs = _run_with_indep_batch_axes(
        ct_y,
        rhs_leaves,
        key_leaves,
        independent_batch_specs,
        core_fn=lambda ct, rl, kl: _dgrad_transpose_core(
            ct,
            rl,
            kl,
            rhs_spec=rhs_spec,
            has_key=has_key,
            pass_spec=pass_spec,
            backend=backend,
            pad_contracting=pad_contracting,
            preferred_element_type=preferred_element_type,
            lhs_tangent_dtype=lhs_tangent_dtype,
            precision=precision,
            shard_axes=shard_axes,
            require_hardware=require_hardware,
            vmap_axes=vmap_axes,
            rhs_dequantize_hp=rhs_dequantize_hp,
            coalesced_batch_dims=coalesced_batch_dims,
        ),
        linear_is_lhs=True,
    )
    return (ct_lhs, *([None] * n_rest))


compute_dgrad_adjoint_p.def_impl(_forbid_forward_ad)
compute_dgrad_adjoint_p.def_abstract_eval(_dgrad_adjoint_abstract_eval)
mlir.register_lowering(compute_dgrad_adjoint_p, _forbid_forward_ad)
batching.fancy_primitive_batchers[compute_dgrad_adjoint_p] = _dgrad_adjoint_batch
ad.primitive_transposes[compute_dgrad_adjoint_p] = _dgrad_adjoint_transpose


# ---------------------------------------------------------------------------
# Primitive 3: compute_wgrad_adjoint_p
# ---------------------------------------------------------------------------

compute_wgrad_adjoint_p = jax.extend.core.Primitive("lignax_compute_wgrad_adjoint")
compute_wgrad_adjoint_p.multiple_results = False


def _wgrad_adjoint_abstract_eval(
    *avals: jax.core.ShapedArray,
    lhs_spec: _OperandLeafSpec,
    has_key: bool,
    pass_spec: PassSpec,
    backend: BackendName,
    pad_contracting: bool,
    preferred_element_type: str,
    rhs_tangent_dtype: str,
    precision: Any,
    shard_axes: ShardAxes | None,
    require_hardware: bool,
    vmap_axes: VmapAxesMode,
    lhs_dequantize_hp: bool,
    coalesced_batch_dims: tuple[Any, ...],
    independent_batch_specs: tuple[_IndepBatchAxis, ...],
) -> jax.core.ShapedArray:
    del (
        pass_spec,
        backend,
        pad_contracting,
        rhs_tangent_dtype,
        precision,
        shard_axes,
        require_hardware,
        vmap_axes,
        lhs_dequantize_hp,
    )
    t_rhs_aval, lhs_avals, _ = _split_adjoint_args(avals, lhs_spec, has_key)
    indep_rhs_ndim = sum(1 for ax in independent_batch_specs if ax.rhs_mapped)
    indep_lhs_ndim = sum(1 for ax in independent_batch_specs if ax.lhs_mapped)
    n_c = len(coalesced_batch_dims)
    b_flat, n_flat, _ = _canonical_shape_of_operand(
        t_rhs_aval, _OperandLeafSpec(is_qarray=False), batch_ndim=indep_rhs_ndim
    )
    _, m_flat, _ = _canonical_shape_of_operand(
        lhs_avals[0], lhs_spec, batch_ndim=indep_lhs_ndim + n_c
    )
    indep_sizes = tuple(ax.size for ax in independent_batch_specs)
    return _shaped_array(
        (*indep_sizes, *coalesced_batch_dims, b_flat, m_flat, n_flat),
        jnp.dtype(preferred_element_type),
        avals,
    )


def _wgrad_adjoint_batch(
    axis_data: Any,
    batched_args: tuple[Array, ...],
    batch_dims: tuple[Any, ...],
    **params: Any,
) -> tuple[Array, int | None]:
    return _batch_adjoint_primitive(
        compute_wgrad_adjoint_p,
        axis_data,
        batched_args,
        batch_dims,
        params,
        peer_spec_key="lhs_spec",
        linear_is_lhs=False,
    )


def _wgrad_transpose_core(
    ct_y: Array,
    lhs_leaves: tuple[Array, ...],
    key_leaves: tuple[Array, ...],
    *,
    lhs_spec: _OperandLeafSpec,
    has_key: bool,
    pass_spec: PassSpec,
    backend: BackendName,
    pad_contracting: bool,
    preferred_element_type: str,
    rhs_tangent_dtype: str,
    precision: Any,
    shard_axes: ShardAxes | None,
    require_hardware: bool,
    vmap_axes: VmapAxesMode,
    lhs_dequantize_hp: bool,
    coalesced_batch_dims: tuple[Any, ...],
) -> Array:
    lhs_obj = _unpack_operand(lhs_leaves, lhs_spec)
    out_dt = jnp.dtype(preferred_element_type)
    eff_pass: PassSpec = pass_spec if not lhs_dequantize_hp else HighPrecisionPass()

    if coalesced_batch_dims:
        # Coalesced grad(vmap(f)): ONE (B_flat, N, B_total * T) @ (B_flat, K, B_total * T)^T GEMM.
        b_total = _prod_dims(coalesced_batch_dims)
        n_c = len(coalesced_batch_dims)
        ct_4d = ct_y.reshape((b_total, *ct_y.shape[n_c:]))
        _, b_flat, t_dim, n_dim = ct_4d.shape
        m_coal = b_total * t_dim
        ct_t = jnp.swapaxes(
            jnp.swapaxes(ct_4d, 0, 1).reshape((b_flat, m_coal, n_dim)), -2, -1
        )

        if isinstance(lhs_obj, QArray):
            if (
                lhs_dequantize_hp
                or backend == "emulated"
                or isinstance(eff_pass, HighPrecisionPass)
            ):
                dq_dt = (
                    out_dt
                    if (lhs_dequantize_hp or isinstance(eff_pass, HighPrecisionPass))
                    else jnp.float32
                )
                lhs_4d = _dequantize_batched_qarray(
                    lhs_obj, lhs_spec, b_total=b_total, n_c=n_c, out_dtype=dq_dt
                )
                k_dim = lhs_4d.shape[-1]
                lhs_t: Array | QArray = jnp.swapaxes(
                    jnp.swapaxes(lhs_4d, 0, 1).reshape((b_flat, m_coal, k_dim)), -2, -1
                )
            elif (
                isinstance(lhs_obj.encoding.scales[0].granularity, Block2D)
                and lhs_obj.global_scale is None
            ):
                # 1-level square Block2D cached x_q coalesces directly across B_total.
                v_4d = lhs_obj.values.reshape((b_total, *lhs_obj.values.shape[n_c:]))
                s_4d = lhs_obj.scale.reshape((b_total, *lhs_obj.scale.shape[n_c:]))
                k_dim = v_4d.shape[-1]
                v_t = jnp.swapaxes(
                    jnp.swapaxes(v_4d, 0, 1).reshape((b_flat, m_coal, k_dim)), -2, -1
                )
                s_m, s_k = s_4d.shape[2], s_4d.shape[3]
                s_t = jnp.swapaxes(
                    jnp.swapaxes(s_4d, 0, 1).reshape((b_flat, b_total * s_m, s_k)),
                    -2,
                    -1,
                )
                lhs_t = QArray(
                    values=v_t,
                    scale=s_t,
                    zero_point=None,
                    global_scale=None,
                    encoding=lhs_obj.encoding,
                    compute_dtype=lhs_obj.compute_dtype,
                    packed=False,
                    pad_last=0,
                )
            else:
                # Mapped frozen QArray with per-lane outer scales: sum per-lane wgrad.
                flat_leaves = tuple(
                    leaf.reshape((b_total, *leaf.shape[n_c:])) for leaf in lhs_leaves
                )
                per_lane = jax.vmap(
                    lambda c, ll: _wgrad_transpose_core(
                        c,
                        ll,
                        key_leaves,
                        lhs_spec=lhs_spec,
                        has_key=has_key,
                        pass_spec=pass_spec,
                        backend=backend,
                        pad_contracting=pad_contracting,
                        preferred_element_type=preferred_element_type,
                        rhs_tangent_dtype=rhs_tangent_dtype,
                        precision=precision,
                        shard_axes=shard_axes,
                        require_hardware=require_hardware,
                        vmap_axes="independent",
                        lhs_dequantize_hp=lhs_dequantize_hp,
                        coalesced_batch_dims=(),
                    ),
                    in_axes=(0, (0,) * len(flat_leaves)),
                )(ct_4d, flat_leaves)
                return jnp.sum(per_lane, axis=0)
        else:
            lhs_4d = lhs_obj.reshape((b_total, *lhs_obj.shape[n_c:]))
            k_dim = lhs_4d.shape[-1]
            lhs_t = jnp.swapaxes(
                jnp.swapaxes(lhs_4d, 0, 1).reshape((b_flat, m_coal, k_dim)), -2, -1
            )
    else:
        # Unbatched (or vmap(grad(f)) before vmap runs): bind compute_fprop_p(grad_rhs).
        ct_t = jnp.swapaxes(ct_y, -2, -1)
        lhs_t = _transpose_bwd_peer(
            lhs_obj,
            lhs_spec,
            dequantize_hp=lhs_dequantize_hp,
            backend=backend,
            eff_pass=eff_pass,
            out_dt=out_dt,
        )

    lhs_t_leaves, lhs_t_spec = _pack_operand(lhs_t, widen_subbyte=False)
    (ct_rhs,) = compute_fprop_p.bind(
        ct_t,
        *lhs_t_leaves,
        *key_leaves,
        lhs_spec=_OperandLeafSpec(is_qarray=False),
        rhs_spec=lhs_t_spec,
        has_key=has_key,
        pass_spec=eff_pass,
        gemm="grad_rhs",
        backend=backend,
        pad_contracting=pad_contracting,
        preferred_element_type=rhs_tangent_dtype,
        precision=precision,
        shard_axes=shard_axes,
        require_hardware=require_hardware,
        vmap_axes=vmap_axes,
        return_lhs_xq=False,
        xq_spec=None,
        coalesced_batch_dims=(),
    )
    return ct_rhs


def _wgrad_adjoint_transpose(
    ct_y: Any,
    *args: Any,
    lhs_spec: _OperandLeafSpec,
    has_key: bool,
    pass_spec: PassSpec,
    backend: BackendName,
    pad_contracting: bool,
    preferred_element_type: str,
    rhs_tangent_dtype: str,
    precision: Any,
    shard_axes: ShardAxes | None,
    require_hardware: bool,
    vmap_axes: VmapAxesMode,
    lhs_dequantize_hp: bool,
    coalesced_batch_dims: tuple[Any, ...],
    independent_batch_specs: tuple[_IndepBatchAxis, ...],
) -> tuple[Any, ...]:
    t_rhs_undef, lhs_leaves, key_leaves = _split_adjoint_args(args, lhs_spec, has_key)
    n_rest = len(args) - 1
    if type(ct_y) is ad.Zero:
        return (ad.Zero(t_rhs_undef.aval), *([None] * n_rest))
    ct_rhs = _run_with_indep_batch_axes(
        ct_y,
        lhs_leaves,
        key_leaves,
        independent_batch_specs,
        core_fn=lambda ct, ll, kl: _wgrad_transpose_core(
            ct,
            ll,
            kl,
            lhs_spec=lhs_spec,
            has_key=has_key,
            pass_spec=pass_spec,
            backend=backend,
            pad_contracting=pad_contracting,
            preferred_element_type=preferred_element_type,
            rhs_tangent_dtype=rhs_tangent_dtype,
            precision=precision,
            shard_axes=shard_axes,
            require_hardware=require_hardware,
            vmap_axes=vmap_axes,
            lhs_dequantize_hp=lhs_dequantize_hp,
            coalesced_batch_dims=coalesced_batch_dims,
        ),
        linear_is_lhs=False,
    )
    return (ct_rhs, *([None] * n_rest))


compute_wgrad_adjoint_p.def_impl(_forbid_forward_ad)
compute_wgrad_adjoint_p.def_abstract_eval(_wgrad_adjoint_abstract_eval)
mlir.register_lowering(compute_wgrad_adjoint_p, _forbid_forward_ad)
batching.fancy_primitive_batchers[compute_wgrad_adjoint_p] = _wgrad_adjoint_batch
ad.primitive_transposes[compute_wgrad_adjoint_p] = _wgrad_adjoint_transpose
