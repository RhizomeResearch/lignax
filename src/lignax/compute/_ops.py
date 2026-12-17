"""Canonical 3-GEMM low-precision entry points: dot_general, linear, and 2-operand einsum."""

from __future__ import annotations

import functools
import math
import string
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax
import jax.core
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np

from lignax.compute._capabilities import (
    _check_hardware_lowering,
    _resolve_target_device,
)
from lignax.compute._policy import (
    _VALID_BACKENDS,
    _VALID_VMAP_AXES,
    BackendName,
    GemmSpec,
    HighPrecisionPass,
    PassSpec,
    Policy,
    ShardAxes,
    VmapAxesMode,
    _block2d_free_and_contract_sizes,
    _canonicalize_qarray_encoding,
    _has_outer_scale,
    _is_transposition_invariant_canonical,
    _normalize_dot_dims,
    _NormalizedDotDims,
    _operand_contract_multiple,
    classify_gemm_operands,
)
from lignax.compute._prim import (
    _OperandLeafSpec,
    _pack_operand,
    compute_dgrad_adjoint_p,
    compute_fprop_p,
    compute_wgrad_adjoint_p,
)
from lignax.errors import ComputeCompatibilityError
from lignax.formats import FloatFormat
from lignax.qarray import QArray
from lignax.quantizer import FakeQuantized
from lignax.rounding import _is_real_float_dtype
from lignax.spec import (
    Block2D,
    Encoding,
    Tensor,
    normalize_float_dtype_name,
)

if TYPE_CHECKING:
    from jax import Array
    from jax.typing import DTypeLike

_ALLOWED_COMPUTE_FLOAT_DTYPES: frozenset[jnp.dtype] = frozenset(
    {jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16), jnp.dtype(jnp.float32)}
)
_EINSUM_LETTERS: frozenset[str] = frozenset(string.ascii_letters)


# ---------------------------------------------------------------------------
# Canonicalization & Unified @jax.custom_jvp
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _StaticDotConfig:
    dims: _NormalizedDotDims
    policy: Policy
    backend: BackendName
    vmap_axes: VmapAxesMode
    precision: Any
    preferred_element_type: str
    shard_axes: ShardAxes | None
    require_hardware: bool
    lhs_is_qarray: bool
    rhs_is_qarray: bool
    lhs_canon_encoding: Encoding | None
    rhs_canon_encoding: Encoding | None
    lhs_raw_qarray: bool
    rhs_raw_qarray: bool
    lhs_dequantize_hp_bwd: bool
    rhs_dequantize_hp_bwd: bool
    cache_lhs_xq: bool
    xq_spec: _OperandLeafSpec | None
    lhs_tangent_dtype: str
    rhs_tangent_dtype: str


def _canonicalize_float_operand(
    x: Array,
    batch_axes: tuple[int, ...],
    free_axes: tuple[int, ...],
    contract_axes: tuple[int, ...],
    b_flat: Any,
    free_flat: Any,
    k_flat: Any,
) -> Array:
    perm = (*batch_axes, *free_axes, *contract_axes)
    if perm != tuple(range(x.ndim)):
        x = jnp.transpose(x, perm)
    return x.reshape((b_flat, free_flat, k_flat))


def _canonicalize_native_qarray(
    q: QArray,
    canon_encoding: Encoding,
    batch_axes: tuple[int, ...],
    free_axes: tuple[int, ...],
    contract_axes: tuple[int, ...],
    b_flat: Any,
    free_flat: Any,
    k_flat: Any,
) -> QArray:
    perm = (*batch_axes, *free_axes, *contract_axes)
    vals = q.values
    if perm != tuple(range(vals.ndim)):
        vals = jnp.transpose(vals, perm)
    vals = vals.reshape((b_flat, free_flat, k_flat))

    scale = q.scale
    gran = canon_encoding.scales[0].granularity
    if isinstance(gran, Tensor) and gran.reduce_axes is None:
        scale_c = scale.reshape((1, 1, 1))
    else:
        if perm != tuple(range(scale.ndim)):
            scale = jnp.transpose(scale, perm)
        n_b = len(batch_axes)
        n_f = len(free_axes)
        sb = math.prod(scale.shape[:n_b]) if n_b else 1
        sf = math.prod(scale.shape[n_b : n_b + n_f]) if n_f else 1
        sk = math.prod(scale.shape[n_b + n_f :]) if contract_axes else 1
        scale_c = scale.reshape((sb, sf, sk))

    gs_c = None if q.global_scale is None else q.global_scale.reshape((1, 1, 1))
    return QArray(
        values=vals,
        scale=scale_c,
        zero_point=None,
        global_scale=gs_c,
        encoding=canon_encoding,
        compute_dtype=q.compute_dtype,
        packed=False,
        pad_last=0,
    )


def _uncanonicalize_output(y_canon: Array, dims: _NormalizedDotDims) -> Array:
    return y_canon.reshape(dims.out_shape)


def _prepare_prim_operand(
    op: Array | QArray,
    *,
    is_qarray: bool,
    raw_qarray: bool,
    canon_encoding: Encoding | None,
    batch_axes: tuple[int, ...],
    free_axes: tuple[int, ...],
    contract_axes: tuple[int, ...],
    b_flat: Any,
    free_flat: Any,
    k_flat: Any,
    widen_subbyte: bool = False,
) -> tuple[list[Array], _OperandLeafSpec]:
    if not is_qarray:
        assert not isinstance(op, QArray)
        arr_c = _canonicalize_float_operand(
            op, batch_axes, free_axes, contract_axes, b_flat, free_flat, k_flat
        )
        return _pack_operand(arr_c, widen_subbyte=False)
    assert isinstance(op, QArray)
    if raw_qarray:
        perm = (*batch_axes, *free_axes, *contract_axes)
        return _pack_operand(
            op,
            widen_subbyte=widen_subbyte,
            raw_qarray_perm=perm,
            raw_qarray_b_ndim=len(batch_axes),
            raw_qarray_f_ndim=len(free_axes),
        )
    assert canon_encoding is not None
    q_c = _canonicalize_native_qarray(
        op,
        canon_encoding,
        batch_axes,
        free_axes,
        contract_axes,
        b_flat,
        free_flat,
        k_flat,
    )
    return _pack_operand(q_c, widen_subbyte=widen_subbyte)


def _prepare_side(
    cfg: _StaticDotConfig,
    op: Array | QArray,
    side: str,
    *,
    widen_subbyte: bool = False,
) -> tuple[list[Array], _OperandLeafSpec]:
    dims = cfg.dims
    if side == "lhs":
        return _prepare_prim_operand(
            op,
            is_qarray=cfg.lhs_is_qarray,
            raw_qarray=cfg.lhs_raw_qarray,
            canon_encoding=cfg.lhs_canon_encoding,
            batch_axes=dims.lhs_batch,
            free_axes=dims.lhs_free,
            contract_axes=dims.lhs_contract,
            b_flat=dims.b_flat,
            free_flat=dims.m_flat,
            k_flat=dims.k_flat,
            widen_subbyte=widen_subbyte,
        )
    return _prepare_prim_operand(
        op,
        is_qarray=cfg.rhs_is_qarray,
        raw_qarray=cfg.rhs_raw_qarray,
        canon_encoding=cfg.rhs_canon_encoding,
        batch_axes=dims.rhs_batch,
        free_axes=dims.rhs_free,
        contract_axes=dims.rhs_contract,
        b_flat=dims.b_flat,
        free_flat=dims.n_flat,
        k_flat=dims.k_flat,
        widen_subbyte=widen_subbyte,
    )


def _validate_bwd_qarray_peer(
    cfg: _StaticDotConfig,
    *,
    gemm: str,
    pass_spec: PassSpec,
    peer_side: str,
    peer_canon_enc: Encoding | None,
    peer_free: tuple[int, ...],
    peer_contract: tuple[int, ...],
    dequantize_hp: bool,
) -> None:
    if dequantize_hp or not isinstance(pass_spec, GemmSpec):
        return
    if isinstance(pass_spec.rhs, HighPrecisionPass):
        return
    t_ok = peer_canon_enc is not None and _is_transposition_invariant_canonical(
        peer_canon_enc,
        num_free_axes=len(peer_free),
        num_contract_axes=len(peer_contract),
    )
    if not t_ok:
        raise ComputeCompatibilityError(
            cfg.backend,
            gemm,
            f"frozen {peer_side} QArray is not transposition-invariant for {gemm}; "
            "use Tensor()/square Block2D encoding or Policy(..., qarray_bwd='dequantize_hp')",
        )
    if pass_spec.rht is not None:
        raise ComputeCompatibilityError(
            cfg.backend,
            gemm,
            f"online RHT cannot be used on {gemm} when {peer_side} is a frozen QArray",
        )


def _has_nonzero_tangent(tangent: Any) -> bool:
    return any(
        type(leaf) is not jax.custom_derivatives.SymbolicZero
        for leaf in jtu.tree_leaves(tangent)
    )


@functools.partial(jax.custom_jvp, nondiff_argnums=(0,))
def _execute_dot_jvp(
    cfg: _StaticDotConfig,
    lhs: Any,
    rhs: Any,
    key: Any,
) -> Array:
    lhs_leaves, lhs_spec = _prepare_side(cfg, lhs, "lhs")
    rhs_leaves, rhs_spec = _prepare_side(cfg, rhs, "rhs")
    has_key = key is not None
    key_leaves = (key,) if has_key else ()
    (y_canon,) = compute_fprop_p.bind(
        *lhs_leaves,
        *rhs_leaves,
        *key_leaves,
        lhs_spec=lhs_spec,
        rhs_spec=rhs_spec,
        has_key=has_key,
        pass_spec=cfg.policy.fprop,
        gemm="fprop",
        backend=cfg.backend,
        pad_contracting=cfg.policy.pad_contracting,
        preferred_element_type=cfg.preferred_element_type,
        precision=cfg.precision,
        shard_axes=cfg.shard_axes,
        require_hardware=cfg.require_hardware,
        vmap_axes=cfg.vmap_axes,
        return_lhs_xq=False,
        xq_spec=None,
        coalesced_batch_dims=(),
    )
    return _uncanonicalize_output(y_canon, cfg.dims)


def _execute_dot_jvp_rule(
    cfg: _StaticDotConfig,
    primals: tuple[Any, Any, Any],
    tangents: tuple[Any, Any, Any],
) -> tuple[Array, Array]:
    lhs, rhs, key = primals
    t_lhs, t_rhs, _t_key = tangents
    dims = cfg.dims

    lhs_pert = (not cfg.lhs_is_qarray) and _has_nonzero_tangent(t_lhs)
    rhs_pert = (not cfg.rhs_is_qarray) and _has_nonzero_tangent(t_rhs)

    # Validate backward compatibility eagerly for any active perturbed backward pass.
    if lhs_pert and cfg.rhs_is_qarray:
        _validate_bwd_qarray_peer(
            cfg,
            gemm="grad_lhs",
            pass_spec=cfg.policy.grad_lhs,
            peer_side="rhs",
            peer_canon_enc=cfg.rhs_canon_encoding,
            peer_free=dims.rhs_free,
            peer_contract=dims.rhs_contract,
            dequantize_hp=cfg.rhs_dequantize_hp_bwd,
        )
    if rhs_pert and cfg.lhs_is_qarray:
        _validate_bwd_qarray_peer(
            cfg,
            gemm="grad_rhs",
            pass_spec=cfg.policy.grad_rhs,
            peer_side="lhs",
            peer_canon_enc=cfg.lhs_canon_encoding,
            peer_free=dims.lhs_free,
            peer_contract=dims.lhs_contract,
            dequantize_hp=cfg.lhs_dequantize_hp_bwd,
        )

    save_xq = bool(cfg.cache_lhs_xq and rhs_pert)
    lhs_leaves, lhs_spec = _prepare_side(cfg, lhs, "lhs")
    rhs_leaves, rhs_spec = _prepare_side(cfg, rhs, "rhs")
    has_key = key is not None
    key_leaves = (key,) if has_key else ()

    fprop_outs = compute_fprop_p.bind(
        *lhs_leaves,
        *rhs_leaves,
        *key_leaves,
        lhs_spec=lhs_spec,
        rhs_spec=rhs_spec,
        has_key=has_key,
        pass_spec=cfg.policy.fprop,
        gemm="fprop",
        backend=cfg.backend,
        pad_contracting=cfg.policy.pad_contracting,
        preferred_element_type=cfg.preferred_element_type,
        precision=cfg.precision,
        shard_axes=cfg.shard_axes,
        require_hardware=cfg.require_hardware,
        vmap_axes=cfg.vmap_axes,
        return_lhs_xq=save_xq,
        xq_spec=cfg.xq_spec if save_xq else None,
        coalesced_batch_dims=(),
    )
    y_canon = fprop_outs[0]
    xq_leaves = fprop_outs[1:] if save_xq else ()

    t_out_canon: Array | None = None

    if lhs_pert:
        t_lhs_c = _canonicalize_float_operand(
            t_lhs,
            dims.lhs_batch,
            dims.lhs_free,
            dims.lhs_contract,
            dims.b_flat,
            dims.m_flat,
            dims.k_flat,
        )
        # Widen sub-byte QArray residuals to whole bytes for CUDA lax.scan compatibility.
        rhs_res_leaves, rhs_res_spec = _prepare_side(
            cfg, rhs, "rhs", widen_subbyte=cfg.rhs_is_qarray
        )
        t_out_canon = compute_dgrad_adjoint_p.bind(
            t_lhs_c,
            *rhs_res_leaves,
            *key_leaves,
            rhs_spec=rhs_res_spec,
            has_key=has_key,
            pass_spec=cfg.policy.grad_lhs,
            backend=cfg.backend,
            pad_contracting=cfg.policy.pad_contracting,
            preferred_element_type=cfg.preferred_element_type,
            lhs_tangent_dtype=cfg.lhs_tangent_dtype,
            precision=cfg.precision,
            shard_axes=cfg.shard_axes,
            require_hardware=cfg.require_hardware,
            vmap_axes=cfg.vmap_axes,
            rhs_dequantize_hp=cfg.rhs_dequantize_hp_bwd,
            coalesced_batch_dims=(),
            independent_batch_specs=(),
        )

    if rhs_pert:
        t_rhs_c = _canonicalize_float_operand(
            t_rhs,
            dims.rhs_batch,
            dims.rhs_free,
            dims.rhs_contract,
            dims.b_flat,
            dims.n_flat,
            dims.k_flat,
        )
        if save_xq:
            assert cfg.xq_spec is not None
            lhs_res_leaves = list(xq_leaves)
            lhs_res_spec = cfg.xq_spec
        else:
            lhs_res_leaves, lhs_res_spec = _prepare_side(
                cfg, lhs, "lhs", widen_subbyte=cfg.lhs_is_qarray
            )
        t_y_rhs = compute_wgrad_adjoint_p.bind(
            t_rhs_c,
            *lhs_res_leaves,
            *key_leaves,
            lhs_spec=lhs_res_spec,
            has_key=has_key,
            pass_spec=cfg.policy.grad_rhs,
            backend=cfg.backend,
            pad_contracting=cfg.policy.pad_contracting,
            preferred_element_type=cfg.preferred_element_type,
            rhs_tangent_dtype=cfg.rhs_tangent_dtype,
            precision=cfg.precision,
            shard_axes=cfg.shard_axes,
            require_hardware=cfg.require_hardware,
            vmap_axes=cfg.vmap_axes,
            lhs_dequantize_hp=cfg.lhs_dequantize_hp_bwd,
            coalesced_batch_dims=(),
            independent_batch_specs=(),
        )
        t_out_canon = t_y_rhs if t_out_canon is None else (t_out_canon + t_y_rhs)

    y_out = _uncanonicalize_output(y_canon, dims)
    if t_out_canon is None:
        return y_out, jnp.zeros_like(y_out)
    return y_out, _uncanonicalize_output(t_out_canon, dims)


_execute_dot_jvp.defjvp(_execute_dot_jvp_rule, symbolic_zeros=True)


# ---------------------------------------------------------------------------
# Input Validation, cache_lhs_xq, & AxisType.Explicit auto_axes
# ---------------------------------------------------------------------------


def _validate_compute_operand(
    op: Any, *, name: str
) -> tuple[Array | QArray, tuple[Any, ...], jnp.dtype, bool]:
    if isinstance(op, FakeQuantized):
        msg = (
            f"{name} is a FakeQuantized node, which is not accepted directly by lignax.compute; "
            "call lignax.resolve(model) or lignax.convert(model) first"
        )
        raise TypeError(msg)
    if isinstance(op, QArray):
        op._check_integrity()
        if op.packed:
            msg = (
                f"{name} is a packed QArray (packed=True); "
                "call lignax.unpack_tree(model) or qarray.unpack() before lignax.compute"
            )
            raise ValueError(msg)
        return op, tuple(op.values.shape), jnp.dtype(op.compute_dtype), True
    if not isinstance(op, (jax.Array, jax.core.Tracer, np.ndarray)):
        msg = f"{name} must be a JAX Array or unpacked QArray, got {type(op).__name__}"
        raise TypeError(msg)
    arr = jnp.asarray(op) if isinstance(op, np.ndarray) else op
    if arr.dtype not in _ALLOWED_COMPUTE_FLOAT_DTYPES:
        msg = (
            f"{name} must have dtype in (bfloat16, float16, float32) or be an unpacked QArray, "
            f"got {arr.dtype}"
        )
        raise TypeError(msg)
    return arr, tuple(arr.shape), arr.dtype, False


def _stop_gradient_qarray(q: QArray) -> QArray:
    return QArray(
        values=jax.lax.stop_gradient(q.values),
        scale=jax.lax.stop_gradient(q.scale),
        zero_point=None
        if q.zero_point is None
        else jax.lax.stop_gradient(q.zero_point),
        global_scale=None
        if q.global_scale is None
        else jax.lax.stop_gradient(q.global_scale),
        encoding=q.encoding,
        compute_dtype=q.compute_dtype,
        packed=False,
        pad_last=0,
    )


def _compute_cache_lhs_xq(
    *,
    policy: Policy,
    backend: BackendName,
    vmap_axes: VmapAxesMode,
    lhs_is_qarray: bool,
    rhs_is_qarray: bool,
    rhs_canon_encoding: Encoding | None,
    dims: _NormalizedDotDims,
    lhs_dtype_name: str,
) -> tuple[bool, _OperandLeafSpec | None]:
    if lhs_is_qarray:
        return False, None
    fprop = policy.fprop
    grad_rhs = policy.grad_rhs
    if (
        isinstance(fprop, HighPrecisionPass)
        or isinstance(fprop.lhs, HighPrecisionPass)
        or isinstance(grad_rhs, HighPrecisionPass)
    ):
        return False, None
    if fprop.rht is not None or grad_rhs.rht is not None:
        return False, None
    if fprop.lhs != grad_rhs.rhs or fprop.lhs.requires_key:
        return False, None
    enc = fprop.lhs.encoding
    if not isinstance(enc.format, FloatFormat) or not enc.scales[0].symmetric:
        return False, None
    gran = enc.scales[0].granularity
    is_tensor_all = isinstance(gran, Tensor) and gran.reduce_axes is None
    is_sq_b2d = (
        isinstance(gran, Block2D)
        and set(gran.axes) == {-2, -1}
        and gran.sizes[0] == gran.sizes[1]
        and len(dims.lhs_free) == 1
        and len(dims.lhs_contract) == 1
    )
    if not (is_tensor_all or is_sq_b2d):
        return False, None
    if vmap_axes == "coalesce" and _has_outer_scale(enc):
        return False, None
    if is_sq_b2d:
        assert isinstance(gran, Block2D)
        free_blk, _ = _block2d_free_and_contract_sizes(gran)
        if (
            type(dims.m_flat) is not int
            or dims.m_flat == 0
            or dims.m_flat % free_blk != 0
        ):
            return False, None

    # Require unpadded K_flat in fprop.
    if type(dims.k_flat) is not int:
        return False, None
    rhs_desc: Any = (
        fprop.rhs
        if (not rhs_is_qarray or isinstance(fprop.rhs, HighPrecisionPass))
        else (rhs_canon_encoding if rhs_canon_encoding is not None else fprop.rhs)
    )
    cls = classify_gemm_operands(fprop.lhs, rhs_desc, backend)
    req_div = math.lcm(
        _operand_contract_multiple(fprop.lhs),
        _operand_contract_multiple(rhs_desc),
        cls.hw_contract_align,
    )
    if dims.k_flat == 0 or dims.k_flat % req_div != 0:
        return False, None

    xq_spec = _OperandLeafSpec(
        is_qarray=True,
        encoding=enc,
        compute_dtype=lhs_dtype_name,
        has_zp=False,
        has_gs=(len(enc.scales) == 2),
        widened_subbyte=True,
    )
    return True, xq_spec


def _make_sds_proxy(op: Array | QArray, dtype: jnp.dtype) -> jax.ShapeDtypeStruct:
    arr = op.values if isinstance(op, QArray) else op
    sharding = (
        jax.typeof(arr).sharding
        if isinstance(arr, (jax.Array, jax.core.Tracer))
        else getattr(arr, "sharding", None)
    )
    return jax.ShapeDtypeStruct(tuple(arr.shape), dtype, sharding=sharding)


def _resolve_fprop_qarray_desc(
    op: Array | QArray,
    pass_slot: Any,
    canon_enc: Encoding | None,
    q_err: str | None,
    *,
    backend: BackendName,
    side: str,
) -> Any:
    if not isinstance(op, QArray) or isinstance(pass_slot, HighPrecisionPass):
        return pass_slot
    if backend == "native":
        if q_err is not None or canon_enc is None:
            raise ComputeCompatibilityError(
                backend, "fprop", q_err or f"incompatible {side} QArray"
            )
        return canon_enc
    return op.encoding


def _needs_raw_qarray(
    op: Array | QArray,
    canon_enc: Encoding | None,
    fprop: PassSpec,
    slot: Any,
    backend: BackendName,
) -> bool:
    return bool(
        isinstance(op, QArray)
        and (
            backend == "emulated"
            or canon_enc is None
            or isinstance(fprop, HighPrecisionPass)
            or isinstance(slot, HighPrecisionPass)
            or not op.encoding.scales[0].symmetric
            or not isinstance(op.encoding.format, FloatFormat)
        )
    )


def _dot_general_core(
    lhs: Any,
    rhs: Any,
    dimension_numbers: Any,
    *,
    policy: Policy,
    backend: BackendName = "native",
    vmap_axes: VmapAxesMode = "coalesce",
    precision: Any = None,
    preferred_element_type: DTypeLike | None = None,
    key: Array | None = None,
    shard_axes: ShardAxes | None = None,
    out_sharding: Any = None,
    require_hardware: bool = False,
    bias: Any = None,
    post_perm: tuple[int, ...] | None = None,
) -> Array:
    if not isinstance(policy, Policy):
        msg = f"policy must be a Policy, got {type(policy).__name__}"
        raise TypeError(msg)
    if type(backend) is not str or backend not in _VALID_BACKENDS:
        msg = f"Invalid backend {backend!r}; expected one of {sorted(_VALID_BACKENDS)}"
        raise ValueError(msg)
    if type(vmap_axes) is not str or vmap_axes not in _VALID_VMAP_AXES:
        msg = (
            f"Invalid vmap_axes {vmap_axes!r}; "
            f"expected one of {sorted(_VALID_VMAP_AXES)}"
        )
        raise ValueError(msg)
    if type(require_hardware) is not bool:
        msg = f"require_hardware must be a bool, got {require_hardware!r}"
        raise ValueError(msg)
    if backend == "emulated" and require_hardware:
        msg = "require_hardware=True cannot be combined with backend='emulated'"
        raise ValueError(msg)
    if shard_axes is not None and not isinstance(shard_axes, ShardAxes):
        msg = f"shard_axes must be a ShardAxes or None, got {type(shard_axes).__name__}"
        raise TypeError(msg)
    if out_sharding is not None and shard_axes is not None:
        msg = "Cannot pass both out_sharding and shard_axes"
        raise ValueError(msg)

    all_hp = (
        isinstance(policy.fprop, HighPrecisionPass)
        and isinstance(policy.grad_lhs, HighPrecisionPass)
        and isinstance(policy.grad_rhs, HighPrecisionPass)
    )
    if precision is not None and not all_hp:
        msg = (
            "precision=... is only permitted when all three passes in Policy are HIGH_PRECISION; "
            "pass precision=None for quantized compute policies"
        )
        raise TypeError(msg)

    lhs_op, lhs_shape, lhs_f_dt, lhs_is_q = _validate_compute_operand(lhs, name="lhs")
    rhs_op, rhs_shape, rhs_f_dt, rhs_is_q = _validate_compute_operand(rhs, name="rhs")

    if preferred_element_type is None:
        out_dt_name = normalize_float_dtype_name(jnp.result_type(lhs_f_dt, rhs_f_dt))
    else:
        out_dt_name = normalize_float_dtype_name(preferred_element_type)
    out_dt = jnp.dtype(out_dt_name)

    dims = _normalize_dot_dims(lhs_shape, rhs_shape, dimension_numbers)

    # Validate optional bias (for compute.linear).
    bias_arr: Array | None = None
    if bias is not None:
        if not isinstance(bias, (jax.Array, jax.core.Tracer, np.ndarray)):
            msg = (
                f"bias must be a real floating Array or None, got {type(bias).__name__}"
            )
            raise TypeError(msg)
        bias_arr = jnp.asarray(bias) if isinstance(bias, np.ndarray) else bias
        if not _is_real_float_dtype(bias_arr.dtype):
            msg = f"bias must have a real floating dtype, got {bias_arr.dtype}"
            raise TypeError(msg)
        out_features = dims.out_shape[-1]
        if not (
            bias_arr.ndim == 0
            or (bias_arr.ndim == 1 and bias_arr.shape[0] == out_features)
        ):
            msg = (
                f"bias must be a scalar or 1D of shape ({out_features},), "
                f"got shape {bias_arr.shape}"
            )
            raise ValueError(msg)

    # Validate frozen QArray orientation and fprop classification BEFORE 0-length short-circuit.
    lhs_canon_enc: Encoding | None = None
    rhs_canon_enc: Encoding | None = None
    lhs_q_err: str | None = None
    rhs_q_err: str | None = None
    if lhs_is_q:
        assert isinstance(lhs_op, QArray)
        lhs_canon_enc, lhs_q_err = _canonicalize_qarray_encoding(
            lhs_op.encoding,
            len(lhs_shape),
            dims.lhs_batch,
            dims.lhs_free,
            dims.lhs_contract,
        )
    if rhs_is_q:
        assert isinstance(rhs_op, QArray)
        rhs_canon_enc, rhs_q_err = _canonicalize_qarray_encoding(
            rhs_op.encoding,
            len(rhs_shape),
            dims.rhs_batch,
            dims.rhs_free,
            dims.rhs_contract,
        )

    fprop = policy.fprop
    if isinstance(fprop, GemmSpec):
        if fprop.rht is not None and (lhs_is_q or rhs_is_q):
            raise ComputeCompatibilityError(
                backend,
                "fprop",
                "online RHT cannot be used on fprop when consuming a frozen QArray",
            )
        fprop_lhs_desc = _resolve_fprop_qarray_desc(
            lhs_op, fprop.lhs, lhs_canon_enc, lhs_q_err, backend=backend, side="lhs"
        )
        fprop_rhs_desc = _resolve_fprop_qarray_desc(
            rhs_op, fprop.rhs, rhs_canon_enc, rhs_q_err, backend=backend, side="rhs"
        )
        cls = classify_gemm_operands(fprop_lhs_desc, fprop_rhs_desc, backend)
        if cls.lowering == "unsupported":
            raise ComputeCompatibilityError(
                backend, "fprop", cls.reason or "unsupported fprop configuration"
            )
        if require_hardware and cls.lowering in ("xla_fp8", "scaled_matmul"):
            dev = _resolve_target_device(lhs_op, rhs_op, gemm="fprop")
            _check_hardware_lowering(
                cls.lowering, cls.scaled_matmul_format, dev, gemm="fprop"
            )

    # AxisType.Explicit mesh detection and out_sharding resolution.
    explicit_axes = jax.sharding.get_abstract_mesh().explicit_axes
    if out_sharding is not None and not explicit_axes:
        msg = "out_sharding is only supported inside an AxisType.Explicit mesh"
        raise ValueError(msg)

    resolved_out_sharding: Any = None
    use_auto_axes = bool(explicit_axes and shard_axes is None)
    if use_auto_axes:
        if out_sharding is not None:
            resolved_out_sharding = out_sharding
        else:
            lhs_proxy = _make_sds_proxy(lhs_op, out_dt)
            rhs_proxy = _make_sds_proxy(rhs_op, out_dt)
            bias_proxy = None if bias_arr is None else _make_sds_proxy(bias_arr, out_dt)
            norm_dn = (
                (dims.lhs_contract, dims.rhs_contract),
                (dims.lhs_batch, dims.rhs_batch),
            )

            def _infer_fn(a: Any, b: Any, bi: Any) -> Any:
                y = jax.lax.dot_general(a, b, norm_dn, preferred_element_type=out_dt)
                if bi is not None:
                    y = y + bi.astype(y.dtype)
                if post_perm is not None:
                    y = jnp.transpose(y, post_perm)
                return y

            inferred = jax.eval_shape(_infer_fn, lhs_proxy, rhs_proxy, bias_proxy)
            resolved_out_sharding = inferred.sharding

    # Symbolic-safe 0-length short-circuit (after all static validations).
    if any(
        type(d) is int and d == 0
        for d in (dims.b_flat, dims.m_flat, dims.n_flat, dims.k_flat)
    ):
        final_shape = (
            tuple(dims.out_shape[i] for i in post_perm)
            if post_perm is not None
            else dims.out_shape
        )
        if use_auto_axes:
            return jax.sharding.auto_axes(
                lambda: jnp.zeros(final_shape, dtype=out_dt),
                out_sharding=resolved_out_sharding,
            )()
        return jnp.zeros(final_shape, dtype=out_dt)

    # Determine QArray backward mode and raw-QArray flag.
    fprop_lhs_slot = (
        None if isinstance(policy.fprop, HighPrecisionPass) else policy.fprop.lhs
    )
    fprop_rhs_slot = (
        None if isinstance(policy.fprop, HighPrecisionPass) else policy.fprop.rhs
    )
    lhs_raw_qarray = _needs_raw_qarray(
        lhs_op, lhs_canon_enc, policy.fprop, fprop_lhs_slot, backend
    )
    rhs_raw_qarray = _needs_raw_qarray(
        rhs_op, rhs_canon_enc, policy.fprop, fprop_rhs_slot, backend
    )
    lhs_t_inv = lhs_canon_enc is not None and _is_transposition_invariant_canonical(
        lhs_canon_enc,
        num_free_axes=len(dims.lhs_free),
        num_contract_axes=len(dims.lhs_contract),
    )
    rhs_t_inv = rhs_canon_enc is not None and _is_transposition_invariant_canonical(
        rhs_canon_enc,
        num_free_axes=len(dims.rhs_free),
        num_contract_axes=len(dims.rhs_contract),
    )
    lhs_dequantize_hp_bwd = bool(
        lhs_is_q and not lhs_t_inv and policy.qarray_bwd == "dequantize_hp"
    )
    rhs_dequantize_hp_bwd = bool(
        rhs_is_q and not rhs_t_inv and policy.qarray_bwd == "dequantize_hp"
    )

    cache_lhs_xq, xq_spec = _compute_cache_lhs_xq(
        policy=policy,
        backend=backend,
        vmap_axes=vmap_axes,
        lhs_is_qarray=lhs_is_q,
        rhs_is_qarray=rhs_is_q,
        rhs_canon_encoding=rhs_canon_enc,
        dims=dims,
        lhs_dtype_name=lhs_f_dt.name,
    )

    cfg = _StaticDotConfig(
        dims=dims,
        policy=policy,
        backend=backend,
        vmap_axes=vmap_axes,
        precision=precision,
        preferred_element_type=out_dt_name,
        shard_axes=shard_axes,
        require_hardware=require_hardware,
        lhs_is_qarray=lhs_is_q,
        rhs_is_qarray=rhs_is_q,
        lhs_canon_encoding=lhs_canon_enc,
        rhs_canon_encoding=rhs_canon_enc,
        lhs_raw_qarray=lhs_raw_qarray,
        rhs_raw_qarray=rhs_raw_qarray,
        lhs_dequantize_hp_bwd=lhs_dequantize_hp_bwd,
        rhs_dequantize_hp_bwd=rhs_dequantize_hp_bwd,
        cache_lhs_xq=cache_lhs_xq,
        xq_spec=xq_spec,
        lhs_tangent_dtype=lhs_f_dt.name,
        rhs_tangent_dtype=rhs_f_dt.name,
    )

    # Isolate frozen QArray and PRNG key leaves with stop_gradient outside custom_jvp.
    lhs_s = _stop_gradient_qarray(lhs_op) if isinstance(lhs_op, QArray) else lhs_op
    rhs_s = _stop_gradient_qarray(rhs_op) if isinstance(rhs_op, QArray) else rhs_op
    key_s = None if key is None else jax.lax.stop_gradient(key)

    def _run_body(l_arg: Any, r_arg: Any, k_arg: Any, b_arg: Any) -> Array:
        l_arg, r_arg, k_arg = _align_operand_vma(l_arg, r_arg, k_arg)
        y = _execute_dot_jvp(cfg, l_arg, r_arg, k_arg)
        if b_arg is not None:
            y = y + b_arg.astype(y.dtype)
        if post_perm is not None:
            y = jnp.transpose(y, post_perm)
        return y

    if use_auto_axes:
        return jax.sharding.auto_axes(_run_body, out_sharding=resolved_out_sharding)(
            lhs_s, rhs_s, key_s, bias_arr
        )
    return _run_body(lhs_s, rhs_s, key_s, bias_arr)


def _align_operand_vma(l_arg: Any, r_arg: Any, k_arg: Any) -> tuple[Any, Any, Any]:
    """Promote operand leaves to the union of varying manual axes for ``shard_map(..., check_vma=True)``."""

    def _varying_axes(leaf: Any) -> frozenset[Any]:
        if not isinstance(leaf, (jax.Array, jax.core.Tracer)):
            return frozenset()
        mat = getattr(jax.typeof(leaf), "manual_axis_type", None)
        return (
            frozenset(getattr(mat, "varying", ())) if mat is not None else frozenset()
        )

    union_vma: set[Any] = set()
    for arg in (l_arg, r_arg, k_arg):
        if arg is None:
            continue
        for leaf in jax.tree_util.tree_leaves(arg):
            union_vma.update(_varying_axes(leaf))
    if not union_vma:
        return l_arg, r_arg, k_arg

    def _promote(leaf: Any) -> Any:
        if not isinstance(leaf, (jax.Array, jax.core.Tracer)):
            return leaf
        missing = tuple(sorted(union_vma - _varying_axes(leaf)))
        return jax.lax.pcast(leaf, missing, to="varying") if missing else leaf

    return (
        jax.tree_util.tree_map(_promote, l_arg),
        jax.tree_util.tree_map(_promote, r_arg),
        k_arg,
    )


# ---------------------------------------------------------------------------
# Public Entry Points
# ---------------------------------------------------------------------------


def dot_general(
    lhs: Array | QArray,
    rhs: Array | QArray,
    dimension_numbers: Any,
    *,
    policy: Policy,
    backend: BackendName = "native",
    vmap_axes: VmapAxesMode = "coalesce",
    precision: Any = None,
    preferred_element_type: DTypeLike | None = None,
    key: Array | None = None,
    shard_axes: ShardAxes | None = None,
    out_sharding: Any = None,
    require_hardware: bool = False,
) -> Array:
    """Pure-JAX low-precision ``dot_general`` over canonical ``(B_flat, Free, Contracting)`` GEMMs."""
    return _dot_general_core(
        lhs,
        rhs,
        dimension_numbers,
        policy=policy,
        backend=backend,
        vmap_axes=vmap_axes,
        precision=precision,
        preferred_element_type=preferred_element_type,
        key=key,
        shard_axes=shard_axes,
        out_sharding=out_sharding,
        require_hardware=require_hardware,
    )


def linear(
    x: Array | QArray,
    weight: Array | QArray,
    bias: Array | None = None,
    *,
    policy: Policy,
    backend: BackendName = "native",
    vmap_axes: VmapAxesMode = "coalesce",
    preferred_element_type: DTypeLike | None = None,
    key: Array | None = None,
    shard_axes: ShardAxes | None = None,
    out_sharding: Any = None,
    require_hardware: bool = False,
) -> Array:
    """Low-precision linear layer ``x @ weight.T + bias`` with ``weight: (out_features, in_features)``."""
    _validate_compute_operand(x, name="x")
    _validate_compute_operand(weight, name="weight")
    x_ndim = len(x.values.shape) if isinstance(x, QArray) else x.ndim
    w_ndim = len(weight.values.shape) if isinstance(weight, QArray) else weight.ndim
    if x_ndim < 1:
        msg = f"compute.linear requires x.ndim >= 1, got ndim={x_ndim}"
        raise ValueError(msg)
    if w_ndim != 2:
        msg = f"compute.linear requires 2D weight (out_features, in_features), got ndim={w_ndim}"
        raise ValueError(msg)
    return _dot_general_core(
        x,
        weight,
        (((-1,), (-1,)), ((), ())),
        policy=policy,
        backend=backend,
        vmap_axes=vmap_axes,
        precision=None,
        preferred_element_type=preferred_element_type,
        key=key,
        shard_axes=shard_axes,
        out_sharding=out_sharding,
        require_hardware=require_hardware,
        bias=bias,
    )


# ---------------------------------------------------------------------------
# Strict 2-Operand Einsum Parser
# ---------------------------------------------------------------------------


def _tokenize_einsum_term(term: str, *, label: str) -> list[str]:
    tokens: list[str] = []
    i = 0
    n = len(term)
    has_ellipsis = False
    while i < n:
        ch = term[i]
        if ch in _EINSUM_LETTERS:
            tokens.append(ch)
            i += 1
        elif ch == ".":
            if term[i : i + 3] != "...":
                msg = f"Invalid '.' in einsum {label} {term!r}; only '...' ellipsis is supported"
                raise ValueError(msg)
            if has_ellipsis:
                msg = f"Multiple '...' ellipses in einsum {label} {term!r}"
                raise ValueError(msg)
            has_ellipsis = True
            tokens.append("...")
            i += 3
        else:
            msg = f"Invalid character {ch!r} in einsum {label} {term!r}"
            raise ValueError(msg)
    return tokens


def _parse_two_operand_einsum(
    subscripts: str,
    lhs_shape: tuple[Any, ...],
    rhs_shape: tuple[Any, ...],
) -> tuple[
    tuple[tuple[int, ...], tuple[int, ...]],
    tuple[tuple[int, ...], tuple[int, ...]],
    tuple[int, ...] | None,
]:
    if type(subscripts) is not str:
        msg = f"einsum subscripts must be a str, got {type(subscripts).__name__}"
        raise TypeError(msg)
    cleaned = "".join(subscripts.split())
    if not cleaned:
        msg = "einsum subscripts must be non-empty"
        raise ValueError(msg)

    if "->" in cleaned:
        parts = cleaned.split("->")
        if len(parts) != 2:
            msg = f"einsum subscripts contain multiple '->': {subscripts!r}"
            raise ValueError(msg)
        lhs_rhs_str, out_str = parts
        explicit_out = True
    else:
        lhs_rhs_str = cleaned
        out_str = ""
        explicit_out = False

    in_terms = lhs_rhs_str.split(",")
    if len(in_terms) != 2:
        msg = (
            f"compute.einsum supports strictly 2 operands, got {len(in_terms)} "
            f"in {subscripts!r}"
        )
        raise ValueError(msg)

    lhs_toks = _tokenize_einsum_term(in_terms[0], label="lhs")
    rhs_toks = _tokenize_einsum_term(in_terms[1], label="rhs")

    # Reject repeated indices within a single operand (trace/diagonal).
    for label, toks in (("lhs", lhs_toks), ("rhs", rhs_toks)):
        letters = [t for t in toks if t != "..."]
        if len(letters) != len(set(letters)):
            msg = f"compute.einsum does not support repeated indices (trace/diagonal) in {label}: {subscripts!r}"
            raise ValueError(msg)

    lhs_has_ell = "..." in lhs_toks
    rhs_has_ell = "..." in rhs_toks

    lhs_letter_count = len(lhs_toks) - int(lhs_has_ell)
    rhs_letter_count = len(rhs_toks) - int(rhs_has_ell)
    lhs_ell_ndim = len(lhs_shape) - lhs_letter_count if lhs_has_ell else 0
    rhs_ell_ndim = len(rhs_shape) - rhs_letter_count if rhs_has_ell else 0

    if lhs_has_ell:
        if lhs_ell_ndim < 0:
            msg = f"einsum lhs spec {in_terms[0]!r} has more axes than lhs rank {len(lhs_shape)}"
            raise ValueError(msg)
    elif len(lhs_shape) != lhs_letter_count:
        msg = f"einsum lhs spec {in_terms[0]!r} expects rank {lhs_letter_count}, got {len(lhs_shape)}"
        raise ValueError(msg)

    if rhs_has_ell:
        if rhs_ell_ndim < 0:
            msg = f"einsum rhs spec {in_terms[1]!r} has more axes than rhs rank {len(rhs_shape)}"
            raise ValueError(msg)
    elif len(rhs_shape) != rhs_letter_count:
        msg = f"einsum rhs spec {in_terms[1]!r} expects rank {rhs_letter_count}, got {len(rhs_shape)}"
        raise ValueError(msg)

    if lhs_has_ell and rhs_has_ell and lhs_ell_ndim != rhs_ell_ndim:
        msg = (
            f"compute.einsum requires equal ellipsis ranks when '...' appears in both "
            f"operands, got lhs={lhs_ell_ndim}, rhs={rhs_ell_ndim} (no size-1 broadcasting)"
        )
        raise ValueError(msg)

    if explicit_out:
        out_toks = _tokenize_einsum_term(out_str, label="output")
        out_letters = [t for t in out_toks if t != "..."]
        if len(out_letters) != len(set(out_letters)):
            msg = f"einsum output contains repeated indices: {subscripts!r}"
            raise ValueError(msg)
        all_in_letters = set(lhs_toks) | set(rhs_toks)
        for tok in out_toks:
            if tok not in all_in_letters:
                msg = f"einsum output index {tok!r} does not appear in inputs: {subscripts!r}"
                raise ValueError(msg)
    else:
        counts: dict[str, int] = {}
        for t in (*lhs_toks, *rhs_toks):
            if t != "...":
                counts[t] = counts.get(t, 0) + 1
        out_toks = []
        if lhs_has_ell or rhs_has_ell:
            out_toks.append("...")
        out_toks.extend(sorted(k for k, c in counts.items() if c == 1))

    out_has_ell = "..." in out_toks

    # Expand '...' into unique synthetic axis symbols.
    ell_ndim = lhs_ell_ndim if lhs_has_ell else rhs_ell_ndim
    ell_syms = [f"__ell_{i}" for i in range(ell_ndim)]

    if (lhs_has_ell ^ rhs_has_ell) and not out_has_ell:
        msg = f"compute.einsum rejects single-operand ellipsis sum reduction: {subscripts!r}"
        raise ValueError(msg)

    def _expand(toks: list[str]) -> list[str]:
        res: list[str] = []
        for t in toks:
            if t == "...":
                res.extend(ell_syms)
            else:
                res.append(t)
        return res

    lhs_syms = _expand(lhs_toks)
    rhs_syms = _expand(rhs_toks)
    out_syms = _expand(out_toks)
    lhs_set = set(lhs_syms)
    rhs_set = set(rhs_syms)
    out_set = set(out_syms)

    # Reject single-operand sum reductions (index in only one input and absent from output).
    for sym in lhs_set ^ rhs_set:
        if sym not in out_set:
            msg = (
                f"compute.einsum does not support single-operand sum reduction over "
                f"index {sym!r} in {subscripts!r}"
            )
            raise ValueError(msg)

    shared = lhs_set & rhs_set
    batch_syms = [s for s in lhs_syms if s in shared and s in out_set]
    contract_syms = [s for s in lhs_syms if s in shared and s not in out_set]
    if not contract_syms:
        msg = (
            f"compute.einsum requires at least one contracting axis (outer products "
            f"are not supported): {subscripts!r}"
        )
        raise ValueError(msg)

    lhs_idx = {s: i for i, s in enumerate(lhs_syms)}
    rhs_idx = {s: i for i, s in enumerate(rhs_syms)}

    lhs_batch = tuple(lhs_idx[s] for s in batch_syms)
    rhs_batch = tuple(rhs_idx[s] for s in batch_syms)
    lhs_contract = tuple(lhs_idx[s] for s in contract_syms)
    rhs_contract = tuple(rhs_idx[s] for s in contract_syms)

    lhs_free_syms = [s for s in lhs_syms if s not in shared]
    rhs_free_syms = [s for s in rhs_syms if s not in shared]
    dot_out_syms = [*batch_syms, *lhs_free_syms, *rhs_free_syms]
    dot_pos = {s: i for i, s in enumerate(dot_out_syms)}
    perm = tuple(dot_pos[s] for s in out_syms)
    post_perm = None if perm == tuple(range(len(perm))) else perm
    return (lhs_contract, rhs_contract), (lhs_batch, rhs_batch), post_perm


def einsum(
    subscripts: str,
    lhs: Array | QArray,
    rhs: Array | QArray,
    *,
    policy: Policy,
    backend: BackendName = "native",
    vmap_axes: VmapAxesMode = "coalesce",
    preferred_element_type: DTypeLike | None = None,
    key: Array | None = None,
    shard_axes: ShardAxes | None = None,
    out_sharding: Any = None,
    require_hardware: bool = False,
) -> Array:
    """Strict 2-operand low-precision contraction lowering 1-to-1 to ``dot_general`` + optional transpose."""
    _, lhs_shape, _, _ = _validate_compute_operand(lhs, name="lhs")
    _, rhs_shape, _, _ = _validate_compute_operand(rhs, name="rhs")
    contract_pair, batch_pair, post_perm = _parse_two_operand_einsum(
        subscripts, lhs_shape, rhs_shape
    )
    return _dot_general_core(
        lhs,
        rhs,
        (contract_pair, batch_pair),
        policy=policy,
        backend=backend,
        vmap_axes=vmap_axes,
        precision=None,
        preferred_element_type=preferred_element_type,
        key=key,
        shard_axes=shard_axes,
        out_sharding=out_sharding,
        require_hardware=require_hardware,
        post_perm=post_perm,
    )
