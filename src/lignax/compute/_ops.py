"""Canonical 3-GEMM low-precision entry points: dot_general, linear, and 2-operand einsum."""

from __future__ import annotations

import functools
import math
import string
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.core
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np

from lignax.compute._capabilities import (
    _block_alignment_error,
    _check_hardware_lowering,
    _compute_contracting_pad,
    _frozen_backward_pass,
    _resolve_qarray_desc,
    _resolve_target_device,
)
from lignax.compute._policy import (
    _VALID_BACKENDS,
    _VALID_VMAP_AXES,
    HIGH_PRECISION,
    BackendName,
    GemmSpec,
    HighPrecisionPass,
    PassSpec,
    Policy,
    ShardAxes,
    VmapAxesMode,
    _canonicalize_qarray_encoding,
    _has_outer_scale,
    _is_transposition_invariant_canonical,
    _normalize_dot_dims,
    _NormalizedDotDims,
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
    xq_spec: _OperandLeafSpec | None
    forward_pad: int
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
    if not isinstance(op, QArray):
        arr_c = _canonicalize_float_operand(
            op, batch_axes, free_axes, contract_axes, b_flat, free_flat, k_flat
        )
        return _pack_operand(arr_c, widen_subbyte=False)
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
    backward: PassSpec | None = None,
) -> tuple[list[Array], _OperandLeafSpec]:
    dims = cfg.dims
    lhs = side == "lhs"
    leaves, spec = _prepare_prim_operand(
        op,
        raw_qarray=cfg.lhs_raw_qarray if lhs else cfg.rhs_raw_qarray,
        canon_encoding=cfg.lhs_canon_encoding if lhs else cfg.rhs_canon_encoding,
        batch_axes=dims.lhs_batch if lhs else dims.rhs_batch,
        free_axes=dims.lhs_free if lhs else dims.rhs_free,
        contract_axes=dims.lhs_contract if lhs else dims.rhs_contract,
        b_flat=dims.b_flat,
        free_flat=dims.m_flat if lhs else dims.n_flat,
        k_flat=dims.k_flat,
        # CUDA scan residuals must use whole-byte storage.
        widen_subbyte=backward is not None,
    )
    fprop = cfg.policy.fprop
    if (
        cfg.policy.backward_from_forward
        and not spec.is_qarray
        and isinstance(fprop, GemmSpec)
        and isinstance(backward, GemmSpec)
    ):
        source = fprop.lhs if lhs else fprop.rhs
        if not isinstance(source, HighPrecisionPass):
            spec = replace(spec, forward_quantizer=source, forward_pad=cfg.forward_pad)
    return leaves, spec


def _has_nonzero_tangent(tangent: Any) -> bool:
    return any(
        type(leaf) is not jax.custom_derivatives.SymbolicZero
        for leaf in jtu.tree_leaves(tangent)
    )


def _emulated_pass(
    spec: PassSpec, *, frozen_lhs: bool = False, frozen_rhs: bool = False
) -> PassSpec:
    """A materialized QArray is already on its grid. Only cast its peer."""
    if isinstance(spec, HighPrecisionPass) or not (frozen_lhs or frozen_rhs):
        return spec
    return GemmSpec(
        HIGH_PRECISION if frozen_lhs else spec.lhs,
        HIGH_PRECISION if frozen_rhs else spec.rhs,
    )


def _bind_fprop(
    cfg: _StaticDotConfig,
    lhs: Array | QArray,
    rhs: Array | QArray,
    key: Array | None,
    *,
    save_xq: bool,
) -> tuple[Array, ...]:
    spec = cfg.policy.fprop
    if cfg.backend == "emulated":
        spec = _emulated_pass(
            spec, frozen_lhs=cfg.lhs_is_qarray, frozen_rhs=cfg.rhs_is_qarray
        )
    lhs_leaves, lhs_spec = _prepare_side(cfg, lhs, "lhs")
    rhs_leaves, rhs_spec = _prepare_side(cfg, rhs, "rhs")
    has_key = key is not None
    key_leaves = (key,) if has_key else ()
    return compute_fprop_p.bind(
        *lhs_leaves,
        *rhs_leaves,
        *key_leaves,
        lhs_spec=lhs_spec,
        rhs_spec=rhs_spec,
        has_key=has_key,
        pass_spec=spec,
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


@functools.partial(jax.custom_jvp, nondiff_argnums=(0,))
def _execute_dot_jvp(
    cfg: _StaticDotConfig,
    lhs: Any,
    rhs: Any,
    key: Any,
) -> Array:
    (y_canon,) = _bind_fprop(cfg, lhs, rhs, key, save_xq=False)
    return _uncanonicalize_output(y_canon, cfg.dims)


def _bind_adjoint(
    cfg: _StaticDotConfig,
    tangent: Array,
    peer: tuple[list[Array], _OperandLeafSpec],
    key: Array | None,
    *,
    pass_spec: PassSpec,
    linear_is_lhs: bool,
    vmap_axes: VmapAxesMode,
) -> Array:
    dims = cfg.dims
    canonical = _canonicalize_float_operand(
        tangent,
        dims.lhs_batch if linear_is_lhs else dims.rhs_batch,
        dims.lhs_free if linear_is_lhs else dims.rhs_free,
        dims.lhs_contract if linear_is_lhs else dims.rhs_contract,
        dims.b_flat,
        dims.m_flat if linear_is_lhs else dims.n_flat,
        dims.k_flat,
    )
    leaves, spec = peer
    if cfg.backend == "emulated":
        # A decoded forward cast can still require a new backward grid.
        pass_spec = _emulated_pass(
            pass_spec, frozen_rhs=spec.is_qarray and spec.forward_quantizer is None
        )
    prim = compute_dgrad_adjoint_p if linear_is_lhs else compute_wgrad_adjoint_p
    return prim.bind(
        canonical,
        *leaves,
        *((key,) if key is not None else ()),
        peer_spec=spec,
        has_key=key is not None,
        pass_spec=pass_spec,
        backend=cfg.backend,
        pad_contracting=cfg.policy.pad_contracting,
        preferred_element_type=cfg.preferred_element_type,
        tangent_dtype=cfg.lhs_tangent_dtype if linear_is_lhs else cfg.rhs_tangent_dtype,
        precision=cfg.precision,
        shard_axes=cfg.shard_axes,
        require_hardware=cfg.require_hardware,
        vmap_axes=vmap_axes,
        coalesced_batch_dims=(),
        independent_batch_specs=(),
    )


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

    grad_lhs, grad_rhs = cfg.policy.grad_lhs, cfg.policy.grad_rhs
    wgrad_axes = cfg.vmap_axes
    if lhs_pert and cfg.rhs_is_qarray:
        grad_lhs = _frozen_backward_pass(
            cfg.policy,
            gemm="grad_lhs",
            backend=cfg.backend,
            peer_canon_enc=cfg.rhs_canon_encoding,
            peer_axes=(len(dims.rhs_free), len(dims.rhs_contract)),
        )
    if rhs_pert and cfg.lhs_is_qarray:
        grad_rhs = _frozen_backward_pass(
            cfg.policy,
            gemm="grad_rhs",
            backend=cfg.backend,
            peer_canon_enc=cfg.lhs_canon_encoding,
            peer_axes=(len(dims.lhs_free), len(dims.lhs_contract)),
        )

        # A frozen tensor-scale activation cannot share one scale across
        # examples. Keep its cotangent quantization local on both backends.
        if (
            isinstance(grad_rhs, GemmSpec)
            and not isinstance(grad_rhs.lhs, HighPrecisionPass)
            and cfg.lhs_canon_encoding is not None
            and _has_outer_scale(cfg.lhs_canon_encoding)
        ):
            wgrad_axes = "independent"

    save_xq = cfg.xq_spec is not None and rhs_pert
    y_canon, *xq_leaves = _bind_fprop(cfg, lhs, rhs, key, save_xq=save_xq)
    t_out_canon: Array | None = None

    if lhs_pert:
        t_out_canon = _bind_adjoint(
            cfg,
            t_lhs,
            _prepare_side(cfg, rhs, "rhs", backward=grad_lhs),
            key,
            pass_spec=grad_lhs,
            linear_is_lhs=True,
            vmap_axes=cfg.vmap_axes,
        )

    if rhs_pert:
        lhs_peer = (
            (xq_leaves, cfg.xq_spec)
            if cfg.xq_spec is not None
            else _prepare_side(cfg, lhs, "lhs", backward=grad_rhs)
        )
        t_y_rhs = _bind_adjoint(
            cfg,
            t_rhs,
            lhs_peer,
            key,
            pass_spec=grad_rhs,
            linear_is_lhs=False,
            vmap_axes=wgrad_axes,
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


class _Operand(NamedTuple):
    value: Array | QArray
    shape: tuple[Any, ...]
    dtype: jnp.dtype


def _validate_compute_operand(op: Any, *, name: str) -> _Operand:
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
        return _Operand(op, tuple(op.values.shape), jnp.dtype(op.compute_dtype))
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
    return _Operand(arr, tuple(arr.shape), arr.dtype)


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
    vmap_axes: VmapAxesMode,
    dims: _NormalizedDotDims,
    lhs_dtype_name: str,
) -> _OperandLeafSpec | None:
    fprop = policy.fprop
    grad_rhs = policy.grad_rhs
    if (
        isinstance(fprop, HighPrecisionPass)
        or isinstance(fprop.lhs, HighPrecisionPass)
        or isinstance(grad_rhs, HighPrecisionPass)
    ):
        return None
    # Replaying the forward cast permits any backward layout. Direct
    # reuse requires the same deterministic, transpose-invariant grid.
    if not policy.backward_from_forward and (
        fprop.rht is not None
        or grad_rhs.rht is not None
        or fprop.lhs != grad_rhs.rhs
        or fprop.lhs.requires_key
    ):
        return None
    enc = fprop.lhs.encoding
    if not isinstance(enc.format, FloatFormat) or not enc.scales[0].symmetric:
        return None
    if not policy.backward_from_forward:
        if not _is_transposition_invariant_canonical(
            enc,
            num_free_axes=len(dims.lhs_free),
            num_contract_axes=len(dims.lhs_contract),
        ):
            return None
        if vmap_axes == "coalesce" and _has_outer_scale(enc):
            return None
    if _block_alignment_error(enc, dims.m_flat, axis=-2):
        return None

    return _OperandLeafSpec(
        is_qarray=True,
        encoding=enc,
        compute_dtype=lhs_dtype_name,
        has_zp=False,
        has_gs=(len(enc.scales) == 2),
        widened_subbyte=True,
        forward_quantizer=fprop.lhs if policy.backward_from_forward else None,
    )


def _make_sds_proxy(op: Array | QArray, dtype: jnp.dtype) -> jax.ShapeDtypeStruct:
    arr = op.values if isinstance(op, QArray) else op
    sharding = (
        jax.typeof(arr).sharding
        if isinstance(arr, (jax.Array, jax.core.Tracer))
        else getattr(arr, "sharding", None)
    )
    return jax.ShapeDtypeStruct(tuple(arr.shape), dtype, sharding=sharding)


def _needs_raw_qarray(
    op: Array | QArray,
    canon_enc: Encoding | None,
    backend: BackendName,
) -> bool:
    return bool(
        isinstance(op, QArray)
        and (
            backend == "emulated"
            or canon_enc is None
            or not op.encoding.scales[0].symmetric
            or not isinstance(op.encoding.format, FloatFormat)
        )
    )


def _dot_general_core(
    lhs: _Operand,
    rhs: _Operand,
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

    lhs_op, lhs_shape, lhs_f_dt = lhs
    rhs_op, rhs_shape, rhs_f_dt = rhs
    lhs_is_q = isinstance(lhs_op, QArray)
    rhs_is_q = isinstance(rhs_op, QArray)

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
    forward_pad = 0
    xq_spec = None
    if isinstance(fprop, GemmSpec):
        if fprop.rht is not None and (lhs_is_q or rhs_is_q):
            raise ComputeCompatibilityError(
                backend,
                "fprop",
                "online RHT cannot be used on fprop when consuming a frozen QArray",
            )
        fprop_lhs_desc = _resolve_qarray_desc(
            fprop.lhs,
            lhs_op,
            lhs_canon_enc,
            lhs_q_err,
            backend=backend,
            gemm="fprop",
            side="lhs",
        )
        fprop_rhs_desc = _resolve_qarray_desc(
            fprop.rhs,
            rhs_op,
            rhs_canon_enc,
            rhs_q_err,
            backend=backend,
            gemm="fprop",
            side="rhs",
        )
        cls = classify_gemm_operands(fprop_lhs_desc, fprop_rhs_desc, backend)
        if cls.lowering == "unsupported":
            raise ComputeCompatibilityError(
                backend, "fprop", cls.reason or "unsupported fprop configuration"
            )
        # A frozen side rules out replay and the activation cache. For two
        # floating operands, match the full forward alignment on replay.
        if not (lhs_is_q or rhs_is_q) and type(dims.k_flat) is int and dims.k_flat:
            forward_pad = _compute_contracting_pad(
                dims.k_flat,
                fprop.lhs,
                fprop.rhs,
                fprop.rht,
                cls,
                pad_contracting=policy.pad_contracting,
                backend=backend,
                gemm="fprop",
            )
            if not forward_pad:
                xq_spec = _compute_cache_lhs_xq(
                    policy=policy,
                    vmap_axes=vmap_axes,
                    dims=dims,
                    lhs_dtype_name=lhs_f_dt.name,
                )
        if require_hardware and cls.lowering in ("xla_fp8", "scaled_matmul"):
            dev = _resolve_target_device(lhs_op, rhs_op, gemm="fprop")
            _check_hardware_lowering(
                cls.lowering, cls.scaled_matmul_format, dev, gemm="fprop"
            )

    def _finish(y: Array, bi: Array | None) -> Array:
        if bi is not None:
            y = y + bi.astype(y.dtype)
        return y if post_perm is None else jnp.transpose(y, post_perm)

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
                return _finish(y, bi)

            inferred = jax.eval_shape(_infer_fn, lhs_proxy, rhs_proxy, bias_proxy)
            resolved_out_sharding = inferred.sharding

    # Symbolic-safe 0-length short-circuit (after all static validations).
    if any(
        type(d) is int and d == 0
        for d in (dims.b_flat, dims.m_flat, dims.n_flat, dims.k_flat)
    ):
        # An empty contraction still projects onto the bias and carries its gradient.
        def _empty(bi: Array | None) -> Array:
            return _finish(jnp.zeros(dims.out_shape, dtype=out_dt), bi)

        if use_auto_axes:
            return jax.sharding.auto_axes(_empty, out_sharding=resolved_out_sharding)(
                bias_arr
            )
        return _empty(bias_arr)

    # Determine QArray backward mode and raw-QArray flag.
    lhs_raw_qarray = _needs_raw_qarray(lhs_op, lhs_canon_enc, backend)
    rhs_raw_qarray = _needs_raw_qarray(rhs_op, rhs_canon_enc, backend)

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
        xq_spec=xq_spec,
        forward_pad=forward_pad,
        lhs_tangent_dtype=lhs_f_dt.name,
        rhs_tangent_dtype=rhs_f_dt.name,
    )

    # Isolate frozen QArray and PRNG key leaves with stop_gradient outside custom_jvp.
    lhs_s = _stop_gradient_qarray(lhs_op) if isinstance(lhs_op, QArray) else lhs_op
    rhs_s = _stop_gradient_qarray(rhs_op) if isinstance(rhs_op, QArray) else rhs_op
    key_s = None if key is None else jax.lax.stop_gradient(key)

    def _run_body(l_arg: Any, r_arg: Any, k_arg: Any, b_arg: Any) -> Array:
        l_arg, r_arg, k_arg = _align_operand_vma(l_arg, r_arg, k_arg)
        return _finish(_execute_dot_jvp(cfg, l_arg, r_arg, k_arg), b_arg)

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
        _validate_compute_operand(lhs, name="lhs"),
        _validate_compute_operand(rhs, name="rhs"),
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
    lhs = _validate_compute_operand(x, name="x")
    rhs = _validate_compute_operand(weight, name="weight")
    x_ndim = len(lhs.shape)
    w_ndim = len(rhs.shape)
    if x_ndim < 1:
        msg = f"compute.linear requires x.ndim >= 1, got ndim={x_ndim}"
        raise ValueError(msg)
    if w_ndim != 2:
        msg = f"compute.linear requires 2D weight (out_features, in_features), got ndim={w_ndim}"
        raise ValueError(msg)
    return _dot_general_core(
        lhs,
        rhs,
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
    left = _validate_compute_operand(lhs, name="lhs")
    right = _validate_compute_operand(rhs, name="rhs")
    contract_pair, batch_pair, post_perm = _parse_two_operand_einsum(
        subscripts, left.shape, right.shape
    )
    return _dot_general_core(
        left,
        right,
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
