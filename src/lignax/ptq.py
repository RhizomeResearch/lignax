"""Bounded-memory single-Cholesky matrix PTQ (GPTQ), soft-rounding primitives, and plan applier."""

from __future__ import annotations

import functools
import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NoReturn

import jax
import jax.core
import jax.numpy as jnp
import jax.scipy.linalg
import jax.tree_util as jtu
import numpy as np

from lignax import calibrate, formats, numerics
from lignax.errors import _safe_getattr
from lignax.paths import _is_real_float_leaf, iter_tree_leaves, map_tree_leaves
from lignax.plan import (
    ManifestEntry,
    PlanManifest,
    QuantPlan,
    _default_lignax_version,
    _evaluate_plan_matches,
    extract_manifest,
    verify_plan_compatibility,
)
from lignax.qarray import QArray
from lignax.quantizer import FakeQuantized
from lignax.rounding import (
    _E8M0_DTYPE,
    _canonicalize_zero_f32,
    _check_real_floating,
    _hard_clip,
)
from lignax.spec import (
    Block,
    Channel,
    Encoding,
    QSpec,
    ScaleLevel,
    Tensor,
    _require_exact_keys,
    fixed,
    normalize_float_dtype_name,
    validate_aux_data_object,
)

if TYPE_CHECKING:
    from jax import Array
    from jax.typing import DTypeLike

PTQMethod = Literal["rtn", "mse", "gptq"]
MissingStatsPolicy = Literal["error", "rtn"]

_VALID_PTQ_METHODS: frozenset[str] = frozenset({"rtn", "mse", "gptq"})
_VALID_MISSING_POLICIES: frozenset[str] = frozenset({"error", "rtn"})
_UNSET: Any = object()


def _reject_nonfinite_json_constant(token: str) -> Any:
    msg = f"Non-finite JSON constant {token!r} is not allowed"
    raise ValueError(msg)


def _strict_json_loads(payload: str) -> Any:
    if type(payload) is not str:
        msg = f"JSON payload must be a str, got {type(payload).__name__}"
        raise TypeError(msg)
    return json.loads(payload, parse_constant=_reject_nonfinite_json_constant)


def _strict_json_dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _reraise_with_context(exc: Exception, msg: str) -> NoReturn:
    if type(exc) in (
        ValueError,
        TypeError,
        RuntimeError,
        ArithmeticError,
        LookupError,
    ):
        raise type(exc)(msg) from exc
    exc.add_note(msg)
    raise exc


def _sum_1d_mask_u64(mask_1d: Array) -> tuple[Array, Array]:
    n = mask_1d.shape[0]
    if n == 0:
        return jnp.uint32(0), jnp.uint32(0)
    chunk = 1 << 30
    if n <= chunk:
        return jnp.sum(mask_1d.astype(jnp.uint32), dtype=jnp.uint32), jnp.uint32(0)
    lo = jnp.uint32(0)
    hi = jnp.uint32(0)
    for start in range(0, n, chunk):
        part = jnp.sum(
            mask_1d[start : start + chunk].astype(jnp.uint32), dtype=jnp.uint32
        )
        lo, hi = calibrate._add_u64(lo, hi, part, jnp.uint32(0))
    return lo, hi


# ---------------------------------------------------------------------------
# InputStats Running-Sum Monoid
# ---------------------------------------------------------------------------


def _validate_input_stats(st: InputStats) -> int:
    for name in (
        "xxt",
        "x_sum",
        "act_abs_sum",
        "sample_count_lo",
        "sample_count_hi",
        "nonfinite_count_lo",
        "nonfinite_count_hi",
    ):
        val = getattr(st, name)
        if val is None or not hasattr(val, "shape") or not hasattr(val, "dtype"):
            msg = (
                f"InputStats.{name} must be a non-None array, got {type(val).__name__}"
            )
            raise ValueError(msg)
    xxt_shape = tuple(st.xxt.shape)
    if len(xxt_shape) != 2 or xxt_shape[0] != xxt_shape[1] or xxt_shape[0] == 0:
        msg = f"InputStats.xxt must be a non-empty square 2D matrix, got shape {xxt_shape}"
        raise ValueError(msg)
    d_in = int(xxt_shape[0])
    if tuple(st.x_sum.shape) != (d_in,) or tuple(st.act_abs_sum.shape) != (d_in,):
        msg = (
            f"InputStats vector fields must have shape ({d_in},), got "
            f"x_sum={tuple(st.x_sum.shape)}, act_abs_sum={tuple(st.act_abs_sum.shape)}"
        )
        raise ValueError(msg)
    for cname in (
        "sample_count_lo",
        "sample_count_hi",
        "nonfinite_count_lo",
        "nonfinite_count_hi",
    ):
        c_sh = tuple(getattr(st, cname).shape)
        if c_sh != ():
            msg = f"InputStats.{cname} must be a 0D scalar, got shape {c_sh}"
            raise ValueError(msg)
    return d_in


@dataclass(frozen=True, eq=False)
class InputStats:
    """Associative running-sum monoid accumulating per-site second-order Gram sums and moments."""

    _lignax_frozen_stat_node: ClassVar[bool] = True

    xxt: Any
    x_sum: Any
    act_abs_sum: Any
    sample_count_lo: Any
    sample_count_hi: Any
    nonfinite_count_lo: Any
    nonfinite_count_hi: Any

    @classmethod
    def observe(
        cls,
        x: Array,
        *,
        valid_mask: Array | None = None,
    ) -> InputStats:
        """Observe ``(..., d_in)`` activations into float32 ``Precision.HIGHEST`` running sums."""
        _check_real_floating(x, name="x")
        if x.ndim < 1 or x.shape[-1] == 0:
            msg = f"InputStats.observe requires x.ndim >= 1 and d_in > 0, got shape {tuple(x.shape)}"
            raise ValueError(msg)
        d_in = x.shape[-1]
        lead_shape = tuple(x.shape[:-1])
        n_rows = math.prod(lead_shape)

        if valid_mask is not None:
            mask_arr = jnp.asarray(valid_mask)
            if not jnp.issubdtype(mask_arr.dtype, jnp.bool_):
                msg = f"valid_mask must have boolean dtype, got {mask_arr.dtype}"
                raise TypeError(msg)
            if tuple(mask_arr.shape) != lead_shape:
                msg = f"valid_mask.shape {tuple(mask_arr.shape)} must equal x.shape[:-1] {lead_shape}"
                raise ValueError(msg)
            mask_1d = mask_arr.reshape(n_rows)
        else:
            mask_1d = jnp.ones((n_rows,), dtype=jnp.bool_)

        if n_rows == 0:
            return cls(
                xxt=jnp.zeros((d_in, d_in), dtype=jnp.float32),
                x_sum=jnp.zeros((d_in,), dtype=jnp.float32),
                act_abs_sum=jnp.zeros((d_in,), dtype=jnp.float32),
                sample_count_lo=jnp.uint32(0),
                sample_count_hi=jnp.uint32(0),
                nonfinite_count_lo=jnp.uint32(0),
                nonfinite_count_hi=jnp.uint32(0),
            )

        # Cast to float32 before squaring/matmul so FP16/BF16 entries never overflow 65504.
        x_2d = x.astype(jnp.float32).reshape(n_rows, d_in)
        row_finite = jnp.all(jnp.isfinite(x_2d), axis=-1)
        valid_rows = mask_1d & row_finite
        nonfinite_rows = mask_1d & (~row_finite)

        x_clean = jnp.where(valid_rows[:, None], x_2d, jnp.float32(0.0))
        xxt = jnp.matmul(x_clean.T, x_clean, precision=jax.lax.Precision.HIGHEST)
        x_sum = jnp.sum(x_clean, axis=0, dtype=jnp.float32)
        act_abs_sum = jnp.sum(jnp.abs(x_clean), axis=0, dtype=jnp.float32)
        s_lo, s_hi = _sum_1d_mask_u64(valid_rows)
        nf_lo, nf_hi = _sum_1d_mask_u64(nonfinite_rows)

        return cls(
            xxt=xxt,
            x_sum=x_sum,
            act_abs_sum=act_abs_sum,
            sample_count_lo=s_lo,
            sample_count_hi=s_hi,
            nonfinite_count_lo=nf_lo,
            nonfinite_count_hi=nf_hi,
        )

    @classmethod
    def merge(cls, a: InputStats, b: InputStats) -> InputStats:
        """Associative device merge of two ``InputStats`` summaries."""
        if not isinstance(a, InputStats) or not isinstance(b, InputStats):
            msg = "InputStats.merge requires two InputStats instances"
            raise TypeError(msg)
        d_a = _validate_input_stats(a)
        d_b = _validate_input_stats(b)
        if d_a != d_b:
            msg = f"Cannot merge InputStats with mismatched shapes: {tuple(a.xxt.shape)} vs {tuple(b.xxt.shape)}"
            raise ValueError(msg)
        s_lo, s_hi = calibrate._add_u64(
            a.sample_count_lo, a.sample_count_hi, b.sample_count_lo, b.sample_count_hi
        )
        nf_lo, nf_hi = calibrate._add_u64(
            a.nonfinite_count_lo,
            a.nonfinite_count_hi,
            b.nonfinite_count_lo,
            b.nonfinite_count_hi,
        )
        return cls(
            xxt=jnp.asarray(a.xxt, dtype=jnp.float32)
            + jnp.asarray(b.xxt, dtype=jnp.float32),
            x_sum=jnp.asarray(a.x_sum, dtype=jnp.float32)
            + jnp.asarray(b.x_sum, dtype=jnp.float32),
            act_abs_sum=jnp.asarray(a.act_abs_sum, dtype=jnp.float32)
            + jnp.asarray(b.act_abs_sum, dtype=jnp.float32),
            sample_count_lo=s_lo,
            sample_count_hi=s_hi,
            nonfinite_count_lo=nf_lo,
            nonfinite_count_hi=nf_hi,
        )

    @classmethod
    def merge_host(cls, stats_seq: Sequence[InputStats]) -> InputStats:
        """Pure-NumPy CPU merge of ``InputStats`` summaries (zero JAX device calls)."""
        if not stats_seq:
            msg = "InputStats.merge_host requires at least one InputStats"
            raise ValueError(msg)
        first = stats_seq[0]
        if not isinstance(first, InputStats):
            msg = f"Expected InputStats, got {type(first).__name__}"
            raise TypeError(msg)
        d_in = _validate_input_stats(first)
        xxt_shape = (d_in, d_in)

        acc_xxt = np.zeros((d_in, d_in), dtype=np.float32)
        acc_xsum = np.zeros((d_in,), dtype=np.float32)
        acc_abssum = np.zeros((d_in,), dtype=np.float32)
        acc_sample = np.uint64(0)
        acc_nonfinite = np.uint64(0)

        for st in stats_seq:
            if not isinstance(st, InputStats):
                msg = f"Expected InputStats, got {type(st).__name__}"
                raise TypeError(msg)
            if tuple(getattr(st.xxt, "shape", ())) != xxt_shape:
                msg = f"Cannot merge InputStats with mismatched shapes: {xxt_shape} vs {getattr(st.xxt, 'shape', None)}"
                raise ValueError(msg)
            _validate_input_stats(st)
            cur_xxt = np.asarray(st.xxt, dtype=np.float32)
            acc_xxt = acc_xxt + cur_xxt
            acc_xsum = acc_xsum + np.asarray(st.x_sum, dtype=np.float32)
            acc_abssum = acc_abssum + np.asarray(st.act_abs_sum, dtype=np.float32)
            acc_sample = np.uint64(
                acc_sample
                + np.uint64(
                    calibrate._combine_np_u64(st.sample_count_lo, st.sample_count_hi)
                )
            )
            acc_nonfinite = np.uint64(
                acc_nonfinite
                + np.uint64(
                    calibrate._combine_np_u64(
                        st.nonfinite_count_lo, st.nonfinite_count_hi
                    )
                )
            )

        s_lo, s_hi = calibrate._split_np_u32(acc_sample)
        nf_lo, nf_hi = calibrate._split_np_u32(acc_nonfinite)
        return cls(
            xxt=acc_xxt,
            x_sum=acc_xsum,
            act_abs_sum=acc_abssum,
            sample_count_lo=s_lo,
            sample_count_hi=s_hi,
            nonfinite_count_lo=nf_lo,
            nonfinite_count_hi=nf_hi,
        )

    def _validated_denom_f32(self) -> Array:
        _validate_input_stats(self)
        s_lo = jnp.asarray(self.sample_count_lo, dtype=jnp.uint32)
        s_hi = jnp.asarray(self.sample_count_hi, dtype=jnp.uint32)
        nf_lo = jnp.asarray(self.nonfinite_count_lo, dtype=jnp.uint32)
        nf_hi = jnp.asarray(self.nonfinite_count_hi, dtype=jnp.uint32)
        is_traced = any(
            isinstance(v, jax.core.Tracer) for v in (s_lo, s_hi, nf_lo, nf_hi)
        )
        if not is_traced:
            if int(nf_lo) != 0 or int(nf_hi) != 0:
                msg = (
                    "InputStats contains non-finite observations (nonfinite_count > 0)"
                )
                raise ValueError(msg)
            n_u64 = (int(s_hi) << 32) | int(s_lo)
            if n_u64 == 0:
                msg = "InputStats has zero valid samples (sample_count == 0)"
                raise ValueError(msg)
            return jnp.float32(float(n_u64))
        return calibrate._u64_to_f32(s_lo, s_hi)

    def hessian(self) -> Array:
        """Return normalized empirical Hessian ``(X^T X) / N`` in ``float32``."""
        denom = self._validated_denom_f32()
        return jnp.asarray(self.xxt, dtype=jnp.float32) / denom

    def mean(self) -> Array:
        """Return normalized input channel mean ``(X^T 1) / N`` in ``float32``."""
        denom = self._validated_denom_f32()
        return jnp.asarray(self.x_sum, dtype=jnp.float32) / denom

    def act_abs_mean(self) -> Array:
        """Return normalized channel L1 magnitude ``(|X|^T 1) / N`` in ``float32``."""
        denom = self._validated_denom_f32()
        return jnp.asarray(self.act_abs_sum, dtype=jnp.float32) / denom

    def __repr__(self) -> str:
        sh = _safe_getattr(self.xxt, "shape")
        return f"InputStats(xxt_shape={sh})"


calibrate._register_simple_pytree(
    InputStats,
    (
        "xxt",
        "x_sum",
        "act_abs_sum",
        "sample_count_lo",
        "sample_count_hi",
        "nonfinite_count_lo",
        "nonfinite_count_hi",
    ),
)


# ---------------------------------------------------------------------------
# Damped Single Reversed-Cholesky and HessianFactor
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class CholeskyStatus:
    """Device telemetry PyTree emitted by ``damped_cholesky`` and ``factor_hessian``."""

    _lignax_frozen_stat_node: ClassVar[bool] = True

    converged: Any
    effective_damping: Any
    damp_retries: Any
    dead_columns: Any
    nonfinite_input: Any

    def __repr__(self) -> str:
        conv = _safe_getattr(self, "converged")
        return f"CholeskyStatus(converged={conv})"


calibrate._register_simple_pytree(
    CholeskyStatus,
    (
        "converged",
        "effective_damping",
        "damp_retries",
        "dead_columns",
        "nonfinite_input",
    ),
)


@dataclass(frozen=True, eq=False)
class HessianFactor:
    """Reusable upper-triangular inverse Cholesky factor ``U`` (``U^T U = H_damped^{-1}``)."""

    _lignax_frozen_stat_node: ClassVar[bool] = True

    u_inv: Any
    perm: Any
    inv_perm: Any
    dead_mask: Any
    status: Any
    is_permuted: bool | None = None

    def __repr__(self) -> str:
        sh = _safe_getattr(self.u_inv, "shape")
        return f"HessianFactor(shape={sh})"


calibrate._register_simple_pytree(
    HessianFactor,
    ("u_inv", "perm", "inv_perm", "dead_mask", "status"),
    ("is_permuted",),
)


def _validate_hessian_factor(factor: HessianFactor, d_in: int) -> bool:
    validate_aux_data_object(factor.is_permuted, context="HessianFactor.is_permuted")
    if factor.is_permuted is not None and type(factor.is_permuted) is not bool:
        msg = f"HessianFactor.is_permuted must be a bool or None, got {factor.is_permuted!r}"
        raise ValueError(msg)
    for fname in ("u_inv", "perm", "inv_perm", "dead_mask", "status"):
        if getattr(factor, fname) is None:
            msg = f"HessianFactor.{fname} must not be None"
            raise ValueError(msg)
    if not isinstance(factor.status, CholeskyStatus) or any(
        getattr(factor.status, sf) is None
        for sf in (
            "converged",
            "effective_damping",
            "damp_retries",
            "dead_columns",
            "nonfinite_input",
        )
    ):
        msg = "HessianFactor.status must be a valid CholeskyStatus instance"
        raise ValueError(msg)
    _check_real_floating(factor.u_inv, name="HessianFactor.u_inv")
    if tuple(factor.u_inv.shape) != (d_in, d_in):
        msg = f"HessianFactor shape {tuple(factor.u_inv.shape)} does not match (d_in, d_in)=({d_in}, {d_in})"
        raise ValueError(msg)
    for pname, parr in (("perm", factor.perm), ("inv_perm", factor.inv_perm)):
        if (
            not hasattr(parr, "shape")
            or not hasattr(parr, "dtype")
            or jnp.issubdtype(parr.dtype, jnp.bool_)
            or not jnp.issubdtype(parr.dtype, jnp.integer)
            or tuple(parr.shape) != (d_in,)
        ):
            msg = f"HessianFactor.{pname} must be a 1D integer array of shape ({d_in},)"
            raise ValueError(msg)
    dm = factor.dead_mask
    if (
        not hasattr(dm, "shape")
        or not hasattr(dm, "dtype")
        or not jnp.issubdtype(dm.dtype, jnp.bool_)
        or tuple(dm.shape) != (d_in,)
    ):
        msg = f"HessianFactor.dead_mask must be a 1D boolean array of shape ({d_in},)"
        raise ValueError(msg)

    if not isinstance(factor.perm, jax.core.Tracer) and not isinstance(
        factor.inv_perm, jax.core.Tracer
    ):
        p_np = np.asarray(factor.perm, dtype=np.int64)
        inv_np = np.asarray(factor.inv_perm, dtype=np.int64)
        ident_np = np.arange(d_in, dtype=np.int64)
        if p_np.min() < 0 or p_np.max() >= d_in or len(np.unique(p_np)) != d_in:
            msg = f"HessianFactor.perm must be a bijection over 0..{d_in - 1}"
            raise ValueError(msg)
        if (
            inv_np.min() < 0
            or inv_np.max() >= d_in
            or not np.array_equal(p_np[inv_np], ident_np)
        ):
            msg = (
                "HessianFactor.inv_perm must be the exact inverse of HessianFactor.perm"
            )
            raise ValueError(msg)
        actual = not np.array_equal(p_np, ident_np)
        if factor.is_permuted is not None and factor.is_permuted != actual:
            msg = f"HessianFactor.is_permuted ({factor.is_permuted}) disagrees with concrete perm"
            raise ValueError(msg)
        return actual
    return True if factor.is_permuted is None else factor.is_permuted


def _validate_damping_args(
    percdamp: float | Array,
    adaptive_damping: bool,
    max_damp_retries: int,
) -> tuple[Array, int]:
    if isinstance(percdamp, jax.core.Tracer):
        _check_real_floating(percdamp, name="percdamp")
        if percdamp.ndim != 0:
            msg = f"percdamp must be a scalar float, got shape {tuple(percdamp.shape)}"
            raise ValueError(msg)
        pdamp = percdamp.astype(jnp.float32)
    else:
        if (
            isinstance(percdamp, bool)
            or not isinstance(percdamp, (int, float))
            or not math.isfinite(percdamp)
            or float(percdamp) <= 0.0
        ):
            msg = f"percdamp must be a positive finite float, got {percdamp!r}"
            raise ValueError(msg)
        pdamp = jnp.float32(percdamp)
    if type(adaptive_damping) is not bool:
        msg = f"adaptive_damping must be a bool, got {adaptive_damping!r}"
        raise ValueError(msg)
    if type(max_damp_retries) is not int or max_damp_retries < 0:
        msg = f"max_damp_retries must be a non-negative int, got {max_damp_retries!r}"
        raise ValueError(msg)
    return pdamp, (max_damp_retries if adaptive_damping else 0)


def _damped_cholesky_core(
    h_f32: Array,
    *,
    pdamp: Array,
    eff_retries: int,
    already_symmetric: bool = False,
) -> tuple[Array, CholeskyStatus]:
    d = h_f32.shape[0]
    idx = jnp.arange(d, dtype=jnp.int32)

    def _on_nonfinite() -> tuple[Array, CholeskyStatus]:
        return (
            jnp.eye(d, dtype=jnp.float32),
            CholeskyStatus(
                converged=jnp.bool_(False),
                effective_damping=jnp.float32(0.0),
                damp_retries=jnp.int32(0),
                dead_columns=jnp.int32(0),
                nonfinite_input=jnp.bool_(True),
            ),
        )

    def _on_finite() -> tuple[Array, CholeskyStatus]:
        h_sym = h_f32 if already_symmetric else jnp.float32(0.5) * (h_f32 + h_f32.T)
        diag = jnp.diag(h_sym)
        dead = diag <= jnp.float32(0.0)
        active = ~dead
        n_dead = jnp.sum(dead.astype(jnp.int32))

        def _all_dead() -> tuple[Array, CholeskyStatus]:
            return (
                jnp.eye(d, dtype=jnp.float32),
                CholeskyStatus(
                    converged=jnp.bool_(True),
                    effective_damping=jnp.float32(0.0),
                    damp_retries=jnp.int32(0),
                    dead_columns=jnp.int32(d),
                    nonfinite_input=jnp.bool_(False),
                ),
            )

        def _some_active() -> tuple[Array, CholeskyStatus]:
            mask_2d = active[:, None] & active[None, :]
            h_dec = (
                jnp.where(mask_2d, h_sym, jnp.float32(0.0))
                .at[idx, idx]
                .set(jnp.where(active, diag, jnp.float32(1.0)))
            )
            n_active = jnp.float32(d) - n_dead.astype(jnp.float32)
            mean_active = jnp.sum(jnp.where(active, diag, jnp.float32(0.0))) / n_active
            lam0 = jnp.maximum(pdamp * mean_active, jnp.float32(1e-30))

            def _try_factor(lam: Array) -> tuple[Array, Array]:
                h_damped = h_dec.at[idx, idx].add(
                    jnp.where(active, lam, jnp.float32(0.0))
                )
                l_mat = jnp.linalg.cholesky(h_damped)
                ok = jnp.all(jnp.isfinite(l_mat) & (jnp.diag(l_mat) > jnp.float32(0.0)))
                return l_mat, ok

            if eff_retries == 0:
                l_f, ok_f = _try_factor(lam0)
                lam_f = lam0
                ret_f = jnp.int32(0)
            else:

                def _cond(state: tuple[Array, Array, Array, Array]) -> Array:
                    _l, ok, _lam, attempt = state
                    return (~ok) & (attempt <= jnp.int32(eff_retries))

                def _body(
                    state: tuple[Array, Array, Array, Array],
                ) -> tuple[Array, Array, Array, Array]:
                    _l, _ok, lam, attempt = state
                    cur_lam = jnp.where(
                        attempt == jnp.int32(0), lam, lam * jnp.float32(10.0)
                    )
                    next_l, next_ok = _try_factor(cur_lam)
                    return next_l, next_ok, cur_lam, attempt + jnp.int32(1)

                l_f, ok_f, lam_f, attempts = jax.lax.while_loop(
                    _cond,
                    _body,
                    (
                        jnp.zeros_like(h_dec),
                        jnp.bool_(False),
                        lam0,
                        jnp.int32(0),
                    ),
                )
                ret_f = jnp.maximum(attempts - jnp.int32(1), jnp.int32(0))

            l_out = jax.lax.cond(
                ok_f,
                lambda x: x,
                lambda _x: jnp.eye(d, dtype=jnp.float32),
                l_f,
            )
            return (
                l_out,
                CholeskyStatus(
                    converged=ok_f,
                    effective_damping=lam_f,
                    damp_retries=ret_f,
                    dead_columns=n_dead,
                    nonfinite_input=jnp.bool_(False),
                ),
            )

        return jax.lax.cond(n_dead == jnp.int32(d), _all_dead, _some_active)

    return jax.lax.cond(jnp.all(jnp.isfinite(h_f32)), _on_finite, _on_nonfinite)


def damped_cholesky(
    h: Array,
    *,
    percdamp: float = 0.01,
    adaptive_damping: bool = True,
    max_damp_retries: int = 6,
) -> tuple[Array, CholeskyStatus]:
    """Symmetrize, decouple dead columns, damp active diagonals, and compute lower Cholesky ``L``."""
    _check_real_floating(h, name="h")
    if h.ndim != 2 or h.shape[0] != h.shape[1] or h.shape[0] == 0:
        msg = f"h must be a non-empty square 2D matrix, got shape {tuple(h.shape)}"
        raise ValueError(msg)
    pdamp, eff_retries = _validate_damping_args(
        percdamp, adaptive_damping, max_damp_retries
    )
    return _damped_cholesky_core(
        h.astype(jnp.float32),
        pdamp=pdamp,
        eff_retries=eff_retries,
        already_symmetric=False,
    )


def factor_hessian(
    h_or_stats: Array | InputStats,
    *,
    percdamp: float = 0.01,
    adaptive_damping: bool = True,
    max_damp_retries: int = 6,
    actorder: bool = False,
    perm: Array | None = None,
) -> HessianFactor:
    """Compute reusable upper-triangular inverse Cholesky factor ``U`` in one reversed Cholesky."""
    if type(actorder) is not bool:
        msg = f"actorder must be a bool, got {actorder!r}"
        raise ValueError(msg)
    if actorder and perm is not None:
        msg = "actorder=True and explicit perm cannot both be specified"
        raise ValueError(msg)

    h_raw = h_or_stats.hessian() if isinstance(h_or_stats, InputStats) else h_or_stats
    _check_real_floating(h_raw, name="h_or_stats")
    if h_raw.ndim != 2 or h_raw.shape[0] != h_raw.shape[1] or h_raw.shape[0] == 0:
        msg = f"Hessian must be a non-empty square 2D matrix, got shape {tuple(h_raw.shape)}"
        raise ValueError(msg)

    d_in = h_raw.shape[0]
    h_f32 = h_raw.astype(jnp.float32)
    h_sym = jnp.float32(0.5) * (h_f32 + h_f32.T)
    orig_diag = jnp.diag(h_sym)
    dead_mask = jnp.isfinite(orig_diag) & (orig_diag <= jnp.float32(0.0))

    ident = jnp.arange(d_in, dtype=jnp.int32)
    if perm is not None:
        perm_arr = jnp.asarray(perm)
        if (
            jnp.issubdtype(perm_arr.dtype, jnp.bool_)
            or not jnp.issubdtype(perm_arr.dtype, jnp.integer)
            or perm_arr.shape != (d_in,)
        ):
            msg = f"perm must be a 1D integer array of shape ({d_in},), got shape={tuple(perm_arr.shape)}, dtype={perm_arr.dtype}"
            raise ValueError(msg)
        if not isinstance(perm_arr, jax.core.Tracer):
            p_np = np.asarray(perm_arr, dtype=np.int64)
            if p_np.min() < 0 or p_np.max() >= d_in or len(np.unique(p_np)) != d_in:
                msg = f"perm must be a bijection over 0..{d_in - 1}"
                raise ValueError(msg)
            is_perm_flag = not np.array_equal(p_np, np.arange(d_in, dtype=np.int64))
        else:
            is_perm_flag = True
        perm_i32 = perm_arr.astype(jnp.int32)
        inv_perm = jnp.zeros((d_in,), dtype=jnp.int32).at[perm_i32].set(ident)
        h_perm = h_sym[perm_i32, :][:, perm_i32] if is_perm_flag else h_sym
    elif actorder:
        is_perm_flag = True
        safe_diag = jnp.where(jnp.isfinite(orig_diag), orig_diag, jnp.float32(-jnp.inf))
        perm_i32 = jnp.argsort(-safe_diag, stable=True).astype(jnp.int32)
        inv_perm = jnp.zeros((d_in,), dtype=jnp.int32).at[perm_i32].set(ident)
        h_perm = h_sym[perm_i32, :][:, perm_i32]
    else:
        is_perm_flag = False
        perm_i32 = ident
        inv_perm = ident
        h_perm = h_sym

    pdamp, eff_retries = _validate_damping_args(
        percdamp, adaptive_damping, max_damp_retries
    )
    l_rev, status = _damped_cholesky_core(
        h_perm[::-1, ::-1],
        pdamp=pdamp,
        eff_retries=eff_retries,
        already_symmetric=True,
    )

    def _invert_l(l_mat: Array) -> Array:
        u_rev = jax.scipy.linalg.solve_triangular(
            l_mat, jnp.eye(d_in, dtype=jnp.float32), lower=True
        )
        return u_rev[::-1, ::-1]

    u_inv = jax.lax.cond(
        status.converged,
        _invert_l,
        lambda _l: jnp.eye(d_in, dtype=jnp.float32),
        l_rev,
    )
    return HessianFactor(
        u_inv=u_inv,
        perm=perm_i32,
        inv_perm=inv_perm,
        dead_mask=dead_mask,
        status=status,
        is_permuted=is_perm_flag,
    )


# ---------------------------------------------------------------------------
# 2D Left-Looking Static-lax.scan GPTQ and Explicit OIHW Conv Adapter
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class GPTQDiagnostics:
    """Device telemetry PyTree emitted when ``gptq(..., return_info=True)``."""

    _lignax_frozen_stat_node: ClassVar[bool] = True

    rtn_hessian_loss: Any
    hessian_loss_after: Any
    dead_columns: Any
    effective_damping: Any
    damp_retries: Any
    cholesky_converged: Any
    fell_back_to_rtn: Any
    nonfinite_input: Any
    nonfinite_output_count: Any

    def __repr__(self) -> str:
        after = _safe_getattr(self, "hessian_loss_after")
        return f"GPTQDiagnostics(hessian_loss_after={after})"


calibrate._register_simple_pytree(
    GPTQDiagnostics,
    (
        "rtn_hessian_loss",
        "hessian_loss_after",
        "dead_columns",
        "effective_damping",
        "damp_retries",
        "cholesky_converged",
        "fell_back_to_rtn",
        "nonfinite_input",
        "nonfinite_output_count",
    ),
)


# XLA cannot compile a ``lax.scan`` on CUDA if the slices it stacks end inside a byte, so
# sub-byte codes leave the GPTQ kernel in these dtypes, which represent all their values.
_BYTE_DTYPES: dict[str, str] = {
    "int2": "int8",
    "uint2": "uint8",
    "int4": "int8",
    "uint4": "uint8",
    "float4_e2m1fn": "float8_e4m3fn",
}


def _to_whole_bytes(codes: Array) -> Array:
    """Widen sub-byte codes so that every slice of them ends at a byte."""
    return codes.astype(_BYTE_DTYPES.get(codes.dtype.name, codes.dtype))


def _quantize_single_col(
    w_col: Array,
    s_col: Array,
    zp_col: Array | None,
    gs_scalar: Array | None,
    fmt: formats.Format,
    is_valid_col: Array,
) -> tuple[Array, Array, Array]:
    """Quantize one ``(d_out,)`` float32 column using Layer 1 primitives, counting pre-encode non-finites.

    The codes take whole bytes, because callers stack them in ``lax.scan``.
    """
    if s_col.dtype == _E8M0_DTYPE:
        _is_min, s_hi, pre_mul, post_mul = numerics._decode_e8m0_scale_parts(s_col)
        v_col = (w_col * pre_mul) / s_hi
    else:
        eff_s = (
            s_col.astype(jnp.float32)
            if gs_scalar is None
            else s_col.astype(jnp.float32) * gs_scalar.astype(jnp.float32)
        )
        v_col = w_col / eff_s

    if isinstance(fmt, formats.CodebookFormat):
        codes_col = fmt._encode_scaled(v_col, "nearest", None)
        q_f32 = fmt.decode(codes_col)
    elif zp_col is None:
        q_f32 = fmt.quantize_elements(v_col, "nearest", None)
        if not fmt.is_floating:
            q_f32 = _canonicalize_zero_f32(q_f32)
        codes_col = fmt.encode(q_f32)
    else:
        zp_f32 = zp_col.astype(jnp.float32)
        q_shifted = _canonicalize_zero_f32(
            _hard_clip(
                jnp.rint(v_col) + zp_f32,
                jnp.float32(fmt.qmin),
                jnp.float32(fmt.qmax),
            )
        )
        codes_col = fmt.encode(q_shifted)
        q_f32 = q_shifted - zp_f32

    if s_col.dtype == _E8M0_DTYPE:
        w_hat_col = (q_f32 * s_hi) * post_mul
    else:
        w_hat_col = q_f32 * eff_s

    bad_elems = (
        (~jnp.isfinite(w_col)) | (~jnp.isfinite(v_col)) | (~jnp.isfinite(w_hat_col))
    )
    nonfinite_cnt = jnp.where(
        is_valid_col, jnp.sum(bad_elems.astype(jnp.int32)), jnp.int32(0)
    )
    return _to_whole_bytes(codes_col), w_hat_col, nonfinite_cnt


def _damped_hessian_loss_from_u(
    delta_w: Array,
    u_inv: Array,
    perm: Array,
    converged: Array,
    *,
    is_permuted: bool,
) -> Array:
    delta_p = delta_w[:, perm] if is_permuted else delta_w
    y = jax.scipy.linalg.solve_triangular(u_inv, delta_p.T, lower=False, trans="T")
    return jnp.where(converged, jnp.sum(y * y, dtype=jnp.float32), jnp.float32(jnp.nan))


@functools.partial(
    jax.jit,
    static_argnames=(
        "encoding",
        "eps",
        "block_size",
        "dynamic_groups",
        "is_permuted",
        "return_info",
    ),
)
def _gptq_2d_kernel(
    weight: Array,
    u_inv: Array,
    perm: Array,
    inv_perm: Array,
    status: CholeskyStatus,
    scale_init: Array | None,
    zp_init: Array | None,
    gs_init: Array | None,
    *,
    encoding: Encoding,
    eps: float,
    block_size: int,
    dynamic_groups: bool,
    is_permuted: bool,
    return_info: bool,
) -> tuple[
    Array,
    Array,
    Array | None,
    Array | None,
    GPTQDiagnostics | None,
]:
    d_out, d_in = weight.shape
    fmt = encoding.format
    inner = encoding.scales[0]
    w_f32 = weight.astype(jnp.float32)

    n_blocks = (d_in + block_size - 1) // block_size
    d_pad = n_blocks * block_size
    pad_cols = d_pad - d_in

    w_perm = w_f32[:, perm] if is_permuted else w_f32
    if pad_cols > 0:
        w_pad = jnp.pad(w_perm, ((0, 0), (0, pad_cols)))
        u_pad = jnp.pad(u_inv, ((0, pad_cols), (0, pad_cols)))
        u_pad = u_pad.at[d_in:, d_in:].set(jnp.eye(pad_cols, dtype=jnp.float32))
        perm_pad = jnp.pad(perm, (0, pad_cols), constant_values=0)
    else:
        w_pad = w_perm
        u_pad = u_inv
        perm_pad = perm

    block_starts = jnp.arange(n_blocks, dtype=jnp.int32) * jnp.int32(block_size)

    if not dynamic_groups:
        assert scale_init is not None
        s_rows, s_cols = scale_init.shape
        row_repeat = 1 if (s_rows == 1 or s_rows == d_out) else (d_out // s_rows)
        col_group = d_in if s_cols == 1 else (d_in // s_cols)
        gs_scalar = None if gs_init is None else gs_init.reshape(())

        def _index_frozen_col_param(
            param_2d: Array | None, orig_col: Array
        ) -> Array | None:
            if param_2d is None:
                return None
            c_idx = jnp.int32(0) if s_cols == 1 else (orig_col // jnp.int32(col_group))
            col_vec = param_2d[:, c_idx]
            if row_repeat > 1:
                return jnp.repeat(col_vec, row_repeat, axis=0)
            return col_vec

        def _outer_step_frozen(
            carry: tuple[Array, Array],
            c0: Array,
        ) -> tuple[tuple[Array, Array], Array]:
            err_mat, nf_acc = carry
            w_blk_init = jax.lax.dynamic_slice(w_pad, (0, c0), (d_out, block_size))
            u_col_blk = jax.lax.dynamic_slice(u_pad, (0, c0), (d_pad, block_size))
            pull = jax.lax.dot_general(
                err_mat,
                u_col_blk,
                (((1,), (0,)), ((), ())),
                precision=jax.lax.Precision.HIGHEST,
            )
            w_blk0 = w_blk_init - pull
            u_bb = jax.lax.dynamic_slice(u_col_blk, (c0, 0), (block_size, block_size))
            u_upper = jnp.triu(u_bb, k=1)
            u_diag = jnp.diag(u_bb)
            js = jnp.arange(block_size, dtype=jnp.int32)

            def _inner_col(
                inner_carry: tuple[Array, Array],
                col_inputs: tuple[Array, Array, Array],
            ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
                w_blk_cur, nf_cur = inner_carry
                j, u_d, u_row = col_inputs
                g_col = c0 + j
                is_valid = g_col < jnp.int32(d_in)
                orig_col = (
                    perm_pad[g_col]
                    if is_permuted
                    else jnp.minimum(g_col, jnp.int32(d_in - 1))
                )
                s_col = _index_frozen_col_param(scale_init, orig_col)
                assert s_col is not None
                zp_col = _index_frozen_col_param(zp_init, orig_col)
                w_j = w_blk_cur[:, j]
                q_j, w_hat_j, nf_j = _quantize_single_col(
                    w_j, s_col, zp_col, gs_scalar, fmt, is_valid
                )
                safe_d = jnp.where(
                    is_valid & (u_d > jnp.float32(0.0)), u_d, jnp.float32(1.0)
                )
                err_j = jnp.where(is_valid, (w_j - w_hat_j) / safe_d, jnp.float32(0.0))
                w_blk_next = w_blk_cur - err_j[:, None] * u_row[None, :]
                return (w_blk_next, nf_cur + nf_j), (q_j, err_j)

            (_w_end, nf_blk_end), (q_cols, err_cols) = jax.lax.scan(
                _inner_col, (w_blk0, nf_acc), (js, u_diag, u_upper)
            )
            q_blk = q_cols.T
            err_blk = err_cols.T
            err_next = jax.lax.dynamic_update_slice(err_mat, err_blk, (0, c0))
            return (err_next, nf_blk_end), q_blk

        init_carry = (
            jnp.zeros((d_out, d_pad), dtype=jnp.float32),
            jnp.int32(0),
        )
        (_err_final, nf_total), q_blks = jax.lax.scan(
            _outer_step_frozen, init_carry, block_starts
        )
        q_perm = q_blks.transpose(1, 0, 2).reshape(d_out, d_pad)[:, :d_in]
        codes_out = q_perm[:, inv_perm] if is_permuted else q_perm
        scale_out = scale_init
        zp_out = zp_init
        gs_out = gs_init
    else:
        assert isinstance(inner.granularity, Block)
        grp_size = inner.granularity.size
        grps_per_blk = block_size // grp_size
        est_spec = QSpec(encoding=encoding, range=fixed, rounding="nearest", eps=eps)

        def _outer_step_dynamic(
            carry: tuple[Array, Array],
            c0: Array,
        ) -> tuple[tuple[Array, Array], tuple[Array, Array, Array | None]]:
            err_mat, nf_acc = carry
            w_blk_init = jax.lax.dynamic_slice(w_pad, (0, c0), (d_out, block_size))
            u_col_blk = jax.lax.dynamic_slice(u_pad, (0, c0), (d_pad, block_size))
            pull = jax.lax.dot_general(
                err_mat,
                u_col_blk,
                (((1,), (0,)), ((), ())),
                precision=jax.lax.Precision.HIGHEST,
            )
            w_blk0 = w_blk_init - pull
            u_bb = jax.lax.dynamic_slice(u_col_blk, (c0, 0), (block_size, block_size))
            u_upper = jnp.triu(u_bb, k=1)
            u_diag = jnp.diag(u_bb)
            g_indices = jnp.arange(grps_per_blk, dtype=jnp.int32)

            def _grp_step(
                grp_carry: tuple[Array, Array],
                g_idx: Array,
            ) -> tuple[
                tuple[Array, Array],
                tuple[Array, Array, Array, Array | None],
            ]:
                w_blk_g, nf_g = grp_carry
                j_base = g_idx * jnp.int32(grp_size)
                w_sub = jax.lax.dynamic_slice_in_dim(w_blk_g, j_base, grp_size, axis=1)
                cal = calibrate.estimate_scales(w_sub, est_spec, eps=eps)
                s_g = cal.scale[:, 0]
                zp_g = None if cal.zero_point is None else cal.zero_point[:, 0]

                ms = jnp.arange(grp_size, dtype=jnp.int32)
                u_d_sub = jax.lax.dynamic_slice_in_dim(u_diag, j_base, grp_size, axis=0)
                u_r_sub = jax.lax.dynamic_slice_in_dim(
                    u_upper, j_base, grp_size, axis=0
                )

                def _sub_col(
                    col_carry: tuple[Array, Array],
                    sub_in: tuple[Array, Array, Array],
                ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
                    w_cur, nf_cur = col_carry
                    m_off, u_d, u_row = sub_in
                    j = j_base + m_off
                    g_col = c0 + j
                    is_valid = g_col < jnp.int32(d_in)
                    w_j = jax.lax.dynamic_index_in_dim(w_cur, j, axis=1, keepdims=False)
                    q_j, w_hat_j, nf_j = _quantize_single_col(
                        w_j, s_g, zp_g, None, fmt, is_valid
                    )
                    safe_d = jnp.where(
                        is_valid & (u_d > jnp.float32(0.0)), u_d, jnp.float32(1.0)
                    )
                    err_j = jnp.where(
                        is_valid, (w_j - w_hat_j) / safe_d, jnp.float32(0.0)
                    )
                    w_next = w_cur - err_j[:, None] * u_row[None, :]
                    return (w_next, nf_cur + nf_j), (q_j, err_j)

                (w_blk_after_g, nf_after_g), (q_sub, err_sub) = jax.lax.scan(
                    _sub_col, (w_blk_g, nf_g), (ms, u_d_sub, u_r_sub)
                )
                zp_out_g = None if zp_g is None else _to_whole_bytes(zp_g)
                return (w_blk_after_g, nf_after_g), (q_sub, err_sub, s_g, zp_out_g)

            (_w_end, nf_blk_end), (q_grps, err_grps, s_grps, zp_grps) = jax.lax.scan(
                _grp_step, (w_blk0, nf_acc), g_indices
            )
            q_blk = q_grps.reshape(block_size, d_out).T
            err_blk = err_grps.reshape(block_size, d_out).T
            s_blk = s_grps.T
            zp_blk = None if zp_grps is None else zp_grps.T
            err_next = jax.lax.dynamic_update_slice(err_mat, err_blk, (0, c0))
            return (err_next, nf_blk_end), (q_blk, s_blk, zp_blk)

        init_carry = (
            jnp.zeros((d_out, d_pad), dtype=jnp.float32),
            jnp.int32(0),
        )
        (_err_final, nf_total), (q_blks, s_blks, zp_blks) = jax.lax.scan(
            _outer_step_dynamic, init_carry, block_starts
        )
        n_real_groups = d_in // grp_size
        codes_out = q_blks.transpose(1, 0, 2).reshape(d_out, d_pad)[:, :d_in]
        s_rows_dyn = s_blks.shape[1]
        scale_out = s_blks.transpose(1, 0, 2).reshape(s_rows_dyn, d_pad // grp_size)[
            :, :n_real_groups
        ]
        zp_out = (
            None
            if zp_blks is None
            else zp_blks.transpose(1, 0, 2).reshape(s_rows_dyn, d_pad // grp_size)[
                :, :n_real_groups
            ]
        )
        gs_out = None

    if not return_info:
        return codes_out, scale_out, zp_out, gs_out, None

    # Compute damped Hessian losses directly from U without storing raw H.
    w_hat_gptq = numerics.dequantize(
        codes_out.astype(fmt.native_dtype),
        scale_out,
        zp_out,
        encoding=encoding,
        out_dtype=jnp.float32,
        global_scale=gs_out,
    )
    loss_after = _damped_hessian_loss_from_u(
        w_f32 - w_hat_gptq, u_inv, perm, status.converged, is_permuted=is_permuted
    )

    rtn_spec = QSpec(encoding=encoding, range=fixed, rounding="nearest", eps=eps)
    if dynamic_groups:
        cal_rtn = calibrate.estimate_scales(w_f32, rtn_spec, eps=eps)
        s_rtn, zp_rtn, gs_rtn = cal_rtn.scale, cal_rtn.zero_point, cal_rtn.global_scale
    else:
        assert scale_init is not None
        s_rtn, zp_rtn, gs_rtn = scale_init, zp_init, gs_init
    codes_rtn, _, _, _ = numerics.quantize_raw(
        w_f32, rtn_spec, scale=s_rtn, zero_point=zp_rtn, global_scale=gs_rtn
    )
    w_hat_rtn = numerics.dequantize(
        codes_rtn,
        s_rtn,
        zp_rtn,
        encoding=encoding,
        out_dtype=jnp.float32,
        global_scale=gs_rtn,
    )
    loss_rtn = _damped_hessian_loss_from_u(
        w_f32 - w_hat_rtn, u_inv, perm, status.converged, is_permuted=is_permuted
    )

    nonfinite_in = status.nonfinite_input | (~jnp.all(jnp.isfinite(w_f32)))
    fell_back = (~status.converged) | (status.dead_columns == jnp.int32(d_in))
    diag = GPTQDiagnostics(
        rtn_hessian_loss=loss_rtn,
        hessian_loss_after=loss_after,
        dead_columns=status.dead_columns,
        effective_damping=status.effective_damping,
        damp_retries=status.damp_retries,
        cholesky_converged=status.converged,
        fell_back_to_rtn=fell_back,
        nonfinite_input=nonfinite_in,
        nonfinite_output_count=nf_total,
    )
    return codes_out, scale_out, zp_out, gs_out, diag


def _axes_tuple(entry: Any) -> tuple[str, ...]:
    if entry is None or entry is jax.sharding.PartitionSpec.UNCONSTRAINED:
        return ()
    if isinstance(entry, str):
        return (entry,)
    return tuple(entry)


def _constrain_2d_child_sharding(
    arr: Array | None,
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
    p0: Any,
    row_mesh_size: int,
    p1: Any,
    tp_size: int,
) -> Array | None:
    if arr is None:
        return None
    out_p0 = (
        p0
        if (
            p0 is not None
            and p0 is not jax.sharding.PartitionSpec.UNCONSTRAINED
            and arr.shape[0] % row_mesh_size == 0
        )
        else None
    )
    out_p1 = (
        p1
        if (
            p1 is not None
            and p1 is not jax.sharding.PartitionSpec.UNCONSTRAINED
            and arr.shape[1] % tp_size == 0
        )
        else None
    )
    return jax.lax.with_sharding_constraint(
        arr,
        jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(out_p0, out_p1)),
    )


def _transient_row_sharding_spec(
    weight: Array,
) -> (
    tuple[
        jax.sharding.Mesh | jax.sharding.AbstractMesh,
        Any,
        Any,
        int,
        int,
        Any,
        int,
    ]
    | None
):
    raw_sharding = getattr(weight, "sharding", None)
    if isinstance(weight, jax.core.Tracer) or not isinstance(
        raw_sharding, jax.sharding.NamedSharding
    ):
        return None
    d_out = int(weight.shape[0])
    mesh = raw_sharding.mesh
    pspec = raw_sharding.spec
    p0 = pspec[0] if len(pspec) >= 1 else None
    p1 = pspec[1] if len(pspec) >= 2 else None
    axes0 = _axes_tuple(p0)
    axes1 = _axes_tuple(p1)
    row_mesh_size = math.prod(int(mesh.shape[ax]) for ax in axes0)
    tp_size = math.prod(int(mesh.shape[ax]) for ax in axes1)
    if tp_size > 1:
        combined_axes = axes0 + tuple(ax for ax in axes1 if ax not in axes0)
        combined_size = math.prod(int(mesh.shape[ax]) for ax in combined_axes)
        if combined_axes and d_out % combined_size == 0:
            comp_p0: Any = (
                combined_axes[0] if len(combined_axes) == 1 else combined_axes
            )
            comp_row_size = combined_size
        elif axes0 and d_out % row_mesh_size == 0:
            comp_p0 = p0
            comp_row_size = row_mesh_size
        else:
            comp_p0 = None
            comp_row_size = 1
    else:
        comp_p0 = p0
        comp_row_size = row_mesh_size
    return mesh, p0, p1, row_mesh_size, tp_size, comp_p0, comp_row_size


def gptq(
    weight: Array,
    hessian: Array | InputStats | HessianFactor,
    spec_or_encoding: QSpec | Encoding,
    *,
    block_size: int = 128,
    percdamp: float | None = None,
    actorder: bool | None = None,
    dynamic_groups: bool = False,
    perm: Array | None = None,
    adaptive_damping: bool | None = None,
    scale: Array | None = None,
    zero_point: Array | None = None,
    global_scale: Array | None = None,
    compute_dtype: DTypeLike | None = None,
    return_info: bool = False,
) -> QArray | tuple[QArray, GPTQDiagnostics]:
    """2D left-looking static-``lax.scan`` GPTQ solver with single reversed-Cholesky and TP resharding."""
    _check_real_floating(weight, name="weight")
    if weight.ndim != 2 or weight.shape[0] == 0 or weight.shape[1] == 0:
        msg = f"gptq requires a non-empty 2D (d_out, d_in) weight matrix, got shape {tuple(weight.shape)}"
        raise ValueError(msg)
    if type(block_size) is not int or block_size < 1:
        msg = f"block_size must be a positive int, got {block_size!r}"
        raise ValueError(msg)
    if type(dynamic_groups) is not bool:
        msg = f"dynamic_groups must be a bool, got {dynamic_groups!r}"
        raise ValueError(msg)
    if type(return_info) is not bool:
        msg = f"return_info must be a bool, got {return_info!r}"
        raise ValueError(msg)

    if isinstance(spec_or_encoding, QSpec):
        if spec_or_encoding.rounding == "stochastic":
            msg = "gptq does not support stochastic rounding"
            raise ValueError(msg)
        enc = spec_or_encoding.encoding
        eff_eps = spec_or_encoding.eps
    elif isinstance(spec_or_encoding, Encoding):
        enc = spec_or_encoding
        eff_eps = 1e-7
    else:
        msg = f"Expected QSpec or Encoding, got {type(spec_or_encoding).__name__}"
        raise TypeError(msg)

    eff_cd = normalize_float_dtype_name(
        weight.dtype if compute_dtype is None else compute_dtype
    )
    d_out, d_in = weight.shape
    layout = enc.layout((d_out, d_in), eff_cd, packed=False)

    if isinstance(hessian, HessianFactor):
        if (
            percdamp is not None
            or actorder is not None
            or perm is not None
            or adaptive_damping is not None
        ):
            msg = (
                "percdamp, actorder, perm, and adaptive_damping must not be passed "
                "when hessian is already a pre-factored HessianFactor"
            )
            raise ValueError(msg)
        factor = hessian
        is_permuted = _validate_hessian_factor(factor, d_in)
        reject_dyn_perm = is_permuted
    else:
        eff_percdamp = 0.01 if percdamp is None else percdamp
        eff_actorder = False if actorder is None else actorder
        eff_adaptive = True if adaptive_damping is None else adaptive_damping
        factor = factor_hessian(
            hessian,
            percdamp=eff_percdamp,
            adaptive_damping=eff_adaptive,
            actorder=eff_actorder,
            perm=perm,
        )
        if tuple(factor.u_inv.shape) != (d_in, d_in):
            msg = f"Hessian shape {tuple(factor.u_inv.shape)} does not match (d_in, d_in)=({d_in}, {d_in})"
            raise ValueError(msg)
        is_permuted = bool(factor.is_permuted)
        reject_dyn_perm = bool(eff_actorder or perm is not None)

    inner = enc.scales[0]
    if dynamic_groups:
        if reject_dyn_perm:
            msg = "dynamic_groups=True cannot be combined with actorder=True or a non-identity perm"
            raise ValueError(msg)
        if scale is not None or zero_point is not None or global_scale is not None:
            msg = "dynamic_groups=True cannot be combined with explicit scale, zero_point, or global_scale"
            raise ValueError(msg)
        if len(enc.scales) != 1 or not (
            isinstance(inner.granularity, Block) and inner.granularity.axis == -1
        ):
            msg = "dynamic_groups=True is supported only for single-level Block(-1, G) encodings"
            raise ValueError(msg)
        grp_size = inner.granularity.size
        if block_size % grp_size != 0:
            msg = f"dynamic_groups=True requires block_size ({block_size}) to be divisible by Block.size ({grp_size})"
            raise ValueError(msg)

    # Detect eager GSPMD NamedSharding for transient column-to-row TP resharding.
    sharding_plan = _transient_row_sharding_spec(weight)
    weight_work = weight
    scale_work = scale
    zp_work = zero_point
    gs_work = global_scale

    if sharding_plan is not None:
        mesh, p0, p1, row_mesh_size, tp_size, comp_p0, comp_row_size = sharding_plan
        if tp_size > 1:
            weight_work = jax.lax.with_sharding_constraint(
                weight,
                jax.sharding.NamedSharding(
                    mesh, jax.sharding.PartitionSpec(comp_p0, None)
                ),
            )
            if scale_work is not None and scale_work.ndim == 2:
                scale_work = _constrain_2d_child_sharding(
                    scale_work, mesh, comp_p0, comp_row_size, None, 1
                )
            if zp_work is not None and zp_work.ndim == 2:
                zp_work = _constrain_2d_child_sharding(
                    zp_work, mesh, comp_p0, comp_row_size, None, 1
                )
            if gs_work is not None and gs_work.ndim == 2:
                gs_work = _constrain_2d_child_sharding(gs_work, mesh, None, 1, None, 1)
        rep_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
        factor = jtu.tree_map(
            lambda leaf: jax.lax.with_sharding_constraint(leaf, rep_sharding), factor
        )

    if dynamic_groups:
        s_init: Array | None = None
        zp_init: Array | None = None
        gs_init: Array | None = None
    elif scale_work is None:
        if zp_work is not None or gs_work is not None:
            msg = "zero_point and global_scale require scale to also be provided"
            raise ValueError(msg)
        # Sanitize non-finite entries for scale initialization only; raw weight_work
        # enters the scan untouched so GPTQDiagnostics.nonfinite_output_count records them on device.
        w_for_scale = jnp.where(
            jnp.isfinite(weight_work), weight_work, jnp.zeros_like(weight_work)
        )
        cal_init = calibrate.estimate_scales(w_for_scale, spec_or_encoding, eps=eff_eps)
        s_init = cal_init.scale
        zp_init = cal_init.zero_point
        gs_init = cal_init.global_scale
    else:
        numerics._validate_external_scales(enc, zp_work, gs_work)
        s_arr = jnp.asarray(scale_work)
        if (
            isinstance(inner.granularity, Tensor)
            and inner.granularity.reduce_axes is None
            and s_arr.size == 1
        ):
            s_arr = s_arr.reshape(layout.scale.shape)
        if tuple(s_arr.shape) != tuple(layout.scale.shape):
            msg = f"scale shape {tuple(s_arr.shape)} does not match expected layout {layout.scale.shape}"
            raise ValueError(msg)
        if inner.scale_dtype == "float32":
            numerics._check_scale_floating(s_arr, allow_e8m0=False, name="scale")
            s_arr = s_arr.astype(jnp.float32)
        elif s_arr.dtype != jnp.dtype(inner.scale_dtype):
            msg = f"scale dtype {s_arr.dtype} must match encoding scale_dtype {inner.scale_dtype!r}"
            raise ValueError(msg)
        s_init = s_arr

        if zp_work is not None:
            zp_arr = jnp.asarray(zp_work)
            if (
                isinstance(inner.granularity, Tensor)
                and inner.granularity.reduce_axes is None
                and zp_arr.size == 1
            ):
                zp_arr = zp_arr.reshape(layout.scale.shape)
            if tuple(zp_arr.shape) != tuple(layout.scale.shape):
                msg = f"zero_point shape {tuple(zp_arr.shape)} does not match expected layout {layout.scale.shape}"
                raise ValueError(msg)
            expected_zp_dt = jnp.dtype(enc.format.native_dtype)
            zp_init = (
                zp_arr
                if zp_arr.dtype == expected_zp_dt
                else enc.format.encode(zp_arr.astype(jnp.float32))
            )
        else:
            zp_init = None

        if gs_work is not None:
            gs_arr = jnp.asarray(gs_work)
            numerics._check_scale_floating(
                gs_arr, allow_e8m0=False, name="global_scale"
            )
            if gs_arr.size != 1:
                msg = f"global_scale must have size 1, got shape {tuple(gs_arr.shape)}"
                raise ValueError(msg)
            assert layout.global_scale is not None
            gs_init = gs_arr.astype(jnp.float32).reshape(layout.global_scale.shape)
        else:
            gs_init = None

    codes_out, scale_out, zp_out, gs_out, diag = _gptq_2d_kernel(
        weight_work,
        factor.u_inv,
        factor.perm,
        factor.inv_perm,
        factor.status,
        s_init,
        zp_init,
        gs_init,
        encoding=enc,
        eps=eff_eps,
        block_size=block_size,
        dynamic_groups=dynamic_groups,
        is_permuted=is_permuted,
        return_info=return_info,
    )
    # Outside of the kernel: XLA can pack 2-bit codes wrongly on CUDA if it fuses this
    # conversion with the computation of the losses.
    codes_out = codes_out.astype(enc.format.native_dtype)
    zp_out = None if zp_out is None else zp_out.astype(enc.format.native_dtype)

    if sharding_plan is not None:
        mesh, p0, p1, row_mesh_size, tp_size, _comp_p0, _comp_row_size = sharding_plan
        codes_c = _constrain_2d_child_sharding(
            codes_out, mesh, p0, row_mesh_size, p1, tp_size
        )
        scale_c = _constrain_2d_child_sharding(
            scale_out, mesh, p0, row_mesh_size, p1, tp_size
        )
        zp_c = _constrain_2d_child_sharding(
            zp_out, mesh, p0, row_mesh_size, p1, tp_size
        )
        gs_c = _constrain_2d_child_sharding(
            gs_out, mesh, p0, row_mesh_size, p1, tp_size
        )
        assert codes_c is not None and scale_c is not None
        codes_out, scale_out, zp_out, gs_out = codes_c, scale_c, zp_c, gs_c

    q_out = QArray.from_parts(
        codes_out,
        scale_out,
        enc,
        zero_point=zp_out,
        global_scale=gs_out,
        compute_dtype=eff_cd,
        packed=False,
        pad_last=0,
    )
    if return_info:
        assert diag is not None
        return q_out, diag
    return q_out


def _adapt_encoding_to_2d(
    encoding: Encoding, orig_shape: tuple[int, ...], norm_out: int
) -> Encoding:
    ndim = len(orig_shape)
    encoding.layout(orig_shape, "float32", packed=False)
    inner = encoding.scales[0]
    gran = inner.granularity
    in_axes = {i for i in range(ndim) if i != norm_out}

    if isinstance(gran, Tensor) and gran.reduce_axes is None:
        gran_2d: Any = Tensor(reduce_axes=None)
    elif isinstance(gran, (Tensor, Channel)):
        assert gran.reduce_axes is not None
        cls_gran = Tensor if isinstance(gran, Tensor) else Channel
        norm_r = {ndim + ax for ax in gran.reduce_axes}
        if norm_r == in_axes:
            gran_2d = cls_gran(reduce_axes=(-1,))
        elif norm_r == {norm_out}:
            gran_2d = cls_gran(reduce_axes=(-2,))
        elif norm_r == set(range(ndim)):
            gran_2d = cls_gran(reduce_axes=(-2, -1))
        else:
            msg = f"Cannot fold N-D granularity {gran} with shape {orig_shape} and out_axis={norm_out} to 2D"
            raise ValueError(msg)
    elif isinstance(gran, Block):
        if (
            gran.axis != -1
            or norm_out == ndim - 1
            or orig_shape[-1] % gran.size != 0
            or (
                gran.reduce_axes != ()
                and not (
                    ndim == 2 and {ndim + ax for ax in gran.reduce_axes} == {norm_out}
                )
            )
        ):
            msg = (
                f"Cannot fold Block granularity {gran} with shape {orig_shape} and out_axis={norm_out} to 2D; "
                "only trailing Block(-1, G) dividing W.shape[-1] (with non-trailing out_axis) is supported"
            )
            raise ValueError(msg)
        r_2d = (-2,) if gran.reduce_axes != () else ()
        gran_2d = Block(axis=-1, size=gran.size, reduce_axes=r_2d)
    else:
        msg = f"Cannot fold Block2D granularity {gran} on N-D Conv weights (shape {orig_shape})"
        raise ValueError(msg)

    return Encoding(
        format=encoding.format,
        scales=(
            ScaleLevel(gran_2d, inner.scale_dtype, inner.symmetric),
            *encoding.scales[1:],
        ),
    )


def fold_weight_2d(
    weight: Array,
    encoding: Encoding,
    *,
    out_axis: int = 0,
) -> tuple[Array, tuple[int, ...], Encoding]:
    """Fold an N-D weight (e.g. ``OIHW`` Conv) into ``(d_out, d_in)`` and adapt its ``Encoding``."""
    _check_real_floating(weight, name="weight")
    if not isinstance(encoding, Encoding):
        msg = f"encoding must be an Encoding, got {type(encoding).__name__}"
        raise ValueError(msg)
    if weight.ndim < 2:
        msg = f"fold_weight_2d requires weight.ndim >= 2, got {weight.ndim}"
        raise ValueError(msg)
    if type(out_axis) is not int or not (-weight.ndim <= out_axis < weight.ndim):
        msg = f"out_axis {out_axis!r} out of range for ndim={weight.ndim}"
        raise ValueError(msg)

    norm_out = out_axis if out_axis >= 0 else weight.ndim + out_axis
    orig_shape = tuple(weight.shape)
    enc_2d = _adapt_encoding_to_2d(encoding, orig_shape, norm_out)
    w_moved = jnp.moveaxis(weight, norm_out, 0)
    d_out = orig_shape[norm_out]
    d_in = math.prod(orig_shape[i] for i in range(weight.ndim) if i != norm_out)
    return w_moved.reshape(d_out, d_in), orig_shape, enc_2d


def unfold_qarray_nd(
    qarray: QArray,
    orig_shape: tuple[int, ...],
    orig_encoding: Encoding,
    *,
    out_axis: int = 0,
) -> QArray:
    """Restore a 2D folded ``QArray`` back to ``orig_shape`` and ``orig_encoding``."""
    if not isinstance(qarray, QArray):
        msg = f"qarray must be a QArray, got {type(qarray).__name__}"
        raise TypeError(msg)
    qarray._check_integrity()
    if not isinstance(orig_encoding, Encoding):
        msg = f"orig_encoding must be an Encoding, got {type(orig_encoding).__name__}"
        raise ValueError(msg)
    if not isinstance(orig_shape, tuple) or len(orig_shape) < 2:
        msg = f"orig_shape must be a tuple of length >= 2, got {orig_shape!r}"
        raise ValueError(msg)
    ndim = len(orig_shape)
    if type(out_axis) is not int or not (-ndim <= out_axis < ndim):
        msg = f"out_axis {out_axis!r} out of range for ndim={ndim}"
        raise ValueError(msg)

    norm_out = out_axis if out_axis >= 0 else ndim + out_axis
    _adapt_encoding_to_2d(orig_encoding, orig_shape, norm_out)
    orig_layout = orig_encoding.layout(orig_shape, qarray.compute_dtype, packed=False)

    was_packed = qarray.packed
    unpacked = qarray.unpack() if was_packed else qarray
    d_out = orig_shape[norm_out]
    in_dims = tuple(orig_shape[i] for i in range(ndim) if i != norm_out)
    d_in = math.prod(in_dims)
    if unpacked.logical_shape != (d_out, d_in):
        msg = f"Folded QArray logical_shape {unpacked.logical_shape} does not match expected ({d_out}, {d_in})"
        raise ValueError(msg)

    moved_val_shape = (d_out, *in_dims)
    vals_nd = jnp.moveaxis(unpacked.values.reshape(moved_val_shape), 0, norm_out)

    s_orig = orig_layout.scale.shape
    moved_s_shape = (
        s_orig[norm_out],
        *(s_orig[i] for i in range(ndim) if i != norm_out),
    )
    scale_nd = jnp.moveaxis(unpacked.scale.reshape(moved_s_shape), 0, norm_out)
    zp_nd = (
        None
        if unpacked.zero_point is None
        else jnp.moveaxis(unpacked.zero_point.reshape(moved_s_shape), 0, norm_out)
    )
    gs_nd = (
        None
        if (unpacked.global_scale is None or orig_layout.global_scale is None)
        else unpacked.global_scale.reshape(orig_layout.global_scale.shape)
    )

    out_q = QArray.from_parts(
        vals_nd,
        scale_nd,
        orig_encoding,
        zero_point=zp_nd,
        global_scale=gs_nd,
        compute_dtype=qarray.compute_dtype,
        packed=False,
        pad_last=0,
    )
    return out_q.pack() if was_packed else out_q


def gptq_conv(
    weight: Array,
    hessian: Array | InputStats | HessianFactor,
    spec_or_encoding: QSpec | Encoding,
    *,
    out_axis: int = 0,
    **gptq_kwargs: Any,
) -> QArray | tuple[QArray, GPTQDiagnostics]:
    """Explicit N-D Conv GPTQ adapter folding ``out_axis`` to axis 0 and unfolding the resulting ``QArray``."""
    if isinstance(spec_or_encoding, QSpec):
        orig_enc = spec_or_encoding.encoding
    elif isinstance(spec_or_encoding, Encoding):
        orig_enc = spec_or_encoding
    else:
        msg = f"Expected QSpec or Encoding, got {type(spec_or_encoding).__name__}"
        raise TypeError(msg)

    w_2d, orig_shape, enc_2d = fold_weight_2d(weight, orig_enc, out_axis=out_axis)
    spec_2d: QSpec | Encoding = (
        replace(spec_or_encoding, encoding=enc_2d)
        if isinstance(spec_or_encoding, QSpec)
        else enc_2d
    )

    ndim = len(orig_shape)
    norm_out = out_axis if out_axis >= 0 else ndim + out_axis
    orig_layout = orig_enc.layout(orig_shape, "float32", packed=False)
    layout_2d = enc_2d.layout(tuple(w_2d.shape), "float32", packed=False)

    kwargs = dict(gptq_kwargs)
    for param_key in ("scale", "zero_point"):
        if kwargs.get(param_key) is not None:
            p_nd = jnp.asarray(kwargs[param_key])
            if (
                isinstance(orig_enc.scales[0].granularity, Tensor)
                and orig_enc.scales[0].granularity.reduce_axes is None
                and p_nd.size == 1
            ):
                kwargs[param_key] = p_nd.reshape(layout_2d.scale.shape)
            else:
                if tuple(p_nd.shape) != tuple(orig_layout.scale.shape):
                    msg = f"{param_key} shape {tuple(p_nd.shape)} does not match expected N-D layout {orig_layout.scale.shape}"
                    raise ValueError(msg)
                kwargs[param_key] = jnp.moveaxis(p_nd, norm_out, 0).reshape(
                    layout_2d.scale.shape
                )
    if kwargs.get("global_scale") is not None:
        gs_nd = jnp.asarray(kwargs["global_scale"])
        if gs_nd.size != 1:
            msg = f"global_scale must have size 1, got shape {tuple(gs_nd.shape)}"
            raise ValueError(msg)
        kwargs["global_scale"] = gs_nd.reshape((1, 1))

    res = gptq(w_2d, hessian, spec_2d, **kwargs)
    if isinstance(res, tuple):
        q_2d, diag = res
        return (
            unfold_qarray_nd(q_2d, orig_shape, orig_enc, out_axis=out_axis),
            diag,
        )
    return unfold_qarray_nd(res, orig_shape, orig_enc, out_axis=out_axis)


# ---------------------------------------------------------------------------
# Stateless Soft-Rounding Primitives, Asymmetric Target, and Provisional MagR
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class GridBrackets:
    """Lower/upper quantization grid neighbor container for soft-rounding loops."""

    _lignax_frozen_stat_node: ClassVar[bool] = True

    x_lo: Any
    x_hi: Any
    q_lo: Any
    q_hi: Any
    scale: Any
    zero_point: Any
    global_scale: Any
    encoding: Encoding

    def __repr__(self) -> str:
        fmt_name = _safe_getattr(_safe_getattr(self.encoding, "format", None), "name")
        sh = _safe_getattr(self.x_lo, "shape")
        return f"GridBrackets(format={fmt_name!r}, shape={sh})"


def _gb_flatten_with_keys(
    node: GridBrackets,
) -> tuple[list[tuple[jtu.GetAttrKey, Any]], tuple[Encoding]]:
    children: list[tuple[jtu.GetAttrKey, Any]] = [
        (jtu.GetAttrKey("x_lo"), node.x_lo),
        (jtu.GetAttrKey("x_hi"), node.x_hi),
        (jtu.GetAttrKey("q_lo"), node.q_lo),
        (jtu.GetAttrKey("q_hi"), node.q_hi),
        (jtu.GetAttrKey("scale"), node.scale),
    ]
    if not node.encoding.scales[0].symmetric:
        children.append((jtu.GetAttrKey("zero_point"), node.zero_point))
    if len(node.encoding.scales) == 2:
        children.append((jtu.GetAttrKey("global_scale"), node.global_scale))
    return children, (node.encoding,)


def _gb_flatten(node: GridBrackets) -> tuple[list[Any], tuple[Encoding]]:
    children = [node.x_lo, node.x_hi, node.q_lo, node.q_hi, node.scale]
    if not node.encoding.scales[0].symmetric:
        children.append(node.zero_point)
    if len(node.encoding.scales) == 2:
        children.append(node.global_scale)
    return children, (node.encoding,)


def _gb_unflatten(aux: tuple[Encoding], children: Any) -> GridBrackets:
    (encoding,) = aux
    it = iter(children)
    x_lo = next(it)
    x_hi = next(it)
    q_lo = next(it)
    q_hi = next(it)
    scale = next(it)
    zero_point = None if encoding.scales[0].symmetric else next(it)
    global_scale = None if len(encoding.scales) < 2 else next(it)
    return GridBrackets(
        x_lo=x_lo,
        x_hi=x_hi,
        q_lo=q_lo,
        q_hi=q_hi,
        scale=scale,
        zero_point=zero_point,
        global_scale=global_scale,
        encoding=encoding,
    )


jtu.register_pytree_with_keys(
    GridBrackets, _gb_flatten_with_keys, _gb_unflatten, _gb_flatten
)


def grid_brackets(
    x: Array,
    encoding_or_spec: Encoding | QSpec,
    *,
    scale: Array | None = None,
    zero_point: Array | None = None,
    global_scale: Array | None = None,
) -> GridBrackets:
    """Extract lower/upper grid neighbors ``(x_lo, x_hi)`` and scaled-grid ``(q_lo, q_hi)``."""
    _check_real_floating(x, name="x")
    if isinstance(encoding_or_spec, QSpec):
        enc = encoding_or_spec.encoding
    elif isinstance(encoding_or_spec, Encoding):
        enc = encoding_or_spec
    else:
        msg = f"Expected Encoding or QSpec, got {type(encoding_or_spec).__name__}"
        raise TypeError(msg)

    inner = enc.scales[0]
    inner_view = numerics._validate_encoding_views(enc, tuple(x.shape))

    if scale is None:
        if zero_point is not None or global_scale is not None:
            msg = "zero_point and global_scale require scale to also be provided"
            raise ValueError(msg)
        cal = calibrate.estimate_scales(x, encoding_or_spec)
        s_arr = cal.scale
        zp_arr = cal.zero_point
        gs_arr = cal.global_scale
    else:
        numerics._validate_external_scales(enc, zero_point, global_scale)
        s_arr = jnp.asarray(scale)
        numerics._check_scale_floating(
            s_arr,
            allow_e8m0=(inner.scale_dtype == "float8_e8m0fnu"),
            name="scale",
        )
        if inner.scale_dtype == "float32":
            s_arr = s_arr.astype(jnp.float32)
        elif s_arr.dtype != jnp.dtype(inner.scale_dtype):
            msg = f"External scale dtype {s_arr.dtype} must match encoding scale_dtype {inner.scale_dtype!r}"
            raise ValueError(msg)
        zp_arr = (
            None
            if zero_point is None
            else (
                jnp.asarray(zero_point)
                if jnp.asarray(zero_point).dtype == jnp.dtype(enc.format.native_dtype)
                else enc.format.encode(jnp.asarray(zero_point, dtype=jnp.float32))
            )
        )
        if global_scale is not None:
            gs_arr = jnp.asarray(global_scale)
            numerics._check_scale_floating(
                gs_arr, allow_e8m0=False, name="global_scale"
            )
            gs_arr = gs_arr.astype(jnp.float32)
        else:
            gs_arr = None

    x_f32 = x.astype(jnp.float32)
    x_view = x_f32.reshape(inner_view.x_view_shape)
    s_view_shape, scale_view, zp_view, gs_view = numerics._reshape_params_for_view(
        enc,
        tuple(x.shape),
        inner_view.x_view_shape,
        s_arr,
        zp_arr,
        gs_arr,
        validate_dtypes=False,
    )

    if s_arr.dtype == _E8M0_DTYPE:
        _is_min, s_hi, pre_mul, _post_mul = numerics._decode_e8m0_scale_parts(s_arr)
        v = (x_view * pre_mul.reshape(s_view_shape)) / s_hi.reshape(s_view_shape)
    else:
        assert scale_view is not None
        eff_scale = scale_view if gs_view is None else scale_view * gs_view
        v = x_view / eff_scale

    fmt = enc.format
    if isinstance(fmt, formats.IntFormat):
        qmin = jnp.float32(fmt.qmin)
        qmax = jnp.float32(fmt.qmax)
        zp_f = jnp.float32(0.0) if zp_view is None else zp_view
        v_shifted = v + zp_f
        q_lo_v = _canonicalize_zero_f32(_hard_clip(jnp.floor(v) + zp_f, qmin, qmax))
        q_hi_v = _canonicalize_zero_f32(
            jnp.where(
                v_shifted <= qmin,
                qmin,
                jnp.minimum(q_lo_v + jnp.float32(1.0), qmax),
            )
        )
        q_lo_v = jnp.where(jnp.isnan(v), jnp.float32(jnp.nan), q_lo_v)
        q_hi_v = jnp.where(jnp.isnan(v), jnp.float32(jnp.nan), q_hi_v)
    elif isinstance(fmt, formats.FloatFormat):
        qmax = jnp.float32(fmt.qmax)
        raw_lo = fmt.quantize_elements(v, "floor", None)
        raw_hi = -fmt.quantize_elements(-v, "floor", None)
        q_lo_v = jnp.where(
            jnp.isnan(v),
            jnp.float32(jnp.nan),
            _canonicalize_zero_f32(_hard_clip(raw_lo, -qmax, qmax)),
        )
        q_hi_v = jnp.where(
            jnp.isnan(v),
            jnp.float32(jnp.nan),
            _canonicalize_zero_f32(_hard_clip(raw_hi, -qmax, qmax)),
        )
    elif isinstance(fmt, formats.CodebookFormat):
        lvls = jnp.asarray(fmt.levels, dtype=jnp.float32)
        last = len(fmt.levels) - 1
        v_clamped = _hard_clip(v, lvls[0], lvls[-1])
        lo_idx = jnp.zeros((), dtype=jnp.int32)
        for bit in reversed(range((last - 1).bit_length())):
            cand = jnp.minimum(lo_idx + (1 << bit), last - 1)
            lo_idx = jnp.where(v_clamped >= lvls[cand], cand, lo_idx)
        hi_idx = lo_idx + 1
        q_lo_raw = jnp.where(
            v <= lvls[0], lvls[0], jnp.where(v >= lvls[-1], lvls[-1], lvls[lo_idx])
        )
        q_hi_raw = jnp.where(
            v <= lvls[0], lvls[0], jnp.where(v >= lvls[-1], lvls[-1], lvls[hi_idx])
        )
        q_lo_v = jnp.where(
            jnp.isnan(v), jnp.float32(jnp.nan), _canonicalize_zero_f32(q_lo_raw)
        )
        q_hi_v = jnp.where(
            jnp.isnan(v), jnp.float32(jnp.nan), _canonicalize_zero_f32(q_hi_raw)
        )
    else:
        hook = getattr(fmt, "grid_brackets", None)
        if not callable(hook):
            msg = (
                f"Custom Format {type(fmt).__name__} does not define a grid_brackets(v) "
                "method returning (q_lo, q_hi)"
            )
            raise TypeError(msg)
        q_lo_h, q_hi_h = hook(v)
        q_lo_v = jnp.asarray(q_lo_h, dtype=jnp.float32)
        q_hi_v = jnp.asarray(q_hi_h, dtype=jnp.float32)

    x_lo_v = numerics._dequantize_view(
        q_lo_v,
        s_arr,
        s_view_shape,
        scale_view,
        zp_view,
        gs_view,
        out_dtype_name="float32",
    )
    x_hi_v = numerics._dequantize_view(
        q_hi_v,
        s_arr,
        s_view_shape,
        scale_view,
        zp_view,
        gs_view,
        out_dtype_name="float32",
    )

    return GridBrackets(
        x_lo=x_lo_v.reshape(x.shape),
        x_hi=x_hi_v.reshape(x.shape),
        q_lo=q_lo_v.reshape(x.shape),
        q_hi=q_hi_v.reshape(x.shape),
        scale=s_arr,
        zero_point=zp_arr,
        global_scale=gs_arr,
        encoding=enc,
    )


def _validate_rectified_sigmoid_params(
    gamma: float, zeta: float, eps: float | None = None
) -> None:
    if (
        isinstance(gamma, bool)
        or not isinstance(gamma, (int, float))
        or not math.isfinite(gamma)
        or isinstance(zeta, bool)
        or not isinstance(zeta, (int, float))
        or not math.isfinite(zeta)
    ):
        msg = f"gamma and zeta must be finite floats, got ({gamma!r}, {zeta!r})"
        raise ValueError(msg)
    if not (float(gamma) < 0.0 and float(zeta) > 1.0):
        msg = f"Rectified sigmoid requires gamma < 0.0 and zeta > 1.0, got gamma={gamma}, zeta={zeta}"
        raise ValueError(msg)
    if eps is not None and (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not math.isfinite(eps)
        or not (0.0 < float(eps) < 0.5)
    ):
        msg = f"eps must satisfy 0.0 < eps < 0.5, got {eps!r}"
        raise ValueError(msg)


def _validate_grid_brackets(
    brackets: GridBrackets, target_shape: tuple[int, ...], *, input_name: str
) -> tuple[Array, Array]:
    if not isinstance(brackets, GridBrackets):
        msg = f"brackets must be a GridBrackets instance, got {type(brackets).__name__}"
        raise TypeError(msg)
    validate_aux_data_object((brackets.encoding,), context="GridBrackets.aux_data")
    _check_real_floating(brackets.x_lo, name="brackets.x_lo")
    _check_real_floating(brackets.x_hi, name="brackets.x_hi")
    lo_shape = tuple(brackets.x_lo.shape)
    hi_shape = tuple(brackets.x_hi.shape)
    if lo_shape != hi_shape:
        msg = (
            f"brackets.x_lo shape {lo_shape} must match brackets.x_hi shape {hi_shape}"
        )
        raise ValueError(msg)
    if target_shape != lo_shape:
        msg = f"{input_name} shape {target_shape} must match brackets shape {lo_shape}"
        raise ValueError(msg)
    return brackets.x_lo.astype(jnp.float32), brackets.x_hi.astype(jnp.float32)


def soft_round(
    v_param: Array,
    brackets: GridBrackets,
    *,
    gamma: float = -0.1,
    zeta: float = 1.1,
) -> Array:
    """Rectified-sigmoid soft interpolation ``x_lo + h(V) * (x_hi - x_lo)`` (Nagel et al., ICML 2020, Eq. 23)."""
    _check_real_floating(v_param, name="v_param")
    _validate_rectified_sigmoid_params(gamma, zeta)
    v_f32 = v_param.astype(jnp.float32)
    x_lo, x_hi = _validate_grid_brackets(
        brackets, tuple(v_f32.shape), input_name="v_param"
    )

    h = jnp.clip(
        jax.nn.sigmoid(v_f32) * jnp.float32(float(zeta) - float(gamma))
        + jnp.float32(gamma),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    eq = (x_hi == x_lo) | (~jnp.isfinite(x_lo)) | (~jnp.isfinite(x_hi))
    lo_safe = jnp.where(eq, jnp.float32(0.0), x_lo)
    hi_safe = jnp.where(eq, jnp.float32(0.0), x_hi)
    return jnp.where(eq, x_lo, lo_safe + h * (hi_safe - lo_safe))


def soft_round_init(
    x: Array,
    brackets: GridBrackets,
    *,
    gamma: float = -0.1,
    zeta: float = 1.1,
    eps: float = 1e-6,
) -> Array:
    """Initialize ``v_param`` so ``soft_round(V_0, brackets) ~= x`` with double-where zero-``NaN`` VJP guards."""
    _check_real_floating(x, name="x")
    _validate_rectified_sigmoid_params(gamma, zeta, eps=eps)
    x_f32 = x.astype(jnp.float32)
    x_lo, x_hi = _validate_grid_brackets(brackets, tuple(x_f32.shape), input_name="x")

    eq = (
        (x_hi == x_lo)
        | (~jnp.isfinite(x_lo))
        | (~jnp.isfinite(x_hi))
        | (~jnp.isfinite(x_f32))
    )
    x_safe = jnp.where(eq, jnp.float32(0.5), x_f32)
    lo_safe = jnp.where(eq, jnp.float32(0.0), x_lo)
    hi_safe = jnp.where(eq, jnp.float32(1.0), x_hi)
    span = jnp.where(eq, jnp.float32(1.0), hi_safe - lo_safe)
    rest = jnp.clip(
        (x_safe - lo_safe) / span,
        jnp.float32(eps),
        jnp.float32(1.0 - float(eps)),
    )
    v0 = jnp.log((rest - jnp.float32(gamma)) / (jnp.float32(zeta) - rest))
    return jnp.where(eq, jnp.float32(0.0), v0)


def asymmetric_weight_target(
    weight: Array,
    cross_cov: Array,
    h_tilde_factor: HessianFactor,
    *,
    alpha: float = 1.0,
) -> Array:
    """Closed-form completing-the-square asymmetric pre-shift ``W + alpha (W G^T) H_tilde_damped^{-1}`` in ``float32``."""
    _check_real_floating(weight, name="weight")
    _check_real_floating(cross_cov, name="cross_cov")
    if not isinstance(h_tilde_factor, HessianFactor):
        msg = f"h_tilde_factor must be a HessianFactor, got {type(h_tilde_factor).__name__}"
        raise TypeError(msg)
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(alpha)
        or not (0.0 <= float(alpha) <= 1.0)
    ):
        msg = f"alpha must satisfy 0.0 <= alpha <= 1.0, got {alpha!r}"
        raise ValueError(msg)
    if weight.ndim != 2 or weight.shape[0] == 0 or weight.shape[1] == 0:
        msg = f"weight must be a non-empty 2D (d_out, d_in) matrix, got shape {tuple(weight.shape)}"
        raise ValueError(msg)
    d_in = weight.shape[1]
    if cross_cov.shape != (d_in, d_in):
        msg = f"cross_cov shape {tuple(cross_cov.shape)} must equal ({d_in}, {d_in})"
        raise ValueError(msg)

    is_perm = _validate_hessian_factor(h_tilde_factor, d_in)
    w_f32 = weight.astype(jnp.float32)
    g_f32 = cross_cov.astype(jnp.float32)
    u = jnp.asarray(h_tilde_factor.u_inv, dtype=jnp.float32)
    wg = jnp.matmul(w_f32, g_f32.T, precision=jax.lax.Precision.HIGHEST)
    delta_p = wg[:, h_tilde_factor.perm] if is_perm else wg
    tmp = jnp.matmul(delta_p, u.T, precision=jax.lax.Precision.HIGHEST)
    delta_scaled = jnp.matmul(tmp, u, precision=jax.lax.Precision.HIGHEST)
    shift = delta_scaled[:, h_tilde_factor.inv_perm] if is_perm else delta_scaled
    shift = jnp.where(
        jnp.asarray(h_tilde_factor.dead_mask, dtype=jnp.bool_)[None, :],
        jnp.float32(0.0),
        shift,
    )
    return jnp.where(
        jnp.asarray(h_tilde_factor.status.converged, dtype=jnp.bool_),
        w_f32 + jnp.float32(alpha) * shift,
        w_f32,
    )


def _moreau_l1_ball_rows(z: Array, tau: Array) -> tuple[Array, Array]:
    """Return ``(collapse_to_zero, l1_ball_projection)`` for row-wise ``prox_{tau ||.||_inf}``.

    Computes telescoping non-negative water-filling volumes
    ``W_k = sum_{j < k} (j + 1) * (u_j - u_{j+1})`` so tied maxima have ``W_k == 0``
    and small ``tau < 0.5 * ulp(u_0)`` suffers zero float32 cancellation against ``cumsum(u)``.
    """
    d_out, d_in = z.shape
    abs_z = jnp.abs(z)
    u = jnp.sort(abs_z, axis=-1)[:, ::-1]
    row_l1 = jnp.sum(u, axis=-1)
    if d_in == 1:
        water = jnp.zeros_like(u)
    else:
        steps = (u[:, :-1] - u[:, 1:]) * jnp.arange(1, d_in, dtype=jnp.float32)[None, :]
        water = jnp.concatenate(
            [jnp.zeros((d_out, 1), dtype=jnp.float32), jnp.cumsum(steps, axis=-1)],
            axis=-1,
        )
    idx_i32 = jnp.arange(d_in, dtype=jnp.int32)[None, :]
    rho_idx = jnp.max(jnp.where(water < tau, idx_i32, jnp.int32(0)), axis=-1)
    u_rho = jnp.take_along_axis(u, rho_idx[:, None], axis=-1)[:, 0]
    w_rho = jnp.take_along_axis(water, rho_idx[:, None], axis=-1)[:, 0]
    rem = (tau - w_rho) / (rho_idx.astype(jnp.float32) + jnp.float32(1.0))
    proj_mag = jnp.clip(
        (abs_z - u_rho[:, None]) + rem[:, None], jnp.float32(0.0), abs_z
    )
    collapse = row_l1 <= tau
    proj = jnp.where(collapse[:, None], z, jnp.sign(z) * proj_mag)
    return collapse, proj


@functools.partial(jax.jit, static_argnames=("num_iters",))
def _magr_kernel(
    weight: Array,
    h_raw: Array,
    alpha_f32: Array,
    ridge_f32: Array,
    *,
    num_iters: int,
) -> Array:
    orig_dtype = weight.dtype
    d_in = weight.shape[1]
    w0 = weight.astype(jnp.float32)
    h_f32 = h_raw.astype(jnp.float32)
    inputs_ok = jnp.all(jnp.isfinite(w0)) & jnp.all(jnp.isfinite(h_f32))

    def _solve() -> Array:
        idx = jnp.arange(d_in, dtype=jnp.int32)
        h_sym = jnp.float32(0.5) * (h_f32 + h_f32.T)
        h_reg = h_sym.at[idx, idx].add(ridge_f32)

        # Non-uniform deterministic unit seed avoids constant-vector nullspaces (e.g. centered features
        # where H @ 1 = 0), paired with ||H_reg v||_2 and max(diag(H_reg)) lower bounds.
        seed_raw = jnp.cos(
            jnp.arange(d_in, dtype=jnp.float32) * jnp.float32(1.61803398875)
            + jnp.float32(0.5)
        )
        v0 = seed_raw / jnp.linalg.norm(seed_raw)

        def _power_step(_i: Array, v: Array) -> Array:
            hv = jnp.matmul(h_reg, v, precision=jax.lax.Precision.HIGHEST)
            norm = jnp.linalg.norm(hv)
            safe_norm = jnp.where(norm > jnp.float32(0.0), norm, jnp.float32(1.0))
            return jnp.where(norm > jnp.float32(0.0), hv / safe_norm, v)

        v_top = jax.lax.fori_loop(0, 15, _power_step, v0)
        hv_top = jnp.matmul(h_reg, v_top, precision=jax.lax.Precision.HIGHEST)
        rayleigh = jnp.sum(v_top * hv_top, dtype=jnp.float32)
        hv_norm = jnp.linalg.norm(hv_top)
        spectral_est = jnp.where(
            jnp.isfinite(hv_norm), jnp.maximum(rayleigh, hv_norm), rayleigh
        )
        lam_max = jnp.maximum(
            jnp.maximum(spectral_est, jnp.max(jnp.diag(h_reg))),
            jnp.float32(1e-8),
        )
        eta = jnp.float32(0.95) / lam_max
        tau = eta * alpha_f32

        # Iterate on displacement dw = W_t - W_0 so sub-ULP proximal steps accumulate at full FP32 precision.
        def _prox_step(_t: Array, dw: Array) -> Array:
            grad = jnp.matmul(dw, h_reg, precision=jax.lax.Precision.HIGHEST)
            d_step = dw - eta * grad
            collapse, proj = _moreau_l1_ball_rows(w0 + d_step, tau)
            return jnp.where(collapse[:, None], -w0, d_step - proj)

        dw_final = jax.lax.fori_loop(0, num_iters, _prox_step, jnp.zeros_like(w0))
        return w0 + dw_final

    w_solved = jax.lax.cond(inputs_ok, _solve, lambda: w0)
    w_cast = w_solved.astype(orig_dtype)
    valid_out = (
        inputs_ok & jnp.all(jnp.isfinite(w_solved)) & jnp.all(jnp.isfinite(w_cast))
    )
    return jnp.where(valid_out, w_cast, weight)


def magr(
    weight: Array,
    hessian: Array | InputStats,
    *,
    alpha: float = 1e-4,
    num_iters: int = 200,
    ridge: float = 1e-4,
) -> Array:
    """Provisional single-leaf L-infinity weight-magnitude preprocessor (Zhang et al., NeurIPS 2024)."""
    _check_real_floating(weight, name="weight")
    if weight.ndim != 2 or weight.shape[0] == 0 or weight.shape[1] == 0:
        msg = f"magr requires a non-empty 2D (d_out, d_in) weight matrix, got shape {tuple(weight.shape)}"
        raise ValueError(msg)
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(alpha)
        or float(alpha) < 0.0
    ):
        msg = f"alpha must be a non-negative finite float, got {alpha!r}"
        raise ValueError(msg)
    if type(num_iters) is not int or num_iters < 1:
        msg = f"num_iters must be a positive int, got {num_iters!r}"
        raise ValueError(msg)
    if (
        isinstance(ridge, bool)
        or not isinstance(ridge, (int, float))
        or not math.isfinite(ridge)
        or float(ridge) < 0.0
    ):
        msg = f"ridge must be a non-negative finite float, got {ridge!r}"
        raise ValueError(msg)

    h_raw = hessian.hessian() if isinstance(hessian, InputStats) else hessian
    _check_real_floating(h_raw, name="hessian")
    d_in = weight.shape[1]
    if h_raw.ndim != 2 or h_raw.shape != (d_in, d_in):
        msg = f"hessian shape {tuple(h_raw.shape)} must equal ({d_in}, {d_in})"
        raise ValueError(msg)

    w_arr = jnp.asarray(weight)
    if float(alpha) == 0.0:
        return w_arr
    h_arr = jnp.asarray(h_raw)
    sharding_plan = _transient_row_sharding_spec(w_arr)
    w_work = w_arr
    h_work = h_arr
    if sharding_plan is not None:
        mesh, p0, p1, row_mesh_size, tp_size, comp_p0, _comp_row_size = sharding_plan
        if tp_size > 1:
            w_work = jax.lax.with_sharding_constraint(
                w_arr,
                jax.sharding.NamedSharding(
                    mesh, jax.sharding.PartitionSpec(comp_p0, None)
                ),
            )
        h_work = jax.lax.with_sharding_constraint(
            h_arr,
            jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()),
        )

    out_work = _magr_kernel(
        w_work,
        h_work,
        jnp.float32(alpha),
        jnp.float32(ridge),
        num_iters=num_iters,
    )
    if sharding_plan is not None:
        mesh, p0, p1, row_mesh_size, tp_size, _comp_p0, _comp_row_size = sharding_plan
        out_c = _constrain_2d_child_sharding(
            out_work, mesh, p0, row_mesh_size, p1, tp_size
        )
        assert out_c is not None
        return out_c
    return out_work


# ---------------------------------------------------------------------------
# LeafPTQReport, PTQReport, and Lazy-Provider quantize_plan
# ---------------------------------------------------------------------------


def _require_opt_nonneg_float(val: Any, name: str) -> float | None:
    if val is None:
        return None
    if (
        isinstance(val, bool)
        or not isinstance(val, (int, float))
        or not math.isfinite(val)
        or float(val) < 0.0
    ):
        msg = f"{name} must be None or a non-negative finite float, got {val!r}"
        raise ValueError(msg)
    return float(val)


@dataclass(frozen=True)
class LeafPTQReport:
    """JSON-serializable per-leaf PTQ provenance and Hessian reconstruction diagnostics."""

    path: str
    shape: tuple[int, ...]
    format: str
    method: PTQMethod
    rtn_hessian_loss: float | None
    hessian_loss_after: float | None
    dead_columns: int
    effective_damping: float | None
    damp_retries: int
    cholesky_converged: bool | None
    fell_back_to_rtn: bool

    def __post_init__(self) -> None:
        if type(self.path) is not str or not self.path:
            msg = f"LeafPTQReport.path must be a non-empty str, got {self.path!r}"
            raise ValueError(msg)
        if not isinstance(self.shape, (tuple, list)):
            msg = f"LeafPTQReport.shape must be a tuple of ints, got {type(self.shape).__name__}"
            raise ValueError(msg)
        for dim in self.shape:
            if type(dim) is not int or dim < 0:
                msg = f"LeafPTQReport.shape entries must be non-negative ints, got {dim!r}"
                raise ValueError(msg)
        object.__setattr__(self, "shape", tuple(self.shape))
        if type(self.format) is not str or not self.format:
            msg = f"LeafPTQReport.format must be a non-empty str, got {self.format!r}"
            raise ValueError(msg)
        if type(self.method) is not str or self.method not in _VALID_PTQ_METHODS:
            msg = f"LeafPTQReport.method must be one of {sorted(_VALID_PTQ_METHODS)}, got {self.method!r}"
            raise ValueError(msg)
        object.__setattr__(
            self,
            "rtn_hessian_loss",
            _require_opt_nonneg_float(self.rtn_hessian_loss, "rtn_hessian_loss"),
        )
        object.__setattr__(
            self,
            "hessian_loss_after",
            _require_opt_nonneg_float(self.hessian_loss_after, "hessian_loss_after"),
        )
        if type(self.dead_columns) is not int or self.dead_columns < 0:
            msg = f"LeafPTQReport.dead_columns must be a non-negative int, got {self.dead_columns!r}"
            raise ValueError(msg)
        object.__setattr__(
            self,
            "effective_damping",
            _require_opt_nonneg_float(self.effective_damping, "effective_damping"),
        )
        if type(self.damp_retries) is not int or self.damp_retries < 0:
            msg = f"LeafPTQReport.damp_retries must be a non-negative int, got {self.damp_retries!r}"
            raise ValueError(msg)
        if (
            self.cholesky_converged is not None
            and type(self.cholesky_converged) is not bool
        ):
            msg = f"LeafPTQReport.cholesky_converged must be bool or None, got {self.cholesky_converged!r}"
            raise ValueError(msg)
        if type(self.fell_back_to_rtn) is not bool:
            msg = f"LeafPTQReport.fell_back_to_rtn must be a bool, got {self.fell_back_to_rtn!r}"
            raise ValueError(msg)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "shape": list(self.shape),
            "format": self.format,
            "method": self.method,
            "rtn_hessian_loss": self.rtn_hessian_loss,
            "hessian_loss_after": self.hessian_loss_after,
            "dead_columns": self.dead_columns,
            "effective_damping": self.effective_damping,
            "damp_retries": self.damp_retries,
            "cholesky_converged": self.cholesky_converged,
            "fell_back_to_rtn": self.fell_back_to_rtn,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LeafPTQReport:
        _require_exact_keys(
            d,
            {
                "path",
                "shape",
                "format",
                "method",
                "rtn_hessian_loss",
                "hessian_loss_after",
                "dead_columns",
                "effective_damping",
                "damp_retries",
                "cholesky_converged",
                "fell_back_to_rtn",
            },
            "LeafPTQReport",
        )
        if not isinstance(d["shape"], (list, tuple)):
            msg = "LeafPTQReport.shape must be a list or tuple"
            raise ValueError(msg)
        return cls(
            path=d["path"],
            shape=tuple(d["shape"]),
            format=d["format"],
            method=d["method"],
            rtn_hessian_loss=d["rtn_hessian_loss"],
            hessian_loss_after=d["hessian_loss_after"],
            dead_columns=d["dead_columns"],
            effective_damping=d["effective_damping"],
            damp_retries=d["damp_retries"],
            cholesky_converged=d["cholesky_converged"],
            fell_back_to_rtn=d["fell_back_to_rtn"],
        )

    def to_json(self) -> str:
        return _strict_json_dumps(self.to_dict())

    @classmethod
    def from_json(cls, payload: str) -> LeafPTQReport:
        return cls.from_dict(_strict_json_loads(payload))

    def __str__(self) -> str:
        loss_info = (
            f"loss={self.hessian_loss_after:.4g} (rtn={self.rtn_hessian_loss:.4g})"
            if (
                self.hessian_loss_after is not None
                and self.rtn_hessian_loss is not None
            )
            else f"method={self.method}"
        )
        return f"LeafPTQReport({self.path}: shape={self.shape}, format={self.format}, {loss_info})"


@dataclass(frozen=True)
class PTQReport:
    """Schema-versioned JSON-serializable report emitted by ``quantize_plan``."""

    schema_version: int = 1
    lignax_version: str = field(default_factory=_default_lignax_version)
    method: str = _UNSET
    manifest_fingerprint: str | None = None
    leaves: tuple[LeafPTQReport, ...] = ()
    regression_warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.method is _UNSET:
            msg = "PTQReport missing required argument 'method'"
            raise TypeError(msg)
        if type(self.schema_version) is not int or self.schema_version != 1:
            msg = f"Unsupported PTQReport schema_version {self.schema_version!r}"
            raise ValueError(msg)
        if type(self.lignax_version) is not str or not self.lignax_version:
            msg = f"PTQReport.lignax_version must be a non-empty str, got {self.lignax_version!r}"
            raise ValueError(msg)
        if type(self.method) is not str or self.method not in _VALID_PTQ_METHODS:
            msg = f"PTQReport.method must be one of {sorted(_VALID_PTQ_METHODS)}, got {self.method!r}"
            raise ValueError(msg)
        if self.manifest_fingerprint is not None and (
            type(self.manifest_fingerprint) is not str or not self.manifest_fingerprint
        ):
            msg = f"PTQReport.manifest_fingerprint must be non-empty str or None, got {self.manifest_fingerprint!r}"
            raise ValueError(msg)
        if not isinstance(self.leaves, (tuple, list)):
            msg = "PTQReport.leaves must be a tuple of LeafPTQReport"
            raise ValueError(msg)
        if len(self.leaves) > 100_000:
            msg = f"PTQReport.leaves exceeds 100,000 entry limit ({len(self.leaves)})"
            raise ValueError(msg)
        leaves_t = tuple(self.leaves)
        for lr in leaves_t:
            if not isinstance(lr, LeafPTQReport):
                msg = f"PTQReport.leaves elements must be LeafPTQReport, got {type(lr).__name__}"
                raise ValueError(msg)
        object.__setattr__(self, "leaves", leaves_t)
        if not isinstance(self.regression_warnings, (tuple, list)):
            msg = "PTQReport.regression_warnings must be a tuple of str"
            raise ValueError(msg)
        warns_t = tuple(self.regression_warnings)
        for w in warns_t:
            if type(w) is not str or not w:
                msg = f"PTQReport.regression_warnings entries must be non-empty str, got {w!r}"
                raise ValueError(msg)
        object.__setattr__(self, "regression_warnings", warns_t)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "lignax_version": self.lignax_version,
            "method": self.method,
            "manifest_fingerprint": self.manifest_fingerprint,
            "leaves": [lr.to_dict() for lr in self.leaves],
            "regression_warnings": list(self.regression_warnings),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PTQReport:
        _require_exact_keys(
            d,
            {
                "schema_version",
                "lignax_version",
                "method",
                "manifest_fingerprint",
                "leaves",
                "regression_warnings",
            },
            "PTQReport",
        )
        raw_leaves = d["leaves"]
        if not isinstance(raw_leaves, list):
            msg = "PTQReport.leaves must be a list"
            raise ValueError(msg)
        if len(raw_leaves) > 100_000:
            msg = f"PTQReport.leaves exceeds 100,000 entry limit ({len(raw_leaves)})"
            raise ValueError(msg)
        raw_warns = d["regression_warnings"]
        if not isinstance(raw_warns, list):
            msg = "PTQReport.regression_warnings must be a list"
            raise ValueError(msg)
        return cls(
            schema_version=d["schema_version"],
            lignax_version=d["lignax_version"],
            method=d["method"],
            manifest_fingerprint=d["manifest_fingerprint"],
            leaves=tuple(LeafPTQReport.from_dict(item) for item in raw_leaves),
            regression_warnings=tuple(raw_warns),
        )

    def to_json(self) -> str:
        return _strict_json_dumps(self.to_dict())

    @classmethod
    def from_json(cls, payload: str) -> PTQReport:
        return cls.from_dict(_strict_json_loads(payload))

    def fingerprint(self) -> str:
        """Canonical SHA-256 fingerprint excluding ``lignax_version``."""
        canonical = _strict_json_dumps(
            {
                "schema_version": self.schema_version,
                "method": self.method,
                "manifest_fingerprint": self.manifest_fingerprint,
                "leaves": [lr.to_dict() for lr in self.leaves],
                "regression_warnings": list(self.regression_warnings),
            }
        ).encode("utf-8")
        return f"sha256:{hashlib.sha256(canonical).hexdigest()}"

    def __str__(self) -> str:
        fallbacks = sum(1 for lr in self.leaves if lr.fell_back_to_rtn)
        header = (
            f"PTQReport: method={self.method}, leaves={len(self.leaves)}, "
            f"fallbacks={fallbacks}, regressions={len(self.regression_warnings)}"
        )
        lines = [header]
        if self.manifest_fingerprint is not None:
            lines.append(f"  manifest_fingerprint: {self.manifest_fingerprint}")
        if self.regression_warnings:
            lines.append(f"  regression_warnings: {list(self.regression_warnings)}")
        return "\n".join(lines)


def _opt_finite_float(val: Any) -> float | None:
    f = float(val)
    return f if math.isfinite(f) else None


def quantize_plan(
    model: Any,
    plan_or_manifest: QuantPlan | PlanManifest,
    stats: (
        Mapping[str, Array | InputStats | HessianFactor]
        | Callable[[str], Array | InputStats | HessianFactor | None]
        | None
    ) = None,
    *,
    stats_groups: Mapping[str, str] | None = None,
    method: PTQMethod = "gptq",
    conv_out_axis: int | None = None,
    on_missing_stats: MissingStatsPolicy = "error",
    allow_unused_stats: bool = False,
    compute_dtype: DTypeLike | None = None,
    on_leaf: Callable[[str, LeafPTQReport], None] | None = None,
    **solver_kwargs: Any,
) -> tuple[Any, PTQReport]:
    """Apply ``rtn``, ``mse``, or group-factored bounded-HBM ``gptq`` across ``QuantPlan`` or ``PlanManifest``."""
    if type(method) is not str or method not in _VALID_PTQ_METHODS:
        msg = f"method must be one of {sorted(_VALID_PTQ_METHODS)}, got {method!r}"
        raise ValueError(msg)
    if (
        type(on_missing_stats) is not str
        or on_missing_stats not in _VALID_MISSING_POLICIES
    ):
        msg = f"on_missing_stats must be 'error' or 'rtn', got {on_missing_stats!r}"
        raise ValueError(msg)
    if type(allow_unused_stats) is not bool:
        msg = f"allow_unused_stats must be a bool, got {allow_unused_stats!r}"
        raise ValueError(msg)
    if conv_out_axis is not None and type(conv_out_axis) is not int:
        msg = f"conv_out_axis must be an int or None, got {conv_out_axis!r}"
        raise ValueError(msg)
    if on_leaf is not None and not callable(on_leaf):
        msg = "on_leaf must be callable or None"
        raise TypeError(msg)

    override_cd = (
        None if compute_dtype is None else normalize_float_dtype_name(compute_dtype)
    )

    matched_order: list[str] = []
    matched_targets: dict[str, tuple[Array, QSpec, str]] = {}
    has_fake_quantized = False

    if isinstance(plan_or_manifest, PlanManifest):
        verify_plan_compatibility(model, plan_or_manifest)
        entries = plan_or_manifest.entries
        for _kp, path, leaf, _anc in iter_tree_leaves(model):
            if isinstance(leaf, FakeQuantized):
                leaf._check_integrity(path=path)
                has_fake_quantized = True
            if path in entries:
                if not _is_real_float_leaf(leaf, allow_abstract=False):
                    msg = f"quantize_plan requires concrete floating arrays, got {type(leaf).__name__} at {path!r}"
                    raise ValueError(msg)
                entry: ManifestEntry = entries[path]
                eff_cd = entry.compute_dtype if override_cd is None else override_cd
                qspec = QSpec(encoding=entry.encoding, range=fixed)
                matched_order.append(path)
                matched_targets[path] = (jnp.asarray(leaf), qspec, eff_cd)
    elif isinstance(plan_or_manifest, QuantPlan):

        def _on_existing(_path: str, existing: FakeQuantized | QArray) -> None:
            nonlocal has_fake_quantized
            if isinstance(existing, FakeQuantized):
                has_fake_quantized = True

        def _on_match(
            path: str, leaf: Any, shape: tuple[int, ...], chosen_spec: QSpec
        ) -> None:
            if not _is_real_float_leaf(leaf, allow_abstract=False):
                msg = f"quantize_plan requires concrete floating arrays, got {type(leaf).__name__} at {path!r}"
                raise ValueError(msg)
            if chosen_spec.rounding == "stochastic":
                msg = f"quantize_plan does not support stochastic rounding (path={path!r})"
                raise ValueError(msg)
            eff_cd = (
                normalize_float_dtype_name(leaf.dtype)
                if override_cd is None
                else override_cd
            )
            chosen_spec.encoding.layout(shape, eff_cd, path=path)
            matched_order.append(path)
            matched_targets[path] = (jnp.asarray(leaf), chosen_spec, eff_cd)

        _evaluate_plan_matches(
            model, plan_or_manifest, on_match=_on_match, on_existing=_on_existing
        )
    else:
        msg = f"plan_or_manifest must be QuantPlan or PlanManifest, got {type(plan_or_manifest).__name__}"
        raise TypeError(msg)

    matched_set = set(matched_order)
    if stats_groups is not None:
        if not isinstance(stats_groups, Mapping):
            msg = f"stats_groups must be a Mapping[str, str] or None, got {type(stats_groups).__name__}"
            raise TypeError(msg)
        unknown_group_paths: list[str] = []
        for k, v in stats_groups.items():
            if type(k) is not str or not k or type(v) is not str or not v:
                msg = "stats_groups keys and values must be non-empty strings"
                raise ValueError(msg)
            if k not in matched_set:
                unknown_group_paths.append(k)
        if unknown_group_paths:
            msg = f"stats_groups contains non-quantized or unknown leaf paths: {sorted(unknown_group_paths)}"
            raise ValueError(msg)

    if method in ("rtn", "mse"):
        if stats is not None:
            if isinstance(stats, Mapping):
                if len(stats) > 0 and not allow_unused_stats:
                    msg = (
                        f"Unused stats keys passed to quantize_plan(method={method!r}): "
                        f"{sorted(str(k) for k in stats)}"
                    )
                    raise ValueError(msg)
            elif not callable(stats):
                msg = f"stats must be a Mapping, Callable, or None, got {type(stats).__name__}"
                raise TypeError(msg)
    else:
        # Upfront GPTQ shape and stats-key validation before allocating device scratch.
        for path in matched_order:
            w, sp, _cd = matched_targets[path]
            if w.ndim != 2:
                if conv_out_axis is None or w.ndim < 3:
                    msg = (
                        f"GPTQ requires 2D weights (or ndim >= 3 with conv_out_axis set); "
                        f"leaf {path!r} (format={sp.encoding.format.name!r}) has shape {tuple(w.shape)}"
                    )
                    raise ValueError(msg)
                fold_weight_2d(w, sp.encoding, out_axis=conv_out_axis)

        leaf_key_map = {
            p: (stats_groups.get(p, p) if stats_groups is not None else p)
            for p in matched_order
        }
        expected_keys = set(leaf_key_map.values())
        if stats is None:
            if on_missing_stats == "error" and expected_keys:
                msg = f"method='gptq' requires stats for expected keys: {sorted(expected_keys)}"
                raise ValueError(msg)
        elif isinstance(stats, Mapping):
            provided_keys = set(stats.keys())
            missing_keys = sorted(expected_keys - provided_keys)
            unused_keys = sorted(provided_keys - expected_keys)
            if missing_keys and on_missing_stats == "error":
                msg = (
                    f"Missing stats keys for method='gptq': missing={missing_keys}, "
                    f"provided={sorted(str(k) for k in provided_keys)}"
                )
                raise ValueError(msg)
            if unused_keys and not allow_unused_stats:
                msg = (
                    f"Unused/stale stats keys for method='gptq': unused={unused_keys}, "
                    f"expected={sorted(expected_keys)}"
                )
                raise ValueError(msg)
        elif not callable(stats):
            msg = f"stats must be a Mapping, Callable, or None, got {type(stats).__name__}"
            raise TypeError(msg)

    quantized_leaves: dict[str, QArray] = {}
    leaf_reports: dict[str, LeafPTQReport] = {}

    def _run_rtn_leaf(
        path: str, w: Array, sp: QSpec, cd: str, *, fell_back: bool
    ) -> None:
        try:
            cal = calibrate.estimate_scales(w, sp)
            q_leaf = cal.quantize(w, sp, compute_dtype=cd)
            jax.block_until_ready(q_leaf)
        except Exception as exc:  # noqa: BLE001
            msg = f"PTQ failed at leaf {path!r} (shape={tuple(w.shape)}, format={sp.encoding.format.name!r}): {exc}"
            _reraise_with_context(exc, msg)
        quantized_leaves[path] = q_leaf
        lr = LeafPTQReport(
            path=path,
            shape=tuple(w.shape),
            format=sp.encoding.format.name,
            method="rtn",
            rtn_hessian_loss=None,
            hessian_loss_after=None,
            dead_columns=0,
            effective_damping=None,
            damp_retries=0,
            cholesky_converged=None,
            fell_back_to_rtn=fell_back,
        )
        leaf_reports[path] = lr
        if on_leaf is not None:
            on_leaf(path, lr)

    if method == "rtn":
        if solver_kwargs:
            msg = f"Unexpected solver_kwargs for method='rtn': {sorted(solver_kwargs.keys())}"
            raise ValueError(msg)
        for path in matched_order:
            w, sp, cd = matched_targets[path]
            _run_rtn_leaf(path, w, sp, cd, fell_back=False)
    elif method == "mse":
        for path in matched_order:
            w, sp, cd = matched_targets[path]
            try:
                cal = calibrate.mse(w, sp, **solver_kwargs)
                q_leaf = cal.quantize(w, sp, compute_dtype=cd)
                jax.block_until_ready(q_leaf)
            except Exception as exc:  # noqa: BLE001
                msg = f"PTQ failed at leaf {path!r} (shape={tuple(w.shape)}, format={sp.encoding.format.name!r}): {exc}"
                _reraise_with_context(exc, msg)
            quantized_leaves[path] = q_leaf
            lr = LeafPTQReport(
                path=path,
                shape=tuple(w.shape),
                format=sp.encoding.format.name,
                method="mse",
                rtn_hessian_loss=None,
                hessian_loss_after=None,
                dead_columns=0,
                effective_damping=None,
                damp_retries=0,
                cholesky_converged=None,
                fell_back_to_rtn=False,
            )
            leaf_reports[path] = lr
            if on_leaf is not None:
                on_leaf(path, lr)
    else:
        # Group-scoped GPTQ execution keeping peak HBM bounded to one active HessianFactor.
        factor_kw_names = {
            "percdamp",
            "adaptive_damping",
            "max_damp_retries",
            "actorder",
            "perm",
        }
        gptq_only_kw_names = {"block_size", "dynamic_groups"}
        unknown_kws = set(solver_kwargs.keys()) - factor_kw_names - gptq_only_kw_names
        if unknown_kws:
            msg = f"Unexpected solver_kwargs for method='gptq': {sorted(unknown_kws)}"
            raise ValueError(msg)

        factor_kwargs = {
            k: solver_kwargs[k] for k in factor_kw_names if k in solver_kwargs
        }
        kernel_kwargs = {
            k: solver_kwargs[k] for k in gptq_only_kw_names if k in solver_kwargs
        }

        groups_in_order: list[str] = []
        group_members: dict[str, list[str]] = {}
        for path in matched_order:
            s_key = stats_groups.get(path, path) if stats_groups is not None else path
            if s_key not in group_members:
                groups_in_order.append(s_key)
                group_members[s_key] = []
            group_members[s_key].append(path)

        for s_key in groups_in_order:
            members = group_members[s_key]
            raw_stat = (
                None
                if stats is None
                else (stats.get(s_key) if isinstance(stats, Mapping) else stats(s_key))
            )
            if raw_stat is None:
                if on_missing_stats == "error":
                    msg = f"Stats provider returned None for key {s_key!r} (leaves: {members})"
                    raise ValueError(msg)
                for path in members:
                    w, sp, cd = matched_targets[path]
                    _run_rtn_leaf(path, w, sp, cd, fell_back=True)
                continue

            first_p = members[0]
            first_w, first_sp, _ = matched_targets[first_p]
            try:
                if isinstance(raw_stat, HessianFactor):
                    if any(v is not None for v in factor_kwargs.values()):
                        msg = (
                            "Factoring kwargs (percdamp, actorder, perm, adaptive_damping, max_damp_retries) "
                            "cannot be passed when stats yields a pre-factored HessianFactor"
                        )
                        raise ValueError(msg)
                    factor = raw_stat
                else:
                    eff_fk = {k: v for k, v in factor_kwargs.items() if v is not None}
                    factor = factor_hessian(raw_stat, **eff_fk)
                jax.block_until_ready(factor)
                if bool(factor.status.nonfinite_input):
                    msg = f"Non-finite Hessian input for stats key {s_key!r}"
                    raise ValueError(msg)
            except Exception as exc:  # noqa: BLE001
                msg = (
                    f"Hessian factorization failed for group {s_key!r} at leaf {first_p!r} "
                    f"(shape={tuple(first_w.shape)}, format={first_sp.encoding.format.name!r}): {exc}"
                )
                _reraise_with_context(exc, msg)

            for path in members:
                w, sp, cd = matched_targets[path]
                try:
                    if w.ndim == 2:
                        res = gptq(
                            w,
                            factor,
                            sp,
                            compute_dtype=cd,
                            return_info=True,
                            **kernel_kwargs,
                        )
                    else:
                        assert conv_out_axis is not None
                        res = gptq_conv(
                            w,
                            factor,
                            sp,
                            out_axis=conv_out_axis,
                            compute_dtype=cd,
                            return_info=True,
                            **kernel_kwargs,
                        )
                    assert isinstance(res, tuple)
                    q_leaf, diag = res
                    jax.block_until_ready((q_leaf, diag))
                    if (
                        bool(diag.nonfinite_input)
                        or int(diag.nonfinite_output_count) > 0
                    ):
                        msg = (
                            f"Non-finite values detected during GPTQ "
                            f"(nonfinite_input={bool(diag.nonfinite_input)}, "
                            f"nonfinite_output_count={int(diag.nonfinite_output_count)})"
                        )
                        raise ValueError(msg)
                except Exception as exc:  # noqa: BLE001
                    msg = (
                        f"GPTQ failed at leaf {path!r} "
                        f"(shape={tuple(w.shape)}, format={sp.encoding.format.name!r}): {exc}"
                    )
                    _reraise_with_context(exc, msg)

                quantized_leaves[path] = q_leaf
                conv_ok = bool(diag.cholesky_converged)
                lr = LeafPTQReport(
                    path=path,
                    shape=tuple(w.shape),
                    format=sp.encoding.format.name,
                    method="gptq",
                    rtn_hessian_loss=_opt_finite_float(diag.rtn_hessian_loss)
                    if conv_ok
                    else None,
                    hessian_loss_after=_opt_finite_float(diag.hessian_loss_after)
                    if conv_ok
                    else None,
                    dead_columns=int(diag.dead_columns),
                    effective_damping=_opt_finite_float(diag.effective_damping)
                    if conv_ok
                    else None,
                    damp_retries=int(diag.damp_retries),
                    cholesky_converged=conv_ok,
                    fell_back_to_rtn=bool(diag.fell_back_to_rtn),
                )
                leaf_reports[path] = lr
                if on_leaf is not None:
                    on_leaf(path, lr)

            del factor, raw_stat

    q_model = map_tree_leaves(
        model,
        lambda _kp, path, leaf, _anc: quantized_leaves.get(path, leaf),
    )
    ordered_reports = tuple(leaf_reports[p] for p in matched_order)
    regressions = tuple(
        lr.path
        for lr in ordered_reports
        if lr.rtn_hessian_loss is not None
        and lr.hessian_loss_after is not None
        and lr.hessian_loss_after > lr.rtn_hessian_loss
    )
    manifest_fp = (
        None if has_fake_quantized else extract_manifest(q_model).fingerprint()
    )
    report = PTQReport(
        method=method,
        manifest_fingerprint=manifest_fp,
        leaves=ordered_reports,
        regression_warnings=regressions,
    )
    return q_model, report


__all__ = [
    "CholeskyStatus",
    "GPTQDiagnostics",
    "GridBrackets",
    "HessianFactor",
    "InputStats",
    "LeafPTQReport",
    "MissingStatsPolicy",
    "PTQMethod",
    "PTQReport",
    "asymmetric_weight_target",
    "damped_cholesky",
    "factor_hessian",
    "fold_weight_2d",
    "gptq",
    "gptq_conv",
    "grid_brackets",
    "magr",
    "quantize_plan",
    "soft_round",
    "soft_round_init",
    "unfold_qarray_nd",
]
