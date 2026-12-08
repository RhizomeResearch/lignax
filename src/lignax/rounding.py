"""Rounding modes and Straight-Through Estimator (STE) primitives."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Protocol

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from jax import Array
    from jax.typing import DTypeLike

    from lignax.formats import Format

VALID_ROUNDING_MODES: frozenset[str] = frozenset({"nearest", "stochastic", "floor"})


def round_to(x: Array, mode: str, *, key: Array | None = None) -> Array:
    """Round floating-point array ``x`` using ``nearest``, ``stochastic``, or ``floor``."""
    if not jnp.issubdtype(x.dtype, jnp.floating) or x.dtype == jnp.dtype(
        "float8_e8m0fnu"
    ):
        msg = f"x must have a real floating dtype, got {x.dtype}"
        raise TypeError(msg)
    if type(mode) is not str or mode not in VALID_ROUNDING_MODES:
        msg = f"Invalid rounding mode {mode!r}; expected one of {sorted(VALID_ROUNDING_MODES)}"
        raise ValueError(msg)
    if mode == "nearest":
        return jnp.rint(x)
    if mode == "floor":
        return jnp.floor(x)
    if key is None:
        msg = "Stochastic rounding requires a non-None PRNG key"
        raise ValueError(msg)
    bits = jax.random.bits(key, x.shape, dtype=jnp.uint32)
    u = (bits >> jnp.uint32(9)).astype(jnp.float32) * jnp.float32(2.0**-23)
    finite = jnp.isfinite(x)
    x_safe = jnp.where(finite, x, jnp.zeros_like(x))
    lo = jnp.floor(x_safe)
    if jnp.dtype(x.dtype) == jnp.float64:
        frac = (x_safe - lo).astype(jnp.float32)
    else:
        frac = x_safe.astype(jnp.float32) - lo.astype(jnp.float32)
    res = lo + (u < frac).astype(x.dtype)
    return jnp.where(finite, res, x)


def _hard_clip(v: Array, lo: Array | float, hi: Array | float) -> Array:
    """Strict-outside clamp avoiding jnp.clip's 0.5 boundary derivative tie-splitting."""
    lo_arr = jnp.asarray(lo, dtype=v.dtype)
    hi_arr = jnp.asarray(hi, dtype=v.dtype)
    return jnp.where(v < lo_arr, lo_arr, jnp.where(v > hi_arr, hi_arr, v))


@jax.custom_jvp
def _ste_decoupled(surrogate: Array, primal: Array) -> Array:
    """Forward returns ``primal`` directly; JVP forwards ``d_surrogate``."""
    del surrogate
    return primal


@_ste_decoupled.defjvp
def _ste_decoupled_jvp(
    primals: tuple[Array, Array],
    tangents: tuple[Array, Array],
) -> tuple[Array, Array]:
    _surrogate, primal = primals
    d_surrogate, _d_primal = tangents
    return primal, d_surrogate


@functools.partial(jax.custom_vjp, nondiff_argnums=(1,))
def _ste_lower_bound(u: Array, eps: float) -> Array:
    """Inward-passing lower-bound STE for positive learned scales."""
    return jnp.maximum(u, jnp.asarray(eps, dtype=u.dtype))


def _ste_lower_bound_fwd(u: Array, eps: float) -> tuple[Array, Array]:
    return jnp.maximum(u, jnp.asarray(eps, dtype=u.dtype)), u


def _ste_lower_bound_bwd(eps: float, u: Array, g: Array) -> tuple[Array]:
    eps_arr = jnp.asarray(eps, dtype=u.dtype)
    zero = jnp.asarray(0.0, dtype=g.dtype)
    pass_grad = (u > eps_arr) | (g < zero)
    return (jnp.where(pass_grad, g, jnp.zeros_like(g)),)


_ste_lower_bound.defvjp(_ste_lower_bound_fwd, _ste_lower_bound_bwd)


@functools.partial(jax.custom_vjp, nondiff_argnums=(1, 2))
def _ste_box_bound(u: Array, lo: float, hi: float) -> Array:
    """Two-sided inward-passing box STE for normalized learned zero points."""
    return jnp.clip(u, jnp.asarray(lo, dtype=u.dtype), jnp.asarray(hi, dtype=u.dtype))


def _ste_box_bound_fwd(u: Array, lo: float, hi: float) -> tuple[Array, Array]:
    return jnp.clip(
        u, jnp.asarray(lo, dtype=u.dtype), jnp.asarray(hi, dtype=u.dtype)
    ), u


def _ste_box_bound_bwd(lo: float, hi: float, u: Array, g: Array) -> tuple[Array]:
    lo_arr = jnp.asarray(lo, dtype=u.dtype)
    hi_arr = jnp.asarray(hi, dtype=u.dtype)
    zero = jnp.asarray(0.0, dtype=g.dtype)
    pass_grad = (
        ((u > lo_arr) & (u < hi_arr))
        | ((u <= lo_arr) & (g < zero))
        | ((u >= hi_arr) & (g > zero))
    )
    return (jnp.where(pass_grad, g, jnp.zeros_like(g)),)


_ste_box_bound.defvjp(_ste_box_bound_fwd, _ste_box_bound_bwd)


@functools.partial(jax.custom_jvp, nondiff_argnums=(1,))
def _grad_scale(x: Array, factor: float) -> Array:
    """Identity primal with tangent scaled by ``factor`` (supports jvp/vjp/grad/vmap)."""
    del factor
    return x


@_grad_scale.defjvp
def _grad_scale_jvp(
    factor: float,
    primals: tuple[Array],
    tangents: tuple[Array],
) -> tuple[Array, Array]:
    (x,) = primals
    (dx,) = tangents
    return x, dx * jnp.asarray(factor, dtype=dx.dtype)


class GradientEstimator(Protocol):
    """Protocol for fake-quantization forward/backward estimators."""

    def __call__(
        self,
        x_f32: Array,
        scale: Array,
        zp_f32: Array | None,
        format: Format,
        rounding: str,
        key: Array | None,
        out_dtype: DTypeLike,
        *,
        global_scale: Array | None = None,
    ) -> Array: ...


def ste_clipped(
    x_f32: Array,
    scale: Array,
    zp_f32: Array | None,
    format: Format,
    rounding: str,
    key: Array | None,
    out_dtype: DTypeLike,
    *,
    global_scale: Array | None = None,
) -> Array:
    """Inner decoupled Straight-Through Estimator with strict-outside clipping."""
    eff_scale = scale if global_scale is None else scale * global_scale
    v = x_f32 / eff_scale
    if zp_f32 is None:
        q_exact = format.quantize_elements(v, rounding, key)
        if not format.is_floating:
            q_exact = jnp.where(q_exact == jnp.float32(0.0), jnp.float32(0.0), q_exact)
        u = _hard_clip(v, jnp.float32(format.qmin), jnp.float32(format.qmax))
        q_f32 = _ste_decoupled(u, q_exact)
        x_hat_f32 = (
            (q_f32 * scale) if global_scale is None else (q_f32 * scale) * global_scale
        )
    else:
        lo_g = jnp.float32(format.qmin) - zp_f32
        hi_g = jnp.float32(format.qmax) - zp_f32
        u = _hard_clip(v, lo_g, hi_g)
        r = round_to(u, rounding, key=key)
        r = jnp.where(r == jnp.float32(0.0), jnp.float32(0.0), r)
        q_shifted = _ste_decoupled(u, r)
        x_hat_f32 = (
            (q_shifted * scale)
            if global_scale is None
            else (q_shifted * scale) * global_scale
        )
    return x_hat_f32.astype(out_dtype)


def ste_identity(
    x_f32: Array,
    scale: Array,
    zp_f32: Array | None,
    format: Format,
    rounding: str,
    key: Array | None,
    out_dtype: DTypeLike,
    *,
    global_scale: Array | None = None,
) -> Array:
    """Outer decoupled Straight-Through Estimator passing dx_hat/dx = 1 everywhere."""
    eff_scale = scale if global_scale is None else scale * global_scale
    v = x_f32 / eff_scale
    if zp_f32 is None:
        q_f32 = format.quantize_elements(v, rounding, key)
        if not format.is_floating:
            q_f32 = jnp.where(q_f32 == jnp.float32(0.0), jnp.float32(0.0), q_f32)
        x_hat_f32 = (
            (q_f32 * scale) if global_scale is None else (q_f32 * scale) * global_scale
        )
    else:
        lo_g = jnp.float32(format.qmin) - zp_f32
        hi_g = jnp.float32(format.qmax) - zp_f32
        u = _hard_clip(v, lo_g, hi_g)
        q_shifted = round_to(u, rounding, key=key)
        q_shifted = jnp.where(
            q_shifted == jnp.float32(0.0), jnp.float32(0.0), q_shifted
        )
        x_hat_f32 = (
            (q_shifted * scale)
            if global_scale is None
            else (q_shifted * scale) * global_scale
        )
    surrogate = jnp.broadcast_to(x_f32, x_hat_f32.shape)
    return _ste_decoupled(surrogate, x_hat_f32).astype(out_dtype)


__all__ = [
    "VALID_ROUNDING_MODES",
    "GradientEstimator",
    "_grad_scale",
    "_hard_clip",
    "_ste_box_bound",
    "_ste_decoupled",
    "_ste_lower_bound",
    "round_to",
    "ste_clipped",
    "ste_identity",
]
