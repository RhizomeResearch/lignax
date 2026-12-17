"""Rounding modes and Straight-Through Estimator (STE) primitives."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any, Protocol

import jax
import jax.core
import jax.numpy as jnp

if TYPE_CHECKING:
    from jax import Array
    from jax.typing import DTypeLike

    from lignax.formats import Format

VALID_ROUNDING_MODES: frozenset[str] = frozenset({"nearest", "stochastic", "floor"})
_E8M0_DTYPE = jnp.dtype("float8_e8m0fnu")


def _is_real_float_dtype(dtype: Any) -> bool:
    """Return True for real floating dtypes excluding scale-only float8_e8m0fnu."""
    return bool(jnp.issubdtype(dtype, jnp.floating)) and dtype != _E8M0_DTYPE


def _check_real_floating(x: Array, *, name: str = "x") -> None:
    if not _is_real_float_dtype(x.dtype):
        msg = f"{name} must have a real floating dtype, got {x.dtype}"
        raise TypeError(msg)


def _validate_rounding(rounding: str, key: Array | None) -> None:
    if type(rounding) is not str or rounding not in VALID_ROUNDING_MODES:
        msg = f"Invalid rounding mode {rounding!r}; expected one of {sorted(VALID_ROUNDING_MODES)}"
        raise ValueError(msg)
    if rounding == "stochastic" and key is None:
        msg = "Stochastic rounding requires a non-None PRNG key"
        raise ValueError(msg)


_THREEFRY2X32_ROUNDS = 12
_THREEFRY2X32_ROTS: tuple[int, ...] = (13, 15, 26, 6, 17, 29, 16, 24)
_THREEFRY2X32_PARITY = 0x1BD11BDA
_THREEFRY2X32_WEYL0 = 0x9E3779B9
_THREEFRY2X32_WEYL1 = 0xBB67AE85


def _key_to_words(key: Array) -> Array:
    """Extract 2-word ``uint32`` state from a single PRNG key."""
    if not hasattr(key, "dtype") or not hasattr(key, "shape"):
        msg = f"Expected a JAX PRNG key array, got {type(key).__name__}"
        raise ValueError(msg)
    is_typed = bool(jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key))
    if is_typed:
        if key.ndim != 0:
            msg = f"Expected a single 0D PRNG key, got shape {key.shape!r}"
            raise ValueError(msg)
        raw = jax.random.key_data(key)
    else:
        if not jnp.issubdtype(key.dtype, jnp.integer):
            msg = f"Unsupported PRNG key dtype {key.dtype!r}"
            raise ValueError(msg)
        raw = jnp.asarray(key, dtype=jnp.uint32)
    if raw.shape == (2,):
        return raw
    if raw.shape == (4,):
        return jax.lax.bitwise_xor(raw[:2], raw[2:])
    if is_typed:
        return jax.random.bits(key, (2,), dtype=jnp.uint32)
    msg = f"Expected a single PRNG key with shape (2,) or (4,), got shape {raw.shape!r}"
    raise ValueError(msg)


def _rotl32(x: Array, bits: int) -> Array:
    return jax.lax.bitwise_or(
        jax.lax.shift_left(x, jnp.uint32(bits)),
        jax.lax.shift_right_logical(x, jnp.uint32(32 - bits)),
    )


def _explicit_iota_sharding(like: Any, shape: tuple[int, ...]) -> Any:
    """Return ``like``'s explicit NamedSharding when active and shape-matched."""
    if like is None or not jax.sharding.get_abstract_mesh().explicit_axes:
        return None
    if tuple(getattr(like, "shape", ())) != shape:
        return None
    sharding = (
        jax.typeof(like).sharding
        if isinstance(like, (jax.Array, jax.core.Tracer))
        else getattr(like, "sharding", None)
    )
    if (
        isinstance(sharding, jax.sharding.NamedSharding)
        and getattr(sharding, "spec", None) is not None
        and len(sharding.spec) <= len(shape)
    ):
        return sharding
    return None


def _threefry_u32_impl(
    key_words: Array,
    shape: tuple[int, ...],
    out_sharding: Any = None,
) -> Array:
    """Elementwise 12-round Weyl-premixed Threefry-2x32-12 ``uint32`` generator.

    Avoids ``jax.random.bits``'s ``iota_2x32_shape`` CSE / horizontal-fusion HBM spikes
    across equal-shaped layers while preserving 1-device, Auto, Explicit, and vmap parity.
    """
    if 0 in shape:
        return jnp.zeros(shape, dtype=jnp.uint32, out_sharding=out_sharding)

    k0 = jax.lax.bitwise_xor(key_words[0], jnp.uint32(_THREEFRY2X32_WEYL0))
    k1 = jax.lax.bitwise_xor(key_words[1], jnp.uint32(_THREEFRY2X32_WEYL1))
    k2 = jax.lax.bitwise_xor(
        jax.lax.bitwise_xor(k0, k1), jnp.uint32(_THREEFRY2X32_PARITY)
    )
    ks = (k0, k1, k2)

    def _bcast(word: Array) -> Array:
        if len(shape) == 0:
            return word
        return jax.lax.broadcast_in_dim(word, shape, (), out_sharding=out_sharding)

    def _fold_iota_axes(axes: list[int], k_word: Array) -> Array:
        if not axes:
            return _bcast(k_word)
        acc = jax.lax.add(
            jax.lax.broadcasted_iota(
                jnp.uint32, shape, axes[0], out_sharding=out_sharding
            ),
            _bcast(k_word),
        )
        for ax_i in axes[1:]:
            acc = jax.lax.add(
                jax.lax.mul(acc, _bcast(jnp.uint32(shape[ax_i] & 0xFFFFFFFF))),
                jax.lax.broadcasted_iota(
                    jnp.uint32, shape, ax_i, out_sharding=out_sharding
                ),
            )
        return acc

    if len(shape) == 0:
        x0, x1 = k0, k1
    else:
        left_axes: list[int] = []
        right_axes: list[int] = []
        left_prod = 1
        right_prod = 1
        for ax_i, dim in enumerate(shape):
            if left_prod <= right_prod:
                left_axes.append(ax_i)
                left_prod *= dim
            else:
                right_axes.append(ax_i)
                right_prod *= dim

        x0 = _fold_iota_axes(left_axes, k0)
        x1 = _fold_iota_axes(right_axes, k1)

    for round_idx in range(_THREEFRY2X32_ROUNDS):
        x0 = jax.lax.add(x0, x1)
        x1 = jax.lax.bitwise_xor(_rotl32(x1, _THREEFRY2X32_ROTS[round_idx & 7]), x0)
        if (round_idx + 1) % 4 == 0:
            inj = (round_idx + 1) // 4
            x0 = jax.lax.add(x0, _bcast(ks[inj % 3]))
            x1 = jax.lax.add(
                x1,
                _bcast(jax.lax.add(ks[(inj + 1) % 3], jnp.uint32(inj))),
            )
    return x0


_threefry_u32_jit = jax.jit(_threefry_u32_impl, static_argnums=(1, 2))


def _stochastic_bits_u32(
    key: Array, shape: tuple[int, ...], *, like: Any = None
) -> Array:
    """Return elementwise ``uint32`` Threefry-2x32-12 bits via a shape-cached JIT kernel."""
    if type(shape) is not tuple or any(type(d) is not int or d < 0 for d in shape):
        msg = f"shape must be a tuple of non-negative concrete ints, got {shape!r}"
        raise ValueError(msg)
    key_words = _key_to_words(key)
    out_sharding = _explicit_iota_sharding(like, shape)
    return _threefry_u32_jit(key_words, shape, out_sharding)


def _uniform_f32_from_bits(bits_u32: Array) -> Array:
    """Convert ``uint32`` bits to uniform float32 values in ``[0, 1)`` using 23-bit mantissa."""
    return (bits_u32 >> jnp.uint32(9)).astype(jnp.float32) * jnp.float32(2.0**-23)


def _uniform_f32_01(key: Array, shape: tuple[int, ...], *, like: Any = None) -> Array:
    """Sample uniform float32 values in [0, 1) using 23-bit mantissa precision without float64 promotion."""
    return _uniform_f32_from_bits(_stochastic_bits_u32(key, shape, like=like))


def _round_stochastic_from_bits(x: Array, bits_u32: Array) -> Array:
    """Stochastically round floating ``x`` using pre-generated ``uint32`` bits."""
    u = _uniform_f32_from_bits(bits_u32)
    finite = jnp.isfinite(x)
    x_safe = jnp.where(finite, x, jnp.zeros_like(x))
    lo = jnp.floor(x_safe)
    if x.dtype == jnp.float64:
        frac = (x_safe - lo).astype(jnp.float32)
    else:
        frac = x_safe.astype(jnp.float32) - lo.astype(jnp.float32)
    res = lo + (u < frac).astype(x.dtype)
    return jnp.where(finite, res, x)


def _canonicalize_zero_f32(q: Array) -> Array:
    return jnp.where(q == jnp.float32(0.0), jnp.float32(0.0), q)


def round_to(x: Array, mode: str, *, key: Array | None = None) -> Array:
    """Round floating-point array ``x`` using ``nearest``, ``stochastic``, or ``floor``."""
    _check_real_floating(x)
    _validate_rounding(mode, key)
    if mode == "nearest":
        return jnp.rint(x)
    if mode == "floor":
        return jnp.floor(x)
    assert key is not None
    bits = _stochastic_bits_u32(key, x.shape, like=x)
    return _round_stochastic_from_bits(x, bits)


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


def _ste_forward(
    x_f32: Array,
    scale: Array,
    zp_f32: Array | None,
    format: Format,
    rounding: str,
    key: Array | None,
    global_scale: Array | None,
    *,
    inner_ste: bool,
) -> Array:
    eff_scale = scale if global_scale is None else scale * global_scale
    v = x_f32 / eff_scale
    if zp_f32 is None:
        q = format.quantize_elements(v, rounding, key)
        if not format.is_floating:
            q = _canonicalize_zero_f32(q)
        if inner_ste:
            u = _hard_clip(v, jnp.float32(format.qmin), jnp.float32(format.qmax))
            q = _ste_decoupled(u, q)
    else:
        lo_g = jnp.float32(format.qmin) - zp_f32
        hi_g = jnp.float32(format.qmax) - zp_f32
        u = _hard_clip(v, lo_g, hi_g)
        q = _canonicalize_zero_f32(round_to(u, rounding, key=key))
        if inner_ste:
            q = _ste_decoupled(u, q)
    return (q * scale) if global_scale is None else (q * scale) * global_scale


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
    return _ste_forward(
        x_f32, scale, zp_f32, format, rounding, key, global_scale, inner_ste=True
    ).astype(out_dtype)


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
    x_hat_f32 = _ste_forward(
        x_f32, scale, zp_f32, format, rounding, key, global_scale, inner_ste=False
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
