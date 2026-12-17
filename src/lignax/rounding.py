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
        # RBG duplicates the two seed words. XOR alone cancels every such key.
        left, right = raw[:2], raw[2:]
        return jnp.where(jnp.all(left == right), left, left ^ right)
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


@functools.partial(jax.custom_vjp, nondiff_argnums=(1, 2))
def inward_clip(x: Array, lower: float, upper: float | None = None) -> Array:
    """Clip a parameter and pass only inward updates at or beyond a bound.

    The bounds are static scalars. Under gradient descent, a negative gradient
    increases a value at the lower bound and a positive one decreases a value
    at the upper bound. This surrogate depends on the incoming gradient and
    therefore supports reverse mode only.
    """
    _check_real_floating(x)
    if upper is not None and not lower < upper:
        raise ValueError("inward_clip requires lower < upper")
    lo = jnp.asarray(lower, dtype=x.dtype)
    hi = None if upper is None else jnp.asarray(upper, dtype=x.dtype)
    return jnp.clip(x, lo, hi)


def _inward_clip_fwd(
    x: Array, lower: float, upper: float | None
) -> tuple[Array, Array]:
    return inward_clip(x, lower, upper), x


def _inward_clip_bwd(
    lower: float, upper: float | None, x: Array, g: Array
) -> tuple[Array]:
    keep = (x > jnp.asarray(lower, dtype=x.dtype)) | (g < 0)
    if upper is not None:
        keep &= (x < jnp.asarray(upper, dtype=x.dtype)) | (g > 0)
    return (jnp.where(keep, g, jnp.zeros_like(g)),)


inward_clip.defvjp(_inward_clip_fwd, _inward_clip_bwd)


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


@jax.jit
def _grid_divide(x: Array, scale: Array) -> Array:
    """Keep FP32 division at rounding thresholds on reciprocal-multiply backends."""
    # Keep the low terms of the product normal, even for extreme scales.
    adjust = jnp.where(
        scale > jnp.float32(2**90),
        jnp.float32(2.0**-64),
        jnp.where(scale < jnp.float32(2.0**-78), jnp.float32(2.0**64), jnp.float32(1)),
    )
    x, scale = x * adjust, scale * adjust
    q = jax.lax.reduce_precision(x / scale, 8, 23)
    # Dekker's split into half-width significands makes the leading
    # product exact. Computing x - q * scale directly loses the residual
    # on devices without a fused multiply-add for this expression.
    q_hi = jax.lax.reduce_precision(q, 8, 11)
    s_hi = jax.lax.reduce_precision(scale, 8, 11)
    q_lo, s_lo = q - q_hi, scale - s_hi
    error = x - q_hi * s_hi
    error = (error - q_hi * s_lo) - q_lo * s_hi
    error = error - q_lo * s_lo
    # Far outside the grids, saturation handles infinities too.
    # A zero residual added to -0.0 would erase its sign on floating grids.
    return jnp.where((q != 0) & (jnp.abs(q) < 2**24), q + error / scale, q)


def _finite_grid_overflow(
    x: Array, scaled: Array, fmt: Format, *, scale: Array | None = None
) -> Array:
    """Keep E5M2's genuine infinities distinct from overflow during scaling."""
    if fmt.name != "fp8_e5m2":
        return scaled
    # A finite sentinel outside the grid preserves the clipped STE's zero
    # input derivative. Substituting qmax here would put it on the boundary.
    limit = jnp.float32(2**16)
    overflow = jnp.isfinite(x) & jnp.isinf(scaled)
    if scale is not None:
        overflow &= scale > 0
    return jnp.where(overflow, jnp.where(scaled < 0, -limit, limit), scaled)


def _scale_input(
    x: Array, scale: Array, fmt: Format, *, pre_mul: Array | None = None
) -> Array:
    """Scale into grid coordinates, optionally with a split E8M0 power of two."""
    if pre_mul is None and (not fmt.is_floating or fmt.bits == 4):
        return _grid_divide(x, scale)
    # A reciprocal of a scale above 2^126 is subnormal. Even x / scale
    # can flush to zero when XLA lowers it to a reciprocal multiply.
    # Keep the select at the scale shape. Selecting directly over x can
    # retain a full FP32 activation per layer through the backward pass.
    adjust = jnp.where(scale > jnp.float32(2.0**126), jnp.float32(0.25), jnp.float32(1))
    scale = scale * adjust
    if pre_mul is not None:
        scaled = (x * pre_mul) * adjust / scale
    elif fmt.is_floating and fmt.bits == 8:
        # FP8 current scaling multiplies by a float32 factor. Derive it
        # once per stored scale so CPU and CUDA agree at halfway values.
        with jax.enable_x64(True):
            inverse = jnp.reciprocal(scale.astype(jnp.float64))
            factor = jax.lax.reduce_precision(inverse, 8, 23).astype(jnp.float32)
        scaled = (x * adjust) * factor
    else:
        scaled = (x * adjust) / scale
    return _finite_grid_overflow(x, scaled, fmt, scale=scale)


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
    v = _scale_input(
        jax.lax.stop_gradient(x_f32), jax.lax.stop_gradient(eff_scale), format
    )
    lo, hi = jnp.float32(format.qmin), jnp.float32(format.qmax)
    if zp_f32 is None:
        q = format.quantize_elements(v, rounding, key)
        if not format.is_floating:
            q = _canonicalize_zero_f32(q)
    else:
        lo, hi = lo - zp_f32, hi - zp_f32
        u = _hard_clip(v, lo, hi)
        q = _canonicalize_zero_f32(round_to(u, rounding, key=key))
    decoded = (q * scale) if global_scale is None else (q * scale) * global_scale
    if not inner_ste:
        return decoded

    # LSQ, Eq. 3. Differentiating x / s and then multiplying by s forms
    # 1 / s², which can overflow or underflow even if v and q are small.
    inside = (lo <= v) & (v <= hi)
    slope = jax.lax.stop_gradient(q - jnp.where(inside, v, 0.0))
    if zp_f32 is not None:
        # A clipped affine output moves by -s for a unit zero-point shift.
        slope = _ste_decoupled(jnp.where(inside, 0.0, -zp_f32), slope)
    surrogate = jnp.where(inside, x_f32, 0.0) + slope * eff_scale
    return _ste_decoupled(surrogate, decoded)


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
    "_ste_decoupled",
    "inward_clip",
    "round_to",
    "ste_clipped",
    "ste_identity",
]
