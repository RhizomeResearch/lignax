"""Element quantization formats, lane-width helpers, and bijective format registry."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Protocol

import jax
import jax.numpy as jnp
import numpy as np

from lignax.rounding import (
    _canonicalize_zero_f32,
    _check_real_floating,
    _explicit_iota_sharding,
    _hard_clip,
    _round_stochastic_from_bits,
    _stochastic_bits_u32,
    _uniform_f32_01,
    _validate_rounding,
    round_to,
)

if TYPE_CHECKING:
    from jax import Array

ALLOWED_INT_BITS: frozenset[int] = frozenset({2, 3, 4, 5, 6, 7, 8, 16})

NF4_LEVELS: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)


def lanes_per_byte(bits: int) -> int:
    """Return the number of packed sub-byte lanes per uint8 byte."""
    if type(bits) is not int or bits <= 0:
        msg = f"bits must be a positive int, got {bits!r}"
        raise ValueError(msg)
    if bits <= 2:
        return 4
    if bits <= 4:
        return 2
    return 1


def compute_pad_last(logical_last: int, bits: int) -> int:
    """Return trailing zero-fill pad lanes on axis=-1 for a logical length."""
    if type(logical_last) is not int or logical_last < 0:
        msg = f"logical_last must be a non-negative int, got {logical_last!r}"
        raise ValueError(msg)
    lanes = lanes_per_byte(bits)
    return (-logical_last) % lanes


class Format(Protocol):
    """Scalar element quantization grid protocol."""

    @property
    def name(self) -> str: ...
    @property
    def bits(self) -> int: ...
    @property
    def native_dtype(self) -> str: ...
    @property
    def is_floating(self) -> bool: ...
    @property
    def supports_zero_point(self) -> bool: ...
    @property
    def qmin(self) -> float: ...
    @property
    def qmax(self) -> float: ...
    @property
    def outer_step_width(self) -> float: ...

    def quantize_elements(
        self, x_scaled: Array, rounding: str, key: Array | None
    ) -> Array: ...
    def encode(self, q_float32: Array) -> Array: ...
    def decode(self, codes: Array) -> Array: ...
    def to_descriptor(self) -> dict[str, Any]: ...


def _widen_codes(values: Array) -> Array:
    """Keep sub-byte conversions correct inside fused CUDA reductions."""
    if values.dtype == jnp.int4:
        # A fused signed read can drop the upper nibble of each byte.
        # Read both lanes as unsigned, then sign-extend in a full byte.
        lanes = values.astype(jnp.uint4)
        return (lanes.astype(jnp.int8) ^ 8) - 8
    if values.dtype in (jnp.int2, jnp.uint2):
        # Even on JAX 0.12.1, fusing a two-bit read with isfinite + all
        # can crash the CUDA compiler. Separate the read after widening.
        return jax.lax.optimization_barrier(values.astype(jnp.int8))
    return values


@dataclass(frozen=True)
class IntFormat:
    """Fixed-width integer element format (signed/unsigned, full/narrow)."""

    bits: int
    signed: bool = True
    narrow: bool = False

    def __post_init__(self) -> None:
        if type(self.bits) is not int or self.bits not in ALLOWED_INT_BITS:
            msg = f"IntFormat bits must be one of {sorted(ALLOWED_INT_BITS)}, got {self.bits!r}"
            raise ValueError(msg)
        if type(self.signed) is not bool:
            msg = f"IntFormat signed must be a bool, got {self.signed!r}"
            raise ValueError(msg)
        if type(self.narrow) is not bool:
            msg = f"IntFormat narrow must be a bool, got {self.narrow!r}"
            raise ValueError(msg)
        if not self.signed and self.narrow:
            msg = "narrow=True is not supported for unsigned IntFormat"
            raise ValueError(msg)

    @property
    def name(self) -> str:
        prefix = "int" if self.signed else "uint"
        suffix = "_narrow" if self.narrow else ""
        return f"{prefix}{self.bits}{suffix}"

    @property
    def native_dtype(self) -> str:
        prefix = "int" if self.signed else "uint"
        if self.bits == 2:
            container = 2
        elif self.bits <= 4:
            container = 4
        elif self.bits <= 8:
            container = 8
        else:
            container = 16
        return f"{prefix}{container}"

    @property
    def is_floating(self) -> bool:
        return False

    @property
    def supports_zero_point(self) -> bool:
        return not (self.bits == 2 and self.signed and self.narrow)

    @property
    def qmin(self) -> float:
        if not self.signed:
            return 0.0
        if self.narrow:
            return float(-(2 ** (self.bits - 1) - 1))
        return float(-(2 ** (self.bits - 1)))

    @property
    def qmax(self) -> float:
        if not self.signed:
            return float(2**self.bits - 1)
        return float(2 ** (self.bits - 1) - 1)

    @property
    def outer_step_width(self) -> float:
        return 1.0

    def quantize_elements(
        self, x_scaled: Array, rounding: str, key: Array | None
    ) -> Array:
        _check_real_floating(x_scaled, name="x_scaled")
        x_f32 = x_scaled.astype(jnp.float32)
        q = round_to(x_f32, rounding, key=key)
        q = _hard_clip(q, jnp.float32(self.qmin), jnp.float32(self.qmax))
        return _canonicalize_zero_f32(q)

    def encode(self, q_float32: Array) -> Array:
        q = q_float32.astype(jnp.float32)
        q = jnp.where(jnp.isnan(q), jnp.float32(0.0), q)
        q = _hard_clip(q, jnp.float32(self.qmin), jnp.float32(self.qmax))
        # A fused reduction can also corrupt the output of a native 2-bit cast.
        if self.bits == 2 and jax.__version_info__ < (0, 12, 1):
            q = jax.lax.optimization_barrier(q.astype(jnp.int8))
        return q.astype(jnp.dtype(self.native_dtype))

    def decode(self, codes: Array) -> Array:
        return _widen_codes(codes).astype(jnp.float32)

    def to_descriptor(self) -> dict[str, Any]:
        return {
            "kind": "int",
            "bits": self.bits,
            "signed": self.signed,
            "narrow": self.narrow,
        }


_FLOAT_NATIVE_DTYPES: dict[str, str] = {
    "fp8_e4m3fn": "float8_e4m3fn",
    "fp8_e5m2": "float8_e5m2",
    "fp4_e2m1fn": "float4_e2m1fn",
}

_FLOAT_SPECS: dict[str, tuple[int, int, int, bool, bool]] = {
    "fp8_e4m3fn": (4, 3, 7, False, True),
    "fp8_e5m2": (5, 2, 15, True, True),
    "fp4_e2m1fn": (2, 1, 1, False, False),
}


@dataclass(frozen=True)
class FloatFormat:
    """Mini-float element format emulated via integer-ALU IEEE-754 bit manipulation."""

    name: str
    e: int
    m: int
    bias: int
    has_inf: bool
    has_nan: bool = True

    def __post_init__(self) -> None:
        if type(self.name) is not str or self.name not in _FLOAT_NATIVE_DTYPES:
            msg = f"Unsupported FloatFormat name {self.name!r}"
            raise ValueError(msg)
        for field_name in ("e", "m", "bias"):
            val = getattr(self, field_name)
            if type(val) is not int or val <= 0:
                msg = f"FloatFormat.{field_name} must be a positive int, got {val!r}"
                raise ValueError(msg)
        if type(self.has_inf) is not bool or type(self.has_nan) is not bool:
            msg = "FloatFormat has_inf and has_nan must be bool"
            raise ValueError(msg)
        if self.m >= 23:
            msg = f"FloatFormat mantissa bits must be < 23, got {self.m}"
            raise ValueError(msg)
        expected_params = _FLOAT_SPECS[self.name]
        actual_params = (self.e, self.m, self.bias, self.has_inf, self.has_nan)
        if actual_params != expected_params:
            msg = (
                f"FloatFormat {self.name!r} parameters {actual_params} do not match canonical "
                f"(e, m, bias, has_inf, has_nan)={expected_params}"
            )
            raise ValueError(msg)

    @property
    def bits(self) -> int:
        return 1 + self.e + self.m

    @property
    def native_dtype(self) -> str:
        return _FLOAT_NATIVE_DTYPES[self.name]

    @property
    def is_floating(self) -> bool:
        return True

    @property
    def supports_zero_point(self) -> bool:
        return False

    @property
    def _max_unbiased_exp(self) -> int:
        max_exp_field = (2**self.e - 2) if self.has_inf else (2**self.e - 1)
        return max_exp_field - self.bias

    @property
    def qmax(self) -> float:
        max_mant = (
            (2**self.m - 2) if (not self.has_inf and self.has_nan) else (2**self.m - 1)
        )
        return float((1.0 + max_mant / (2**self.m)) * (2.0**self._max_unbiased_exp))

    @property
    def qmin(self) -> float:
        return -self.qmax

    @property
    def outer_step_width(self) -> float:
        return float(2.0 ** (self._max_unbiased_exp - self.m))

    def quantize_elements(
        self, x_scaled: Array, rounding: str, key: Array | None
    ) -> Array:
        _check_real_floating(x_scaled, name="x_scaled")
        _validate_rounding(rounding, key)

        orig_finite = jnp.isfinite(x_scaled)
        x = x_scaled.astype(jnp.float32)
        min_normal = jnp.float32(2.0 ** (1 - self.bias))
        is_subnormal = jnp.abs(x) < min_normal

        # Single Threefry draw shared across mutually exclusive subnormal and normal lanes.
        bits_u32: Array | None = None
        if rounding == "stochastic":
            assert key is not None
            bits_u32 = _stochastic_bits_u32(key, x.shape, like=x)

        # Subnormal branch: exact power-of-two float32 scaling avoids variable bit-shift clamping.
        x_sub = jnp.where(is_subnormal, x, jnp.float32(0.0))
        sub_scale_up = jnp.float32(2.0 ** (self.bias + self.m - 1))
        sub_scale_down = jnp.float32(2.0 ** (1 - self.bias - self.m))
        if rounding == "stochastic":
            assert bits_u32 is not None
            r_sub = (
                _round_stochastic_from_bits(x_sub * sub_scale_up, bits_u32)
                * sub_scale_down
            )
        else:
            r_sub = round_to(x_sub * sub_scale_up, rounding, key=None) * sub_scale_down
        subnormal_res = jnp.where(
            r_sub == jnp.float32(0.0), jnp.copysign(jnp.float32(0.0), x), r_sub
        )

        # Normal branch: constant-shift uint32 IEEE-754 mantissa rounding (no narrow float casts).
        shift = 23 - self.m
        mask = jnp.uint32(~((1 << shift) - 1) & 0xFFFFFFFF)
        low_mask = jnp.uint32((1 << shift) - 1)
        u = jax.lax.bitcast_convert_type(x, jnp.uint32)
        sign = u & jnp.uint32(0x80000000)
        mag = u & jnp.uint32(0x7FFFFFFF)

        if rounding == "nearest":
            half = jnp.uint32(1 << (shift - 1))
            lsb = (mag >> jnp.uint32(shift)) & jnp.uint32(1)
            round_bias = (half - jnp.uint32(1)) + lsb
            mag_rounded = (mag + round_bias) & mask
        elif rounding == "floor":
            is_neg = sign != jnp.uint32(0)
            mag_rounded = jnp.where(is_neg, (mag + low_mask) & mask, mag & mask)
        else:
            assert bits_u32 is not None
            rand_low = bits_u32 >> jnp.uint32(32 - shift)
            mag_rounded = (mag + rand_low) & mask

        qmax_u32 = jax.lax.bitcast_convert_type(jnp.float32(self.qmax), jnp.uint32)
        mag_sat = jnp.minimum(mag_rounded, qmax_u32)
        normal_res = jax.lax.bitcast_convert_type(sign | mag_sat, jnp.float32)

        res = jnp.where(is_subnormal, subnormal_res, normal_res)
        if self.has_inf:
            return jnp.where(orig_finite, res, x)
        inf_clamped = jnp.copysign(jnp.float32(self.qmax), x)
        return jnp.where(jnp.isnan(x), x, jnp.where(orig_finite, res, inf_clamped))

    def encode(self, q_float32: Array) -> Array:
        _check_real_floating(q_float32, name="q_float32")
        orig_finite = jnp.isfinite(q_float32)
        v = q_float32.astype(jnp.float32)
        qmax = jnp.float32(self.qmax)
        clamped = _hard_clip(v, -qmax, qmax)
        v = clamped if not self.has_inf else jnp.where(orig_finite, clamped, v)
        if not self.has_nan:
            v = jnp.where(jnp.isnan(v), jnp.float32(0.0), v)
        return v.astype(jnp.dtype(self.native_dtype))

    def decode(self, codes: Array) -> Array:
        return codes.astype(jnp.float32)

    def to_descriptor(self) -> dict[str, Any]:
        return {"kind": "float", "name": self.name}


@jax.jit(static_argnames=("levels",))
def _nearest_small_codebook(x: Array, levels: tuple[float, ...]) -> Array:
    # A short chain of comparisons fuses into packing. Dynamic lookups can
    # materialize several full-size float32 and index buffers on GPU.
    index = jnp.int32(0)
    for hi, (lower, upper) in enumerate(pairwise(levels), 1):
        # Comparing distances preserves even-index ties at FP32 boundaries
        # where rounding a precomputed midpoint can change the winning code.
        d_lo = x - jnp.float32(lower)
        d_hi = jnp.float32(upper) - x
        higher = d_hi < d_lo if hi % 2 else d_hi <= d_lo
        index = jnp.where(higher, jnp.int32(hi), index)
    return index


@dataclass(frozen=True)
class CodebookFormat:
    """Lookup-table non-uniform element grid (Layer 4.2 provisional)."""

    name: str
    levels: tuple[float, ...]

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name:
            msg = f"CodebookFormat name must be a non-empty str, got {self.name!r}"
            raise ValueError(msg)
        if type(self.levels) is not tuple:
            msg = f"CodebookFormat levels must be a tuple of floats, got {type(self.levels).__name__}"
            raise ValueError(msg)
        if not (2 <= len(self.levels) <= 256):
            msg = f"CodebookFormat requires between 2 and 256 levels, got {len(self.levels)}"
            raise ValueError(msg)
        normalized: list[float] = []
        for lvl in self.levels:
            if type(lvl) is int:
                f_val = float(lvl)
            elif type(lvl) is float:
                f_val = lvl
            else:
                msg = f"CodebookFormat levels must contain finite floats, got {type(lvl).__name__}"
                raise ValueError(msg)
            normalized.append(0.0 if f_val == 0.0 else f_val)
        object.__setattr__(self, "levels", tuple(normalized))
        f32_levels = np.asarray(self.levels, dtype=np.float32)
        if not np.all(np.isfinite(f32_levels)):
            msg = "CodebookFormat levels must all be finite in float32"
            raise ValueError(msg)
        if not np.all(np.diff(f32_levels) > 0):
            msg = "CodebookFormat levels must be strictly ascending in float32"
            raise ValueError(msg)
        if not (f32_levels[0] < 0.0 < f32_levels[-1]):
            msg = "CodebookFormat levels must span zero (levels[0] < 0.0 < levels[-1])"
            raise ValueError(msg)

    @property
    def bits(self) -> int:
        return math.ceil(math.log2(len(self.levels)))

    @property
    def native_dtype(self) -> str:
        return "uint4" if len(self.levels) <= 16 else "uint8"

    @property
    def is_floating(self) -> bool:
        return False

    @property
    def supports_zero_point(self) -> bool:
        return False

    @property
    def qmin(self) -> float:
        return self.levels[0]

    @property
    def qmax(self) -> float:
        return self.levels[-1]

    @property
    def outer_step_width(self) -> float:
        return self.levels[-1] - self.levels[-2]

    def _quantize_to_indices(
        self, x: Array, lvls: Array, rounding: str, key: Array | None
    ) -> Array:
        if rounding == "nearest" and len(self.levels) <= 16:
            return _nearest_small_codebook(x, self.levels)
        x_clamped = _hard_clip(x, lvls[0], lvls[-1])
        out_sharding = _explicit_iota_sharding(x, x.shape)

        def _take(idx: Array) -> Array:
            if out_sharding is not None and idx.shape == x.shape:
                return lvls.at[idx].get(out_sharding=out_sharding)
            return lvls[idx]

        # Search the small static table in registers. A batched searchsorted
        # scan materializes full-sized index buffers between iterations.
        last = len(self.levels) - 1
        lo_idx = jnp.zeros((), dtype=jnp.int32)
        for bit in reversed(range((last - 1).bit_length())):
            candidate = jnp.minimum(lo_idx + (1 << bit), last - 1)
            lo_idx = jnp.where(x_clamped >= _take(candidate), candidate, lo_idx)
        hi_idx = lo_idx + 1
        lo_val = _take(lo_idx)
        hi_val = _take(hi_idx)

        if rounding == "nearest":
            d_lo = x_clamped - lo_val
            d_hi = hi_val - x_clamped
            choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((hi_idx & 1) == 0))
            return jnp.where(choose_hi, hi_idx, lo_idx)
        if rounding == "floor":
            return jnp.where(x_clamped >= hi_val, hi_idx, lo_idx)
        assert key is not None
        u = _uniform_f32_01(key, x.shape, like=x)
        span = hi_val - lo_val
        p = jnp.where(
            jnp.isinf(span),
            (x_clamped * jnp.float32(0.5) - lo_val * jnp.float32(0.5))
            / (hi_val * jnp.float32(0.5) - lo_val * jnp.float32(0.5)),
            (x_clamped - lo_val) / span,
        )
        return jnp.where(u < p, hi_idx, lo_idx)

    def quantize_elements(
        self, x_scaled: Array, rounding: str, key: Array | None
    ) -> Array:
        _check_real_floating(x_scaled, name="x_scaled")
        _validate_rounding(rounding, key)
        x = x_scaled.astype(jnp.float32)
        lvls = jnp.asarray(self.levels, dtype=jnp.float32)
        idx = self._quantize_to_indices(x, lvls, rounding, key)
        out_sharding = _explicit_iota_sharding(x, x.shape)
        q = (
            lvls.at[idx].get(out_sharding=out_sharding)
            if out_sharding is not None
            else lvls[idx]
        )
        q = jnp.where(jnp.isnan(x), x, q)
        return _canonicalize_zero_f32(q)

    def _encode_scaled(self, x: Array, rounding: str, key: Array | None) -> Array:
        lvls = jnp.asarray(self.levels, dtype=jnp.float32)
        # NaNs encode to the nearest representation of zero under every policy,
        # including codebooks without an exact zero.
        if rounding == "nearest":
            x = jnp.where(jnp.isnan(x), jnp.float32(0.0), x)
        idx = self._quantize_to_indices(x, lvls, rounding, key)
        if rounding != "nearest":
            zero = self._quantize_to_indices(
                jnp.asarray(0.0, jnp.float32), lvls, "nearest", None
            )
            idx = jnp.where(jnp.isnan(x), zero, idx)
        return idx.astype(jnp.dtype(self.native_dtype))

    def encode(self, q_float32: Array) -> Array:
        return self._encode_scaled(q_float32.astype(jnp.float32), "nearest", None)

    def decode(self, codes: Array) -> Array:
        lvls = jnp.asarray(self.levels, dtype=jnp.float32)
        idx = codes.astype(jnp.int32)
        out_sharding = _explicit_iota_sharding(codes, codes.shape)
        if out_sharding is not None:
            return lvls.at[idx].get(out_sharding=out_sharding)
        return lvls[idx]

    def to_descriptor(self) -> dict[str, Any]:
        return {"kind": "codebook", "name": self.name, "levels": list(self.levels)}


# ---------------------------------------------------------------------------
# Bijective Format Registry
# ---------------------------------------------------------------------------


def _require_format_keys(d: dict[str, Any], expected: set[str], label: str) -> None:
    if set(d.keys()) != expected:
        msg = f"{label} descriptor must have exact keys {sorted(expected)}, got {sorted(d.keys())}"
        raise ValueError(msg)


def _int_from_descriptor(d: dict[str, Any]) -> IntFormat:
    _require_format_keys(d, {"kind", "bits", "signed", "narrow"}, "IntFormat")
    return IntFormat(bits=d["bits"], signed=d["signed"], narrow=d["narrow"])


def _float_from_descriptor(d: dict[str, Any]) -> FloatFormat:
    _require_format_keys(d, {"kind", "name"}, "FloatFormat")
    name = d["name"]
    if type(name) is not str or name not in _BUILTIN_FLOAT_FORMATS:
        msg = f"Unknown FloatFormat name {name!r}"
        raise ValueError(msg)
    return _BUILTIN_FLOAT_FORMATS[name]


def _codebook_from_descriptor(d: dict[str, Any]) -> CodebookFormat:
    _require_format_keys(d, {"kind", "name", "levels"}, "CodebookFormat")
    levels = d["levels"]
    if not isinstance(levels, (list, tuple)):
        msg = "CodebookFormat descriptor 'levels' must be a list or tuple"
        raise ValueError(msg)
    return CodebookFormat(name=d["name"], levels=tuple(levels))


_BUILTIN_INT_FORMATS: dict[str, IntFormat] = {}
for _bits in sorted(ALLOWED_INT_BITS):
    _signed_full = IntFormat(bits=_bits, signed=True, narrow=False)
    _signed_narrow = IntFormat(bits=_bits, signed=True, narrow=True)
    _unsigned = IntFormat(bits=_bits, signed=False, narrow=False)
    _BUILTIN_INT_FORMATS[_signed_full.name] = _signed_full
    _BUILTIN_INT_FORMATS[_signed_narrow.name] = _signed_narrow
    _BUILTIN_INT_FORMATS[_unsigned.name] = _unsigned

_BUILTIN_INT_BY_DTYPE_AND_BOUNDS: dict[tuple[str, float, float], IntFormat] = {
    (fmt.native_dtype, fmt.qmin, fmt.qmax): fmt for fmt in _BUILTIN_INT_FORMATS.values()
}

_BUILTIN_FLOAT_FORMATS: dict[str, FloatFormat] = {
    "fp8_e4m3fn": FloatFormat(
        name="fp8_e4m3fn", e=4, m=3, bias=7, has_inf=False, has_nan=True
    ),
    "fp8_e5m2": FloatFormat(
        name="fp8_e5m2", e=5, m=2, bias=15, has_inf=True, has_nan=True
    ),
    "fp4_e2m1fn": FloatFormat(
        name="fp4_e2m1fn", e=2, m=1, bias=1, has_inf=False, has_nan=False
    ),
}

_BUILTIN_CODEBOOK_FORMATS: dict[str, CodebookFormat] = {
    "nf4": CodebookFormat(name="nf4", levels=NF4_LEVELS),
}

_BUILTIN_KINDS: frozenset[str] = frozenset({"int", "float", "codebook"})

_KIND_FACTORIES: dict[str, Callable[[dict[str, Any]], Format]] = {
    "int": _int_from_descriptor,
    "float": _float_from_descriptor,
    "codebook": _codebook_from_descriptor,
}

_NAME_REGISTRY: dict[str, Format] = {
    **_BUILTIN_INT_FORMATS,
    "ternary": _BUILTIN_INT_FORMATS["int2_narrow"],
    **_BUILTIN_FLOAT_FORMATS,
    **_BUILTIN_CODEBOOK_FORMATS,
}

_BUILTIN_NAMES: frozenset[str] = frozenset(_NAME_REGISTRY.keys())

_CANONICAL_NATIVE_DTYPE_TO_FORMAT: dict[str, Format] = {
    "int2": _BUILTIN_INT_FORMATS["int2"],
    "uint2": _BUILTIN_INT_FORMATS["uint2"],
    "int4": _BUILTIN_INT_FORMATS["int4"],
    "uint4": _BUILTIN_INT_FORMATS["uint4"],
    "int8": _BUILTIN_INT_FORMATS["int8"],
    "uint8": _BUILTIN_INT_FORMATS["uint8"],
    "int16": _BUILTIN_INT_FORMATS["int16"],
    "uint16": _BUILTIN_INT_FORMATS["uint16"],
    "float8_e4m3fn": _BUILTIN_FLOAT_FORMATS["fp8_e4m3fn"],
    "float8_e5m2": _BUILTIN_FLOAT_FORMATS["fp8_e5m2"],
    "float4_e2m1fn": _BUILTIN_FLOAT_FORMATS["fp4_e2m1fn"],
}


def register(
    kind: str,
    factory: Callable[[dict[str, Any]], Format],
    *,
    aliases: Sequence[tuple[str, Format]] = (),
) -> None:
    """Register a custom Format kind and optional name aliases (trusted-caller API)."""
    if type(kind) is not str or not kind:
        msg = f"Format kind must be a non-empty str, got {kind!r}"
        raise ValueError(msg)
    if kind in _BUILTIN_KINDS:
        msg = f"Cannot overwrite built-in format kind {kind!r}"
        raise ValueError(msg)
    if not callable(factory):
        msg = "Format factory must be callable"
        raise ValueError(msg)
    validated_aliases: list[tuple[str, Format]] = []
    for alias, fmt in aliases:
        if type(alias) is not str or not alias:
            msg = f"Format alias must be a non-empty str, got {alias!r}"
            raise ValueError(msg)
        if alias in _BUILTIN_NAMES:
            msg = f"Cannot overwrite built-in format name {alias!r}"
            raise ValueError(msg)
        validated_aliases.append((alias, fmt))
    _KIND_FACTORIES[kind] = factory
    for alias, fmt in validated_aliases:
        _NAME_REGISTRY[alias] = fmt


def get(name: str) -> Format:
    """Look up a registered Format by canonical name or alias."""
    if type(name) is not str or name not in _NAME_REGISTRY:
        msg = f"Unknown format {name!r}"
        raise ValueError(msg)
    return _NAME_REGISTRY[name]


def from_native_dtype(
    native_dtype: str,
    *,
    qmin: float | None = None,
    qmax: float | None = None,
) -> Format:
    """Resolve an element Format from a canonical native_dtype and optional (qmin, qmax)."""
    if type(native_dtype) is not str:
        msg = f"native_dtype must be a str, got {native_dtype!r}"
        raise ValueError(msg)
    if (qmin is None) != (qmax is None):
        msg = "qmin and qmax must both be provided or both be None"
        raise ValueError(msg)
    if native_dtype == "float8_e8m0fnu":
        msg = "float8_e8m0fnu is a scale-only dtype and not an element Format"
        raise ValueError(msg)
    canonical = _CANONICAL_NATIVE_DTYPE_TO_FORMAT.get(native_dtype)
    if canonical is None:
        msg = f"Unknown native_dtype {native_dtype!r}"
        raise ValueError(msg)
    if qmin is None and qmax is None:
        return canonical

    assert qmin is not None and qmax is not None
    if (
        isinstance(qmin, bool)
        or isinstance(qmax, bool)
        or not (math.isfinite(qmin) and math.isfinite(qmax))
    ):
        msg = f"qmin and qmax must be finite real numbers, got ({qmin!r}, {qmax!r})"
        raise ValueError(msg)
    qmin_f = float(qmin)
    qmax_f = float(qmax)

    if canonical.is_floating:
        if (qmin_f, qmax_f) == (canonical.qmin, canonical.qmax):
            return canonical
        msg = (
            f"Bounds ({qmin_f}, {qmax_f}) do not match FloatFormat {canonical.name!r} "
            f"bounds ({canonical.qmin}, {canonical.qmax})"
        )
        raise ValueError(msg)

    matched_int = _BUILTIN_INT_BY_DTYPE_AND_BOUNDS.get((native_dtype, qmin_f, qmax_f))
    if matched_int is not None:
        return matched_int
    msg = f"No built-in IntFormat matches native_dtype={native_dtype!r} with bounds ({qmin_f}, {qmax_f})"
    raise ValueError(msg)


def from_descriptor(d: dict[str, Any]) -> Format:
    """Reconstruct a Format from its JSON-serializable descriptor (fail-closed)."""
    if not isinstance(d, dict):
        msg = f"Format descriptor must be a dict, got {type(d).__name__}"
        raise ValueError(msg)
    kind = d.get("kind")
    if type(kind) is not str or kind not in _KIND_FACTORIES:
        msg = f"Unknown format descriptor kind {kind!r}"
        raise ValueError(msg)
    return _KIND_FACTORIES[kind](d)


def list_formats() -> tuple[str, ...]:
    """Return sorted registered format names and aliases."""
    return tuple(sorted(_NAME_REGISTRY.keys()))


__all__ = [
    "ALLOWED_INT_BITS",
    "NF4_LEVELS",
    "CodebookFormat",
    "FloatFormat",
    "Format",
    "IntFormat",
    "compute_pad_last",
    "from_descriptor",
    "from_native_dtype",
    "get",
    "lanes_per_byte",
    "list_formats",
    "register",
]
