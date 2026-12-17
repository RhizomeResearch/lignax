"""Low-precision compute policy descriptors, built-in quantizers, PRNG splitting, and classifier."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from functools import cache
from typing import TYPE_CHECKING, Any, Literal, Protocol

import jax
import jax.export
import jax.numpy as jnp
import numpy as np

from lignax import formats, numerics, paths
from lignax.formats import Format
from lignax.qarray import QArray
from lignax.rounding import _grid_divide, _hard_clip
from lignax.spec import (
    Block,
    Block2D,
    BlockedViewSpec,
    Channel,
    Encoding,
    Fixed,
    Learned,
    QSpec,
    ScaleLevel,
    Tensor,
    _require_exact_keys,
    _require_pos_finite_float,
    _strict_json_dumps,
    _strict_json_loads,
    compute_blocked_view,
    normalize_float_dtype_name,
    validate_aux_data_object,
)

if TYPE_CHECKING:
    from jax import Array

BackendName = Literal["native", "emulated"]
QArrayBwdMode = Literal["error", "dequantize_hp"]
VmapAxesMode = Literal["coalesce", "independent"]
GemmRole = Literal["fprop", "grad_lhs", "grad_rhs"]
LoweringKind = Literal[
    "xla_fp8", "scaled_matmul", "high_precision", "emulated", "skipped", "unsupported"
]
ScaledMatmulFormat = Literal["mxfp8", "nvfp4", "mxfp4"]

_VALID_BACKENDS: frozenset[str] = frozenset({"native", "emulated"})
_VALID_QARRAY_BWD: frozenset[str] = frozenset({"error", "dequantize_hp"})
_VALID_VMAP_AXES: frozenset[str] = frozenset({"coalesce", "independent"})
_VALID_RHT_BLOCK_SIZES: frozenset[int] = frozenset({16, 32, 64, 128})
_FP8_FORMAT_NAMES: frozenset[str] = frozenset({"fp8_e4m3fn", "fp8_e5m2"})
_FP8_CONTRACTING_ALIGNMENT = 16
_F32_TINY = float(np.finfo(np.float32).tiny)
# Even the smallest micro-scale must leave the combined FP32 scale normal.
_NVFP4_SCALE_FLOOR = _F32_TINY / numerics._FP8_E4M3_SCALE_MIN
_FP4_FORMAT = formats.get("fp4_e2m1fn")
_OUTER_TENSOR_F32 = ScaleLevel(Tensor(), "float32", True)

_GEMM_IDS: dict[str, int] = {"fprop": 0, "grad_lhs": 1, "grad_rhs": 2}
_ROLE_IDS: dict[str, int] = {"lhs_sr": 0, "rhs_sr": 1, "rht": 2}


# ---------------------------------------------------------------------------
# Protocols and Descriptors
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HighPrecisionPass:
    """Sentinel marking an unquantized GEMM pass or an unquantized single operand slot."""

    @property
    def requires_key(self) -> bool:
        return False

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "high_precision"}


HIGH_PRECISION: HighPrecisionPass = HighPrecisionPass()


@dataclass(frozen=True)
class RHTConfig:
    """Local power-of-2 contracting-axis Sylvester Random Hadamard Transform descriptor."""

    block_size: int = 16

    def __post_init__(self) -> None:
        if (
            type(self.block_size) is not int
            or self.block_size not in _VALID_RHT_BLOCK_SIZES
        ):
            msg = (
                f"RHTConfig.block_size must be one of {sorted(_VALID_RHT_BLOCK_SIZES)}, "
                f"got {self.block_size!r}"
            )
            raise ValueError(msg)

    def to_dict(self) -> dict[str, Any]:
        return {"block_size": self.block_size}

    @classmethod
    def from_dict(cls, d: Any) -> RHTConfig:
        _require_exact_keys(d, {"block_size"}, "RHTConfig descriptor")
        return cls(block_size=d["block_size"])


class QuantizeContext(Protocol):
    """Execution-mode quantization and decode-barrier context passed to OperandQuantizers."""

    @property
    def is_native(self) -> bool: ...

    def quantize(
        self,
        x_scaled: Array,
        fmt: Format | str,
        *,
        rounding: str = "nearest",
        key: Array | None = None,
    ) -> Array: ...

    def decode(self, codes: Array, fmt: Format | str) -> Array: ...


class OperandQuantizer(Protocol):
    """Structural protocol for per-operand canonical (B_flat, Free, Contracting) quantizers."""

    @property
    def encoding(self) -> Encoding: ...

    @property
    def requires_key(self) -> bool: ...

    @property
    def contracting_multiple(self) -> int: ...

    def quantize_operand(
        self,
        x_canon: Array,
        *,
        key: Array | None,
        ctx: QuantizeContext,
    ) -> QArray: ...


@dataclass(frozen=True)
class ShardAxes:
    """Canonical 4-role manual ``shard_map`` axis descriptor corresponding to fprop ``(B, M, N, K)``."""

    batch: tuple[str, ...] = ()
    lhs_free: tuple[str, ...] = ()
    rhs_free: tuple[str, ...] = ()
    contract: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for field_name in ("batch", "lhs_free", "rhs_free", "contract"):
            axes = paths._validate_axis_tuple(
                getattr(self, field_name),
                prefix=f"ShardAxes.{field_name} must be",
                str_hint="a tuple of axis names",
            )
            for ax in axes:
                if ax == "":
                    msg = f"ShardAxes.{field_name} cannot contain empty axis names"
                    raise ValueError(msg)
                if ax in seen:
                    msg = (
                        f"ShardAxes axis {ax!r} appears more than once across "
                        "(batch, lhs_free, rhs_free, contract)"
                    )
                    raise ValueError(msg)
                seen.add(ax)

    @classmethod
    def data_parallel(cls, dp: tuple[str, ...]) -> ShardAxes:
        """Convenience constructor for data-parallel ``compute.linear`` (leading dims in ``lhs_free``)."""
        return cls(lhs_free=dp)

    @classmethod
    def column_parallel(
        cls, *, tp: tuple[str, ...], dp: tuple[str, ...] = ()
    ) -> ShardAxes:
        """Convenience constructor for column-parallel ``compute.linear`` (output features sharded on ``tp``)."""
        return cls(lhs_free=dp, rhs_free=tp)

    @classmethod
    def row_parallel(
        cls, *, tp: tuple[str, ...], dp: tuple[str, ...] = ()
    ) -> ShardAxes:
        """Convenience constructor for row-parallel ``compute.linear`` (contracting features sharded on ``tp``)."""
        return cls(lhs_free=dp, contract=tp)


# ---------------------------------------------------------------------------
# Built-in OperandQuantizers
# ---------------------------------------------------------------------------


def _axis_block_size(encoding: Encoding, axis: int) -> int:
    """Find a tile along one canonical (batch, free, contracting) axis."""
    gran = encoding.scales[0].granularity
    if isinstance(gran, Block):
        return gran.size if gran.axis == axis else 1
    if isinstance(gran, Block2D) and axis in gran.axes:
        return gran.sizes[gran.axes.index(axis)]
    return 1


def _operand_contract_multiple(
    op: HighPrecisionPass | OperandSpec | Encoding,
) -> int:
    if isinstance(op, HighPrecisionPass):
        return 1
    if isinstance(op, Encoding):
        return _axis_block_size(op, -1)
    return op.contracting_multiple


def _has_outer_scale(encoding: Encoding) -> bool:
    """Return True when encoding carries a tensor-wide outer scale (Tensor() or 2-level global_scale)."""
    if len(encoding.scales) == 2:
        return True
    gran = encoding.scales[0].granularity
    return isinstance(gran, Tensor) and gran.reduce_axes is None


def _is_nvfp4_block_granularity(gran: Any) -> bool:
    if isinstance(gran, Block):
        return gran.axis == -1 and gran.size == 16 and gran.reduce_axes == ()
    if isinstance(gran, Block2D):
        return set(gran.axes) == {-2, -1} and gran.sizes == (16, 16)
    return False


def _nvfp4_global_scale_and_view(
    x_canon: Array,
    encoding: Encoding,
    *,
    global_scale_headroom: float,
) -> tuple[BlockedViewSpec, Array, Array, Array]:
    """Return layout, global scale, unscaled blocks and block peaks in global units."""
    x_f32 = x_canon.astype(jnp.float32)
    inner_view = compute_blocked_view(encoding.scales[0].granularity, x_f32.shape)
    amax_b = numerics._reduce_blocked_absmax(x_f32, inner_view)
    amax_g = jnp.max(amax_b, keepdims=True)
    scale = numerics._peak_scale(amax_g, 6.0 * global_scale_headroom)
    s_global = jnp.where(
        amax_g == jnp.float32(0.0),
        jnp.float32(1.0),
        jnp.maximum(scale, jnp.float32(_NVFP4_SCALE_FLOOR)),
    )
    x_view = x_f32.reshape(inner_view.x_view_shape)
    # The normalized peaks feed E4M3 midpoint decisions in both quantizers.
    return inner_view, s_global, x_view, _grid_divide(amax_b, s_global)


def _quantize_positive_e4m3_scale(
    raw_scale: Array, ctx: QuantizeContext
) -> tuple[Array, Array]:
    """Clamp to ``[2^-9, 448.0]``, encode to E4M3 via ``ctx.quantize``, and barrier-decode via ``ctx.decode``."""
    clamped = _hard_clip(
        raw_scale.astype(jnp.float32),
        jnp.float32(numerics._FP8_E4M3_SCALE_MIN),
        jnp.float32(numerics._FP8_E4M3_SCALE_MAX),
    )
    s_code = ctx.quantize(clamped, "fp8_e4m3fn", rounding="nearest", key=None)
    s_f32 = ctx.decode(s_code, "fp8_e4m3fn")
    return s_code, s_f32


@dataclass(frozen=True)
class QSpecQuantizer:
    """Dynamic ``OperandQuantizer`` wrapping a Design 01 ``QSpec``."""

    spec: QSpec

    def __post_init__(self) -> None:
        if not isinstance(self.spec, QSpec):
            msg = f"QSpecQuantizer.spec must be a QSpec, got {type(self.spec).__name__}"
            raise ValueError(msg)
        if isinstance(self.spec.range, (Fixed, Learned)):
            msg = (
                f"QSpecQuantizer requires a dynamic RangeEstimator, "
                f"got {type(self.spec.range).__name__}"
            )
            raise ValueError(msg)

    @property
    def encoding(self) -> Encoding:
        return self.spec.encoding

    @property
    def requires_key(self) -> bool:
        return self.spec.rounding == "stochastic"

    @property
    def contracting_multiple(self) -> int:
        return _axis_block_size(self.spec.encoding, -1)

    def quantize_operand(
        self,
        x_canon: Array,
        *,
        key: Array | None,
        ctx: QuantizeContext,
    ) -> QArray:
        codes, s, zp, gs = numerics._quantize_raw(
            x_canon, self.spec, key=key, native_float_rtn=ctx.is_native
        )
        return QArray.from_parts(
            codes,
            s,
            self.spec.encoding,
            zero_point=zp,
            global_scale=gs,
            compute_dtype=normalize_float_dtype_name(x_canon.dtype),
            packed=False,
            pad_last=0,
        )

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "qspec", "spec": self.spec.to_dict()}


@dataclass(frozen=True)
class FourOverSixQuantizer:
    """Provisional adaptive Four-Over-Six NVFP4 quantizer (arXiv:2512.02010 §3.3)."""

    encoding: Encoding
    rounding: Literal["nearest", "stochastic"] = "nearest"

    def __post_init__(self) -> None:
        if not isinstance(self.encoding, Encoding):
            msg = f"FourOverSixQuantizer.encoding must be an Encoding, got {type(self.encoding).__name__}"
            raise ValueError(msg)
        if (
            self.encoding.format != _FP4_FORMAT
            or len(self.encoding.scales) != 2
            or not self.encoding.scales[0].symmetric
            or self.encoding.scales[0].scale_dtype != "float8_e4m3fn"
            or not _is_nvfp4_block_granularity(self.encoding.scales[0].granularity)
            or self.encoding.scales[1] != _OUTER_TENSOR_F32
        ):
            msg = (
                "FourOverSixQuantizer requires two-level symmetric fp4_e2m1fn NVFP4 "
                "encoding with Block(-1, 16) or Block2D((-2, -1), (16, 16)) float8_e4m3fn "
                "inner scales and Tensor() float32 outer scale"
            )
            raise ValueError(msg)
        if type(self.rounding) is not str or self.rounding not in {
            "nearest",
            "stochastic",
        }:
            msg = (
                f"FourOverSixQuantizer.rounding must be 'nearest' or 'stochastic', "
                f"got {self.rounding!r}"
            )
            raise ValueError(msg)

    @property
    def requires_key(self) -> bool:
        return self.rounding == "stochastic"

    @property
    def contracting_multiple(self) -> int:
        return 16

    def quantize_operand(
        self,
        x_canon: Array,
        *,
        key: Array | None,
        ctx: QuantizeContext,
    ) -> QArray:
        inner_view, s_global, x_view, ab = _nvfp4_global_scale_and_view(
            x_canon, self.encoding, global_scale_headroom=256.0
        )
        s6_code, s6_f32 = _quantize_positive_e4m3_scale(
            numerics._peak_scale(ab, 6.0), ctx
        )
        s4_code, s4_f32 = _quantize_positive_e4m3_scale(ab / jnp.float32(4.0), ctx)

        s6_view = s6_f32.reshape(inner_view.scale_view_shape)
        s4_view = s4_f32.reshape(inner_view.scale_view_shape)

        # Probe both candidates with deterministic RTN so stochastic draws never bias argmin.
        # Divide by the combined scale once. Two divisions can move exact
        # FP4 midpoints across the tie when XLA fuses the global division.
        g = s_global.reshape(())
        q6_code = ctx.quantize(_grid_divide(x_view, s6_view * g), "fp4_e2m1fn")
        q4_code = ctx.quantize(_grid_divide(x_view, s4_view * g), "fp4_e2m1fn")
        q6_f32 = ctx.decode(q6_code, "fp4_e2m1fn")
        q4_f32 = ctx.decode(q4_code, "fp4_e2m1fn")

        # Compare squared errors via (a - b) * (a + b - 2x), so equal
        # contributions cancel before rounding two separate sums. Shift
        # both operands by the same power of two to keep the cross terms
        # in FP32 range even at the smallest and largest tensor scales.
        a = s4_view * q4_f32
        b = s6_view * q6_f32
        scale = jnp.where(g > 1, jnp.float32(2.0**-64), jnp.float32(2.0**64))
        # Splitting the shifted global scale retains low-order terms when
        # the leading product cancels against twice the input.
        g_scaled = g * scale
        high = jax.lax.reduce_precision(g_scaled, 8, 11)
        low = g_scaled - high
        total = a + b
        delta = (a - b) * (total * high - x_view * (2 * scale) + total * low)
        use_four = (
            jnp.sum(delta, axis=inner_view.view_reduce_axes, keepdims=True).reshape(
                inner_view.scale_shape
            )
            < 0
        )
        s_best_code = jnp.where(use_four, s4_code, s6_code)
        if self.rounding == "nearest":
            use_four_view = use_four.reshape(inner_view.scale_view_shape)
            q_best_code = jnp.where(use_four_view, q4_code, q6_code).reshape(
                x_canon.shape
            )
        else:
            if key is None:
                msg = "FourOverSixQuantizer(rounding='stochastic') requires a non-None PRNG key"
                raise ValueError(msg)
            s_best_view = jnp.where(use_four, s4_f32, s6_f32).reshape(
                inner_view.scale_view_shape
            )
            q_best_code = ctx.quantize(
                _grid_divide(x_view, s_best_view * g),
                "fp4_e2m1fn",
                rounding="stochastic",
                key=key,
            ).reshape(x_canon.shape)

        return QArray.from_parts(
            q_best_code,
            s_best_code,
            self.encoding,
            zero_point=None,
            global_scale=s_global,
            compute_dtype=normalize_float_dtype_name(x_canon.dtype),
            packed=False,
            pad_last=0,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "four_over_six",
            "encoding": self.encoding.to_dict(),
            "rounding": self.rounding,
        }


# A valid block size divides a supported RHT group, so at most seven encodings exist.
@cache
def _ms_eden_encoding(block_size: int) -> Encoding:
    return Encoding(
        format=_FP4_FORMAT,
        scales=(
            ScaleLevel(Block(-1, block_size), "float8_e4m3fn", True),
            _OUTER_TENSOR_F32,
        ),
    )


@dataclass(frozen=True)
class MsEdenQuantizer:
    """Provisional Quartet II MS-EDEN NVFP4 quantizer (arXiv:2601.22813)."""

    block_size: int = 16
    rht_group_size: int = 128
    global_scale_headroom: float = 256.0
    eps: float = 1e-7

    def __post_init__(self) -> None:
        if type(self.block_size) is not int or self.block_size < 2:
            msg = f"MsEdenQuantizer.block_size must be an int >= 2, got {self.block_size!r}"
            raise ValueError(msg)
        if (
            type(self.rht_group_size) is not int
            or self.rht_group_size not in _VALID_RHT_BLOCK_SIZES
            or self.rht_group_size < self.block_size
            or self.rht_group_size % self.block_size != 0
        ):
            msg = (
                f"MsEdenQuantizer.rht_group_size must be in {sorted(_VALID_RHT_BLOCK_SIZES)} "
                f"and a multiple of block_size={self.block_size}, got {self.rht_group_size!r}"
            )
            raise ValueError(msg)
        headroom = _require_pos_finite_float(
            self.global_scale_headroom, "MsEdenQuantizer.global_scale_headroom"
        )
        if headroom > numerics._FP8_E4M3_SCALE_MAX:
            msg = (
                f"MsEdenQuantizer.global_scale_headroom must be <= {numerics._FP8_E4M3_SCALE_MAX}, "
                f"got {headroom!r}"
            )
            raise ValueError(msg)
        object.__setattr__(self, "global_scale_headroom", headroom)
        object.__setattr__(
            self, "eps", _require_pos_finite_float(self.eps, "MsEdenQuantizer.eps")
        )

    @property
    def encoding(self) -> Encoding:
        return _ms_eden_encoding(self.block_size)

    @property
    def requires_key(self) -> bool:
        return True

    @property
    def contracting_multiple(self) -> int:
        return self.rht_group_size

    def quantize_operand(
        self,
        x_canon: Array,
        *,
        key: Array | None,
        ctx: QuantizeContext,
    ) -> QArray:
        if key is None:
            msg = "MsEdenQuantizer requires a non-None PRNG key"
            raise ValueError(msg)
        b_flat, free_dim, k_flat = x_canon.shape
        if type(k_flat) is not int or k_flat % self.rht_group_size != 0:
            msg = (
                f"MsEdenQuantizer requires concrete contracting dim divisible by "
                f"rht_group_size={self.rht_group_size}, got {k_flat!r}"
            )
            raise ValueError(msg)
        enc = self.encoding
        inner_view, s_global, x_view, ab = _nvfp4_global_scale_and_view(
            x_canon, enc, global_scale_headroom=self.global_scale_headroom
        )
        _s_j_code, s_j_f32 = _quantize_positive_e4m3_scale(
            numerics._peak_scale(ab, 6.0), ctx
        )
        s_j_view = s_j_f32.reshape(inner_view.scale_view_shape)

        g = s_global.reshape(())
        q_codes = ctx.quantize(_grid_divide(x_view, s_j_view * g), "fp4_e2m1fn")
        q_f32 = ctx.decode(q_codes, "fp4_e2m1fn")
        z_hat_view = s_j_view * q_f32

        n_groups = k_flat // self.rht_group_size
        blocks_per_group = self.rht_group_size // self.block_size
        z_chunk = (x_view / g).reshape(
            (b_flat, free_dim, n_groups, self.rht_group_size)
        )
        z_hat_chunk = z_hat_view.reshape(
            (b_flat, free_dim, n_groups, self.rht_group_size)
        )

        # The common normalization cancels in the ratio. Scale the guard
        # instead, reusing block peaks for the rotation group's maximum.
        peaks = ab.reshape(b_flat, free_dim, n_groups, blocks_per_group)
        chunk_ab = jnp.max(peaks, axis=-1, keepdims=True)
        uu = jnp.sum(z_chunk * z_chunk, axis=-1, keepdims=True)
        uv = jnp.sum(z_chunk * z_hat_chunk, axis=-1, keepdims=True)
        valid = uv > jnp.float32(self.eps) * jnp.square(chunk_ab)
        gamma_group = jnp.where(valid, uu / jnp.where(valid, uv, 1.0), 1.0)
        gamma_block = jnp.broadcast_to(
            gamma_group, (b_flat, free_dim, n_groups, blocks_per_group)
        ).reshape(inner_view.scale_shape)

        # Decode-only SR E4M3 micro-scales (unclamped lower subnormal tail preserves unbiasedness).
        s_corr_code = ctx.quantize(
            s_j_f32 * gamma_block, "fp8_e4m3fn", rounding="stochastic", key=key
        )
        return QArray.from_parts(
            q_codes.reshape(x_canon.shape),
            s_corr_code,
            enc,
            zero_point=None,
            global_scale=s_global,
            compute_dtype=normalize_float_dtype_name(x_canon.dtype),
            packed=False,
            pad_last=0,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "ms_eden",
            "block_size": self.block_size,
            "rht_group_size": self.rht_group_size,
            "global_scale_headroom": self.global_scale_headroom,
            "eps": self.eps,
        }


OperandSpec = HighPrecisionPass | OperandQuantizer


def _validate_operand_spec(obj: Any, *, name: str) -> OperandSpec:
    if isinstance(obj, QSpec):
        return QSpecQuantizer(obj)
    if isinstance(obj, HighPrecisionPass):
        return HIGH_PRECISION
    validate_aux_data_object(obj, context=name)
    if not isinstance(getattr(obj, "encoding", None), Encoding):
        msg = f"{name} must be HIGH_PRECISION, QSpec, or OperandQuantizer with .encoding: Encoding"
        raise ValueError(msg)
    req_key = getattr(obj, "requires_key", None)
    if type(req_key) is not bool:
        msg = f"{name}.requires_key must be a bool, got {req_key!r}"
        raise ValueError(msg)
    c_mult = getattr(obj, "contracting_multiple", None)
    if type(c_mult) is not int or c_mult < 1:
        msg = f"{name}.contracting_multiple must be an int >= 1, got {c_mult!r}"
        raise ValueError(msg)
    if not callable(getattr(obj, "quantize_operand", None)):
        msg = f"{name} must define a callable quantize_operand(x_canon, *, key, ctx) method"
        raise ValueError(msg)
    return obj


def _operand_to_dict(op: OperandSpec) -> dict[str, Any]:
    if isinstance(op, HighPrecisionPass):
        return op.to_dict()
    if isinstance(op, (QSpecQuantizer, FourOverSixQuantizer, MsEdenQuantizer)):
        return op.to_dict()
    msg = (
        f"Cannot serialize custom OperandQuantizer {type(op).__name__!r} to JSON; "
        "only built-in quantizers (HIGH_PRECISION, QSpecQuantizer, FourOverSixQuantizer, "
        "MsEdenQuantizer) are JSON-serializable"
    )
    raise TypeError(msg)


def _operand_from_dict(d: Any) -> OperandSpec:
    if not isinstance(d, dict):
        msg = f"Operand descriptor must be a dict, got {type(d).__name__}"
        raise ValueError(msg)
    kind = d.get("kind")
    if kind == "high_precision":
        _require_exact_keys(d, {"kind"}, "high_precision operand descriptor")
        return HIGH_PRECISION
    if kind == "qspec":
        _require_exact_keys(d, {"kind", "spec"}, "qspec operand descriptor")
        return QSpecQuantizer(spec=QSpec.from_dict(d["spec"]))
    if kind == "four_over_six":
        _require_exact_keys(
            d, {"kind", "encoding", "rounding"}, "four_over_six operand descriptor"
        )
        return FourOverSixQuantizer(
            encoding=Encoding.from_dict(d["encoding"]), rounding=d["rounding"]
        )
    if kind == "ms_eden":
        _require_exact_keys(
            d,
            {"kind", "block_size", "rht_group_size", "global_scale_headroom", "eps"},
            "ms_eden operand descriptor",
        )
        return MsEdenQuantizer(
            block_size=d["block_size"],
            rht_group_size=d["rht_group_size"],
            global_scale_headroom=d["global_scale_headroom"],
            eps=d["eps"],
        )
    msg = f"Unknown compute operand descriptor kind {kind!r}"
    raise ValueError(msg)


# ---------------------------------------------------------------------------
# GemmSpec and Policy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GemmSpec:
    """Single-GEMM precision specification in canonical ``(Free, Contracting)`` coordinates."""

    lhs: Any
    rhs: Any
    rht: RHTConfig | None = None

    def __post_init__(self) -> None:
        lhs_norm = _validate_operand_spec(self.lhs, name="GemmSpec.lhs")
        rhs_norm = _validate_operand_spec(self.rhs, name="GemmSpec.rhs")
        object.__setattr__(self, "lhs", lhs_norm)
        object.__setattr__(self, "rhs", rhs_norm)
        if self.rht is not None and not isinstance(self.rht, RHTConfig):
            msg = (
                f"GemmSpec.rht must be RHTConfig or None, got {type(self.rht).__name__}"
            )
            raise ValueError(msg)
        if self.rht is not None and (
            isinstance(lhs_norm, HighPrecisionPass)
            or isinstance(rhs_norm, HighPrecisionPass)
        ):
            msg = "GemmSpec.rht cannot be set when lhs or rhs is HIGH_PRECISION"
            raise ValueError(msg)
        for side_name, op in (("lhs", lhs_norm), ("rhs", rhs_norm)):
            if isinstance(op, MsEdenQuantizer) and (
                self.rht is None or self.rht.block_size != op.rht_group_size
            ):
                msg = (
                    f"MsEdenQuantizer on GemmSpec.{side_name} requires "
                    f"rht=RHTConfig(block_size={op.rht_group_size}), got {self.rht!r}"
                )
                raise ValueError(msg)

    @property
    def requires_key(self) -> bool:
        return bool(
            self.lhs.requires_key or self.rhs.requires_key or self.rht is not None
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "gemm",
            "lhs": _operand_to_dict(self.lhs),
            "rhs": _operand_to_dict(self.rhs),
            "rht": None if self.rht is None else self.rht.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: Any) -> GemmSpec:
        _require_exact_keys(d, {"kind", "lhs", "rhs", "rht"}, "GemmSpec descriptor")
        if d["kind"] != "gemm":
            msg = f"Expected GemmSpec kind='gemm', got {d['kind']!r}"
            raise ValueError(msg)
        rht_raw = d["rht"]
        rht = None if rht_raw is None else RHTConfig.from_dict(rht_raw)
        return cls(
            lhs=_operand_from_dict(d["lhs"]),
            rhs=_operand_from_dict(d["rhs"]),
            rht=rht,
        )


PassSpec = HighPrecisionPass | GemmSpec


def _pass_from_dict(d: Any) -> PassSpec:
    if not isinstance(d, dict):
        msg = f"Pass descriptor must be a dict, got {type(d).__name__}"
        raise ValueError(msg)
    kind = d.get("kind")
    if kind == "high_precision":
        _require_exact_keys(d, {"kind"}, "high_precision pass descriptor")
        return HIGH_PRECISION
    if kind == "gemm":
        return GemmSpec.from_dict(d)
    msg = f"Unknown pass descriptor kind {kind!r}"
    raise ValueError(msg)


@dataclass(frozen=True)
class Policy:
    """Hardware-agnostic, JSON-serializable 3-GEMM low-precision compute policy.

    Set ``backward_from_forward=True`` to transpose the decoded forward
    operands before applying backward transforms and quantizers. Requires
    deterministic forward casts. Full HIGH_PRECISION passes use originals.
    """

    fprop: PassSpec
    grad_lhs: PassSpec
    grad_rhs: PassSpec
    pad_contracting: bool = field(default=True, kw_only=True)
    qarray_bwd: QArrayBwdMode = field(default="error", kw_only=True)
    backward_from_forward: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        for field_name in ("fprop", "grad_lhs", "grad_rhs"):
            val = getattr(self, field_name)
            if isinstance(val, HighPrecisionPass):
                object.__setattr__(self, field_name, HIGH_PRECISION)
            elif not isinstance(val, GemmSpec):
                msg = (
                    f"Policy.{field_name} must be HIGH_PRECISION or GemmSpec, "
                    f"got {type(val).__name__}"
                )
                raise ValueError(msg)
        if type(self.pad_contracting) is not bool:
            msg = f"Policy.pad_contracting must be a bool, got {self.pad_contracting!r}"
            raise ValueError(msg)
        if type(self.backward_from_forward) is not bool:
            msg = "Policy.backward_from_forward must be a bool"
            raise ValueError(msg)
        if self.backward_from_forward and self.fprop.requires_key:
            msg = "Policy.backward_from_forward requires deterministic forward casts without RHT"
            raise ValueError(msg)
        if type(self.qarray_bwd) is not str or self.qarray_bwd not in _VALID_QARRAY_BWD:
            msg = (
                f"Policy.qarray_bwd must be one of {sorted(_VALID_QARRAY_BWD)}, "
                f"got {self.qarray_bwd!r}"
            )
            raise ValueError(msg)

    @property
    def requires_key(self) -> bool:
        return bool(
            self.fprop.requires_key
            or self.grad_lhs.requires_key
            or self.grad_rhs.requires_key
        )

    def with_high_precision(
        self,
        *,
        fprop: bool = False,
        grad_lhs: bool = False,
        grad_rhs: bool = False,
    ) -> Policy:
        """Return a copy of this policy with selected GEMM pass(es) replaced by ``HIGH_PRECISION``."""
        for name, flag in (
            ("fprop", fprop),
            ("grad_lhs", grad_lhs),
            ("grad_rhs", grad_rhs),
        ):
            if type(flag) is not bool:
                msg = f"Policy.with_high_precision({name}=...) requires a bool, got {flag!r}"
                raise ValueError(msg)
        return replace(
            self,
            fprop=HIGH_PRECISION if fprop else self.fprop,
            grad_lhs=HIGH_PRECISION if grad_lhs else self.grad_lhs,
            grad_rhs=HIGH_PRECISION if grad_rhs else self.grad_rhs,
        )

    def to_dict(self) -> dict[str, Any]:
        # Preserve fingerprints of explicit independent-cast policies.
        data = {
            "schema_version": 2 if self.backward_from_forward else 1,
            "fprop": self.fprop.to_dict(),
            "grad_lhs": self.grad_lhs.to_dict(),
            "grad_rhs": self.grad_rhs.to_dict(),
            "pad_contracting": self.pad_contracting,
            "qarray_bwd": self.qarray_bwd,
        }
        if self.backward_from_forward:
            data["backward_from_forward"] = True
        return data

    @classmethod
    def from_dict(cls, d: Any) -> Policy:
        fields = {
            "schema_version",
            "fprop",
            "grad_lhs",
            "grad_rhs",
            "pad_contracting",
            "qarray_bwd",
        }
        if isinstance(d, dict) and d.get("schema_version") == 2:
            fields.add("backward_from_forward")
        _require_exact_keys(d, fields, "Policy descriptor")
        sv = d["schema_version"]
        if type(sv) is not int or sv not in (1, 2):
            msg = f"Unsupported Policy schema_version {sv!r}, expected 1 or 2"
            raise ValueError(msg)
        return cls(
            fprop=_pass_from_dict(d["fprop"]),
            grad_lhs=_pass_from_dict(d["grad_lhs"]),
            grad_rhs=_pass_from_dict(d["grad_rhs"]),
            pad_contracting=d["pad_contracting"],
            qarray_bwd=d["qarray_bwd"],
            backward_from_forward=d.get("backward_from_forward", False),
        )

    def to_json(self) -> str:
        return _strict_json_dumps(self.to_dict())

    @classmethod
    def from_json(cls, payload: str) -> Policy:
        return cls.from_dict(_strict_json_loads(payload))

    def fingerprint(self) -> str:
        digest = hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()
        return f"sha256:{digest}"


# ---------------------------------------------------------------------------
# 9-Way PRNG Splitting
# ---------------------------------------------------------------------------


def _fold_shard_axes(subkey: Array, axes: tuple[str, ...]) -> Array:
    k = subkey
    for ax in axes:
        k = jax.random.fold_in(k, jax.lax.axis_index(ax))
    return k


def _shard_axes_for_role(
    gemm: GemmRole, role: Literal["lhs_sr", "rhs_sr", "rht"], shard_axes: ShardAxes
) -> tuple[str, ...]:
    if role == "rht":
        return shard_axes.batch
    if gemm == "fprop":
        if role == "lhs_sr":
            return (*shard_axes.batch, *shard_axes.lhs_free, *shard_axes.contract)
        return (*shard_axes.batch, *shard_axes.rhs_free, *shard_axes.contract)
    if gemm == "grad_lhs":
        if role == "lhs_sr":
            return (*shard_axes.batch, *shard_axes.lhs_free, *shard_axes.rhs_free)
        return (*shard_axes.batch, *shard_axes.rhs_free, *shard_axes.contract)
    # grad_rhs
    if role == "lhs_sr":
        return (*shard_axes.batch, *shard_axes.lhs_free, *shard_axes.rhs_free)
    return (*shard_axes.batch, *shard_axes.lhs_free, *shard_axes.contract)


def _derive_role_key(
    key: Array | None,
    gemm: GemmRole,
    role: Literal["lhs_sr", "rhs_sr", "rht"],
    shard_axes: ShardAxes | None,
) -> Array:
    if key is None:
        msg = (
            f"Pass {gemm!r} requires a PRNG key (role={role!r}), got key=None; "
            "pass a JAX PRNG key to the compute op"
        )
        raise ValueError(msg)
    subkey = jax.random.fold_in(
        jax.random.fold_in(key, jnp.uint32(_GEMM_IDS[gemm])),
        jnp.uint32(_ROLE_IDS[role]),
    )
    if shard_axes is None:
        return subkey
    return _fold_shard_axes(subkey, _shard_axes_for_role(gemm, role, shard_axes))


# ---------------------------------------------------------------------------
# Static GEMM Compatibility Classifier & Canonical Dimension Math
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GemmClassification:
    """Static backend lowering classification for one canonical GEMM pass."""

    lowering: LoweringKind
    hw_contract_align: int
    scaled_matmul_format: ScaledMatmulFormat | None = None
    reason: str | None = None


def _is_xla_fp8_operand(enc: Encoding) -> bool:
    if enc.format.name not in _FP8_FORMAT_NAMES or len(enc.scales) != 1:
        return False
    lvl = enc.scales[0]
    if not lvl.symmetric or lvl.scale_dtype != "float32":
        return False
    gran = lvl.granularity
    if not isinstance(gran, (Tensor, Channel)):
        return False
    if gran.reduce_axes is None:
        return True
    ra = set(gran.reduce_axes)
    return ra <= {-3, -2, -1} and -1 in ra


def _is_mxfp8_operand(enc: Encoding) -> bool:
    if enc.format.name not in _FP8_FORMAT_NAMES or len(enc.scales) != 1:
        return False
    lvl = enc.scales[0]
    return (
        lvl.symmetric
        and lvl.scale_dtype == "float8_e8m0fnu"
        and lvl.granularity == Block(-1, 32, reduce_axes=())
    )


def _is_nvfp4_operand(enc: Encoding) -> bool:
    if enc.format != _FP4_FORMAT or len(enc.scales) != 2:
        return False
    inner, outer = enc.scales
    return (
        inner.symmetric
        and inner.scale_dtype == "float8_e4m3fn"
        and _is_nvfp4_block_granularity(inner.granularity)
        and outer == _OUTER_TENSOR_F32
    )


def _is_mxfp4_operand(enc: Encoding) -> bool:
    if enc.format != _FP4_FORMAT or len(enc.scales) != 1:
        return False
    lvl = enc.scales[0]
    return (
        lvl.symmetric
        and lvl.scale_dtype == "float8_e8m0fnu"
        and lvl.granularity == Block(-1, 32, reduce_axes=())
    )


def _extract_encoding_and_rounding(
    op: OperandQuantizer | Encoding,
) -> tuple[Encoding, str]:
    if isinstance(op, QSpecQuantizer):
        return op.encoding, op.spec.rounding
    if isinstance(op, Encoding):
        return op, "nearest"
    return op.encoding, "nearest"


def classify_gemm_operands(
    lhs: HighPrecisionPass | OperandQuantizer | Encoding,
    rhs: HighPrecisionPass | OperandQuantizer | Encoding,
    backend: str,
) -> GemmClassification:
    """Statically classify a canonical GEMM operand pair for ``backend='native' | 'emulated'``."""
    if type(backend) is not str or backend not in _VALID_BACKENDS:
        msg = f"Invalid backend {backend!r}; expected one of {sorted(_VALID_BACKENDS)}"
        raise ValueError(msg)
    lhs_hp = isinstance(lhs, HighPrecisionPass)
    rhs_hp = isinstance(rhs, HighPrecisionPass)
    if lhs_hp and rhs_hp:
        return GemmClassification("high_precision", 1)
    if backend == "emulated":
        return GemmClassification("emulated", 1)
    if lhs_hp or rhs_hp:
        return GemmClassification(
            "unsupported",
            1,
            reason=(
                "mixed HIGH_PRECISION and quantized operands are not natively supported "
                "on backend='native' (use backend='emulated')"
            ),
        )

    enc_l, rnd_l = _extract_encoding_and_rounding(lhs)
    enc_r, rnd_r = _extract_encoding_and_rounding(rhs)
    if rnd_l == "floor" or rnd_r == "floor":
        return GemmClassification(
            "unsupported",
            1,
            reason="rounding='floor' is not supported on backend='native' (use backend='emulated')",
        )

    both_e5m2 = enc_l.format.name == "fp8_e5m2" and enc_r.format.name == "fp8_e5m2"
    if _is_xla_fp8_operand(enc_l) and _is_xla_fp8_operand(enc_r):
        if both_e5m2:
            return GemmClassification(
                "unsupported",
                1,
                reason="fp8_e5m2 x fp8_e5m2 GEMMs are not supported on native FP8 Tensor Cores",
            )
        return GemmClassification("xla_fp8", _FP8_CONTRACTING_ALIGNMENT)

    if _is_mxfp8_operand(enc_l) and _is_mxfp8_operand(enc_r):
        if both_e5m2:
            return GemmClassification(
                "unsupported",
                1,
                reason="fp8_e5m2 x fp8_e5m2 MXFP8 GEMMs are not supported on native Tensor Cores",
            )
        return GemmClassification("scaled_matmul", 32, scaled_matmul_format="mxfp8")

    if _is_nvfp4_operand(enc_l) and _is_nvfp4_operand(enc_r):
        return GemmClassification("scaled_matmul", 32, scaled_matmul_format="nvfp4")

    if _is_mxfp4_operand(enc_l) and _is_mxfp4_operand(enc_r):
        return GemmClassification("scaled_matmul", 32, scaled_matmul_format="mxfp4")

    return GemmClassification(
        "unsupported",
        1,
        reason=(
            f"operand pair ({enc_l.format.name} with {enc_l.scales[0]}, "
            f"{enc_r.format.name} with {enc_r.scales[0]}) has no native hardware lowering "
            "(use backend='emulated')"
        ),
    )


@dataclass(frozen=True)
class _NormalizedDotDims:
    lhs_batch: tuple[int, ...]
    rhs_batch: tuple[int, ...]
    lhs_free: tuple[int, ...]
    rhs_free: tuple[int, ...]
    lhs_contract: tuple[int, ...]
    rhs_contract: tuple[int, ...]
    batch_shape: tuple[Any, ...]
    lhs_free_shape: tuple[Any, ...]
    rhs_free_shape: tuple[Any, ...]
    contract_shape: tuple[Any, ...]
    b_flat: Any
    m_flat: Any
    n_flat: Any
    k_flat: Any
    out_shape: tuple[Any, ...]


def _prod_dims(dims: tuple[Any, ...]) -> Any:
    acc: Any = 1
    for d in dims:
        acc = acc * d
    return acc


def _is_valid_dim(d: Any) -> bool:
    return (type(d) is int and d >= 0) or bool(jax.export.is_symbolic_dim(d))


def _normalize_axis_seq(axes: Any, ndim: int, *, name: str) -> tuple[int, ...]:
    if not isinstance(axes, (tuple, list)):
        msg = f"{name} must be a sequence of ints, got {type(axes).__name__}"
        raise TypeError(msg)
    out: list[int] = []
    seen: set[int] = set()
    for ax in axes:
        if type(ax) is not int:
            msg = f"{name} entries must be exact int, got {ax!r}"
            raise TypeError(msg)
        norm = ax + ndim if ax < 0 else ax
        if norm < 0 or norm >= ndim:
            msg = f"{name} axis {ax} is out of bounds for rank {ndim}"
            raise ValueError(msg)
        if norm in seen:
            msg = f"{name} contains duplicate axis {ax}"
            raise ValueError(msg)
        seen.add(norm)
        out.append(norm)
    return tuple(out)


def _normalize_dot_dims(
    lhs_shape: tuple[Any, ...],
    rhs_shape: tuple[Any, ...],
    dimension_numbers: Any,
) -> _NormalizedDotDims:
    if (
        not isinstance(dimension_numbers, (tuple, list))
        or len(dimension_numbers) != 2
        or not isinstance(dimension_numbers[0], (tuple, list))
        or len(dimension_numbers[0]) != 2
        or not isinstance(dimension_numbers[1], (tuple, list))
        or len(dimension_numbers[1]) != 2
    ):
        msg = (
            "dimension_numbers must have structure "
            "((lhs_contract, rhs_contract), (lhs_batch, rhs_batch))"
        )
        raise ValueError(msg)
    (raw_lc, raw_rc), (raw_lb, raw_rb) = dimension_numbers
    lhs_ndim = len(lhs_shape)
    rhs_ndim = len(rhs_shape)
    lhs_contract = _normalize_axis_seq(raw_lc, lhs_ndim, name="lhs_contract")
    rhs_contract = _normalize_axis_seq(raw_rc, rhs_ndim, name="rhs_contract")
    lhs_batch = _normalize_axis_seq(raw_lb, lhs_ndim, name="lhs_batch")
    rhs_batch = _normalize_axis_seq(raw_rb, rhs_ndim, name="rhs_batch")

    if len(lhs_contract) != len(rhs_contract):
        msg = f"Contracting axis counts must match: lhs={lhs_contract}, rhs={rhs_contract}"
        raise ValueError(msg)
    if len(lhs_batch) != len(rhs_batch):
        msg = f"Batch axis counts must match: lhs={lhs_batch}, rhs={rhs_batch}"
        raise ValueError(msg)
    if set(lhs_contract) & set(lhs_batch):
        msg = f"lhs contracting axes {lhs_contract} overlap batch axes {lhs_batch}"
        raise ValueError(msg)
    if set(rhs_contract) & set(rhs_batch):
        msg = f"rhs contracting axes {rhs_contract} overlap batch axes {rhs_batch}"
        raise ValueError(msg)

    batch_shape: list[Any] = []
    for lb, rb in zip(lhs_batch, rhs_batch, strict=True):
        if lhs_shape[lb] != rhs_shape[rb]:
            msg = (
                f"Batch dimension mismatch at lhs axis {lb} ({lhs_shape[lb]}) "
                f"vs rhs axis {rb} ({rhs_shape[rb]})"
            )
            raise ValueError(msg)
        batch_shape.append(lhs_shape[lb])

    contract_shape: list[Any] = []
    for lc, rc in zip(lhs_contract, rhs_contract, strict=True):
        if lhs_shape[lc] != rhs_shape[rc]:
            msg = (
                f"Contracting dimension mismatch at lhs axis {lc} ({lhs_shape[lc]}) "
                f"vs rhs axis {rc} ({rhs_shape[rc]})"
            )
            raise ValueError(msg)
        contract_shape.append(lhs_shape[lc])

    lhs_used = set(lhs_batch) | set(lhs_contract)
    rhs_used = set(rhs_batch) | set(rhs_contract)
    lhs_free = tuple(i for i in range(lhs_ndim) if i not in lhs_used)
    rhs_free = tuple(i for i in range(rhs_ndim) if i not in rhs_used)
    lhs_free_shape = tuple(lhs_shape[i] for i in lhs_free)
    rhs_free_shape = tuple(rhs_shape[i] for i in rhs_free)
    b_shape_t = tuple(batch_shape)
    c_shape_t = tuple(contract_shape)

    return _NormalizedDotDims(
        lhs_batch=lhs_batch,
        rhs_batch=rhs_batch,
        lhs_free=lhs_free,
        rhs_free=rhs_free,
        lhs_contract=lhs_contract,
        rhs_contract=rhs_contract,
        batch_shape=b_shape_t,
        lhs_free_shape=lhs_free_shape,
        rhs_free_shape=rhs_free_shape,
        contract_shape=c_shape_t,
        b_flat=_prod_dims(b_shape_t),
        m_flat=_prod_dims(lhs_free_shape),
        n_flat=_prod_dims(rhs_free_shape),
        k_flat=_prod_dims(c_shape_t),
        out_shape=(*b_shape_t, *lhs_free_shape, *rhs_free_shape),
    )


def _canonicalize_qarray_encoding(
    encoding: Encoding,
    ndim: int,
    batch_axes: tuple[int, ...],
    free_axes: tuple[int, ...],
    contract_axes: tuple[int, ...],
) -> tuple[Encoding | None, str | None]:
    """Map a frozen QArray's original-axis Encoding into canonical ``(B_flat, Free, Contracting)``."""
    inner = encoding.scales[0]
    gran = inner.granularity
    outer_scales = encoding.scales[1:]

    if isinstance(gran, Tensor) and gran.reduce_axes is None:
        return encoding, None

    if isinstance(gran, (Tensor, Channel)):
        assert gran.reduce_axes is not None
        reduced = set()
        for ax in gran.reduce_axes:
            pos = ndim + ax
            if pos < 0:
                return (
                    None,
                    f"QArray granularity axis {ax} out of range for ndim={ndim}",
                )
            reduced.add(pos)
        if not set(contract_axes).issubset(reduced):
            return (
                None,
                "frozen QArray Tensor/Channel scale does not reduce all contracting axes",
            )
        batch_all_red = bool(batch_axes) and set(batch_axes).issubset(reduced)
        batch_none_red = not (set(batch_axes) & reduced)
        free_all_red = bool(free_axes) and set(free_axes).issubset(reduced)
        free_none_red = not (set(free_axes) & reduced)
        if not (batch_all_red or batch_none_red) or not (free_all_red or free_none_red):
            return (
                None,
                (
                    "frozen QArray partial reduction across flattened batch/free axes is not "
                    "supported on native backend"
                ),
            )
        canon_red: list[int] = []
        if batch_all_red or not batch_axes:
            canon_red.append(-3)
        if free_all_red or not free_axes:
            canon_red.append(-2)
        canon_red.append(-1)
        if canon_red == [-3, -2, -1]:
            canon_gran: Tensor | Channel | Block | Block2D = Tensor(reduce_axes=None)
        elif isinstance(gran, Tensor):
            canon_gran = Tensor(reduce_axes=tuple(canon_red))
        else:
            canon_gran = Channel(reduce_axes=tuple(canon_red))
        canon_enc = Encoding(
            format=encoding.format,
            scales=(
                ScaleLevel(canon_gran, inner.scale_dtype, inner.symmetric),
                *outer_scales,
            ),
        )
        return canon_enc, None

    if isinstance(gran, Block):
        b_pos = ndim + gran.axis
        if b_pos < 0:
            return None, f"QArray Block axis {gran.axis} out of range for ndim={ndim}"
        if gran.reduce_axes:
            return (
                None,
                (
                    f"frozen QArray Block with extra reduce_axes={gran.reduce_axes} is not "
                    "supported on native backend"
                ),
            )
        if not contract_axes or b_pos != contract_axes[-1]:
            return (
                None,
                "frozen QArray Block axis does not align with the innermost contracting axis",
            )
        canon_enc = Encoding(
            format=encoding.format,
            scales=(
                ScaleLevel(
                    Block(-1, gran.size, reduce_axes=()),
                    inner.scale_dtype,
                    inner.symmetric,
                ),
                *outer_scales,
            ),
        )
        return canon_enc, None

    # Block2D
    p0 = ndim + gran.axes[0]
    p1 = ndim + gran.axes[1]
    if p0 < 0 or p1 < 0:
        return None, f"QArray Block2D axes {gran.axes} out of range for ndim={ndim}"
    if not free_axes or not contract_axes:
        return (
            None,
            "frozen QArray Block2D requires at least one free axis and one contracting axis",
        )
    if {p0, p1} != {free_axes[-1], contract_axes[-1]}:
        return (
            None,
            "frozen QArray Block2D axes do not span the canonical (Free, Contracting) axes",
        )
    free_blk = gran.sizes[0] if p0 == free_axes[-1] else gran.sizes[1]
    contract_blk = gran.sizes[1] if p0 == free_axes[-1] else gran.sizes[0]
    canon_enc = Encoding(
        format=encoding.format,
        scales=(
            ScaleLevel(
                Block2D((-2, -1), (free_blk, contract_blk)),
                inner.scale_dtype,
                inner.symmetric,
            ),
            *outer_scales,
        ),
    )
    return canon_enc, None


def _is_transposition_invariant_canonical(
    canon_encoding: Encoding,
    *,
    num_free_axes: int,
    num_contract_axes: int,
) -> bool:
    """Return True iff canonical QArray encoding can transpose across (Free, Contracting) losslessly."""
    gran = canon_encoding.scales[0].granularity
    if isinstance(gran, Tensor) and gran.reduce_axes is None:
        return True
    if isinstance(gran, Block2D):
        return (
            set(gran.axes) == {-2, -1}
            and gran.sizes[0] == gran.sizes[1]
            and num_free_axes == 1
            and num_contract_axes == 1
        )
    return False
