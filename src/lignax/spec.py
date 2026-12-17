"""Declarative granularities, Encoding, EncodingLayout, storage_bits, and QSpec."""

from __future__ import annotations

import enum
import json
import math
import types
from dataclasses import dataclass, fields, is_dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

import jax
import jax.export
import jax.numpy as jnp
import numpy as np

from lignax import formats
from lignax.formats import (
    Format,
    IntFormat,
    compute_pad_last,
    lanes_per_byte,
)
from lignax.rounding import (
    VALID_ROUNDING_MODES,
    GradientEstimator,
    _is_real_float_dtype,
    ste_clipped,
    ste_identity,
)

if TYPE_CHECKING:
    from jax import Array
    from jax.typing import DTypeLike

VALID_SCALE_DTYPES: frozenset[str] = frozenset(
    {"float32", "float8_e8m0fnu", "float8_e4m3fn"}
)


def normalize_float_dtype_name(dtype: DTypeLike) -> str:
    """Validate a real floating compute dtype and return its canonical string name."""
    if dtype is None:
        msg = "Expected a real floating dtype, got None"
        raise ValueError(msg)
    try:
        dt = jnp.dtype(dtype)
    except (TypeError, ValueError) as exc:
        msg = f"Invalid floating dtype {dtype!r}"
        raise ValueError(msg) from exc
    if not _is_real_float_dtype(dt):
        msg = f"Expected a real floating dtype, got {dt.name!r}"
        raise ValueError(msg)
    return dt.name


def validate_aux_data_object(obj: Any, *, context: str = "aux_data") -> None:
    """Validate Section 2.1 exact-type plain-primitive PyTree aux_data allowlist."""
    cls = type(obj)
    if obj is None:
        return
    if isinstance(obj, enum.Enum):
        msg = f"{context}: Enum subclass {cls.__name__!r} is not allowed in aux_data"
        raise ValueError(msg)
    if cls in (bool, int, str):
        return
    if cls is float:
        if not math.isfinite(obj):
            msg = f"{context}: non-finite float {obj!r} is not allowed in aux_data"
            raise ValueError(msg)
        return
    if isinstance(obj, np.dtype):
        return
    if cls is tuple:
        for i, item in enumerate(obj):
            validate_aux_data_object(item, context=f"{context}[{i}]")
        return
    if cls is frozenset:
        for item in obj:
            validate_aux_data_object(item, context=f"{context}{{{item!r}}}")
        return
    if cls is types.FunctionType:
        if (
            obj.__name__ == "<lambda>"
            or "<locals>" in obj.__qualname__
            or obj.__closure__ is not None
        ):
            msg = f"{context}: lambdas and closures are not allowed in aux_data"
            raise ValueError(msg)
        return
    if is_dataclass(obj) and not isinstance(obj, type):
        params = getattr(cls, "__dataclass_params__", None)
        if params is None or not params.frozen or not params.eq:
            msg = f"{context}: dataclass {cls.__name__!r} must be frozen with eq=True for aux_data"
            raise ValueError(msg)
        field_names = {f.name for f in fields(obj)}
        for f in fields(obj):
            validate_aux_data_object(
                getattr(obj, f.name), context=f"{context}.{f.name}"
            )
        if hasattr(obj, "__dict__"):
            for k, v in vars(obj).items():
                if k not in field_names:
                    validate_aux_data_object(v, context=f"{context}.{k}")
        return
    msg = f"{context}: unsupported aux_data type {cls.__name__!r}"
    raise ValueError(msg)


def _require_exact_keys(d: Any, expected: set[str], label: str) -> dict[str, Any]:
    if not isinstance(d, dict) or set(d.keys()) != expected:
        got = sorted(d.keys()) if isinstance(d, dict) else type(d).__name__
        msg = f"Invalid {label} keys: expected {sorted(expected)}, got {got}"
        raise ValueError(msg)
    return d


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


def _require_pos_finite_float(val: Any, name: str) -> float:
    limits = np.finfo(np.float32)
    if type(val) not in (int, float) or not float(limits.tiny) <= val <= float(
        limits.max
    ):
        msg = f"{name} must be a positive finite float in the normal float32 range, got {val!r}"
        raise ValueError(msg)
    return float(val)


def _validate_neg_axes(axes: Any, *, allow_empty: bool, name: str) -> None:
    if type(axes) is not tuple:
        msg = f"{name} must be a tuple of negative ints, got {type(axes).__name__}"
        raise ValueError(msg)
    if not allow_empty and len(axes) == 0:
        msg = f"{name} must be non-empty"
        raise ValueError(msg)
    seen: set[int] = set()
    for ax in axes:
        if type(ax) is not int:
            msg = f"{name} entries must be exact int, got {type(ax).__name__}"
            raise ValueError(msg)
        if ax >= 0:
            msg = f"{name} entries must be negative-from-right (< 0), got {ax}"
            raise ValueError(msg)
        if ax in seen:
            msg = f"{name} contains duplicate axis {ax}"
            raise ValueError(msg)
        seen.add(ax)


@dataclass(frozen=True)
class Tensor:
    """Per-tensor granularity (reduces all axes when reduce_axes is None)."""

    reduce_axes: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.reduce_axes is not None:
            _validate_neg_axes(
                self.reduce_axes, allow_empty=False, name="Tensor.reduce_axes"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "tensor",
            "reduce_axes": list(self.reduce_axes)
            if self.reduce_axes is not None
            else None,
        }


@dataclass(frozen=True)
class Channel:
    """Per-channel granularity reducing specified negative-from-right axes."""

    reduce_axes: tuple[int, ...]

    def __post_init__(self) -> None:
        _validate_neg_axes(
            self.reduce_axes, allow_empty=False, name="Channel.reduce_axes"
        )

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "channel", "reduce_axes": list(self.reduce_axes)}


def per_channel_linear() -> Channel:
    """Linear weight per-output-channel granularity: reduces input axis (-1,)."""
    return Channel(reduce_axes=(-1,))


def per_channel_conv2d() -> Channel:
    """Conv2d weight per-output-channel granularity: reduces (-3, -2, -1)."""
    return Channel(reduce_axes=(-3, -2, -1))


def per_token() -> Channel:
    """Token activation granularity: reduces feature axis (-1,)."""
    return Channel(reduce_axes=(-1,))


@dataclass(frozen=True)
class Block:
    """1D blockwise granularity along negative ``axis`` with optional extra reduced axes."""

    axis: int
    size: int
    reduce_axes: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if type(self.axis) is not int or self.axis >= 0:
            msg = f"Block.axis must be a negative int, got {self.axis!r}"
            raise ValueError(msg)
        if type(self.size) is not int or self.size < 2:
            msg = f"Block.size must be an int >= 2, got {self.size!r}"
            raise ValueError(msg)
        _validate_neg_axes(self.reduce_axes, allow_empty=True, name="Block.reduce_axes")
        if self.axis in self.reduce_axes:
            msg = f"Block.axis ({self.axis}) must not overlap Block.reduce_axes ({self.reduce_axes})"
            raise ValueError(msg)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "block",
            "axis": self.axis,
            "size": self.size,
            "reduce_axes": list(self.reduce_axes),
        }


@dataclass(frozen=True)
class Block2D:
    """2D blockwise granularity tiling two distinct negative axes (Layer 4.2 provisional)."""

    axes: tuple[int, int] = (-2, -1)
    sizes: tuple[int, int] = (16, 16)

    def __post_init__(self) -> None:
        if type(self.axes) is not tuple or len(self.axes) != 2:
            msg = f"Block2D.axes must be a 2-tuple of negative ints, got {self.axes!r}"
            raise ValueError(msg)
        if type(self.sizes) is not tuple or len(self.sizes) != 2:
            msg = f"Block2D.sizes must be a 2-tuple of ints >= 2, got {self.sizes!r}"
            raise ValueError(msg)
        a0, a1 = self.axes
        s0, s1 = self.sizes
        if type(a0) is not int or type(a1) is not int or a0 >= 0 or a1 >= 0 or a0 == a1:
            msg = f"Block2D.axes must be two distinct negative ints, got {self.axes!r}"
            raise ValueError(msg)
        if type(s0) is not int or type(s1) is not int or s0 < 2 or s1 < 2:
            msg = f"Block2D.sizes must be ints >= 2, got {self.sizes!r}"
            raise ValueError(msg)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "block2d",
            "axes": list(self.axes),
            "sizes": list(self.sizes),
        }


Granularity = Tensor | Channel | Block | Block2D


def granularity_from_dict(d: dict[str, Any]) -> Granularity:
    """Reconstruct a Granularity from its JSON dictionary (fail-closed)."""
    if not isinstance(d, dict):
        msg = f"Granularity descriptor must be a dict, got {type(d).__name__}"
        raise ValueError(msg)
    kind = d.get("kind")
    if kind == "tensor":
        _require_exact_keys(d, {"kind", "reduce_axes"}, "Tensor descriptor")
        ra = d["reduce_axes"]
        if ra is None:
            return Tensor(reduce_axes=None)
        if not isinstance(ra, (list, tuple)):
            msg = "Tensor.reduce_axes must be a list or None"
            raise ValueError(msg)
        return Tensor(reduce_axes=tuple(ra))
    if kind == "channel":
        _require_exact_keys(d, {"kind", "reduce_axes"}, "Channel descriptor")
        ra = d["reduce_axes"]
        if not isinstance(ra, (list, tuple)):
            msg = "Channel.reduce_axes must be a list"
            raise ValueError(msg)
        return Channel(reduce_axes=tuple(ra))
    if kind == "block":
        _require_exact_keys(
            d, {"kind", "axis", "size", "reduce_axes"}, "Block descriptor"
        )
        ra = d["reduce_axes"]
        if not isinstance(ra, (list, tuple)):
            msg = "Block.reduce_axes must be a list"
            raise ValueError(msg)
        return Block(axis=d["axis"], size=d["size"], reduce_axes=tuple(ra))
    if kind == "block2d":
        _require_exact_keys(d, {"kind", "axes", "sizes"}, "Block2D descriptor")
        axes, sizes = d["axes"], d["sizes"]
        if (
            not isinstance(axes, (list, tuple))
            or len(axes) != 2
            or not isinstance(sizes, (list, tuple))
            or len(sizes) != 2
        ):
            msg = "Block2D axes and sizes must each be a 2-element list"
            raise ValueError(msg)
        return Block2D(axes=(axes[0], axes[1]), sizes=(sizes[0], sizes[1]))
    msg = f"Unknown granularity kind {kind!r}"
    raise ValueError(msg)


@dataclass(frozen=True)
class BlockedViewSpec:
    """Pure-Python zero-copy blocked-view shape plan for a granularity and tensor shape."""

    scale_shape: tuple[Any, ...]
    x_view_shape: tuple[Any, ...]
    scale_view_shape: tuple[Any, ...]
    view_reduce_axes: tuple[int, ...]
    norm_reduce_axes: tuple[int, ...]


def _is_valid_shape_dim(d: Any) -> bool:
    return (type(d) is int and d >= 0) or bool(jax.export.is_symbolic_dim(d))


def compute_blocked_view(
    granularity: Granularity,
    shape: tuple[Any, ...],
    *,
    path: str = "",
) -> BlockedViewSpec:
    """Validate ``shape`` against ``granularity`` and compute zero-copy blocked view shapes."""
    loc = f" for leaf {path!r}" if path else ""
    if not isinstance(shape, tuple) or not all(_is_valid_shape_dim(d) for d in shape):
        msg = f"Invalid tensor shape {shape!r}{loc}; expected a tuple of non-negative ints or symbolic dims"
        raise ValueError(msg)
    ndim = len(shape)

    def _resolve_neg(ax: int) -> int:
        pos = ndim + ax
        if pos < 0:
            msg = (
                f"Axis {ax} is out of range{loc} for tensor shape {shape} (ndim={ndim})"
            )
            raise ValueError(msg)
        return pos

    def _check_nonzero_reduced(axes: tuple[int, ...]) -> None:
        for pos in axes:
            if type(shape[pos]) is int and shape[pos] == 0:
                msg = f"Reduced axis {pos - ndim} has length 0{loc} for tensor shape {shape}"
                raise ValueError(msg)

    if isinstance(granularity, (Tensor, Channel)):
        if isinstance(granularity, Tensor) and granularity.reduce_axes is None:
            norm_r = tuple(range(ndim))
        else:
            assert granularity.reduce_axes is not None
            norm_r = tuple(sorted(_resolve_neg(ax) for ax in granularity.reduce_axes))
        _check_nonzero_reduced(norm_r)
        reduced_set = set(norm_r)
        scale_shape = tuple(1 if i in reduced_set else shape[i] for i in range(ndim))
        return BlockedViewSpec(
            scale_shape=scale_shape,
            x_view_shape=shape,
            scale_view_shape=scale_shape,
            view_reduce_axes=norm_r,
            norm_reduce_axes=norm_r,
        )

    if isinstance(granularity, Block):
        b_pos = _resolve_neg(granularity.axis)
        norm_r = tuple(sorted(_resolve_neg(ax) for ax in granularity.reduce_axes))
        dim = shape[b_pos]
        if type(dim) is not int:
            msg = (
                f"Block shape mismatch{loc}: shape={shape}, axis={granularity.axis} "
                f"requires a concrete int dimension, got {dim!r}"
            )
            raise ValueError(msg)
        if dim == 0 or dim % granularity.size != 0:
            rem = dim % granularity.size
            msg = (
                f"Block shape mismatch{loc}: shape={shape}, axis={granularity.axis}, "
                f"size={granularity.size}, remainder={rem}"
            )
            raise ValueError(msg)
        _check_nonzero_reduced(norm_r)
        n_blocks = dim // granularity.size
        reduced_set = set(norm_r)
        scale_shape = tuple(
            n_blocks if i == b_pos else (1 if i in reduced_set else shape[i])
            for i in range(ndim)
        )
        x_view_shape = (*shape[:b_pos], n_blocks, granularity.size, *shape[b_pos + 1 :])
        scale_view_shape = (
            *scale_shape[:b_pos],
            n_blocks,
            1,
            *scale_shape[b_pos + 1 :],
        )
        shifted_r = tuple(pos + 1 if pos > b_pos else pos for pos in norm_r)
        view_reduce_axes = tuple(sorted((b_pos + 1, *shifted_r)))
        return BlockedViewSpec(
            scale_shape=scale_shape,
            x_view_shape=x_view_shape,
            scale_view_shape=scale_view_shape,
            view_reduce_axes=view_reduce_axes,
            norm_reduce_axes=norm_r,
        )

    # Block2D
    p0 = _resolve_neg(granularity.axes[0])
    p1 = _resolve_neg(granularity.axes[1])
    pairs = sorted(
        [
            (p0, granularity.axes[0], granularity.sizes[0]),
            (p1, granularity.axes[1], granularity.sizes[1]),
        ],
        key=lambda t: t[0],
    )
    (pos_a, orig_a, size_a), (pos_b, orig_b, size_b) = pairs
    for pos, orig, sz in ((pos_a, orig_a, size_a), (pos_b, orig_b, size_b)):
        dim = shape[pos]
        if type(dim) is not int:
            msg = (
                f"Block2D shape mismatch{loc}: shape={shape}, axis={orig} "
                f"requires a concrete int dimension, got {dim!r}"
            )
            raise ValueError(msg)
        if dim == 0 or dim % sz != 0:
            rem = dim % sz
            msg = f"Block2D shape mismatch{loc}: shape={shape}, axis={orig}, size={sz}, remainder={rem}"
            raise ValueError(msg)
    n_a = shape[pos_a] // size_a
    n_b = shape[pos_b] // size_b
    scale_shape = tuple(
        n_a if i == pos_a else (n_b if i == pos_b else shape[i]) for i in range(ndim)
    )
    x_view_shape = (
        *shape[:pos_a],
        n_a,
        size_a,
        *shape[pos_a + 1 : pos_b],
        n_b,
        size_b,
        *shape[pos_b + 1 :],
    )
    scale_view_shape = (
        *scale_shape[:pos_a],
        n_a,
        1,
        *scale_shape[pos_a + 1 : pos_b],
        n_b,
        1,
        *scale_shape[pos_b + 1 :],
    )
    view_reduce_axes = (pos_a + 1, pos_b + 2)
    return BlockedViewSpec(
        scale_shape=scale_shape,
        x_view_shape=x_view_shape,
        scale_view_shape=scale_view_shape,
        view_reduce_axes=view_reduce_axes,
        norm_reduce_axes=(),
    )


def scale_to_blocked_view_shape(
    granularity: Granularity, scale_shape: tuple[int, ...]
) -> tuple[int, ...]:
    """Insert singleton block-lane axes into a broadcast-compatible scale shape."""
    if isinstance(granularity, (Tensor, Channel)):
        return scale_shape
    s_ndim = len(scale_shape)
    if isinstance(granularity, Block):
        b_pos = s_ndim + granularity.axis
        if b_pos < 0:
            msg = f"Scale shape {scale_shape} has too few dimensions for Block axis {granularity.axis}"
            raise ValueError(msg)
        return (*scale_shape[: b_pos + 1], 1, *scale_shape[b_pos + 1 :])
    # Block2D
    p0 = s_ndim + granularity.axes[0]
    p1 = s_ndim + granularity.axes[1]
    if p0 < 0 or p1 < 0:
        msg = f"Scale shape {scale_shape} has too few dimensions for Block2D axes {granularity.axes}"
        raise ValueError(msg)
    pos_a, pos_b = (p0, p1) if p0 < p1 else (p1, p0)
    return (
        *scale_shape[: pos_a + 1],
        1,
        *scale_shape[pos_a + 1 : pos_b + 1],
        1,
        *scale_shape[pos_b + 1 :],
    )


@dataclass(frozen=True)
class ScaleLevel:
    """One level of a quantization scale hierarchy."""

    granularity: Granularity
    scale_dtype: str = "float32"
    symmetric: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.granularity, (Tensor, Channel, Block, Block2D)):
            msg = f"Invalid granularity {self.granularity!r}"
            raise ValueError(msg)
        if (
            type(self.scale_dtype) is not str
            or self.scale_dtype not in VALID_SCALE_DTYPES
        ):
            msg = f"Invalid scale_dtype {self.scale_dtype!r}; expected one of {sorted(VALID_SCALE_DTYPES)}"
            raise ValueError(msg)
        if type(self.symmetric) is not bool:
            msg = f"ScaleLevel.symmetric must be a bool, got {self.symmetric!r}"
            raise ValueError(msg)

    def to_dict(self) -> dict[str, Any]:
        return {
            "granularity": self.granularity.to_dict(),
            "scale_dtype": self.scale_dtype,
            "symmetric": self.symmetric,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ScaleLevel:
        _require_exact_keys(
            d, {"granularity", "scale_dtype", "symmetric"}, "ScaleLevel descriptor"
        )
        return cls(
            granularity=granularity_from_dict(d["granularity"]),
            scale_dtype=d["scale_dtype"],
            symmetric=d["symmetric"],
        )


@dataclass(frozen=True)
class EncodingLayout:
    """Pure-Python shape/dtype layout of a QArray produced by Encoding.layout."""

    values: jax.ShapeDtypeStruct
    scale: jax.ShapeDtypeStruct
    zero_point: jax.ShapeDtypeStruct | None
    global_scale: jax.ShapeDtypeStruct | None
    compute_dtype: str
    packed: bool
    pad_last: int
    unpacked_tail_shape: tuple[int, ...] = ()

    @property
    def nbytes(self) -> int:
        total = 0
        for leaf in (self.values, self.scale, self.zero_point, self.global_scale):
            if leaf is not None:
                total += math.prod(leaf.shape) * np.dtype(leaf.dtype).itemsize
        return total


_OUTER_NVFP4_LEVEL = ScaleLevel(Tensor(), "float32", True)
_REQUIRED_FORMAT_ATTRS = (
    "name",
    "bits",
    "native_dtype",
    "is_floating",
    "supports_zero_point",
    "qmin",
    "qmax",
    "outer_step_width",
)
_REQUIRED_FORMAT_METHODS = (
    "quantize_elements",
    "encode",
    "decode",
    "to_descriptor",
)


@dataclass(frozen=True)
class Encoding:
    """Pure, hashable, JSON-serializable quantized storage schema."""

    format: Format
    scales: tuple[ScaleLevel, ...]
    row_ndim: int = 1

    def __post_init__(self) -> None:
        validate_aux_data_object(self.format, context="Encoding.format")
        for attr in _REQUIRED_FORMAT_ATTRS:
            if not hasattr(self.format, attr):
                msg = f"Encoding.format missing required attribute {attr!r}"
                raise ValueError(msg)
        for method in _REQUIRED_FORMAT_METHODS:
            if not callable(getattr(self.format, method, None)):
                msg = f"Encoding.format missing required method {method!r}"
                raise ValueError(msg)
        if type(self.scales) is not tuple or not (1 <= len(self.scales) <= 2):
            msg = f"Encoding.scales must be a tuple of 1 or 2 ScaleLevels, got {self.scales!r}"
            raise ValueError(msg)
        if type(self.row_ndim) is not int or self.row_ndim < 1:
            raise ValueError("Encoding.row_ndim must be a positive int")
        if self.row_ndim > 1 and self.format.bits > 4:
            raise ValueError("row_ndim > 1 requires a sub-byte format")
        for lvl in self.scales:
            if not isinstance(lvl, ScaleLevel):
                msg = f"Encoding.scales elements must be ScaleLevel, got {type(lvl).__name__}"
                raise ValueError(msg)
            if self.row_ndim > 1:
                gran = lvl.granularity
                if isinstance(gran, (Block, Block2D)):
                    raise ValueError("row_ndim > 1 is incompatible with blocked scales")
                axes = gran.reduce_axes
                if axes is not None and (
                    len(axes) < self.row_ndim
                    or not set(range(-self.row_ndim, 0)).issubset(axes)
                ):
                    raise ValueError(
                        "All flattened row axes must be reduced by the scale"
                    )
            if not lvl.symmetric:
                if not self.format.supports_zero_point:
                    msg = f"Asymmetric scaling is not supported for format {self.format.name!r}"
                    raise ValueError(msg)
                if lvl.scale_dtype != "float32":
                    msg = f"Asymmetric scaling requires float32 scale_dtype, got {lvl.scale_dtype!r}"
                    raise ValueError(msg)
            if (
                lvl.symmetric
                and isinstance(self.format, IntFormat)
                and not self.format.signed
            ):
                msg = f"Symmetric scaling is not supported for unsigned format {self.format.name!r}"
                raise ValueError(msg)
        if len(self.scales) == 2:
            inner, outer = self.scales
            if (
                not isinstance(inner.granularity, (Block, Block2D))
                or not inner.symmetric
                or inner.scale_dtype != "float8_e4m3fn"
                or outer != _OUTER_NVFP4_LEVEL
            ):
                msg = (
                    "Two-level Encoding requires inner Block/Block2D symmetric float8_e4m3fn "
                    "and outer ScaleLevel(Tensor(), 'float32', True)"
                )
                raise ValueError(msg)

    def _values_layout(
        self, shape: tuple[int, ...], *, packed: bool
    ) -> tuple[jax.ShapeDtypeStruct, bool, int, tuple[int, ...]]:
        """Resolve codes independently of possibly stacked scale buffers."""
        if self.row_ndim > 1 and len(shape) < self.row_ndim:
            raise ValueError(f"row_ndim={self.row_ndim} exceeds rank of shape {shape}")
        if not packed or not shape or self.format.bits > 4:
            values = jax.ShapeDtypeStruct(shape, jnp.dtype(self.format.native_dtype))
            return values, False, 0, ()
        tail = shape[-self.row_ndim :]
        width = math.prod(tail)
        pad_last = compute_pad_last(width, self.format.bits)
        nbytes = (width + pad_last) // lanes_per_byte(self.format.bits)
        values = jax.ShapeDtypeStruct((*shape[: -self.row_ndim], nbytes), jnp.uint8)
        return values, True, pad_last, tail if self.row_ndim > 1 else ()

    def layout(
        self,
        shape: tuple[int, ...],
        compute_dtype: DTypeLike,
        *,
        packed: bool = False,
        path: str = "",
    ) -> EncodingLayout:
        """Pure-Python shape/dtype layout calculator shared across quantize, templates, and explain."""
        compute_dtype_name = normalize_float_dtype_name(compute_dtype)
        inner = self.scales[0]
        inner_view = compute_blocked_view(inner.granularity, shape, path=path)
        if len(self.scales) == 2:
            outer_view = compute_blocked_view(
                self.scales[1].granularity, shape, path=path
            )
            gs_sds: jax.ShapeDtypeStruct | None = jax.ShapeDtypeStruct(
                outer_view.scale_shape,
                jnp.dtype(self.scales[1].scale_dtype),
            )
        else:
            gs_sds = None

        values_sds, effective_packed, pad_last, tail = self._values_layout(
            shape, packed=packed
        )
        scale_sds = jax.ShapeDtypeStruct(
            inner_view.scale_shape, jnp.dtype(inner.scale_dtype)
        )
        zp_sds: jax.ShapeDtypeStruct | None = (
            None
            if inner.symmetric
            else jax.ShapeDtypeStruct(
                inner_view.scale_shape, jnp.dtype(self.format.native_dtype)
            )
        )
        return EncodingLayout(
            values=values_sds,
            scale=scale_sds,
            zero_point=zp_sds,
            global_scale=gs_sds,
            compute_dtype=compute_dtype_name,
            packed=effective_packed,
            pad_last=pad_last,
            unpacked_tail_shape=tail,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format.to_descriptor(),
            "scales": [lvl.to_dict() for lvl in self.scales],
            **({"row_ndim": self.row_ndim} if self.row_ndim != 1 else {}),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Encoding:
        keys = {"format", "scales"}
        if isinstance(d, dict) and "row_ndim" in d:
            keys.add("row_ndim")
        _require_exact_keys(d, keys, "Encoding descriptor")
        raw_scales = d["scales"]
        if not isinstance(raw_scales, (list, tuple)):
            msg = "Encoding.scales must be a list"
            raise ValueError(msg)
        return cls(
            format=formats.from_descriptor(d["format"]),
            scales=tuple(ScaleLevel.from_dict(s) for s in raw_scales),
            row_ndim=d.get("row_ndim", 1),
        )


def storage_bits(
    encoding: Encoding, shape: tuple[int, ...], *, packed: bool = True
) -> int:
    """Return physical storage bit count (values + scale + optional zero_point/global_scale)."""
    return encoding.layout(shape, "float32", packed=packed).nbytes * 8


# ---------------------------------------------------------------------------
# Range descriptors and QSpec
# ---------------------------------------------------------------------------


_VALID_E8M0_ROUNDING: frozenset[str] = frozenset({"floor", "ceil"})


@dataclass(frozen=True)
class AbsMax:
    """Dynamic symmetric absmax range estimator descriptor."""

    e8m0_rounding: Literal["floor", "ceil"] = "floor"

    def __post_init__(self) -> None:
        if (
            type(self.e8m0_rounding) is not str
            or self.e8m0_rounding not in _VALID_E8M0_ROUNDING
        ):
            msg = (
                f"Invalid AbsMax.e8m0_rounding {self.e8m0_rounding!r}; "
                f"expected one of {sorted(_VALID_E8M0_ROUNDING)}"
            )
            raise ValueError(msg)


@dataclass(frozen=True)
class MinMax:
    """Dynamic asymmetric zero-inclusive minmax range estimator descriptor."""


@dataclass(frozen=True)
class Fixed:
    """Externally calibrated static range descriptor (for StaticQuantizer / PTQ)."""


@dataclass(frozen=True)
class Learned:
    """Learned-scale (and optional learned zero-point) QAT range descriptor."""

    init: str | None = None
    grad_scale: str | float | None = None
    zero_init_scale: float = 1e-2

    def __post_init__(self) -> None:
        if self.init is not None and (
            type(self.init) is not str or self.init not in {"absmax", "minmax"}
        ):
            msg = f"Learned.init must be None, 'absmax', or 'minmax', got {self.init!r}"
            raise ValueError(msg)
        object.__setattr__(
            self,
            "zero_init_scale",
            _require_pos_finite_float(self.zero_init_scale, "Learned.zero_init_scale"),
        )
        if self.grad_scale is not None:
            if type(self.grad_scale) is str:
                if self.grad_scale != "lsq":
                    msg = f"Learned.grad_scale string must be 'lsq', got {self.grad_scale!r}"
                    raise ValueError(msg)
            else:
                object.__setattr__(
                    self,
                    "grad_scale",
                    _require_pos_finite_float(self.grad_scale, "Learned.grad_scale"),
                )


absmax = AbsMax()
minmax = MinMax()
fixed = Fixed()
learned = Learned

_RANGE_SINGLETONS: dict[str, MinMax | Fixed] = {
    "minmax": minmax,
    "fixed": fixed,
}
_ESTIMATOR_BY_NAME: dict[str, GradientEstimator] = {
    "ste_clipped": ste_clipped,
    "ste_identity": ste_identity,
}


class CustomRangeEstimator(Protocol):
    """Structural protocol for user-defined dynamic range estimators."""

    def estimate(
        self,
        x_f32: Array,
        encoding: Encoding,
        eps: float,
    ) -> tuple[Array, Array | None, Array | None]: ...


RangeEstimator = AbsMax | MinMax | Fixed | Learned | CustomRangeEstimator


@dataclass(frozen=True)
class QSpec:
    """Runtime quantization policy pairing an Encoding with range, rounding, and STE rules."""

    encoding: Encoding
    range: RangeEstimator
    rounding: str = "nearest"
    estimator: GradientEstimator = ste_clipped
    eps: float = 1e-7

    def __post_init__(self) -> None:
        if not isinstance(self.encoding, Encoding):
            msg = f"QSpec.encoding must be an Encoding, got {type(self.encoding).__name__}"
            raise ValueError(msg)
        if type(self.rounding) is not str or self.rounding not in VALID_ROUNDING_MODES:
            msg = f"Invalid QSpec.rounding {self.rounding!r}; expected one of {sorted(VALID_ROUNDING_MODES)}"
            raise ValueError(msg)
        object.__setattr__(
            self, "eps", _require_pos_finite_float(self.eps, "QSpec.eps")
        )

        if not callable(self.estimator):
            msg = "QSpec.estimator must be callable"
            raise ValueError(msg)
        validate_aux_data_object(self.estimator, context="QSpec.estimator")

        sym = self.encoding.scales[0].symmetric
        if isinstance(self.range, AbsMax):
            if not sym:
                msg = "range=absmax requires symmetric=True"
                raise ValueError(msg)
            if (
                self.range.e8m0_rounding == "ceil"
                and self.encoding.scales[0].scale_dtype != "float8_e8m0fnu"
            ):
                msg = (
                    "AbsMax(e8m0_rounding='ceil') requires encoding scale_dtype='float8_e8m0fnu', "
                    f"got {self.encoding.scales[0].scale_dtype!r}"
                )
                raise ValueError(msg)
        elif isinstance(self.range, MinMax):
            if sym:
                msg = "range=minmax requires symmetric=False"
                raise ValueError(msg)
        elif isinstance(self.range, Fixed):
            pass
        elif isinstance(self.range, Learned):
            if self.range.init == "absmax" and not sym:
                msg = "Learned(init='absmax') requires symmetric=True"
                raise ValueError(msg)
            if self.range.init == "minmax" and sym:
                msg = "Learned(init='minmax') requires symmetric=False"
                raise ValueError(msg)
            if self.estimator is ste_identity:
                msg = "estimator=ste_identity is incompatible with Learned scales (zeroes d/d(scale))"
                raise ValueError(msg)
            if (
                len(self.encoding.scales) > 1
                or self.encoding.scales[0].scale_dtype != "float32"
            ):
                msg = "Learned scales require single-level float32 scale_dtype"
                raise ValueError(msg)
            if self.range.grad_scale == "lsq" and not isinstance(
                self.encoding.format, IntFormat
            ):
                msg = f"grad_scale='lsq' requires an IntFormat, got {self.encoding.format.name!r}"
                raise ValueError(msg)
        else:
            if not callable(getattr(self.range, "estimate", None)):
                msg = "Custom RangeEstimator must define an estimate(x_f32, encoding, eps) method"
                raise ValueError(msg)
            validate_aux_data_object(self.range, context="QSpec.range")

    def to_dict(self) -> dict[str, Any]:
        if isinstance(self.range, AbsMax):
            if self.range.e8m0_rounding == "floor":
                range_dict: dict[str, Any] = {"kind": "absmax"}
            else:
                range_dict = {
                    "kind": "absmax",
                    "e8m0_rounding": self.range.e8m0_rounding,
                }
        elif isinstance(self.range, MinMax):
            range_dict = {"kind": "minmax"}
        elif isinstance(self.range, Fixed):
            range_dict = {"kind": "fixed"}
        elif isinstance(self.range, Learned):
            range_dict = {
                "kind": "learned",
                "init": self.range.init,
                "grad_scale": self.range.grad_scale,
                "zero_init_scale": self.range.zero_init_scale,
            }
        else:
            msg = f"Cannot serialize custom RangeEstimator {self.range!r} to JSON"
            raise TypeError(msg)

        if self.estimator is ste_clipped:
            est_name = "ste_clipped"
        elif self.estimator is ste_identity:
            est_name = "ste_identity"
        else:
            msg = (
                f"Cannot serialize custom GradientEstimator {self.estimator!r} to JSON"
            )
            raise TypeError(msg)

        return {
            "encoding": self.encoding.to_dict(),
            "range": range_dict,
            "rounding": self.rounding,
            "estimator": est_name,
            "eps": self.eps,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> QSpec:
        _require_exact_keys(
            d, {"encoding", "range", "rounding", "estimator", "eps"}, "QSpec descriptor"
        )
        enc = Encoding.from_dict(d["encoding"])
        raw_range = d["range"]
        if not isinstance(raw_range, dict):
            msg = "QSpec.range descriptor must be a dict"
            raise ValueError(msg)
        r_kind = raw_range.get("kind")
        if r_kind == "absmax":
            keys = set(raw_range.keys())
            if keys == {"kind"}:
                rng: RangeEstimator = absmax
            elif keys == {"kind", "e8m0_rounding"}:
                parsed = AbsMax(e8m0_rounding=raw_range["e8m0_rounding"])
                rng = absmax if parsed.e8m0_rounding == "floor" else parsed
            else:
                msg = (
                    "Invalid absmax range descriptor keys: expected ['kind'] or "
                    f"['e8m0_rounding', 'kind'], got {sorted(raw_range.keys())}"
                )
                raise ValueError(msg)
        elif r_kind in _RANGE_SINGLETONS:
            _require_exact_keys(raw_range, {"kind"}, f"{r_kind} range descriptor")
            rng = _RANGE_SINGLETONS[r_kind]
        elif r_kind == "learned":
            _require_exact_keys(
                raw_range,
                {"kind", "init", "grad_scale", "zero_init_scale"},
                "learned range descriptor",
            )
            rng = Learned(
                init=raw_range["init"],
                grad_scale=raw_range["grad_scale"],
                zero_init_scale=raw_range["zero_init_scale"],
            )
        else:
            msg = f"Unknown QSpec range kind {r_kind!r}"
            raise ValueError(msg)

        raw_est = d["estimator"]
        if type(raw_est) is not str or raw_est not in _ESTIMATOR_BY_NAME:
            msg = f"Unknown QSpec estimator {raw_est!r}"
            raise ValueError(msg)

        return cls(
            encoding=enc,
            range=rng,
            rounding=d["rounding"],
            estimator=_ESTIMATOR_BY_NAME[raw_est],
            eps=d["eps"],
        )


__all__ = [
    "VALID_SCALE_DTYPES",
    "AbsMax",
    "Block",
    "Block2D",
    "BlockedViewSpec",
    "Channel",
    "CustomRangeEstimator",
    "Encoding",
    "EncodingLayout",
    "Fixed",
    "Granularity",
    "Learned",
    "MinMax",
    "QSpec",
    "RangeEstimator",
    "ScaleLevel",
    "Tensor",
    "absmax",
    "compute_blocked_view",
    "fixed",
    "granularity_from_dict",
    "learned",
    "minmax",
    "normalize_float_dtype_name",
    "per_channel_conv2d",
    "per_channel_linear",
    "per_token",
    "scale_to_blocked_view_shape",
    "storage_bits",
    "validate_aux_data_object",
]
