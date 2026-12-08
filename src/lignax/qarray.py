"""QArray PyTree container, quantize constructor, tree packing, and sharding validator."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np

from lignax import export_ops, numerics
from lignax.errors import PartitionedNodeError, format_key_path
from lignax.formats import lanes_per_byte
from lignax.packing import pack_values, unpack_values
from lignax.spec import (
    Block,
    Block2D,
    Encoding,
    QSpec,
    Tensor,
    compute_blocked_view,
    normalize_float_dtype_name,
)

if TYPE_CHECKING:
    from jax import Array
    from jax.typing import DTypeLike

_LEAF_TREEDEF = jtu.tree_structure(0)


def _safe_getattr(obj: Any, attr: str, default: Any = "?") -> Any:
    try:
        return getattr(obj, attr, default)
    except Exception:  # noqa: BLE001
        return default


def _qarray_op_error(op: str) -> TypeError:
    return TypeError(
        f"Direct {op} on QArray is not supported. "
        "Call lignax.resolve(model) or qarray.dequantize() first to materialize floating weights."
    )


def _onnx_shapes_match(
    encoding: Encoding,
    logical_shape: tuple[int, ...],
    scale: Array,
    zero_point: Array | None,
) -> bool:
    gran = encoding.scales[0].granularity
    if isinstance(gran, Tensor) and gran.reduce_axes is None:
        return scale.size == 1 and (zero_point is None or zero_point.size == 1)
    try:
        view = compute_blocked_view(gran, logical_shape)
    except ValueError:
        return False
    if tuple(scale.shape) != view.scale_shape:
        return False
    return zero_point is None or tuple(zero_point.shape) == view.scale_shape


@dataclass(frozen=True, eq=False)
class QArray:
    """Frozen quantized tensor PyTree node with native ml_dtypes storage and explicit checkpoint packing."""

    values: Any
    scale: Any
    zero_point: Any
    global_scale: Any
    encoding: Encoding
    compute_dtype: str = "float32"
    packed: bool = False
    pad_last: int = 0

    def _check_integrity(self, *, path: str = "") -> None:
        missing: list[str] = []
        if self.values is None:
            missing.append("values")
        if self.scale is None:
            missing.append("scale")
        if not self.encoding.scales[0].symmetric and self.zero_point is None:
            missing.append("zero_point")
        if len(self.encoding.scales) == 2 and self.global_scale is None:
            missing.append("global_scale")
        if missing:
            raise PartitionedNodeError(path, "QArray", tuple(missing))

    @classmethod
    def from_parts(
        cls,
        values: Array,
        scale: Array,
        encoding: Encoding,
        *,
        zero_point: Array | None = None,
        global_scale: Array | None = None,
        compute_dtype: DTypeLike = "float32",
        packed: bool = False,
        pad_last: int = 0,
    ) -> QArray:
        """Validating constructor checking child presence, pad_last bounds, and Encoding.layout."""
        if not isinstance(encoding, Encoding):
            msg = f"encoding must be an Encoding, got {type(encoding).__name__}"
            raise ValueError(msg)  # noqa: TRY004
        compute_dtype_name = normalize_float_dtype_name(compute_dtype)
        if type(packed) is not bool:
            msg = f"packed must be a bool, got {packed!r}"
            raise ValueError(msg)
        if type(pad_last) is not int:
            msg = f"pad_last must be an int, got {pad_last!r}"
            raise ValueError(msg)

        if values is None or scale is None:
            msg = "values and scale must not be None"
            raise ValueError(msg)
        for name, arr in (
            ("values", values),
            ("scale", scale),
            ("zero_point", zero_point),
            ("global_scale", global_scale),
        ):
            if arr is not None and (
                not hasattr(arr, "shape") or not hasattr(arr, "dtype")
            ):
                msg = f"QArray.{name} must be an array-like object with .shape and .dtype, got {type(arr).__name__}"
                raise TypeError(msg)

        sym = encoding.scales[0].symmetric
        if sym and zero_point is not None:
            msg = "zero_point must be None for symmetric encoding"
            raise ValueError(msg)
        if not sym and zero_point is None:
            msg = "zero_point is required for asymmetric encoding"
            raise ValueError(msg)
        if len(encoding.scales) == 2:
            if global_scale is None:
                msg = "global_scale is required for two-level encoding"
                raise ValueError(msg)
        elif global_scale is not None:
            msg = "global_scale must be None for single-level encoding"
            raise ValueError(msg)

        val_shape = tuple(values.shape)
        if packed:
            if encoding.format.bits > 4:
                msg = f"packed=True is only valid for formats with bits <= 4, got {encoding.format.name!r}"
                raise ValueError(msg)
            if len(val_shape) == 0:
                msg = "packed=True is not valid for 0D scalar QArray"
                raise ValueError(msg)
            lanes = lanes_per_byte(encoding.format.bits)
            if not (0 <= pad_last < lanes):
                msg = f"pad_last must satisfy 0 <= pad_last < {lanes}, got {pad_last}"
                raise ValueError(msg)
            logical_last = val_shape[-1] * lanes - pad_last
            if logical_last < 0:
                msg = f"Invalid packed shape {val_shape} with pad_last={pad_last}"
                raise ValueError(msg)
            logical_shape = (*val_shape[:-1], logical_last)
        else:
            if pad_last != 0:
                msg = f"pad_last must be 0 when packed=False, got {pad_last}"
                raise ValueError(msg)
            logical_shape = val_shape

        layout = encoding.layout(logical_shape, compute_dtype_name, packed=packed)
        if layout.packed != packed or layout.pad_last != pad_last:
            msg = (
                f"Incompatible packing metadata: expected packed={layout.packed}, pad_last={layout.pad_last}; "
                f"got packed={packed}, pad_last={pad_last}"
            )
            raise ValueError(msg)

        checks: list[tuple[str, Any, jax.ShapeDtypeStruct | None]] = [
            ("values", values, layout.values),
            ("scale", scale, layout.scale),
            ("zero_point", zero_point, layout.zero_point),
            ("global_scale", global_scale, layout.global_scale),
        ]
        for field_name, leaf, expected_sds in checks:
            if expected_sds is None:
                continue
            if tuple(leaf.shape) != tuple(expected_sds.shape) or jnp.dtype(
                leaf.dtype
            ) != jnp.dtype(expected_sds.dtype):
                msg = (
                    f"QArray.{field_name} mismatch: got shape={tuple(leaf.shape)}, dtype={jnp.dtype(leaf.dtype)}; "
                    f"expected shape={expected_sds.shape}, dtype={expected_sds.dtype}"
                )
                raise ValueError(msg)

        return cls(
            values=values,
            scale=scale,
            zero_point=zero_point,
            global_scale=global_scale,
            encoding=encoding,
            compute_dtype=compute_dtype_name,
            packed=packed,
            pad_last=pad_last,
        )

    @property
    def logical_shape(self) -> tuple[int, ...]:
        self._check_integrity()
        if not self.packed:
            return tuple(self.values.shape)
        lanes = lanes_per_byte(self.encoding.format.bits)
        return (*self.values.shape[:-1], self.values.shape[-1] * lanes - self.pad_last)

    @property
    def nbytes(self) -> int:
        self._check_integrity()
        total = 0
        leaves = [self.values, self.scale]
        if not self.encoding.scales[0].symmetric:
            leaves.append(self.zero_point)
        if len(self.encoding.scales) == 2:
            leaves.append(self.global_scale)
        for leaf in leaves:
            total += math.prod(leaf.shape) * np.dtype(leaf.dtype).itemsize
        return total

    def pack(self) -> QArray:
        """Pack sub-byte values into uint8 lanes along axis=-1 (idempotent)."""
        self._check_integrity()
        if self.packed:
            return self
        packed_vals, did_pack, pad_last = pack_values(self.values, self.encoding.format)
        if not did_pack:
            return self
        return QArray(
            values=packed_vals,
            scale=self.scale,
            zero_point=self.zero_point,
            global_scale=self.global_scale,
            encoding=self.encoding,
            compute_dtype=self.compute_dtype,
            packed=True,
            pad_last=pad_last,
        )

    def unpack(self) -> QArray:
        """Unpack uint8 lanes back to live native ml_dtypes codes (idempotent)."""
        self._check_integrity()
        if not self.packed:
            return self
        unpacked_vals = unpack_values(self.values, self.encoding.format, self.pad_last)
        return QArray(
            values=unpacked_vals,
            scale=self.scale,
            zero_point=self.zero_point,
            global_scale=self.global_scale,
            encoding=self.encoding,
            compute_dtype=self.compute_dtype,
            packed=False,
            pad_last=0,
        )

    def dequantize(self, dtype: DTypeLike | None = None) -> Array:
        """Dequantize to floating array with stop_gradient on all stored leaves."""
        self._check_integrity()
        out_dtype_name = normalize_float_dtype_name(
            self.compute_dtype if dtype is None else dtype
        )
        unpacked = self.unpack() if self.packed else self
        v = jax.lax.stop_gradient(unpacked.values)
        s = jax.lax.stop_gradient(unpacked.scale)
        zp = (
            None
            if unpacked.zero_point is None
            else jax.lax.stop_gradient(unpacked.zero_point)
        )
        gs = (
            None
            if unpacked.global_scale is None
            else jax.lax.stop_gradient(unpacked.global_scale)
        )

        eligible, axis, block_size, squeeze_axes = export_ops.onnx_lowering_params(
            unpacked.encoding,
            v.ndim,
            rounding="nearest",
        )
        if eligible and not _onnx_shapes_match(
            unpacked.encoding, tuple(v.shape), s, zp
        ):
            eligible = False

        if eligible:
            s_onnx = export_ops.to_onnx_canonical_param(
                s, unpacked.encoding, squeeze_axes
            )
            zp_onnx = (
                None
                if zp is None
                else export_ops.to_onnx_canonical_param(
                    zp, unpacked.encoding, squeeze_axes
                )
            )
            return export_ops.dequantize_linear(
                v,
                s_onnx,
                zp_onnx,
                axis=axis,
                block_size=block_size,
                out_dtype=out_dtype_name,
            )
        return numerics.dequantize(
            v,
            s,
            zp,
            encoding=unpacked.encoding,
            out_dtype=out_dtype_name,
            global_scale=gs,
        )

    def __repr__(self) -> str:
        val_info = (
            "None"
            if self.values is None
            else f"shape={_safe_getattr(self.values, 'shape')}, dtype={_safe_getattr(self.values, 'dtype')}"
        )
        enc = _safe_getattr(self, "encoding", None)
        fmt = _safe_getattr(enc, "format", None) if enc is not None else None
        fmt_name = _safe_getattr(fmt, "name") if fmt is not None else "?"
        return (
            f"QArray(format={fmt_name!r}, {val_info}, compute_dtype={self.compute_dtype!r}, "
            f"packed={self.packed}, pad_last={self.pad_last})"
        )

    def __array__(self, dtype: Any = None, copy: Any = None) -> Any:
        del dtype, copy
        raise _qarray_op_error("array conversion")

    def __add__(self, other: Any) -> Any:
        del other
        raise _qarray_op_error("addition")

    def __radd__(self, other: Any) -> Any:
        del other
        raise _qarray_op_error("addition")

    def __sub__(self, other: Any) -> Any:
        del other
        raise _qarray_op_error("subtraction")

    def __rsub__(self, other: Any) -> Any:
        del other
        raise _qarray_op_error("subtraction")

    def __mul__(self, other: Any) -> Any:
        del other
        raise _qarray_op_error("multiplication")

    def __rmul__(self, other: Any) -> Any:
        del other
        raise _qarray_op_error("multiplication")

    def __matmul__(self, other: Any) -> Any:
        del other
        raise _qarray_op_error("matrix multiplication")

    def __rmatmul__(self, other: Any) -> Any:
        del other
        raise _qarray_op_error("matrix multiplication")

    def __truediv__(self, other: Any) -> Any:
        del other
        raise _qarray_op_error("division")

    def __rtruediv__(self, other: Any) -> Any:
        del other
        raise _qarray_op_error("division")

    def __neg__(self) -> Any:
        raise _qarray_op_error("negation")


def _qarray_flatten_with_keys(
    node: QArray,
) -> tuple[list[tuple[jtu.GetAttrKey, Any]], tuple[Encoding, str, bool, int]]:
    children: list[tuple[jtu.GetAttrKey, Any]] = [
        (jtu.GetAttrKey("values"), node.values),
        (jtu.GetAttrKey("scale"), node.scale),
    ]
    if not node.encoding.scales[0].symmetric:
        children.append((jtu.GetAttrKey("zero_point"), node.zero_point))
    if len(node.encoding.scales) == 2:
        children.append((jtu.GetAttrKey("global_scale"), node.global_scale))
    aux = (node.encoding, node.compute_dtype, node.packed, node.pad_last)
    return children, aux


def _qarray_flatten(node: QArray) -> tuple[list[Any], tuple[Encoding, str, bool, int]]:
    children = [node.values, node.scale]
    if not node.encoding.scales[0].symmetric:
        children.append(node.zero_point)
    if len(node.encoding.scales) == 2:
        children.append(node.global_scale)
    aux = (node.encoding, node.compute_dtype, node.packed, node.pad_last)
    return children, aux


def _qarray_unflatten(
    aux: tuple[Encoding, str, bool, int],
    children: Any,
) -> QArray:
    encoding, compute_dtype, packed, pad_last = aux
    it = iter(children)
    values = next(it)
    scale = next(it)
    zero_point = None if encoding.scales[0].symmetric else next(it)
    global_scale = None if len(encoding.scales) < 2 else next(it)
    return QArray(
        values=values,
        scale=scale,
        zero_point=zero_point,
        global_scale=global_scale,
        encoding=encoding,
        compute_dtype=compute_dtype,
        packed=packed,
        pad_last=pad_last,
    )


jtu.register_pytree_with_keys(
    QArray, _qarray_flatten_with_keys, _qarray_unflatten, _qarray_flatten
)


def quantize(
    x: Array,
    spec: QSpec,
    *,
    scale: Array | None = None,
    zero_point: Array | None = None,
    global_scale: Array | None = None,
    key: Array | None = None,
    compute_dtype: DTypeLike | None = None,
) -> QArray:
    """Quantize floating ``x`` into a live (unpacked) ``QArray``."""
    if not jnp.issubdtype(x.dtype, jnp.floating) or x.dtype == jnp.dtype(
        "float8_e8m0fnu"
    ):
        msg = f"x must have a real floating dtype, got {x.dtype}"
        raise TypeError(msg)
    compute_dtype_name = normalize_float_dtype_name(
        x.dtype if compute_dtype is None else compute_dtype
    )
    codes, s, zp, gs = numerics.quantize_raw(
        x,
        spec,
        scale=scale,
        zero_point=zero_point,
        global_scale=global_scale,
        key=key,
    )
    return QArray.from_parts(
        codes,
        s,
        spec.encoding,
        zero_point=zp,
        global_scale=gs,
        compute_dtype=compute_dtype_name,
        packed=False,
        pad_last=0,
    )


def pack_tree(model: Any) -> Any:
    """Pack every ``QArray`` leaf in ``model`` for checkpoint serialization."""

    def _pack_one(key_path: tuple[Any, ...], leaf: Any) -> Any:
        if isinstance(leaf, QArray):
            leaf._check_integrity(path=format_key_path(key_path))
            return leaf.pack()
        return leaf

    return jtu.tree_map_with_path(
        _pack_one, model, is_leaf=lambda x: isinstance(x, QArray)
    )


def unpack_tree(model: Any) -> Any:
    """Unpack every ``QArray`` leaf in ``model`` back to live native ml_dtypes."""

    def _unpack_one(key_path: tuple[Any, ...], leaf: Any) -> Any:
        if isinstance(leaf, QArray):
            leaf._check_integrity(path=format_key_path(key_path))
            return leaf.unpack()
        return leaf

    return jtu.tree_map_with_path(
        _unpack_one, model, is_leaf=lambda x: isinstance(x, QArray)
    )


def _mesh_axis_size(
    axis_spec: str | tuple[str, ...],
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh,
    *,
    path: str,
) -> int:
    axes = (axis_spec,) if isinstance(axis_spec, str) else axis_spec
    size = 1
    for ax in axes:
        if ax not in mesh.shape:
            msg = f"Unknown mesh axis {ax!r} in sharding spec at path {path!r} (mesh axes: {tuple(mesh.shape)})"
            raise ValueError(msg)
        size *= int(mesh.shape[ax])
    return size


def _validate_sharding_spec_obj(sh: Any, *, path: str) -> None:
    if sh is not None and not isinstance(
        sh, (jax.sharding.NamedSharding, jax.sharding.PartitionSpec)
    ):
        msg = f"Expected NamedSharding, PartitionSpec, or None at path {path!r}, got {type(sh).__name__}"
        raise TypeError(msg)


def _axis_minus_one_block_size(encoding: Encoding) -> int | None:
    gran = encoding.scales[0].granularity
    if isinstance(gran, Block) and gran.axis == -1:
        return gran.size
    if isinstance(gran, Block2D) and -1 in gran.axes:
        return gran.sizes[gran.axes.index(-1)]
    return None


def validate_sharding(
    tree: Any,
    shardings: Any,
    *,
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None = None,
) -> None:
    """Host-side guard rejecting invalid axis=-1 sharding on packed QArrays before shard_map."""

    def _walk(node: Any, sh: Any, key_path: tuple[Any, ...]) -> None:
        path = format_key_path(key_path)
        if isinstance(node, QArray):
            node._check_integrity(path=path)
            if isinstance(sh, QArray):
                _validate_sharding_spec_obj(
                    sh.values, path=f"{path}.values" if path else "values"
                )
                _validate_sharding_spec_obj(
                    sh.scale, path=f"{path}.scale" if path else "scale"
                )
                if not node.encoding.scales[0].symmetric:
                    _validate_sharding_spec_obj(
                        sh.zero_point,
                        path=f"{path}.zero_point" if path else "zero_point",
                    )
                if len(node.encoding.scales) == 2:
                    _validate_sharding_spec_obj(
                        sh.global_scale,
                        path=f"{path}.global_scale" if path else "global_scale",
                    )
                val_sharding = sh.values
            else:
                _validate_sharding_spec_obj(sh, path=path)
                val_sharding = sh

            if not node.packed or val_sharding is None:
                return

            if isinstance(val_sharding, jax.sharding.NamedSharding):
                pspec = val_sharding.spec
                eff_mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None = (
                    val_sharding.mesh
                )
            else:
                pspec = val_sharding
                eff_mesh = mesh

            ndim = node.values.ndim
            last_spec = pspec[ndim - 1] if ndim >= 1 and len(pspec) >= ndim else None
            if last_spec is None:
                return

            block_size = _axis_minus_one_block_size(node.encoding)
            if last_spec is jax.sharding.PartitionSpec.UNCONSTRAINED:
                if (
                    eff_mesh is not None
                    and math.prod(int(v) for v in eff_mesh.shape.values()) == 1
                ):
                    return
                if node.pad_last > 0 or block_size is not None:
                    msg = (
                        f"Cannot use PartitionSpec.UNCONSTRAINED on axis=-1 of packed QArray at path {path!r} "
                        f"when pad_last={node.pad_last} or block_size={block_size}"
                    )
                    raise ValueError(msg)
                return

            n_shards: int | None
            if eff_mesh is not None:
                n_shards = _mesh_axis_size(last_spec, eff_mesh, path=path)
                if n_shards == 1:
                    return
            else:
                n_shards = None

            if node.pad_last > 0:
                msg = (
                    f"Cannot shard packed QArray at path {path!r} along axis=-1 when pad_last={node.pad_last} > 0 "
                    f"(spec={pspec})"
                )
                raise ValueError(msg)

            if block_size is not None:
                if n_shards is None:
                    msg = (
                        f"Validating packed QArray at path {path!r} sharded on blocked axis=-1 requires "
                        "NamedSharding or an explicit mesh="
                    )
                    raise ValueError(msg)
                lanes = lanes_per_byte(node.encoding.format.bits)
                packed_last = node.values.shape[-1]
                if (
                    packed_last % n_shards != 0
                    or ((packed_last // n_shards) * lanes) % block_size != 0
                ):
                    msg = (
                        f"Packed QArray at path {path!r} sharded along blocked axis=-1 has non-divisible shard width: "
                        f"packed_last={packed_last}, n_shards={n_shards}, lanes={lanes}, block_size={block_size}"
                    )
                    raise ValueError(msg)
            return

        if node is None:
            return
        children_with_path, treedef = jtu.tree_flatten_with_path(
            node, is_leaf=lambda x: x is not node
        )
        if treedef == _LEAF_TREEDEF:
            return
        if sh is None or isinstance(
            sh, (jax.sharding.NamedSharding, jax.sharding.PartitionSpec)
        ):
            for sub_kp, child in children_with_path:
                _walk(child, sh, (*key_path, *sub_kp))
            return
        child_shardings = treedef.flatten_up_to(sh)
        for (sub_kp, child), child_sh in zip(
            children_with_path, child_shardings, strict=True
        ):
            _walk(child, child_sh, (*key_path, *sub_kp))

    _walk(tree, shardings, ())


__all__ = [
    "QArray",
    "pack_tree",
    "quantize",
    "unpack_tree",
    "validate_sharding",
]
