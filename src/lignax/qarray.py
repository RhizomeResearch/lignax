"""QArray PyTree container, quantize constructor, tree packing, and sharding validator."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import jax
import jax.core
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np

from lignax import export_ops, numerics
from lignax.errors import (
    PartitionedNodeError,
    _NoDirectOpsMixin,
    _safe_getattr,
    format_key_path,
)
from lignax.formats import IntFormat, _widen_codes, lanes_per_byte
from lignax.packing import (
    _unpack_for_decode,
    _unpacked_shape,
    pack_values,
    unpack_values,
)
from lignax.rounding import _check_real_floating
from lignax.spec import (
    Block,
    Block2D,
    Encoding,
    QSpec,
    Tensor,
    normalize_float_dtype_name,
)

if TYPE_CHECKING:
    from jax import Array
    from jax.typing import ArrayLike, DTypeLike

_LEAF_TREEDEF = jtu.tree_structure(0)
_QArrayAux = tuple[Encoding, str, bool, int, tuple[int, ...]]


@dataclass(frozen=True, eq=False)
class QArray(_NoDirectOpsMixin):
    """Frozen quantized tensor PyTree node with native ml_dtypes storage and explicit checkpoint packing."""

    _op_error_hint: ClassVar[str] = (
        "Call lignax.resolve(model), qarray.dequantize(), or "
        "lignax.compute.linear / lignax.compute.dot_general instead."
    )

    values: Any
    scale: Any
    zero_point: Any
    global_scale: Any
    encoding: Encoding
    compute_dtype: str
    packed: bool = False
    pad_last: int = 0
    unpacked_tail_shape: tuple[int, ...] = ()

    def _check_integrity(self, *, path: str = "") -> None:
        missing: list[str] = []
        if self.values is None:
            missing.append("values")
        if self.scale is None:
            missing.append("scale")
        if self.encoding is None:
            missing.append("encoding")
            raise PartitionedNodeError(path, "QArray", tuple(missing))
        if not isinstance(self.encoding, Encoding):
            msg = f"QArray.encoding must be an Encoding, got {type(self.encoding).__name__}"
            raise TypeError(msg)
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
        unpacked_tail_shape: tuple[int, ...] = (),
    ) -> QArray:
        """Validating constructor checking child presence, pad_last bounds, and Encoding.layout."""
        if not isinstance(encoding, Encoding):
            msg = f"encoding must be an Encoding, got {type(encoding).__name__}"
            raise ValueError(msg)
        compute_dtype_name = normalize_float_dtype_name(compute_dtype)
        if type(packed) is not bool:
            msg = f"packed must be a bool, got {packed!r}"
            raise ValueError(msg)
        if type(pad_last) is not int:
            msg = f"pad_last must be an int, got {pad_last!r}"
            raise ValueError(msg)
        if type(unpacked_tail_shape) is not tuple or (
            not packed and unpacked_tail_shape
        ):
            raise ValueError(
                "unpacked_tail_shape must be a tuple, empty for unpacked values"
            )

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

        numerics._validate_external_scales(encoding, zero_point, global_scale)

        val_shape = tuple(values.shape)
        if packed:
            if encoding.format.bits > 4:
                msg = f"packed=True is only valid for formats with bits <= 4, got {encoding.format.name!r}"
                raise ValueError(msg)
            logical_shape = _unpacked_shape(
                val_shape,
                encoding.format,
                pad_last,
                unpacked_tail_shape,
                row_ndim=encoding.row_ndim,
            )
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
            if tuple(leaf.shape) != tuple(
                expected_sds.shape
            ) or leaf.dtype != jnp.dtype(expected_sds.dtype):
                msg = (
                    f"QArray.{field_name} mismatch: got shape={tuple(leaf.shape)}, dtype={leaf.dtype}; "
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
            unpacked_tail_shape=unpacked_tail_shape,
        )

    @property
    def logical_shape(self) -> tuple[int, ...]:
        self._check_integrity()
        if not self.packed:
            return tuple(self.values.shape)
        return _unpacked_shape(
            self.values.shape,
            self.encoding.format,
            self.pad_last,
            self.unpacked_tail_shape,
            row_ndim=self.encoding.row_ndim,
        )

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
        """Pack sub-byte values into uint8 lanes within each encoded row."""
        self._check_integrity()
        if self.packed:
            return self
        values = self.values
        tail = ()
        if self.encoding.row_ndim > 1:
            layout, _, _, tail = self.encoding._values_layout(values.shape, packed=True)
            values = values.reshape((*layout.shape[:-1], math.prod(tail)))
        packed_vals, did_pack, pad_last = pack_values(values, self.encoding.format)
        if not did_pack:
            return self
        return replace(
            self,
            values=packed_vals,
            packed=True,
            pad_last=pad_last,
            unpacked_tail_shape=tail,
        )

    def _unpacked_values(self, *, for_decode: bool) -> Array:
        if not self.packed:
            return self.values
        unpack = _unpack_for_decode if for_decode else unpack_values
        codes = unpack(self.values, self.encoding.format, self.pad_last)
        return (
            codes.reshape(self.logical_shape) if self.encoding.row_ndim > 1 else codes
        )

    def unpack(self) -> QArray:
        """Unpack uint8 lanes back to live native ml_dtypes codes (idempotent)."""
        self._check_integrity()
        if not self.packed:
            return self
        return replace(
            self,
            values=self._unpacked_values(for_decode=False),
            packed=False,
            pad_last=0,
            unpacked_tail_shape=(),
        )

    def dequantize(self, dtype: DTypeLike | None = None) -> Array:
        """Dequantize to floating array with stop_gradient on all stored leaves."""
        self._check_integrity()
        out_dtype_name = normalize_float_dtype_name(
            self.compute_dtype if dtype is None else dtype
        )
        mode = export_ops._get_lowering_state().mode
        v = self._unpacked_values(for_decode=mode == "default")
        if all(type(d) is int for d in v.shape) and math.prod(v.shape) == 0:
            return jnp.empty(v.shape, dtype=jnp.dtype(out_dtype_name))

        encoding = self.encoding
        s, zp, gs = self.scale, self.zero_point, self.global_scale
        if mode == "qdq":
            if not isinstance(v, jax.core.Tracer):
                msg = (
                    "QArray.dequantize() under lowering_context(mode='qdq') requires "
                    "QArray.values to be a JAX Tracer (lift QArray.values as a traced "
                    "input, e.g. via jax2onnx.StateInput(..., overridable=False)) so "
                    "weights are not constant-folded"
                )
                raise ValueError(msg)
        else:
            v, s, zp, gs = jax.lax.stop_gradient((v, s, zp, gs))
            if self.packed and v.dtype != jnp.dtype(encoding.format.native_dtype):
                # Packed two-bit lanes already have their logical shape. Match
                # the temporary byte dtype without carrying the packing layout.
                encoding = replace(
                    encoding,
                    format=IntFormat(8, signed=v.dtype == jnp.int8),
                    row_ndim=1,
                )
                if zp is not None:
                    zp = _widen_codes(zp).astype(v.dtype)

        prepared = export_ops._prepare_onnx_lowering(
            encoding, tuple(v.shape), s, zp, rounding="nearest", is_activation=False
        )
        if prepared is not None:
            s_onnx, zp_onnx, axis, block_size = prepared
            return export_ops.dequantize_linear(
                v,
                s_onnx,
                zp_onnx,
                axis=axis,
                block_size=block_size,
                out_dtype=out_dtype_name,
            )
        if mode == "qdq":
            msg = (
                f"QArray with encoding={encoding} and shape={tuple(v.shape)} "
                "is not eligible for ONNX Q/DQ lowering under mode='qdq'"
            )
            raise ValueError(msg)
        return numerics.dequantize(
            v,
            s,
            zp,
            encoding=encoding,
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


def _qarray_flatten_with_keys(
    node: QArray,
) -> tuple[list[tuple[jtu.GetAttrKey, Any]], _QArrayAux]:
    children, aux = _qarray_flatten(node)
    keys = [jtu.GetAttrKey("values"), jtu.GetAttrKey("scale")]
    if not node.encoding.scales[0].symmetric:
        keys.append(jtu.GetAttrKey("zero_point"))
    if len(node.encoding.scales) == 2:
        keys.append(jtu.GetAttrKey("global_scale"))
    return list(zip(keys, children, strict=True)), aux


def _qarray_flatten(node: QArray) -> tuple[list[Any], _QArrayAux]:
    children = [node.values, node.scale]
    if not node.encoding.scales[0].symmetric:
        children.append(node.zero_point)
    if len(node.encoding.scales) == 2:
        children.append(node.global_scale)
    aux = (
        node.encoding,
        node.compute_dtype,
        node.packed,
        node.pad_last,
        node.unpacked_tail_shape,
    )
    return children, aux


def _qarray_unflatten(
    aux: _QArrayAux,
    children: Any,
) -> QArray:
    encoding, compute_dtype, packed, pad_last, tail = aux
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
        unpacked_tail_shape=tail,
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
    _check_real_floating(x, name="x")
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


def gather(
    table: QArray,
    token_ids: ArrayLike,
    *,
    mode: Literal["fill", "checked"] = "fill",
    out_sharding: jax.sharding.NamedSharding | jax.sharding.PartitionSpec | None = None,
) -> Array:
    """Look up rows of a frozen (vocabulary, features) table before decoding.

    The result has shape ``token_ids.shape + (features,)`` and the table's
    compute dtype, which must support NaNs. Out-of-range and negative IDs
    yield NaN rows. To report errors as well, use ``mode="checked"`` and apply ``checkify.checkify``
    before staging. Only ordinary last-axis storage is supported.
    """
    if not isinstance(table, QArray):
        raise TypeError("gather requires a QArray table")
    if mode not in ("fill", "checked"):
        raise ValueError("gather mode must be 'fill' or 'checked'")
    if export_ops._get_lowering_state().mode != "default":
        raise ValueError("Quantized gather does not support ONNX export")
    shape = table.logical_shape
    if len(shape) != 2 or min(shape) <= 0 or table.encoding.row_ndim != 1:
        raise ValueError("gather requires a nonempty rank-two table with row_ndim=1")
    if jnp.dtype(table.compute_dtype) == jnp.float4_e2m1fn:
        raise ValueError("gather requires a compute dtype that can represent NaN")
    vocab, features = shape
    # Keep out-of-bounds host IDs out of range when JAX narrows to 32 bits.
    if type(token_ids) is int and not 0 <= token_ids < vocab:
        token_ids = -1
    elif (
        isinstance(token_ids, (np.integer, np.ndarray))
        and token_ids.dtype.kind in "iu"
        and token_ids.dtype.itemsize > 4
        and not jax.config.x64_enabled
    ):
        token_ids = np.clip(
            token_ids, -1 if token_ids.dtype.kind == "i" else 0, vocab
        ).astype(np.int32)
    ids = jnp.asarray(token_ids)
    if not jnp.issubdtype(ids.dtype, jnp.integer):
        raise TypeError("token_ids must be an integer array")
    result_shape = (*ids.shape, features)
    explicit = jax.sharding.get_abstract_mesh().explicit_axes

    def place(values: Array) -> Array:
        if out_sharding is not None and not explicit:
            return jax.lax.with_sharding_constraint(
                values.reshape(result_shape), out_sharding
            )
        return jnp.reshape(values, result_shape, out_sharding=out_sharding)

    if ids.size == 0:
        return place(jnp.empty(result_shape, table.compute_dtype))
    # Promote narrow IDs before comparing to V. Preserve the full unsigned range.
    if ids.dtype.itemsize < 4:
        ids = _widen_codes(ids).astype(jnp.int32)
    invalid = (ids < 0) | (ids >= vocab)
    if mode == "checked":
        from jax.experimental import checkify

        checkify.check(~jnp.any(invalid), "token_ids outside the vocabulary")
    # Keep token axes intact, including a sharded sequence dimension.
    indices = jnp.atleast_1d(jnp.where(invalid, 0, ids))
    gran = table.encoding.scales[0].granularity
    group = 1
    if isinstance(gran, Block2D):
        group = gran.sizes[gran.axes.index(-2)]
        gran = Block(-1, gran.sizes[gran.axes.index(-1)])
    elif isinstance(gran, Block) and gran.axis == -2:
        group = gran.size
        # Each selected row now has its own broadcastable scale and zero point.
        gran = Tensor()

    def select(buffer: Array, rows: Array) -> Array:
        buffer = jnp.asarray(buffer)
        row_sharding = None
        if explicit:
            token_spec = jax.typeof(rows).sharding.spec
            feature_axis = jax.typeof(buffer).sharding.spec[-1]
            # Independent feature shards can stay local through unpacking and
            # decoding. A mesh axis already used by the IDs cannot be reused.
            if feature_axis is not None and not set(
                jtu.tree_leaves(feature_axis)
            ).isdisjoint(jtu.tree_leaves(tuple(token_spec))):
                feature_axis = None
            row_sharding = jax.sharding.PartitionSpec(*token_spec, feature_axis)
        return (
            jax.lax.stop_gradient(buffer)
            .at[rows]
            .get(wrap_negative_indices=False, out_sharding=row_sharding)
        )

    groups = indices if group == 1 else indices // group

    def parameters(buffer: Array) -> Array:
        if buffer.shape[0] == 1:
            return jax.lax.stop_gradient(buffer)
        return select(buffer, groups)

    codes = select(table.values, indices)
    if table.packed:
        codes = _unpack_for_decode(codes, table.encoding.format, table.pad_last)
    decoded = numerics._decode(
        codes,
        parameters(table.scale),
        None if table.zero_point is None else parameters(table.zero_point),
        None if table.global_scale is None else parameters(table.global_scale),
        table.encoding,
        table.compute_dtype,
        gran,
    )
    return place(jnp.where(invalid[..., None], jnp.nan, decoded))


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


def _validate_row_sharding(
    sharding: jax.sharding.NamedSharding | jax.sharding.PartitionSpec | None,
    shape: tuple[int, ...],
    prefix_ndim: int,
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None,
    path: str,
) -> None:
    if sharding is None:
        return
    if isinstance(sharding, jax.sharding.NamedSharding):
        mesh = sharding.mesh
        sharding = sharding.spec
    for axis, spec in enumerate(sharding):
        if spec is None:
            continue
        if axis >= prefix_ndim:
            raise ValueError(
                f"Cannot shard a flattened row at path {path!r}, axis {axis}"
            )
        if spec is jax.sharding.PartitionSpec.UNCONSTRAINED or mesh is None:
            continue
        if shape[axis] % _mesh_axis_size(spec, mesh, path=path):
            raise ValueError(
                f"Non-divisible shard at path {path!r}, axis {axis}, shape {shape}"
            )


def validate_sharding(
    tree: Any,
    shardings: Any,
    *,
    mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None = None,
) -> None:
    """Reject shards splitting packed rows or incompatible last-axis groups before shard_map."""

    def _walk(node: Any, sh: Any, key_path: tuple[Any, ...]) -> None:
        if isinstance(node, QArray):
            path = format_key_path(key_path)
            node._check_integrity(path=path)
            if isinstance(sh, QArray):
                child_specs = [("values", sh.values), ("scale", sh.scale)]
                if not node.encoding.scales[0].symmetric:
                    child_specs.append(("zero_point", sh.zero_point))
                if len(node.encoding.scales) == 2:
                    child_specs.append(("global_scale", sh.global_scale))
                for field_name, child_sh in child_specs:
                    _validate_sharding_spec_obj(
                        child_sh,
                        path=f"{path}.{field_name}" if path else field_name,
                    )
                    if node.packed and node.encoding.row_ndim > 1:
                        _validate_row_sharding(
                            child_sh,
                            getattr(node, field_name).shape,
                            node.values.ndim - 1,
                            mesh,
                            f"{path}.{field_name}",
                        )
                val_sharding = sh.values
            else:
                _validate_sharding_spec_obj(sh, path=path)
                if node.packed and node.encoding.row_ndim > 1:
                    _validate_row_sharding(
                        sh, node.values.shape, node.values.ndim - 1, mesh, path
                    )
                val_sharding = sh

            if not node.packed or val_sharding is None or node.encoding.row_ndim > 1:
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
    "gather",
    "pack_tree",
    "quantize",
    "unpack_tree",
    "validate_sharding",
]
