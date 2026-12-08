"""Canonical PyTree path codec, segment-aware glob matching, recursive walker, and PRNG key derivation."""

from __future__ import annotations

from collections.abc import Callable, Iterator
import fnmatch
import hashlib
import struct
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np

from lignax.errors import format_key_path as key_path_to_str
from lignax.qarray import QArray
from lignax.quantizer import (
    DynamicQuantizer,
    FakeQuantized,
    LearnedQuantizer,
    StaticQuantizer,
)
from lignax.rounding import _is_real_float_dtype

if TYPE_CHECKING:
    from jax import Array

ATOMIC_NODE_TYPES: tuple[type[Any], ...] = (
    FakeQuantized,
    QArray,
    DynamicQuantizer,
    StaticQuantizer,
    LearnedQuantizer,
)

_LEAF_TREEDEF = jtu.tree_structure(0)
_EXACT_DIRECT_LEAF_TYPES: tuple[type[Any], ...] = (
    jax.ShapeDtypeStruct,
    np.ndarray,
    int,
    float,
    bool,
    str,
    bytes,
)


def is_atomic_node(node: Any) -> bool:
    """Return True if ``node`` is a Layer 2 atomic PyTree node."""
    return isinstance(node, ATOMIC_NODE_TYPES)


def _is_direct_leaf(node: Any) -> bool:
    return (
        node is None
        or is_atomic_node(node)
        or isinstance(node, (jax.Array, np.generic))
        or type(node) in _EXACT_DIRECT_LEAF_TYPES
    )


def _is_real_float_leaf(leaf: Any, *, allow_abstract: bool = True) -> bool:
    allowed: tuple[type[Any], ...] = (
        (jax.Array, jax.ShapeDtypeStruct, np.ndarray)
        if allow_abstract
        else (jax.Array, np.ndarray)
    )
    return isinstance(leaf, allowed) and _is_real_float_dtype(leaf.dtype)


def split_unescaped_dots(text: str) -> tuple[str, ...]:
    """Split ``text`` only on unescaped ``.`` separators."""
    if text == "":
        return ()
    if "\\" not in text:
        return tuple(text.split("."))
    segments: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            buf.append(ch)
            buf.append(text[i + 1])
            i += 2
        elif ch == ".":
            segments.append("".join(buf))
            buf.clear()
            i += 1
        else:
            buf.append(ch)
            i += 1
    segments.append("".join(buf))
    return tuple(segments)


def _segment_matches(seg: str, pseg: str) -> bool:
    if pseg == "*":
        return True
    if "*" in pseg or "?" in pseg or "[" in pseg:
        return fnmatch.fnmatchcase(seg, pseg)
    return seg == pseg


def match_glob(path: str, pattern: str) -> bool:
    """Segment-aware glob matching splitting only on unescaped dots.

    ``**`` matches zero or more segments, ``*`` matches one segment, and
    intra-segment wildcards delegate to ``fnmatch.fnmatchcase``.
    """
    path_segs = split_unescaped_dots(path)
    pat_segs = split_unescaped_dots(pattern)
    m = len(pat_segs)
    n = len(path_segs)
    pi = 0
    si = 0
    star_pi = -1
    star_si = -1
    while si < n:
        if pi < m and pat_segs[pi] == "**":
            star_pi = pi
            star_si = si
            pi += 1
        elif pi < m and _segment_matches(path_segs[si], pat_segs[pi]):
            pi += 1
            si += 1
        elif star_pi != -1:
            star_si += 1
            si = star_si
            pi = star_pi + 1
        else:
            return False
    while pi < m and pat_segs[pi] == "**":
        pi += 1
    return pi == m


def iter_tree_leaves(
    tree: Any,
) -> Iterator[tuple[tuple[Any, ...], str, Any, tuple[Any, ...]]]:
    """Walk a PyTree one level at a time, treating Layer 2 nodes as atomic and tracking ancestors."""

    def _walk(
        node: Any, key_path: tuple[Any, ...], path: str, ancestors: tuple[Any, ...]
    ) -> Iterator[tuple[tuple[Any, ...], str, Any, tuple[Any, ...]]]:
        if _is_direct_leaf(node):
            yield key_path, path, node, ancestors
            return
        children_with_path, treedef = jtu.tree_flatten_with_path(
            node, is_leaf=lambda x: x is not node
        )
        if treedef == _LEAF_TREEDEF:
            yield key_path, path, node, ancestors
            return
        next_ancestors = (*ancestors, node)
        has_prefix = bool(key_path)
        for sub_kp, child in children_with_path:
            sub_str = key_path_to_str(sub_kp)
            child_path = f"{path}.{sub_str}" if has_prefix else sub_str
            yield from _walk(child, (*key_path, *sub_kp), child_path, next_ancestors)

    yield from _walk(tree, (), "", ())


def map_tree_leaves(
    tree: Any,
    fn: Callable[[tuple[Any, ...], str, Any, tuple[Any, ...]], Any],
) -> Any:
    """Single-level recursive PyTree rewrite preserving structure (including empty containers) and atomic Layer 2 nodes."""

    def _rewrite(
        node: Any, key_path: tuple[Any, ...], path: str, ancestors: tuple[Any, ...]
    ) -> Any:
        if _is_direct_leaf(node):
            return fn(key_path, path, node, ancestors)
        children_with_path, treedef = jtu.tree_flatten_with_path(
            node, is_leaf=lambda x: x is not node
        )
        if treedef == _LEAF_TREEDEF:
            return fn(key_path, path, node, ancestors)
        next_ancestors = (*ancestors, node)
        has_prefix = bool(key_path)
        new_children = [
            _rewrite(
                child,
                (*key_path, *sub_kp),
                f"{path}.{key_path_to_str(sub_kp)}"
                if has_prefix
                else key_path_to_str(sub_kp),
                next_ancestors,
            )
            for sub_kp, child in children_with_path
        ]
        return jtu.tree_unflatten(treedef, new_children)

    return _rewrite(tree, (), "", ())


def _validate_axis_tuple(axes: Any, *, prefix: str, str_hint: str) -> tuple[str, ...]:
    if isinstance(axes, str):
        msg = f"{prefix} {str_hint}, not a bare str"
        raise TypeError(msg)
    if not isinstance(axes, tuple) or not all(isinstance(ax, str) for ax in axes):
        msg = f"{prefix} a tuple[str, ...], got {axes!r}"
        raise TypeError(msg)
    return axes


def validate_partition_axes_arg(partition_axes: Any) -> None:
    """Eagerly validate non-callable partition_axes arguments."""
    if partition_axes is None or callable(partition_axes):
        return
    _validate_axis_tuple(
        partition_axes,
        prefix="partition_axes must be",
        str_hint="a tuple of axis names or a callable returning one",
    )


def derive_leaf_key(
    key: Array,
    canonical_path: str,
    *,
    weight: Any = None,
    layer_index: int | Array | None = None,
    partition_axes: tuple[str, ...]
    | Callable[[str, Any], tuple[str, ...]]
    | None = None,
) -> Array:
    """Derive a cross-process deterministic per-leaf PRNG key via 64-bit blake2b path folding."""
    validate_partition_axes_arg(partition_axes)
    if isinstance(layer_index, bool):
        msg = "layer_index must be an int or integer Array, not bool"
        raise TypeError(msg)

    digest = hashlib.blake2b(canonical_path.encode("utf-8"), digest_size=8).digest()
    w0, w1 = struct.unpack("<II", digest)
    k = jax.random.fold_in(jax.random.fold_in(key, jnp.uint32(w0)), jnp.uint32(w1))
    if layer_index is not None:
        k = jax.random.fold_in(k, layer_index)

    if partition_axes is not None:
        if callable(partition_axes):
            axes = _validate_axis_tuple(
                partition_axes(canonical_path, weight),
                prefix="partition_axes selector must return",
                str_hint="a tuple of axis names",
            )
        else:
            axes = partition_axes
        for ax in axes:
            k = jax.random.fold_in(k, jax.lax.axis_index(ax))

    return k


__all__ = [
    "ATOMIC_NODE_TYPES",
    "derive_leaf_key",
    "is_atomic_node",
    "iter_tree_leaves",
    "key_path_to_str",
    "map_tree_leaves",
    "match_glob",
    "split_unescaped_dots",
    "validate_partition_axes_arg",
]
