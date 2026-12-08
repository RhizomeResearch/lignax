"""Canonical PyTree path codec, segment-aware glob matching, recursive walker, and PRNG key derivation."""

from __future__ import annotations

from collections.abc import Callable, Iterator
import fnmatch
import functools
import hashlib
import struct
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import jax.tree_util as jtu

from lignax.errors import format_key_path as key_path_to_str
from lignax.qarray import QArray
from lignax.quantizer import (
    DynamicQuantizer,
    FakeQuantized,
    LearnedQuantizer,
    StaticQuantizer,
)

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


def is_atomic_node(node: Any) -> bool:
    """Return True if ``node`` is a Layer 2 atomic PyTree node."""
    return isinstance(node, ATOMIC_NODE_TYPES)


def split_unescaped_dots(text: str) -> tuple[str, ...]:
    """Split ``text`` only on unescaped ``.`` separators."""
    if text == "":
        return ()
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


def match_glob(path: str, pattern: str) -> bool:
    """Segment-aware glob matching splitting only on unescaped dots.

    ``**`` matches zero or more segments, ``*`` matches one segment, and
    intra-segment wildcards delegate to ``fnmatch.fnmatchcase``.
    """
    path_segs = split_unescaped_dots(path)
    pat_segs = split_unescaped_dots(pattern)

    @functools.cache
    def _dp(pi: int, si: int) -> bool:
        if pi == len(pat_segs):
            return si == len(path_segs)
        pseg = pat_segs[pi]
        if pseg == "**":
            if _dp(pi + 1, si):
                return True
            if si < len(path_segs):
                return _dp(pi, si + 1)
            return False
        if si == len(path_segs):
            return False
        if pseg == "*":
            return _dp(pi + 1, si + 1)
        if fnmatch.fnmatchcase(path_segs[si], pseg):
            return _dp(pi + 1, si + 1)
        return False

    return _dp(0, 0)


def iter_tree_leaves(
    tree: Any,
) -> Iterator[tuple[tuple[Any, ...], str, Any, tuple[Any, ...]]]:
    """Walk a PyTree one level at a time, treating Layer 2 nodes as atomic and tracking ancestors."""

    def _walk(
        node: Any, key_path: tuple[Any, ...], ancestors: tuple[Any, ...]
    ) -> Iterator[tuple[tuple[Any, ...], str, Any, tuple[Any, ...]]]:
        if is_atomic_node(node) or node is None:
            yield key_path, key_path_to_str(key_path), node, ancestors
            return
        children_with_path, treedef = jtu.tree_flatten_with_path(
            node, is_leaf=lambda x: x is not node
        )
        if treedef == _LEAF_TREEDEF:
            yield key_path, key_path_to_str(key_path), node, ancestors
            return
        next_ancestors = (*ancestors, node)
        for sub_kp, child in children_with_path:
            yield from _walk(child, (*key_path, *sub_kp), next_ancestors)

    yield from _walk(tree, (), ())


def map_tree_leaves(
    tree: Any,
    fn: Callable[[tuple[Any, ...], str, Any, tuple[Any, ...]], Any],
) -> Any:
    """Single-level recursive PyTree rewrite preserving structure (including empty containers) and atomic Layer 2 nodes."""

    def _rewrite(
        node: Any, key_path: tuple[Any, ...], ancestors: tuple[Any, ...]
    ) -> Any:
        if is_atomic_node(node) or node is None:
            return fn(key_path, key_path_to_str(key_path), node, ancestors)
        children_with_path, treedef = jtu.tree_flatten_with_path(
            node, is_leaf=lambda x: x is not node
        )
        if treedef == _LEAF_TREEDEF:
            return fn(key_path, key_path_to_str(key_path), node, ancestors)
        next_ancestors = (*ancestors, node)
        new_children = [
            _rewrite(child, (*key_path, *sub_kp), next_ancestors)
            for sub_kp, child in children_with_path
        ]
        return jtu.tree_unflatten(treedef, new_children)

    return _rewrite(tree, (), ())


def validate_partition_axes_arg(partition_axes: Any) -> None:
    """Eagerly validate non-callable partition_axes arguments."""
    if partition_axes is None or callable(partition_axes):
        return
    if isinstance(partition_axes, str):
        msg = "partition_axes must be a tuple of axis names or a callable returning one, not a bare str"
        raise TypeError(msg)
    if not isinstance(partition_axes, tuple) or not all(
        isinstance(ax, str) for ax in partition_axes
    ):
        msg = f"partition_axes must be a tuple[str, ...], got {partition_axes!r}"
        raise TypeError(msg)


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
            axes = partition_axes(canonical_path, weight)
            if isinstance(axes, str):
                msg = "partition_axes selector must return a tuple of axis names, not a bare str"
                raise TypeError(msg)
            if not isinstance(axes, tuple) or not all(
                isinstance(ax, str) for ax in axes
            ):
                msg = f"partition_axes selector must return a tuple[str, ...], got {axes!r}"
                raise TypeError(msg)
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
