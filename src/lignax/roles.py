"""Semantic leaf roles and standalone trainability/weight-decay masks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax.tree_util as jtu

from lignax.paths import _combine_pair, _is_direct_leaf, _is_real_float_leaf
from lignax.qarray import QArray
from lignax.quantizer import (
    DynamicQuantizer,
    FakeQuantized,
    LearnedQuantizer,
    StaticQuantizer,
)

ROLE_LATENT_WEIGHT = "latent_weight"
ROLE_QUANT_SCALE = "quant.scale"
ROLE_QUANT_ZERO_POINT = "quant.zero_point"
ROLE_QUANT_FROZEN = "quant.frozen"

_NO_DECAY_ROLES: frozenset[str] = frozenset(
    {ROLE_QUANT_FROZEN, ROLE_QUANT_SCALE, ROLE_QUANT_ZERO_POINT}
)
_LEAF_TREEDEF = jtu.tree_structure(0)


def leaf_roles(node: Any) -> dict[str, str]:
    """Return a mapping of non-None direct leaf GetAttrKey field names to semantic role strings."""
    if isinstance(node, FakeQuantized):
        return {"weight": ROLE_LATENT_WEIGHT} if node.weight is not None else {}

    if isinstance(node, QArray):
        out: dict[str, str] = {}
        if node.values is not None:
            out["values"] = ROLE_QUANT_FROZEN
        if node.scale is not None:
            out["scale"] = ROLE_QUANT_FROZEN
        if not node.encoding.scales[0].symmetric and node.zero_point is not None:
            out["zero_point"] = ROLE_QUANT_FROZEN
        if len(node.encoding.scales) == 2 and node.global_scale is not None:
            out["global_scale"] = ROLE_QUANT_FROZEN
        return out

    if isinstance(node, StaticQuantizer):
        out = {}
        if node.scale is not None:
            out["scale"] = ROLE_QUANT_FROZEN
        if not node.spec.encoding.scales[0].symmetric and node.zero_point is not None:
            out["zero_point"] = ROLE_QUANT_FROZEN
        if len(node.spec.encoding.scales) == 2 and node.global_scale is not None:
            out["global_scale"] = ROLE_QUANT_FROZEN
        return out

    if isinstance(node, LearnedQuantizer):
        out = {}
        if node.base_scale is not None:
            out["base_scale"] = ROLE_QUANT_FROZEN
        if node.raw_scale is not None:
            out["raw_scale"] = ROLE_QUANT_SCALE
        if (
            not node.spec.encoding.scales[0].symmetric
            and node.raw_zero_point is not None
        ):
            out["raw_zero_point"] = ROLE_QUANT_ZERO_POINT
        return out

    if getattr(type(node), "_lignax_frozen_stat_node", False):
        children_with_path, _ = jtu.tree_flatten_with_path(
            node, is_leaf=lambda x: x is not node
        )
        return {
            kp[0].name: ROLE_QUANT_FROZEN
            for kp, child in children_with_path
            if child is not None and len(kp) == 1 and isinstance(kp[0], jtu.GetAttrKey)
        }

    return {}


def _map_frozen_stat_subtree(
    node: Any,
    leaf_fn: Callable[[Any, str | None], Any],
) -> Any:
    if node is None:
        return None
    if _is_direct_leaf(node):
        return leaf_fn(node, ROLE_QUANT_FROZEN)
    children, treedef = jtu.tree_flatten(node, is_leaf=lambda x: x is not node)
    if treedef == _LEAF_TREEDEF:
        return leaf_fn(node, ROLE_QUANT_FROZEN)
    return jtu.tree_unflatten(
        treedef, [_map_frozen_stat_subtree(child, leaf_fn) for child in children]
    )


def _map_tree_with_roles(
    node: Any,
    leaf_fn: Callable[[Any, str | None], Any],
) -> Any:
    """Single-pass role-aware PyTree transform preserving None children and empty containers."""
    if node is None:
        return None

    if isinstance(node, QArray):
        return QArray(
            values=leaf_fn(node.values, ROLE_QUANT_FROZEN)
            if node.values is not None
            else None,
            scale=leaf_fn(node.scale, ROLE_QUANT_FROZEN)
            if node.scale is not None
            else None,
            zero_point=(
                leaf_fn(node.zero_point, ROLE_QUANT_FROZEN)
                if (
                    not node.encoding.scales[0].symmetric
                    and node.zero_point is not None
                )
                else None
            ),
            global_scale=(
                leaf_fn(node.global_scale, ROLE_QUANT_FROZEN)
                if (len(node.encoding.scales) == 2 and node.global_scale is not None)
                else None
            ),
            encoding=node.encoding,
            compute_dtype=node.compute_dtype,
            packed=node.packed,
            pad_last=node.pad_last,
            unpacked_tail_shape=node.unpacked_tail_shape,
        )

    if isinstance(node, StaticQuantizer):
        return StaticQuantizer(
            scale=leaf_fn(node.scale, ROLE_QUANT_FROZEN)
            if node.scale is not None
            else None,
            zero_point=(
                leaf_fn(node.zero_point, ROLE_QUANT_FROZEN)
                if (
                    not node.spec.encoding.scales[0].symmetric
                    and node.zero_point is not None
                )
                else None
            ),
            global_scale=(
                leaf_fn(node.global_scale, ROLE_QUANT_FROZEN)
                if (
                    len(node.spec.encoding.scales) == 2
                    and node.global_scale is not None
                )
                else None
            ),
            spec=node.spec,
        )

    if isinstance(node, LearnedQuantizer):
        return LearnedQuantizer(
            base_scale=leaf_fn(node.base_scale, ROLE_QUANT_FROZEN)
            if node.base_scale is not None
            else None,
            raw_scale=leaf_fn(node.raw_scale, ROLE_QUANT_SCALE)
            if node.raw_scale is not None
            else None,
            raw_zero_point=(
                leaf_fn(node.raw_zero_point, ROLE_QUANT_ZERO_POINT)
                if (
                    not node.spec.encoding.scales[0].symmetric
                    and node.raw_zero_point is not None
                )
                else None
            ),
            spec=node.spec,
        )

    if isinstance(node, DynamicQuantizer):
        return node

    if isinstance(node, FakeQuantized):
        return FakeQuantized(
            weight=leaf_fn(node.weight, ROLE_LATENT_WEIGHT)
            if node.weight is not None
            else None,
            quantizer=_map_tree_with_roles(node.quantizer, leaf_fn)
            if node.quantizer is not None
            else None,
            compute_dtype=node.compute_dtype,
        )

    if getattr(type(node), "_lignax_frozen_stat_node", False):
        return _map_frozen_stat_subtree(node, leaf_fn)

    if _is_direct_leaf(node):
        return leaf_fn(node, None)

    children, treedef = jtu.tree_flatten(node, is_leaf=lambda x: x is not node)
    if treedef == _LEAF_TREEDEF:
        return leaf_fn(node, None)
    return jtu.tree_unflatten(
        treedef, [_map_tree_with_roles(child, leaf_fn) for child in children]
    )


def roles(model: Any) -> Any:
    """Return a PyTree matching ``model``'s structure with plain string role (or None) leaves.

    Exempt from Whole-Node Integrity: preserves ``None`` children as ``None`` and preserves
    empty containers/stateless PyTree nodes so partitioned slices retain identical treedefs.
    """
    return _map_tree_with_roles(model, lambda _leaf, role: role)


def trainable_mask(model: Any) -> Any:
    """Return a PyTree mask (True for trainable real float leaves, False for frozen/non-float, None preserved)."""

    def _mask_leaf(leaf: Any, role: str | None) -> bool:
        if role == ROLE_QUANT_FROZEN:
            return False
        return _is_real_float_leaf(leaf)

    return _map_tree_with_roles(model, _mask_leaf)


def decay_mask(model: Any, *, min_ndim: int = 2, decay_latent: bool = True) -> Any:
    """Return an Optax-compatible weight-decay mask (False for quant scale/frozen leaves and < min_ndim, None preserved)."""
    if type(min_ndim) is not int or min_ndim < 0:
        msg = f"min_ndim must be a non-negative int, got {min_ndim!r}"
        raise ValueError(msg)
    if type(decay_latent) is not bool:
        msg = f"decay_latent must be a bool, got {decay_latent!r}"
        raise ValueError(msg)

    def _mask_leaf(leaf: Any, role: str | None) -> bool:
        if role in _NO_DECAY_ROLES:
            return False
        if not decay_latent and role == ROLE_LATENT_WEIGHT:
            return False
        return _is_real_float_leaf(leaf) and len(leaf.shape) >= min_ndim

    return _map_tree_with_roles(model, _mask_leaf)


def partition(model: Any, mask: Any = None) -> tuple[Any, Any]:
    """Partition ``model`` into ``(trainable, frozen)`` PyTrees using ``mask`` (defaulting to ``trainable_mask``)."""
    if mask is None:
        mask_tree = trainable_mask(model)
    elif callable(mask):
        mask_tree = jtu.tree_map(
            lambda x: None if x is None else bool(mask(x)),
            model,
            is_leaf=lambda x: x is None,
        )
    else:
        mask_tree = mask

    trainable = jtu.tree_map(
        lambda leaf, keep: leaf if keep else None,
        model,
        mask_tree,
        is_leaf=lambda x: x is None,
    )
    frozen = jtu.tree_map(
        lambda leaf, keep: None if keep else leaf,
        model,
        mask_tree,
        is_leaf=lambda x: x is None,
    )
    return trainable, frozen


def combine(trainable: Any, frozen: Any, *rest: Any) -> Any:
    """Recombine complementary partitioned PyTrees (taking the first non-``None`` leaf at each slot)."""
    acc = _combine_pair(trainable, frozen)
    for tree in rest:
        acc = _combine_pair(acc, tree)
    return acc


__all__ = [
    "ROLE_LATENT_WEIGHT",
    "ROLE_QUANT_FROZEN",
    "ROLE_QUANT_SCALE",
    "ROLE_QUANT_ZERO_POINT",
    "combine",
    "decay_mask",
    "leaf_roles",
    "partition",
    "roles",
    "trainable_mask",
]
