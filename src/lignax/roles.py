"""Semantic leaf roles and standalone trainability/weight-decay masks."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np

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

    return {}


def roles(model: Any) -> Any:
    """Return a PyTree matching ``model``'s structure with plain string role (or None) leaves.

    Exempt from Whole-Node Integrity: preserves ``None`` children as ``None`` and preserves
    empty containers/stateless PyTree nodes so partitioned slices retain identical treedefs.
    """
    if isinstance(model, QArray):
        return QArray(
            values=ROLE_QUANT_FROZEN if model.values is not None else None,
            scale=ROLE_QUANT_FROZEN if model.scale is not None else None,
            zero_point=(
                ROLE_QUANT_FROZEN
                if (
                    not model.encoding.scales[0].symmetric
                    and model.zero_point is not None
                )
                else None
            ),
            global_scale=(
                ROLE_QUANT_FROZEN
                if (len(model.encoding.scales) == 2 and model.global_scale is not None)
                else None
            ),
            encoding=model.encoding,
            compute_dtype=model.compute_dtype,
            packed=model.packed,
            pad_last=model.pad_last,
        )

    if isinstance(model, StaticQuantizer):
        return StaticQuantizer(
            scale=ROLE_QUANT_FROZEN if model.scale is not None else None,
            zero_point=(
                ROLE_QUANT_FROZEN
                if (
                    not model.spec.encoding.scales[0].symmetric
                    and model.zero_point is not None
                )
                else None
            ),
            global_scale=(
                ROLE_QUANT_FROZEN
                if (
                    len(model.spec.encoding.scales) == 2
                    and model.global_scale is not None
                )
                else None
            ),
            spec=model.spec,
        )

    if isinstance(model, LearnedQuantizer):
        return LearnedQuantizer(
            base_scale=ROLE_QUANT_FROZEN if model.base_scale is not None else None,
            raw_scale=ROLE_QUANT_SCALE if model.raw_scale is not None else None,
            raw_zero_point=(
                ROLE_QUANT_ZERO_POINT
                if (
                    not model.spec.encoding.scales[0].symmetric
                    and model.raw_zero_point is not None
                )
                else None
            ),
            spec=model.spec,
        )

    if isinstance(model, DynamicQuantizer):
        return model

    if isinstance(model, FakeQuantized):
        return FakeQuantized(
            weight=ROLE_LATENT_WEIGHT if model.weight is not None else None,
            quantizer=roles(model.quantizer) if model.quantizer is not None else None,
            compute_dtype=model.compute_dtype,
        )

    if model is None:
        return None

    children_with_path, treedef = jtu.tree_flatten_with_path(
        model, is_leaf=lambda x: x is not model
    )
    if treedef == _LEAF_TREEDEF:
        return None
    new_children = [roles(child) for _kp, child in children_with_path]
    return jtu.tree_unflatten(treedef, new_children)


def _is_real_float(leaf: Any) -> bool:
    if not isinstance(leaf, (jax.Array, jax.ShapeDtypeStruct, np.ndarray)):
        return False
    dt = jnp.dtype(leaf.dtype)
    return bool(jnp.issubdtype(dt, jnp.floating)) and dt != jnp.dtype("float8_e8m0fnu")


def trainable_mask(model: Any) -> Any:
    """Return a PyTree mask (True for trainable real float leaves, False for frozen/non-float, None preserved)."""
    role_tree = roles(model)

    def _mask_leaf(leaf: Any, role: Any) -> bool | None:
        if leaf is None:
            return None
        if role == ROLE_QUANT_FROZEN:
            return False
        return _is_real_float(leaf)

    return jtu.tree_map(_mask_leaf, model, role_tree, is_leaf=lambda x: x is None)


def decay_mask(model: Any, *, min_ndim: int = 2) -> Any:
    """Return an Optax-compatible weight-decay mask (False for all quant leaves and < min_ndim, None preserved)."""
    if type(min_ndim) is not int or min_ndim < 0:
        msg = f"min_ndim must be a non-negative int, got {min_ndim!r}"
        raise ValueError(msg)
    role_tree = roles(model)

    def _mask_leaf(leaf: Any, role: Any) -> bool | None:
        if leaf is None:
            return None
        if role in (ROLE_QUANT_FROZEN, ROLE_QUANT_SCALE, ROLE_QUANT_ZERO_POINT):
            return False
        if _is_real_float(leaf):
            return len(leaf.shape) >= min_ndim
        return False

    return jtu.tree_map(_mask_leaf, model, role_tree, is_leaf=lambda x: x is None)


__all__ = [
    "ROLE_LATENT_WEIGHT",
    "ROLE_QUANT_FROZEN",
    "ROLE_QUANT_SCALE",
    "ROLE_QUANT_ZERO_POINT",
    "decay_mask",
    "leaf_roles",
    "roles",
    "trainable_mask",
]
