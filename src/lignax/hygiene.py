"""Latent-weight clipping and JIT-safe quantization telemetry."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np

from lignax import numerics
from lignax.errors import PartitionedNodeError
from lignax.formats import CodebookFormat, compute_pad_last, lanes_per_byte
from lignax.paths import (
    _combine_pair,
    _is_direct_leaf,
    _is_real_float_leaf,
    _validate_axis_tuple,
    iter_tree_leaves,
    key_path_to_str,
)
from lignax.qarray import QArray
from lignax.quantizer import (
    DynamicQuantizer,
    FakeQuantized,
    LearnedQuantizer,
    StaticQuantizer,
)
from lignax.rounding import _E8M0_DTYPE, _check_real_floating
from lignax.spec import (
    compute_blocked_view,
    scale_to_blocked_view_shape,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from jax import Array

_LEAF_TREEDEF = jtu.tree_structure(0)


def _map_tree_leaves_with_frozen(
    tree: Any,
    frozen: Any,
    fn: Callable[[tuple[Any, ...], str, Any, Any], Any],
) -> Any:
    """Single-level recursive rewrite over ``tree`` paired with optional ``frozen`` siblings."""

    def _rewrite(
        node: Any,
        f_node: Any,
        key_path: tuple[Any, ...],
        path: str,
    ) -> Any:
        if _is_direct_leaf(node):
            return fn(key_path, path, node, f_node)
        children_with_path, treedef = jtu.tree_flatten_with_path(
            node, is_leaf=lambda x: x is not node
        )
        if treedef == _LEAF_TREEDEF:
            return fn(key_path, path, node, f_node)
        if f_node is None:
            f_children: list[Any] = [None] * len(children_with_path)
        else:
            f_children = list(treedef.flatten_up_to(f_node))
        has_prefix = bool(key_path)
        new_children = [
            _rewrite(
                child,
                f_child,
                (*key_path, *sub_kp),
                f"{path}.{key_path_to_str(sub_kp)}"
                if has_prefix
                else key_path_to_str(sub_kp),
            )
            for (sub_kp, child), f_child in zip(
                children_with_path, f_children, strict=True
            )
        ]
        return jtu.tree_unflatten(treedef, new_children)

    return _rewrite(tree, frozen, (), "")


def _clamp_learned_quantizer_params(q: LearnedQuantizer) -> LearnedQuantizer:
    """Clamp non-None trainable parameters of ``LearnedQuantizer`` while preserving ``None`` slots."""
    if q.raw_scale is None and q.raw_zero_point is None:
        return q
    new_raw_scale = (
        None
        if q.raw_scale is None
        else jnp.maximum(q.raw_scale, jnp.asarray(q.spec.eps, dtype=q.raw_scale.dtype))
    )
    new_raw_zp = (
        None
        if q.raw_zero_point is None
        else jnp.clip(
            q.raw_zero_point,
            jnp.asarray(0.0, dtype=q.raw_zero_point.dtype),
            jnp.asarray(1.0, dtype=q.raw_zero_point.dtype),
        )
    )
    return LearnedQuantizer(
        base_scale=q.base_scale,
        raw_scale=new_raw_scale,
        raw_zero_point=new_raw_zp,
        spec=q.spec,
    )


def _is_all_none_qarray(node: QArray) -> bool:
    return (
        node.values is None
        and node.scale is None
        and node.zero_point is None
        and node.global_scale is None
    )


def _is_all_none_static(node: StaticQuantizer) -> bool:
    return node.scale is None and node.zero_point is None and node.global_scale is None


def clip_latent(
    model: Any,
    frozen: Any = None,
    *,
    learned_margin_steps: float = 0.5,
    return_metrics: bool = False,
) -> Any:
    """Clip latent QAT weights and clamp learned quantizer parameters (optionally splicing ``frozen``)."""
    if (
        isinstance(learned_margin_steps, bool)
        or not isinstance(learned_margin_steps, (int, float))
        or not math.isfinite(learned_margin_steps)
        or learned_margin_steps < 0.0
    ):
        msg = f"learned_margin_steps must be a non-negative finite float, got {learned_margin_steps!r}"
        raise ValueError(msg)

    per_leaf_metrics: dict[str, Array] = {}
    clipped_counts: list[Array] = []
    total_elems = 0

    f32_max = float(jnp.finfo(jnp.float32).max)

    def _clip_leaf(_kp: tuple[Any, ...], path: str, leaf: Any, f_leaf: Any) -> Any:
        nonlocal total_elems

        if isinstance(leaf, QArray):
            if frozen is None and not _is_all_none_qarray(leaf):
                leaf._check_integrity(path=path)
            return leaf
        if isinstance(leaf, StaticQuantizer):
            if frozen is None and not _is_all_none_static(leaf):
                leaf._check_integrity(path=path)
            return leaf
        if isinstance(leaf, LearnedQuantizer):
            return _clamp_learned_quantizer_params(leaf)
        if not isinstance(leaf, FakeQuantized):
            return leaf

        if leaf.weight is None:
            if isinstance(leaf.quantizer, LearnedQuantizer):
                return FakeQuantized(
                    weight=None,
                    quantizer=_clamp_learned_quantizer_params(leaf.quantizer),
                    compute_dtype=leaf.compute_dtype,
                )
            return leaf

        f_quantizer = f_leaf.quantizer if isinstance(f_leaf, FakeQuantized) else None
        eff_q = _combine_pair(leaf.quantizer, f_quantizer)
        if eff_q is None:
            raise PartitionedNodeError(path, "FakeQuantized", ("quantizer",))
        if isinstance(eff_q, DynamicQuantizer):
            return leaf

        q_path = f"{path}.quantizer" if path else "quantizer"
        if isinstance(eff_q, (StaticQuantizer, LearnedQuantizer)):
            eff_q._check_integrity(path=q_path)

        w = leaf.weight
        w_dtype = w.dtype
        w_finfo = jnp.finfo(w_dtype)
        eff_max = min(float(w_finfo.max), f32_max)
        fmax_f32 = jnp.float32(eff_max)

        enc = eff_q.spec.encoding
        gran = enc.scales[0].granularity
        view = compute_blocked_view(gran, w.shape, path=path)
        w_view = w.reshape(view.x_view_shape)

        if isinstance(eff_q, StaticQuantizer):
            lo, hi = numerics.representable_range(
                enc, eff_q.scale, eff_q.zero_point, global_scale=eff_q.global_scale
            )
            eff_scale: Array | None = None
        else:
            assert isinstance(eff_q, LearnedQuantizer)
            eff_scale = eff_q.scale(n_group=None)
            zp = eff_q.zero_point(n_group=None)
            lo, hi = numerics.representable_range(enc, eff_scale, zp)

        out_q = (
            _clamp_learned_quantizer_params(leaf.quantizer)
            if isinstance(leaf.quantizer, LearnedQuantizer)
            else leaf.quantizer
        )

        lo_view = lo.reshape(scale_to_blocked_view_shape(gran, lo.shape))
        hi_view = hi.reshape(scale_to_blocked_view_shape(gran, hi.shape))
        lo_clamped = jnp.clip(lo_view, -fmax_f32, fmax_f32)
        hi_clamped = jnp.clip(hi_view, -fmax_f32, fmax_f32)

        if eff_scale is None:
            bound_lo = lo_clamped.astype(w_dtype)
            bound_hi = hi_clamped.astype(w_dtype)
        else:
            eff_scale_view = eff_scale.reshape(
                scale_to_blocked_view_shape(gran, eff_scale.shape)
            )
            # Clamp in float32 before casting to ulp_dtype (floored at float32 for float64 weights
            # because quantization arithmetic casts weights to float32, preventing nextafter ±inf/NaN
            # and preserving LSQ's outer-tail gradient after float32 conversion).
            ulp_dtype = (
                jnp.dtype("float32") if w_finfo.bits > 32 else jnp.dtype(w_dtype)
            )
            fmax_ulp = jnp.asarray(eff_max, dtype=ulp_dtype)
            neg_fmax_ulp = jnp.asarray(-eff_max, dtype=ulp_dtype)

            lo_u = lo_clamped.astype(ulp_dtype)
            hi_u = hi_clamped.astype(ulp_dtype)
            ulp_lo_raw = jnp.abs(lo_u - jnp.nextafter(lo_u, neg_fmax_ulp)).astype(
                jnp.float32
            )
            ulp_hi_raw = jnp.abs(jnp.nextafter(hi_u, fmax_ulp) - hi_u).astype(
                jnp.float32
            )
            ulp_lo = jnp.where(lo_view <= -fmax_f32, jnp.float32(0.0), ulp_lo_raw)
            ulp_hi = jnp.where(hi_view >= fmax_f32, jnp.float32(0.0), ulp_hi_raw)

            step_margin = (
                jnp.float32(learned_margin_steps * enc.format.outer_step_width)
                * eff_scale_view
            )
            delta_lo = jnp.maximum(step_margin, jnp.float32(2.0) * ulp_lo)
            delta_hi = jnp.maximum(step_margin, jnp.float32(2.0) * ulp_hi)

            bound_lo = jnp.clip(lo_clamped - delta_lo, -fmax_f32, fmax_f32).astype(
                w_dtype
            )
            bound_hi = jnp.clip(hi_clamped + delta_hi, -fmax_f32, fmax_f32).astype(
                w_dtype
            )

        w_clipped = jnp.clip(w_view, bound_lo, bound_hi).reshape(w.shape)
        new_node = FakeQuantized(
            weight=w_clipped, quantizer=out_q, compute_dtype=leaf.compute_dtype
        )

        if return_metrics:
            if w.size > 0:
                clipped_mask = (w_view < bound_lo) | (w_view > bound_hi)
                clipped_count = jnp.sum(clipped_mask.astype(jnp.float32))
                per_leaf_metrics[path] = clipped_count / jnp.float32(w.size)
                clipped_counts.append(clipped_count)
                total_elems += w.size
            else:
                per_leaf_metrics[path] = jnp.zeros((), dtype=jnp.float32)

        return new_node

    clipped_model = _map_tree_leaves_with_frozen(model, frozen, _clip_leaf)
    if not return_metrics:
        return clipped_model

    if total_elems == 0:
        return clipped_model, {
            "global_clipped_fraction": jnp.zeros((), dtype=jnp.float32),
            "per_leaf": per_leaf_metrics,
        }
    global_frac = jnp.sum(jnp.stack(clipped_counts)) / jnp.float32(total_elems)
    return clipped_model, {
        "global_clipped_fraction": global_frac,
        "per_leaf": per_leaf_metrics,
    }


def _subnormal_safe_extrema(values: Array, *, take_max: bool) -> Array:
    """Reduce a 1D float32 array in IEEE-754 order without XLA CPU DAZ/FTZ subnormal flushing."""
    u = jax.lax.bitcast_convert_type(values, jnp.uint32)
    is_nan = (u & jnp.uint32(0x7FFFFFFF)) > jnp.uint32(0x7F800000)
    has_nan = jnp.any(is_nan)
    mag = (u & jnp.uint32(0x7FFFFFFF)).astype(jnp.int32)
    is_neg = (u & jnp.uint32(0x80000000)) != jnp.uint32(0)
    ordered = jnp.where(is_neg, -mag, mag)
    ext = jnp.max(ordered) if take_max else jnp.min(ordered)
    out_u = jnp.where(
        ext < jnp.int32(0),
        jnp.uint32(0x80000000) | (-ext).astype(jnp.uint32),
        ext.astype(jnp.uint32),
    )
    out_f32 = jax.lax.bitcast_convert_type(out_u, jnp.float32)
    return jnp.where(has_nan, jnp.float32(jnp.nan), out_f32)


def _reduce_global_extrema(
    values: list[Array], *, has_e8m0: bool, take_max: bool
) -> Array:
    if not values:
        return jnp.zeros((), dtype=jnp.float32)
    if len(values) == 1:
        return values[0]
    stacked = jnp.stack(values)
    if has_e8m0:
        return _subnormal_safe_extrema(stacked, take_max=take_max)
    return jnp.max(stacked) if take_max else jnp.min(stacked)


def _validate_collective_axes(
    partition_axes: tuple[str, ...] | None,
) -> tuple[str, ...]:
    if partition_axes is None:
        return ()
    return _validate_axis_tuple(
        partition_axes,
        prefix="partition_axes must be",
        str_hint="a tuple of axis names",
    )


def _psum_over(x: Array, axes: tuple[str, ...]) -> Array:
    out = x
    for ax in axes:
        out = jax.lax.psum(out, axis_name=ax)
    return out


def _pextrema_over(
    x: Array, axes: tuple[str, ...], *, has_e8m0: bool, take_max: bool
) -> Array:
    if not axes:
        return x
    if not has_e8m0:
        out = x
        op = jax.lax.pmax if take_max else jax.lax.pmin
        for ax in axes:
            out = op(out, axis_name=ax)
        return out
    u = jax.lax.bitcast_convert_type(x, jnp.uint32)
    is_nan = ((u & jnp.uint32(0x7FFFFFFF)) > jnp.uint32(0x7F800000)).astype(jnp.int32)
    mag = (u & jnp.uint32(0x7FFFFFFF)).astype(jnp.int32)
    is_neg = (u & jnp.uint32(0x80000000)) != jnp.uint32(0)
    ordered = jnp.where(is_neg, -mag, mag)
    op = jax.lax.pmax if take_max else jax.lax.pmin
    for ax in axes:
        ordered = op(ordered, axis_name=ax)
        is_nan = jax.lax.pmax(is_nan, axis_name=ax)
    out_u = jnp.where(
        ordered < jnp.int32(0),
        jnp.uint32(0x80000000) | (-ordered).astype(jnp.uint32),
        ordered.astype(jnp.uint32),
    )
    out_f32 = jax.lax.bitcast_convert_type(out_u, jnp.float32)
    return jnp.where(is_nan > jnp.int32(0), jnp.float32(jnp.nan), out_f32)


def _inspect_scale_extrema(
    raw_scale: Array | None,
    global_scale: Array | None,
    eff_scale: Array,
    axes: tuple[str, ...],
) -> tuple[Array, Array, Array, bool]:
    if eff_scale.size == 0:
        return (
            jnp.zeros((), dtype=jnp.float32),
            jnp.zeros((), dtype=jnp.float32),
            jnp.zeros((), dtype=jnp.int32),
            False,
        )
    if (
        raw_scale is not None
        and global_scale is None
        and raw_scale.dtype == _E8M0_DTYPE
    ):
        # Reduce in uint8 code order so XLA CPU DAZ/FTZ does not flush 0x00 (2^-127) to 0.0.
        u = jax.lax.bitcast_convert_type(raw_scale, jnp.uint8)
        is_nan = u == jnp.uint8(255)
        has_nan = jnp.any(is_nan)
        nonfinite = _psum_over(jnp.sum(is_nan.astype(jnp.int32)), axes)
        min_f32 = jax.lax.bitcast_convert_type(jnp.min(u), jnp.float8_e8m0fnu).astype(
            jnp.float32
        )
        s_min = _pextrema_over(
            jnp.where(has_nan, jnp.float32(jnp.nan), min_f32),
            axes,
            has_e8m0=True,
            take_max=False,
        )
        s_max = _pextrema_over(
            jax.lax.bitcast_convert_type(jnp.max(u), jnp.float8_e8m0fnu).astype(
                jnp.float32
            ),
            axes,
            has_e8m0=True,
            take_max=True,
        )
        return s_min, s_max, nonfinite, True

    s_min = _pextrema_over(jnp.min(eff_scale), axes, has_e8m0=False, take_max=False)
    s_max = _pextrema_over(jnp.max(eff_scale), axes, has_e8m0=False, take_max=True)
    nonfinite = _psum_over(jnp.sum((~jnp.isfinite(eff_scale)).astype(jnp.int32)), axes)
    return s_min, s_max, nonfinite, False


def quantizer_health(
    model: Any,
    frozen: Any = None,
    *,
    partition_axes: tuple[str, ...] | None = None,
    include_qarray: bool = False,
) -> dict[str, Any]:
    """Pure-JAX JIT-safe quantizer health telemetry across wrapped, standalone, and opt-in QArray leaves."""
    axes = _validate_collective_axes(partition_axes)
    if type(include_qarray) is not bool:
        msg = f"include_qarray must be a bool, got {include_qarray!r}"
        raise TypeError(msg)
    target = model if frozen is None else _combine_pair(model, frozen)

    per_leaf: dict[str, dict[str, Array]] = {}
    leaf_mins: list[Array] = []
    leaf_maxs: list[Array] = []
    leaf_nonfinites: list[Array] = []
    has_e8m0 = False
    eps_nums: list[Array] = []
    eps_denoms: list[Array] = []
    sat_nums: list[Array] = []
    sat_denoms: list[Array] = []

    for _kp, path, leaf, _anc in iter_tree_leaves(target):
        if isinstance(leaf, QArray):
            leaf._check_integrity(path=path)
            if not include_qarray:
                continue
            unpacked = leaf.unpack() if leaf.packed else leaf
            enc = unpacked.encoding
            fmt = enc.format
            eff_scale = (
                unpacked.scale.astype(jnp.float32)
                if unpacked.global_scale is None
                else unpacked.scale.astype(jnp.float32)
                * unpacked.global_scale.astype(jnp.float32)
            )
            s_min, s_max, nonfinite, used_e8m0 = _inspect_scale_extrema(
                unpacked.scale, unpacked.global_scale, eff_scale, axes
            )
            if used_e8m0:
                has_e8m0 = True
            if eff_scale.size > 0:
                leaf_mins.append(s_min)
                leaf_maxs.append(s_max)
                leaf_nonfinites.append(nonfinite)

            vals = unpacked.values
            if vals.size > 0:
                if isinstance(fmt, CodebookFormat):
                    raw_idx = vals.astype(jnp.int32)
                    last_idx = jnp.int32(len(fmt.levels) - 1)
                    is_sat = (raw_idx == jnp.int32(0)) | (raw_idx == last_idx)
                else:
                    decoded = fmt.decode(vals)
                    is_sat = (decoded <= jnp.float32(fmt.qmin)) | (
                        decoded >= jnp.float32(fmt.qmax)
                    )
                sat_count = _psum_over(jnp.sum(is_sat.astype(jnp.float32)), axes)
                sat_count_denom = _psum_over(jnp.float32(vals.size), axes)
                leaf_sat_frac = sat_count / sat_count_denom
                sat_nums.append(sat_count)
                sat_denoms.append(sat_count_denom)
            else:
                leaf_sat_frac = jnp.zeros((), dtype=jnp.float32)

            per_leaf[path] = {
                "scale_min": s_min,
                "scale_max": s_max,
                "scale_at_eps_fraction": jnp.zeros((), dtype=jnp.float32),
                "nonfinite_scale_count": nonfinite,
                "saturation_fraction": leaf_sat_frac,
            }
            continue
        if isinstance(leaf, DynamicQuantizer):
            continue

        weight: Array | None = None
        if isinstance(leaf, FakeQuantized):
            leaf._check_integrity(path=path)
            if isinstance(leaf.quantizer, DynamicQuantizer):
                continue
            q = leaf.quantizer
            weight = leaf.weight
        elif isinstance(leaf, (StaticQuantizer, LearnedQuantizer)):
            leaf._check_integrity(path=path)
            q = leaf
        else:
            continue

        enc = q.spec.encoding
        gran = enc.scales[0].granularity

        if isinstance(q, LearnedQuantizer):
            eff_scale = q.scale(n_group=None)
            zp = q.zero_point(n_group=None)
            s_for_range = eff_scale
            gs_for_range = None
            raw_s_for_extrema: Array | None = None
            raw_s_f32 = q.raw_scale.astype(jnp.float32)
            if raw_s_f32.size > 0:
                at_eps_count = _psum_over(
                    jnp.sum((raw_s_f32 <= jnp.float32(q.spec.eps)).astype(jnp.float32)),
                    axes,
                )
                eps_count_denom = _psum_over(jnp.float32(raw_s_f32.size), axes)
                leaf_eps_frac = at_eps_count / eps_count_denom
                eps_nums.append(at_eps_count)
                eps_denoms.append(eps_count_denom)
            else:
                leaf_eps_frac = jnp.zeros((), dtype=jnp.float32)
        else:
            assert isinstance(q, StaticQuantizer)
            eff_scale = (
                q.scale.astype(jnp.float32)
                if q.global_scale is None
                else q.scale.astype(jnp.float32) * q.global_scale.astype(jnp.float32)
            )
            s_for_range = q.scale
            zp = q.zero_point
            gs_for_range = q.global_scale
            raw_s_for_extrema = q.scale
            leaf_eps_frac = jnp.zeros((), dtype=jnp.float32)

        s_min, s_max, nonfinite, used_e8m0 = _inspect_scale_extrema(
            raw_s_for_extrema, gs_for_range, eff_scale, axes
        )
        if used_e8m0:
            has_e8m0 = True
        if eff_scale.size > 0:
            leaf_mins.append(s_min)
            leaf_maxs.append(s_max)
            leaf_nonfinites.append(nonfinite)

        if weight is not None and weight.size > 0:
            view = compute_blocked_view(gran, weight.shape, path=path)
            w_view = weight.astype(jnp.float32).reshape(view.x_view_shape)
            lo, hi = numerics.representable_range(
                enc, s_for_range, zp, global_scale=gs_for_range
            )
            lo_view = lo.reshape(scale_to_blocked_view_shape(gran, lo.shape))
            hi_view = hi.reshape(scale_to_blocked_view_shape(gran, hi.shape))
            sat_count = _psum_over(
                jnp.sum(
                    ((w_view <= lo_view) | (w_view >= hi_view)).astype(jnp.float32)
                ),
                axes,
            )
            sat_count_denom = _psum_over(jnp.float32(weight.size), axes)
            leaf_sat_frac = sat_count / sat_count_denom
            sat_nums.append(sat_count)
            sat_denoms.append(sat_count_denom)
        else:
            leaf_sat_frac = jnp.zeros((), dtype=jnp.float32)

        per_leaf[path] = {
            "scale_min": s_min,
            "scale_max": s_max,
            "scale_at_eps_fraction": leaf_eps_frac,
            "nonfinite_scale_count": nonfinite,
            "saturation_fraction": leaf_sat_frac,
        }

    if not per_leaf:
        return {
            "scale_min": jnp.zeros((), dtype=jnp.float32),
            "scale_max": jnp.zeros((), dtype=jnp.float32),
            "scale_at_eps_fraction": jnp.zeros((), dtype=jnp.float32),
            "nonfinite_scale_count": jnp.zeros((), dtype=jnp.int32),
            "saturation_fraction": jnp.zeros((), dtype=jnp.float32),
            "per_leaf": {},
        }

    return {
        "scale_min": _reduce_global_extrema(
            leaf_mins, has_e8m0=has_e8m0, take_max=False
        ),
        "scale_max": _reduce_global_extrema(
            leaf_maxs, has_e8m0=has_e8m0, take_max=True
        ),
        "scale_at_eps_fraction": (
            jnp.zeros((), dtype=jnp.float32)
            if not eps_denoms
            else jnp.sum(jnp.stack(eps_nums)) / jnp.sum(jnp.stack(eps_denoms))
        ),
        "nonfinite_scale_count": (
            jnp.zeros((), dtype=jnp.int32)
            if not leaf_nonfinites
            else jnp.sum(jnp.stack(leaf_nonfinites))
        ),
        "saturation_fraction": (
            jnp.zeros((), dtype=jnp.float32)
            if not sat_denoms
            else jnp.sum(jnp.stack(sat_nums)) / jnp.sum(jnp.stack(sat_denoms))
        ),
        "per_leaf": per_leaf,
    }


def _reconstruct_f32_deterministic(leaf: QArray | FakeQuantized | Array) -> Array:
    if isinstance(leaf, QArray):
        leaf._check_integrity()
        return leaf.dequantize(jnp.float32)
    if not isinstance(leaf, FakeQuantized):
        if not isinstance(leaf, (jax.Array, np.ndarray)) or jax.dtypes.issubdtype(
            leaf.dtype, jax.dtypes.prng_key
        ):
            msg = f"leaf must be a QArray, FakeQuantized, or real floating Array, got {type(leaf).__name__}"
            raise TypeError(msg)
        arr = jnp.asarray(leaf)
        _check_real_floating(arr, name="leaf")
        return arr.astype(jnp.float32)
    leaf._check_integrity()
    q = leaf.quantizer
    spec = q.spec
    if spec.rounding != "stochastic":
        return q(leaf.weight, out_dtype=jnp.float32)
    det_spec = replace(spec, rounding="nearest")
    if isinstance(q, DynamicQuantizer):
        return numerics.fake_quant(leaf.weight, det_spec, out_dtype=jnp.float32)
    if isinstance(q, StaticQuantizer):
        return numerics.fake_quant(
            leaf.weight,
            det_spec,
            scale=q.scale,
            zero_point=q.zero_point,
            global_scale=q.global_scale,
            out_dtype=jnp.float32,
        )
    assert isinstance(q, LearnedQuantizer)
    return numerics.fake_quant(
        leaf.weight,
        det_spec,
        scale=q.scale(n_group=None),
        zero_point=q.zero_point(n_group=None),
        out_dtype=jnp.float32,
    )


def quantized_codes(model: Any, frozen: Any = None) -> dict[str, Array]:
    """Extract deterministic quantized code arrays for every ``QArray`` and ``FakeQuantized`` leaf."""
    target = model if frozen is None else _combine_pair(model, frozen)
    out: dict[str, Array] = {}
    for _kp, path, leaf, _anc in iter_tree_leaves(target):
        if isinstance(leaf, QArray):
            leaf._check_integrity(path=path)
            unpacked = leaf.unpack() if leaf.packed else leaf
            out[path] = unpacked.values
        elif isinstance(leaf, FakeQuantized):
            leaf._check_integrity(path=path)
            q = leaf.quantizer
            spec = q.spec
            det_spec = (
                replace(spec, rounding="nearest")
                if spec.rounding == "stochastic"
                else spec
            )
            if isinstance(q, DynamicQuantizer):
                codes, _, _, _ = numerics.quantize_raw(leaf.weight, det_spec)
            elif isinstance(q, StaticQuantizer):
                codes, _, _, _ = numerics.quantize_raw(
                    leaf.weight,
                    det_spec,
                    scale=q.scale,
                    zero_point=q.zero_point,
                    global_scale=q.global_scale,
                )
            else:
                assert isinstance(q, LearnedQuantizer)
                codes, _, _, _ = numerics.quantize_raw(
                    leaf.weight,
                    det_spec,
                    scale=q.scale(n_group=None),
                    zero_point=q.zero_point(n_group=None),
                )
            out[path] = codes
        elif isinstance(leaf, (StaticQuantizer, LearnedQuantizer)):
            leaf._check_integrity(path=path)
    return out


def _as_code_dict(obj: Any, frozen: Any) -> dict[str, Array]:
    if (
        isinstance(obj, dict)
        and all(isinstance(k, str) for k in obj)
        and all(isinstance(v, (jax.Array, np.ndarray)) for v in obj.values())
    ):
        return {k: jnp.asarray(v) for k, v in obj.items()}
    return quantized_codes(obj, frozen=frozen)


def grid_flip_fraction(
    before: Any,
    after: Any,
    frozen: Any = None,
    *,
    partition_axes: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Compute fraction of quantized codes that changed between ``before`` and ``after``."""
    axes = _validate_collective_axes(partition_axes)
    before_codes = _as_code_dict(before, frozen)
    after_codes = _as_code_dict(after, frozen)
    if set(before_codes.keys()) != set(after_codes.keys()):
        msg = (
            "grid_flip_fraction: quantized leaf paths differ between before "
            f"({sorted(before_codes)}) and after ({sorted(after_codes)})"
        )
        raise ValueError(msg)

    per_leaf: dict[str, Array] = {}
    flipped_nums: list[Array] = []
    flipped_denoms: list[Array] = []

    for path in sorted(before_codes):
        c0 = before_codes[path]
        c1 = after_codes[path]
        if tuple(c0.shape) != tuple(c1.shape) or c0.dtype != c1.dtype:
            msg = (
                f"grid_flip_fraction: code mismatch at path {path!r}: "
                f"before=({tuple(c0.shape)}, {c0.dtype}), after=({tuple(c1.shape)}, {c1.dtype})"
            )
            raise ValueError(msg)
        if c0.size > 0:
            flips = _psum_over(jnp.sum((c0 != c1).astype(jnp.float32)), axes)
            denom = _psum_over(jnp.float32(c0.size), axes)
            per_leaf[path] = flips / denom
            flipped_nums.append(flips)
            flipped_denoms.append(denom)
        else:
            per_leaf[path] = jnp.zeros((), dtype=jnp.float32)

    global_frac = (
        jnp.zeros((), dtype=jnp.float32)
        if not flipped_denoms
        else jnp.sum(jnp.stack(flipped_nums)) / jnp.sum(jnp.stack(flipped_denoms))
    )
    return {
        "global_flip_fraction": global_frac,
        "per_leaf": per_leaf,
    }


def quantization_snr(float_model: Any, q_model: Any) -> dict[str, dict[str, Array]]:
    """Compute per-leaf float32 SQNR (dB) and relative L2 error for quantized leaves in ``q_model``."""
    float_leaves: dict[str, Any] = {}
    for _kp, path, leaf, _anc in iter_tree_leaves(float_model):
        if isinstance(leaf, (QArray, FakeQuantized, StaticQuantizer, LearnedQuantizer)):
            leaf._check_integrity(path=path)
        float_leaves[path] = leaf

    results: dict[str, dict[str, Array]] = {}

    for _kp, path, leaf, _anc in iter_tree_leaves(q_model):
        if isinstance(leaf, (StaticQuantizer, LearnedQuantizer)):
            leaf._check_integrity(path=path)
            continue
        if not isinstance(leaf, (QArray, FakeQuantized)):
            continue
        leaf._check_integrity(path=path)

        if path not in float_leaves:
            msg = f"quantization_snr: path {path!r} is missing from float_model"
            raise ValueError(msg)
        ref = float_leaves[path]
        if not _is_real_float_leaf(ref, allow_abstract=False):
            msg = f"quantization_snr: leaf at path {path!r} in float_model is not a real floating array"
            raise ValueError(msg)
        q_shape = (
            leaf.logical_shape if isinstance(leaf, QArray) else tuple(leaf.weight.shape)
        )
        if tuple(ref.shape) != q_shape:
            msg = f"quantization_snr: shape mismatch at path {path!r}: float_model={tuple(ref.shape)}, q_model={q_shape}"
            raise ValueError(msg)

        ref_f32 = jnp.asarray(ref, dtype=jnp.float32)
        q_hat = _reconstruct_f32_deterministic(leaf)
        err = ref_f32 - q_hat
        sig_power = jnp.sum(ref_f32 * ref_f32)
        noise_power = jnp.sum(err * err)

        both_zero = (sig_power == jnp.float32(0.0)) & (noise_power == jnp.float32(0.0))
        zero_noise = (noise_power == jnp.float32(0.0)) & (sig_power > jnp.float32(0.0))
        zero_sig = (sig_power == jnp.float32(0.0)) & (noise_power > jnp.float32(0.0))

        safe_sig = jnp.where(sig_power > jnp.float32(0.0), sig_power, jnp.float32(1.0))
        safe_noise = jnp.where(
            noise_power > jnp.float32(0.0), noise_power, jnp.float32(1.0)
        )

        raw_sqnr = jnp.float32(10.0) * jnp.log10(safe_sig / safe_noise)
        sqnr_db = jnp.where(
            both_zero,
            jnp.float32(0.0),
            jnp.where(
                zero_noise,
                jnp.float32(jnp.inf),
                jnp.where(zero_sig, jnp.float32(-jnp.inf), raw_sqnr),
            ),
        )
        raw_rel_l2 = jnp.sqrt(noise_power) / jnp.sqrt(safe_sig)
        rel_l2_error = jnp.where(
            both_zero,
            jnp.float32(0.0),
            jnp.where(zero_sig, jnp.float32(jnp.inf), raw_rel_l2),
        )
        results[path] = {"sqnr_db": sqnr_db, "rel_l2_error": rel_l2_error}

    return results


def _leaf_array_nbytes(leaf: Any) -> int:
    if not isinstance(leaf, (jax.Array, jax.ShapeDtypeStruct, np.ndarray, np.generic)):
        return 0
    if jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key):
        if isinstance(leaf, jax.Array):
            return int(leaf.nbytes)
        kd = jax.eval_shape(jax.random.key_data, leaf)
        return math.prod(kd.shape) * np.dtype(kd.dtype).itemsize
    shape = () if isinstance(leaf, np.generic) else tuple(leaf.shape)
    return math.prod(shape) * np.dtype(leaf.dtype).itemsize


def _qarray_nbytes(leaf: QArray, *, packed: bool) -> int:
    fmt = leaf.encoding.format
    logical_shape = leaf.logical_shape
    effective_packed = bool(packed and len(logical_shape) > 0 and fmt.bits <= 4)
    if effective_packed == leaf.packed:
        values_nbytes = _leaf_array_nbytes(leaf.values)
    elif effective_packed:
        lanes = lanes_per_byte(fmt.bits)
        pad_last = compute_pad_last(logical_shape[-1], fmt.bits)
        packed_last = (logical_shape[-1] + pad_last) // lanes
        values_nbytes = math.prod((*logical_shape[:-1], packed_last))
    else:
        values_nbytes = math.prod(logical_shape) * jnp.dtype(fmt.native_dtype).itemsize
    total = values_nbytes + _leaf_array_nbytes(leaf.scale)
    if not leaf.encoding.scales[0].symmetric:
        total += _leaf_array_nbytes(leaf.zero_point)
    if len(leaf.encoding.scales) == 2:
        total += _leaf_array_nbytes(leaf.global_scale)
    return total


def tree_nbytes(tree: Any, *, packed: bool = False) -> int:
    """Return total physical byte size across ``QArray``, ``FakeQuantized``, and plain array leaves."""
    if type(packed) is not bool:
        msg = f"packed must be a bool, got {packed!r}"
        raise ValueError(msg)

    total = 0
    for _kp, path, leaf, _anc in iter_tree_leaves(tree):
        if isinstance(leaf, QArray):
            leaf._check_integrity(path=path)
            total += _qarray_nbytes(leaf, packed=packed)
            continue
        if isinstance(leaf, (FakeQuantized, StaticQuantizer, LearnedQuantizer)):
            leaf._check_integrity(path=path)
            for child in jtu.tree_leaves(leaf):
                total += _leaf_array_nbytes(child)
            continue
        if isinstance(leaf, DynamicQuantizer):
            continue
        total += _leaf_array_nbytes(leaf)
    return total


__all__ = [
    "clip_latent",
    "grid_flip_fraction",
    "quantization_snr",
    "quantized_codes",
    "quantizer_health",
    "tree_nbytes",
]
