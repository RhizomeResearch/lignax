"""Latent-weight clipping and JIT-safe quantization telemetry."""

from __future__ import annotations

import functools
import itertools
import math
import operator
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np

from lignax import numerics
from lignax.errors import PartitionedNodeError
from lignax.formats import (
    CodebookFormat,
    FloatFormat,
    Format,
    IntFormat,
    _widen_codes,
    lanes_per_byte,
)
from lignax.packing import unpack_values
from lignax.paths import (
    _combine_pair,
    _is_direct_leaf,
    _is_real_float_leaf,
    _validate_axis_tuple,
    is_atomic_node,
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
from lignax.rounding import (
    _E8M0_DTYPE,
    _check_real_floating,
    _scale_input,
    _ste_decoupled,
)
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


def _endpoint_neighbors(limit: Array, toward: Array) -> tuple[Array, Array]:
    # ULP distances are discrete. Differentiating nextafter is undefined.
    rounded = jax.lax.stop_gradient(limit).astype(toward.dtype)
    # XLA can elide the cast when a comparison immediately widens it again.
    if rounded.dtype in (jnp.bfloat16, jnp.float16):
        rounded = jax.lax.reduce_precision(rounded, 8, 23)
    return rounded, jnp.nextafter(rounded, toward)


def _static_clip_bounds(
    q: StaticQuantizer, lo: Array, hi: Array, dtype: Any
) -> tuple[Array, Array]:
    """Keep projected values inside both the decoded range and the clipped STE."""
    fmt = q.spec.encoding.format

    def inward(limit: Array, code: float) -> Array:
        nearest, neighbor = _endpoint_neighbors(limit, jnp.asarray(0, dtype=dtype))
        value = nearest.astype(jnp.float32)
        outside = jnp.abs(value) > jnp.abs(limit)
        # Even a rounded FP32 endpoint can divide back to just beyond the
        # grid. E8M0 scales are exact powers of two.
        if q.scale.dtype != _E8M0_DTYPE:
            scale = q.scale.astype(jnp.float32)
            if q.global_scale is not None:
                scale = scale * q.global_scale.astype(jnp.float32)
            edge = jnp.float32(code)
            if q.zero_point is not None:
                edge = edge - _widen_codes(q.zero_point).astype(jnp.float32)
            outside |= jnp.abs(_scale_input(value, scale, fmt)) > jnp.abs(edge)
        return _ste_decoupled(
            limit.astype(dtype), jnp.where(outside, neighbor, nearest)
        )

    upper = inward(hi, fmt.qmax)
    if q.zero_point is None and fmt.qmin == -fmt.qmax:
        return -upper, upper
    return inward(lo, fmt.qmin), upper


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

        # A wider master still passes through FP32 quantization arithmetic.
        ulp_dtype = jnp.dtype("float32") if w_finfo.bits > 32 else jnp.dtype(w_dtype)
        lo_clamped = jnp.clip(lo, -fmax_f32, fmax_f32)
        hi_clamped = jnp.clip(hi, -fmax_f32, fmax_f32)
        if isinstance(eff_q, StaticQuantizer):
            bound_lo, bound_hi = _static_clip_bounds(
                eff_q, lo_clamped, hi_clamped, ulp_dtype
            )
        else:
            fmax_ulp = jnp.asarray(eff_max, dtype=ulp_dtype)
            lo_u, below = _endpoint_neighbors(lo_clamped, -fmax_ulp)
            hi_u, above = _endpoint_neighbors(hi_clamped, fmax_ulp)
            ulp_lo = jnp.abs(lo_u - below).astype(jnp.float32)
            ulp_hi = jnp.abs(above - hi_u).astype(jnp.float32)

            step_margin = (
                jnp.float32(learned_margin_steps * enc.format.outer_step_width)
                * eff_scale
            )
            delta_lo = jnp.maximum(step_margin, jnp.float32(2.0) * ulp_lo)
            delta_hi = jnp.maximum(step_margin, jnp.float32(2.0) * ulp_hi)

            bound_lo = jnp.clip(lo_clamped - delta_lo, -fmax_f32, fmax_f32)
            bound_hi = jnp.clip(hi_clamped + delta_hi, -fmax_f32, fmax_f32)

        bound_lo = bound_lo.astype(w_dtype).reshape(
            scale_to_blocked_view_shape(gran, bound_lo.shape)
        )
        bound_hi = bound_hi.astype(w_dtype).reshape(
            scale_to_blocked_view_shape(gran, bound_hi.shape)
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
    extreme = jnp.max(stacked) if take_max else jnp.min(stacked)
    return jnp.where(jnp.any(jnp.isnan(stacked)), jnp.float32(jnp.nan), extreme)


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


def _inspect_scale_extrema(
    scale: Array, global_scale: Array | None, axes: tuple[str, ...]
) -> tuple[Array, Array, Array]:
    if scale.size == 0:
        return jnp.float32(0), jnp.float32(0), jnp.int32(0)
    # Keep E8M0 in byte order through local and collective reductions. Even
    # comparing the decoded minimum (2^-127) to zero can flush it on CPU.
    e8m0 = scale.dtype == _E8M0_DTYPE and global_scale is None
    if e8m0:
        values = jax.lax.bitcast_convert_type(scale, jnp.uint8)
        bad = values == jnp.uint8(255)
    else:
        values = scale.astype(jnp.float32)
        if global_scale is not None:
            values = values * global_scale.astype(jnp.float32)
        bad = ~jnp.isfinite(values)
    nonfinite = jnp.sum(bad, dtype=jnp.int32)
    low, high = jnp.min(values), jnp.max(values)
    for axis in axes:
        low = jax.lax.pmin(low, axis)
        high = jax.lax.pmax(high, axis)
    if e8m0:
        low = jnp.where(high == jnp.uint8(255), high, low)
        low = jax.lax.bitcast_convert_type(low, _E8M0_DTYPE).astype(jnp.float32)
        high = jax.lax.bitcast_convert_type(high, _E8M0_DTYPE).astype(jnp.float32)
        nonfinite = _psum_over(nonfinite, axes)
    else:
        # A vectorized min/max can drop isolated NaNs. Share one collective
        # with the count and keep genuine infinities as extrema.
        has_nan = jnp.any(jnp.isnan(values))
        if axes:
            flags = jnp.stack((nonfinite, has_nan.astype(jnp.int32)))
            nonfinite, nan_shards = _psum_over(flags, axes)
            has_nan = nan_shards > 0
        low = jnp.where(has_nan, jnp.float32(jnp.nan), low)
        high = jnp.where(has_nan, jnp.float32(jnp.nan), high)
    return low, high, nonfinite


@functools.partial(jax.jit, static_argnames=("fmt", "packed", "pad_last"))
def _saturated_codes(values: Array, fmt: Format, packed: bool, pad_last: int) -> Array:
    """Count endpoints without expanding a packed table into a second tensor."""
    if packed and not isinstance(fmt, (IntFormat, FloatFormat, CodebookFormat)):
        values = unpack_values(values, fmt, pad_last)
        packed = False
    if not packed:
        if isinstance(fmt, CodebookFormat):
            codes = values.astype(jnp.int32)
            saturated = (codes == 0) | (codes == len(fmt.levels) - 1)
        else:
            codes = fmt.decode(values)
            saturated = (codes <= fmt.qmin) | (codes >= fmt.qmax)
        return jnp.sum(saturated, dtype=jnp.float32)

    lanes = lanes_per_byte(fmt.bits)
    width = 8 // lanes
    lane_mask = (1 << width) - 1
    counts = jnp.uint8(0)
    for lane in range(lanes):
        code = (values >> jnp.uint8(width * lane)) & jnp.uint8(lane_mask)
        if isinstance(fmt, CodebookFormat):
            saturated = (code == 0) | (code == len(fmt.levels) - 1)
        elif isinstance(fmt, IntFormat):
            if fmt.signed:
                # Two's complement puts the two outer intervals next to one another.
                saturated = (code >= int(fmt.qmax)) & (
                    code <= (int(fmt.qmin) & lane_mask)
                )
            else:
                saturated = (code == 0) | (code >= int(fmt.qmax))
        else:
            # E2M1 encodes both signs of 6 with all three magnitude bits set.
            saturated = (code & 7) == 7
        if lane >= lanes - pad_last:
            saturated &= jnp.arange(values.shape[-1]) != values.shape[-1] - 1
        counts = counts + saturated.astype(jnp.uint8)
    return jnp.sum(counts, dtype=jnp.float32)


class _Rate(NamedTuple):
    count: Array
    size: Array

    @property
    def fraction(self) -> Array:
        return self.count / self.size


class _Health(NamedTuple):
    scale_min: Array | None
    scale_max: Array | None
    nonfinite: Array
    at_eps: _Rate | None
    saturation: _Rate | None


type _HealthInput = tuple[QArray | StaticQuantizer | LearnedQuantizer, Array | None]


def _health_inputs(
    model: Any, frozen: Any, include_qarray: bool
) -> dict[str, _HealthInput]:
    if type(include_qarray) is not bool:
        msg = f"include_qarray must be a bool, got {include_qarray!r}"
        raise TypeError(msg)
    target = model if frozen is None else _combine_pair(model, frozen)
    inputs: dict[str, _HealthInput] = {}
    for _, path, leaf, _ in iter_tree_leaves(target):
        if not is_atomic_node(leaf):
            continue
        leaf._check_integrity(path=path)
        if isinstance(leaf, QArray) and not include_qarray:
            continue
        q, weight = (
            (leaf.quantizer, leaf.weight)
            if isinstance(leaf, FakeQuantized)
            else (leaf, None)
        )
        if not isinstance(q, DynamicQuantizer):
            inputs[path] = (q, weight)
    return inputs


def _measure_health(item: _HealthInput, axes: tuple[str, ...]) -> _Health:
    q, weight = item

    def rate(count: Array, size: int) -> _Rate:
        return _Rate(_psum_over(count, axes), _psum_over(jnp.float32(size), axes))

    at_eps = None
    if isinstance(q, LearnedQuantizer):
        scale, global_scale = q.scale(), None
        if q.raw_scale.size:
            clamped = q.raw_scale.astype(jnp.float32) <= jnp.float32(q.spec.eps)
            at_eps = rate(jnp.sum(clamped, dtype=jnp.float32), q.raw_scale.size)
    else:
        scale, global_scale = q.scale, q.global_scale
    low, high, bad = _inspect_scale_extrema(scale, global_scale, axes)

    saturation = None
    if isinstance(q, QArray) and q.values.size:
        sat_count = _saturated_codes(q.values, q.encoding.format, q.packed, q.pad_last)
        saturation = rate(sat_count, math.prod(q.logical_shape))
    elif not isinstance(q, QArray) and weight is not None and weight.size:
        enc = q.spec.encoding
        gran = enc.scales[0].granularity
        view = compute_blocked_view(gran, weight.shape)
        w_view = weight.astype(jnp.float32).reshape(view.x_view_shape)
        zp = q.zero_point() if isinstance(q, LearnedQuantizer) else q.zero_point
        lo, hi = numerics.representable_range(enc, scale, zp, global_scale=global_scale)
        lo_view = lo.reshape(scale_to_blocked_view_shape(gran, lo.shape))
        hi_view = hi.reshape(scale_to_blocked_view_shape(gran, hi.shape))
        sat_count = jnp.sum(
            (w_view <= lo_view) | (w_view >= hi_view), dtype=jnp.float32
        )
        saturation = rate(sat_count, weight.size)
    return _Health(
        low if scale.size else None,
        high if scale.size else None,
        bad,
        at_eps,
        saturation,
    )


def _summarize_health(
    rows: dict[str, _Health], *, host: bool, has_e8m0: bool
) -> dict[str, Any]:
    xp = np if host else jnp
    zero = xp.float32(0)

    def extrema(values: list[Array], *, take_max: bool) -> Any:
        if host:
            if not values:
                return zero
            return np.max(values) if take_max else np.min(values)
        return _reduce_global_extrema(values, has_e8m0=has_e8m0, take_max=take_max)

    def fraction(rates: list[_Rate]) -> Any:
        if not rates:
            return zero
        counts, sizes = zip(*rates, strict=True)
        return xp.sum(xp.stack(counts)) / xp.sum(xp.stack(sizes))

    per_leaf = {
        path: {
            "scale_min": zero if r.scale_min is None else r.scale_min,
            "scale_max": zero if r.scale_max is None else r.scale_max,
            "nonfinite_scale_count": r.nonfinite,
            "scale_at_eps_fraction": zero if r.at_eps is None else r.at_eps.fraction,
            "saturation_fraction": zero
            if r.saturation is None
            else r.saturation.fraction,
        }
        for path, r in rows.items()
    }
    return {
        "scale_min": extrema(
            [r.scale_min for r in rows.values() if r.scale_min is not None],
            take_max=False,
        ),
        "scale_max": extrema(
            [r.scale_max for r in rows.values() if r.scale_max is not None],
            take_max=True,
        ),
        "nonfinite_scale_count": xp.sum(
            xp.stack([r.nonfinite for r in rows.values()]), dtype=xp.int32
        )
        if rows
        else xp.int32(0),
        "scale_at_eps_fraction": fraction(
            [r.at_eps for r in rows.values() if r.at_eps is not None]
        ),
        "saturation_fraction": fraction(
            [r.saturation for r in rows.values() if r.saturation is not None]
        ),
        "per_leaf": per_leaf,
    }


def quantizer_health(
    model: Any,
    frozen: Any = None,
    *,
    partition_axes: tuple[str, ...] | None = None,
    include_qarray: bool = False,
) -> dict[str, Any]:
    """Pure-JAX health telemetry for use under JIT or named-axis transforms."""
    axes = _validate_collective_axes(partition_axes)
    inputs = _health_inputs(model, frozen, include_qarray)
    rows = {path: _measure_health(item, axes) for path, item in inputs.items()}
    has_e8m0 = any(
        not isinstance(q, LearnedQuantizer) and q.scale.dtype == _E8M0_DTYPE
        for q, _ in inputs.values()
    )
    return _summarize_health(rows, host=False, has_e8m0=has_e8m0)


@jax.jit
def _health_batch(items: tuple[_HealthInput, ...]) -> _Health:
    rows = [_measure_health(item, ()) for item in items]
    return jax.tree.map(lambda *arrays: jnp.stack(arrays), *rows)


def quantizer_health_host(
    model: Any, frozen: Any = None, *, include_qarray: bool = False
) -> dict[str, Any]:
    """Compute :func:`quantizer_health` outside transforms and return Python scalars.

    Equal layouts share bounded compiled programs. Only the columns of the
    report move to the host, including when inspecting resident packed tables.
    """
    inputs = _health_inputs(model, frozen, include_qarray)
    groups: dict[Any, list[str]] = {}
    for path, item in inputs.items():
        arrays, structure = jax.tree.flatten(item)
        layout = tuple((a.shape, a.dtype, getattr(a, "sharding", None)) for a in arrays)
        groups.setdefault((structure, layout), []).append(path)

    # Reuse the program across layers without stacking the weights themselves.
    pending = [
        (paths, _health_batch(tuple(inputs[p] for p in paths)))
        for group in groups.values()
        for paths in itertools.batched(group, 16)
    ]
    rows = {}
    for paths, columns in jax.device_get(pending):
        for i, path in enumerate(paths):
            rows[path] = jax.tree.map(operator.itemgetter(i), columns)
    result = _summarize_health(
        {path: rows[path] for path in inputs}, host=True, has_e8m0=False
    )
    return jax.tree.map(lambda a: a.item(), result)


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
    if leaf.quantizer.spec.rounding != "stochastic":
        return leaf.quantizer(leaf.weight, out_dtype=jnp.float32)
    spec, scale, zp, gs = leaf._freeze_params()
    return numerics.fake_quant(
        leaf.weight,
        spec,
        scale=scale,
        zero_point=zp,
        global_scale=gs,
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
            spec, scale, zp, gs = leaf._freeze_params()
            codes, _, _, _ = numerics.quantize_raw(
                leaf.weight, spec, scale=scale, zero_point=zp, global_scale=gs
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
            different = _widen_codes(c0) != _widen_codes(c1)
            flips = _psum_over(jnp.sum(different, dtype=jnp.float32), axes)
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


def _scaled_power(x: Array, y: Array) -> Array:
    """Three scaled sums of squares, following Blue's norm algorithm."""
    magnitude = jnp.abs(x - y)
    small = (magnitude < 2.0**-48) & (x != y)
    large = magnitude > 2.0**40
    # Subtract *after* scaling to preserve tiny residuals and handle
    # opposite signs near FLT_MAX. Only combine the three scalars in FP64.
    scale = jnp.where(small, 2.0**88, jnp.where(large, 2.0**-96, 1.0)).astype(
        jnp.float32
    )
    squared = jnp.square(x * scale - y * scale)
    high = jnp.sum(jnp.where(large, squared, 0.0))
    low = jnp.sum(jnp.where(small, squared, 0.0))
    mid = jnp.sum(jnp.where(large | small, 0.0, squared))
    return (
        high.astype(jnp.float64) * 2.0**192
        + mid.astype(jnp.float64)
        + low.astype(jnp.float64) * 2.0**-176
    )


@jax.jit
def _signal_and_noise(reference: Array, reconstructed: Array) -> tuple[Array, Array]:
    def scaled(x: Array, y: Array) -> tuple[Array, Array]:
        return _scaled_power(x, jnp.float32(0)), _scaled_power(x, y)

    def cpu(x: Array, y: Array) -> tuple[Array, Array]:
        # Distinct conversions let XLA fuse each into its reduction instead
        # of retaining a shared full-size float64 intermediate.
        signal = jnp.sum(jnp.square(jnp.abs(x).astype(jnp.float64)))
        error = x.astype(jnp.float64) - y.astype(jnp.float64)
        return signal, jnp.sum(jnp.square(error))

    with jax.enable_x64(True):
        signal, noise = jax.lax.platform_dependent(
            reference, reconstructed, cpu=cpu, default=scaled
        )
        ratio = noise / jnp.where(signal == 0, 1.0, signal)
        relative = jnp.where((signal == 0) & (noise > 0), jnp.inf, jnp.sqrt(ratio))
        db = jnp.where((signal == 0) & (noise == 0), 0.0, -20.0 * jnp.log10(relative))
        return db.astype(jnp.float32), relative.astype(jnp.float32)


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
        sqnr_db, rel_l2_error = _signal_and_noise(ref_f32, q_hat)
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


def _qarray_nbytes(leaf: QArray, *, packed: bool | None) -> int:
    if packed is None or packed == leaf.packed:
        return leaf.nbytes
    values, _, _, _ = leaf.encoding._values_layout(leaf.logical_shape, packed=packed)
    return leaf.nbytes - _leaf_array_nbytes(leaf.values) + _leaf_array_nbytes(values)


def tree_nbytes(tree: Any, *, packed: bool | None = False) -> int:
    """Count payload bytes with QArrays unpacked (False), packed (True) or as stored (None)."""
    if packed is not None and type(packed) is not bool:
        msg = f"packed must be a bool or None, got {packed!r}"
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
    "quantizer_health_host",
    "tree_nbytes",
]
