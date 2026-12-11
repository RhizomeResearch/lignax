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
from lignax.formats import compute_pad_last, lanes_per_byte
from lignax.paths import _is_real_float_leaf, iter_tree_leaves, map_tree_leaves
from lignax.qarray import QArray
from lignax.quantizer import (
    DynamicQuantizer,
    FakeQuantized,
    LearnedQuantizer,
    StaticQuantizer,
)
from lignax.rounding import _E8M0_DTYPE
from lignax.spec import (
    compute_blocked_view,
    scale_to_blocked_view_shape,
)

if TYPE_CHECKING:
    from jax import Array


def clip_latent(
    model: Any,
    *,
    learned_margin_steps: float = 0.5,
    return_metrics: bool = False,
) -> Any:
    """Clip latent QAT weights to their representable bounds (plus ULP-floored margin for LearnedQuantizer)."""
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

    def _clip_leaf(
        _kp: tuple[Any, ...], path: str, leaf: Any, _anc: tuple[Any, ...]
    ) -> Any:
        nonlocal total_elems

        if isinstance(leaf, (QArray, StaticQuantizer, LearnedQuantizer)):
            leaf._check_integrity(path=path)
            return leaf
        if not isinstance(leaf, FakeQuantized):
            return leaf

        leaf._check_integrity(path=path)
        q = leaf.quantizer
        if isinstance(q, DynamicQuantizer):
            return leaf

        w = leaf.weight
        w_dtype = w.dtype
        w_finfo = jnp.finfo(w_dtype)
        eff_max = min(float(w_finfo.max), f32_max)
        fmax_f32 = jnp.float32(eff_max)

        enc = q.spec.encoding
        gran = enc.scales[0].granularity
        view = compute_blocked_view(gran, w.shape, path=path)
        w_view = w.reshape(view.x_view_shape)

        if isinstance(q, StaticQuantizer):
            lo, hi = numerics.representable_range(
                enc, q.scale, q.zero_point, global_scale=q.global_scale
            )
            eff_scale: Array | None = None
            new_q: StaticQuantizer | LearnedQuantizer = q
        else:
            assert isinstance(q, LearnedQuantizer)
            eff_scale = q.scale(n_group=None)
            zp = q.zero_point(n_group=None)
            lo, hi = numerics.representable_range(enc, eff_scale, zp)
            new_raw_scale = jnp.maximum(
                q.raw_scale, jnp.asarray(q.spec.eps, dtype=q.raw_scale.dtype)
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
            new_q = LearnedQuantizer(
                base_scale=q.base_scale,
                raw_scale=new_raw_scale,
                raw_zero_point=new_raw_zp,
                spec=q.spec,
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
            weight=w_clipped, quantizer=new_q, compute_dtype=leaf.compute_dtype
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

    clipped_model = map_tree_leaves(model, _clip_leaf)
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


def quantizer_health(model: Any) -> dict[str, Any]:
    """Pure-JAX JIT-safe quantizer health telemetry across wrapped and standalone quantizers."""
    per_leaf: dict[str, dict[str, Array]] = {}
    leaf_mins: list[Array] = []
    leaf_maxs: list[Array] = []
    leaf_nonfinites: list[Array] = []
    has_e8m0 = False
    eps_nums: list[Array] = []
    eps_denom = 0
    sat_nums: list[Array] = []
    sat_denom = 0

    for _kp, path, leaf, _anc in iter_tree_leaves(model):
        if isinstance(leaf, QArray):
            leaf._check_integrity(path=path)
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
            raw_s_f32 = q.raw_scale.astype(jnp.float32)
            if raw_s_f32.size > 0:
                at_eps_count = jnp.sum(
                    (raw_s_f32 <= jnp.float32(q.spec.eps)).astype(jnp.float32)
                )
                leaf_eps_frac = at_eps_count / jnp.float32(raw_s_f32.size)
                eps_nums.append(at_eps_count)
                eps_denom += raw_s_f32.size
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
            leaf_eps_frac = jnp.zeros((), dtype=jnp.float32)

        if eff_scale.size > 0:
            if (
                isinstance(q, StaticQuantizer)
                and q.global_scale is None
                and q.scale.dtype == _E8M0_DTYPE
            ):
                # Reduce in uint8 code order so XLA CPU DAZ/FTZ does not flush 0x00 (2^-127) to 0.0.
                has_e8m0 = True
                u = jax.lax.bitcast_convert_type(q.scale, jnp.uint8)
                is_nan = u == jnp.uint8(255)
                has_nan = jnp.any(is_nan)
                nonfinite = jnp.sum(is_nan.astype(jnp.int32))
                min_f32 = jax.lax.bitcast_convert_type(
                    jnp.min(u), jnp.float8_e8m0fnu
                ).astype(jnp.float32)
                s_min = jnp.where(has_nan, jnp.float32(jnp.nan), min_f32)
                s_max = jax.lax.bitcast_convert_type(
                    jnp.max(u), jnp.float8_e8m0fnu
                ).astype(jnp.float32)
            else:
                s_min = jnp.min(eff_scale)
                s_max = jnp.max(eff_scale)
                nonfinite = jnp.sum((~jnp.isfinite(eff_scale)).astype(jnp.int32))
            leaf_mins.append(s_min)
            leaf_maxs.append(s_max)
            leaf_nonfinites.append(nonfinite)
        else:
            s_min = jnp.zeros((), dtype=jnp.float32)
            s_max = jnp.zeros((), dtype=jnp.float32)
            nonfinite = jnp.zeros((), dtype=jnp.int32)

        if weight is not None and weight.size > 0:
            view = compute_blocked_view(gran, weight.shape, path=path)
            w_view = weight.astype(jnp.float32).reshape(view.x_view_shape)
            lo, hi = numerics.representable_range(
                enc, s_for_range, zp, global_scale=gs_for_range
            )
            lo_view = lo.reshape(scale_to_blocked_view_shape(gran, lo.shape))
            hi_view = hi.reshape(scale_to_blocked_view_shape(gran, hi.shape))
            sat_count = jnp.sum(
                ((w_view <= lo_view) | (w_view >= hi_view)).astype(jnp.float32)
            )
            leaf_sat_frac = sat_count / jnp.float32(weight.size)
            sat_nums.append(sat_count)
            sat_denom += weight.size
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
            if eps_denom == 0
            else jnp.sum(jnp.stack(eps_nums)) / jnp.float32(eps_denom)
        ),
        "nonfinite_scale_count": (
            jnp.zeros((), dtype=jnp.int32)
            if not leaf_nonfinites
            else jnp.sum(jnp.stack(leaf_nonfinites))
        ),
        "saturation_fraction": (
            jnp.zeros((), dtype=jnp.float32)
            if sat_denom == 0
            else jnp.sum(jnp.stack(sat_nums)) / jnp.float32(sat_denom)
        ),
        "per_leaf": per_leaf,
    }


def _reconstruct_f32_deterministic(leaf: QArray | FakeQuantized) -> Array:
    if isinstance(leaf, QArray):
        return leaf.dequantize(jnp.float32)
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
    "quantization_snr",
    "quantizer_health",
    "tree_nbytes",
]
