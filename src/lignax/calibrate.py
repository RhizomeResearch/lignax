"""Single-pass outlier-safe range calibration histograms, offline solvers, and scale bridges."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import jax
import jax.core
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np

from lignax import formats, numerics
from lignax.errors import _safe_getattr
from lignax.qarray import QArray, quantize
from lignax.quantizer import LearnedQuantizer, StaticQuantizer
from lignax.rounding import (
    _E8M0_DTYPE,
    _check_real_floating,
    _hard_clip,
    _scale_input,
    round_to,
)
from lignax.spec import (
    AbsMax,
    Block,
    Block2D,
    Channel,
    Encoding,
    Fixed,
    Learned,
    MinMax,
    QSpec,
    Tensor,
    _require_pos_finite_float,
    compute_blocked_view,
    fixed,
    normalize_float_dtype_name,
    scale_to_blocked_view_shape,
    validate_aux_data_object,
)

if TYPE_CHECKING:
    from jax import Array
    from jax.typing import DTypeLike

HistogramLayout = Literal["log_linear", "linear"]
CalibrationMethod = Literal["minmax", "percentile", "mse", "estimate"]

_TWO_POW_32_F32 = jnp.float32(4294967296.0)
_VALID_HIST_LAYOUTS: frozenset[str] = frozenset({"log_linear", "linear"})


def _add_u64(a_lo: Array, a_hi: Array, b_lo: Array, b_hi: Array) -> tuple[Array, Array]:
    """Overflow-safe 64-bit unsigned integer addition represented as split ``(lo, hi)`` ``uint32`` arrays."""
    alo = jnp.asarray(a_lo, dtype=jnp.uint32)
    ahi = jnp.asarray(a_hi, dtype=jnp.uint32)
    blo = jnp.asarray(b_lo, dtype=jnp.uint32)
    bhi = jnp.asarray(b_hi, dtype=jnp.uint32)
    lo = alo + blo
    carry = (lo < alo).astype(jnp.uint32)
    hi = ahi + bhi + carry
    return lo, hi


def _u64_to_f32(lo: Array, hi: Array) -> Array:
    return (
        jnp.asarray(lo, dtype=jnp.float32)
        + jnp.asarray(hi, dtype=jnp.float32) * _TWO_POW_32_F32
    )


def _u64_is_zero(lo: Array, hi: Array) -> Array:
    return (jnp.asarray(lo, dtype=jnp.uint32) == jnp.uint32(0)) & (
        jnp.asarray(hi, dtype=jnp.uint32) == jnp.uint32(0)
    )


def _u64_is_nonzero(lo: Array, hi: Array) -> Array:
    return (jnp.asarray(lo, dtype=jnp.uint32) != jnp.uint32(0)) | (
        jnp.asarray(hi, dtype=jnp.uint32) != jnp.uint32(0)
    )


def _combine_np_u64(lo_obj: Any, hi_obj: Any) -> np.ndarray:
    combined = np.array(hi_obj, dtype=np.uint64, copy=True)
    combined <<= np.uint64(32)
    combined |= np.asarray(lo_obj, dtype=np.uint32)
    return combined


def _split_np_u32(val_u64: np.ndarray | np.uint64) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(val_u64, dtype=np.uint64)
    return (
        np.asarray(arr & np.uint64(0xFFFFFFFF), dtype=np.uint32),
        np.asarray(arr >> np.uint64(32), dtype=np.uint32),
    )


_COUNTER_CHUNK_SIZE = 1 << 30


def _count_u64(x: Array, count: Callable[[Array], Array]) -> tuple[Array, Array]:
    """Bound each reduction or scatter so even a single hot bin fits in uint32."""
    chunk = _COUNTER_CHUNK_SIZE
    lo = count(x[..., :chunk])
    hi = jnp.zeros_like(lo)
    for start in range(chunk, x.shape[-1], chunk):
        part = count(x[..., start : start + chunk])
        lo, hi = _add_u64(lo, hi, part, jnp.uint32(0))
    return lo, hi


def _sum_mask_u64(mask: Array) -> tuple[Array, Array]:
    return _count_u64(mask, lambda m: jnp.sum(m, axis=-1, dtype=jnp.uint32))


def _log_bin(
    x: Array, center: int, exp_min: int, mantissa_bits: int
) -> tuple[Array, Array]:
    """Return signed bin indices and the unclamped magnitude index for diagnostics."""
    bits = jax.lax.bitcast_convert_type(x, jnp.uint32)
    magnitude = bits & jnp.uint32(0x7FFFFFFF)
    # Adjacent exponent and high mantissa bits form a contiguous index.
    raw = (magnitude >> jnp.uint32(23 - mantissa_bits)).astype(jnp.int32)
    raw -= (exp_min + 127) << mantissa_bits
    offset = jnp.where(magnitude == 0, 0, jnp.clip(raw, 0, center - 1) + 1)
    return center + jnp.where(bits >= jnp.uint32(0x80000000), -offset, offset), raw


def _interval_scale(lo: Array, hi: Array) -> Array:
    # Keep both the interval width and its reciprocal normal on accelerators.
    peak = jnp.maximum(jnp.abs(lo), jnp.abs(hi))
    return jnp.where(peak > 2.0**95, 2.0**-32, jnp.where(peak < 2.0**-90, 2.0**64, 1.0))


def _linear_edge(lo: Array, hi: Array, index: Array, num_bins: int) -> Array:
    """Interpolate scaled endpoints without displacing a zero-crossing edge."""
    i = index.astype(jnp.float32)
    weighted = (lo * (num_bins - i) + hi * i) / num_bins
    return jnp.where((lo < 0) & (hi > 0), weighted, lo + (hi - lo) * (i / num_bins))


def _linear_bin(x: Array, lo: Array, hi: Array, num_bins: int) -> Array:
    factor = _interval_scale(lo, hi)
    left, right = lo * factor, hi * factor
    span = right - left
    scaled = jnp.clip(x, lo, hi) * factor
    rel = (scaled - left) / jnp.where(span > 0, span, 1.0)
    # Subtracting a large negative lower bound can round a tiny negative x
    # onto the zero edge. Compare to the nearest actual edge before flooring.
    near = jnp.rint(rel * num_bins).astype(jnp.int32)
    edge = _linear_edge(left, right, near, num_bins)
    idx = jnp.clip(near - (scaled < edge).astype(jnp.int32), 0, num_bins - 1)
    return jnp.where(x > hi, num_bins - 1, idx)


def _validate_log_linear_params(
    exp_min: int, exp_max: int, mantissa_bits: int, num_bins: int | None
) -> int:
    if type(exp_min) is not int or type(exp_max) is not int:
        msg = f"exp_min and exp_max must be ints, got ({exp_min!r}, {exp_max!r})"
        raise ValueError(msg)
    if not (-126 <= exp_min <= exp_max <= 126):
        msg = f"Expected -126 <= exp_min <= exp_max <= 126, got ({exp_min}, {exp_max})"
        raise ValueError(msg)
    if type(mantissa_bits) is not int or not (0 <= mantissa_bits <= 12):
        msg = f"mantissa_bits must be an int in [0, 12], got {mantissa_bits!r}"
        raise ValueError(msg)
    expected = 2 * (exp_max - exp_min + 1) * (1 << mantissa_bits) + 1
    if num_bins is not None and (type(num_bins) is not int or num_bins != expected):
        msg = (
            f"log_linear num_bins must be None or {expected} for "
            f"(exp_min={exp_min}, exp_max={exp_max}, mantissa_bits={mantissa_bits}), got {num_bins!r}"
        )
        raise ValueError(msg)
    return expected


def _resolve_encoding_and_eps(
    encoding_or_spec: Encoding | QSpec, eps: float | None
) -> tuple[Encoding, float]:
    if isinstance(encoding_or_spec, QSpec):
        enc = encoding_or_spec.encoding
        eff_eps = encoding_or_spec.eps if eps is None else eps
    elif isinstance(encoding_or_spec, Encoding):
        enc = encoding_or_spec
        eff_eps = 1e-7 if eps is None else eps
    else:
        msg = f"Expected Encoding or QSpec, got {type(encoding_or_spec).__name__}"
        raise TypeError(msg)
    return enc, _require_pos_finite_float(eff_eps, "eps")


def _validate_hist_structure(hist: Histogram) -> tuple[int, ...]:
    validate_aux_data_object(
        (hist.layout, hist.num_bins, hist.exp_min, hist.exp_max, hist.mantissa_bits),
        context="Histogram.aux_data",
    )
    if hist.layout not in _VALID_HIST_LAYOUTS:
        msg = f"Unsupported Histogram layout {hist.layout!r}"
        raise ValueError(msg)
    if hist.layout == "log_linear":
        _validate_log_linear_params(
            hist.exp_min, hist.exp_max, hist.mantissa_bits, hist.num_bins
        )
    elif type(hist.num_bins) is not int or hist.num_bins < 1:
        msg = f"num_bins must be a positive int, got {hist.num_bins!r}"
        raise ValueError(msg)

    req_fields = (
        "counts_lo",
        "counts_hi",
        "min_val",
        "max_val",
        "sample_count_lo",
        "sample_count_hi",
        "nonfinite_count_lo",
        "nonfinite_count_hi",
        "underflow_count_lo",
        "underflow_count_hi",
        "overflow_count_lo",
        "overflow_count_hi",
        "bounds_mismatch",
    )
    for fname in req_fields:
        val = getattr(hist, fname)
        if val is None or not hasattr(val, "shape"):
            msg = f"Histogram.{fname} must be a non-None array"
            raise ValueError(msg)

    s_shape = tuple(hist.min_val.shape)
    exp_counts_shape = (*s_shape, hist.num_bins)
    if (
        tuple(hist.counts_lo.shape) != exp_counts_shape
        or tuple(hist.counts_hi.shape) != exp_counts_shape
    ):
        msg = (
            f"Histogram counts shapes ({tuple(hist.counts_lo.shape)}, {tuple(hist.counts_hi.shape)}) "
            f"must match expected {exp_counts_shape}"
        )
        raise ValueError(msg)
    for fname in req_fields[3:-1]:
        if tuple(getattr(hist, fname).shape) != s_shape:
            msg = f"Histogram.{fname} shape {tuple(getattr(hist, fname).shape)} must match scale_shape {s_shape}"
            raise ValueError(msg)
    if tuple(hist.bounds_mismatch.shape) != ():
        msg = f"Histogram.bounds_mismatch must be a 0D scalar, got shape {tuple(hist.bounds_mismatch.shape)}"
        raise ValueError(msg)
    if hist.layout == "linear":
        for lname in ("linear_lo", "linear_hi"):
            lval = getattr(hist, lname)
            if (
                lval is None
                or not hasattr(lval, "shape")
                or tuple(lval.shape) != s_shape
            ):
                msg = f"Histogram.{lname} must be a non-None array of shape {s_shape} when layout='linear'"
                raise ValueError(msg)
    elif hist.linear_lo is not None or hist.linear_hi is not None:
        msg = "Histogram.linear_lo and linear_hi must be None for log_linear bins"
        raise ValueError(msg)
    return s_shape


# ---------------------------------------------------------------------------
# Histogram PyTree Container
# ---------------------------------------------------------------------------


@jtu.register_dataclass
@dataclass(frozen=True, eq=False)
class Histogram:
    """Dual-layout overflow-safe associative calibration histogram PyTree."""

    _lignax_frozen_stat_node: ClassVar[bool] = True

    counts_lo: Any
    counts_hi: Any
    min_val: Any
    max_val: Any
    linear_lo: Any
    linear_hi: Any
    sample_count_lo: Any
    sample_count_hi: Any
    nonfinite_count_lo: Any
    nonfinite_count_hi: Any
    underflow_count_lo: Any
    underflow_count_hi: Any
    overflow_count_lo: Any
    overflow_count_hi: Any
    bounds_mismatch: Any
    layout: str = field(default="log_linear", metadata={"static": True})
    num_bins: int = field(default=2305, metadata={"static": True})
    exp_min: int = field(default=-20, metadata={"static": True})
    exp_max: int = field(default=15, metadata={"static": True})
    mantissa_bits: int = field(default=5, metadata={"static": True})

    @classmethod
    def observe(
        cls,
        x: Array,
        encoding_or_spec: Encoding | QSpec | None = None,
        *,
        layout: HistogramLayout = "log_linear",
        reduce_axes: tuple[int, ...] | None = None,
        keepdims: bool | None = None,
        valid_mask: Array | None = None,
        linear_bounds: tuple[Array | float, Array | float] | None = None,
        num_bins: int | None = None,
        exp_min: int = -20,
        exp_max: int = 15,
        mantissa_bits: int = 5,
        max_channels: int = 16384,
    ) -> Histogram:
        """Observe a batch ``x`` into a single-pass ``log_linear`` or fixed-edge ``linear`` histogram."""
        _check_real_floating(x, name="x")
        if type(layout) is not str or layout not in _VALID_HIST_LAYOUTS:
            msg = f"layout must be 'log_linear' or 'linear', got {layout!r}"
            raise ValueError(msg)
        if encoding_or_spec is not None and reduce_axes is not None:
            msg = "encoding_or_spec and reduce_axes are mutually exclusive"
            raise ValueError(msg)
        if keepdims is not None and type(keepdims) is not bool:
            msg = f"keepdims must be a bool or None, got {keepdims!r}"
            raise ValueError(msg)
        if type(max_channels) is not int or max_channels < 1:
            msg = f"max_channels must be a positive int, got {max_channels!r}"
            raise ValueError(msg)

        ndim = x.ndim
        is_channel_gran = False
        if encoding_or_spec is not None:
            enc, _ = _resolve_encoding_and_eps(encoding_or_spec, None)
            gran = enc.scales[0].granularity
            if isinstance(gran, (Block, Block2D)):
                msg = (
                    "Histogram.observe does not support Block or Block2D granularities; "
                    "pass the array directly to calibrate.minmax, calibrate.percentile, or calibrate.mse"
                )
                raise ValueError(msg)
            if isinstance(gran, Tensor) and gran.reduce_axes is None:
                norm_reduce = tuple(range(ndim))
                eff_keepdims = False if keepdims is None else keepdims
            else:
                assert gran.reduce_axes is not None
                is_channel_gran = isinstance(gran, Channel)
                resolved: list[int] = []
                for ax in gran.reduce_axes:
                    pos = ndim + ax
                    if pos < 0:
                        msg = f"Axis {ax} is out of range for shape {tuple(x.shape)} (ndim={ndim})"
                        raise ValueError(msg)
                    resolved.append(pos)
                norm_reduce = tuple(sorted(resolved))
                eff_keepdims = True if keepdims is None else keepdims
        elif reduce_axes is not None:
            if type(reduce_axes) is not tuple:
                msg = f"reduce_axes must be a tuple of ints, got {type(reduce_axes).__name__}"
                raise ValueError(msg)
            seen: set[int] = set()
            for ax in reduce_axes:
                if type(ax) is not int:
                    msg = f"reduce_axes entries must be ints, got {type(ax).__name__}"
                    raise ValueError(msg)
                pos = ax if ax >= 0 else ndim + ax
                if pos < 0 or pos >= ndim:
                    msg = f"Axis {ax} out of range for shape {tuple(x.shape)} (ndim={ndim})"
                    raise ValueError(msg)
                if pos in seen:
                    msg = f"Duplicate axis {ax} in reduce_axes"
                    raise ValueError(msg)
                seen.add(pos)
            norm_reduce = tuple(sorted(seen))
            eff_keepdims = False if keepdims is None else keepdims
            is_channel_gran = len(norm_reduce) < ndim
        else:
            norm_reduce = tuple(range(ndim))
            eff_keepdims = False if keepdims is None else keepdims

        reduced_set = set(norm_reduce)
        kept_axes = tuple(i for i in range(ndim) if i not in reduced_set)
        kept_shape = tuple(x.shape[i] for i in kept_axes)
        scale_shape = (
            tuple(1 if i in reduced_set else x.shape[i] for i in range(ndim))
            if eff_keepdims
            else kept_shape
        )
        n_channels = math.prod(kept_shape)
        if (is_channel_gran or n_channels > 1) and n_channels > max_channels:
            msg = f"Histogram channel count {n_channels} exceeds max_channels={max_channels}"
            raise ValueError(msg)

        if layout == "log_linear":
            if linear_bounds is not None:
                msg = "linear_bounds is only valid when layout='linear'"
                raise ValueError(msg)
            b_count = _validate_log_linear_params(
                exp_min, exp_max, mantissa_bits, num_bins
            )
            eff_exp_min, eff_exp_max, eff_mbits = exp_min, exp_max, mantissa_bits
            lin_lo_out: Array | None = None
            lin_hi_out: Array | None = None
            lin_lo_c: Array | None = None
            lin_hi_c: Array | None = None
            bounds_bad_any = jnp.bool_(False)
        else:
            if linear_bounds is None:
                msg = "linear_bounds=(lo, hi) is required when layout='linear'"
                raise ValueError(msg)
            if not isinstance(linear_bounds, tuple) or len(linear_bounds) != 2:
                msg = "linear_bounds must be a 2-tuple (lo, hi)"
                raise ValueError(msg)
            eff_bins = 2048 if num_bins is None else num_bins
            if type(eff_bins) is not int or eff_bins < 1:
                msg = f"num_bins must be a positive int, got {eff_bins!r}"
                raise ValueError(msg)
            b_count = eff_bins
            eff_exp_min, eff_exp_max, eff_mbits = 0, 0, 0

            raw_lo, raw_hi = linear_bounds
            for b_name, b_val in (
                ("linear_bounds[0]", raw_lo),
                ("linear_bounds[1]", raw_hi),
            ):
                if isinstance(b_val, bool):
                    msg = f"{b_name} must be a real float or floating array, got bool"
                    raise TypeError(msg)
                if not isinstance(b_val, (int, float)):
                    _check_real_floating(jnp.asarray(b_val), name=b_name)
            lo_arr = jnp.asarray(raw_lo, dtype=jnp.float32)
            hi_arr = jnp.asarray(raw_hi, dtype=jnp.float32)
            if (
                jnp.broadcast_shapes(scale_shape, tuple(lo_arr.shape)) != scale_shape
                or jnp.broadcast_shapes(scale_shape, tuple(hi_arr.shape)) != scale_shape
            ):
                msg = (
                    f"linear_bounds shapes ({tuple(lo_arr.shape)}, {tuple(hi_arr.shape)}) "
                    f"are not broadcast-compatible with scale_shape {scale_shape}"
                )
                raise ValueError(msg)
            lin_lo_out = jnp.broadcast_to(lo_arr, scale_shape)
            lin_hi_out = jnp.broadcast_to(hi_arr, scale_shape)
            bad_slice = (
                (~jnp.isfinite(lin_lo_out))
                | (~jnp.isfinite(lin_hi_out))
                | (lin_lo_out > lin_hi_out)
            )
            bounds_bad_any = jnp.any(bad_slice)
            if not isinstance(bounds_bad_any, jax.core.Tracer) and bool(bounds_bad_any):
                msg = "linear_bounds=(lo, hi) must satisfy finite lo <= hi"
                raise ValueError(msg)
            lin_lo_c = lin_lo_out.reshape(n_channels, 1)
            lin_hi_c = lin_hi_out.reshape(n_channels, 1)

        if valid_mask is not None:
            mask_arr = jnp.asarray(valid_mask)
            if not jnp.issubdtype(mask_arr.dtype, jnp.bool_):
                msg = f"valid_mask must have boolean dtype, got {mask_arr.dtype}"
                raise TypeError(msg)
            if jnp.broadcast_shapes(tuple(x.shape), tuple(mask_arr.shape)) != tuple(
                x.shape
            ):
                msg = f"valid_mask shape {tuple(mask_arr.shape)} is not broadcastable to x.shape {tuple(x.shape)}"
                raise ValueError(msg)
            mask_b = jnp.broadcast_to(mask_arr, x.shape)
        else:
            mask_b = jnp.ones(x.shape, dtype=jnp.bool_)

        perm = (*kept_axes, *norm_reduce)
        m_elems = math.prod(x.shape[i] for i in norm_reduce)
        x_f32 = (
            jnp.transpose(x.astype(jnp.float32), perm)
            if perm
            else x.astype(jnp.float32)
        ).reshape(n_channels, m_elems)
        mask_flat = (jnp.transpose(mask_b, perm) if perm else mask_b).reshape(
            n_channels, m_elems
        )

        if n_channels == 0 or m_elems == 0:
            z_cnt = jnp.zeros((*scale_shape, b_count), dtype=jnp.uint32)
            z_sc = jnp.zeros(scale_shape, dtype=jnp.uint32)
            return cls(
                counts_lo=z_cnt,
                counts_hi=z_cnt,
                min_val=jnp.full(scale_shape, jnp.inf, dtype=jnp.float32),
                max_val=jnp.full(scale_shape, -jnp.inf, dtype=jnp.float32),
                linear_lo=lin_lo_out,
                linear_hi=lin_hi_out,
                sample_count_lo=z_sc,
                sample_count_hi=z_sc,
                nonfinite_count_lo=z_sc,
                nonfinite_count_hi=z_sc,
                underflow_count_lo=z_sc,
                underflow_count_hi=z_sc,
                overflow_count_lo=z_sc,
                overflow_count_hi=z_sc,
                bounds_mismatch=bounds_bad_any,
                layout=layout,
                num_bins=b_count,
                exp_min=eff_exp_min,
                exp_max=eff_exp_max,
                mantissa_bits=eff_mbits,
            )

        is_finite = jnp.isfinite(x_f32)
        valid_finite = mask_flat & is_finite
        valid_nonfinite = mask_flat & (~is_finite)

        sample_lo, sample_hi = _sum_mask_u64(valid_finite)
        nonfinite_lo, nonfinite_hi = _sum_mask_u64(valid_nonfinite)

        min_v = jnp.min(
            jnp.where(valid_finite, x_f32, jnp.float32(jnp.inf)), axis=1
        ).reshape(scale_shape)
        max_v = jnp.max(
            jnp.where(valid_finite, x_f32, jnp.float32(-jnp.inf)), axis=1
        ).reshape(scale_shape)

        center = b_count // 2
        if layout == "log_linear":
            idx, raw = _log_bin(x_f32, center, eff_exp_min, eff_mbits)
            # Avoid contention on the exact-zero bin in sparse activations.
            scatter_valid = valid_finite & (idx != center)
            is_under = scatter_valid & (raw < 0)
            is_over = scatter_valid & (raw >= center)
        else:
            assert lin_lo_c is not None and lin_hi_c is not None
            row_valid_bounds = (
                jnp.isfinite(lin_lo_c) & jnp.isfinite(lin_hi_c) & (lin_lo_c <= lin_hi_c)
            )
            scatter_valid = valid_finite & row_valid_bounds
            is_under = scatter_valid & (x_f32 < lin_lo_c)
            is_over = scatter_valid & (x_f32 > lin_hi_c)
            idx = _linear_bin(x_f32, lin_lo_c, lin_hi_c, b_count)

        def scatter_row(indices: Array) -> Array:
            return (
                jnp.zeros(b_count, dtype=jnp.uint32)
                .at[indices]
                .add(jnp.uint32(1), mode="drop")
            )

        under_lo, under_hi = _sum_mask_u64(is_under)
        over_lo, over_hi = _sum_mask_u64(is_over)
        counts_lo_2d, counts_hi_2d = _count_u64(
            jnp.where(scatter_valid, idx, b_count), jax.vmap(scatter_row)
        )
        if layout == "log_linear":
            zero_lo, zero_hi = _sum_mask_u64(valid_finite & (idx == center))
            counts_lo_2d = counts_lo_2d.at[:, center].set(zero_lo)
            counts_hi_2d = counts_hi_2d.at[:, center].set(zero_hi)

        return cls(
            counts_lo=counts_lo_2d.reshape((*scale_shape, b_count)),
            counts_hi=counts_hi_2d.reshape((*scale_shape, b_count)),
            min_val=min_v,
            max_val=max_v,
            linear_lo=lin_lo_out,
            linear_hi=lin_hi_out,
            sample_count_lo=sample_lo.reshape(scale_shape),
            sample_count_hi=sample_hi.reshape(scale_shape),
            nonfinite_count_lo=nonfinite_lo.reshape(scale_shape),
            nonfinite_count_hi=nonfinite_hi.reshape(scale_shape),
            underflow_count_lo=under_lo.reshape(scale_shape),
            underflow_count_hi=under_hi.reshape(scale_shape),
            overflow_count_lo=over_lo.reshape(scale_shape),
            overflow_count_hi=over_hi.reshape(scale_shape),
            bounds_mismatch=bounds_bad_any,
            layout=layout,
            num_bins=b_count,
            exp_min=eff_exp_min,
            exp_max=eff_exp_max,
            mantissa_bits=eff_mbits,
        )

    @classmethod
    def merge(cls, a: Histogram, b: Histogram) -> Histogram:
        """Associative, commutative 64-bit carry-safe device merge of two compatible histograms."""
        if not isinstance(a, Histogram) or not isinstance(b, Histogram):
            msg = "Histogram.merge requires two Histogram instances"
            raise TypeError(msg)
        meta_a = (a.layout, a.num_bins, a.exp_min, a.exp_max, a.mantissa_bits)
        meta_b = (b.layout, b.num_bins, b.exp_min, b.exp_max, b.mantissa_bits)
        if meta_a != meta_b:
            msg = f"Cannot merge Histograms with mismatched static config: {meta_a} vs {meta_b}"
            raise ValueError(msg)
        s_a = _validate_hist_structure(a)
        s_b = _validate_hist_structure(b)
        if s_a != s_b:
            msg = f"Cannot merge Histograms with mismatched shapes: {tuple(a.counts_lo.shape)} vs {tuple(b.counts_lo.shape)}"
            raise ValueError(msg)

        c_lo, c_hi = _add_u64(a.counts_lo, a.counts_hi, b.counts_lo, b.counts_hi)
        s_lo, s_hi = _add_u64(
            a.sample_count_lo, a.sample_count_hi, b.sample_count_lo, b.sample_count_hi
        )
        nf_lo, nf_hi = _add_u64(
            a.nonfinite_count_lo,
            a.nonfinite_count_hi,
            b.nonfinite_count_lo,
            b.nonfinite_count_hi,
        )
        uf_lo, uf_hi = _add_u64(
            a.underflow_count_lo,
            a.underflow_count_hi,
            b.underflow_count_lo,
            b.underflow_count_hi,
        )
        of_lo, of_hi = _add_u64(
            a.overflow_count_lo,
            a.overflow_count_hi,
            b.overflow_count_lo,
            b.overflow_count_hi,
        )
        min_v = jnp.minimum(
            jnp.asarray(a.min_val, dtype=jnp.float32),
            jnp.asarray(b.min_val, dtype=jnp.float32),
        )
        max_v = jnp.maximum(
            jnp.asarray(a.max_val, dtype=jnp.float32),
            jnp.asarray(b.max_val, dtype=jnp.float32),
        )

        mismatch = jnp.asarray(a.bounds_mismatch, dtype=jnp.bool_) | jnp.asarray(
            b.bounds_mismatch, dtype=jnp.bool_
        )
        if a.layout == "linear":
            a_lo_b = jnp.asarray(a.linear_lo, dtype=jnp.float32)
            a_hi_b = jnp.asarray(a.linear_hi, dtype=jnp.float32)
            b_lo_b = jnp.asarray(b.linear_lo, dtype=jnp.float32)
            b_hi_b = jnp.asarray(b.linear_hi, dtype=jnp.float32)
            a_has = _u64_is_nonzero(a.sample_count_lo, a.sample_count_hi)
            b_has = _u64_is_nonzero(b.sample_count_lo, b.sample_count_hi)
            both_has = a_has & b_has
            diff = (
                (a_lo_b != b_lo_b)
                | (a_hi_b != b_hi_b)
                | (~jnp.isfinite(a_lo_b))
                | (~jnp.isfinite(a_hi_b))
                | (~jnp.isfinite(b_lo_b))
                | (~jnp.isfinite(b_hi_b))
            )
            mismatch = mismatch | jnp.any(both_has & diff)
            lin_lo: Array | None = jnp.where(a_has, a_lo_b, b_lo_b)
            lin_hi: Array | None = jnp.where(a_has, a_hi_b, b_hi_b)
        else:
            lin_lo = None
            lin_hi = None

        return cls(
            counts_lo=c_lo,
            counts_hi=c_hi,
            min_val=min_v,
            max_val=max_v,
            linear_lo=lin_lo,
            linear_hi=lin_hi,
            sample_count_lo=s_lo,
            sample_count_hi=s_hi,
            nonfinite_count_lo=nf_lo,
            nonfinite_count_hi=nf_hi,
            underflow_count_lo=uf_lo,
            underflow_count_hi=uf_hi,
            overflow_count_lo=of_lo,
            overflow_count_hi=of_hi,
            bounds_mismatch=mismatch,
            layout=a.layout,
            num_bins=a.num_bins,
            exp_min=a.exp_min,
            exp_max=a.exp_max,
            mantissa_bits=a.mantissa_bits,
        )

    @classmethod
    def merge_host(cls, histograms: Sequence[Histogram]) -> Histogram:
        """Pure-NumPy ``uint64`` CPU merge (zero JAX device calls, fail-closed on bounds mismatches)."""
        if not histograms:
            msg = "Histogram.merge_host requires at least one Histogram"
            raise ValueError(msg)
        first = histograms[0]
        if not isinstance(first, Histogram):
            msg = f"Expected Histogram, got {type(first).__name__}"
            raise TypeError(msg)
        ref_meta = (
            first.layout,
            first.num_bins,
            first.exp_min,
            first.exp_max,
            first.mantissa_bits,
        )
        scale_shape = _validate_hist_structure(first)
        ref_shape = (*scale_shape, first.num_bins)

        acc_counts = np.zeros(ref_shape, dtype=np.uint64)
        acc_sample = np.zeros(scale_shape, dtype=np.uint64)
        acc_nonfinite = np.zeros(scale_shape, dtype=np.uint64)
        acc_under = np.zeros(scale_shape, dtype=np.uint64)
        acc_over = np.zeros(scale_shape, dtype=np.uint64)
        acc_min = np.full(scale_shape, np.inf, dtype=np.float32)
        acc_max = np.full(scale_shape, -np.inf, dtype=np.float32)

        has_seen_nonempty = np.zeros(scale_shape, dtype=np.bool_)
        lin_lo_acc: np.ndarray | None = (
            np.asarray(first.linear_lo, dtype=np.float32).copy()
            if first.layout == "linear"
            else None
        )
        lin_hi_acc: np.ndarray | None = (
            np.asarray(first.linear_hi, dtype=np.float32).copy()
            if first.layout == "linear"
            else None
        )

        for h in histograms:
            if not isinstance(h, Histogram):
                msg = f"Expected Histogram, got {type(h).__name__}"
                raise TypeError(msg)
            meta = (h.layout, h.num_bins, h.exp_min, h.exp_max, h.mantissa_bits)
            if meta != ref_meta:
                msg = f"Cannot merge Histograms with mismatched static config: {ref_meta} vs {meta}"
                raise ValueError(msg)
            if _validate_hist_structure(h) != scale_shape:
                msg = f"Cannot merge Histograms with mismatched shapes: {ref_shape} vs {tuple(h.counts_lo.shape)}"
                raise ValueError(msg)
            if bool(np.any(np.asarray(h.bounds_mismatch, dtype=np.bool_))):
                msg = "Cannot merge Histogram with bounds_mismatch=True"
                raise ValueError(msg)

            s_u64 = _combine_np_u64(h.sample_count_lo, h.sample_count_hi)
            if first.layout == "linear":
                assert lin_lo_acc is not None and lin_hi_acc is not None
                cur_lo = np.asarray(h.linear_lo, dtype=np.float32)
                cur_hi = np.asarray(h.linear_hi, dtype=np.float32)
                if (
                    not bool(np.all(np.isfinite(cur_lo)))
                    or not bool(np.all(np.isfinite(cur_hi)))
                    or not bool(np.all(cur_lo <= cur_hi))
                ):
                    msg = "Histogram has invalid or non-finite linear_bounds"
                    raise ValueError(msg)
                cur_nonempty = s_u64 > np.uint64(0)
                conflict = (
                    has_seen_nonempty
                    & cur_nonempty
                    & ((lin_lo_acc != cur_lo) | (lin_hi_acc != cur_hi))
                )
                if bool(np.any(conflict)):
                    msg = "Cannot merge non-empty linear Histograms with differing linear_lo or linear_hi"
                    raise ValueError(msg)
                adopt = (~has_seen_nonempty) & cur_nonempty
                lin_lo_acc = np.asarray(
                    np.where(adopt, cur_lo, lin_lo_acc), dtype=np.float32
                )
                lin_hi_acc = np.asarray(
                    np.where(adopt, cur_hi, lin_hi_acc), dtype=np.float32
                )
                has_seen_nonempty = np.asarray(
                    has_seen_nonempty | cur_nonempty, dtype=np.bool_
                )

            acc_counts += _combine_np_u64(h.counts_lo, h.counts_hi)
            acc_sample += s_u64
            acc_nonfinite += _combine_np_u64(h.nonfinite_count_lo, h.nonfinite_count_hi)
            acc_under += _combine_np_u64(h.underflow_count_lo, h.underflow_count_hi)
            acc_over += _combine_np_u64(h.overflow_count_lo, h.overflow_count_hi)
            np.minimum(acc_min, np.asarray(h.min_val), out=acc_min)
            np.maximum(acc_max, np.asarray(h.max_val), out=acc_max)

        c_lo, c_hi = _split_np_u32(acc_counts)
        s_lo, s_hi = _split_np_u32(acc_sample)
        nf_lo, nf_hi = _split_np_u32(acc_nonfinite)
        uf_lo, uf_hi = _split_np_u32(acc_under)
        of_lo, of_hi = _split_np_u32(acc_over)

        return cls(
            counts_lo=c_lo,
            counts_hi=c_hi,
            min_val=acc_min,
            max_val=acc_max,
            linear_lo=lin_lo_acc,
            linear_hi=lin_hi_acc,
            sample_count_lo=s_lo,
            sample_count_hi=s_hi,
            nonfinite_count_lo=nf_lo,
            nonfinite_count_hi=nf_hi,
            underflow_count_lo=uf_lo,
            underflow_count_hi=uf_hi,
            overflow_count_lo=of_lo,
            overflow_count_hi=of_hi,
            bounds_mismatch=np.asarray(False, dtype=np.bool_),
            layout=first.layout,
            num_bins=first.num_bins,
            exp_min=first.exp_min,
            exp_max=first.exp_max,
            mantissa_bits=first.mantissa_bits,
        )

    def counts_u64(self) -> np.ndarray:
        """Recombine split ``(counts_lo, counts_hi)`` into a host ``np.uint64`` array."""
        return _combine_np_u64(self.counts_lo, self.counts_hi)

    def __repr__(self) -> str:
        c_shape = _safe_getattr(self.counts_lo, "shape")
        return (
            f"Histogram(layout={self.layout!r}, num_bins={self.num_bins}, "
            f"counts_shape={c_shape})"
        )


# ---------------------------------------------------------------------------
# RangeDiagnostics and CalibratedParams PyTrees
# ---------------------------------------------------------------------------


@jtu.register_dataclass
@dataclass(frozen=True, eq=False)
class RangeDiagnostics:
    """Offline calibration range, clipping, clamping, and count diagnostics PyTree."""

    _lignax_frozen_stat_node: ClassVar[bool] = True

    raw_min: Any
    raw_max: Any
    clipped_min: Any
    clipped_max: Any
    clipping_fraction: Any
    eps_clamped: Any
    scale_clamped: Any
    degenerate_fallback: Any
    sample_count_lo: Any
    sample_count_hi: Any
    nonfinite_count_lo: Any
    nonfinite_count_hi: Any
    underflow_count_lo: Any
    underflow_count_hi: Any
    overflow_count_lo: Any
    overflow_count_hi: Any
    bounds_mismatch: Any
    method: CalibrationMethod = field(default="minmax", metadata={"static": True})

    @property
    def valid(self) -> Array:
        """Per-slice input validity, including for solvers staged under JIT."""
        return (
            _u64_is_nonzero(self.sample_count_lo, self.sample_count_hi)
            & _u64_is_zero(self.nonfinite_count_lo, self.nonfinite_count_hi)
            & ~jnp.asarray(self.bounds_mismatch)
            & jnp.isfinite(self.raw_min)
            & jnp.isfinite(self.raw_max)
            & (self.raw_min <= self.raw_max)
        )

    def __repr__(self) -> str:
        s_shape = _safe_getattr(self.raw_min, "shape")
        return f"RangeDiagnostics(method={self.method!r}, shape={s_shape})"


def _reshape_calibrated_param(
    arr: Array, expected_shape: tuple[int, ...], *, gran: Any, name: str
) -> Array:
    actual = tuple(arr.shape)
    if actual == expected_shape:
        return arr
    if isinstance(gran, Tensor) and gran.reduce_axes is None and arr.size == 1:
        return jnp.reshape(arr, expected_shape)
    non_unit_actual = tuple(d for d in actual if d != 1)
    non_unit_expected = tuple(d for d in expected_shape if d != 1)
    if non_unit_actual == non_unit_expected and arr.size == math.prod(expected_shape):
        return jnp.reshape(arr, expected_shape)
    msg = f"CalibratedParams.{name} shape {actual} is incompatible with target layout shape {expected_shape}"
    raise ValueError(msg)


@jtu.register_dataclass
@dataclass(frozen=True, eq=False)
class CalibratedParams:
    """Calibrated scale/range container bridging StaticQuantizer, LearnedQuantizer, and QArray."""

    _lignax_frozen_stat_node: ClassVar[bool] = True

    scale: Any
    zero_point: Any
    global_scale: Any
    r_min: Any
    r_max: Any
    diagnostics: RangeDiagnostics
    encoding: Encoding = field(metadata={"static": True})
    eps: float = field(default=1e-7, metadata={"static": True})

    def _validate_self(self) -> None:
        validate_aux_data_object(
            (self.encoding, self.eps), context="CalibratedParams.aux_data"
        )
        if not isinstance(self.encoding, Encoding):
            msg = f"CalibratedParams.encoding must be an Encoding, got {type(self.encoding).__name__}"
            raise ValueError(msg)
        for fname in ("scale", "r_min", "r_max"):
            if getattr(self, fname) is None:
                msg = f"CalibratedParams.{fname} must not be None"
                raise ValueError(msg)

        numerics._validate_external_scales(
            self.encoding, self.zero_point, self.global_scale
        )

        valid = jnp.all(self.diagnostics.valid)
        if not isinstance(valid, jax.core.Tracer) and not bool(valid):
            msg = "Invalid calibration input. Inspect CalibratedParams.diagnostics"
            raise ValueError(msg)

    def to_static_quantizer(
        self,
        spec: QSpec,
        *,
        target_shape: tuple[int, ...] | None = None,
    ) -> StaticQuantizer:
        """Convert calibrated parameters into a frozen ``StaticQuantizer`` (normalizing range to ``fixed``)."""
        self._validate_self()
        if not isinstance(spec, QSpec):
            msg = f"spec must be a QSpec, got {type(spec).__name__}"
            raise ValueError(msg)
        if spec.encoding != self.encoding:
            msg = f"spec.encoding {spec.encoding} does not match calibrated encoding {self.encoding}"
            raise ValueError(msg)

        eff_spec = spec if isinstance(spec.range, Fixed) else replace(spec, range=fixed)
        gran = self.encoding.scales[0].granularity
        s = jnp.asarray(self.scale)
        zp = None if self.zero_point is None else jnp.asarray(self.zero_point)
        gs = None if self.global_scale is None else jnp.asarray(self.global_scale)

        if target_shape is None:
            if isinstance(gran, Tensor) and gran.reduce_axes is None and s.size == 1:
                s = jnp.reshape(s, ())
                if zp is not None:
                    zp = jnp.reshape(zp, ())
                if gs is not None:
                    gs = jnp.reshape(gs, ())
        else:
            layout = self.encoding.layout(target_shape, "float32", packed=False)
            s = _reshape_calibrated_param(
                s, layout.scale.shape, gran=gran, name="scale"
            )
            if zp is not None and layout.zero_point is not None:
                zp = _reshape_calibrated_param(
                    zp, layout.zero_point.shape, gran=gran, name="zero_point"
                )
            if gs is not None and layout.global_scale is not None:
                gs = _reshape_calibrated_param(
                    gs, layout.global_scale.shape, gran=Tensor(), name="global_scale"
                )

        return StaticQuantizer.from_parts(
            jax.lax.stop_gradient(s),
            eff_spec,
            zero_point=None if zp is None else jax.lax.stop_gradient(zp),
            global_scale=None if gs is None else jax.lax.stop_gradient(gs),
            target_shape=target_shape,
        )

    def to_learned_quantizer(self, spec: QSpec) -> LearnedQuantizer:
        """Warm-start a trainable ``LearnedQuantizer`` from calibrated ``(r_min, r_max)`` bounds."""
        self._validate_self()
        if not isinstance(spec, QSpec):
            msg = f"spec must be a QSpec, got {type(spec).__name__}"
            raise ValueError(msg)
        if spec.encoding != self.encoding:
            msg = f"spec.encoding {spec.encoding} does not match calibrated encoding {self.encoding}"
            raise ValueError(msg)
        if not isinstance(spec.range, Learned):
            msg = "CalibratedParams.to_learned_quantizer requires spec.range to be Learned(...)"
            raise ValueError(msg)
        return LearnedQuantizer.from_range(
            jnp.asarray(self.r_min, dtype=jnp.float32),
            jnp.asarray(self.r_max, dtype=jnp.float32),
            spec,
        )

    def quantize(
        self,
        x: Array,
        spec_or_encoding: QSpec | Encoding,
        *,
        compute_dtype: DTypeLike | None = None,
    ) -> QArray:
        """Quantize ``x`` into an unpacked ``QArray`` using calibrated parameters."""
        self._validate_self()
        _check_real_floating(x, name="x")
        if isinstance(spec_or_encoding, QSpec):
            if spec_or_encoding.rounding == "stochastic":
                msg = "CalibratedParams.quantize does not support stochastic rounding"
                raise ValueError(msg)
            enc = spec_or_encoding.encoding
            eff_qspec = replace(spec_or_encoding, range=fixed)
        elif isinstance(spec_or_encoding, Encoding):
            enc = spec_or_encoding
            eff_qspec = QSpec(
                encoding=enc, range=fixed, rounding="nearest", eps=self.eps
            )
        else:
            msg = f"Expected QSpec or Encoding, got {type(spec_or_encoding).__name__}"
            raise TypeError(msg)

        if enc != self.encoding:
            msg = f"Target encoding {enc} does not match calibrated encoding {self.encoding}"
            raise ValueError(msg)

        eff_cd = normalize_float_dtype_name(
            x.dtype if compute_dtype is None else compute_dtype
        )
        layout = enc.layout(tuple(x.shape), eff_cd, packed=False)
        gran = enc.scales[0].granularity

        s = _reshape_calibrated_param(
            jnp.asarray(self.scale), layout.scale.shape, gran=gran, name="scale"
        )
        zp: Array | None = None
        if self.zero_point is not None and layout.zero_point is not None:
            zp = _reshape_calibrated_param(
                jnp.asarray(self.zero_point),
                layout.zero_point.shape,
                gran=gran,
                name="zero_point",
            )
        gs: Array | None = None
        if self.global_scale is not None and layout.global_scale is not None:
            gs = _reshape_calibrated_param(
                jnp.asarray(self.global_scale),
                layout.global_scale.shape,
                gran=Tensor(),
                name="global_scale",
            )
        return quantize(
            x,
            eff_qspec,
            scale=s,
            zero_point=zp,
            global_scale=gs,
            compute_dtype=eff_cd,
        )

    def __repr__(self) -> str:
        fmt_name = _safe_getattr(_safe_getattr(self.encoding, "format", None), "name")
        s_shape = _safe_getattr(self.scale, "shape")
        return f"CalibratedParams(format={fmt_name!r}, scale_shape={s_shape})"


# ---------------------------------------------------------------------------
# Internal Histogram CDF, Clipping, and Evaluation Helpers
# ---------------------------------------------------------------------------


def _validate_array_source(x: Array) -> Array:
    _check_real_floating(x, name="source")
    if x.size == 0:
        msg = "Cannot calibrate on an empty array (sample_count == 0)"
        raise ValueError(msg)
    x_f32 = x.astype(jnp.float32)
    finite = jnp.all(jnp.isfinite(x_f32))
    if not isinstance(finite, jax.core.Tracer) and not bool(finite):
        msg = "Calibration input array contains non-finite values"
        raise ValueError(msg)
    return x_f32


def _validate_hist_source(hist: Histogram, encoding: Encoding) -> None:
    s_shape = _validate_hist_structure(hist)
    gran = encoding.scales[0].granularity
    if isinstance(gran, (Block, Block2D)):
        msg = (
            "Histogram calibration does not support Block or Block2D granularities; "
            "pass the array directly to calibrate.minmax, calibrate.percentile, or calibrate.mse"
        )
        raise ValueError(msg)
    if isinstance(gran, Tensor) and gran.reduce_axes is None:
        if math.prod(s_shape) != 1 or not all(d == 1 for d in s_shape):
            msg = (
                f"Tensor() calibration requires a size-1 Histogram, got shape {s_shape}"
            )
            raise ValueError(msg)
    elif isinstance(gran, (Tensor, Channel)) and gran.reduce_axes is not None:
        for ax in gran.reduce_axes:
            pos = len(s_shape) + ax
            if pos < 0 or s_shape[pos] != 1:
                msg = (
                    f"Histogram scale_shape {s_shape} is incompatible with {gran} "
                    "(pass encoding_or_spec or keepdims=True to Histogram.observe)"
                )
                raise ValueError(msg)

    min_v, max_v = jnp.asarray(hist.min_val), jnp.asarray(hist.max_val)
    invalid = jnp.stack(
        [
            jnp.asarray(hist.bounds_mismatch),
            jnp.any(_u64_is_nonzero(hist.nonfinite_count_lo, hist.nonfinite_count_hi)),
            jnp.any(_u64_is_zero(hist.sample_count_lo, hist.sample_count_hi)),
            jnp.any(~jnp.isfinite(min_v) | ~jnp.isfinite(max_v) | (min_v > max_v)),
        ]
    )
    if not isinstance(invalid, jax.core.Tracer):
        bad_bounds, nonfinite, empty, bad_extrema = np.asarray(invalid)
        if bad_bounds:
            msg = "Cannot calibrate from Histogram with bounds_mismatch=True"
            raise ValueError(msg)
        if nonfinite:
            msg = "Cannot calibrate from Histogram with nonfinite_count > 0"
            raise ValueError(msg)
        if empty:
            msg = "Cannot calibrate from Histogram with sample_count == 0"
            raise ValueError(msg)
        if bad_extrema:
            msg = "Histogram min_val and max_val must be finite with min_val <= max_val"
            raise ValueError(msg)


def _anchored_hist_bins(hist: Histogram) -> tuple[Array, Array, Array]:
    """Return ``(bin_lo, bin_hi, probs)`` of shape ``(*scale_shape, B)`` anchored on ``[min_val, max_val]``."""
    min_v = jnp.asarray(hist.min_val, dtype=jnp.float32)
    max_v = jnp.asarray(hist.max_val, dtype=jnp.float32)
    b_count = hist.num_bins

    counts_f32 = _u64_to_f32(hist.counts_lo, hist.counts_hi)
    total_f32 = _u64_to_f32(hist.sample_count_lo, hist.sample_count_hi)
    safe_total = jnp.where(total_f32 > jnp.float32(0.0), total_f32, jnp.float32(1.0))
    probs = counts_f32 / safe_total[..., None]

    if hist.layout == "log_linear":
        sub = 1 << hist.mantissa_bits
        pos_bins = (hist.exp_max - hist.exp_min + 1) * sub
        zero_idx = pos_bins
        ks = np.arange(pos_bins, dtype=np.int32)
        exps = hist.exp_min + (ks // sub)
        mants = ks % sub
        mag_lo = ((1.0 + mants / float(sub)) * np.exp2(exps.astype(np.float64))).astype(
            np.float32
        )
        mag_hi = (
            (1.0 + (mants + 1) / float(sub)) * np.exp2(exps.astype(np.float64))
        ).astype(np.float32)

        base_lo_np = np.concatenate(
            (-mag_hi[::-1], np.array([0.0], dtype=np.float32), mag_lo)
        )
        base_hi_np = np.concatenate(
            (-mag_lo[::-1], np.array([0.0], dtype=np.float32), mag_hi)
        )

        # Infinite outer edges become the observed extrema in the common clip below.
        base_lo_np[0], base_hi_np[-1] = -np.inf, np.inf
        has_under = _u64_is_nonzero(hist.underflow_count_lo, hist.underflow_count_hi)[
            ..., None
        ]
        idx = jnp.arange(b_count)
        b_hi = jnp.where(
            has_under & (idx == zero_idx - 1), 0.0, jnp.asarray(base_hi_np)
        )
        b_lo = jnp.where(
            has_under & (idx == zero_idx + 1), 0.0, jnp.asarray(base_lo_np)
        )
    else:
        lin_lo = jnp.asarray(hist.linear_lo, dtype=jnp.float32)
        lin_hi = jnp.asarray(hist.linear_hi, dtype=jnp.float32)
        factor = _interval_scale(lin_lo, lin_hi)[..., None]
        edges = (
            _linear_edge(
                lin_lo[..., None] * factor,
                lin_hi[..., None] * factor,
                jnp.arange(b_count + 1),
                b_count,
            )
            / factor
        )
        b_lo, b_hi = edges[..., :-1], edges[..., 1:]
        b_lo = jnp.where(jnp.arange(b_count) == 0, min_v[..., None], b_lo)
        b_hi = jnp.where(jnp.arange(b_count) == b_count - 1, max_v[..., None], b_hi)

    safe_min = jnp.where(jnp.isfinite(min_v), min_v, jnp.float32(0.0))[..., None]
    safe_max = jnp.where(jnp.isfinite(max_v), max_v, jnp.float32(0.0))[..., None]
    eff_lo = jnp.clip(b_lo, safe_min, safe_max)
    eff_hi = jnp.clip(b_hi, safe_min, safe_max)
    return eff_lo, eff_hi, probs


def _interval_fraction(t: Array, lo: Array, hi: Array, *, above: bool) -> Array:
    """Mass of a uniform interval strictly above or below t, including point masses."""
    factor = _interval_scale(lo, hi)
    x = jnp.clip(t, lo, hi) * factor
    width = hi * factor - lo * factor
    distance = hi * factor - x if above else x - lo * factor
    point_mass = lo > t if above else lo < t
    return jnp.where(width > 0, distance / jnp.where(width > 0, width, 1.0), point_mass)


def _take_bin(arr: Array, idx: Array) -> Array:
    return jnp.take_along_axis(
        arr, idx, axis=-1, mode="clip", wrap_negative_indices=False
    )


def _interpolate_quantile(start: Array, end: Array, weight: Array | float) -> Array:
    # Interpolate differences relative to the endpoint closest to zero so
    # nearby values do not move by an ULP. Use zero itself if the interval
    # spans both signs, where subtracting opposite extremes can overflow.
    origin = jnp.clip(0.0, jnp.minimum(start, end), jnp.maximum(start, end))
    return origin + ((1.0 - weight) * (start - origin) + weight * (end - origin))


@functools.partial(jax.jit, static_argnames=("symmetric",))
def _hist_quantiles(
    hist: Histogram, b_lo: Array, b_hi: Array, tails: Array, *, symmetric: bool
) -> tuple[Array, Array]:
    """Solve equal-tail or folded quantiles with just two partial bins per query."""
    # Accumulate from each end in count space. Computing a small tail as
    # 1 - CDF loses all of it when the CDF rounds to one.
    counts = _u64_to_f32(hist.counts_lo, hist.counts_hi)
    axis = counts.ndim - 1
    total = _u64_to_f32(hist.sample_count_lo, hist.sample_count_hi)
    target = total[..., None] * tails
    zeros = jnp.zeros_like(counts[..., :1])

    if not symmetric:

        def invert(upper: bool) -> Array:
            cdf = jax.lax.cumsum(counts[..., ::-1] if upper else counts, axis)

            # On an empty plateau choose the leftmost admissible threshold.
            def locate(row: Array, q: Array) -> Array:
                return jnp.searchsorted(row, q, side="right" if upper else "left")

            pos = jax.vmap(locate)(
                cdf.reshape(-1, hist.num_bins), target.reshape(-1, tails.size)
            ).reshape(target.shape)
            idx = hist.num_bins - 1 - pos if upper else pos
            before = jnp.where(pos > 0, _take_bin(cdf, pos - 1), 0.0)
            fraction = jnp.clip(
                (target - before) / jnp.maximum(1.0, _take_bin(counts, idx)), 0.0, 1.0
            )
            lo, hi = _take_bin(b_lo, idx), _take_bin(b_hi, idx)
            start, end = (hi, lo) if upper else (lo, hi)
            return jnp.moveaxis(_interpolate_quantile(start, end, fraction), -1, 0)

        return jnp.minimum(invert(False), 0.0), jnp.maximum(invert(True), 0.0)

    prefix = jax.lax.cumsum(counts[..., :-1], axis)
    suffix = jax.lax.cumsum(counts[..., :0:-1], axis)
    below = jnp.concatenate([zeros, prefix], axis=axis)
    above = jnp.concatenate([suffix[..., ::-1], zeros], axis=axis)

    def mass(t: Array, upper: bool) -> Array:
        if hist.layout == "log_linear":
            idx, _ = _log_bin(t, hist.num_bins // 2, hist.exp_min, hist.mantissa_bits)
        else:
            idx = _linear_bin(
                t, hist.linear_lo[..., None], hist.linear_hi[..., None], hist.num_bins
            )
        lo, hi = _take_bin(b_lo, idx), _take_bin(b_hi, idx)
        fraction = _interval_fraction(t, lo, hi, above=upper)
        return (
            _take_bin(above if upper else below, idx)
            + _take_bin(counts, idx) * fraction
        )

    # Nonnegative float32 bit patterns are ordered as uint32. Bisecting
    # them keeps resolution near zero even with extreme outliers.
    def step(_i: int, bounds: tuple[Array, Array]) -> tuple[Array, Array]:
        left, right = bounds
        mid = left + ((right - left) >> jnp.uint32(1))
        t = jax.lax.bitcast_convert_type(mid, jnp.float32)
        reached = mass(t, True) + mass(-t, False) <= target
        return jnp.where(reached, left, mid + jnp.uint32(1)), jnp.where(
            reached, mid, right
        )

    amax = jnp.maximum(jnp.abs(hist.min_val), jnp.abs(hist.max_val))[..., None]
    right = jnp.broadcast_to(
        jax.lax.bitcast_convert_type(amax, jnp.uint32), target.shape
    )
    _, end = jax.lax.fori_loop(0, 32, step, (jnp.zeros_like(right), right))
    bound = jnp.where(tails == 0, amax, jax.lax.bitcast_convert_type(end, jnp.float32))
    r_max = jnp.moveaxis(bound, -1, 0)
    return -r_max, r_max


def _clipping_bounds(
    encoding: Encoding,
    r_min: Array,
    r_max: Array,
    scale: Array,
    zero_point: Array | None,
    global_scale: Array | None,
) -> tuple[Array, Array]:
    if encoding.scales[0].scale_dtype == "float32" and len(encoding.scales) == 1:
        return r_min, r_max
    return numerics.representable_range(
        encoding, scale, zero_point, global_scale=global_scale
    )


def _hist_clipping_fraction(
    b_lo: Array, b_hi: Array, probs: Array, clip_lo: Array, clip_hi: Array
) -> Array:
    """Piecewise-uniform fraction of mass strictly outside ``[clip_lo, clip_hi]``."""
    below = _interval_fraction(clip_lo[..., None], b_lo, b_hi, above=False)
    above = _interval_fraction(clip_hi[..., None], b_lo, b_hi, above=True)
    return jnp.clip(
        jnp.sum(probs * jnp.minimum(below + above, jnp.float32(1.0)), axis=-1),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )


def _array_clipping_fraction(
    x_view: Array,
    view_reduce_axes: tuple[int, ...],
    scale_shape: tuple[int, ...],
    gran: Any,
    clip_lo: Array,
    clip_hi: Array,
) -> Array:
    lo_v = clip_lo.reshape(scale_to_blocked_view_shape(gran, scale_shape))
    hi_v = clip_hi.reshape(scale_to_blocked_view_shape(gran, scale_shape))
    clipped = ((x_view < lo_v) | (x_view > hi_v)).astype(jnp.float32)
    if view_reduce_axes:
        return jnp.mean(clipped, axis=view_reduce_axes, keepdims=True).reshape(
            scale_shape
        )
    return clipped.reshape(scale_shape)


def _is_degenerate_range(r_min: Array, r_max: Array, symmetric: bool) -> Array:
    if symmetric:
        return jnp.maximum(jnp.abs(r_min), jnp.abs(r_max)) == jnp.float32(0.0)
    return (jnp.minimum(r_min, jnp.float32(0.0)) == jnp.float32(0.0)) & (
        jnp.maximum(r_max, jnp.float32(0.0)) == jnp.float32(0.0)
    )


def _quantize_dequantize_f32(
    vals: Array,
    encoding: Encoding,
    scale_view: Array,
    zp_view: Array | None,
    gs_view: Array | None,
    rounding: str,
) -> Array:
    fmt = encoding.format
    if scale_view.dtype == _E8M0_DTYPE:
        _, s_hi, pre, post = numerics._decode_e8m0_scale_parts(scale_view)
        v = _scale_input(vals, s_hi, fmt, pre_mul=pre)
        return (fmt.quantize_elements(v, rounding, None) * s_hi) * post

    scale_view = scale_view.astype(jnp.float32)
    eff_s = scale_view if gs_view is None else scale_view * gs_view
    v = _scale_input(vals, eff_s, fmt)
    if zp_view is None:
        q = fmt.quantize_elements(v, rounding, None)
        decoded = q * scale_view
        return decoded if gs_view is None else decoded * gs_view
    q = _hard_clip(
        round_to(v, rounding) + zp_view, jnp.float32(fmt.qmin), jnp.float32(fmt.qmax)
    )
    return (q - zp_view) * eff_s


def _blocked_extrema(
    x_view: Array, inner_view: Any, scale_shape: tuple[int, ...]
) -> tuple[Array, Array, int]:
    if inner_view.view_reduce_axes:
        raw_min = jnp.min(
            x_view, axis=inner_view.view_reduce_axes, keepdims=True
        ).reshape(scale_shape)
        raw_max = jnp.max(
            x_view, axis=inner_view.view_reduce_axes, keepdims=True
        ).reshape(scale_shape)
        slice_elems = math.prod(x_view.shape[i] for i in inner_view.view_reduce_axes)
        return raw_min, raw_max, slice_elems
    return x_view.reshape(scale_shape), x_view.reshape(scale_shape), 1


def _resolve_e8m0_rounding(
    encoding_or_spec: Encoding | QSpec,
) -> Literal["floor", "ceil"]:
    if isinstance(encoding_or_spec, QSpec) and isinstance(
        encoding_or_spec.range, AbsMax
    ):
        return encoding_or_spec.range.e8m0_rounding
    return "floor"


def _finalize_hist_calibration(
    source: Histogram,
    enc: Encoding,
    eff_eps: float,
    *,
    raw_min: Array,
    raw_max: Array,
    r_min: Array,
    r_max: Array,
    b_lo: Array,
    b_hi: Array,
    probs: Array,
    method: CalibrationMethod,
    scale_override: tuple[Array, Array | None, Array | None, Array, Array]
    | None = None,
    e8m0_rounding: Literal["floor", "ceil"] = "floor",
) -> CalibratedParams:
    if scale_override is not None:
        scale, zp, gs, eps_c, sc_c = scale_override
    else:
        scale, zp, gs, eps_c, sc_c = numerics.scales_from_range(
            r_min, r_max, enc, eps=eff_eps, e8m0_rounding=e8m0_rounding
        )
    clip_lo, clip_hi = _clipping_bounds(enc, r_min, r_max, scale, zp, gs)
    clip_frac = _hist_clipping_fraction(b_lo, b_hi, probs, clip_lo, clip_hi)
    diag = RangeDiagnostics(
        raw_min=raw_min,
        raw_max=raw_max,
        clipped_min=r_min,
        clipped_max=r_max,
        clipping_fraction=clip_frac,
        eps_clamped=eps_c,
        scale_clamped=sc_c,
        degenerate_fallback=_is_degenerate_range(r_min, r_max, enc.scales[0].symmetric),
        sample_count_lo=jnp.asarray(source.sample_count_lo, dtype=jnp.uint32),
        sample_count_hi=jnp.asarray(source.sample_count_hi, dtype=jnp.uint32),
        nonfinite_count_lo=jnp.asarray(source.nonfinite_count_lo, dtype=jnp.uint32),
        nonfinite_count_hi=jnp.asarray(source.nonfinite_count_hi, dtype=jnp.uint32),
        underflow_count_lo=jnp.asarray(source.underflow_count_lo, dtype=jnp.uint32),
        underflow_count_hi=jnp.asarray(source.underflow_count_hi, dtype=jnp.uint32),
        overflow_count_lo=jnp.asarray(source.overflow_count_lo, dtype=jnp.uint32),
        overflow_count_hi=jnp.asarray(source.overflow_count_hi, dtype=jnp.uint32),
        bounds_mismatch=jnp.asarray(source.bounds_mismatch, dtype=jnp.bool_),
        method=method,
    )
    return CalibratedParams(
        scale=scale,
        zero_point=zp,
        global_scale=gs,
        r_min=r_min,
        r_max=r_max,
        diagnostics=diag,
        encoding=enc,
        eps=eff_eps,
    )


def _finalize_array_calibration(
    x_view: Array,
    inner_view: Any,
    scale_shape: tuple[int, ...],
    slice_elems: int,
    enc: Encoding,
    eff_eps: float,
    *,
    raw_min: Array,
    raw_max: Array,
    r_min: Array,
    r_max: Array,
    method: CalibrationMethod,
    scale_override: tuple[Array, Array | None, Array | None, Array, Array]
    | None = None,
    global_amax: Array | None = None,
    e8m0_rounding: Literal["floor", "ceil"] = "floor",
) -> CalibratedParams:
    inner = enc.scales[0]
    if scale_override is not None:
        scale, zp, gs, eps_c, sc_c = scale_override
    else:
        scale, zp, gs, eps_c, sc_c = numerics.scales_from_range(
            r_min,
            r_max,
            enc,
            eps=eff_eps,
            global_amax=global_amax,
            e8m0_rounding=e8m0_rounding,
        )
    clip_lo, clip_hi = _clipping_bounds(enc, r_min, r_max, scale, zp, gs)
    clip_frac = _array_clipping_fraction(
        x_view,
        inner_view.view_reduce_axes,
        scale_shape,
        inner.granularity,
        clip_lo,
        clip_hi,
    )
    finite = jnp.isfinite(x_view)
    z_u32 = jnp.zeros(scale_shape, dtype=jnp.uint32)
    if slice_elems < (1 << 32):
        nf_lo = jnp.sum(
            ~finite, axis=inner_view.view_reduce_axes, dtype=jnp.uint32
        ).reshape(scale_shape)
        nf_hi = sc_hi = z_u32
        sc_lo = jnp.uint32(slice_elems) - nf_lo
    else:
        mask = _flatten_slices(
            finite, inner_view.view_reduce_axes, scale_shape, slice_elems
        )
        sc_lo, sc_hi = _sum_mask_u64(mask)
        nf_lo, nf_hi = _sum_mask_u64(~mask)
    diag = RangeDiagnostics(
        raw_min=raw_min,
        raw_max=raw_max,
        clipped_min=r_min,
        clipped_max=r_max,
        clipping_fraction=clip_frac,
        eps_clamped=eps_c,
        scale_clamped=sc_c,
        degenerate_fallback=_is_degenerate_range(r_min, r_max, inner.symmetric),
        sample_count_lo=sc_lo,
        sample_count_hi=sc_hi,
        nonfinite_count_lo=nf_lo,
        nonfinite_count_hi=nf_hi,
        underflow_count_lo=z_u32,
        underflow_count_hi=z_u32,
        overflow_count_lo=z_u32,
        overflow_count_hi=z_u32,
        bounds_mismatch=jnp.bool_(False),
        method=method,
    )
    return CalibratedParams(
        scale=scale,
        zero_point=zp,
        global_scale=gs,
        r_min=r_min,
        r_max=r_max,
        diagnostics=diag,
        encoding=enc,
        eps=eff_eps,
    )


# ---------------------------------------------------------------------------
# Public Calibration Solvers
# ---------------------------------------------------------------------------


def _estimate_params(
    x_f32: Array, encoding_or_spec: Encoding | QSpec, eff_eps: float
) -> tuple[Array, Array | None, Array | None]:
    """Estimate scales for solver loops without computing range diagnostics."""
    enc = (
        encoding_or_spec.encoding
        if isinstance(encoding_or_spec, QSpec)
        else encoding_or_spec
    )
    if isinstance(encoding_or_spec, QSpec) and not isinstance(
        encoding_or_spec.range, (AbsMax, MinMax, Fixed, Learned)
    ):
        scale, zp, gs = encoding_or_spec.range.estimate(x_f32, enc, eff_eps)
        numerics._validate_external_scales(enc, zp, gs)
        return scale, zp, gs
    if enc.scales[0].symmetric:
        return numerics.estimate_absmax(
            x_f32, enc, eff_eps, e8m0_rounding=_resolve_e8m0_rounding(encoding_or_spec)
        )
    return numerics.estimate_minmax(x_f32, enc, eff_eps)


def _full_range(raw_min: Array, raw_max: Array, symmetric: bool) -> tuple[Array, Array]:
    if symmetric:
        amax = jnp.maximum(jnp.abs(raw_min), jnp.abs(raw_max))
        return -amax, amax
    return jnp.minimum(raw_min, 0.0), jnp.maximum(raw_max, 0.0)


def estimate_scales(
    x: Array,
    encoding_or_spec: Encoding | QSpec,
    *,
    eps: float | None = None,
) -> CalibratedParams:
    """Compute dynamic trial scales directly from ``Encoding`` or ``QSpec`` (bypassing ``Fixed``/``Learned`` errors)."""
    enc, eff_eps = _resolve_encoding_and_eps(encoding_or_spec, eps)
    e8m0_rounding = _resolve_e8m0_rounding(encoding_or_spec)
    x_f32 = _validate_array_source(x)
    inner = enc.scales[0]
    inner_view = compute_blocked_view(inner.granularity, x_f32.shape)
    scale_shape = tuple(inner_view.scale_shape)
    x_view = x_f32.reshape(inner_view.x_view_shape)
    raw_min, raw_max, slice_elems = _blocked_extrema(x_view, inner_view, scale_shape)

    r_min, r_max = _full_range(raw_min, raw_max, inner.symmetric)
    scale, zp, gs = _estimate_params(x_f32, encoding_or_spec, eff_eps)
    _s_ref, _zp_ref, _gs_ref, eps_clamped, scale_clamped = numerics.scales_from_range(
        r_min, r_max, enc, eps=eff_eps, e8m0_rounding=e8m0_rounding
    )
    return _finalize_array_calibration(
        x_view,
        inner_view,
        scale_shape,
        slice_elems,
        enc,
        eff_eps,
        raw_min=raw_min,
        raw_max=raw_max,
        r_min=r_min,
        r_max=r_max,
        method="estimate",
        scale_override=(scale, zp, gs, eps_clamped, scale_clamped),
    )


def minmax(
    source: Array | Histogram,
    encoding_or_spec: Encoding | QSpec,
    *,
    eps: float | None = None,
) -> CalibratedParams:
    """Calibrate full observed extrema ``[min, max]`` from an ``Array`` or ``Histogram``."""
    return _calibrate_range(source, encoding_or_spec, eps, 100.0, "minmax")


def _flatten_slices(
    x_view: Array, axes: tuple[int, ...], scale_shape: tuple[int, ...], slice_elems: int
) -> Array:
    kept = tuple(i for i in range(x_view.ndim) if i not in axes)
    return jnp.transpose(x_view, (*kept, *axes)).reshape(*scale_shape, slice_elems)


def _array_quantiles(x: Array, tail: float, *, symmetric: bool) -> tuple[Array, Array]:
    """Linearly interpolate exact order statistics, counting from the nearer endpoint."""
    n = x.shape[-1]
    position = tail * (n - 1)
    i = math.floor(position)
    j = math.ceil(position)
    weight = position - i

    def interpolate(ordered: Array) -> Array:
        if i == j:
            return ordered[..., i]
        return _interpolate_quantile(ordered[..., i], ordered[..., j], weight)

    def by_sort(values: Array) -> tuple[Array, Array]:
        ordered = jnp.sort(jnp.abs(values) if symmetric else values, stable=False)
        high = interpolate(ordered[..., ::-1])
        return (-high, high) if symmetric else (interpolate(ordered), high)

    def by_selection(values: Array) -> tuple[Array, Array]:
        high = interpolate(
            jax.lax.top_k(jnp.abs(values) if symmetric else values, j + 1)[0]
        )
        if symmetric:
            return -high, high
        low = -interpolate(jax.lax.top_k(-values, j + 1)[0])
        return low, high

    # Small tails on long channels use the CUDA top-k kernel. For wider
    # tails and on CPU a single sort serves both endpoints.
    if n >= 1024 and j < 8:
        lo, hi = jax.lax.platform_dependent(x, cuda=by_selection, default=by_sort)
    else:
        lo, hi = by_sort(x)
    return jnp.minimum(lo, 0.0), jnp.maximum(hi, 0.0)


def percentile(
    source: Array | Histogram,
    encoding_or_spec: Encoding | QSpec,
    *,
    percentile: float = 99.99,
    eps: float | None = None,
) -> CalibratedParams:
    """Calibrate outlier-clipped quantile bounds from an ``Array`` or ``Histogram``."""
    if (
        isinstance(percentile, bool)
        or not isinstance(percentile, (int, float))
        or not math.isfinite(percentile)
        or not (50.0 < float(percentile) <= 100.0)
    ):
        msg = f"percentile must satisfy 50.0 < percentile <= 100.0, got {percentile!r}"
        raise ValueError(msg)
    return _calibrate_range(
        source, encoding_or_spec, eps, float(percentile), "percentile"
    )


def _calibrate_range(
    source: Array | Histogram,
    encoding_or_spec: Encoding | QSpec,
    eps: float | None,
    pct: float,
    method: CalibrationMethod,
) -> CalibratedParams:
    enc, eff_eps = _resolve_encoding_and_eps(encoding_or_spec, eps)
    e8m0_rounding = _resolve_e8m0_rounding(encoding_or_spec)
    inner = enc.scales[0]
    tail = (100.0 - pct) / (100.0 if inner.symmetric else 200.0)

    if isinstance(source, Histogram):
        _validate_hist_source(source, enc)
        raw_min = jnp.asarray(source.min_val, dtype=jnp.float32)
        raw_max = jnp.asarray(source.max_val, dtype=jnp.float32)
        b_lo, b_hi, probs = _anchored_hist_bins(source)

        if tail == 0.0:
            r_min, r_max = _full_range(raw_min, raw_max, inner.symmetric)
        else:
            lower, upper = _hist_quantiles(
                source,
                b_lo,
                b_hi,
                jnp.array([tail], dtype=jnp.float32),
                symmetric=inner.symmetric,
            )
            r_min, r_max = lower[0], upper[0]

        return _finalize_hist_calibration(
            source,
            enc,
            eff_eps,
            raw_min=raw_min,
            raw_max=raw_max,
            r_min=r_min,
            r_max=r_max,
            b_lo=b_lo,
            b_hi=b_hi,
            probs=probs,
            method=method,
            e8m0_rounding=e8m0_rounding,
        )

    x_f32 = _validate_array_source(source)
    inner_view = compute_blocked_view(inner.granularity, x_f32.shape)
    scale_shape = tuple(inner_view.scale_shape)
    x_view = x_f32.reshape(inner_view.x_view_shape)
    raw_min, raw_max, slice_elems = _blocked_extrema(x_view, inner_view, scale_shape)
    if tail == 0.0:
        r_min, r_max = _full_range(raw_min, raw_max, inner.symmetric)
    else:
        x_flat = _flatten_slices(
            x_view, inner_view.view_reduce_axes, scale_shape, slice_elems
        )
        r_min, r_max = _array_quantiles(x_flat, tail, symmetric=inner.symmetric)

    return _finalize_array_calibration(
        x_view,
        inner_view,
        scale_shape,
        slice_elems,
        enc,
        eff_eps,
        raw_min=raw_min,
        raw_max=raw_max,
        r_min=r_min,
        r_max=r_max,
        method=method,
        e8m0_rounding=e8m0_rounding,
    )


def _normalizer(peak: Array) -> Array:
    # Cap the divisor so its reciprocal stays normal. The rescaled inputs
    # are still bounded by 4, even at the largest finite float32 value.
    return jnp.where(peak > 0, jnp.minimum(peak, jnp.float32(2**126)), jnp.float32(1))


def _lp_error(diff: Array, p_norm: float) -> Array:
    if p_norm == 2.0:
        return diff * diff
    if p_norm == 1.0:
        return diff
    return jnp.power(diff, jnp.float32(p_norm))


def _scan_hist_ranges(
    cand_mins: Array,
    cand_maxs: Array,
    eval_loss_fn: Callable[[Array, Array], Array],
    init_state: tuple[Array, Array, Array],
) -> tuple[Array, Array, Array]:
    steps = jnp.arange(cand_mins.shape[0])
    return _scan_best_candidates(
        steps, eval_loss_fn, init_state, lambda i: (cand_mins[i], cand_maxs[i])
    )


def _scan_best_candidates(
    steps: Array,
    eval_loss_fn: Callable[[Array, Array], Array],
    init_state: tuple[Array, Array, Array],
    candidate: Callable[[Array], tuple[Array, Array]],
) -> tuple[Array, Array, Array]:
    # Batch small searches to amortize launches. Large blocked weights
    # already saturate the device and must keep a single candidate live.
    width = min(5, steps.size) if init_state[0].size <= 4096 else 1
    if steps.size % width:
        steps = jnp.pad(steps, (0, -steps.size % width), mode="edge")

    def advance(best: tuple[Array, Array, Array], batch: Array):
        lows, highs = jax.vmap(candidate)(batch)
        losses = jax.vmap(eval_loss_fn)(lows, highs)
        # Strict, ordered updates preserve the first optimum, including ties
        # with the initial full range and the repeated final padding step.
        for i in range(width):
            better = losses[i] < best[0]
            best = (
                jnp.where(better, losses[i], best[0]),
                jnp.where(better, lows[i], best[1]),
                jnp.where(better, highs[i], best[2]),
            )
        return best, None

    return jax.lax.scan(advance, init_state, steps.reshape(-1, width))[0]


def _search_array_ranges(
    raw_min: Array,
    raw_max: Array,
    rms: Array,
    eval_loss: Callable[[Array, Array], Array],
    *,
    symmetric: bool,
    num_candidates: int,
    min_shrink: float,
    eps: float,
) -> tuple[Array, Array]:
    """Search over bounded batches without materializing a candidate-by-weight grid."""
    if symmetric:
        high = jnp.maximum(jnp.abs(raw_min), jnp.abs(raw_max))
        low = -high
        coarse = num_candidates // 2
        fine = num_candidates - coarse
    else:
        low, high = jnp.minimum(raw_min, 0.0), jnp.maximum(raw_max, 0.0)
        coarse = fine = max(1, num_candidates // 4)
    state = (eval_loss(low, high), low, high)

    def sweep(
        state: tuple[Array, Array, Array], steps: Array, upper: bool, refine: bool
    ):
        limit = high if upper else -low
        if refine:
            best = state[2] if upper else -state[1]
            upper_limit = jnp.maximum(limit, eps) if symmetric else limit
            lower_limit = eps if symmetric else 0.0
            start = jnp.clip(0.5 * best, lower_limit, upper_limit)
            stop = jnp.clip(2.0 * best, start, upper_limit)
        else:
            shrink = jnp.where(limit > 10.0 * rms, min(min_shrink, 1e-3), min_shrink)
            stop = jnp.maximum(limit, eps)
            start = jnp.log(jnp.clip(shrink * limit, eps, stop))
            log_stop = jnp.log(stop)

        def candidate(t: Array) -> tuple[Array, Array]:
            if refine:
                value = start + t * (stop - start)
            else:
                value = jnp.where(t == 1, stop, jnp.exp(start + t * (log_stop - start)))
            value = jnp.where(limit == 0, 0.0, value)
            if symmetric:
                return -value, value
            return (state[1], value) if upper else (-value, state[2])

        return _scan_best_candidates(steps, eval_loss, state, candidate)

    # Symmetric grids move both endpoints. Affine grids optimize the upper
    # then lower endpoint, fixing the other at its best value so far.
    for refine, count in ((False, coarse), (True, fine)):
        if count == 1:
            steps = jnp.array([0.5 if refine else 1.0], jnp.float32)
        else:
            steps = jnp.linspace(0.0, 1.0, count, dtype=jnp.float32)
        state = sweep(state, steps, True, refine)
        if not symmetric:
            state = sweep(state, steps, False, refine)
    return state[1], state[2]


def _log_grid(lo: Array, hi: Array, count: int, *, zero_mask: Array) -> Array:
    """Return ``(count, *lo.shape)`` log-spaced thresholds including ``hi``."""
    if count == 1:
        return jnp.where(zero_mask, jnp.float32(0.0), hi)[None, ...]
    steps = jnp.linspace(jnp.float32(0.0), jnp.float32(1.0), count, dtype=jnp.float32)
    steps_exp = jnp.reshape(steps, (count, *((1,) * lo.ndim)))
    log_lo = jnp.log(lo)
    log_hi = jnp.log(hi)
    grid = jnp.exp(log_lo[None, ...] + steps_exp * (log_hi - log_lo)[None, ...])
    grid = grid.at[-1].set(hi)
    return jnp.where(zero_mask[None, ...], jnp.float32(0.0), grid)


def _lin_grid(lo: Array, hi: Array, count: int, *, zero_mask: Array) -> Array:
    if count == 1:
        mid = jnp.float32(0.5) * lo + jnp.float32(0.5) * hi
        return jnp.where(zero_mask, jnp.float32(0.0), mid)[None, ...]
    steps = jnp.linspace(jnp.float32(0.0), jnp.float32(1.0), count, dtype=jnp.float32)
    steps_exp = jnp.reshape(steps, (count, *((1,) * lo.ndim)))
    grid = lo[None, ...] + steps_exp * (hi - lo)[None, ...]
    return jnp.where(zero_mask[None, ...], jnp.float32(0.0), grid)


def _solve_e8m0_mse(
    raw_amax: Array,
    enc: Encoding,
    eff_eps: float,
    e8m0_rounding: Literal["floor", "ceil"],
    eval_scale_loss_fn: Callable[[Array], Array],
) -> tuple[Array, Array, tuple[Array, Array | None, Array | None, Array, Array]]:
    is_zero = raw_amax == jnp.float32(0.0)
    s_init, _zp_init, _gs_init, eps_init, sc_init = numerics.scales_from_range(
        -raw_amax, raw_amax, enc, eps=eff_eps, e8m0_rounding=e8m0_rounding
    )
    # Search the 16 adjacent exponents up through the ceiling candidate.
    floor_scale = numerics._quantize_e8m0_scale(raw_amax, enc.format.qmax)
    floor_code = jax.lax.bitcast_convert_type(floor_scale, jnp.uint8).astype(jnp.int32)
    code_max = jnp.minimum(floor_code + 1, 254)

    def evaluate(carry: tuple[Array, Array], offset: Array):
        best_loss, best_scale = carry
        code = jnp.maximum(code_max + offset, 0).astype(jnp.uint8)
        scale = jax.lax.bitcast_convert_type(code, jnp.float8_e8m0fnu)
        loss = eval_scale_loss_fn(scale)
        better = loss < best_loss
        return (
            jnp.where(better, loss, best_loss),
            jnp.where(better, scale, best_scale),
        ), None

    initial = (eval_scale_loss_fn(s_init), s_init)
    (_, scanned_scale), _ = jax.lax.scan(
        evaluate, initial, jnp.arange(-15, 1, dtype=jnp.int32)
    )
    best_scale = jnp.where(is_zero, s_init, scanned_scale)
    rep_lo, rep_hi = numerics.representable_range(enc, best_scale)
    best_min = jnp.where(is_zero, jnp.float32(0.0), rep_lo)
    best_max = jnp.where(is_zero, jnp.float32(0.0), rep_hi)
    override = (
        best_scale,
        None,
        None,
        jnp.where(is_zero, eps_init, jnp.bool_(False)),
        jnp.where(is_zero, sc_init, jnp.bool_(False)),
    )
    return best_min, best_max, override


@functools.partial(
    jax.jit,
    static_argnames=(
        "enc",
        "num_candidates",
        "shrink_f",
        "p_val",
        "eff_eps",
        "rounding",
        "e8m0_rounding",
    ),
)
def _mse_hist_kernel(
    source: Histogram,
    *,
    enc: Encoding,
    num_candidates: int,
    shrink_f: float,
    p_val: float,
    eff_eps: float,
    rounding: str,
    e8m0_rounding: Literal["floor", "ceil"] = "floor",
) -> CalibratedParams:
    inner = enc.scales[0]
    raw_min = jnp.asarray(source.min_val, dtype=jnp.float32)
    raw_max = jnp.asarray(source.max_val, dtype=jnp.float32)
    b_lo, b_hi, probs = _anchored_hist_bins(source)
    midpoints = jnp.float32(0.5) * b_lo + jnp.float32(0.5) * b_hi

    raw_amax_all = jnp.maximum(jnp.abs(raw_min), jnp.abs(raw_max))
    norm_s = _normalizer(raw_amax_all)
    inv_norm_mid = jnp.float32(1.0) / norm_s[..., None]

    def _eval_hist_scale(
        s_c: Array, zp_c: Array | None = None, gs_c: Array | None = None
    ) -> Array:
        zp_v = (
            None
            if zp_c is None
            else formats._widen_codes(zp_c).astype(jnp.float32)[..., None]
        )
        gs_v = None if gs_c is None else gs_c.astype(jnp.float32)[..., None]
        mid_hat = _quantize_dequantize_f32(
            midpoints, enc, s_c[..., None], zp_v, gs_v, rounding
        )
        err = _lp_error(jnp.abs(midpoints - mid_hat) * inv_norm_mid, p_val)
        return jnp.sum(probs * err, axis=-1)

    def _eval_hist_loss(c_min: Array, c_max: Array) -> Array:
        scale, zp, gs, _, _ = numerics.scales_from_range(c_min, c_max, enc, eps=eff_eps)
        return _eval_hist_scale(scale, zp, gs)

    mid_norm = midpoints * inv_norm_mid
    hist_rms = norm_s * jnp.sqrt(
        jnp.maximum(jnp.sum(probs * (mid_norm * mid_norm), axis=-1), jnp.float32(0.0))
    )

    hist_scale_override: (
        tuple[Array, Array | None, Array | None, Array, Array] | None
    ) = None
    if inner.symmetric and inner.scale_dtype == "float8_e8m0fnu":
        best_min, best_max, hist_scale_override = _solve_e8m0_mse(
            raw_amax_all, enc, eff_eps, e8m0_rounding, _eval_hist_scale
        )
    elif inner.symmetric:
        raw_amax = raw_amax_all
        init_state = (_eval_hist_loss(-raw_amax, raw_amax), -raw_amax, raw_amax)
        m_log = num_candidates // 2
        m_cdf = num_candidates - m_log
        tails = jnp.concatenate(
            [
                jnp.array([0.5], jnp.float32),
                jnp.linspace(0.1, 0.0, m_cdf, dtype=jnp.float32),
            ]
        )
        _, quantiles = _hist_quantiles(source, b_lo, b_hi, tails, symmetric=True)
        med_abs, cdf_cands = quantiles[0], quantiles[1:]
        zero_m = raw_amax == jnp.float32(0.0)
        eff_shrink = jnp.where(
            raw_amax > jnp.float32(10.0) * hist_rms,
            jnp.minimum(jnp.float32(shrink_f), jnp.float32(1e-3)),
            jnp.float32(shrink_f),
        )
        safe_hi = jnp.maximum(raw_amax, jnp.float32(eff_eps))
        safe_lo = jnp.clip(
            jnp.maximum(eff_shrink * raw_amax, med_abs),
            jnp.float32(eff_eps),
            safe_hi,
        )
        log_cands = _log_grid(safe_lo, safe_hi, m_log, zero_mask=zero_m)
        cands = jnp.concatenate([log_cands, cdf_cands], axis=0)
        _, best_min, best_max = _scan_hist_ranges(
            -cands, cands, _eval_hist_loss, init_state
        )
    else:
        init_min = jnp.minimum(raw_min, jnp.float32(0.0))
        init_max = jnp.maximum(raw_max, jnp.float32(0.0))
        state = (_eval_hist_loss(init_min, init_max), init_min, init_max)
        k_step = max(1, num_candidates // 4)
        z_max = init_max == jnp.float32(0.0)
        z_min = init_min == jnp.float32(0.0)
        hi_safe = jnp.maximum(init_max, jnp.float32(eff_eps))
        lo_safe = jnp.maximum(-init_min, jnp.float32(eff_eps))
        eff_shrink_hi = jnp.where(
            init_max > jnp.float32(10.0) * hist_rms,
            jnp.minimum(jnp.float32(shrink_f), jnp.float32(1e-3)),
            jnp.float32(shrink_f),
        )
        eff_shrink_lo = jnp.where(
            (-init_min) > jnp.float32(10.0) * hist_rms,
            jnp.minimum(jnp.float32(shrink_f), jnp.float32(1e-3)),
            jnp.float32(shrink_f),
        )

        # Pass 1: sweep r_max holding r_min fixed, then sweep r_min holding r_max fixed.
        if k_step >= 2:
            k_log = k_step // 2
            k_cdf = k_step - k_log
            tails = jnp.linspace(0.1, 0.0, k_cdf, dtype=jnp.float32)
            dn_qs, up_qs = _hist_quantiles(source, b_lo, b_hi, tails, symmetric=False)
            c_max_p1 = jnp.concatenate(
                [
                    _log_grid(
                        jnp.maximum(
                            eff_shrink_hi * hi_safe,
                            jnp.float32(eff_eps),
                        ),
                        hi_safe,
                        k_log,
                        zero_mask=z_max,
                    ),
                    up_qs,
                ],
                axis=0,
            )
            c_min_p1 = jnp.concatenate(
                [
                    -_log_grid(
                        jnp.maximum(
                            eff_shrink_lo * lo_safe,
                            jnp.float32(eff_eps),
                        ),
                        lo_safe,
                        k_log,
                        zero_mask=z_min,
                    ),
                    dn_qs,
                ],
                axis=0,
            )
        else:
            c_max_p1 = _lin_grid(
                jnp.float32(shrink_f) * init_max, init_max, k_step, zero_mask=z_max
            )
            c_min_p1 = -_lin_grid(
                jnp.float32(shrink_f) * (-init_min),
                -init_min,
                k_step,
                zero_mask=z_min,
            )

        b_min_rep = jnp.broadcast_to(state[1], c_max_p1.shape)
        state = _scan_hist_ranges(b_min_rep, c_max_p1, _eval_hist_loss, state)
        b_max_rep = jnp.broadcast_to(state[2], c_min_p1.shape)
        state = _scan_hist_ranges(c_min_p1, b_max_rep, _eval_hist_loss, state)

        # Pass 2: local refinement around Pass-1 optima enforcing r_min <= 0 <= r_max.
        c_max_p2 = _lin_grid(
            jnp.float32(0.5) * state[2],
            jnp.minimum(jnp.float32(2.0) * state[2], init_max),
            k_step,
            zero_mask=z_max,
        )
        state = _scan_hist_ranges(
            jnp.broadcast_to(state[1], c_max_p2.shape),
            c_max_p2,
            _eval_hist_loss,
            state,
        )
        c_min_p2 = -_lin_grid(
            jnp.float32(0.5) * (-state[1]),
            jnp.minimum(jnp.float32(2.0) * (-state[1]), -init_min),
            k_step,
            zero_mask=z_min,
        )
        _, best_min, best_max = _scan_hist_ranges(
            c_min_p2,
            jnp.broadcast_to(state[2], c_min_p2.shape),
            _eval_hist_loss,
            state,
        )

    return _finalize_hist_calibration(
        source,
        enc,
        eff_eps,
        raw_min=raw_min,
        raw_max=raw_max,
        r_min=best_min,
        r_max=best_max,
        b_lo=b_lo,
        b_hi=b_hi,
        probs=probs,
        method="mse",
        scale_override=hist_scale_override,
        e8m0_rounding=e8m0_rounding,
    )


@functools.partial(
    jax.jit,
    static_argnames=(
        "enc",
        "num_candidates",
        "shrink_f",
        "p_val",
        "eff_eps",
        "rounding",
        "e8m0_rounding",
    ),
)
def _mse_array_kernel(
    x_f32: Array,
    *,
    enc: Encoding,
    num_candidates: int,
    shrink_f: float,
    p_val: float,
    eff_eps: float,
    rounding: str,
    e8m0_rounding: Literal["floor", "ceil"] = "floor",
) -> CalibratedParams:
    inner = enc.scales[0]
    is_two_level = len(enc.scales) == 2
    inner_view = compute_blocked_view(inner.granularity, x_f32.shape)
    scale_shape = tuple(inner_view.scale_shape)
    s_view_shape = scale_to_blocked_view_shape(inner.granularity, scale_shape)
    x_view = x_f32.reshape(inner_view.x_view_shape)
    raw_min, raw_max, slice_elems = _blocked_extrema(x_view, inner_view, scale_shape)
    raw_amax = jnp.maximum(jnp.abs(raw_min), jnp.abs(raw_max))
    norm_s = _normalizer(raw_amax)
    inv_norm_view = jnp.float32(1.0) / norm_s.reshape(s_view_shape)
    x_norm = x_view * inv_norm_view
    rms = (
        norm_s
        * jnp.sqrt(
            jnp.mean(x_norm * x_norm, axis=inner_view.view_reduce_axes, keepdims=True)
        ).reshape(scale_shape)
        if inner_view.view_reduce_axes
        else jnp.abs(raw_max)
    )

    fixed_global_amax: Array | None = None
    gs_view_shape: tuple[int, ...] | None = None
    if is_two_level:
        fixed_global_amax = (
            jnp.max(raw_amax, keepdims=True) if raw_amax.ndim > 0 else raw_amax
        )
        gs_view_shape = scale_to_blocked_view_shape(
            inner.granularity, tuple(fixed_global_amax.shape)
        )

    def _eval_array_scale(
        s_c: Array, zp_c: Array | None = None, gs_c: Array | None = None
    ) -> Array:
        s_v = s_c.reshape(s_view_shape)
        zp_v = (
            None
            if zp_c is None
            else formats._widen_codes(zp_c).astype(jnp.float32).reshape(s_view_shape)
        )
        gs_v = (
            None
            if (gs_c is None or gs_view_shape is None)
            else gs_c.astype(jnp.float32).reshape(gs_view_shape)
        )
        x_hat = _quantize_dequantize_f32(x_view, enc, s_v, zp_v, gs_v, rounding)
        err = _lp_error(jnp.abs(x_view - x_hat) * inv_norm_view, p_val)
        return jnp.sum(err, axis=inner_view.view_reduce_axes).reshape(scale_shape)

    def _eval_array_loss(c_min: Array, c_max: Array) -> Array:
        scale, zp, gs, _, _ = numerics.scales_from_range(
            c_min, c_max, enc, eps=eff_eps, global_amax=fixed_global_amax
        )
        return _eval_array_scale(scale, zp, gs)

    array_scale_override: (
        tuple[Array, Array | None, Array | None, Array, Array] | None
    ) = None
    if inner.symmetric and inner.scale_dtype == "float8_e8m0fnu":
        best_min, best_max, array_scale_override = _solve_e8m0_mse(
            raw_amax, enc, eff_eps, e8m0_rounding, _eval_array_scale
        )
    else:
        best_min, best_max = _search_array_ranges(
            raw_min,
            raw_max,
            rms,
            _eval_array_loss,
            symmetric=inner.symmetric,
            num_candidates=num_candidates,
            min_shrink=shrink_f,
            eps=eff_eps,
        )

    return _finalize_array_calibration(
        x_view,
        inner_view,
        scale_shape,
        slice_elems,
        enc,
        eff_eps,
        raw_min=raw_min,
        raw_max=raw_max,
        r_min=best_min,
        r_max=best_max,
        method="mse",
        scale_override=array_scale_override,
        global_amax=fixed_global_amax,
        e8m0_rounding=e8m0_rounding,
    )


def mse(
    source: Array | Histogram,
    encoding_or_spec: Encoding | QSpec,
    *,
    num_candidates: int = 100,
    min_shrink: float = 0.2,
    p_norm: float = 2.0,
    eps: float | None = None,
) -> CalibratedParams:
    """Calibrate format-exact minimum-Lp-error clipping bounds inside a constant-memory ``jax.lax.scan``."""
    if type(num_candidates) is not int or num_candidates < 2:
        msg = f"num_candidates must be an int >= 2, got {num_candidates!r}"
        raise ValueError(msg)
    if (
        isinstance(min_shrink, bool)
        or not isinstance(min_shrink, (int, float))
        or not math.isfinite(min_shrink)
        or not (0.0 < float(min_shrink) < 1.0)
    ):
        msg = f"min_shrink must satisfy 0.0 < min_shrink < 1.0, got {min_shrink!r}"
        raise ValueError(msg)
    if (
        isinstance(p_norm, bool)
        or not isinstance(p_norm, (int, float))
        or not math.isfinite(p_norm)
        or float(p_norm) <= 0.0
    ):
        msg = f"p_norm must be a positive finite float, got {p_norm!r}"
        raise ValueError(msg)
    if (
        isinstance(encoding_or_spec, QSpec)
        and encoding_or_spec.rounding == "stochastic"
    ):
        msg = "calibrate.mse does not support stochastic rounding"
        raise ValueError(msg)

    enc, eff_eps = _resolve_encoding_and_eps(encoding_or_spec, eps)
    e8m0_rounding = _resolve_e8m0_rounding(encoding_or_spec)
    rounding = (
        encoding_or_spec.rounding if isinstance(encoding_or_spec, QSpec) else "nearest"
    )
    p_val = float(p_norm)
    shrink_f = float(min_shrink)

    if isinstance(source, Histogram):
        _validate_hist_source(source, enc)
        return _mse_hist_kernel(
            source,
            enc=enc,
            num_candidates=num_candidates,
            shrink_f=shrink_f,
            p_val=p_val,
            rounding=rounding,
            eff_eps=eff_eps,
            e8m0_rounding=e8m0_rounding,
        )

    x_f32 = _validate_array_source(source)
    return _mse_array_kernel(
        x_f32,
        enc=enc,
        num_candidates=num_candidates,
        shrink_f=shrink_f,
        p_val=p_val,
        rounding=rounding,
        eff_eps=eff_eps,
        e8m0_rounding=e8m0_rounding,
    )


__all__ = [
    "CalibratedParams",
    "CalibrationMethod",
    "Histogram",
    "HistogramLayout",
    "RangeDiagnostics",
    "estimate_scales",
    "minmax",
    "mse",
    "percentile",
]
