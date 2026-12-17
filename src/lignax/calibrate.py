"""Single-pass outlier-safe range calibration histograms, offline solvers, and scale bridges."""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import jax
import jax.core
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np

from lignax import numerics
from lignax.errors import _safe_getattr
from lignax.qarray import QArray, quantize
from lignax.quantizer import LearnedQuantizer, StaticQuantizer
from lignax.rounding import _check_real_floating, _hard_clip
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
    lo_np = np.asarray(lo_obj, dtype=np.uint64)
    hi_np = np.asarray(hi_obj, dtype=np.uint64)
    return (hi_np << np.uint64(32)) | lo_np


def _split_np_u32(val_u64: np.ndarray | np.uint64) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(val_u64, dtype=np.uint64)
    return (
        np.asarray(arr & np.uint64(0xFFFFFFFF), dtype=np.uint32),
        np.asarray(arr >> np.uint64(32), dtype=np.uint32),
    )


def _register_simple_pytree(
    cls: type[Any],
    child_fields: tuple[str, ...],
    aux_fields: tuple[str, ...] = (),
) -> None:
    def _flatten_with_keys(
        node: Any,
    ) -> tuple[list[tuple[jtu.GetAttrKey, Any]], tuple[Any, ...]]:
        children = [
            (jtu.GetAttrKey(name), getattr(node, name)) for name in child_fields
        ]
        aux = tuple(getattr(node, name) for name in aux_fields)
        return children, aux

    def _flatten(node: Any) -> tuple[list[Any], tuple[Any, ...]]:
        children = [getattr(node, name) for name in child_fields]
        aux = tuple(getattr(node, name) for name in aux_fields)
        return children, aux

    def _unflatten(aux: tuple[Any, ...], children: Any) -> Any:
        kw = dict(zip(aux_fields, aux, strict=True))
        return cls(*children, **kw)

    jtu.register_pytree_with_keys(cls, _flatten_with_keys, _unflatten, _flatten)


def _int_to_split_u32(count: int, shape: tuple[int, ...]) -> tuple[Array, Array]:
    lo_val = count & 0xFFFFFFFF
    hi_val = (count >> 32) & 0xFFFFFFFF
    return (
        jnp.full(shape, jnp.uint32(lo_val), dtype=jnp.uint32),
        jnp.full(shape, jnp.uint32(hi_val), dtype=jnp.uint32),
    )


def _sum_mask_u64(mask_2d: Array) -> tuple[Array, Array]:
    """Sum a non-empty boolean ``(C, M)`` mask along axis 1 into split ``(lo, hi)`` ``uint32[C]`` counters."""
    m = mask_2d.shape[1]
    chunk = 1 << 30
    if m <= chunk:
        lo = jnp.sum(mask_2d.astype(jnp.uint32), axis=1, dtype=jnp.uint32)
        return lo, jnp.zeros_like(lo)
    lo = jnp.zeros((mask_2d.shape[0],), dtype=jnp.uint32)
    hi = jnp.zeros((mask_2d.shape[0],), dtype=jnp.uint32)
    for start in range(0, m, chunk):
        part = jnp.sum(
            mask_2d[:, start : start + chunk].astype(jnp.uint32),
            axis=1,
            dtype=jnp.uint32,
        )
        lo, hi = _add_u64(lo, hi, part, jnp.zeros_like(part))
    return lo, hi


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
    if (
        isinstance(eff_eps, bool)
        or not isinstance(eff_eps, (int, float))
        or not math.isfinite(eff_eps)
        or eff_eps <= 0.0
    ):
        msg = f"eps must be a positive finite float, got {eff_eps!r}"
        raise ValueError(msg)
    return enc, float(eff_eps)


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
    return s_shape


# ---------------------------------------------------------------------------
# Histogram PyTree Container
# ---------------------------------------------------------------------------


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
    layout: str = "log_linear"
    num_bins: int = 2305
    exp_min: int = -20
    exp_max: int = 15
    mantissa_bits: int = 5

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
            if (
                not isinstance(lo_arr, jax.core.Tracer)
                and not isinstance(hi_arr, jax.core.Tracer)
                and bool(bounds_bad_any)
            ):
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

        if layout == "log_linear":
            sub = 1 << eff_mbits
            pos_bins = (eff_exp_max - eff_exp_min + 1) * sub
            zero_idx = pos_bins

            bits = jax.lax.bitcast_convert_type(x_f32, jnp.uint32)
            is_neg = (bits & jnp.uint32(0x80000000)) != jnp.uint32(0)
            mag_bits = bits & jnp.uint32(0x7FFFFFFF)
            is_exact_zero = valid_finite & (mag_bits == jnp.uint32(0))
            valid_nonzero = valid_finite & (mag_bits != jnp.uint32(0))

            biased_exp = ((mag_bits >> jnp.uint32(23)) & jnp.uint32(0xFF)).astype(
                jnp.int32
            )
            unbiased_exp = biased_exp - jnp.int32(127)
            is_under = valid_nonzero & (unbiased_exp < jnp.int32(eff_exp_min))
            is_over = valid_nonzero & (unbiased_exp > jnp.int32(eff_exp_max))

            if eff_mbits > 0:
                mant_idx = (
                    (mag_bits >> jnp.uint32(23 - eff_mbits)) & jnp.uint32(sub - 1)
                ).astype(jnp.int32)
            else:
                mant_idx = jnp.zeros_like(unbiased_exp)

            raw_k = (unbiased_exp - jnp.int32(eff_exp_min)) * jnp.int32(sub) + mant_idx
            k = jnp.where(
                is_under,
                jnp.int32(0),
                jnp.where(
                    is_over,
                    jnp.int32(pos_bins - 1),
                    jnp.clip(raw_k, jnp.int32(0), jnp.int32(pos_bins - 1)),
                ),
            )
            signed_idx = jnp.where(
                is_neg,
                jnp.int32(zero_idx - 1) - k,
                jnp.int32(zero_idx + 1) + k,
            )
            # Route exact-zero, masked-out, and non-finite entries to sentinel b_count under mode="drop".
            scatter_idx = jnp.where(valid_nonzero, signed_idx, jnp.int32(b_count))
            zero_lo, zero_hi = _sum_mask_u64(is_exact_zero)
            under_lo, under_hi = _sum_mask_u64(is_under)
            over_lo, over_hi = _sum_mask_u64(is_over)

            def _scatter_row_loglin(
                idx_row: Array, z_lo: Array, z_hi: Array
            ) -> tuple[Array, Array]:
                c_lo = (
                    jnp.zeros((b_count,), dtype=jnp.uint32)
                    .at[idx_row]
                    .add(jnp.uint32(1), mode="drop")
                )
                c_hi = jnp.zeros((b_count,), dtype=jnp.uint32)
                z_prev_lo = c_lo[zero_idx]
                z_new_lo, z_new_hi = _add_u64(z_prev_lo, jnp.uint32(0), z_lo, z_hi)
                return c_lo.at[zero_idx].set(z_new_lo), c_hi.at[zero_idx].set(z_new_hi)

            counts_lo_2d, counts_hi_2d = jax.vmap(_scatter_row_loglin)(
                scatter_idx, zero_lo, zero_hi
            )
        else:
            assert lin_lo_c is not None and lin_hi_c is not None
            row_valid_bounds = (
                jnp.isfinite(lin_lo_c) & jnp.isfinite(lin_hi_c) & (lin_lo_c <= lin_hi_c)
            )
            eff_valid = valid_finite & row_valid_bounds
            is_under = eff_valid & (x_f32 < lin_lo_c)
            is_over = eff_valid & (x_f32 > lin_hi_c)
            under_lo, under_hi = _sum_mask_u64(is_under)
            over_lo, over_hi = _sum_mask_u64(is_over)

            is_const = lin_lo_c == lin_hi_c
            half_span = jnp.float32(0.5) * lin_hi_c - jnp.float32(0.5) * lin_lo_c
            safe_half_span = jnp.where(
                (~is_const) & row_valid_bounds & (half_span > jnp.float32(0.0)),
                half_span,
                jnp.float32(1.0),
            )
            rel = (
                (jnp.float32(0.5) * x_f32 - jnp.float32(0.5) * lin_lo_c)
                / safe_half_span
            ) * jnp.float32(b_count)
            raw_idx = jnp.clip(
                jnp.floor(rel).astype(jnp.int32),
                jnp.int32(0),
                jnp.int32(b_count - 1),
            )
            const_idx = jnp.where(is_over, jnp.int32(b_count - 1), jnp.int32(0))
            lin_idx = jnp.where(is_const, const_idx, raw_idx)
            scatter_idx = jnp.where(eff_valid, lin_idx, jnp.int32(b_count))

            def _scatter_row_lin(idx_row: Array) -> tuple[Array, Array]:
                c_lo = (
                    jnp.zeros((b_count,), dtype=jnp.uint32)
                    .at[idx_row]
                    .add(jnp.uint32(1), mode="drop")
                )
                return c_lo, jnp.zeros((b_count,), dtype=jnp.uint32)

            counts_lo_2d, counts_hi_2d = jax.vmap(_scatter_row_lin)(scatter_idx)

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
            c_u64 = _combine_np_u64(h.counts_lo, h.counts_hi)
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

            acc_counts = acc_counts + c_u64
            acc_sample = acc_sample + s_u64
            acc_nonfinite = acc_nonfinite + _combine_np_u64(
                h.nonfinite_count_lo, h.nonfinite_count_hi
            )
            acc_under = acc_under + _combine_np_u64(
                h.underflow_count_lo, h.underflow_count_hi
            )
            acc_over = acc_over + _combine_np_u64(
                h.overflow_count_lo, h.overflow_count_hi
            )
            acc_min = np.asarray(
                np.minimum(acc_min, np.asarray(h.min_val, dtype=np.float32)),
                dtype=np.float32,
            )
            acc_max = np.asarray(
                np.maximum(acc_max, np.asarray(h.max_val, dtype=np.float32)),
                dtype=np.float32,
            )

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


def _hist_flatten_with_keys(
    node: Histogram,
) -> tuple[list[tuple[jtu.GetAttrKey, Any]], tuple[str, int, int, int, int]]:
    children: list[tuple[jtu.GetAttrKey, Any]] = [
        (jtu.GetAttrKey("counts_lo"), node.counts_lo),
        (jtu.GetAttrKey("counts_hi"), node.counts_hi),
        (jtu.GetAttrKey("min_val"), node.min_val),
        (jtu.GetAttrKey("max_val"), node.max_val),
    ]
    if node.layout == "linear":
        children.append((jtu.GetAttrKey("linear_lo"), node.linear_lo))
        children.append((jtu.GetAttrKey("linear_hi"), node.linear_hi))
    children.extend(
        [
            (jtu.GetAttrKey("sample_count_lo"), node.sample_count_lo),
            (jtu.GetAttrKey("sample_count_hi"), node.sample_count_hi),
            (jtu.GetAttrKey("nonfinite_count_lo"), node.nonfinite_count_lo),
            (jtu.GetAttrKey("nonfinite_count_hi"), node.nonfinite_count_hi),
            (jtu.GetAttrKey("underflow_count_lo"), node.underflow_count_lo),
            (jtu.GetAttrKey("underflow_count_hi"), node.underflow_count_hi),
            (jtu.GetAttrKey("overflow_count_lo"), node.overflow_count_lo),
            (jtu.GetAttrKey("overflow_count_hi"), node.overflow_count_hi),
            (jtu.GetAttrKey("bounds_mismatch"), node.bounds_mismatch),
        ]
    )
    aux = (
        node.layout,
        node.num_bins,
        node.exp_min,
        node.exp_max,
        node.mantissa_bits,
    )
    return children, aux


def _hist_flatten(
    node: Histogram,
) -> tuple[list[Any], tuple[str, int, int, int, int]]:
    children = [node.counts_lo, node.counts_hi, node.min_val, node.max_val]
    if node.layout == "linear":
        children.extend([node.linear_lo, node.linear_hi])
    children.extend(
        [
            node.sample_count_lo,
            node.sample_count_hi,
            node.nonfinite_count_lo,
            node.nonfinite_count_hi,
            node.underflow_count_lo,
            node.underflow_count_hi,
            node.overflow_count_lo,
            node.overflow_count_hi,
            node.bounds_mismatch,
        ]
    )
    aux = (
        node.layout,
        node.num_bins,
        node.exp_min,
        node.exp_max,
        node.mantissa_bits,
    )
    return children, aux


def _hist_unflatten(aux: tuple[str, int, int, int, int], children: Any) -> Histogram:
    layout, num_bins, exp_min, exp_max, mantissa_bits = aux
    it = iter(children)
    counts_lo = next(it)
    counts_hi = next(it)
    min_val = next(it)
    max_val = next(it)
    linear_lo = next(it) if layout == "linear" else None
    linear_hi = next(it) if layout == "linear" else None
    sample_count_lo = next(it)
    sample_count_hi = next(it)
    nonfinite_count_lo = next(it)
    nonfinite_count_hi = next(it)
    underflow_count_lo = next(it)
    underflow_count_hi = next(it)
    overflow_count_lo = next(it)
    overflow_count_hi = next(it)
    bounds_mismatch = next(it)
    return Histogram(
        counts_lo=counts_lo,
        counts_hi=counts_hi,
        min_val=min_val,
        max_val=max_val,
        linear_lo=linear_lo,
        linear_hi=linear_hi,
        sample_count_lo=sample_count_lo,
        sample_count_hi=sample_count_hi,
        nonfinite_count_lo=nonfinite_count_lo,
        nonfinite_count_hi=nonfinite_count_hi,
        underflow_count_lo=underflow_count_lo,
        underflow_count_hi=underflow_count_hi,
        overflow_count_lo=overflow_count_lo,
        overflow_count_hi=overflow_count_hi,
        bounds_mismatch=bounds_mismatch,
        layout=layout,
        num_bins=num_bins,
        exp_min=exp_min,
        exp_max=exp_max,
        mantissa_bits=mantissa_bits,
    )


jtu.register_pytree_with_keys(
    Histogram, _hist_flatten_with_keys, _hist_unflatten, _hist_flatten
)


# ---------------------------------------------------------------------------
# RangeDiagnostics and CalibratedParams PyTrees
# ---------------------------------------------------------------------------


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
    method: CalibrationMethod = "minmax"

    def __repr__(self) -> str:
        s_shape = _safe_getattr(self.raw_min, "shape")
        return f"RangeDiagnostics(method={self.method!r}, shape={s_shape})"


_register_simple_pytree(
    RangeDiagnostics,
    (
        "raw_min",
        "raw_max",
        "clipped_min",
        "clipped_max",
        "clipping_fraction",
        "eps_clamped",
        "scale_clamped",
        "degenerate_fallback",
        "sample_count_lo",
        "sample_count_hi",
        "nonfinite_count_lo",
        "nonfinite_count_hi",
        "underflow_count_lo",
        "underflow_count_hi",
        "overflow_count_lo",
        "overflow_count_hi",
    ),
    ("method",),
)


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


@dataclass(frozen=True, eq=False)
class CalibratedParams:
    """Calibrated scale/range container bridging StaticQuantizer, LearnedQuantizer, and QArray."""

    _lignax_frozen_stat_node: ClassVar[bool] = True

    scale: Any
    zero_point: Any
    global_scale: Any
    r_min: Any
    r_max: Any
    diagnostics: Any
    encoding: Encoding
    eps: float = 1e-7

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


def _cal_flatten_with_keys(
    node: CalibratedParams,
) -> tuple[list[tuple[jtu.GetAttrKey, Any]], tuple[Encoding, float]]:
    children: list[tuple[jtu.GetAttrKey, Any]] = [(jtu.GetAttrKey("scale"), node.scale)]
    if not node.encoding.scales[0].symmetric:
        children.append((jtu.GetAttrKey("zero_point"), node.zero_point))
    if len(node.encoding.scales) == 2:
        children.append((jtu.GetAttrKey("global_scale"), node.global_scale))
    children.extend(
        [
            (jtu.GetAttrKey("r_min"), node.r_min),
            (jtu.GetAttrKey("r_max"), node.r_max),
            (jtu.GetAttrKey("diagnostics"), node.diagnostics),
        ]
    )
    return children, (node.encoding, node.eps)


def _cal_flatten(
    node: CalibratedParams,
) -> tuple[list[Any], tuple[Encoding, float]]:
    children = [node.scale]
    if not node.encoding.scales[0].symmetric:
        children.append(node.zero_point)
    if len(node.encoding.scales) == 2:
        children.append(node.global_scale)
    children.extend([node.r_min, node.r_max, node.diagnostics])
    return children, (node.encoding, node.eps)


def _cal_unflatten(aux: tuple[Encoding, float], children: Any) -> CalibratedParams:
    encoding, eps = aux
    it = iter(children)
    scale = next(it)
    zero_point = None if encoding.scales[0].symmetric else next(it)
    global_scale = None if len(encoding.scales) < 2 else next(it)
    r_min = next(it)
    r_max = next(it)
    diagnostics = next(it)
    return CalibratedParams(
        scale=scale,
        zero_point=zero_point,
        global_scale=global_scale,
        r_min=r_min,
        r_max=r_max,
        diagnostics=diagnostics,
        encoding=encoding,
        eps=eps,
    )


jtu.register_pytree_with_keys(
    CalibratedParams, _cal_flatten_with_keys, _cal_unflatten, _cal_flatten
)


# ---------------------------------------------------------------------------
# Internal Histogram CDF, Clipping, and Evaluation Helpers
# ---------------------------------------------------------------------------


def _validate_array_source(x: Array) -> Array:
    _check_real_floating(x, name="source")
    if x.size == 0:
        msg = "Cannot calibrate on an empty array (sample_count == 0)"
        raise ValueError(msg)
    if not isinstance(x, jax.core.Tracer) and not bool(jnp.all(jnp.isfinite(x))):
        msg = "Calibration input array contains non-finite values"
        raise ValueError(msg)
    return x.astype(jnp.float32)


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

    bm = jnp.asarray(hist.bounds_mismatch)
    nf_lo = jnp.asarray(hist.nonfinite_count_lo)
    nf_hi = jnp.asarray(hist.nonfinite_count_hi)
    sc_lo = jnp.asarray(hist.sample_count_lo)
    sc_hi = jnp.asarray(hist.sample_count_hi)
    min_v = jnp.asarray(hist.min_val, dtype=jnp.float32)
    max_v = jnp.asarray(hist.max_val, dtype=jnp.float32)

    is_traced = any(
        isinstance(arr, jax.core.Tracer)
        for arr in (bm, nf_lo, nf_hi, sc_lo, sc_hi, min_v, max_v)
    )
    if not is_traced:
        if bool(jnp.any(bm)):
            msg = "Cannot calibrate from Histogram with bounds_mismatch=True"
            raise ValueError(msg)
        if bool(jnp.any(_u64_is_nonzero(nf_lo, nf_hi))):
            msg = "Cannot calibrate from Histogram with nonfinite_count > 0"
            raise ValueError(msg)
        if bool(jnp.any(_u64_is_zero(sc_lo, sc_hi))):
            msg = "Cannot calibrate from Histogram with sample_count == 0"
            raise ValueError(msg)
        if not bool(jnp.all(jnp.isfinite(min_v) & jnp.isfinite(max_v))) or not bool(
            jnp.all(min_v <= max_v)
        ):
            msg = "Histogram min_val and max_val must be finite with min_val <= max_val"
            raise ValueError(msg)


def _anchored_hist_bins(hist: Histogram) -> tuple[Array, Array, Array]:
    """Return ``(bin_lo, bin_hi, probs)`` of shape ``(*scale_shape, B)`` anchored on ``[min_val, max_val]``."""
    min_v = jnp.asarray(hist.min_val, dtype=jnp.float32)
    max_v = jnp.asarray(hist.max_val, dtype=jnp.float32)
    scale_shape = tuple(min_v.shape)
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

        b_lo = jnp.broadcast_to(
            jnp.asarray(base_lo_np, dtype=jnp.float32), (*scale_shape, b_count)
        )
        b_hi = jnp.broadcast_to(
            jnp.asarray(base_hi_np, dtype=jnp.float32), (*scale_shape, b_count)
        )

        # Anchor outer overflow and inner underflow bins to observed [min_val, max_val].
        b_lo = b_lo.at[..., 0].set(jnp.minimum(b_lo[..., 0], min_v))
        b_hi = b_hi.at[..., -1].set(jnp.maximum(b_hi[..., -1], max_v))
        has_under = _u64_is_nonzero(hist.underflow_count_lo, hist.underflow_count_hi)
        b_hi = b_hi.at[..., zero_idx - 1].set(
            jnp.where(has_under, jnp.float32(0.0), b_hi[..., zero_idx - 1])
        )
        b_lo = b_lo.at[..., zero_idx + 1].set(
            jnp.where(has_under, jnp.float32(0.0), b_lo[..., zero_idx + 1])
        )
    else:
        lin_lo = jnp.asarray(hist.linear_lo, dtype=jnp.float32)
        lin_hi = jnp.asarray(hist.linear_hi, dtype=jnp.float32)
        fracs = jnp.arange(b_count + 1, dtype=jnp.float32) / jnp.float32(b_count)
        span = lin_hi - lin_lo
        edges = lin_lo[..., None] + span[..., None] * fracs
        b_lo = edges[..., :-1]
        b_hi = edges[..., 1:]
        b_lo = b_lo.at[..., 0].set(jnp.minimum(b_lo[..., 0], min_v))
        b_hi = b_hi.at[..., -1].set(jnp.maximum(b_hi[..., -1], max_v))

    safe_min = jnp.where(jnp.isfinite(min_v), min_v, jnp.float32(0.0))[..., None]
    safe_max = jnp.where(jnp.isfinite(max_v), max_v, jnp.float32(0.0))[..., None]
    eff_lo = jnp.clip(b_lo, safe_min, safe_max)
    eff_hi = jnp.clip(b_hi, safe_min, safe_max)
    return eff_lo, eff_hi, probs


def _survival_at(t: Array, int_lo: Array, int_hi: Array, probs: Array) -> Array:
    """Evaluate piecewise-uniform survival ``P(X > t)`` across arbitrary intervals ``[int_lo, int_hi]``.

    ``t`` has shape ``(*batch, *scale_shape)`` while intervals have shape ``(*scale_shape, K)``.
    """
    t_exp = t[..., None]
    width = int_hi - int_lo
    is_point = width <= jnp.float32(0.0)
    safe_w = jnp.where(is_point, jnp.float32(1.0), width)
    frac_above = jnp.where(
        is_point,
        (int_lo > t_exp).astype(jnp.float32),
        jnp.clip((int_hi - t_exp) / safe_w, jnp.float32(0.0), jnp.float32(1.0)),
    )
    return jnp.sum(probs * frac_above, axis=-1)


def _f32_to_ord_u32(x: Array) -> Array:
    """Map finite ``float32`` values monotonically to ordered ``uint32`` bit indices."""
    x_c = jnp.where(x == jnp.float32(0.0), jnp.float32(0.0), x)
    u = jax.lax.bitcast_convert_type(x_c, jnp.uint32)
    is_neg = (u & jnp.uint32(0x80000000)) != jnp.uint32(0)
    return jnp.where(is_neg, ~u, u | jnp.uint32(0x80000000))


def _ord_u32_to_f32(ord_u: Array) -> Array:
    """Invert ``_f32_to_ord_u32`` back to canonical finite ``float32`` values."""
    is_nonneg = (ord_u & jnp.uint32(0x80000000)) != jnp.uint32(0)
    u = jnp.where(is_nonneg, ord_u & jnp.uint32(0x7FFFFFFF), ~ord_u)
    f = jax.lax.bitcast_convert_type(u, jnp.float32)
    return jnp.where(f == jnp.float32(0.0), jnp.float32(0.0), f)


@jax.jit
def _bisect_survival_quantiles(
    tail_qs: Array,
    int_lo: Array,
    int_hi: Array,
    probs: Array,
    *,
    domain_lo: Array,
    domain_hi: Array,
) -> Array:
    """Solve ``inf { t in [domain_lo, domain_hi] : P(X > t) <= tail_q }`` via 32-step IEEE-754 ``uint32`` bisection."""
    lo_init = jnp.broadcast_to(domain_lo, (*tail_qs.shape, *domain_lo.shape))
    hi_init = jnp.broadcast_to(domain_hi, (*tail_qs.shape, *domain_hi.shape))
    target_tail = jnp.reshape(tail_qs, (*tail_qs.shape, *((1,) * domain_lo.ndim)))

    lo_u0 = _f32_to_ord_u32(lo_init)
    hi_u0 = jnp.maximum(_f32_to_ord_u32(hi_init), lo_u0)

    def _step(_i: int, bounds: tuple[Array, Array]) -> tuple[Array, Array]:
        lo_u, hi_u = bounds
        mid_u = (
            (lo_u >> jnp.uint32(1))
            + (hi_u >> jnp.uint32(1))
            + (lo_u & hi_u & jnp.uint32(1))
        )
        mid_f = _ord_u32_to_f32(mid_u)
        surv = _survival_at(mid_f, int_lo, int_hi, probs)
        cond = surv <= target_tail
        return jnp.where(cond, lo_u, mid_u), jnp.where(cond, mid_u, hi_u)

    _lo_uf, hi_uf = jax.lax.fori_loop(0, 32, _step, (lo_u0, hi_u0))
    hi_f = _ord_u32_to_f32(hi_uf)
    at_lo = _survival_at(lo_init, int_lo, int_hi, probs) <= target_tail
    res = jnp.where(at_lo, lo_init, hi_f)
    return jnp.where(target_tail <= jnp.float32(0.0), hi_init, res)


def _folded_abs_intervals(
    b_lo: Array, b_hi: Array, probs: Array
) -> tuple[Array, Array, Array]:
    """Fold signed bins ``[b_lo, b_hi]`` into ``|x|`` intervals, splitting any bin straddling ``0.0``."""
    straddles = (b_lo < jnp.float32(0.0)) & (b_hi > jnp.float32(0.0))
    width = b_hi - b_lo
    safe_w = jnp.where(straddles & (width > jnp.float32(0.0)), width, jnp.float32(1.0))

    all_neg = b_hi <= jnp.float32(0.0)
    # Primary interval: [-b_hi, -b_lo] for negative bins, [0, b_hi] for straddling, [b_lo, b_hi] for positive.
    u1 = jnp.where(straddles, jnp.float32(0.0), jnp.where(all_neg, -b_hi, b_lo))
    v1 = jnp.where(straddles, b_hi, jnp.where(all_neg, -b_lo, b_hi))
    p1 = jnp.where(straddles, probs * (b_hi / safe_w), probs)

    # Secondary interval: [0, -b_lo] only for straddling bins (zero mass elsewhere).
    u2 = jnp.zeros_like(b_lo)
    v2 = jnp.where(straddles, -b_lo, jnp.float32(0.0))
    p2 = jnp.where(straddles, probs * ((-b_lo) / safe_w), jnp.float32(0.0))

    return (
        jnp.concatenate([u1, u2], axis=-1),
        jnp.concatenate([v1, v2], axis=-1),
        jnp.concatenate([p1, p2], axis=-1),
    )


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
    c_lo = clip_lo[..., None]
    c_hi = clip_hi[..., None]
    width = b_hi - b_lo
    is_point = width <= jnp.float32(0.0)
    safe_w = jnp.where(is_point, jnp.float32(1.0), width)
    below = jnp.where(
        is_point,
        (b_lo < c_lo).astype(jnp.float32),
        jnp.clip((c_lo - b_lo) / safe_w, jnp.float32(0.0), jnp.float32(1.0)),
    )
    above = jnp.where(
        is_point,
        (b_hi > c_hi).astype(jnp.float32),
        jnp.clip((b_hi - c_hi) / safe_w, jnp.float32(0.0), jnp.float32(1.0)),
    )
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


def _quantize_dequantize_nearest_f32(
    vals: Array,
    encoding: Encoding,
    scale_view: Array,
    zp_view: Array | None,
    gs_view: Array | None,
    raw_e8m0_scale: Array | None,
    e8m0_shape: tuple[int, ...] | None,
) -> Array:
    fmt = encoding.format
    if raw_e8m0_scale is not None:
        assert e8m0_shape is not None
        _is_min, s_hi, pre_mul, post_mul = numerics._decode_e8m0_scale_parts(
            raw_e8m0_scale
        )
        v = (vals * pre_mul.reshape(e8m0_shape)) / s_hi.reshape(e8m0_shape)
        q = fmt.quantize_elements(v, "nearest", None)
        return (q * s_hi.reshape(e8m0_shape)) * post_mul.reshape(e8m0_shape)

    eff_s = scale_view if gs_view is None else scale_view * gs_view
    v = vals / eff_s
    if zp_view is None:
        q = fmt.quantize_elements(v, "nearest", None)
        return q * eff_s
    q = _hard_clip(jnp.rint(v) + zp_view, jnp.float32(fmt.qmin), jnp.float32(fmt.qmax))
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
    sc_lo, sc_hi = _int_to_split_u32(slice_elems, scale_shape)
    z_u32 = jnp.zeros(scale_shape, dtype=jnp.uint32)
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
        nonfinite_count_lo=z_u32,
        nonfinite_count_hi=z_u32,
        underflow_count_lo=z_u32,
        underflow_count_hi=z_u32,
        overflow_count_lo=z_u32,
        overflow_count_hi=z_u32,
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

    if inner.symmetric:
        amax = jnp.maximum(jnp.abs(raw_min), jnp.abs(raw_max))
        r_min, r_max = -amax, amax
    else:
        r_min = jnp.minimum(raw_min, jnp.float32(0.0))
        r_max = jnp.maximum(raw_max, jnp.float32(0.0))

    if isinstance(encoding_or_spec, QSpec) and not isinstance(
        encoding_or_spec.range, (AbsMax, MinMax, Fixed, Learned)
    ):
        scale, zp, gs = encoding_or_spec.range.estimate(x_f32, enc, eff_eps)
        numerics._validate_external_scales(enc, zp, gs)
    elif inner.symmetric:
        scale, zp, gs = numerics.estimate_absmax(
            x_f32, enc, eff_eps, e8m0_rounding=e8m0_rounding
        )
    else:
        scale, zp, gs = numerics.estimate_minmax(x_f32, enc, eff_eps)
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
    enc, eff_eps = _resolve_encoding_and_eps(encoding_or_spec, eps)
    e8m0_rounding = _resolve_e8m0_rounding(encoding_or_spec)
    inner = enc.scales[0]

    if isinstance(source, Histogram):
        _validate_hist_source(source, enc)
        raw_min = jnp.asarray(source.min_val, dtype=jnp.float32)
        raw_max = jnp.asarray(source.max_val, dtype=jnp.float32)
        if inner.symmetric:
            amax = jnp.maximum(jnp.abs(raw_min), jnp.abs(raw_max))
            r_min, r_max = -amax, amax
        else:
            r_min = jnp.minimum(raw_min, jnp.float32(0.0))
            r_max = jnp.maximum(raw_max, jnp.float32(0.0))
        b_lo, b_hi, probs = _anchored_hist_bins(source)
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
            method="minmax",
            e8m0_rounding=e8m0_rounding,
        )

    x_f32 = _validate_array_source(source)
    inner_view = compute_blocked_view(inner.granularity, x_f32.shape)
    scale_shape = tuple(inner_view.scale_shape)
    x_view = x_f32.reshape(inner_view.x_view_shape)
    raw_min, raw_max, slice_elems = _blocked_extrema(x_view, inner_view, scale_shape)
    if inner.symmetric:
        amax = jnp.maximum(jnp.abs(raw_min), jnp.abs(raw_max))
        r_min, r_max = -amax, amax
    else:
        r_min = jnp.minimum(raw_min, jnp.float32(0.0))
        r_max = jnp.maximum(raw_max, jnp.float32(0.0))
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
        method="minmax",
        e8m0_rounding=e8m0_rounding,
    )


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
    pct = float(percentile)
    enc, eff_eps = _resolve_encoding_and_eps(encoding_or_spec, eps)
    e8m0_rounding = _resolve_e8m0_rounding(encoding_or_spec)
    inner = enc.scales[0]

    if isinstance(source, Histogram):
        _validate_hist_source(source, enc)
        raw_min = jnp.asarray(source.min_val, dtype=jnp.float32)
        raw_max = jnp.asarray(source.max_val, dtype=jnp.float32)
        b_lo, b_hi, probs = _anchored_hist_bins(source)

        if inner.symmetric:
            raw_amax = jnp.maximum(jnp.abs(raw_min), jnp.abs(raw_max))
            if pct == 100.0:
                t_q = raw_amax
            else:
                tail_q = jnp.asarray([(100.0 - pct) / 100.0], dtype=jnp.float32)
                abs_lo, abs_hi, abs_p = _folded_abs_intervals(b_lo, b_hi, probs)
                t_q = _bisect_survival_quantiles(
                    tail_q,
                    abs_lo,
                    abs_hi,
                    abs_p,
                    domain_lo=jnp.zeros_like(raw_amax),
                    domain_hi=raw_amax,
                )[0]
            r_min, r_max = -t_q, t_q
        else:
            if pct == 100.0:
                lo_q, hi_q = raw_min, raw_max
            else:
                half_tail = (100.0 - pct) / 200.0
                tails = jnp.asarray([1.0 - half_tail, half_tail], dtype=jnp.float32)
                qs = _bisect_survival_quantiles(
                    tails,
                    b_lo,
                    b_hi,
                    probs,
                    domain_lo=raw_min,
                    domain_hi=raw_max,
                )
                lo_q, hi_q = qs[0], qs[1]
            r_min = jnp.minimum(lo_q, jnp.float32(0.0))
            r_max = jnp.maximum(hi_q, jnp.float32(0.0))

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
            method="percentile",
            e8m0_rounding=e8m0_rounding,
        )

    x_f32 = _validate_array_source(source)
    inner_view = compute_blocked_view(inner.granularity, x_f32.shape)
    scale_shape = tuple(inner_view.scale_shape)
    x_view = x_f32.reshape(inner_view.x_view_shape)
    reduce_set = set(inner_view.view_reduce_axes)
    kept_axes = tuple(i for i in range(x_view.ndim) if i not in reduce_set)
    perm = (*kept_axes, *inner_view.view_reduce_axes)
    slice_elems = (
        math.prod(x_view.shape[i] for i in inner_view.view_reduce_axes)
        if inner_view.view_reduce_axes
        else 1
    )
    n_slices = math.prod(scale_shape)
    x_flat = (jnp.transpose(x_view, perm) if perm else x_view).reshape(
        n_slices, slice_elems
    )
    raw_min = jnp.min(x_flat, axis=1).reshape(scale_shape)
    raw_max = jnp.max(x_flat, axis=1).reshape(scale_shape)

    if inner.symmetric:
        t_q = jnp.percentile(jnp.abs(x_flat), pct, axis=1).reshape(scale_shape)
        r_min, r_max = -t_q, t_q
    else:
        alpha = (100.0 - pct) / 2.0
        lo_q = jnp.percentile(x_flat, alpha, axis=1).reshape(scale_shape)
        hi_q = jnp.percentile(x_flat, 100.0 - alpha, axis=1).reshape(scale_shape)
        r_min = jnp.minimum(lo_q, jnp.float32(0.0))
        r_max = jnp.maximum(hi_q, jnp.float32(0.0))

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
        method="percentile",
        e8m0_rounding=e8m0_rounding,
    )


def _lp_error(diff: Array, p_norm: float) -> Array:
    if p_norm == 2.0:
        return diff * diff
    if p_norm == 1.0:
        return diff
    return jnp.power(diff, jnp.float32(p_norm))


def _scan_best_candidates(
    cand_mins: Array,
    cand_maxs: Array,
    eval_loss_fn: Any,
    init_state: tuple[Array, Array, Array],
) -> tuple[Array, Array, Array]:
    def _body(
        carry: tuple[Array, Array, Array], cand_pair: tuple[Array, Array]
    ) -> tuple[tuple[Array, Array, Array], None]:
        best_loss, best_min, best_max = carry
        c_min, c_max = cand_pair
        loss = eval_loss_fn(c_min, c_max)
        better = loss < best_loss
        next_carry = (
            jnp.where(better, loss, best_loss),
            jnp.where(better, c_min, best_min),
            jnp.where(better, c_max, best_max),
        )
        return next_carry, None

    best_carry, _ = jax.lax.scan(_body, init_state, (cand_mins, cand_maxs))
    return best_carry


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


def _e8m0_candidate_scales(raw_amax: Array, qmax: float) -> Array:
    """Static ``M_e8m0 = 16`` direct E8M0 scale-code grid covering floor and ceil codes."""
    u8_floor = jax.lax.bitcast_convert_type(
        numerics._quantize_e8m0_scale(raw_amax, qmax, rounding="floor"), jnp.uint8
    ).astype(jnp.int32)
    code_max = jnp.minimum(u8_floor + jnp.int32(1), jnp.int32(254))
    offsets = jnp.arange(-15, 1, dtype=jnp.int32).reshape((16, *((1,) * raw_amax.ndim)))
    codes = jnp.clip(code_max[None, ...] + offsets, jnp.int32(0), jnp.int32(254))
    return jax.lax.bitcast_convert_type(codes.astype(jnp.uint8), jnp.float8_e8m0fnu)


def _scan_best_e8m0_scales(
    cand_scales: Array,
    eval_scale_loss_fn: Any,
    init_scale: Array,
) -> Array:
    init_state = (eval_scale_loss_fn(init_scale), init_scale)

    def _body(
        carry: tuple[Array, Array], cand_scale: Array
    ) -> tuple[tuple[Array, Array], None]:
        best_loss, best_scale = carry
        loss = eval_scale_loss_fn(cand_scale)
        better = loss < best_loss
        return (
            jnp.where(better, loss, best_loss),
            jnp.where(better, cand_scale, best_scale),
        ), None

    (_, best_scale), _ = jax.lax.scan(_body, init_state, cand_scales)
    return best_scale


def _solve_e8m0_mse(
    raw_amax: Array,
    enc: Encoding,
    eff_eps: float,
    e8m0_rounding: Literal["floor", "ceil"],
    eval_scale_loss_fn: Any,
) -> tuple[Array, Array, tuple[Array, Array | None, Array | None, Array, Array]]:
    is_zero = raw_amax == jnp.float32(0.0)
    s_init, _zp_init, _gs_init, eps_init, sc_init = numerics.scales_from_range(
        -raw_amax, raw_amax, enc, eps=eff_eps, e8m0_rounding=e8m0_rounding
    )
    e8_scales = _e8m0_candidate_scales(raw_amax, enc.format.qmax)
    scanned_scale = _scan_best_e8m0_scales(e8_scales, eval_scale_loss_fn, s_init)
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
    e8m0_rounding: Literal["floor", "ceil"] = "floor",
) -> CalibratedParams:
    inner = enc.scales[0]
    raw_min = jnp.asarray(source.min_val, dtype=jnp.float32)
    raw_max = jnp.asarray(source.max_val, dtype=jnp.float32)
    scale_shape = tuple(raw_min.shape)
    b_lo, b_hi, probs = _anchored_hist_bins(source)
    midpoints = jnp.float32(0.5) * b_lo + jnp.float32(0.5) * b_hi

    raw_amax_all = jnp.maximum(jnp.abs(raw_min), jnp.abs(raw_max))
    norm_s = jnp.where(raw_amax_all > jnp.float32(0.0), raw_amax_all, jnp.float32(1.0))
    inv_norm_mid = jnp.float32(1.0) / norm_s[..., None]

    def _eval_hist_e8m0_loss(s_c: Array) -> Array:
        mid_hat = _quantize_dequantize_nearest_f32(
            midpoints, enc, s_c, None, None, s_c, (*scale_shape, 1)
        )
        err = _lp_error(jnp.abs(midpoints - mid_hat) * inv_norm_mid, p_val)
        return jnp.sum(probs * err, axis=-1)

    def _eval_hist_loss(c_min: Array, c_max: Array) -> Array:
        s_c, zp_c, gs_c, _, _ = numerics.scales_from_range(
            c_min, c_max, enc, eps=eff_eps
        )
        s_v = s_c.astype(jnp.float32)[..., None]
        zp_v = None if zp_c is None else zp_c.astype(jnp.float32)[..., None]
        gs_v = None if gs_c is None else gs_c.astype(jnp.float32)[..., None]
        mid_hat = _quantize_dequantize_nearest_f32(
            midpoints, enc, s_v, zp_v, gs_v, None, None
        )
        err = _lp_error(jnp.abs(midpoints - mid_hat) * inv_norm_mid, p_val)
        return jnp.sum(probs * err, axis=-1)

    mid_norm = midpoints * inv_norm_mid
    hist_rms = norm_s * jnp.sqrt(
        jnp.maximum(jnp.sum(probs * (mid_norm * mid_norm), axis=-1), jnp.float32(0.0))
    )

    hist_scale_override: (
        tuple[Array, Array | None, Array | None, Array, Array] | None
    ) = None
    if inner.symmetric and inner.scale_dtype == "float8_e8m0fnu":
        best_min, best_max, hist_scale_override = _solve_e8m0_mse(
            raw_amax_all, enc, eff_eps, e8m0_rounding, _eval_hist_e8m0_loss
        )
    elif inner.symmetric:
        raw_amax = raw_amax_all
        init_state = (_eval_hist_loss(-raw_amax, raw_amax), -raw_amax, raw_amax)
        abs_lo, abs_hi, abs_p = _folded_abs_intervals(b_lo, b_hi, probs)
        m_log = num_candidates // 2
        m_cdf = num_candidates - m_log
        med_abs = _bisect_survival_quantiles(
            jnp.asarray([0.5], dtype=jnp.float32),
            abs_lo,
            abs_hi,
            abs_p,
            domain_lo=jnp.zeros_like(raw_amax),
            domain_hi=raw_amax,
        )[0]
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
        cdf_tails = (
            100.0 - jnp.linspace(90.0, 100.0, m_cdf, dtype=jnp.float32)
        ) / 100.0
        cdf_cands = _bisect_survival_quantiles(
            cdf_tails,
            abs_lo,
            abs_hi,
            abs_p,
            domain_lo=jnp.zeros_like(raw_amax),
            domain_hi=raw_amax,
        )
        cands = jnp.concatenate([log_cands, cdf_cands], axis=0)
        _, best_min, best_max = _scan_best_candidates(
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
            up_tails = (
                100.0 - jnp.linspace(90.0, 100.0, k_cdf, dtype=jnp.float32)
            ) / 100.0
            up_qs = jnp.maximum(
                _bisect_survival_quantiles(
                    up_tails,
                    b_lo,
                    b_hi,
                    probs,
                    domain_lo=raw_min,
                    domain_hi=raw_max,
                ),
                jnp.float32(0.0),
            )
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
            dn_tails = jnp.float32(1.0) - up_tails
            dn_qs = jnp.minimum(
                _bisect_survival_quantiles(
                    dn_tails,
                    b_lo,
                    b_hi,
                    probs,
                    domain_lo=raw_min,
                    domain_hi=raw_max,
                ),
                jnp.float32(0.0),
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
        state = _scan_best_candidates(b_min_rep, c_max_p1, _eval_hist_loss, state)
        b_max_rep = jnp.broadcast_to(state[2], c_min_p1.shape)
        state = _scan_best_candidates(c_min_p1, b_max_rep, _eval_hist_loss, state)

        # Pass 2: local refinement around Pass-1 optima enforcing r_min <= 0 <= r_max.
        c_max_p2 = _lin_grid(
            jnp.float32(0.5) * state[2],
            jnp.minimum(jnp.float32(2.0) * state[2], init_max),
            k_step,
            zero_mask=z_max,
        )
        state = _scan_best_candidates(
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
        _, best_min, best_max = _scan_best_candidates(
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
    norm_s = jnp.where(raw_amax > jnp.float32(0.0), raw_amax, jnp.float32(1.0))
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

    def _eval_array_e8m0_loss(s_c: Array) -> Array:
        x_hat = _quantize_dequantize_nearest_f32(
            x_view, enc, s_c, None, None, s_c, s_view_shape
        )
        err = _lp_error(jnp.abs(x_view - x_hat) * inv_norm_view, p_val)
        if inner_view.view_reduce_axes:
            return jnp.sum(
                err, axis=inner_view.view_reduce_axes, keepdims=True
            ).reshape(scale_shape)
        return err.reshape(scale_shape)

    def _eval_array_loss(c_min: Array, c_max: Array) -> Array:
        s_c, zp_c, gs_c, _, _ = numerics.scales_from_range(
            c_min,
            c_max,
            enc,
            eps=eff_eps,
            global_amax=fixed_global_amax,
        )
        s_v = s_c.astype(jnp.float32).reshape(s_view_shape)
        zp_v = None if zp_c is None else zp_c.astype(jnp.float32).reshape(s_view_shape)
        gs_v = (
            None
            if (gs_c is None or gs_view_shape is None)
            else gs_c.astype(jnp.float32).reshape(gs_view_shape)
        )
        x_hat = _quantize_dequantize_nearest_f32(
            x_view, enc, s_v, zp_v, gs_v, None, None
        )
        err = _lp_error(jnp.abs(x_view - x_hat) * inv_norm_view, p_val)
        if inner_view.view_reduce_axes:
            return jnp.sum(
                err, axis=inner_view.view_reduce_axes, keepdims=True
            ).reshape(scale_shape)
        return err.reshape(scale_shape)

    array_scale_override: (
        tuple[Array, Array | None, Array | None, Array, Array] | None
    ) = None
    if inner.symmetric and inner.scale_dtype == "float8_e8m0fnu":
        best_min, best_max, array_scale_override = _solve_e8m0_mse(
            raw_amax, enc, eff_eps, e8m0_rounding, _eval_array_e8m0_loss
        )
    elif inner.symmetric:
        init_state = (_eval_array_loss(-raw_amax, raw_amax), -raw_amax, raw_amax)
        m_coarse = num_candidates // 2
        m_fine = num_candidates - m_coarse
        zero_m = raw_amax == jnp.float32(0.0)
        eff_shrink = jnp.where(
            raw_amax > jnp.float32(10.0) * rms,
            jnp.minimum(jnp.float32(shrink_f), jnp.float32(1e-3)),
            jnp.float32(shrink_f),
        )
        safe_hi = jnp.maximum(raw_amax, jnp.float32(eff_eps))
        safe_lo = jnp.clip(eff_shrink * raw_amax, jnp.float32(eff_eps), safe_hi)
        coarse_cands = _log_grid(safe_lo, safe_hi, m_coarse, zero_mask=zero_m)
        state_c = _scan_best_candidates(
            -coarse_cands, coarse_cands, _eval_array_loss, init_state
        )
        t_coarse = state_c[2]
        fine_lo = jnp.clip(jnp.float32(0.5) * t_coarse, jnp.float32(eff_eps), safe_hi)
        fine_hi = jnp.clip(jnp.float32(2.0) * t_coarse, fine_lo, safe_hi)
        fine_cands = _lin_grid(fine_lo, fine_hi, m_fine, zero_mask=zero_m)
        _, best_min, best_max = _scan_best_candidates(
            -fine_cands, fine_cands, _eval_array_loss, state_c
        )
    else:
        init_min = jnp.minimum(raw_min, jnp.float32(0.0))
        init_max = jnp.maximum(raw_max, jnp.float32(0.0))
        state = (_eval_array_loss(init_min, init_max), init_min, init_max)
        k_step = max(1, num_candidates // 4)
        z_max = init_max == jnp.float32(0.0)
        z_min = init_min == jnp.float32(0.0)
        eff_shrink_hi = jnp.where(
            init_max > jnp.float32(10.0) * rms,
            jnp.minimum(jnp.float32(shrink_f), jnp.float32(1e-3)),
            jnp.float32(shrink_f),
        )
        eff_shrink_lo = jnp.where(
            (-init_min) > jnp.float32(10.0) * rms,
            jnp.minimum(jnp.float32(shrink_f), jnp.float32(1e-3)),
            jnp.float32(shrink_f),
        )
        hi_safe = jnp.maximum(init_max, jnp.float32(eff_eps))
        lo_safe = jnp.maximum(-init_min, jnp.float32(eff_eps))

        c_max_p1 = _log_grid(
            jnp.clip(eff_shrink_hi * init_max, jnp.float32(eff_eps), hi_safe),
            hi_safe,
            k_step,
            zero_mask=z_max,
        )
        state = _scan_best_candidates(
            jnp.broadcast_to(state[1], c_max_p1.shape),
            c_max_p1,
            _eval_array_loss,
            state,
        )
        c_min_p1 = -_log_grid(
            jnp.clip(eff_shrink_lo * (-init_min), jnp.float32(eff_eps), lo_safe),
            lo_safe,
            k_step,
            zero_mask=z_min,
        )
        state = _scan_best_candidates(
            c_min_p1,
            jnp.broadcast_to(state[2], c_min_p1.shape),
            _eval_array_loss,
            state,
        )

        c_max_p2 = _lin_grid(
            jnp.float32(0.5) * state[2],
            jnp.minimum(jnp.float32(2.0) * state[2], init_max),
            k_step,
            zero_mask=z_max,
        )
        state = _scan_best_candidates(
            jnp.broadcast_to(state[1], c_max_p2.shape),
            c_max_p2,
            _eval_array_loss,
            state,
        )
        c_min_p2 = -_lin_grid(
            jnp.float32(0.5) * (-state[1]),
            jnp.minimum(jnp.float32(2.0) * (-state[1]), -init_min),
            k_step,
            zero_mask=z_min,
        )
        _, best_min, best_max = _scan_best_candidates(
            c_min_p2,
            jnp.broadcast_to(state[2], c_min_p2.shape),
            _eval_array_loss,
            state,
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
