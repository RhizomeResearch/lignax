"""Unit tests for single-pass calibration histograms, range solvers, and scale bridges."""

from __future__ import annotations

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
import pytest
from tests.conftest import assert_aux_data_allowed

from lignax import (
    Block,
    Channel,
    Encoding,
    LearnedQuantizer,
    QArray,
    QSpec,
    ScaleLevel,
    StaticQuantizer,
    Tensor,
    absmax,
    export_ops,
    fixed,
    formats,
    learned,
    per_channel_linear,
    presets,
    quantization_snr,
)
from lignax import (
    minmax as spec_minmax,
)
from lignax.calibrate import (
    CalibratedParams,
    Histogram,
    RangeDiagnostics,
    estimate_scales,
    minmax,
    mse,
    percentile,
)


@dataclass(frozen=True)
class _HalfScaleEstimator:
    factor: float = 0.5

    def estimate(
        self, x_f32: jax.Array, encoding: Encoding, eps: float
    ) -> tuple[jax.Array, None, None]:
        del encoding, eps
        amax = jnp.max(jnp.abs(x_f32), keepdims=True)
        return amax * jnp.float32(self.factor), None, None


class TestHistogramMonoid:
    def test_masked_zero_outlier_and_nonfinite_counts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Exercise multiple counter chunks and a partial final chunk without allocating billions of values.
        monkeypatch.setattr("lignax.calibrate._COUNTER_CHUNK_SIZE", 37)
        x_sparse = jnp.zeros((4, 32), dtype=jnp.float32)
        x_sparse = (
            x_sparse.at[0, 0]
            .set(1.5)
            .at[0, 1]
            .set(-3.25)
            .at[1, 0]
            .set(2.0**-25)  # underflow (< 2^-20)
            .at[1, 1]
            .set(1.0e6)  # overflow (>= 2^16)
            .at[2, 0]
            .set(jnp.nan)
            .at[2, 1]
            .set(jnp.inf)
        )
        mask = (
            jnp.ones((4, 32), dtype=jnp.bool_).at[3, :].set(False)
        )  # mask out row 3 (32 elements)
        h = Histogram.observe(x_sparse, presets.a8_per_tensor, valid_mask=mask)
        assert h.layout == "log_linear"
        assert h.num_bins == 2305
        assert h.counts_lo.shape == (2305,)
        node_data = jtu.tree_structure(h).node_data()
        assert node_data is not None
        assert_aux_data_allowed(node_data[1])

        counts = h.counts_u64()
        # 3 active rows * 32 = 96 valid mask slots; 2 are non-finite -> 94 finite samples
        assert int(h.sample_count_lo) == 94 and int(h.sample_count_hi) == 0
        assert int(h.nonfinite_count_lo) == 2
        assert int(h.underflow_count_lo) == 1
        assert int(h.overflow_count_lo) == 1
        assert int(counts.sum()) == 94
        assert int(counts[1152]) == 90  # exact-zero center bin
        assert float(h.min_val) == pytest.approx(-3.25)
        assert float(h.max_val) == pytest.approx(1.0e6)

        # Broadcastable token valid_mask (shape (3, 5, 1) broadcasting across hidden dim 8)
        tok_x = jax.random.normal(jax.random.key(0), (3, 5, 8), dtype=jnp.bfloat16)
        tok_mask = jnp.array(
            [
                [True, True, False, False, False],
                [True, True, True, True, False],
                [False, False, False, False, False],
            ]
        )[..., None]
        h_tok = Histogram.observe(tok_x, valid_mask=tok_mask)
        assert int(h_tok.sample_count_lo) == 6 * 8

    def test_device_and_host_merges_match_full_channel_observation(self) -> None:
        rng = jax.random.key(11)
        batches = [
            jax.random.normal(jax.random.fold_in(rng, i), (16, 24), dtype=jnp.float32)
            for i in range(4)
        ]
        full_x = jnp.concatenate(batches, axis=0)
        h_full = Histogram.observe(full_x, presets.w8_per_channel)
        np.testing.assert_array_equal(
            h_full.min_val, np.min(np.asarray(full_x), axis=-1, keepdims=True)
        )
        ch_enc = Encoding(
            formats.get("int8_narrow"), (ScaleLevel(Channel((-2,)), "float32", True),)
        )
        h_ch_full = Histogram.observe(full_x, ch_enc)
        assert h_ch_full.min_val.shape == (1, 24)
        shards = [Histogram.observe(b, ch_enc) for b in batches]

        merged_lr = shards[0]
        for s in shards[1:]:
            merged_lr = Histogram.merge(merged_lr, s)
        merged_rl = shards[-1]
        for s in reversed(shards[:-1]):
            merged_rl = Histogram.merge(merged_rl, s)
        merged_host = Histogram.merge_host([shards[2], shards[0], shards[3], shards[1]])

        np.testing.assert_array_equal(h_ch_full.counts_u64(), merged_lr.counts_u64())
        np.testing.assert_array_equal(h_ch_full.counts_u64(), merged_rl.counts_u64())
        np.testing.assert_array_equal(h_ch_full.counts_u64(), merged_host.counts_u64())
        np.testing.assert_array_equal(
            np.asarray(h_ch_full.min_val), np.asarray(merged_host.min_val)
        )
        np.testing.assert_array_equal(
            np.asarray(h_ch_full.max_val), np.asarray(merged_host.max_val)
        )

        # Tensor(reduce_axes=(-2,)) also defaults keepdims=True when encoding_or_spec is passed
        t_red_enc = Encoding(
            formats.get("int8"), (ScaleLevel(Tensor((-2,)), "float32", True),)
        )
        h_t_red = Histogram.observe(batches[0], t_red_enc)
        assert h_t_red.min_val.shape == (1, 24)

    def test_device_and_host_merges_propagate_carry_to_high_word(self) -> None:
        template = Histogram.observe(jnp.array([1.0]))
        idx = int(np.argmax(template.counts_u64()))

        def repeated(n: int) -> Histogram:
            return replace(
                template,
                counts_lo=template.counts_lo.at[idx].set(jnp.uint32(n)),
                sample_count_lo=jnp.uint32(n),
            )

        a, b = repeated(0xFFFFFFF0), repeated(100)
        expected = 0xFFFFFFF0 + 100
        for merged in (jax.jit(Histogram.merge)(a, b), Histogram.merge_host([a, b])):
            assert int(merged.counts_u64()[idx]) == expected
            assert int(merged.sample_count_hi) == 1
            assert int(merged.sample_count_lo) == expected - (1 << 32)
        assert int(a.counts_u64()[idx]) == 0xFFFFFFF0

    def test_linear_merge_adopts_bounds_and_detects_conflicts(self) -> None:
        h_empty_lin = Histogram.observe(
            jnp.zeros((0, 8), dtype=jnp.float32),
            layout="linear",
            linear_bounds=(0.0, 1.0),
            num_bins=64,
        )
        h_data_lin = Histogram.observe(
            jnp.linspace(-2.0, 4.0, 32, dtype=jnp.float32).reshape(4, 8),
            layout="linear",
            linear_bounds=(-3.0, 5.0),
            num_bins=64,
        )
        # Empty histogram adopts non-empty linear_bounds without flagging bounds_mismatch
        h_adopted = Histogram.merge(h_empty_lin, h_data_lin)
        assert not bool(h_adopted.bounds_mismatch)
        assert float(h_adopted.linear_lo) == -3.0 and float(h_adopted.linear_hi) == 5.0
        h_adopted_host = Histogram.merge_host([h_empty_lin, h_data_lin])
        assert float(h_adopted_host.linear_lo) == -3.0

        # Non-empty linear histograms with differing bounds set bounds_mismatch=True on device and fail on host
        h_other_lin = Histogram.observe(
            jnp.ones((2, 8), dtype=jnp.float32),
            layout="linear",
            linear_bounds=(-1.0, 1.0),
            num_bins=64,
        )
        h_bad_merge = Histogram.merge(h_data_lin, h_other_lin)
        assert bool(h_bad_merge.bounds_mismatch)
        with pytest.raises(ValueError, match="differing linear_lo or linear_hi"):
            Histogram.merge_host([h_data_lin, h_other_lin])
        with pytest.raises(ValueError, match="bounds_mismatch=True"):
            minmax(h_bad_merge, presets.a8_per_tensor)

        invalid = jax.jit(lambda h: minmax(h, presets.a8_per_tensor))(h_bad_merge)
        assert not bool(invalid.diagnostics.valid)

        # Traced linear_bounds work inside jax.jit
        h_traced_lin = jax.jit(
            lambda v, lo, hi: Histogram.observe(
                v, layout="linear", linear_bounds=(lo, hi), num_bins=32
            )
        )(jnp.ones((2, 4), dtype=jnp.float32), jnp.float32(-2.0), jnp.float32(2.0))
        assert not bool(h_traced_lin.bounds_mismatch)

    def test_rejects_unsupported_granularity_and_missing_bounds(self) -> None:
        with pytest.raises(ValueError, match="Block or Block2D"):
            Histogram.observe(jnp.ones((2, 32), dtype=jnp.float32), presets.mxfp4)
        with pytest.raises(ValueError, match="Block or Block2D"):
            Histogram.observe(jnp.ones((16, 16), dtype=jnp.float32), presets.nvfp4_2d)
        with pytest.raises(ValueError, match="max_channels"):
            Histogram.observe(
                jnp.ones((4, 16), dtype=jnp.float32),
                reduce_axes=(0,),
                max_channels=8,
            )
        with pytest.raises(ValueError, match="linear_bounds"):
            Histogram.observe(jnp.ones((2, 4), dtype=jnp.float32), layout="linear")


class TestCalibrationSolversAndBridges:
    def test_estimation_accepts_learned_fixed_and_custom_ranges(self) -> None:
        w = jax.random.normal(jax.random.key(3), (8, 16), dtype=jnp.float32) * 2.5

        cal_w4 = estimate_scales(w, presets.w4_per_channel)
        for node in (cal_w4, cal_w4.diagnostics):
            nd = jtu.tree_structure(node).node_data()
            assert nd is not None
            assert_aux_data_allowed(nd[1])
        assert isinstance(cal_w4, CalibratedParams)
        assert isinstance(cal_w4.diagnostics, RangeDiagnostics)
        assert cal_w4.scale.shape == (8, 1)

        cal_fixed = estimate_scales(w, QSpec(presets.w4_per_channel.encoding, fixed))
        np.testing.assert_allclose(
            np.asarray(cal_w4.scale), np.asarray(cal_fixed.scale)
        )

        custom_spec = QSpec(
            Encoding(formats.get("int8"), (ScaleLevel(Tensor(), "float32", True),)),
            _HalfScaleEstimator(0.25),
        )
        cal_custom = estimate_scales(
            jnp.array([[-4.0, 2.0]], dtype=jnp.float32), custom_spec
        )
        assert float(cal_custom.scale.squeeze()) == pytest.approx(1.0)

    def test_minmax_matches_full_range_and_marks_zero_slices(self) -> None:
        w = jnp.arange(-32, 32, dtype=jnp.float32).reshape(8, 8)
        h_sym = Histogram.observe(w, presets.a8_per_tensor)
        mm_arr = minmax(w, presets.a8_per_tensor)
        mm_hist = minmax(h_sym, presets.a8_per_tensor)
        np.testing.assert_allclose(
            np.asarray(mm_arr.scale).squeeze(),
            np.asarray(mm_hist.scale).squeeze(),
            rtol=1e-6,
        )

        # Zero-span degenerate fallback diagnostics
        mm_zero = minmax(jnp.zeros((4, 8), dtype=jnp.float32), presets.w8_per_channel)
        assert bool(jnp.all(mm_zero.diagnostics.degenerate_fallback))

    def test_folded_and_signed_quantiles_use_partial_bins(self) -> None:
        # The three bins have 10% on [-6,-2], 75% on [-2,2], 15% on [2,10]
        # after extending the overflowing upper bin to the observed maximum.
        hist = Histogram.observe(
            jnp.array([-6.0] * 2 + [-1.0] * 15 + [10.0] * 3),
            layout="linear",
            linear_bounds=(-6.0, 6.0),
            num_bins=3,
        )
        for pct, expected in ((56.25, 1.5), (88.125, 5.0)):
            params = percentile(hist, presets.a8_per_tensor, percentile=pct)
            np.testing.assert_allclose(
                [params.r_min, params.r_max], [-expected, expected], rtol=2e-6
            )
            assert float(params.diagnostics.clipping_fraction) == pytest.approx(
                1.0 - pct / 100
            )

        enc = Encoding(formats.get("uint8"), (ScaleLevel(Tensor(), "float32", False),))
        signed = percentile(hist, enc, percentile=90.0)
        np.testing.assert_allclose(
            [signed.r_min, signed.r_max], [-4.0, 10.0 - 8.0 / 3.0], rtol=2e-6
        )

    def test_linear_quantiles_span_extreme_ranges_and_preserve_zero_edges(self) -> None:
        samples = jnp.array(
            [[-1e-15, 1e-15], [-(2.0**127), 2.0**127]], dtype=jnp.float32
        )
        bounds = jnp.array([[2.0], [2.0**127]], dtype=jnp.float32)
        hist = Histogram.observe(
            samples,
            presets.w8_per_channel,
            layout="linear",
            linear_bounds=(-bounds, bounds),
            num_bins=2,
        )
        np.testing.assert_array_equal(hist.counts_u64(), np.ones((2, 1, 2)))
        params = percentile(hist, presets.w8_per_channel, percentile=75.0)
        np.testing.assert_allclose(
            params.r_max, 0.75 * np.asarray(samples)[:, 1:], rtol=2e-6
        )
        np.testing.assert_allclose(
            params.diagnostics.clipping_fraction, 0.25, rtol=2e-6
        )

    def test_percentiles_preserve_point_masses_and_span_opposite_extremes(self) -> None:
        peak = 2.0**127
        samples = jnp.array([[-7, -7], [7, 7], [-peak, peak]], dtype=jnp.bfloat16)
        enc = Encoding(
            formats.get("uint8"), (ScaleLevel(Channel((-1,)), "float32", False),)
        )
        hist = Histogram.observe(
            samples, enc, layout="linear", linear_bounds=(-peak, peak), num_bins=2
        )
        # The 24% tails interpolate between identical values in the first
        # two channels. The third spans a width larger than float32.max.
        for source in (samples, hist):
            params = percentile(source, enc, percentile=52.0)
            np.testing.assert_array_equal(params.r_min[:2], [[-7], [0]])
            np.testing.assert_array_equal(params.r_max[:2], [[0], [7]])
            np.testing.assert_array_equal(params.diagnostics.clipping_fraction[:2], 0)
            np.testing.assert_allclose(params.r_min[2], -0.52 * peak, rtol=2e-6)
            np.testing.assert_allclose(params.r_max[2], 0.52 * peak, rtol=2e-6)

    def test_percentile_stays_in_an_interval_one_ulp_wide(self) -> None:
        lo = np.float32(7)
        hi = np.nextafter(lo, np.float32(8))
        # The 90th percentile rounds to hi. Rounding the two weighted
        # endpoints separately can instead report half the channel clipped.
        with jax.disable_jit():
            params = percentile(
                jnp.array([[lo, hi]]), presets.w8_per_channel, percentile=90
            )
        np.testing.assert_array_equal(params.r_max, [[hi]])
        np.testing.assert_array_equal(params.diagnostics.clipping_fraction, 0)

    @pytest.mark.parametrize("pct", [99.99, 95.0])
    def test_array_percentiles_interpolate_from_both_tails(self, pct: float) -> None:
        x = np.random.default_rng(42).standard_normal((3, 4096), dtype=np.float32)
        x[:, :2] = [-100, 50]
        enc = Encoding(
            formats.get("uint8"), (ScaleLevel(Channel((-1,)), "float32", False),)
        )
        signed = jax.jit(lambda a: percentile(a, enc, percentile=pct))(jnp.asarray(x))
        symmetric = jax.jit(
            lambda a: percentile(a, presets.w8_per_channel, percentile=pct)
        )(jnp.asarray(x))
        alpha = (100 - pct) / 2
        lo, hi = np.percentile(
            x.astype(float), [alpha, 100 - alpha], axis=1, keepdims=True
        )
        np.testing.assert_allclose(signed.r_min, lo, rtol=2e-6)
        np.testing.assert_allclose(signed.r_max, hi, rtol=2e-6)
        np.testing.assert_allclose(
            symmetric.r_max,
            np.percentile(np.abs(x.astype(float)), pct, axis=1, keepdims=True),
            rtol=2e-6,
        )

    def test_compiled_invalid_inputs_cannot_be_frozen(self) -> None:
        samples = jnp.array([[0.0, 1.0], [1.0, jnp.inf], [jnp.nan, -jnp.inf]])
        params = jax.jit(lambda x: minmax(x, presets.w8_per_channel))(samples)
        diagnostics = params.diagnostics
        np.testing.assert_array_equal(diagnostics.valid, [[True], [False], [False]])
        np.testing.assert_array_equal(diagnostics.nonfinite_count_lo, [[0], [1], [2]])
        np.testing.assert_array_equal(diagnostics.sample_count_lo, [[2], [1], [0]])
        with pytest.raises(ValueError, match="Invalid calibration input"):
            params.to_static_quantizer(presets.w8_per_channel)

    def test_rejects_empty_nonfinite_and_invalid_percentiles(self) -> None:
        for bad_p in (50.0, 100.1, True, float("nan")):
            with pytest.raises(ValueError, match="percentile"):
                percentile(jnp.ones(2), presets.a8_per_tensor, percentile=bad_p)  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="empty array"):
            minmax(jnp.zeros((0, 4), dtype=jnp.float32), presets.a8_per_tensor)
        with pytest.raises(ValueError, match="non-finite"):
            minmax(jnp.array([1.0, jnp.nan], dtype=jnp.float32), presets.a8_per_tensor)

    @pytest.mark.parametrize("rounding", ["nearest", "floor"])
    def test_mse_optimizes_the_requested_grid_at_extreme_scales(
        self, rounding: str
    ) -> None:
        # A three-point logarithmic sweep followed by three linear points.
        values = np.array([7.0, 0.9, 1.9, 2.9, 3.8, 4.9])
        round_fn = np.rint if rounding == "nearest" else np.floor

        def loss(bound: float) -> float:
            step = bound / 7
            decoded = np.clip(round_fn(values / step), -7, 7) * step
            return float(np.sum((values - decoded) ** 2))

        coarse = min(np.geomspace(1.75, 7.0, 3), key=loss)
        best = min(np.linspace(0.5 * coarse, min(2.0 * coarse, 7.0), 3), key=loss)
        factors = np.array([1.0, 2.0**124])
        x = jnp.asarray(factors[:, None] * values, dtype=jnp.float32)
        spec = QSpec(presets.w4_per_channel.encoding, absmax, rounding=rounding)
        params = mse(x, spec, num_candidates=6, min_shrink=0.25)
        np.testing.assert_allclose(
            np.asarray(params.scale)[:, 0] / factors, best / 7, rtol=2e-6
        )

    def test_mse_limits_the_effect_of_a_rare_outlier_on_bulk_sqnr(self) -> None:
        # A rare spike should not set the range for a whole activation tensor.
        key = jax.random.key(99)
        bulk = jax.random.normal(key, (512, 512), dtype=jnp.float32)
        heavy_arr = bulk.at[0, 0].set(500.0).astype(jnp.bfloat16)

        # Only the first of twenty batches contains the spike.
        h_heavy = Histogram.observe(
            heavy_arr, presets.a8_per_tensor, layout="log_linear"
        )
        for i in range(1, 20):
            b_i = jax.random.normal(
                jax.random.fold_in(key, i), (512, 512), dtype=jnp.bfloat16
            )
            h_heavy = Histogram.merge(
                h_heavy,
                Histogram.observe(b_i, presets.a8_per_tensor, layout="log_linear"),
            )

        cal_mm = minmax(h_heavy, presets.a8_per_tensor)
        cal_mse_hist = jax.jit(lambda h: mse(h, presets.a8_per_tensor))(h_heavy)
        cal_mse_arr = jax.jit(lambda v: mse(v, presets.a8_per_tensor, p_norm=1.0))(
            heavy_arr
        )

        # Clipping range shrinks far below 500.0 to preserve bulk resolution
        assert float(cal_mse_hist.r_max) < 25.0
        assert float(cal_mse_arr.r_max.squeeze()) < 20.0

        # Evaluate bulk reconstruction SQNR
        q_mm = cal_mm.quantize(bulk, presets.a8_per_tensor)
        q_mse = cal_mse_hist.quantize(bulk, presets.a8_per_tensor)
        snr_mm = float(quantization_snr({"x": bulk}, {"x": q_mm})["x"]["sqnr_db"])
        snr_mse = float(quantization_snr({"x": bulk}, {"x": q_mse})["x"]["sqnr_db"])
        assert snr_mse > snr_mm + 20.0

        c_l1_h = mse(h_heavy, presets.a8_per_tensor, p_norm=1.0, num_candidates=32)
        assert bool(jnp.all(jnp.isfinite(c_l1_h.scale)))
        assert float(c_l1_h.r_max) < 20.0

        # Asymmetric Histogram 2-pass MSE
        enc_u4_t = Encoding(
            formats.get("uint4"), (ScaleLevel(Tensor(), "float32", False),)
        )
        h_u4 = Histogram.observe(
            jnp.concatenate([bulk.ravel() + 2.0, jnp.array([200.0])])
        )
        c_u4_mse = mse(h_u4, enc_u4_t, num_candidates=40)
        assert float(c_u4_mse.r_max) < 40.0
        assert (
            c_u4_mse.zero_point is not None and c_u4_mse.zero_point.dtype == jnp.uint4
        )

    def test_mse_does_not_increase_reconstruction_error_on_each_grid(self) -> None:
        w_blk = jax.random.normal(jax.random.key(21), (16, 64), dtype=jnp.float32)
        w_blk = w_blk.at[:, 0].set(30.0)  # outlier per row/block

        for spec in (
            presets.w4_per_channel,
            presets.nf4,
            presets.mxfp4,
            presets.nvfp4,
            presets.nvfp4_2d,
            QSpec(
                Encoding(
                    formats.get("fp8_e4m3fn"),
                    (ScaleLevel(per_channel_linear(), "float32", True),),
                ),
                absmax,
            ),
            QSpec(
                Encoding(
                    formats.get("fp4_e2m1fn"),
                    (ScaleLevel(Block(-1, 16), "float8_e4m3fn", True),),
                ),
                absmax,
            ),
            QSpec(
                Encoding(
                    formats.get("uint4"),
                    (ScaleLevel(per_channel_linear(), "float32", False),),
                ),
                spec_minmax,
            ),
        ):
            c_mm = minmax(w_blk, spec)
            c_mse = mse(w_blk, spec, num_candidates=40)
            q_base = c_mm.quantize(w_blk, spec)
            q_opt = c_mse.quantize(w_blk, spec)
            err_base = float(jnp.mean((w_blk - q_base.dequantize(jnp.float32)) ** 2))
            err_opt = float(jnp.mean((w_blk - q_opt.dequantize(jnp.float32)) ** 2))
            assert err_opt <= err_base + 1e-6

        lp = mse(w_blk, presets.w4_per_channel, p_norm=2.5, num_candidates=32)
        new_err = jnp.abs(
            w_blk - lp.quantize(w_blk, presets.w4_per_channel).dequantize()
        )
        base = minmax(w_blk, presets.w4_per_channel).quantize(
            w_blk, presets.w4_per_channel
        )
        assert jnp.sum(new_err**2.5) <= jnp.sum(
            jnp.abs(w_blk - base.dequantize()) ** 2.5
        )

    def test_calibrated_parameters_bridge_to_activation_and_weight_quantizers(
        self,
    ) -> None:
        w_blk = jnp.linspace(-2.0, 3.0, 16 * 64, dtype=jnp.float32).reshape(16, 64)
        h = Histogram.observe(w_blk)
        cal = mse(h, presets.a8_per_tensor)
        sq_act = cal.to_static_quantizer(presets.a8_per_tensor)
        assert isinstance(sq_act, StaticQuantizer)
        assert sq_act.scale.shape == ()
        assert sq_act.spec.range == fixed
        with export_ops.lowering_context(mode="qdq"):
            y_qdq = sq_act(jnp.ones((2, 4), dtype=jnp.float32))
            assert y_qdq.shape == (2, 4)

        lq_act = cal.to_learned_quantizer(presets.a8_learned_per_tensor)
        assert isinstance(lq_act, LearnedQuantizer)
        assert lq_act.base_scale.shape == ()
        np.testing.assert_allclose(lq_act.base_scale, sq_act.scale, rtol=2e-6)

        cal_ch = mse(w_blk, presets.w4_per_channel, num_candidates=20)
        sq_ch = cal_ch.to_static_quantizer(
            presets.w4_per_channel, target_shape=(16, 64)
        )
        assert sq_ch.scale.shape == (16, 1)
        qa_ch = cal_ch.quantize(w_blk, presets.w4_per_channel, compute_dtype="bfloat16")
        assert isinstance(qa_ch, QArray)
        assert qa_ch.compute_dtype == "bfloat16"

        # Rejections: stochastic rounding in mse & quantize, encoding mismatch in bridges
        stoch_spec = QSpec(
            presets.a8_per_tensor.encoding, absmax, rounding="stochastic"
        )
        with pytest.raises(ValueError, match="stochastic"):
            mse(h, stoch_spec)
        with pytest.raises(ValueError, match="stochastic"):
            cal.quantize(w_blk, stoch_spec)
        with pytest.raises(ValueError, match="does not match calibrated encoding"):
            cal.to_static_quantizer(presets.w4_per_channel)
        with pytest.raises(ValueError, match="does not match calibrated encoding"):
            cal.to_learned_quantizer(QSpec(presets.w4_per_channel.encoding, learned()))
        with pytest.raises(ValueError, match="does not match calibrated encoding"):
            cal.quantize(w_blk, presets.w4_per_channel)

    def test_pytree_roundtrip_preserves_optional_scales_and_layout(self) -> None:
        x = jnp.array(
            [[-1.0, 0.0, 2.0, 4.0], [0.5, -0.5, 1.0, -2.0]], dtype=jnp.float32
        )

        # PyTree roundtrip + __repr__ across Histogram (both layouts), RangeDiagnostics, CalibratedParams
        h_log = Histogram.observe(x, mantissa_bits=0, exp_min=-4, exp_max=4)
        h_lin = Histogram.observe(
            x, layout="linear", linear_bounds=(0.0, 0.0), num_bins=8
        )
        assert "Histogram(" in repr(h_log) and "Histogram(" in repr(h_lin)
        for node in (h_log, h_lin):
            leaves, td = jtu.tree_flatten(node)
            rebuilt = jtu.tree_unflatten(td, leaves)
            np.testing.assert_array_equal(node.counts_u64(), rebuilt.counts_u64())
            assert all(
                isinstance(path[0], jtu.GetAttrKey)
                for path, _ in jtu.tree_leaves_with_path(node)
            )

        # Asymmetric + two-level CalibratedParams PyTree roundtrip, __repr__, and Encoding-direct quantize
        enc_asym = Encoding(
            formats.get("uint8"), (ScaleLevel(per_channel_linear(), "float32", False),)
        )
        cal_asym = percentile(x, enc_asym, percentile=100.0)
        cal_nv = minmax(jnp.ones((2, 16), dtype=jnp.float32), presets.nvfp4.encoding)
        for cp in (cal_asym, cal_nv):
            assert "CalibratedParams(" in repr(cp)
            assert "RangeDiagnostics(" in repr(cp.diagnostics)
            leaves, td = jtu.tree_flatten(cp)
            cp2 = jtu.tree_unflatten(td, leaves)
            for leaf, rebuilt_leaf in zip(leaves, jtu.tree_leaves(cp2), strict=True):
                np.testing.assert_array_equal(leaf, rebuilt_leaf)
        q_enc = cal_asym.quantize(x, enc_asym)
        assert q_enc.logical_shape == (2, 4)
        sq_asym = cal_asym.to_static_quantizer(
            QSpec(enc_asym, spec_minmax), target_shape=(2, 4)
        )
        assert sq_asym.zero_point is not None and sq_asym.zero_point.shape == (2, 1)
        sq_nv = cal_nv.to_static_quantizer(presets.nvfp4, target_shape=(2, 16))
        assert sq_nv.global_scale is not None

        with pytest.raises(ValueError, match="Learned"):
            cal_asym.to_learned_quantizer(QSpec(enc_asym, spec_minmax))
        with pytest.raises(ValueError, match="must not be None"):
            replace(cal_asym, scale=None).to_static_quantizer(
                QSpec(enc_asym, spec_minmax)
            )

        for raw_spec in (
            presets.a8_per_tensor,
            presets.a8_learned_per_tensor,
            QSpec(enc_asym, spec_minmax),
        ):
            cal_norm = minmax(jnp.array([-2.0, 0.0, 3.0], dtype=jnp.float32), raw_spec)
            assert cal_norm.to_static_quantizer(raw_spec).spec.range == fixed

    def test_minimum_search_grid_and_exact_full_percentile(self) -> None:
        x = jnp.array(
            [[-1.0, 0.0, 2.0, 4.0], [0.5, -0.5, 1.0, -2.0]], dtype=jnp.float32
        )
        enc_asym = Encoding(
            formats.get("uint8"), (ScaleLevel(per_channel_linear(), "float32", False),)
        )
        h_asym_t = Histogram.observe(
            x, Encoding(formats.get("uint8"), (ScaleLevel(Tensor(), "float32", False),))
        )
        c_small_h = mse(
            h_asym_t,
            Encoding(formats.get("uint8"), (ScaleLevel(Tensor(), "float32", False),)),
            num_candidates=2,
        )
        c_small_a = mse(x, enc_asym, num_candidates=2)
        assert bool(jnp.all(jnp.isfinite(c_small_h.scale)))
        assert bool(jnp.all(jnp.isfinite(c_small_a.scale)))

        # Symmetric percentile=100.0 on Histogram + E8M0 Histogram MSE
        h_e8 = Histogram.observe(x)
        c_pct100 = percentile(h_e8, presets.a8_per_tensor, percentile=100.0)
        assert float(c_pct100.r_max) == pytest.approx(4.0)
        enc_e8_t = Encoding(
            formats.get("fp8_e4m3fn"), (ScaleLevel(Tensor(), "float8_e8m0fnu", True),)
        )
        c_e8_h = mse(h_e8, enc_e8_t)
        assert c_e8_h.scale.dtype == jnp.float8_e8m0fnu

    def test_rejects_malformed_histogram_and_solver_inputs(self) -> None:
        x = jnp.ones((2, 4), dtype=jnp.float32)
        h_log = Histogram.observe(x)
        h_lin = Histogram.observe(
            x, layout="linear", linear_bounds=(0.0, 1.0), num_bins=8
        )
        with pytest.raises(TypeError, match="Encoding or QSpec"):
            minmax(x, "bad")  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="eps"):
            minmax(x, presets.a8_per_tensor, eps=-1.0)
        with pytest.raises(ValueError, match="layout"):
            Histogram.observe(x, layout="bad")  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="mutually exclusive"):
            Histogram.observe(x, presets.a8_per_tensor, reduce_axes=(0,))
        with pytest.raises(ValueError, match="keepdims"):
            Histogram.observe(x, keepdims=1)  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="max_channels"):
            Histogram.observe(x, max_channels=0)
        with pytest.raises(ValueError, match="reduce_axes"):
            Histogram.observe(x, reduce_axes=[0])  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="Duplicate axis"):
            Histogram.observe(x, reduce_axes=(0, -2))
        with pytest.raises(ValueError, match="out of range"):
            Histogram.observe(x, reduce_axes=(5,))
        with pytest.raises(ValueError, match="linear_bounds is only valid"):
            Histogram.observe(x, linear_bounds=(0.0, 1.0))
        with pytest.raises(ValueError, match="2-tuple"):
            Histogram.observe(x, layout="linear", linear_bounds=(1.0,))  # ty: ignore[invalid-argument-type]
        with pytest.raises(TypeError, match="bool"):
            Histogram.observe(x, layout="linear", linear_bounds=(False, 1.0))  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="lo <= hi"):
            Histogram.observe(x, layout="linear", linear_bounds=(2.0, 1.0))
        with pytest.raises(ValueError, match="num_bins"):
            Histogram.observe(x, layout="linear", linear_bounds=(0.0, 1.0), num_bins=0)
        with pytest.raises(ValueError, match="mantissa_bits"):
            Histogram.observe(x, mantissa_bits=13)
        with pytest.raises(ValueError, match="exp_min"):
            Histogram.observe(x, exp_min=5, exp_max=2)
        with pytest.raises(ValueError, match="log_linear num_bins"):
            Histogram.observe(x, num_bins=99)
        with pytest.raises(TypeError, match="valid_mask"):
            Histogram.observe(x, valid_mask=jnp.ones((2, 4), dtype=jnp.int32))
        with pytest.raises(ValueError, match="broadcast"):
            Histogram.observe(x, valid_mask=jnp.ones((3, 4), dtype=jnp.bool_))
        with pytest.raises(ValueError, match="not broadcastable"):
            Histogram.observe(x, valid_mask=jnp.ones((1, 2, 4), dtype=jnp.bool_))
        with pytest.raises(TypeError, match="Histogram instances"):
            Histogram.merge(h_log, "bad")  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="mismatched static config"):
            Histogram.merge(h_log, h_lin)
        with pytest.raises(ValueError, match="at least one Histogram"):
            Histogram.merge_host([])
        with pytest.raises(TypeError, match="Expected Histogram"):
            Histogram.merge_host(["bad"])  # ty: ignore[list-item]
        with pytest.raises(ValueError, match="mismatched static config"):
            Histogram.merge_host([h_log, h_lin])
        with pytest.raises(ValueError, match="num_candidates"):
            mse(x, presets.a8_per_tensor, num_candidates=1)
        with pytest.raises(ValueError, match="min_shrink"):
            mse(x, presets.a8_per_tensor, min_shrink=1.0)
        with pytest.raises(ValueError, match="p_norm"):
            mse(x, presets.a8_per_tensor, p_norm=0.0)
        with pytest.raises(ValueError, match="nonfinite_count > 0"):
            minmax(
                Histogram.observe(jnp.array([1.0, jnp.nan], dtype=jnp.float32)),
                presets.a8_per_tensor,
            )
        with pytest.raises(ValueError, match="sample_count == 0"):
            minmax(
                Histogram.observe(jnp.zeros((0, 4), dtype=jnp.float32)),
                presets.a8_per_tensor,
            )

    def test_quantile_resolution_and_mse_invariance_over_extreme_scales(self) -> None:
        x_huge_spike = jnp.concatenate(
            [
                jnp.ones((9999,), dtype=jnp.bfloat16),
                jnp.array([1e22], dtype=jnp.bfloat16),
            ]
        )
        h_huge = Histogram.observe(x_huge_spike, layout="log_linear")
        cal_pct_huge = percentile(h_huge, presets.a8_static_per_tensor, percentile=99.0)
        assert 0.9 <= float(cal_pct_huge.diagnostics.clipped_max) <= 1.1

        w4_tensor = Encoding(
            formats.get("int4"), (ScaleLevel(Tensor(), "float32", True),)
        )
        base_f32 = (
            jax.random.normal(jax.random.key(991), (4096,), dtype=jnp.float32)
            .at[0]
            .set(25.0)
        )
        r_base = np.asarray(mse(base_f32, w4_tensor).diagnostics.clipped_max).item()
        r_up = (
            np.asarray(
                mse(base_f32 * jnp.float32(1e22), w4_tensor).diagnostics.clipped_max
            ).item()
            / 1e22
        )
        r_dn = (
            np.asarray(
                mse(
                    base_f32 * jnp.float32(1e-25), w4_tensor, eps=1e-30
                ).diagnostics.clipped_max
            ).item()
            / 1e-25
        )
        assert r_base < 10.0
        assert abs(r_up - r_base) / r_base < 1e-4
        assert abs(r_dn - r_base) / r_base < 1e-4

        scale_pow2 = jnp.float32(2.0**73)  # ~9.44e21 (squares overflow float32)
        h_base = Histogram.observe(base_f32, layout="log_linear", exp_max=96)
        h_up = Histogram.observe(base_f32 * scale_pow2, layout="log_linear", exp_max=96)
        r_hist_base = np.asarray(mse(h_base, w4_tensor).diagnostics.clipped_max).item()
        r_hist_up = np.asarray(
            mse(h_up, w4_tensor).diagnostics.clipped_max
        ).item() / float(scale_pow2)
        assert r_hist_up < 10.0
        assert abs(r_hist_up - r_hist_base) / r_hist_base < 1e-4

    def test_rejects_squeezed_or_misshapen_histogram_fields(self) -> None:
        h_squeezed = Histogram.observe(
            jnp.ones((8, 16), dtype=jnp.float32), reduce_axes=(0,)
        )
        with pytest.raises(ValueError, match="incompatible with Channel"):
            minmax(
                h_squeezed,
                Encoding(
                    formats.get("int8"), (ScaleLevel(Channel((-2,)), "float32", True),)
                ),
            )
        h_bad_counts = replace(h_squeezed, counts_lo=jnp.zeros((10,), dtype=jnp.uint32))
        with pytest.raises(ValueError, match="counts shapes"):
            minmax(h_bad_counts, presets.a8_per_tensor)
        with pytest.raises(ValueError, match="counts shapes"):
            Histogram.merge_host([h_bad_counts])

    def test_e8m0_ceil_threading_and_direct_code_sweep_mse(self) -> None:
        from lignax import numerics
        from lignax.spec import AbsMax

        # 450.0 sits in (448.0, 512.0): floor gives 1.0, ceil gives 2.0
        mxfp8_ceil = replace(presets.mxfp8, range=AbsMax("ceil"))
        x_blk = jnp.concatenate(
            [
                jnp.full((1, 32), 450.0, dtype=jnp.float32),
                jnp.zeros((1, 32), dtype=jnp.float32),
            ],
            axis=0,
        )
        for fn in (
            estimate_scales,
            minmax,
            lambda arr, sp: percentile(arr, sp, percentile=100.0),
        ):
            c_fl = fn(x_blk, presets.mxfp8)
            c_cl = fn(x_blk, mxfp8_ceil)
            assert float(c_fl.scale.astype(jnp.float32)[0, 0]) == 1.0
            assert float(c_cl.scale.astype(jnp.float32)[0, 0]) == 2.0

        # Histogram minmax & percentile thread AbsMax.e8m0_rounding="ceil"
        enc_e8_t = Encoding(
            formats.get("fp8_e4m3fn"), (ScaleLevel(Tensor(), "float8_e8m0fnu", True),)
        )
        spec_e8_fl = QSpec(enc_e8_t, AbsMax("floor"))
        spec_e8_cl = QSpec(enc_e8_t, AbsMax("ceil"))
        h_450 = Histogram.observe(jnp.full((64,), 450.0, dtype=jnp.float32))
        assert float(minmax(h_450, spec_e8_fl).scale.astype(jnp.float32)) == 1.0
        assert float(minmax(h_450, spec_e8_cl).scale.astype(jnp.float32)) == 2.0
        assert (
            float(
                percentile(h_450, spec_e8_fl, percentile=100.0).scale.astype(
                    jnp.float32
                )
            )
            == 1.0
        )
        assert (
            float(
                percentile(h_450, spec_e8_cl, percentile=100.0).scale.astype(
                    jnp.float32
                )
            )
            == 2.0
        )

        # Direct E8M0 code sweep in mse handles power-of-two qmax=1.0 (nf4) under both floor & ceil
        # and preserves degenerate_fallback=True with r_min=r_max=0.0 on all-zero blocks
        enc_nf4_e8 = Encoding(
            formats.get("nf4"), (ScaleLevel(Block(-1, 16), "float8_e8m0fnu", True),)
        )
        spec_nf4_fl = QSpec(enc_nf4_e8, AbsMax("floor"))
        spec_nf4_cl = QSpec(enc_nf4_e8, AbsMax("ceil"))
        x_nf4 = jnp.stack(
            [
                jnp.linspace(-1.2, 1.2, 16, dtype=jnp.float32),
                jnp.zeros((16,), dtype=jnp.float32),
            ],
            axis=0,
        )
        c_mse_fl = mse(x_nf4, spec_nf4_fl)
        c_mse_cl = mse(x_nf4, spec_nf4_cl)
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(c_mse_fl.scale, jnp.uint8)),
            np.asarray(jax.lax.bitcast_convert_type(c_mse_cl.scale, jnp.uint8)),
        )
        # All-zero block keeps sub_e8m0 (1.0), r_min=r_max=0.0, degenerate_fallback=True
        assert float(c_mse_cl.scale.astype(jnp.float32)[1, 0]) == 1.0
        assert float(c_mse_cl.r_min[1, 0]) == 0.0 and float(c_mse_cl.r_max[1, 0]) == 0.0
        assert bool(c_mse_cl.diagnostics.degenerate_fallback[1, 0]) is True
        assert bool(c_mse_cl.diagnostics.degenerate_fallback[0, 0]) is False
        # Non-zero block r_min/r_max match representable_range(enc, best_scale)
        rep_lo, rep_hi = numerics.representable_range(enc_nf4_e8, c_mse_cl.scale)
        assert float(c_mse_cl.r_min[0, 0]) == float(rep_lo[0, 0])
        assert float(c_mse_cl.r_max[0, 0]) == float(rep_hi[0, 0])

        # Histogram E8M0 MSE on all-zero and non-zero histograms
        enc_nf4_t = Encoding(
            formats.get("nf4"), (ScaleLevel(Tensor(), "float8_e8m0fnu", True),)
        )
        h_nz = Histogram.observe(jnp.linspace(-1.2, 1.2, 64, dtype=jnp.float32))
        h_zero = Histogram.observe(jnp.zeros((64,), dtype=jnp.float32))
        c_h_nz = mse(h_nz, QSpec(enc_nf4_t, AbsMax("ceil")))
        c_h_zero = mse(h_zero, QSpec(enc_nf4_t, AbsMax("ceil")))
        assert bool(c_h_nz.diagnostics.degenerate_fallback) is False
        assert bool(c_h_zero.diagnostics.degenerate_fallback) is True
        assert float(c_h_zero.scale.astype(jnp.float32)) == 1.0
        assert float(c_h_zero.r_min) == 0.0 and float(c_h_zero.r_max) == 0.0
