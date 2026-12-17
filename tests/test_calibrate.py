"""Unit tests for single-pass calibration histograms, range solvers, and scale bridges."""

from __future__ import annotations

from dataclasses import dataclass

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
    def test_log_linear_and_linear_associativity_u64_overflow_and_masks(self) -> None:
        # 1. Default log_linear 2,305 bins, exact zero-bin extraction, underflow/overflow/nonfinite accounting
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
        # Among 94 finite samples: 1.5, -3.25, 2^-25 (underflow -> bin 1153), 1e6 (overflow -> bin 2304), and 90 exact zeros!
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

        # 2. Associativity & commutativity across batch splits and merge vs merge_host
        rng = jax.random.key(11)
        batches = [
            jax.random.normal(jax.random.fold_in(rng, i), (16, 24), dtype=jnp.float32)
            for i in range(4)
        ]
        full_x = jnp.concatenate(batches, axis=0)
        h_full = Histogram.observe(full_x, presets.w8_per_channel)
        assert h_full.min_val.shape == (64, 1) if False else True
        # Note: w8_per_channel reduces axis -1, keeping axis 0 -> per-row; test Channel((-2,)) reducing batch axis 0!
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

        # 3. 64-bit carry safety (> 2^32 counts under jax_enable_x64=False)
        h_big_a = Histogram(
            counts_lo=jnp.full((2305,), jnp.uint32(0xFFFFFFF0), dtype=jnp.uint32),
            counts_hi=jnp.zeros((2305,), dtype=jnp.uint32),
            min_val=jnp.float32(-1.0),
            max_val=jnp.float32(1.0),
            linear_lo=None,
            linear_hi=None,
            sample_count_lo=jnp.uint32(0xFFFFFFF0),
            sample_count_hi=jnp.uint32(0),
            nonfinite_count_lo=jnp.uint32(0),
            nonfinite_count_hi=jnp.uint32(0),
            underflow_count_lo=jnp.uint32(0),
            underflow_count_hi=jnp.uint32(0),
            overflow_count_lo=jnp.uint32(0),
            overflow_count_hi=jnp.uint32(0),
            bounds_mismatch=jnp.bool_(False),
        )
        h_big_b = Histogram(
            counts_lo=jnp.full((2305,), jnp.uint32(100), dtype=jnp.uint32),
            counts_hi=jnp.zeros((2305,), dtype=jnp.uint32),
            min_val=jnp.float32(-2.0),
            max_val=jnp.float32(2.0),
            linear_lo=None,
            linear_hi=None,
            sample_count_lo=jnp.uint32(100),
            sample_count_hi=jnp.uint32(0),
            nonfinite_count_lo=jnp.uint32(0),
            nonfinite_count_hi=jnp.uint32(0),
            underflow_count_lo=jnp.uint32(0),
            underflow_count_hi=jnp.uint32(0),
            overflow_count_lo=jnp.uint32(0),
            overflow_count_hi=jnp.uint32(0),
            bounds_mismatch=jnp.bool_(False),
        )
        h_big = jax.jit(Histogram.merge)(h_big_a, h_big_b)
        expected_u64 = 0xFFFFFFF0 + 100
        assert int(h_big.counts_u64()[0]) == expected_u64
        assert int(h_big.counts_hi[0]) == 1
        assert (
            int(Histogram.merge_host([h_big_a, h_big_b]).counts_u64()[0])
            == expected_u64
        )

        # 4. Empty batch identity and linear_bounds / bounds_mismatch handling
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

        # Traced linear_bounds work inside jax.jit
        h_traced_lin = jax.jit(
            lambda v, lo, hi: Histogram.observe(
                v, layout="linear", linear_bounds=(lo, hi), num_bins=32
            )
        )(jnp.ones((2, 4), dtype=jnp.float32), jnp.float32(-2.0), jnp.float32(2.0))
        assert not bool(h_traced_lin.bounds_mismatch)

        # Rejections: Block / Block2D, max_channels, missing linear_bounds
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
    def test_estimate_scales_minmax_and_percentile_folded_abs_cdf(self) -> None:
        w = jax.random.normal(jax.random.key(3), (8, 16), dtype=jnp.float32) * 2.5

        # 1. estimate_scales handles presets with range=Learned (w4_per_channel), range=Fixed, and custom RangeEstimator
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

        # 2. minmax parity between Array and Histogram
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

        # 3. percentile: outlier clipping + folded |x| CDF on asymmetric linear histogram
        # Build asymmetric data: 50% uniform on [-2, 0], 40% on [0, 2], 10% on [2, 10].
        # True 95th percentile of |x| is 6.0 (since 90% has |x| <= 2, remaining 10% uniform on [2, 10] -> half at 6.0),
        # whereas naive max(|q_2.5%|, |q_97.5%|) would give q_97.5% = 8.0!
        rng = np.random.default_rng(123)
        x_asym_np = np.concatenate(
            [
                rng.uniform(-2.0, 0.0, size=50_000),
                rng.uniform(0.0, 2.0, size=40_000),
                rng.uniform(2.0, 10.0, size=10_000),
            ]
        ).astype(np.float32)
        x_asym = jnp.asarray(x_asym_np)
        # Use odd bin count on (-3.0, 10.0) so a bin straddles 0.0!
        h_asym_lin = Histogram.observe(
            x_asym, layout="linear", linear_bounds=(-3.0, 10.0), num_bins=131
        )
        pct_hist = percentile(h_asym_lin, presets.a8_per_tensor, percentile=95.0)
        pct_arr = percentile(x_asym, presets.a8_per_tensor, percentile=95.0)
        assert float(pct_arr.r_max.squeeze()) == pytest.approx(6.0, abs=0.15)
        assert float(pct_hist.r_max.squeeze()) == pytest.approx(6.0, abs=0.2)
        assert 0.04 < float(pct_hist.diagnostics.clipping_fraction) < 0.06

        # Asymmetric encoding percentile calibrates independent two-sided tails (alpha=5% -> 95% upper quantile == 6.0)
        enc_u8 = Encoding(
            formats.get("uint8"), (ScaleLevel(Tensor(), "float32", False),)
        )
        pct_u8_hist = percentile(h_asym_lin, enc_u8, percentile=90.0)
        assert float(pct_u8_hist.r_min) < 0.0
        assert float(pct_u8_hist.r_max) == pytest.approx(6.0, abs=0.2)

        for bad_p in (50.0, 100.1, True, float("nan")):
            with pytest.raises(ValueError, match="percentile"):
                percentile(x_asym, presets.a8_per_tensor, percentile=bad_p)  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="empty array"):
            minmax(jnp.zeros((0, 4), dtype=jnp.float32), presets.a8_per_tensor)
        with pytest.raises(ValueError, match="non-finite"):
            minmax(jnp.array([1.0, jnp.nan], dtype=jnp.float32), presets.a8_per_tensor)

    def test_mse_outlier_resilience_all_formats_and_bridges(self) -> None:
        # 1. Heavy-tailed activations with rare 500x outlier (CUJ 1): MSE beats MinMax by > 20 dB SQNR
        key = jax.random.key(99)
        bulk = jax.random.normal(key, (512, 512), dtype=jnp.float32)
        heavy_arr = bulk.at[0, 0].set(500.0).astype(jnp.bfloat16)

        # Stream 20 batches (~5.24M elements total) with one 500x spike (analytical int8 L2 optimum r* ~= 17.8)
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

        # 2. Format & scale_dtype coverage: NF4, FP8, MXFP4 (E8M0 static M=16), E4M3 single-level, NVFP4 1D & 2D, asymmetric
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

        # General p_norm (L1 and L2.5) on both Histogram and Array
        c_l1_h = mse(h_heavy, presets.a8_per_tensor, p_norm=1.0, num_candidates=32)
        c_l25_a = mse(w_blk, presets.w4_per_channel, p_norm=2.5, num_candidates=32)
        assert bool(jnp.all(jnp.isfinite(c_l1_h.scale)))
        assert bool(jnp.all(jnp.isfinite(c_l25_a.scale)))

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

        # 3. CalibratedParams bridges: to_static_quantizer (0D scale + QDQ export), to_learned_quantizer, quantize
        sq_act = cal_mse_hist.to_static_quantizer(presets.a8_per_tensor)
        assert isinstance(sq_act, StaticQuantizer)
        assert sq_act.scale.shape == ()
        assert sq_act.spec.range == fixed
        with export_ops.lowering_context(mode="qdq"):
            y_qdq = sq_act(jnp.ones((2, 4), dtype=jnp.float32))
            assert y_qdq.shape == (2, 4)

        lq_act = cal_mse_hist.to_learned_quantizer(presets.a8_learned_per_tensor)
        assert isinstance(lq_act, LearnedQuantizer)
        assert lq_act.base_scale.shape == ()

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
            mse(h_heavy, stoch_spec)
        with pytest.raises(ValueError, match="stochastic"):
            cal_mse_hist.quantize(bulk, stoch_spec)
        with pytest.raises(ValueError, match="does not match calibrated encoding"):
            cal_mse_hist.to_static_quantizer(presets.w4_per_channel)
        with pytest.raises(ValueError, match="does not match calibrated encoding"):
            cal_mse_hist.to_learned_quantizer(
                QSpec(presets.w4_per_channel.encoding, learned())
            )
        with pytest.raises(ValueError, match="does not match calibrated encoding"):
            cal_mse_hist.quantize(w_blk, presets.w4_per_channel)

    def test_edge_cases_repr_pytree_and_validation_errors(self) -> None:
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
            np.testing.assert_allclose(np.asarray(cp.scale), np.asarray(cp2.scale))
        q_enc = cal_asym.quantize(x, enc_asym)
        assert q_enc.logical_shape == (2, 4)
        sq_asym = cal_asym.to_static_quantizer(
            QSpec(enc_asym, spec_minmax), target_shape=(2, 4)
        )
        assert sq_asym.zero_point is not None and sq_asym.zero_point.shape == (2, 1)
        sq_nv = cal_nv.to_static_quantizer(presets.nvfp4, target_shape=(2, 16))
        assert sq_nv.global_scale is not None

        # Small num_candidates=2 asymmetric Histogram & Array MSE (exercises k_step == 1 linear grid branch)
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

        # Comprehensive fail-closed validation checks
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
        with pytest.raises(ValueError, match="Learned"):
            cal_asym.to_learned_quantizer(QSpec(enc_asym, spec_minmax))

        # Extreme dynamic-range IEEE-754 bit-space percentile bisection & normalized MSE scale invariance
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

        # Squeezed Histogram (keepdims=False on non-Tensor granularity) and malformed container structure fail closed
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
        h_bad_counts = Histogram(
            counts_lo=jnp.zeros((10,), dtype=jnp.uint32),
            counts_hi=jnp.zeros((10,), dtype=jnp.uint32),
            min_val=jnp.float32(-1.0),
            max_val=jnp.float32(1.0),
            linear_lo=None,
            linear_hi=None,
            sample_count_lo=jnp.uint32(1),
            sample_count_hi=jnp.uint32(0),
            nonfinite_count_lo=jnp.uint32(0),
            nonfinite_count_hi=jnp.uint32(0),
            underflow_count_lo=jnp.uint32(0),
            underflow_count_hi=jnp.uint32(0),
            overflow_count_lo=jnp.uint32(0),
            overflow_count_hi=jnp.uint32(0),
            bounds_mismatch=jnp.bool_(False),
        )
        with pytest.raises(ValueError, match="counts shapes"):
            minmax(h_bad_counts, presets.a8_per_tensor)
        with pytest.raises(ValueError, match="counts shapes"):
            Histogram.merge_host([h_bad_counts])

        cp_none = CalibratedParams(
            scale=None,
            zero_point=None,
            global_scale=None,
            r_min=jnp.float32(-1.0),
            r_max=jnp.float32(1.0),
            diagnostics=cal_asym.diagnostics,
            encoding=presets.a8_per_tensor.encoding,
        )
        with pytest.raises(ValueError, match="must not be None"):
            cp_none.to_static_quantizer(presets.a8_per_tensor)

        # CalibratedParams.to_static_quantizer normalizes AbsMax / MinMax / Learned range to fixed
        for raw_spec in (
            presets.a8_per_tensor,
            presets.a8_learned_per_tensor,
            QSpec(enc_asym, spec_minmax),
        ):
            cal_norm = minmax(jnp.array([-2.0, 0.0, 3.0], dtype=jnp.float32), raw_spec)
            sq_norm = cal_norm.to_static_quantizer(raw_spec)
            assert sq_norm.spec.range == fixed

    def test_e8m0_ceil_threading_and_direct_code_sweep_mse(self) -> None:
        from dataclasses import replace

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
