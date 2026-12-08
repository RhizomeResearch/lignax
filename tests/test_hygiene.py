"""Layer 3 PartitionedNodeError, FakeQuantized precision decoupling, clip_latent, and telemetry tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import lignax
from lignax import (
    Block,
    Block2D,
    Channel,
    DynamicQuantizer,
    Encoding,
    FakeQuantized,
    LearnedQuantizer,
    PartitionedNodeError,
    QArray,
    QSpec,
    QuantPlan,
    Rule,
    ScaleLevel,
    StaticQuantizer,
    Tensor,
    absmax,
    clip_latent,
    convert,
    extract_manifest,
    fixed,
    formats,
    learned,
    per_channel_linear,
    prepare,
    presets,
    quantization_snr,
    quantize,
    quantizer_health,
    resolve,
    strip,
    trainable_mask,
)
from tests.conftest import MockLinear, combine_tree_with_none, partition_tree_with_none


class TestWholeNodeIntegrityAndLifecyclePrecision:
    def test_partitioned_node_error_across_all_lifecycle_and_hygiene_ops(self) -> None:
        w = jax.random.normal(jax.random.key(0), (8, 16), dtype=jnp.float32)
        model = MockLinear(weight=w, bias=jnp.zeros((8,), dtype=jnp.float32))
        plan = QuantPlan([Rule(pattern="weight", spec=presets.w4_per_channel)])
        qat = prepare(model, plan, compute_dtype="bfloat16")

        # Partitioning strips LearnedQuantizer.base_scale -> None
        params, static = partition_tree_with_none(qat, trainable_mask(qat))
        assert params.weight.quantizer.base_scale is None

        # Every operation requiring Whole-Node Integrity raises PartitionedNodeError
        for op_name, fn in [
            ("resolve", lambda: resolve(params)),
            ("convert", lambda: convert(params)),
            ("strip", lambda: strip(params)),
            ("clip_latent", lambda: clip_latent(params)),
            ("quantizer_health", lambda: quantizer_health(params)),
            ("quantization_snr", lambda: quantization_snr(model, params)),
            ("extract_manifest", lambda: extract_manifest(params)),
        ]:
            with pytest.raises(PartitionedNodeError) as exc_info:
                fn()
            assert "base_scale" in exc_info.value.missing_fields, op_name
            assert "weight" in exc_info.value.path, op_name

        # Partitioned QArray also triggers PartitionedNodeError across ops
        q_model = convert(qat)
        q_params, _ = partition_tree_with_none(q_model, trainable_mask(q_model))
        assert q_params.weight.values is None
        with pytest.raises(PartitionedNodeError) as q_exc:
            extract_manifest(q_params)
        assert q_exc.value.node_type == "QArray"
        assert "values" in q_exc.value.missing_fields

        # Combined model succeeds cleanly (symmetric zero_point=None and single-level global_scale=None are accepted)
        combined = combine_tree_with_none(params, static)
        assert resolve(combined).weight.dtype == jnp.bfloat16
        assert convert(combined).weight.compute_dtype == "bfloat16"

    def test_learned_convert_folding_and_compute_dtype_decoupling(self) -> None:
        w = jax.random.normal(jax.random.key(1), (4, 8), dtype=jnp.float32) * 1.5
        spec_asym = QSpec(
            Encoding(
                formats.get("uint4"),
                (ScaleLevel(per_channel_linear(), "float32", False),),
            ),
            learned(),
            eps=1e-4,
        )
        model = {"w": w}
        qat = prepare(
            model,
            QuantPlan([Rule(pattern="w", spec=spec_asym)]),
            compute_dtype="bfloat16",
        )
        # Modify raw_scale (including below eps) and raw_zero_point (including outside [0, 1])
        lq = qat["w"].quantizer
        assert isinstance(lq, LearnedQuantizer)
        lq_mod = LearnedQuantizer(
            base_scale=lq.base_scale,
            raw_scale=jnp.array([[0.5], [1.2], [1e-6], [2.0]], dtype=jnp.float32),
            raw_zero_point=jnp.array([[-0.2], [0.5], [1.3], [0.25]], dtype=jnp.float32),
            spec=spec_asym,
        )
        qat_mod = {
            "w": FakeQuantized(weight=w, quantizer=lq_mod, compute_dtype="bfloat16")
        }

        # resolve outputs bfloat16; strip preserves exact float32 master weight
        resolved = resolve(qat_mod)
        assert resolved["w"].dtype == jnp.bfloat16
        stripped = strip(qat_mod)
        assert stripped["w"].dtype == jnp.float32
        np.testing.assert_array_equal(np.asarray(stripped["w"]), np.asarray(w))

        # clip_latent clips in master weight dtype (float32)
        clipped = clip_latent(qat_mod)
        assert clipped["w"].weight.dtype == jnp.float32

        # convert folds base_scale * max(raw_scale, eps) and normalized raw_zero_point, copies compute_dtype
        q_mod = convert(qat_mod)
        qa = q_mod["w"]
        assert isinstance(qa, QArray)
        assert qa.compute_dtype == "bfloat16"
        expected_s = lq.base_scale * jnp.maximum(lq_mod.raw_scale, jnp.float32(1e-4))
        expected_zp = jnp.rint(
            jnp.clip(lq_mod.raw_zero_point, 0.0, 1.0) * jnp.float32(15.0)
        ).astype(jnp.uint4)
        np.testing.assert_allclose(
            np.asarray(qa.scale), np.asarray(expected_s), rtol=1e-6
        )
        np.testing.assert_array_equal(
            np.asarray(qa.zero_point, dtype=np.int32),
            np.asarray(expected_zp, dtype=np.int32),
        )
        assert qa.dequantize().dtype == jnp.bfloat16


class TestClipLatent:
    def test_clip_latent_dynamic_static_learned_and_granularities(self) -> None:
        key = jax.random.key(3)
        w = jax.random.normal(key, (16, 16), dtype=jnp.float32) * 5.0

        # 1. DynamicQuantizer -> no-op and excluded from metrics (0 denominator returns 0.0)
        dyn_model = {
            "d": FakeQuantized(w, DynamicQuantizer(presets.w8_per_channel), "float32")
        }
        c_dyn, m_dyn = jax.jit(lambda m: clip_latent(m, return_metrics=True))(dyn_model)
        np.testing.assert_array_equal(np.asarray(c_dyn["d"].weight), np.asarray(w))
        assert float(m_dyn["global_clipped_fraction"]) == 0.0
        assert m_dyn["per_leaf"] == {}

        # 2. StaticQuantizer across Tensor, Channel, Block, Block2D
        for enc, s_shape, gs in [
            (
                Encoding(
                    formats.get("int4_narrow"), (ScaleLevel(Tensor(), "float32", True),)
                ),
                (1, 1),
                None,
            ),
            (
                Encoding(
                    formats.get("int4_narrow"),
                    (ScaleLevel(Channel((-1,)), "float32", True),),
                ),
                (16, 1),
                None,
            ),
            (
                Encoding(
                    formats.get("int4_narrow"),
                    (ScaleLevel(Block(-1, 4), "float32", True),),
                ),
                (16, 4),
                None,
            ),
            (
                Encoding(
                    formats.get("fp4_e2m1fn"),
                    (
                        ScaleLevel(Block2D((-2, -1), (8, 8)), "float8_e4m3fn", True),
                        ScaleLevel(Tensor(), "float32", True),
                    ),
                ),
                (2, 2),
                jnp.ones((1, 1), dtype=jnp.float32),
            ),
        ]:
            s_arr = jnp.full(s_shape, 0.25, dtype=jnp.dtype(enc.scales[0].scale_dtype))
            sq = StaticQuantizer(
                scale=s_arr, zero_point=None, global_scale=gs, spec=QSpec(enc, fixed)
            )
            m_st = {"w": FakeQuantized(w, sq, "float32")}
            c_st, metrics = jax.jit(lambda m: clip_latent(m, return_metrics=True))(m_st)
            max_bound = enc.format.qmax * 0.25
            assert float(jnp.max(jnp.abs(c_st["w"].weight))) <= max_bound + 1e-5
            assert 0.0 < float(metrics["global_clipped_fraction"]) <= 1.0
            assert "w" in metrics["per_leaf"]

        # 3. BF16 int8 ULP-margin preservation of non-zero LSQ outer-tail dx_hat/ds == qmax!
        enc_i8 = Encoding(
            formats.get("int8_narrow"), (ScaleLevel(Tensor(), "float32", True),)
        )
        spec_i8_l = QSpec(enc_i8, learned(), eps=1e-4)
        # Master weight in bfloat16 with outlier above s * 127
        w_bf16 = jnp.array([[500.0, -500.0, 1.0, 0.0]], dtype=jnp.bfloat16)
        lq_i8 = LearnedQuantizer(
            base_scale=jnp.array([[1.0]], dtype=jnp.float32),
            raw_scale=jnp.array(
                [[-0.5]], dtype=jnp.float32
            ),  # below eps -> projected to eps!
            raw_zero_point=None,
            spec=spec_i8_l,
        )
        # First verify projection of raw_scale and raw_zero_point
        lq_i8_pos = LearnedQuantizer(
            base_scale=jnp.array([[1.0]], dtype=jnp.float32),
            raw_scale=jnp.array([[1.0]], dtype=jnp.float32),
            raw_zero_point=None,
            spec=spec_i8_l,
        )
        fq_bf16 = {
            "w": FakeQuantized(
                weight=w_bf16, quantizer=lq_i8_pos, compute_dtype="bfloat16"
            )
        }
        clipped_bf16 = clip_latent(fq_bf16, learned_margin_steps=0.5)
        w_clip = clipped_bf16["w"].weight
        assert w_clip.dtype == jnp.bfloat16
        # Without 2*ULP floor, 127.0 + 0.5 = 127.5 rounds to 128.0 in BF16 (1 ULP = 1.0 at 127 -> 2*ULP = 2.0 -> 129.0!)
        # Verify strictly outside hi = 127.0 so LSQ dx_hat/ds == +127.0 on the clipped positive outlier!
        assert float(w_clip[0, 0]) > 127.0
        ds_outlier = jax.grad(lambda q: q(w_clip[0:1, 0:1])[0, 0])(
            clipped_bf16["w"].quantizer
        ).raw_scale[0, 0]
        assert float(ds_outlier) == pytest.approx(127.0, rel=1e-3)

        # Verify parameter projection (raw_scale >= eps, raw_zero_point in [0, 1])
        enc_u4 = Encoding(
            formats.get("uint4"), (ScaleLevel(Tensor(), "float32", False),)
        )
        lq_oob = LearnedQuantizer(
            base_scale=jnp.array([[0.5]], dtype=jnp.float32),
            raw_scale=jnp.array([[-1.0]], dtype=jnp.float32),
            raw_zero_point=jnp.array([[1.5]], dtype=jnp.float32),
            spec=QSpec(enc_u4, learned(), eps=1e-3),
        )
        c_proj = clip_latent(
            {"w": FakeQuantized(jnp.ones((2, 2), dtype=jnp.float32), lq_oob, "float32")}
        )
        assert float(c_proj["w"].quantizer.raw_scale[0, 0]) == pytest.approx(1e-3)
        assert float(c_proj["w"].quantizer.raw_zero_point[0, 0]) == pytest.approx(1.0)
        assert float(
            clip_latent({"w": FakeQuantized(w_bf16, lq_i8, "bfloat16")})[
                "w"
            ].quantizer.raw_scale[0, 0]
        ) == pytest.approx(1e-4)

        # 4. float16 fmax zero-NaN overflow guard when hi > fmax (65504.0)
        w_f16 = jnp.array([[60000.0, -60000.0, 100.0, -100.0]], dtype=jnp.float16)
        lq_huge = LearnedQuantizer(
            base_scale=jnp.array(
                [[1000.0]], dtype=jnp.float32
            ),  # 1000 * 127 = 127000 > float16 max 65504!
            raw_scale=jnp.array([[1.0]], dtype=jnp.float32),
            raw_zero_point=None,
            spec=spec_i8_l,
        )
        c_f16 = clip_latent({"w": FakeQuantized(w_f16, lq_huge, "float16")})
        assert bool(jnp.all(jnp.isfinite(c_f16["w"].weight)))

        # 5. LearnedQuantizer with Block and Block2D granularities
        for gran in (Block(-1, 4), Block2D((-2, -1), (4, 4))):
            sp_g = QSpec(
                Encoding(
                    formats.get("int4_narrow"), (ScaleLevel(gran, "float32", True),)
                ),
                learned(),
            )
            lq_g = LearnedQuantizer.init(sp_g, w)
            c_g, m_g = clip_latent(
                {"w": FakeQuantized(w * 10.0, lq_g, "float32")}, return_metrics=True
            )
            assert c_g["w"].weight.shape == w.shape
            assert float(m_g["global_clipped_fraction"]) > 0.0

        with pytest.raises(ValueError, match="non-negative"):
            clip_latent(fq_bf16, learned_margin_steps=-0.1)

        # 6. float64 weights under jax_enable_x64=True: zero overflow warning and ULP margin preserves outer-tail grad
        with jax.enable_x64(True):
            w_f64 = jnp.array([[500.0, -500.0, 1.0, 0.0]], dtype=jnp.float64)
            c_f64 = clip_latent(
                {"w": FakeQuantized(w_f64, lq_i8_pos, "float64")},
                learned_margin_steps=0.0,
            )
            assert c_f64["w"].weight.dtype == jnp.float64
            assert float(c_f64["w"].weight[0, 0]) > 127.0
            ds_f64 = jax.grad(lambda q: q(c_f64["w"].weight[0:1, 0:1])[0, 0])(
                c_f64["w"].quantizer
            ).raw_scale[0, 0]
            assert float(ds_f64) == pytest.approx(127.0)

        # 7. 0-size FakeQuantized leaf retains per_leaf entry with 0.0 and 0.0 global_clipped_fraction
        w_empty = jnp.zeros((0, 8), dtype=jnp.float32)
        lq_empty = LearnedQuantizer.init(presets.w4_per_channel, w_empty)
        _, m_empty = clip_latent(
            {"empty": FakeQuantized(w_empty, lq_empty, "float32")},
            return_metrics=True,
        )
        assert set(m_empty["per_leaf"].keys()) == {"empty"}
        assert float(m_empty["per_leaf"]["empty"]) == 0.0
        assert float(m_empty["global_clipped_fraction"]) == 0.0


class TestTelemetryAndSNR:
    def test_quantizer_health_jit_safe_across_all_configurations(self) -> None:
        # 1. Empty / QArray-only / DynamicQuantizer-only model -> zero-initialized summary & empty per_leaf
        qa = quantize(jnp.ones((4, 8), dtype=jnp.float32), presets.w8_per_channel)
        h_empty = jax.jit(quantizer_health)(
            {"q": qa, "d": DynamicQuantizer(presets.w8_per_channel)}
        )
        assert h_empty["per_leaf"] == {}
        assert float(h_empty["scale_min"]) == 0.0
        assert float(h_empty["scale_max"]) == 0.0
        assert float(h_empty["scale_at_eps_fraction"]) == 0.0
        assert int(h_empty["nonfinite_scale_count"]) == 0
        assert float(h_empty["saturation_fraction"]) == 0.0

        # 2. Standalone StaticQuantizer (two-level NVFP4) + wrapped LearnedQuantizer (Block)
        w = jax.random.normal(jax.random.key(9), (4, 16), dtype=jnp.float32) * 3.0
        spec_blk_l = QSpec(
            Encoding(
                formats.get("int4_narrow"), (ScaleLevel(Block(-1, 4), "float32", True),)
            ),
            learned(),
            eps=1e-3,
        )
        lq = LearnedQuantizer.init(spec_blk_l, w)
        # Put 2 of 16 scale entries at eps
        raw_s = lq.raw_scale.at[0, 0].set(1e-4).at[0, 1].set(1e-3)
        lq = LearnedQuantizer(lq.base_scale, raw_s, None, spec_blk_l)
        sq_nv = StaticQuantizer(
            scale=jnp.full((4, 1), 2.0, dtype=jnp.float8_e4m3fn),
            zero_point=None,
            global_scale=jnp.full((1, 1), 0.5, dtype=jnp.float32),  # eff_scale == 1.0
            spec=QSpec(presets.nvfp4.encoding, fixed),
        )
        tree = {
            "wrapped": FakeQuantized(w, lq, "float32"),
            "standalone_nv": sq_nv,
        }
        health = jax.jit(quantizer_health)(tree)
        assert set(health["per_leaf"].keys()) == {"wrapped", "standalone_nv"}
        # StaticQuantizer has scale_at_eps_fraction == 0.0 and contributes 0 to global eps denominator
        assert (
            float(health["per_leaf"]["standalone_nv"]["scale_at_eps_fraction"]) == 0.0
        )
        assert float(health["per_leaf"]["standalone_nv"]["saturation_fraction"]) == 0.0
        assert float(health["per_leaf"]["standalone_nv"]["scale_min"]) == pytest.approx(
            1.0
        )
        assert float(health["per_leaf"]["standalone_nv"]["scale_max"]) == pytest.approx(
            1.0
        )
        assert float(
            health["per_leaf"]["wrapped"]["scale_at_eps_fraction"]
        ) == pytest.approx(2.0 / 16.0)
        assert float(health["scale_at_eps_fraction"]) == pytest.approx(2.0 / 16.0)
        assert int(health["nonfinite_scale_count"]) == 0
        assert float(health["saturation_fraction"]) > 0.0

        # 3. StaticQuantizer-only model has 0 eps_denom -> global scale_at_eps_fraction == 0.0
        h_st = jax.jit(quantizer_health)({"s": sq_nv})
        assert float(h_st["scale_at_eps_fraction"]) == 0.0
        assert float(h_st["saturation_fraction"]) == 0.0

        # 4. Nonfinite scale detected
        sq_nan = StaticQuantizer(
            scale=jnp.array([[np.nan]], dtype=jnp.float32),
            zero_point=None,
            global_scale=None,
            spec=QSpec(
                Encoding(formats.get("int8"), (ScaleLevel(Tensor(), "float32", True),)),
                fixed,
            ),
        )
        h_nan = quantizer_health({"bad": sq_nan})
        assert int(h_nan["nonfinite_scale_count"]) == 1

        # 5. 0-size LearnedQuantizer scale leaf (shape (0, 1)) does not crash quantizer_health under jit
        w_0 = jnp.zeros((0, 8), dtype=jnp.float32)
        lq_0 = LearnedQuantizer.init(presets.w4_per_channel, w_0)
        h_0 = jax.jit(quantizer_health)({"empty": FakeQuantized(w_0, lq_0, "float32")})
        assert "empty" in h_0["per_leaf"]
        assert float(h_0["per_leaf"]["empty"]["scale_min"]) == 0.0
        assert float(h_0["scale_min"]) == 0.0 and float(h_0["scale_max"]) == 0.0

        # 6. StaticQuantizer with float8_e8m0fnu preserves 0x00 (2^-127) and detects 0xFF NaN under jit
        s_e8m0_min = jax.lax.bitcast_convert_type(
            jnp.array([[0], [127]], dtype=jnp.uint8), jnp.float8_e8m0fnu
        )
        sq_e8m0 = StaticQuantizer(
            scale=s_e8m0_min,
            zero_point=None,
            global_scale=None,
            spec=QSpec(presets.mxfp4.encoding, fixed),
        )
        h_e8m0 = jax.jit(quantizer_health)({"mx": sq_e8m0})
        assert float(h_e8m0["scale_min"]) == np.float32(2.0**-127)
        assert float(h_e8m0["scale_max"]) == np.float32(1.0)
        assert int(h_e8m0["nonfinite_scale_count"]) == 0

        s_e8m0_nan = jax.lax.bitcast_convert_type(
            jnp.array([[0], [255]], dtype=jnp.uint8), jnp.float8_e8m0fnu
        )
        sq_e8m0_nan = StaticQuantizer(
            scale=s_e8m0_nan,
            zero_point=None,
            global_scale=None,
            spec=QSpec(presets.mxfp4.encoding, fixed),
        )
        h_e8m0_nan = jax.jit(quantizer_health)({"mx": sq_e8m0_nan})
        assert bool(jnp.isnan(h_e8m0_nan["scale_min"]))
        assert bool(jnp.isnan(h_e8m0_nan["scale_max"]))
        assert int(h_e8m0_nan["nonfinite_scale_count"]) == 1

        # 7. Multi-leaf float8_e8m0fnu and mixed float8_e8m0fnu + float32 models preserve 2^-127 under jit
        s_e8m0_zero = jax.lax.bitcast_convert_type(
            jnp.zeros((2, 1), dtype=jnp.uint8), jnp.float8_e8m0fnu
        )
        sq_e8m0_zero = StaticQuantizer(
            scale=s_e8m0_zero,
            zero_point=None,
            global_scale=None,
            spec=QSpec(presets.mxfp4.encoding, fixed),
        )
        h_multi_zero = jax.jit(quantizer_health)(
            {"mx0": sq_e8m0_zero, "mx1": sq_e8m0_zero}
        )
        assert float(h_multi_zero["scale_min"]) == np.float32(2.0**-127)
        assert float(h_multi_zero["scale_max"]) == np.float32(2.0**-127)

        sq_f32_neg = StaticQuantizer(
            scale=jnp.array([[-0.5]], dtype=jnp.float32),
            zero_point=None,
            global_scale=None,
            spec=QSpec(
                Encoding(formats.get("int8"), (ScaleLevel(Tensor(), "float32", True),)),
                fixed,
            ),
        )
        h_mixed_neg = jax.jit(quantizer_health)({"mx": sq_e8m0_zero, "f32": sq_f32_neg})
        assert float(h_mixed_neg["scale_min"]) == pytest.approx(-0.5)
        assert float(h_mixed_neg["scale_max"]) == np.float32(2.0**-127)

        h_multi_nan = jax.jit(quantizer_health)({"mx": sq_e8m0_zero, "bad": sq_nan})
        assert bool(jnp.isnan(h_multi_nan["scale_min"]))
        assert bool(jnp.isnan(h_multi_nan["scale_max"]))
        assert int(h_multi_nan["nonfinite_scale_count"]) == 1

    def test_quantization_snr_precision_stochastic_and_edge_cases(self) -> None:
        key = jax.random.key(10)
        w = jax.random.normal(key, (8, 16), dtype=jnp.float32)
        b = jnp.zeros((8,), dtype=jnp.float32)
        exact_w = jnp.array([[1.0, 2.0, -3.0, 4.0]], dtype=jnp.float32)
        zero_w = jnp.zeros((2, 4), dtype=jnp.float32)

        float_model = {"w": w, "b": b, "exact": exact_w, "zero": zero_w, "stoch": w}
        spec_stoch = QSpec(
            Encoding(
                formats.get("int8_narrow"),
                (ScaleLevel(per_channel_linear(), "float32", True),),
            ),
            absmax,
            rounding="stochastic",
        )
        q_model = {
            # compute_dtype="bfloat16" should NOT degrade SNR because reconstruction uses float32!
            "w": quantize(w, presets.w8_per_channel, compute_dtype="bfloat16"),
            "b": b,  # plain float skipped
            "exact": quantize(
                exact_w,
                QSpec(
                    Encoding(
                        formats.get("int8"), (ScaleLevel(Tensor(), "float32", True),)
                    ),
                    fixed,
                ),
                scale=jnp.ones((1, 1), dtype=jnp.float32),
            ),
            "zero": quantize(zero_w, presets.a8_per_tensor),
            "stoch": FakeQuantized(w, DynamicQuantizer(spec_stoch), "bfloat16"),
            "stoch_static": FakeQuantized(
                w,
                StaticQuantizer(
                    scale=jnp.full((8, 1), 0.1, dtype=jnp.float32),
                    zero_point=None,
                    global_scale=None,
                    spec=QSpec(spec_stoch.encoding, fixed, rounding="stochastic"),
                ),
                "float32",
            ),
            "stoch_learned": FakeQuantized(
                w,
                LearnedQuantizer.init(
                    QSpec(spec_stoch.encoding, learned(), rounding="stochastic"), w
                ),
                "float32",
            ),
        }
        float_model["stoch_static"] = w
        float_model["stoch_learned"] = w
        snr = quantization_snr(float_model, q_model)
        assert set(snr.keys()) == {
            "w",
            "exact",
            "zero",
            "stoch",
            "stoch_static",
            "stoch_learned",
        }
        # High SQNR for int8 (far above bfloat16 ~48dB? int8 is ~40-45dB; verify deterministic match between w and stoch!)
        assert float(snr["w"]["sqnr_db"]) > 35.0
        assert float(snr["w"]["sqnr_db"]) == pytest.approx(
            float(snr["stoch"]["sqnr_db"])
        )
        # Zero noise on non-zero signal -> +inf dB, 0.0 rel_l2
        assert np.isposinf(float(snr["exact"]["sqnr_db"]))
        assert float(snr["exact"]["rel_l2_error"]) == 0.0
        # Both zero -> 0.0 dB, 0.0 rel_l2
        assert float(snr["zero"]["sqnr_db"]) == 0.0
        assert float(snr["zero"]["rel_l2_error"]) == 0.0

        # Zero signal with non-zero noise -> -inf dB, +inf rel_l2
        q_nonzero = quantize(jnp.ones((2, 4), dtype=jnp.float32), presets.a8_per_tensor)
        snr_zsig = quantization_snr({"z": zero_w}, {"z": q_nonzero})
        assert np.isneginf(float(snr_zsig["z"]["sqnr_db"]))
        assert np.isposinf(float(snr_zsig["z"]["rel_l2_error"]))

        # Mismatched float_model raises ValueError (missing path, wrong dtype incl. PRNG key, wrong shape)
        with pytest.raises(ValueError, match="missing from float_model"):
            quantization_snr({}, {"w": q_model["w"]})
        with pytest.raises(ValueError, match="not a real floating array"):
            quantization_snr(
                {"w": jnp.ones((8, 16), dtype=jnp.int32)}, {"w": q_model["w"]}
            )
        with pytest.raises(ValueError, match="not a real floating array"):
            quantization_snr({"w": jax.random.key(0)}, {"w": q_model["w"]})
        with pytest.raises(ValueError, match="shape mismatch"):
            quantization_snr(
                {"w": jnp.ones((4, 16), dtype=jnp.float32)}, {"w": q_model["w"]}
            )

        # Smoke-check top-level lignax.__version__
        assert isinstance(lignax.__version__, str) and len(lignax.__version__) > 0
