"""Layer 3 PartitionedNodeError, FakeQuantized precision decoupling, clip_latent, and telemetry tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tests.conftest import MockLinear, combine_tree_with_none, partition_tree_with_none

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
    combine,
    compile_plan,
    convert,
    converted_template,
    decay_mask,
    extract_manifest,
    fixed,
    formats,
    grid_flip_fraction,
    learned,
    minmax,
    pack_tree,
    partition,
    per_channel_linear,
    prepare,
    prepared_template,
    presets,
    quantization_snr,
    quantize,
    quantized_codes,
    quantizer_health,
    quantizer_health_host,
    resolve,
    storage_bits,
    strip,
    trainable_mask,
    tree_nbytes,
    with_compute_dtype,
)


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
            ("with_compute_dtype", lambda: with_compute_dtype(params, "float32")),
            ("clip_latent", lambda: clip_latent(params)),
            ("quantizer_health", lambda: quantizer_health(params)),
            ("quantizer_health_host", lambda: quantizer_health_host(params)),
            ("quantization_snr", lambda: quantization_snr(model, params)),
            ("tree_nbytes", lambda: tree_nbytes(params)),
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
        with pytest.raises(PartitionedNodeError) as q_nbytes_exc:
            tree_nbytes(q_params)
        assert q_nbytes_exc.value.node_type == "QArray"
        assert q_nbytes_exc.value.path == "weight"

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
    @pytest.mark.parametrize(
        ("name", "dtype", "scale", "zp"),
        [
            ("int4_narrow", jnp.bfloat16, 0.13, None),
            ("int4_narrow", jnp.float32, 0.013, None),
            ("uint4", jnp.float16, 0.13, 7),
            ("nf4", jnp.bfloat16, 0.91, None),
            ("fp8_e4m3fn", jnp.float32, 0.015, None),
        ],
    )
    def test_static_projection_restores_input_gradients(self, name, dtype, scale, zp):
        fmt = formats.get(name)
        level = ScaleLevel(Channel((-1,)), symmetric=zp is None)
        weights = jnp.array([[-128, 128], [-128, 128]], dtype=dtype)
        scales = jnp.array([[0.25], [scale]], dtype=jnp.float32)
        quantizer = StaticQuantizer.from_parts(
            scales,
            QSpec(Encoding(fmt, (level,)), fixed),
            zero_point=None if zp is None else jnp.full((2, 1), zp, fmt.native_dtype),
            target_shape=weights.shape,
        )

        @jax.jit
        def project(node):
            latent = clip_latent(node).weight
            grad = jax.grad(lambda w: node.quantizer(w, out_dtype=jnp.float32).sum())
            return latent, grad(latent)

        latent, grad = project(FakeQuantized(weights, quantizer))
        # The first row has exact endpoints. In the second, the cast or
        # rescaling into grid coordinates would round both endpoints outward.
        edges = np.array([fmt.qmin, fmt.qmax], np.float32) - (zp or 0)
        expected = (np.asarray(scales) * edges).astype(dtype)
        expected[1] = np.nextafter(expected[1], np.zeros_like(expected[1]))
        np.testing.assert_array_equal(latent, expected)
        np.testing.assert_array_equal(grad, jnp.ones_like(weights))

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
        # At 127 the two-ULP BF16 margin is 1. Its discrete size has no
        # derivative, while the continuous upper endpoint still depends on s.
        assert float(w_clip[0, 0]) == 128.0
        projected = jax.grad(lambda m: clip_latent(m)["w"].weight[0, 0])(fq_bf16)
        assert float(projected["w"].quantizer.raw_scale[0, 0]) == 127.0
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

        # 4. A single NaN can disappear in a vectorized float32 reduction.
        sq_nan = StaticQuantizer(
            scale=jnp.ones((4096, 1), jnp.float32).at[2048, 0].set(jnp.nan),
            zero_point=None,
            global_scale=None,
            spec=QSpec(presets.w8_per_channel.encoding, fixed),
        )
        sq_inf = StaticQuantizer(
            scale=jnp.array([[1.0], [jnp.inf]], jnp.float32),
            zero_point=None,
            global_scale=None,
            spec=sq_nan.spec,
        )
        tree = {"bad": sq_nan, "inf": sq_inf}
        for report in (jax.jit(quantizer_health)(tree), quantizer_health_host(tree)):
            assert int(report["nonfinite_scale_count"]) == 2
            for row in (report, report["per_leaf"]["bad"]):
                assert np.isnan(row["scale_min"]) and np.isnan(row["scale_max"])
            assert report["per_leaf"]["inf"]["scale_min"] == 1.0
            assert np.isposinf(report["per_leaf"]["inf"]["scale_max"])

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

    def test_compiled_flip_counts_read_every_two_bit_code(self) -> None:
        rng = np.random.default_rng(42)
        before, after = rng.integers(-2, 2, size=(2, 12, 8), dtype=np.int8)
        report = jax.jit(grid_flip_fraction)(
            {"w": jnp.asarray(before, jnp.int2)}, {"w": jnp.asarray(after, jnp.int2)}
        )
        assert float(report["global_flip_fraction"]) == pytest.approx(
            (before != after).mean()
        )

    def test_sqnr_preserves_tiny_errors_and_opposite_extreme_values(self) -> None:
        tiny = np.float32(2.0**-120)
        large = np.float32(2.0**127)
        for ref, out in (
            (tiny, np.nextafter(tiny, np.float32(1))),
            (large, -large),
            (large, large / 2.0),
        ):
            q = QArray.from_parts(
                jnp.array([np.sign(out)], dtype=jnp.int8),
                jnp.asarray([abs(out)], dtype=jnp.float32),
                presets.a8_per_tensor.encoding,
            )
            metrics = quantization_snr({"w": jnp.array([ref])}, {"w": q})["w"]
            relative = abs(float(ref) - float(out)) / abs(float(ref))
            assert float(metrics["rel_l2_error"]) == pytest.approx(
                relative, rel=1e-6, abs=0
            )
            assert float(metrics["sqnr_db"]) == pytest.approx(
                -20 * np.log10(relative), rel=1e-6
            )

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
        for path, codes in quantized_codes(q_model).items():
            np.testing.assert_array_equal(codes, convert(q_model[path]).values)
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

        # Smoke-check top-level lignax.__version__ and v0.3.0 public exports
        assert lignax.__version__ == "0.3.0"
        for sym in (
            "packing",
            "pack_values_host",
            "unpack_values_host",
            "validate_codes_host",
            "tree_nbytes",
            "with_compute_dtype",
            "partition",
            "combine",
            "quantized_codes",
            "grid_flip_fraction",
            "calibrate",
            "ptq",
            "allocate",
            "compute",
            "ComputeCompatibilityError",
        ):
            assert sym in lignax.__all__
            assert sym in dir(lignax)
            assert hasattr(lignax, sym)
        assert lignax.packing.pack_values_host is lignax.pack_values_host
        assert lignax.packing.unpack_values_host is lignax.unpack_values_host
        assert lignax.packing.validate_codes_host is lignax.validate_codes_host
        assert "pack_values" not in lignax.__all__
        assert "unpack_values" not in lignax.__all__

    def test_tree_nbytes_qarray_fake_quantized_templates_and_prng_keys(self) -> None:
        w_f32 = jnp.ones((8, 16), dtype=jnp.float32)
        b_bf16 = jnp.zeros((8,), dtype=jnp.bfloat16)
        q_i4 = quantize(w_f32, presets.make_nf4(block_size=8))
        q_i4_packed = pack_tree(q_i4)

        # QArray unpacked vs packed: packed=False/True consistently match unpacked/packed QArray.nbytes
        unpacked_expected = storage_bits(q_i4.encoding, (8, 16), packed=False) // 8
        packed_expected = storage_bits(q_i4.encoding, (8, 16), packed=True) // 8
        assert packed_expected < unpacked_expected
        assert tree_nbytes(q_i4, packed=False) == unpacked_expected == q_i4.nbytes
        assert tree_nbytes(q_i4, packed=True) == packed_expected == q_i4_packed.nbytes
        assert (
            tree_nbytes(q_i4_packed, packed=False) == unpacked_expected == q_i4.nbytes
        )
        assert (
            tree_nbytes(q_i4_packed, packed=True)
            == packed_expected
            == q_i4_packed.nbytes
        )

        # Asymmetric QArray (zero_point present) and vmap/scan-stacked QArrays (including Tensor() scales & 0-length batch)
        asym_spec = QSpec(
            Encoding(
                formats.get("uint4"),
                (ScaleLevel(per_channel_linear(), "float32", False),),
            ),
            minmax,
        )
        q_asym = quantize(w_f32, asym_spec)
        q_asym_packed = pack_tree(q_asym)
        assert tree_nbytes(q_asym, packed=False) == q_asym.nbytes
        assert tree_nbytes(q_asym, packed=True) == q_asym_packed.nbytes
        assert tree_nbytes(q_asym_packed, packed=False) == q_asym.nbytes

        xs_stacked = jnp.ones((12, 16, 16), dtype=jnp.float32)
        xs_empty_batch = jnp.ones((0, 16, 16), dtype=jnp.float32)
        for stacked_spec in (
            presets.make_nf4(block_size=16, two_level_scale=True),
            presets.nvfp4,
            presets.a8_per_tensor,
        ):
            q_stack = jax.vmap(lambda x, s=stacked_spec: quantize(x, s))(xs_stacked)
            q_stack_packed = pack_tree(q_stack)
            assert tree_nbytes(q_stack, packed=False) == q_stack.nbytes
            assert tree_nbytes(q_stack, packed=True) == q_stack_packed.nbytes
            assert tree_nbytes(q_stack_packed, packed=False) == q_stack.nbytes
            assert tree_nbytes(q_stack_packed, packed=True) == q_stack_packed.nbytes

            q_zero = jax.vmap(lambda x, s=stacked_spec: quantize(x, s))(xs_empty_batch)
            q_zero_packed = pack_tree(q_zero)
            assert tree_nbytes(q_zero, packed=False) == 0 == q_zero.nbytes
            assert tree_nbytes(q_zero, packed=True) == 0 == q_zero_packed.nbytes
            assert tree_nbytes(q_zero_packed, packed=False) == 0

        # Odd trailing dimensions (pad_last > 0) and 0D scalar sub-byte QArray boundary cases
        w_odd = jnp.ones((4, 5), dtype=jnp.float32)
        for odd_fmt in ("int4_narrow", "int2"):
            odd_spec = QSpec(
                Encoding(
                    formats.get(odd_fmt),
                    (ScaleLevel(per_channel_linear(), "float32", True),),
                ),
                absmax,
            )
            q_odd = quantize(w_odd, odd_spec)
            q_odd_packed = pack_tree(q_odd)
            assert q_odd_packed.pad_last > 0
            assert tree_nbytes(q_odd, packed=False) == q_odd.nbytes
            assert tree_nbytes(q_odd, packed=True) == q_odd_packed.nbytes
            assert tree_nbytes(q_odd_packed, packed=False) == q_odd.nbytes
            assert tree_nbytes(q_odd_packed, packed=True) == q_odd_packed.nbytes

        spec_0d = QSpec(
            Encoding(formats.get("int4"), (ScaleLevel(Tensor(), "float32", True),)),
            absmax,
        )
        q_0d = quantize(jnp.float32(1.5), spec_0d)
        assert tree_nbytes(q_0d, packed=False) == q_0d.nbytes == 5
        assert tree_nbytes(q_0d, packed=True) == q_0d.nbytes == 5

        # Mixed tree: QArray + FakeQuantized (Learned, Dynamic, Static) + standalone quantizers + arrays + PRNG keys + scalars
        lq = LearnedQuantizer.init(presets.w4_per_channel, w_f32)
        sq = StaticQuantizer.from_parts(
            jnp.ones((8, 1), dtype=jnp.float32),
            QSpec(presets.w8_per_channel.encoding, fixed),
            target_shape=(8, 16),
        )
        dq = DynamicQuantizer(presets.w8_per_channel)
        k_concrete = jax.random.key(0)
        k_abstract = jax.ShapeDtypeStruct((3,), k_concrete.dtype)
        np_arr = np.zeros((4, 2), dtype=np.int16)
        np_scalar = np.float64(1.5)
        mixed = {
            "q": q_i4,
            "fq_learned": FakeQuantized(w_f32, lq, "bfloat16"),
            "fq_dyn": FakeQuantized(w_f32, dq, "float32"),
            "sq": sq,
            "dq": dq,
            "bias": b_bf16,
            "np_arr": np_arr,
            "np_scalar": np_scalar,
            "key": k_concrete,
            "abs_key": k_abstract,
            "ignored_none": None,
            "ignored_py": (1, 2.5, True, "meta"),
        }
        expected_non_q = (
            (8 * 16 * 4 + 8 * 4 + 8 * 4)  # fq_learned: weight + base_scale + raw_scale
            + (8 * 16 * 4)  # fq_dyn: weight
            + (8 * 4)  # sq: scale
            + (8 * 2)  # bias bf16
            + (4 * 2 * 2)  # np_arr int16
            + 8  # np_scalar float64
            + int(k_concrete.nbytes)
            + 3 * int(k_concrete.nbytes)
        )
        assert tree_nbytes(mixed, packed=False) == unpacked_expected + expected_non_q
        assert tree_nbytes(mixed, packed=True) == packed_expected + expected_non_q

        # Abstract templates (converted_template & prepared_template)
        abs_model = {
            "w": jax.ShapeDtypeStruct((8, 16), jnp.float32),
            "b": jax.ShapeDtypeStruct((8,), jnp.float32),
        }
        plan = QuantPlan([Rule(pattern="w", spec=presets.w4_per_channel)])
        manifest = compile_plan(abs_model, plan, compute_dtype="bfloat16")
        c_tmpl = converted_template(abs_model, manifest, packed=False)
        c_tmpl_packed = converted_template(abs_model, manifest, packed=True)
        w_unpacked = (
            storage_bits(manifest.entries["w"].encoding, (8, 16), packed=False) // 8
        )
        w_packed = (
            storage_bits(manifest.entries["w"].encoding, (8, 16), packed=True) // 8
        )
        assert tree_nbytes(c_tmpl, packed=False) == w_unpacked + 8 * 4
        assert tree_nbytes(c_tmpl, packed=True) == w_packed + 8 * 4
        assert tree_nbytes(c_tmpl_packed, packed=False) == w_unpacked + 8 * 4
        assert tree_nbytes(c_tmpl_packed, packed=True) == w_packed + 8 * 4

        p_tmpl = prepared_template(abs_model, plan, compute_dtype="bfloat16")
        assert tree_nbytes(p_tmpl) == (8 * 16 * 4 + 8 * 4 + 8 * 4) + 8 * 4

        # Non-bool packed rejected
        with pytest.raises(ValueError, match="packed must be a bool"):
            tree_nbytes(q_i4, packed=1)  # ty: ignore[invalid-argument-type]

    def test_partitioned_clipping_health_conversion_and_grid_flips(self) -> None:
        key = jax.random.key(42)
        w = jax.random.normal(key, (8, 16), dtype=jnp.float32) * 3.0
        spec_asym = QSpec(
            Encoding(formats.get("uint8"), (ScaleLevel(Tensor(), "float32", False),)),
            learned(),
            eps=1e-3,
        )
        lq_act = LearnedQuantizer.from_range(
            jnp.float32(-1.0), jnp.float32(3.0), spec_asym
        )
        lq_act_oob = LearnedQuantizer(
            base_scale=lq_act.base_scale,
            raw_scale=jnp.asarray(-0.5, dtype=jnp.float32),
            raw_zero_point=jnp.asarray(1.5, dtype=jnp.float32),
            spec=spec_asym,
        )
        qa = quantize(w, presets.w8_per_channel)
        model = {
            "fq": FakeQuantized(
                weight=w * 5.0,
                quantizer=LearnedQuantizer.init(presets.w4_per_channel, w),
                compute_dtype="float32",
            ),
            "act": lq_act_oob,
            "q": qa,
            "plain": w,
        }

        # decay_mask(..., decay_latent=False) zeroes FakeQuantized.weight only
        dm_true = decay_mask(model, decay_latent=True)
        dm_false = decay_mask(model, decay_latent=False)
        assert dm_true["fq"].weight is True
        assert dm_false["fq"].weight is False
        assert dm_false["plain"] is True
        assert dm_false["act"].raw_scale is False

        # partition / combine round-trip
        trainable, frozen = partition(model)
        assert trainable["fq"].quantizer.base_scale is None
        assert frozen["fq"].quantizer.base_scale is not None
        assert trainable["q"].values is None
        assert frozen["q"].values is not None
        recombined = combine(trainable, frozen)
        np.testing.assert_array_equal(
            np.asarray(recombined["fq"].weight), np.asarray(model["fq"].weight)
        )
        np.testing.assert_array_equal(
            np.asarray(recombined["q"].values), np.asarray(model["q"].values)
        )

        # Partitioned clip_latent projects FakeQuantized + standalone LearnedQuantizer and skips QArray skeleton
        c_full, m_full = clip_latent(model, return_metrics=True)
        c_part, m_part = clip_latent(trainable, frozen, return_metrics=True)
        assert c_part["fq"].quantizer.base_scale is None
        assert c_part["q"].values is None
        np.testing.assert_allclose(
            np.asarray(c_part["fq"].weight), np.asarray(c_full["fq"].weight)
        )
        assert float(c_part["act"].raw_scale) == pytest.approx(1e-3)
        assert float(c_part["act"].raw_zero_point) == pytest.approx(1.0)
        assert float(m_part["global_clipped_fraction"]) == pytest.approx(
            float(m_full["global_clipped_fraction"])
        )

        # Scale-only trainable partition (FakeQuantized.weight is None in trainable) projects scales cleanly
        scale_only_mask = jax.tree_util.tree_map(
            lambda r: r in {"quant.scale", "quant.zero_point"},
            lignax.roles(model),
            is_leaf=lambda x: x is None or isinstance(x, str),
        )
        s_tr, s_fr = partition(model, scale_only_mask)
        assert s_tr["fq"].weight is None
        c_scale_only = clip_latent(s_tr, s_fr)
        assert c_scale_only["fq"].weight is None
        assert float(c_scale_only["act"].raw_scale) == pytest.approx(1e-3)

        # Partitioned quantizer_health matches unpartitioned and supports collective partition_axes
        h_full = quantizer_health(model)
        h_part = quantizer_health(trainable, frozen)
        host = quantizer_health_host(trainable, frozen)
        jax.tree.map(np.testing.assert_allclose, host, h_part)
        assert float(h_part["scale_min"]) == pytest.approx(float(h_full["scale_min"]))
        assert float(h_part["scale_max"]) == pytest.approx(float(h_full["scale_max"]))
        assert float(h_part["scale_at_eps_fraction"]) == pytest.approx(
            float(h_full["scale_at_eps_fraction"])
        )
        assert int(h_part["nonfinite_scale_count"]) == int(
            h_full["nonfinite_scale_count"]
        )

        def _vmap_health(tr_slice):
            return quantizer_health(tr_slice, frozen, partition_axes=("data",))

        stacked_tr = jax.tree_util.tree_map(
            lambda x: None if x is None else jnp.stack([x, x]),
            trainable,
            is_leaf=lambda x: x is None,
        )
        h_vmap = jax.vmap(_vmap_health, axis_name="data")(stacked_tr)
        assert float(h_vmap["scale_min"][0]) == pytest.approx(
            float(h_full["scale_min"])
        )

        # quantized_codes and grid_flip_fraction (trees and pre-extracted code dicts, unpartitioned & partitioned)
        codes_before = quantized_codes(trainable, frozen)
        assert set(codes_before.keys()) == {"fq", "q"}
        assert float(grid_flip_fraction(model, model)["global_flip_fraction"]) == 0.0
        assert (
            float(
                grid_flip_fraction(codes_before, codes_before)["global_flip_fraction"]
            )
            == 0.0
        )

        perturbed_tr = {
            **trainable,
            "fq": FakeQuantized(
                weight=trainable["fq"].weight + 5.0,
                quantizer=trainable["fq"].quantizer,
                compute_dtype="float32",
            ),
        }
        flip_tree = float(
            grid_flip_fraction(trainable, perturbed_tr, frozen)["global_flip_fraction"]
        )
        codes_after = quantized_codes(perturbed_tr, frozen)
        flip_codes = float(
            grid_flip_fraction(codes_before, codes_after)["global_flip_fraction"]
        )
        assert 0.0 < flip_tree <= 1.0
        assert flip_tree == pytest.approx(flip_codes)

        # Collective grid_flip_fraction via vmap axis_name
        flip_vmap = jax.vmap(
            lambda b, a: grid_flip_fraction(b, a, frozen, partition_axes=("data",))[
                "global_flip_fraction"
            ],
            axis_name="data",
        )(
            stacked_tr,
            jax.tree_util.tree_map(
                lambda x: None if x is None else jnp.stack([x, x]),
                perturbed_tr,
                is_leaf=lambda x: x is None,
            ),
        )
        assert float(flip_vmap[0]) == pytest.approx(flip_tree)

        # Mismatched code dicts raise ValueError
        with pytest.raises(ValueError, match="paths differ"):
            grid_flip_fraction({"a": jnp.zeros((2,), dtype=jnp.int8)}, {})

        # convert() freezes standalone LearnedQuantizer -> StaticQuantizer, rejects stochastic
        converted = convert(model)
        assert isinstance(converted["fq"], QArray)
        assert isinstance(converted["act"], StaticQuantizer)
        assert converted["act"].scale.shape == ()
        assert converted["act"].zero_point is not None
        assert converted["act"].zero_point.shape == ()
        assert converted["act"].spec.rounding == "nearest"

        stoch_lq = LearnedQuantizer.from_range(
            jnp.float32(-1.0),
            jnp.float32(1.0),
            QSpec(
                presets.a8_learned_per_tensor.encoding, learned(), rounding="stochastic"
            ),
        )
        with pytest.raises(ValueError, match="stochastic"):
            convert({"act": stoch_lq})

    def test_escaped_glob_matches_only_the_literal_path(self) -> None:
        from lignax.paths import escape_glob_path, iter_tree_leaves
        from lignax.plan import Pattern

        weird_tree = {
            "layers": {"block[0].proj*?.w": jnp.ones((2, 2), dtype=jnp.float32)}
        }
        canon_path = next(iter_tree_leaves(weird_tree))[1]
        pat = Pattern(escape_glob_path(canon_path))
        assert pat.matches(canon_path, (2, 2), ())
        assert not pat.matches("layers.block0\\.projAB\\.w", (2, 2), ())

    def test_reconstruction_promotes_plain_weights_and_rejects_partitions(self) -> None:
        from lignax.hygiene import _reconstruct_f32_deterministic

        plain_bf16 = jnp.array([1.5, -2.0], dtype=jnp.bfloat16)
        rec_plain = _reconstruct_f32_deterministic(plain_bf16)
        assert rec_plain.dtype == jnp.float32
        np.testing.assert_allclose(np.asarray(rec_plain), np.array([1.5, -2.0]))
        q_part_tr, _ = partition(
            quantize(jnp.ones((4, 4), dtype=jnp.float32), presets.w8_per_channel)
        )
        with pytest.raises(PartitionedNodeError):
            _reconstruct_f32_deterministic(q_part_tr)

    @pytest.mark.parametrize(
        ("fmt", "row", "endpoints"),
        [
            (formats.get("uint2"), [0, 1, 3, 2, 0], 3),
            (formats.get("int3_narrow"), [-3, -2, 0, 3, -1], 2),
            (formats.get("fp4_e2m1fn"), [-6, -4, 0, 4, 6], 2),
            (formats.CodebookFormat("three", (-2.0, 0.0, 1.0)), [0, 1, 2, 1, 1], 2),
        ],
    )
    def test_saturation_counts_only_logical_endpoints_in_each_row(
        self, fmt: formats.Format, row: list[int], endpoints: int
    ) -> None:
        # In unsigned and indexed formats zero padding looks like an endpoint.
        symmetric = fmt.name != "uint2"
        encoding = Encoding(fmt, (ScaleLevel(Tensor(), "float32", symmetric),))
        q = QArray.from_parts(
            jnp.array([row, row[::-1]], dtype=fmt.native_dtype),
            jnp.ones((1, 1), dtype=jnp.float32),
            encoding,
            zero_point=None if symmetric else jnp.zeros((1, 1), dtype=jnp.uint2),
        )
        expected = endpoints / len(row)
        health = jax.jit(lambda table: quantizer_health(table, include_qarray=True))
        for table in (q, q.pack()):
            assert float(health(table)["saturation_fraction"]) == pytest.approx(
                expected
            )

    def test_opt_in_health_matches_for_packed_and_unpacked_codes(self) -> None:
        h_default = quantizer_health(
            {"q": quantize(jnp.ones((4, 4), dtype=jnp.float32), presets.w8_per_channel)}
        )
        assert h_default["per_leaf"] == {}

        # Construct QArrays with exact known saturation and scale extrema
        q_nf4 = QArray.from_parts(
            jnp.array(
                [[0, 15, 3, 7]], dtype=jnp.uint4
            ),  # 2/4 saturated at codebook bounds 0 and 15
            jnp.array([[2.0]], dtype=jnp.float32),
            Encoding(formats.get("nf4"), (ScaleLevel(Block(-1, 4), "float32", True),)),
        )
        q_nf4_packed = pack_tree(q_nf4)
        q_e8m0 = QArray.from_parts(
            jnp.zeros(
                (1, 32), dtype=jnp.float4_e2m1fn
            ),  # 0/32 saturated (max is +-6.0)
            jax.lax.bitcast_convert_type(
                jnp.zeros((1, 1), dtype=jnp.uint8), jnp.float8_e8m0fnu
            ),
            presets.mxfp4.encoding,
        )
        q_nv = quantize(jnp.full((1, 16), 10.0, dtype=jnp.float32), presets.nvfp4)
        q_empty = jax.vmap(lambda x: quantize(x, presets.a8_per_tensor))(
            jnp.zeros((0, 4), dtype=jnp.float32)
        )

        h_unpacked = jax.jit(lambda t: quantizer_health(t, include_qarray=True))(
            {"nf4": q_nf4, "mx": q_e8m0, "nv": q_nv, "empty": q_empty}
        )
        h_packed = quantizer_health(
            {
                "nf4": q_nf4_packed,
                "mx": q_e8m0,
                "nv": pack_tree(q_nv),
                "empty": q_empty,
            },
            include_qarray=True,
        )
        assert set(h_unpacked["per_leaf"]["nf4"].keys()) == {
            "scale_min",
            "scale_max",
            "scale_at_eps_fraction",
            "nonfinite_scale_count",
            "saturation_fraction",
        }
        assert float(h_unpacked["scale_min"]) == np.float32(2.0**-127)
        assert float(h_unpacked["scale_max"]) == pytest.approx(2.0)
        # Saturation: nf4 has 2/4, mx has 0/32, nv has 16/16 (uniform 10.0 saturates all 16 elements to +6.0) -> 18/52
        assert float(h_unpacked["saturation_fraction"]) == pytest.approx(18.0 / 52.0)
        assert float(h_packed["saturation_fraction"]) == pytest.approx(18.0 / 52.0)

        h_zero_only = quantizer_health({"empty": q_empty}, include_qarray=True)
        assert float(h_zero_only["saturation_fraction"]) == 0.0
        assert float(h_zero_only["per_leaf"]["empty"]["saturation_fraction"]) == 0.0

        with pytest.raises(TypeError, match="include_qarray must be a bool"):
            quantizer_health(q_nf4, include_qarray=1)  # ty: ignore[invalid-argument-type]
        with pytest.raises(TypeError, match="not a bare str"):
            quantizer_health(q_nf4, partition_axes="data")  # ty: ignore[invalid-argument-type]

    def test_host_health_weights_layouts_by_element_and_preserves_paths(self) -> None:
        enc = Encoding(formats.get("int4"), (ScaleLevel(Tensor(), "float32", True),))

        def row(n: int) -> QArray:
            codes = jnp.where(jnp.arange(17) < n, 7, 0).astype(jnp.int4)
            return QArray.from_parts(codes, jnp.ones((1,), jnp.float32), enc).pack()

        tables = {str(n): row(n) for n in range(18)}
        tables["data"] = QArray.from_parts(
            jnp.ones(33, jnp.int4), jnp.array([3.0], jnp.float32), enc
        )
        report = quantizer_health_host(tables, include_qarray=True)
        assert all(type(v) in (float, int) for v in jax.tree.leaves(report))
        assert report["scale_max"] == 3.0
        assert report["saturation_fraction"] == pytest.approx(
            sum(range(18)) / (18 * 17 + 33)
        )
        for n in range(18):
            assert report["per_leaf"][rf"\s{n}"][
                "saturation_fraction"
            ] == pytest.approx(n / 17)

    def test_frozen_statistics_count_toward_storage_and_stay_out_of_training(
        self,
    ) -> None:
        from lignax.calibrate import Histogram, estimate_scales
        from lignax.plan import explain, verify_plan_compatibility
        from lignax.ptq import (
            InputStats,
            damped_cholesky,
            factor_hessian,
            gptq,
            grid_brackets,
        )

        w = jax.random.normal(jax.random.key(7), (4, 8), dtype=jnp.float32)
        x_act = jax.random.normal(jax.random.key(8), (6, 8), dtype=jnp.float32)
        hist = Histogram.observe(x_act)
        cal = estimate_scales(w, presets.w4_per_channel)
        istats = InputStats.observe(x_act)
        chol, c_status = damped_cholesky(istats.hessian())
        del chol
        hf = factor_hessian(istats.hessian(), actorder=True)
        _, gptq_diag = gptq(w, hf, presets.w4_per_channel, return_info=True)
        brackets = grid_brackets(
            w,
            cal.encoding,
            scale=cal.scale,
            zero_point=cal.zero_point,
            global_scale=cal.global_scale,
        )

        stat_bundle = {
            "hist": hist,
            "rdiag": cal.diagnostics,
            "cal": cal,
            "istats": istats,
            "c_status": c_status,
            "hf": hf,
            "gptq_diag": gptq_diag,
            "brackets": brackets,
        }
        tree_with_stats = {"weight": w, "stats": stat_bundle}

        role_tree = lignax.roles(tree_with_stats)
        assert role_tree["weight"] is None
        stat_role_leaves = [
            leaf
            for leaf in jax.tree_util.tree_leaves(
                role_tree["stats"], is_leaf=lambda v: v is None or isinstance(v, str)
            )
            if leaf is not None
        ]
        assert len(stat_role_leaves) > 0
        assert all(r == "quant.frozen" for r in stat_role_leaves)

        tm = trainable_mask(tree_with_stats)
        dm = decay_mask(tree_with_stats)
        assert tm["weight"] is True and dm["weight"] is True
        assert all(v is False for v in jax.tree_util.tree_leaves(tm["stats"]))
        assert all(v is False for v in jax.tree_util.tree_leaves(dm["stats"]))

        tr_part, fr_part = partition(tree_with_stats)
        assert tr_part["weight"] is not None
        assert all(
            v is None
            for v in jax.tree_util.tree_leaves(
                tr_part["stats"], is_leaf=lambda x: x is None
            )
        )
        recombined = combine(tr_part, fr_part)
        np.testing.assert_array_equal(
            np.asarray(recombined["stats"]["istats"].xxt),
            np.asarray(istats.xxt),
        )

        # QuantPlan wildcard '**' matches 'weight' ONLY and skips all frozen stat arrays as non_float
        wildcard_plan = QuantPlan([Rule(pattern="**", spec=presets.w4_per_channel)])
        rep = explain(tree_with_stats, wildcard_plan)
        assert list(rep.matched.keys()) == ["weight"]
        assert any(p.startswith("stats.") for p in rep.skipped_non_float)

        prepared = prepare(tree_with_stats, wildcard_plan)
        assert isinstance(prepared["weight"], FakeQuantized)
        assert isinstance(prepared["stats"]["hist"], Histogram)
        verify_plan_compatibility(tree_with_stats, extract_manifest(convert(prepared)))

        # tree_nbytes still counts every array buffer inside frozen stat containers
        assert tree_nbytes(stat_bundle) > tree_nbytes(w)

    @pytest.mark.skipif(
        jax.device_count() < 4, reason="Requires 4 CPU devices for SPMD sharding test"
    )
    def test_spmd_quantizer_health_with_qarray(self) -> None:
        from jax.sharding import Mesh, NamedSharding
        from jax.sharding import PartitionSpec as P

        from lignax.calibrate import estimate_scales

        devices = np.array(jax.devices()[:4]).reshape(2, 2)
        mesh = Mesh(devices, ("dp", "tp"))
        w = jnp.linspace(-10.0, 10.0, 64, dtype=jnp.float32).reshape(8, 8)
        q_rep = estimate_scales(w, presets.w4_per_channel).quantize(
            w, presets.w4_per_channel
        )
        h_ref = quantizer_health({"q": q_rep}, include_qarray=True)

        q_sharded = QArray.from_parts(
            jax.device_put(q_rep.values, NamedSharding(mesh, P("tp", None))),
            jax.device_put(q_rep.scale, NamedSharding(mesh, P("tp", None))),
            q_rep.encoding,
        )

        @jax.shard_map(
            mesh=mesh,
            in_specs=(P("tp", None),),
            out_specs=P(),
        )
        def _shard_health(q_local: QArray) -> dict[str, jax.Array]:
            return quantizer_health(
                {"q": q_local}, include_qarray=True, partition_axes=("tp",)
            )

        host = quantizer_health_host({"q": q_sharded.pack()}, include_qarray=True)
        jax.tree.map(np.testing.assert_allclose, host, h_ref)
        h_spmd = _shard_health(q_sharded)
        assert float(h_spmd["scale_min"]) == pytest.approx(float(h_ref["scale_min"]))
        assert float(h_spmd["scale_max"]) == pytest.approx(float(h_ref["scale_max"]))
        assert float(h_spmd["saturation_fraction"]) == pytest.approx(
            float(h_ref["saturation_fraction"])
        )
