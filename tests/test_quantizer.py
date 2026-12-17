"""Layer 2 QAT quantizer and FakeQuantized node unit tests (zero Layer 3 imports)."""

from __future__ import annotations

import math
import operator

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
import pytest
from tests.conftest import assert_aux_data_allowed

from lignax import formats, presets
from lignax.errors import PartitionedNodeError
from lignax.quantizer import (
    DynamicQuantizer,
    FakeQuantized,
    LearnedQuantizer,
    StaticQuantizer,
)
from lignax.spec import (
    Block,
    Encoding,
    QSpec,
    ScaleLevel,
    Tensor,
    fixed,
    learned,
    per_channel_conv2d,
    per_channel_linear,
)


class TestQuantizerNodes:
    def test_dynamic_static_and_fake_quantized_pytree_contracts(self) -> None:
        # DynamicQuantizer
        dq = DynamicQuantizer(presets.w8_per_channel)
        children, _aux = jtu.tree_flatten_with_path(dq)
        assert children == []
        assert_aux_data_allowed(dq.spec)
        assert "DynamicQuantizer(" in repr(dq)
        x = jax.random.normal(jax.random.key(0), (4, 8), dtype=jnp.float32)
        out = dq(x, out_dtype=jnp.bfloat16)
        assert out.dtype == jnp.bfloat16

        # StaticQuantizer.from_parts (single-level symmetric, asymmetric, and two-level NVFP4)
        enc_sym = Encoding(
            formats.get("int8"), (ScaleLevel(Tensor(), "float32", True),)
        )
        sq_sym = StaticQuantizer.from_parts(
            jnp.ones((1, 1), dtype=jnp.float32),
            QSpec(enc_sym, fixed),
            target_shape=(4, 8),
        )
        sq_keys = [p[0].name for p, _ in jtu.tree_flatten_with_path(sq_sym)[0]]
        assert sq_keys == ["scale"]
        assert_aux_data_allowed(sq_sym.spec)
        assert "StaticQuantizer(" in repr(sq_sym)

        enc_asym = Encoding(
            formats.get("uint4"), (ScaleLevel(per_channel_linear(), "float32", False),)
        )
        sq_asym = StaticQuantizer.from_parts(
            jnp.ones((4, 1), dtype=jnp.float32),
            QSpec(enc_asym, fixed),
            zero_point=jnp.full((4, 1), 2, dtype=jnp.uint4),
            target_shape=(4, 8),
        )
        assert [p[0].name for p, _ in jtu.tree_flatten_with_path(sq_asym)[0]] == [
            "scale",
            "zero_point",
        ]
        assert sq_asym(x).shape == (4, 8)

        # Two-level NVFP4 StaticQuantizer
        sq_nv = StaticQuantizer.from_parts(
            jnp.ones((4, 1), dtype=jnp.float8_e4m3fn),
            QSpec(presets.nvfp4.encoding, fixed),
            global_scale=jnp.ones((1, 1), dtype=jnp.float32),
            target_shape=(4, 16),
        )
        assert [p[0].name for p, _ in jtu.tree_flatten_with_path(sq_nv)[0]] == [
            "scale",
            "global_scale",
        ]
        assert sq_nv(jnp.ones((4, 16), dtype=jnp.float32)).shape == (4, 16)

        # StaticQuantizer.from_parts validation errors
        with pytest.raises(ValueError, match="dtype mismatch"):
            StaticQuantizer.from_parts(
                jnp.ones((1, 1), dtype=jnp.float16), QSpec(enc_sym, fixed)
            )
        with pytest.raises(ValueError, match="shape mismatch"):
            StaticQuantizer.from_parts(
                jnp.ones((2, 1), dtype=jnp.float32),
                QSpec(enc_sym, fixed),
                target_shape=(4, 8),
            )
        with pytest.raises(ValueError, match="zero_point is required"):
            StaticQuantizer.from_parts(
                jnp.ones((4, 1), dtype=jnp.float32), QSpec(enc_asym, fixed)
            )
        with pytest.raises(ValueError, match="singleton dimensions"):
            StaticQuantizer.from_parts(
                jnp.ones((2, 1), dtype=jnp.float32), QSpec(enc_sym, fixed)
            )
        with pytest.raises(ValueError, match="incompatible with Channel"):
            StaticQuantizer.from_parts(
                jnp.ones((4, 2), dtype=jnp.float32),
                QSpec(presets.w8_per_channel.encoding, fixed),
            )
        with pytest.raises(ValueError, match="zero_point shape"):
            StaticQuantizer.from_parts(
                jnp.ones((4, 1), dtype=jnp.float32),
                QSpec(enc_asym, fixed),
                zero_point=jnp.zeros((2, 1), dtype=jnp.uint4),
            )
        with pytest.raises(ValueError, match="zero_point dtype"):
            StaticQuantizer.from_parts(
                jnp.ones((4, 1), dtype=jnp.float32),
                QSpec(enc_asym, fixed),
                zero_point=jnp.zeros((4, 1), dtype=jnp.int4),
            )
        with pytest.raises(ValueError, match="global_scale dtype"):
            StaticQuantizer.from_parts(
                jnp.ones((4, 1), dtype=jnp.float8_e4m3fn),
                QSpec(presets.nvfp4.encoding, fixed),
                global_scale=jnp.ones((1, 1), dtype=jnp.float16),
            )
        with pytest.raises(ValueError, match="global_scale shape"):
            StaticQuantizer.from_parts(
                jnp.ones((4, 1), dtype=jnp.float8_e4m3fn),
                QSpec(presets.nvfp4.encoding, fixed),
                global_scale=jnp.ones((2, 1), dtype=jnp.float32),
            )
        with pytest.raises(ValueError, match="zero_point must be None"):
            StaticQuantizer.from_parts(
                jnp.ones((1, 1), dtype=jnp.float32),
                QSpec(enc_sym, fixed),
                zero_point=jnp.zeros((1, 1), dtype=jnp.int8),
            )
        with pytest.raises(ValueError, match="global_scale must be None"):
            StaticQuantizer.from_parts(
                jnp.ones((1, 1), dtype=jnp.float32),
                QSpec(enc_sym, fixed),
                global_scale=jnp.ones((1, 1), dtype=jnp.float32),
            )

        # PartitionedNodeError on direct StaticQuantizer.__call__
        sq_part = StaticQuantizer(
            scale=None, zero_point=None, global_scale=None, spec=QSpec(enc_sym, fixed)
        )
        with pytest.raises(PartitionedNodeError) as exc_info:
            sq_part(x)
        assert exc_info.value.node_type == "StaticQuantizer"
        assert exc_info.value.missing_fields == ("scale",)

        # FakeQuantized invariants, GetAttrKey, repr, and arithmetic/array TypeErrors
        assert not hasattr(DynamicQuantizer, "__jax_array__")
        assert not hasattr(StaticQuantizer, "__jax_array__")
        assert not hasattr(LearnedQuantizer, "__jax_array__")
        fq = FakeQuantized(weight=x, quantizer=dq, compute_dtype="bfloat16")
        assert [p[0].name for p, _ in jtu.tree_flatten_with_path(fq)[0]] == ["weight"]
        fq_sq = FakeQuantized(weight=x.astype(jnp.bfloat16), quantizer=sq_sym)
        assert fq_sq.compute_dtype == "bfloat16"
        assert FakeQuantized(weight=None, quantizer=None).compute_dtype == "float32"
        assert (
            FakeQuantized(
                weight=x.astype(jnp.bfloat16), quantizer=sq_sym, compute_dtype=""
            ).compute_dtype
            == ""
        )
        assert [p[0].name for p, _ in jtu.tree_flatten_with_path(fq_sq)[0]] == [
            "weight",
            "quantizer",
        ]
        assert_aux_data_allowed(fq.compute_dtype)
        assert not hasattr(FakeQuantized, "__jax_array__")
        assert "FakeQuantized(" in repr(fq)
        assert "FakeQuantized(" in repr(
            FakeQuantized(weight=None, quantizer=None, compute_dtype="float32")
        )

        for op in (
            operator.add,
            operator.sub,
            operator.mul,
            operator.matmul,
            operator.truediv,
        ):
            with pytest.raises(TypeError, match="FakeQuantized"):
                op(fq, 1.0)
            with pytest.raises(TypeError, match="FakeQuantized"):
                op(1.0, fq)
        with pytest.raises(TypeError, match="FakeQuantized"):
            _ = -fq
        with pytest.raises(TypeError, match="FakeQuantized"):
            np.asarray(fq)

    def test_learned_quantizer_init_zero_slices_and_empty_batch(self) -> None:
        # Symmetric with one all-zero channel -> zero_init_scale / qmax
        spec_sym = QSpec(
            Encoding(
                formats.get("int4_narrow"),
                (ScaleLevel(per_channel_linear(), "float32", True),),
            ),
            learned(zero_init_scale=0.07),
        )
        ex = jnp.array(
            [[0.0, 0.0, 0.0, 0.0], [1.4, -0.7, 0.0, 0.35]], dtype=jnp.float32
        )
        lq = LearnedQuantizer.init(spec_sym, ex)
        assert [p[0].name for p, _ in jtu.tree_flatten_with_path(lq)[0]] == [
            "base_scale",
            "raw_scale",
        ]
        assert_aux_data_allowed(lq.spec)
        np.testing.assert_allclose(
            np.asarray(lq.base_scale),
            np.array([[0.01], [0.2]], dtype=np.float32),
            atol=1e-6,
        )
        np.testing.assert_array_equal(
            np.asarray(lq.raw_scale), np.ones((2, 1), dtype=jnp.float32)
        )
        # Step-0 output on all-zero row is exact 0.0
        np.testing.assert_array_equal(
            np.asarray(lq(ex)[0]), np.zeros((4,), dtype=jnp.float32)
        )
        # A nonempty range can have an unrepresentably small quotient. It
        # uses the scale floor, never the deliberately wider zero initializer.
        tiny = jnp.finfo(jnp.float32).tiny
        small = jnp.array([[tiny, 0.0]], dtype=jnp.float32)
        lower = jax.jit(lambda x: LearnedQuantizer.init(spec_sym, x))(small)
        np.testing.assert_array_equal(lower.base_scale, np.float32(spec_sym.eps))

        # Asymmetric unsigned with zero slice -> centered zp_init == round((0 + 15)/2) == 8
        spec_u4 = QSpec(
            Encoding(
                formats.get("uint4"),
                (ScaleLevel(per_channel_linear(), "float32", False),),
            ),
            learned(zero_init_scale=0.15),
        )
        lq_u4 = LearnedQuantizer.init(spec_u4, ex)
        lower_u4 = LearnedQuantizer.init(spec_u4, small)
        np.testing.assert_array_equal(lower_u4.base_scale, np.float32(spec_u4.eps))
        np.testing.assert_array_equal(lower_u4.zero_point(), 0)
        assert [p[0].name for p, _ in jtu.tree_flatten_with_path(lq_u4)[0]] == [
            "base_scale",
            "raw_scale",
            "raw_zero_point",
        ]
        assert float(lq_u4.base_scale[0, 0]) == pytest.approx(0.15 / 15.0)
        zp0 = lq_u4.zero_point()
        assert zp0 is not None
        assert float(zp0[0, 0]) == 8.0

        # Asymmetric signed with zero slice -> centered zp_init == 0
        spec_i4_asym = QSpec(
            Encoding(
                formats.get("int4"),
                (ScaleLevel(per_channel_linear(), "float32", False),),
            ),
            learned(zero_init_scale=0.15),
        )
        lq_i4 = LearnedQuantizer.init(spec_i4_asym, ex)
        zp_i4 = lq_i4.zero_point()
        assert zp_i4 is not None
        assert float(zp_i4[0, 0]) == 0.0

        # Empty unreduced batch axis x.size == 0 does not divide by zero
        empty_x = jnp.zeros((0, 2, 4), dtype=jnp.float32)
        out_empty = lq(empty_x)
        assert out_empty.shape == (0, 2, 4)

        # PartitionedNodeError on missing base_scale
        lq_part = LearnedQuantizer(
            base_scale=None, raw_scale=lq.raw_scale, raw_zero_point=None, spec=spec_sym
        )
        with pytest.raises(PartitionedNodeError) as exc_info:
            lq_part(ex)
        assert exc_info.value.node_type == "LearnedQuantizer"
        assert exc_info.value.missing_fields == ("base_scale",)

    def test_small_normalized_scale_stays_positive_and_can_recover(self) -> None:
        spec = QSpec(presets.a8_per_tensor.encoding, learned(), eps=1e-25)

        def objective(raw):
            quantizer = LearnedQuantizer(jnp.float32(1e-23), raw, None, spec)
            return -quantizer.scale()

        value, grad = jax.jit(jax.value_and_grad(objective))(jnp.float32(-1))
        assert -value == np.finfo(np.float32).tiny
        assert grad == np.float32(-1e-23)

    @pytest.mark.parametrize("name", ["int4", "int8_narrow"])
    def test_signed_zero_point_midpoints_preserve_fp32_rounding(self, name):
        fmt = formats.get(name)
        level = ScaleLevel(per_channel_linear(), symmetric=False)
        spec = QSpec(Encoding(fmt, (level,)), learned())
        span = np.float32(fmt.qmax - fmt.qmin)
        mid = (np.arange(int(span), dtype=np.float32) + 0.5) / span
        raw = np.concatenate((np.nextafter(mid, 0), mid, np.nextafter(mid, 1)))[:, None]
        offset = np.multiply(raw, span, dtype=np.float32)
        expected = np.rint(np.float32(fmt.qmin) + offset)
        ones = jnp.ones(raw.shape, dtype=jnp.float32)
        q = LearnedQuantizer(ones, ones, jnp.asarray(raw), spec)

        np.testing.assert_array_equal(q.zero_point(), expected)
        np.testing.assert_array_equal(jax.jit(LearnedQuantizer.zero_point)(q), expected)
        grad = jax.jit(jax.grad(lambda q: q.zero_point().sum()))(q)
        np.testing.assert_array_equal(grad.raw_zero_point, span)

    def test_learned_quantizer_ste_recovery_grad_scale_and_input_only_jvp(self) -> None:
        # 1. inward_clip recovery from u <= eps without negative-trench drift
        spec_lsq = QSpec(
            Encoding(
                formats.get("int4_narrow"), (ScaleLevel(Tensor(), "float32", True),)
            ),
            learned(grad_scale="lsq"),
            eps=1e-4,
        )
        x = jnp.array([[2.0, -2.0, 2.0, -2.0]], dtype=jnp.float32)
        lq = LearnedQuantizer.init(spec_lsq, x)
        # Force raw_scale below eps (tiny effective scale -> |x| >> s * qmax -> loss wants scale to GROW, g < 0)
        lq_low = LearnedQuantizer(
            base_scale=lq.base_scale,
            raw_scale=jnp.array([[1e-5]], dtype=jnp.float32),
            raw_zero_point=None,
            spec=spec_lsq,
        )

        def _mse(q: LearnedQuantizer) -> jax.Array:
            return jnp.mean((q(x) - x) ** 2)

        grad_low = jax.grad(_mse)(lq_low)
        # Gradient wrt raw_scale must be strictly negative (pushing raw_scale UPWARD out of floor)
        assert float(grad_low.raw_scale[0, 0]) < 0.0

        # Force target to shrink scale while already at floor -> g >= 0 must be zeroed (no negative trench drift)
        def _shrink(q: LearnedQuantizer) -> jax.Array:
            return jnp.sum(q.scale())

        grad_shrink = jax.grad(_shrink)(lq_low)
        assert float(grad_shrink.raw_scale[0, 0]) == 0.0

        # 2. Equal grad_scale ("lsq" and float) applied to BOTH raw_scale and raw_zero_point
        spec_asym_none = QSpec(
            Encoding(formats.get("uint4"), (ScaleLevel(Tensor(), "float32", False),)),
            learned(grad_scale=None),
        )
        spec_asym_lsq = QSpec(
            Encoding(formats.get("uint4"), (ScaleLevel(Tensor(), "float32", False),)),
            learned(grad_scale="lsq"),
        )
        spec_asym_const = QSpec(
            Encoding(formats.get("uint4"), (ScaleLevel(Tensor(), "float32", False),)),
            learned(grad_scale=0.25),
        )
        x_a = jnp.array([[-3.0, -1.0, 2.0, 10.0]], dtype=jnp.float32)
        q_none = LearnedQuantizer.init(spec_asym_none, x_a)
        # Put raw_zero_point at boundary 0.0 to also verify inward_clip recovery
        q_none = LearnedQuantizer(
            base_scale=q_none.base_scale,
            raw_scale=jnp.array([[0.5]], dtype=jnp.float32),
            raw_zero_point=jnp.array([[0.0]], dtype=jnp.float32),
            spec=spec_asym_none,
        )
        q_lsq = LearnedQuantizer(
            q_none.base_scale, q_none.raw_scale, q_none.raw_zero_point, spec_asym_lsq
        )
        q_const = LearnedQuantizer(
            q_none.base_scale, q_none.raw_scale, q_none.raw_zero_point, spec_asym_const
        )

        def _asym_loss(q: LearnedQuantizer) -> jax.Array:
            return jnp.sum((q(x_a) - x_a) ** 2)

        g_none = jax.grad(_asym_loss)(q_none)
        g_lsq = jax.grad(_asym_loss)(q_lsq)
        g_const = jax.grad(_asym_loss)(q_const)

        # At raw_zero_point == 0.0, negative outlier -3.0 wants zp to grow (g < 0 -> passes through inward_clip!)
        assert float(g_none.raw_zero_point[0, 0]) < 0.0
        lsq_factor = 1.0 / math.sqrt(x_a.size * formats.get("uint4").qmax)
        np.testing.assert_allclose(
            np.asarray(g_lsq.raw_scale),
            np.asarray(g_none.raw_scale) * lsq_factor,
            rtol=1e-5,
        )
        np.testing.assert_allclose(
            np.asarray(g_lsq.raw_zero_point),
            np.asarray(g_none.raw_zero_point) * lsq_factor,
            rtol=1e-5,
        )
        np.testing.assert_allclose(
            np.asarray(g_const.raw_scale),
            np.asarray(g_none.raw_scale) * 0.25,
            rtol=1e-5,
        )
        np.testing.assert_allclose(
            np.asarray(g_const.raw_zero_point),
            np.asarray(g_none.raw_zero_point) * 0.25,
            rtol=1e-5,
        )

        # 3. vmap and vjp over LearnedQuantizer
        q_batch = jax.vmap(lambda v: LearnedQuantizer.init(spec_asym_lsq, v))(
            jnp.stack([x_a, x_a * 2.0])
        )
        grads_v = jax.vmap(jax.grad(_asym_loss))(q_batch)
        assert grads_v.raw_scale.shape == (2, 1, 1)

        # A scale shared across mapped rows sees the whole group's count.
        # Repeating this loss four times multiplies the LSQ gradient by sqrt(4).
        batch = jnp.stack([x_a] * 4)

        def shared_loss(q):
            values = jax.vmap(lambda row: q(row, n_group=batch.size))(batch)
            return jnp.sum((values - batch) ** 2)

        shared = jax.jit(jax.grad(shared_loss))(q_lsq)
        for actual, single in (
            (shared.raw_scale, g_lsq.raw_scale),
            (shared.raw_zero_point, g_lsq.raw_zero_point),
        ):
            np.testing.assert_allclose(actual, 2 * single, rtol=1e-5)

        # 4. Input-only jax.jvp with closed-over LearnedQuantizer state (eager and jit)
        y_jvp, dy_jvp = jax.jvp(lambda v: q_lsq(v), (x_a,), (jnp.ones_like(x_a),))
        assert y_jvp.shape == x_a.shape and dy_jvp.shape == x_a.shape
        y_jvp_jit, dy_jvp_jit = jax.jit(
            lambda v, dv: jax.jvp(lambda z: q_lsq(z), (v,), (dv,))
        )(x_a, jnp.ones_like(x_a))
        np.testing.assert_allclose(np.asarray(y_jvp_jit), np.asarray(y_jvp))
        np.testing.assert_allclose(np.asarray(dy_jvp_jit), np.asarray(dy_jvp))

        # 5. Block LearnedQuantizer works & 0D Tensor LearnedQuantizer works
        spec_blk = QSpec(
            Encoding(
                formats.get("int4_narrow"), (ScaleLevel(Block(-1, 4), "float32", True),)
            ),
            learned(),
        )
        lq_blk = LearnedQuantizer.init(spec_blk, jnp.ones((2, 8), dtype=jnp.float32))
        assert lq_blk.raw_scale.shape == (2, 2)
        assert lq_blk(jnp.ones((2, 8), dtype=jnp.float32)).shape == (2, 8)

        spec_0d_sym = QSpec(
            Encoding(
                formats.get("int4_narrow"), (ScaleLevel(Tensor(), "float32", True),)
            ),
            learned(),
        )
        lq_0d_sym = LearnedQuantizer.init(spec_0d_sym, jnp.float32(2.0))
        assert lq_0d_sym(jnp.float32(1.5)).shape == ()

        spec_0d_asym = QSpec(
            Encoding(formats.get("uint4"), (ScaleLevel(Tensor(), "float32", False),)),
            learned(),
        )
        lq_0d_asym = LearnedQuantizer.init(spec_0d_asym, jnp.float32(2.0))
        assert lq_0d_asym(jnp.float32(1.5)).shape == ()

        # Error guards on LearnedQuantizer.init, StaticQuantizer, and FakeQuantized integrity
        with pytest.raises(ValueError, match="range=Learned"):
            LearnedQuantizer.init(
                presets.w8_per_channel, jnp.ones((4, 4), dtype=jnp.float32)
            )
        with pytest.raises(TypeError, match="real floating"):
            LearnedQuantizer.init(spec_blk, jnp.ones((2, 8), dtype=jnp.int32))
        with pytest.raises(TypeError, match="real floating"):
            lq_blk(jnp.ones((2, 8), dtype=jnp.int32))

        sq_ch = StaticQuantizer.from_parts(
            jnp.ones((4, 1), dtype=jnp.float32),
            QSpec(presets.w8_per_channel.encoding, fixed),
            target_shape=(4, 8),
        )
        # Rank-mismatched broadcast (3D batch over 2D Channel scale) falls back cleanly to Layer 1
        assert sq_ch(jnp.ones((2, 4, 8), dtype=jnp.float32)).shape == (2, 4, 8)
        with pytest.raises(TypeError, match="real floating"):
            sq_ch(jnp.ones((4, 8), dtype=jnp.int32))

        # Two-level StaticQuantizer.from_parts validation errors & missing global_scale PartitionedNodeError
        with pytest.raises(ValueError, match="global_scale is required"):
            StaticQuantizer.from_parts(
                jnp.ones((4, 1), dtype=jnp.float8_e4m3fn),
                QSpec(presets.nvfp4.encoding, fixed),
            )
        sq_nv_missing = StaticQuantizer(
            scale=jnp.ones((4, 1), dtype=jnp.float8_e4m3fn),
            zero_point=None,
            global_scale=None,
            spec=QSpec(presets.nvfp4.encoding, fixed),
        )
        with pytest.raises(PartitionedNodeError) as sq_nv_exc:
            sq_nv_missing(jnp.ones((4, 16), dtype=jnp.float32))
        assert sq_nv_exc.value.missing_fields == ("global_scale",)

        # FakeQuantized missing weight/quantizer raises PartitionedNodeError
        fq_missing = FakeQuantized(weight=None, quantizer=None, compute_dtype="float32")
        with pytest.raises(PartitionedNodeError) as fq_exc:
            fq_missing._check_integrity(path="w")
        assert fq_exc.value.missing_fields == ("weight", "quantizer")

        # inward_clip upper-bound recovery from 1.0 and outward zeroing at 0.0 & 1.0
        q_hi = LearnedQuantizer(
            base_scale=q_none.base_scale,
            raw_scale=jnp.array([[0.5]], dtype=jnp.float32),
            raw_zero_point=jnp.array([[1.0]], dtype=jnp.float32),
            spec=spec_asym_none,
        )
        # Positive outlier +20.0 at zp=15 wants zp to shrink (g > 0 -> passes downward from 1.0)
        g_hi_in = jax.grad(
            lambda q: jnp.sum((q(jnp.array([[20.0]], dtype=jnp.float32)) - 20.0) ** 2)
        )(q_hi)
        assert float(g_hi_in.raw_zero_point[0, 0]) > 0.0
        # Pushing zp upward past 1.0 (g < 0) or downward past 0.0 (g > 0) is blocked (zero gradient)
        assert (
            float(
                jax.grad(lambda q: -jnp.sum(q.zero_point()))(q_hi).raw_zero_point[0, 0]
            )
            == 0.0
        )
        assert (
            float(
                jax.grad(lambda q: jnp.sum(q.zero_point()))(q_none).raw_zero_point[0, 0]
            )
            == 0.0
        )

        # Incompatible call shapes raise ValueError rather than ZeroDivisionError
        lq_ch = LearnedQuantizer.init(
            presets.w4_per_channel, jnp.ones((4, 8), dtype=jnp.float32)
        )
        with pytest.raises(ValueError, match="not broadcast-compatible"):
            lq_ch(jnp.ones((1, 2), dtype=jnp.float32))
        lq_empty_ch = LearnedQuantizer.init(
            presets.w4_per_channel, jnp.zeros((0, 4), dtype=jnp.float32)
        )
        with pytest.raises(ValueError, match="broadcast"):
            lq_empty_ch(jnp.ones((2, 4), dtype=jnp.float32))

    def test_v012_activation_presets_from_range_and_n_group(self) -> None:
        # 1. Activation presets use full-range int8
        for p in (
            presets.a8_dynamic_per_token,
            presets.a8_static_per_tensor,
            presets.a8_learned_per_tensor,
        ):
            assert p.encoding.format == formats.get("int8")

        # 2. StaticQuantizer.from_range: 0D scalar for Tensor(), zero-inclusive, degenerate zero floor
        sq_sym = StaticQuantizer.from_range(
            jnp.float32(1.0), jnp.float32(2.0), presets.a8_static_per_tensor
        )
        assert sq_sym.scale.shape == ()
        assert sq_sym.zero_point is None
        assert float(sq_sym.scale) == pytest.approx(2.0 / 127.0)

        sq_zero = StaticQuantizer.from_range(
            jnp.float32(0.0), jnp.float32(0.0), presets.a8_static_per_tensor
        )
        assert sq_zero.scale.shape == ()
        assert float(sq_zero.scale) == pytest.approx(1.0)

        sq_tiny = StaticQuantizer.from_range(
            jnp.float32(-1e-9), jnp.float32(1e-9), presets.a8_static_per_tensor
        )
        assert sq_tiny.scale.shape == ()
        assert float(sq_tiny.scale) == pytest.approx(presets.a8_static_per_tensor.eps)

        spec_u8_static = QSpec(
            Encoding(formats.get("uint8"), (ScaleLevel(Tensor(), "float32", False),)),
            fixed,
        )
        # Positive-only range [2.0, 4.0] must be clamped to include 0 -> [0.0, 4.0], zp = 0
        sq_asym = StaticQuantizer.from_range(
            jnp.float32(2.0), jnp.float32(4.0), spec_u8_static
        )
        assert sq_asym.scale.shape == ()
        assert sq_asym.zero_point is not None and sq_asym.zero_point.shape == ()
        assert float(sq_asym.scale) == pytest.approx(4.0 / 255.0)
        assert int(sq_asym.zero_point) == 0

        # 3. LearnedQuantizer.from_range: 0D scalar for Tensor(), centered zp on degenerate zero
        spec_u8_learned = QSpec(
            Encoding(formats.get("uint8"), (ScaleLevel(Tensor(), "float32", False),)),
            learned(zero_init_scale=0.255),
        )
        lq_zero = LearnedQuantizer.from_range(
            jnp.float32(0.0), jnp.float32(0.0), spec_u8_learned
        )
        assert lq_zero.base_scale.shape == ()
        assert lq_zero.raw_scale.shape == ()
        assert lq_zero.raw_zero_point is not None and lq_zero.raw_zero_point.shape == ()
        assert float(lq_zero.base_scale) == pytest.approx(0.255 / 255.0)
        assert float(lq_zero.zero_point()) == pytest.approx(128.0)

        lq_act = LearnedQuantizer.from_range(
            jnp.float32(-2.0), jnp.float32(2.0), presets.a8_learned_per_tensor
        )
        assert lq_act.base_scale.shape == ()
        assert lq_act.raw_scale.shape == ()

        # 4. LearnedQuantizer.__call__(..., n_group=...) matches analytical LSQ grad scale & supports symbolic shapes
        spec_lsq = QSpec(
            presets.a8_learned_per_tensor.encoding, learned(grad_scale="lsq")
        )
        lq_lsq = LearnedQuantizer.from_range(
            jnp.float32(-2.0), jnp.float32(2.0), spec_lsq
        )
        x = jnp.array([[1.5, -1.5, 0.5, -0.5]], dtype=jnp.float32)
        g_auto = jax.grad(lambda q: jnp.sum((q(x) - x) ** 2))(lq_lsq).raw_scale
        g_ng4 = jax.grad(lambda q: jnp.sum((q(x, n_group=4) - x) ** 2))(
            lq_lsq
        ).raw_scale
        g_ng16 = jax.grad(lambda q: jnp.sum((q(x, n_group=16) - x) ** 2))(
            lq_lsq
        ).raw_scale
        np.testing.assert_allclose(np.asarray(g_auto), np.asarray(g_ng4), rtol=1e-6)
        # n_group=16 vs 4 halves 1/sqrt(n_group * qmax)
        np.testing.assert_allclose(
            np.asarray(g_ng16), np.asarray(g_ng4) * 0.5, rtol=1e-6
        )

        sym_sds = jax.ShapeDtypeStruct(jax.export.symbolic_shape("B, 4"), jnp.float32)
        sym_jaxpr = jax.make_jaxpr(lambda q, v: q(v, n_group=16))(lq_lsq, sym_sds)
        assert sym_jaxpr is not None
        with pytest.raises(ValueError, match="n_group"):
            jax.make_jaxpr(lambda q, v: q(v))(lq_lsq, sym_sds)
        with pytest.raises(ValueError, match="positive int"):
            lq_lsq(x, n_group=0)
        with pytest.raises(ValueError, match="positive int"):
            lq_lsq(x, n_group=True)  # ty: ignore[invalid-argument-type]

    def test_from_range_validation_and_two_level_parity(self) -> None:
        # StaticQuantizer.from_range & LearnedQuantizer.from_range reject concrete non-finite or inverted ranges
        for cls in (StaticQuantizer, LearnedQuantizer):
            for bad_min, bad_max, pat in (
                (jnp.float32(jnp.nan), jnp.float32(1.0), "finite"),
                (jnp.float32(-1.0), jnp.float32(jnp.inf), "finite"),
                (jnp.float32(2.0), jnp.float32(-1.0), "r_min must be <= r_max"),
            ):
                with pytest.raises(ValueError, match=pat):
                    cls.from_range(bad_min, bad_max, presets.a8_learned_per_tensor)

        # StaticQuantizer.from_range handles 0D Tensor() scales and single-level MXFP4 E8M0
        sq_0d = StaticQuantizer.from_range(
            jnp.float32(-2.0), jnp.float32(2.0), presets.a8_per_tensor
        )
        assert sq_0d.scale.shape == ()
        assert sq_0d.spec.range == fixed

        sq_mx = StaticQuantizer.from_range(
            jnp.array([[-6.0], [0.0]], dtype=jnp.float32),
            jnp.array([[6.0], [2.0**-126]], dtype=jnp.float32),
            presets.mxfp4,
        )
        assert sq_mx.scale.dtype == jnp.dtype("float8_e8m0fnu")
        assert float(sq_mx.scale.astype(jnp.float32)[0, 0]) == 1.0
        assert float(sq_mx.scale.astype(jnp.float32)[1, 0]) == np.float32(2.0**-127)

        # LearnedQuantizer.from_range zero-span asymmetric uses zero_init_scale / span + centered zero_point
        spec_asym_l = QSpec(
            Encoding(formats.get("uint8"), (ScaleLevel(Tensor(), "float32", False),)),
            learned(init="minmax", zero_init_scale=0.51),
        )
        lq_zero = LearnedQuantizer.from_range(
            jnp.float32(0.0), jnp.float32(0.0), spec_asym_l
        )
        assert float(lq_zero.base_scale) == pytest.approx(0.51 / 255.0)
        assert lq_zero.raw_zero_point is not None
        assert float(lq_zero.raw_zero_point) == pytest.approx(128.0 / 255.0)

    def test_static_quantizer_validate_scale_structure_and_dynamic_integrity(
        self,
    ) -> None:
        enc_tensor_sym = presets.a8_static_per_tensor.encoding
        enc_tensor_asym = Encoding(
            formats.get("uint8"), (ScaleLevel(Tensor(), "float32", False),)
        )
        enc_chan = presets.w4_per_channel.encoding
        enc_conv_chan = Encoding(
            formats.get("int8"),
            (ScaleLevel(per_channel_conv2d(), "float32", True),),
        )
        enc_blk = presets.mxfp4.encoding
        enc_2lvl = presets.nvfp4.encoding
        enc_2lvl_2d = presets.nvfp4_2d.encoding

        # Valid shapes (including asymmetric & 2-level manifest-only calls with zero_point=None, global_scale=None)
        StaticQuantizer.validate_scale_structure(enc_tensor_sym, ())
        StaticQuantizer.validate_scale_structure(enc_tensor_sym, (1, 1))
        StaticQuantizer.validate_scale_structure(enc_tensor_asym, ())
        StaticQuantizer.validate_scale_structure(
            enc_tensor_asym, (), zero_point=jnp.uint8(128)
        )
        StaticQuantizer.validate_scale_structure(enc_chan, (8, 1))
        StaticQuantizer.validate_scale_structure(enc_conv_chan, (16, 1, 1, 1))
        StaticQuantizer.validate_scale_structure(enc_blk, (8, 2))
        StaticQuantizer.validate_scale_structure(enc_2lvl, (8, 2))
        StaticQuantizer.validate_scale_structure(enc_2lvl_2d, (4, 2))
        StaticQuantizer.validate_scale_structure(
            enc_2lvl, (8, 2), global_scale=jnp.ones((1, 1), dtype=jnp.float32)
        )

        # Fail-closed errors on invalid arguments and shape mismatches
        with pytest.raises(ValueError, match="encoding must be an Encoding"):
            StaticQuantizer.validate_scale_structure("bad", ())  # ty: ignore[invalid-argument-type]
        for bad_shape in ([1, 1], (-1,), (True,)):
            with pytest.raises(ValueError, match="scale_shape"):
                StaticQuantizer.validate_scale_structure(enc_tensor_sym, bad_shape)  # ty: ignore[invalid-argument-type]
        with pytest.raises(TypeError, match="zero_point"):
            StaticQuantizer.validate_scale_structure(
                enc_tensor_asym,
                (),
                zero_point="bad",  # ty: ignore[invalid-argument-type]
            )
        with pytest.raises(TypeError, match="global_scale"):
            StaticQuantizer.validate_scale_structure(
                enc_2lvl,
                (8, 2),
                global_scale=1.0,  # ty: ignore[invalid-argument-type]
            )
        with pytest.raises(ValueError, match="zero_point must be None"):
            StaticQuantizer.validate_scale_structure(
                enc_tensor_sym, (), zero_point=jnp.int8(0)
            )
        with pytest.raises(ValueError, match="zero_point shape"):
            StaticQuantizer.validate_scale_structure(
                enc_tensor_asym, (1, 1), zero_point=jnp.zeros((2, 1), dtype=jnp.uint8)
            )
        with pytest.raises(ValueError, match="global_scale must be None"):
            StaticQuantizer.validate_scale_structure(
                enc_tensor_sym, (), global_scale=jnp.float32(1.0)
            )
        with pytest.raises(ValueError, match="singleton dimensions"):
            StaticQuantizer.validate_scale_structure(
                enc_2lvl, (8, 2), global_scale=jnp.ones((2, 1), dtype=jnp.float32)
            )
        with pytest.raises(ValueError, match="global_scale rank"):
            StaticQuantizer.validate_scale_structure(
                enc_2lvl,
                (8, 2),
                global_scale=jnp.ones((1, 1, 1), dtype=jnp.float32),
            )
        with pytest.raises(ValueError, match="singleton dimensions for Tensor"):
            StaticQuantizer.validate_scale_structure(enc_tensor_sym, (4, 1))
        with pytest.raises(ValueError, match="incompatible with Channel"):
            StaticQuantizer.validate_scale_structure(enc_chan, (4, 2))
        with pytest.raises(ValueError, match="incompatible with Channel"):
            StaticQuantizer.validate_scale_structure(enc_conv_chan, (16, 2, 1, 1))
        with pytest.raises(ValueError, match=">= 1 block along Block axis"):
            StaticQuantizer.validate_scale_structure(enc_blk, (8, 0))
        for zero_2d_shape in ((0, 2), (4, 0), (0, 0)):
            with pytest.raises(ValueError, match=">= 1 block along Block2D axes"):
                StaticQuantizer.validate_scale_structure(enc_2lvl_2d, zero_2d_shape)

        # DynamicQuantizer._check_integrity & FakeQuantized wrapping broken DynamicQuantizer
        dq_ok = DynamicQuantizer(presets.a8_dynamic_per_token)
        dq_ok._check_integrity(path="act.q")
        dq_broken = DynamicQuantizer(None)  # ty: ignore[invalid-argument-type]
        with pytest.raises(PartitionedNodeError) as exc_dq:
            dq_broken._check_integrity(path="act.q")
        assert exc_dq.value.path == "act.q" and exc_dq.value.missing_fields == ("spec",)

        fq_broken_dq = FakeQuantized(
            jnp.ones((4, 8), dtype=jnp.float32), dq_broken, "float32"
        )
        with pytest.raises(PartitionedNodeError) as exc_fq:
            fq_broken_dq._check_integrity(path="lin.w")
        assert exc_fq.value.path == "lin.w.quantizer"

    def test_static_quantizer_from_range_threads_e8m0_ceil(self) -> None:
        from dataclasses import replace

        from lignax.spec import AbsMax

        mxfp8_ceil = replace(presets.mxfp8, range=AbsMax("ceil"))
        r_min = jnp.array([[-450.0]], dtype=jnp.float32)
        r_max = jnp.array([[450.0]], dtype=jnp.float32)
        sq_floor = StaticQuantizer.from_range(r_min, r_max, presets.mxfp8)
        sq_ceil = StaticQuantizer.from_range(r_min, r_max, mxfp8_ceil)
        assert float(sq_floor.scale.astype(jnp.float32)[0, 0]) == 1.0
        assert float(sq_ceil.scale.astype(jnp.float32)[0, 0]) == 2.0
