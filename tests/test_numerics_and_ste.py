"""Layer 1 numerics, ONNX parity, rounding, autodiff, and microscaling tests."""

from __future__ import annotations

import enum
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.typing import DTypeLike
from tests.conftest import (
    assert_aux_data_allowed,
    ref_onnx_dequantize_linear,
    ref_onnx_quantize_linear,
)
from tests.conftest import (
    assert_bitwise_equal as _assert_f32_bitwise_equal,
)

from lignax import formats, presets
from lignax.formats import Format
from lignax.numerics import (
    dequantize,
    fake_quant,
    quantize_raw,
    representable_range,
    scales_from_range,
)
from lignax.rounding import (
    GradientEstimator,
    _grad_scale,
    _hard_clip,
    _ste_box_bound,
    _ste_decoupled,
    _ste_lower_bound,
    round_to,
    ste_clipped,
    ste_identity,
)
from lignax.spec import (
    Block,
    Channel,
    Encoding,
    Learned,
    QSpec,
    ScaleLevel,
    Tensor,
    absmax,
    fixed,
    learned,
    minmax,
    per_channel_conv2d,
    per_channel_linear,
    per_token,
    storage_bits,
)


def _custom_scale_equivariant_estimator(
    x_f32: jax.Array,
    scale: jax.Array,
    zp_f32: jax.Array | None,
    format: Format,
    rounding: str,
    key: jax.Array | None,
    out_dtype: DTypeLike,
    *,
    global_scale: jax.Array | None = None,
) -> jax.Array:
    del zp_f32, format, rounding, key, global_scale
    return (x_f32 * jnp.float32(0.0) + jnp.float32(2.0) * scale).astype(out_dtype)


def _custom_top_level_estimator(
    x_f32: jax.Array,
    scale: jax.Array,
    zp_f32: jax.Array | None,
    format: Format,
    rounding: str,
    key: jax.Array | None,
    out_dtype: object,
    *,
    global_scale: jax.Array | None = None,
) -> jax.Array:
    del scale, zp_f32, format, rounding, key, out_dtype, global_scale
    return x_f32


@pytest.mark.parametrize("rounding", ["nearest", "floor", "stochastic"])
def test_codebook_codes_preserve_rounding_ties_and_nan(rounding):
    fmt = formats.CodebookFormat("odd", (-3.0, -1.0, 1.0, 2.0, 4.0))
    spec = QSpec(
        Encoding(fmt, (ScaleLevel(Tensor(), "float32", True),)),
        fixed,
        rounding=rounding,
    )
    x = jnp.array([-jnp.inf, -3.0, -2.0, 0.0, 1.5, 3.0, 4.0, jnp.inf, jnp.nan])
    key = jax.random.key(42) if rounding == "stochastic" else None

    def encode(v):
        return quantize_raw(v, spec, scale=jnp.array(1.0), key=key)[0].astype(jnp.int32)

    if rounding == "nearest":
        expected = [0, 0, 0, 2, 2, 4, 4, 4, 2]
    elif rounding == "floor":
        expected = [0, 0, 0, 1, 2, 3, 4, 4, 2]
    else:
        draws = np.asarray(jax.random.uniform(key, x.shape))
        expected = [
            0,
            0,
            int(draws[2] < 0.5),
            1 + int(draws[3] < 0.5),
            2 + int(draws[4] < 0.5),
            3 + int(draws[5] < 0.5),
            4,
            4,
            2,
        ]
    np.testing.assert_array_equal(jax.jit(encode)(x), expected)


class TestOnnxParityAndLayer1Equivalence:
    @pytest.mark.parametrize(
        "fmt_name",
        ["int8", "int8_narrow", "int4", "int4_narrow", "uint8", "uint4", "int2"],
    )
    def test_onnx_quantize_dequantize_linear_parity_including_odd_zp(
        self, fmt_name: str
    ) -> None:
        fmt = formats.get(fmt_name)
        rng = np.random.default_rng(0)
        # Include exact half-integer ties for odd and even zero points
        scale_np = np.array([[0.25], [0.5], [0.125], [0.3]], dtype=np.float32)
        ties = np.arange(-12, 13, dtype=np.float32) * 0.5
        base = np.broadcast_to(ties[None, :8], (4, 8)) * scale_np
        noise = rng.normal(0.0, 2.0, size=(4, 8)).astype(np.float32)
        x_np = np.concatenate([base, noise], axis=-1)

        symmetric = fmt.name.startswith("int") and fmt.name != "int2"
        if symmetric:
            zp_np = None
            enc = Encoding(fmt, (ScaleLevel(per_channel_linear(), "float32", True),))
            spec = QSpec(enc, fixed)
        else:
            # Use odd and even integer zero points
            if fmt.qmin == 0.0:
                zp_np = np.array([[1], [2], [3], [0]], dtype=np.float32)
            else:
                zp_np = np.array([[-1], [0], [1], [-2]], dtype=np.float32)
            enc = Encoding(fmt, (ScaleLevel(per_channel_linear(), "float32", False),))
            spec = QSpec(enc, fixed)

        x = jnp.asarray(x_np)
        scale = jnp.asarray(scale_np)
        zp = (
            None
            if zp_np is None
            else jnp.asarray(zp_np, dtype=jnp.dtype(fmt.native_dtype))
        )

        ref_q = ref_onnx_quantize_linear(x_np, scale_np, zp_np, fmt.qmin, fmt.qmax)
        ref_dq = ref_onnx_dequantize_linear(ref_q, scale_np, zp_np, np.float32)

        codes, s_out, zp_out, gs_out = quantize_raw(x, spec, scale=scale, zero_point=zp)
        assert gs_out is None
        dq = dequantize(codes, s_out, zp_out, encoding=enc, out_dtype=jnp.float32)
        fq = fake_quant(x, spec, scale=scale, zero_point=zp)
        fq_jit = jax.jit(lambda v: fake_quant(v, spec, scale=scale, zero_point=zp))(x)

        _assert_f32_bitwise_equal(fmt.decode(codes), ref_q)
        _assert_f32_bitwise_equal(dq, ref_dq)
        _assert_f32_bitwise_equal(fq, ref_dq)
        _assert_f32_bitwise_equal(fq_jit, ref_dq)

    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16, jnp.float16])
    @pytest.mark.parametrize("estimator", [ste_clipped, ste_identity])
    @pytest.mark.parametrize(
        "spec",
        [
            presets.w8_per_channel,
            presets.a8_per_tensor,
            QSpec(
                Encoding(
                    formats.get("uint4"),
                    (ScaleLevel(per_channel_linear(), "float32", False),),
                ),
                minmax,
            ),
            QSpec(
                Encoding(
                    formats.get("fp8_e4m3fn"),
                    (ScaleLevel(per_channel_linear(), "float32", True),),
                ),
                absmax,
            ),
            QSpec(
                Encoding(
                    formats.get("fp8_e5m2"), (ScaleLevel(Tensor(), "float32", True),)
                ),
                absmax,
            ),
            QSpec(
                Encoding(
                    formats.get("fp4_e2m1fn"),
                    (ScaleLevel(Block(-1, 8), "float32", True),),
                ),
                absmax,
            ),
            QSpec(
                Encoding(
                    formats.get("nf4"), (ScaleLevel(Block(-1, 8), "float32", True),)
                ),
                absmax,
            ),
            QSpec(
                Encoding(
                    formats.get("int3"), (ScaleLevel(Channel((-1,)), "float32", True),)
                ),
                absmax,
            ),
            presets.mxfp4,
            presets.mxfp8,
            presets.nvfp4,
            presets.nvfp4_2d,
        ],
    )
    def test_fake_quant_matches_quantize_dequantize_eager_and_jit(
        self,
        dtype: jnp.dtype,
        estimator: GradientEstimator,
        spec: QSpec,
    ) -> None:
        spec_est = QSpec(
            encoding=spec.encoding,
            range=spec.range,
            rounding=spec.rounding,
            estimator=estimator,
            eps=spec.eps,
        )
        key = jax.random.key(11)
        x = jax.random.normal(key, (16, 32), dtype=jnp.float32) * 3.5
        # Inject -0.0, +0.0, and negative sub-subnormals
        x = x.at[0, 0].set(jnp.float32(-0.0))
        x = x.at[0, 1].set(jnp.float32(0.0))
        x = x.at[0, 2].set(jnp.float32(-1e-30))
        if estimator is ste_identity and dtype == jnp.float32:
            # Large finite outlier to confirm zero cancellation in decoupled ste_identity
            x = x.at[1, 0].set(jnp.float32(1e10))
        x = x.astype(dtype)

        fq_eager = fake_quant(x, spec_est)
        codes_e, s_e, zp_e, gs_e = quantize_raw(x, spec_est)
        dq_eager = dequantize(
            codes_e,
            s_e,
            zp_e,
            encoding=spec_est.encoding,
            out_dtype=x.dtype,
            global_scale=gs_e,
        )

        @jax.jit
        def _jit_pair(v: jax.Array) -> tuple[jax.Array, jax.Array]:
            fq = fake_quant(v, spec_est)
            c, s, z, g = quantize_raw(v, spec_est)
            dq = dequantize(
                c, s, z, encoding=spec_est.encoding, out_dtype=v.dtype, global_scale=g
            )
            return fq, dq

        fq_jit, dq_jit = _jit_pair(x)
        _assert_f32_bitwise_equal(fq_eager, dq_eager)
        _assert_f32_bitwise_equal(fq_jit, dq_jit)
        # With explicit runtime scale, eager and jit match bit-for-bit too
        fq_ext_eager = fake_quant(
            x, spec_est, scale=s_e, zero_point=zp_e, global_scale=gs_e
        )
        fq_ext_jit = jax.jit(
            lambda v, s, z, g: fake_quant(
                v, spec_est, scale=s, zero_point=z, global_scale=g
            )
        )(x, s_e, zp_e, gs_e)
        _assert_f32_bitwise_equal(fq_ext_eager, dq_eager)
        _assert_f32_bitwise_equal(fq_ext_jit, dq_eager)

    def test_zero_tensor_eps_fallback_and_overflow_safe_minmax(self) -> None:
        # Exact zero tensor -> scale == 1.0 (not eps)
        x_zero = jnp.zeros((4, 8), dtype=jnp.float32)
        _, s_sym, _, _ = quantize_raw(x_zero, presets.w8_per_channel)
        np.testing.assert_array_equal(
            np.asarray(s_sym), np.ones((4, 1), dtype=np.float32)
        )

        spec_asym = QSpec(
            Encoding(formats.get("uint8"), (ScaleLevel(Tensor(), "float32", False),)),
            minmax,
            eps=1e-5,
        )
        _, s_asym, zp_asym, _ = quantize_raw(x_zero, spec_asym)
        np.testing.assert_array_equal(
            np.asarray(s_asym), np.ones((1, 1), dtype=np.float32)
        )
        assert zp_asym is not None
        np.testing.assert_array_equal(
            np.asarray(zp_asym, dtype=np.int32), np.zeros((1, 1), dtype=np.int32)
        )

        # Tiny non-zero tensor -> scale clamped to eps
        x_tiny = jnp.full((4, 8), 1e-20, dtype=jnp.float32)
        _, s_tiny, _, _ = quantize_raw(x_tiny, presets.w8_per_channel)
        np.testing.assert_array_equal(
            np.asarray(s_tiny), np.full((4, 1), 1e-7, dtype=np.float32)
        )

        # Overflow-safe minmax on huge finite values (-2e38, +2e38): r_max - r_min would overflow float32!
        x_huge = jnp.array([-2e38, 2e38], dtype=jnp.float32)
        spec_mm = QSpec(
            Encoding(formats.get("int8"), (ScaleLevel(Tensor(), "float32", False),)),
            minmax,
        )
        _, s_huge, _, _ = quantize_raw(x_huge, spec_mm)
        assert bool(jnp.all(jnp.isfinite(s_huge)))

    def test_nonfinite_propagation_and_validation_errors(self) -> None:
        enc_i8 = Encoding(formats.get("int8"), (ScaleLevel(Tensor(), "float32", True),))
        enc_e5 = Encoding(
            formats.get("fp8_e5m2"), (ScaleLevel(Tensor(), "float32", True),)
        )
        x_nf = jnp.array([np.nan, -np.inf, np.inf, 1.0], dtype=jnp.float32)
        s1 = jnp.ones((1,), dtype=jnp.float32)

        for est in (ste_clipped, ste_identity):
            fq_i8 = fake_quant(x_nf, QSpec(enc_i8, fixed, estimator=est), scale=s1)
            assert bool(jnp.isnan(fq_i8[0]))
            assert float(fq_i8[1]) == -128.0
            assert float(fq_i8[2]) == 127.0
            fq_e5 = fake_quant(x_nf, QSpec(enc_e5, fixed, estimator=est), scale=s1)
            assert bool(jnp.isnan(fq_e5[0]))
            assert bool(jnp.isneginf(fq_e5[1]))
            assert bool(jnp.isposinf(fq_e5[2]))

        # Non-float inputs raise TypeError
        for bad in (
            jnp.ones((4,), dtype=jnp.int32),
            jnp.ones((4,), dtype=jnp.bool_),
            jnp.ones((4,), dtype=jnp.complex64),
        ):
            with pytest.raises(TypeError, match="real floating"):
                fake_quant(bad, presets.a8_per_tensor)

        # Fixed / Learned with scale=None raises ValueError
        with pytest.raises(ValueError, match="scale must be explicitly supplied"):
            fake_quant(jnp.ones((4, 8)), QSpec(enc_i8, fixed))
        with pytest.raises(ValueError, match="scale must be explicitly supplied"):
            fake_quant(jnp.ones((4, 8)), presets.w4_per_channel)

        # global_scale rejected on single-level encoding
        with pytest.raises(ValueError, match="two-level"):
            fake_quant(
                jnp.ones((4, 8)),
                QSpec(enc_i8, fixed),
                scale=jnp.ones((1, 1)),
                global_scale=jnp.ones((1, 1)),
            )

        # 0D valid for Tensor(), invalid for Channel/Block/Block2D/Tensor(reduce_axes)
        x0 = jnp.float32(1.5)
        fq0 = fake_quant(x0, presets.a8_per_tensor)
        assert fq0.shape == ()
        with pytest.raises(ValueError, match="out of range"):
            fake_quant(x0, presets.w8_per_channel)
        with pytest.raises(ValueError, match="out of range"):
            fake_quant(x0, presets.mxfp4)
        with pytest.raises(ValueError, match="out of range"):
            fake_quant(x0, presets.nvfp4_2d)
        with pytest.raises(ValueError, match="out of range"):
            fake_quant(
                x0,
                QSpec(
                    Encoding(
                        formats.get("int8"),
                        (ScaleLevel(Tensor((-1,)), "float32", True),),
                    ),
                    absmax,
                ),
            )
        with pytest.raises(ValueError, match="non-empty"):
            Channel(reduce_axes=())
        with pytest.raises(ValueError, match="has length 0"):
            fake_quant(jnp.zeros((4, 0), dtype=jnp.float32), presets.w8_per_channel)

        # 0-length unreduced batch dimension succeeds cleanly
        assert fake_quant(
            jnp.zeros((0, 32), dtype=jnp.float32), presets.w8_per_channel
        ).shape == (0, 32)
        assert fake_quant(
            jnp.zeros((0, 32), dtype=jnp.float32), presets.mxfp4
        ).shape == (0, 32)

        # Shape-expanding scale, misaligned global_scale, and invalid external dtypes
        with pytest.raises(ValueError, match="not broadcast-compatible"):
            fake_quant(
                jnp.ones((4, 8), dtype=jnp.float32),
                QSpec(enc_i8, fixed),
                scale=jnp.ones((2, 4, 8), dtype=jnp.float32),
            )
        with pytest.raises(ValueError, match="global_scale shape"):
            fake_quant(
                jnp.ones((4, 16), dtype=jnp.float32),
                QSpec(presets.nvfp4.encoding, fixed),
                scale=jnp.ones((4, 1), dtype=jnp.float8_e4m3fn),
                global_scale=jnp.ones((2, 4, 16), dtype=jnp.float32),
            )
        with pytest.raises(ValueError, match="float8_e8m0fnu"):
            fake_quant(
                jnp.ones((4, 8), dtype=jnp.float32),
                QSpec(enc_i8, fixed),
                scale=jnp.ones((1, 1), dtype=jnp.float8_e8m0fnu),
            )
        with pytest.raises(TypeError, match="floating dtype"):
            fake_quant(
                jnp.ones((4, 8), dtype=jnp.float32),
                QSpec(enc_i8, fixed),
                scale=jnp.ones((1, 1), dtype=jnp.int32),
            )
        with pytest.raises(TypeError, match="codes.dtype"):
            dequantize(
                jnp.ones((4, 8), dtype=jnp.int32),
                jnp.ones((1, 1), dtype=jnp.float32),
                encoding=enc_i8,
                out_dtype=jnp.float32,
            )


class TestRoundingAndSTEAutodiff:
    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16, jnp.float16])
    def test_round_to_dtypes_and_specials(self, dtype: jnp.dtype) -> None:
        x = jnp.array(
            [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, np.nan, -np.inf, np.inf], dtype=dtype
        )
        key = jax.random.key(3)
        for mode in ("nearest", "floor", "stochastic"):
            out = round_to(x, mode, key=key)
            assert out.dtype == dtype
            assert bool(jnp.isnan(out[6]))
            assert bool(jnp.isneginf(out[7]))
            assert bool(jnp.isposinf(out[8]))

        # Unbiased stochastic rounding
        val = jnp.full((50_000,), 1.3, dtype=jnp.float32)
        mean = float(jnp.mean(round_to(val, "stochastic", key=key)))
        assert abs(mean - 1.3) < 0.02

        with pytest.raises(ValueError, match="Invalid rounding mode"):
            round_to(x, "bad")
        with pytest.raises(ValueError, match="PRNG key"):
            round_to(x, "stochastic", key=None)

        # Non-None key ignored for deterministic modes; non-real-float inputs rejected
        np.testing.assert_array_equal(
            np.asarray(
                round_to(jnp.array([1.25, -1.75], dtype=dtype), "nearest", key=key)
            ),
            np.asarray(round_to(jnp.array([1.25, -1.75], dtype=dtype), "nearest")),
        )
        for bad_arr in (
            jnp.ones((2,), dtype=jnp.int32),
            jnp.ones((2,), dtype=jnp.bool_),
            jnp.ones((2,), dtype=jnp.float8_e8m0fnu),
        ):
            with pytest.raises(TypeError, match="real floating"):
                round_to(bad_arr, "nearest")

        # Stochastic rounding on ±Inf does not trap under jax.debug_nans(True)
        if dtype == jnp.float32:
            with jax.debug_nans(True):
                inf_out = round_to(
                    jnp.array([-jnp.inf, jnp.inf], dtype=jnp.float32),
                    "stochastic",
                    key=key,
                )
            assert bool(jnp.isneginf(inf_out[0])) and bool(jnp.isposinf(inf_out[1]))

            # float64 stochastic rounding preserves fractional precision above 2^24
            with jax.enable_x64(True):
                target64 = 16777217.25
                s64 = round_to(
                    jnp.full((40_000,), target64, dtype=jnp.float64),
                    "stochastic",
                    key=key,
                )
                assert s64.dtype == jnp.float64
                assert abs(float(jnp.mean(s64)) - target64) < 0.02

    def test_ste_clipped_exact_boundary_float_outliers_and_two_level_autodiff(
        self,
    ) -> None:
        # Exact boundary v == qmax and v == qmin: dx_hat/dx == 1.0, dx_hat/ds == 0.0
        fmt = formats.get("int4_narrow")
        scale = jnp.float32(0.5)
        x_in = jnp.array([-3.5, 0.2, 3.5], dtype=jnp.float32)  # v = [-7.0, 0.4, 7.0]

        def _f_sym(x: jax.Array, s: jax.Array) -> jax.Array:
            return jnp.sum(ste_clipped(x, s, None, fmt, "nearest", None, jnp.float32))

        dx, ds = jax.grad(_f_sym, argnums=(0, 1))(x_in, scale)
        np.testing.assert_allclose(np.asarray(dx), np.array([1.0, 1.0, 1.0]))
        # At v = -7.0 and +7.0: q - v = 0; at v = 0.4: q=0, q - v = -0.4
        np.testing.assert_allclose(np.asarray(ds), -0.4, atol=1e-6)

        # Strictly outside [qmin, qmax] on FloatFormat: dx_hat/dx == 0.0, dx_hat/ds == ±qmax
        fp4 = formats.get("fp4_e2m1fn")
        x_out = jnp.array([-10.0, 10.0], dtype=jnp.float32)
        dx_f, ds_f = jax.grad(
            lambda x, s: jnp.sum(
                ste_clipped(x, s, None, fp4, "nearest", None, jnp.float32)
            ),
            argnums=(0, 1),
        )(x_out, jnp.float32(1.0))
        np.testing.assert_array_equal(np.asarray(dx_f), np.array([0.0, 0.0]))
        # Individual element ds: -6.0 and +6.0
        ds_pos = jax.grad(
            lambda s: ste_clipped(
                jnp.float32(10.0), s, None, fp4, "nearest", None, jnp.float32
            )
        )(jnp.float32(1.0))
        ds_neg = jax.grad(
            lambda s: ste_clipped(
                jnp.float32(-10.0), s, None, fp4, "nearest", None, jnp.float32
            )
        )(jnp.float32(1.0))
        assert float(ds_pos) == pytest.approx(6.0)
        assert float(ds_neg) == pytest.approx(-6.0)
        assert float(ds_f) == pytest.approx(0.0)

        # Affine integer gradients wrt x, scale, and zp inside vs strictly outside [lo_g, hi_g]
        u4 = formats.get("uint4")
        s_aff = jnp.float32(0.5)
        zp_aff = jnp.float32(3.0)  # lo_g = -3.0, hi_g = 12.0 -> x in [-1.5, 6.0]
        g_in = jax.grad(
            lambda x, s, z: ste_clipped(x, s, z, u4, "nearest", None, jnp.float32),
            argnums=(0, 1, 2),
        )(jnp.float32(6.0), s_aff, zp_aff)
        assert float(g_in[0]) == pytest.approx(1.0)
        assert float(g_in[1]) == pytest.approx(0.0)
        assert float(g_in[2]) == pytest.approx(0.0)

        g_out = jax.grad(
            lambda x, s, z: ste_clipped(x, s, z, u4, "nearest", None, jnp.float32),
            argnums=(0, 1, 2),
        )(jnp.float32(10.0), s_aff, zp_aff)
        assert float(g_out[0]) == pytest.approx(0.0)
        assert float(g_out[1]) == pytest.approx(12.0)
        assert float(g_out[2]) == pytest.approx(-0.5)

        # Two-level global_scale inside [qmin, qmax]: dx_hat / dx == 1.0
        dx_2l = jax.grad(
            lambda x: ste_clipped(
                x,
                jnp.float32(0.5),
                None,
                fp4,
                "nearest",
                None,
                jnp.float32,
                global_scale=jnp.float32(2.0),
            )
        )(jnp.float32(1.2))
        assert float(dx_2l) == pytest.approx(1.0)

        # ste_identity: dx_hat / dx == 1.0 everywhere even outside range, ds == 0.0
        dx_id, ds_id = jax.grad(
            lambda x, s: ste_identity(x, s, None, fmt, "nearest", None, jnp.float32),
            argnums=(0, 1),
        )(jnp.float32(100.0), jnp.float32(0.5))
        assert float(dx_id) == pytest.approx(1.0)
        assert float(ds_id) == pytest.approx(0.0)

        # ste_clipped and ste_identity under jvp, vjp, and vmap
        for est_fn in (ste_clipped, ste_identity):
            _, jvp_dy = jax.jvp(
                lambda v, _e=est_fn: _e(
                    v, scale, None, fmt, "nearest", None, jnp.float32
                ),
                (x_in,),
                (jnp.ones_like(x_in),),
            )
            np.testing.assert_allclose(np.asarray(jvp_dy), np.ones(3))
            _, vjp_fn = jax.vjp(
                lambda v, _e=est_fn: _e(
                    v, scale, None, fmt, "nearest", None, jnp.float32
                ),
                x_in,
            )
            np.testing.assert_allclose(
                np.asarray(vjp_fn(jnp.ones_like(x_in))[0]), np.ones(3)
            )
            vmap_dx = jax.vmap(
                jax.grad(
                    lambda v, _e=est_fn: _e(
                        v, scale, None, fmt, "nearest", None, jnp.float32
                    )
                )
            )(x_in)
            np.testing.assert_allclose(np.asarray(vmap_dx), np.ones(3))

        # Dynamic fake_quant stops gradient through range estimation; external scale/zp stay differentiable
        x_dyn = jnp.array([[0.2, 1.4]], dtype=jnp.float32)
        dx_dyn = jax.grad(lambda v: jnp.sum(fake_quant(v, presets.a8_per_tensor)))(
            x_dyn
        )
        np.testing.assert_allclose(np.asarray(dx_dyn), np.ones_like(x_dyn))
        enc_u4_t = Encoding(u4, (ScaleLevel(Tensor(), "float32", False),))
        _, ds_ext, dzp_ext = jax.grad(
            lambda v, s, z: jnp.sum(
                fake_quant(v, QSpec(enc_u4_t, fixed), scale=s, zero_point=z)
            ),
            argnums=(0, 1, 2),
        )(
            jnp.array([[10.0]], dtype=jnp.float32),
            jnp.array([[0.5]], dtype=jnp.float32),
            jnp.array([[3.0]], dtype=jnp.float32),
        )
        assert float(ds_ext[0, 0]) == pytest.approx(12.0)
        assert float(dzp_ext[0, 0]) == pytest.approx(-0.5)

    def test_custom_jvp_and_vjp_primitives_across_transforms(self) -> None:
        # _ste_decoupled and _grad_scale across grad / jvp / vjp / vmap
        x = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
        y, dy = jax.jvp(lambda v: _grad_scale(v * 2.0, 0.25), (x,), (jnp.ones_like(x),))
        np.testing.assert_allclose(np.asarray(y), np.array([2.0, 4.0, 6.0]))
        np.testing.assert_allclose(np.asarray(dy), np.array([0.5, 0.5, 0.5]))

        v_grad = jax.vmap(jax.grad(lambda v: _grad_scale(v * v, 0.5)))(x)
        np.testing.assert_allclose(np.asarray(v_grad), np.array([1.0, 2.0, 3.0]))

        y_d, dy_d = jax.jvp(
            lambda v: _ste_decoupled(v * 3.0, jnp.floor(v)), (x,), (jnp.ones_like(x),)
        )
        np.testing.assert_allclose(np.asarray(y_d), np.array([1.0, 2.0, 3.0]))
        np.testing.assert_allclose(np.asarray(dy_d), np.array([3.0, 3.0, 3.0]))
        _, vjp_d = jax.vjp(lambda v: _ste_decoupled(v * 3.0, jnp.floor(v)), x)
        np.testing.assert_allclose(
            np.asarray(vjp_d(jnp.ones_like(x))[0]), np.array([3.0, 3.0, 3.0])
        )
        np.testing.assert_allclose(
            np.asarray(
                jax.vmap(jax.grad(lambda v: _ste_decoupled(v * 3.0, jnp.floor(v))))(x)
            ),
            np.array([3.0, 3.0, 3.0]),
        )

        # _ste_lower_bound across grad / vjp / vmap
        u = jnp.array([-0.5, 0.1, 1.0], dtype=jnp.float32)
        # g = -1 (pushes upward -> passes at u <= eps)
        _, vjp_lb = jax.vjp(lambda v: _ste_lower_bound(v, 0.1), u)
        np.testing.assert_allclose(
            np.asarray(vjp_lb(jnp.array([-1.0, -1.0, -1.0]))[0]),
            np.array([-1.0, -1.0, -1.0]),
        )
        # g = +1 (pushes downward -> blocked at u <= eps, passes at u > eps)
        np.testing.assert_allclose(
            np.asarray(vjp_lb(jnp.array([1.0, 1.0, 1.0]))[0]), np.array([0.0, 0.0, 1.0])
        )
        # vmap works
        vmapped_lb = jax.vmap(jax.grad(lambda v: -_ste_lower_bound(v, 0.1)))(u)
        np.testing.assert_allclose(np.asarray(vmapped_lb), np.array([-1.0, -1.0, -1.0]))

        # _ste_box_bound across grad / vjp / vmap
        ub = jnp.array([-0.2, 0.0, 0.5, 1.0, 1.2], dtype=jnp.float32)
        _, vjp_bb = jax.vjp(lambda v: _ste_box_bound(v, 0.0, 1.0), ub)
        # g = -1 (upward): passes at <=0 and interior, blocked at >=1
        np.testing.assert_allclose(
            np.asarray(vjp_bb(jnp.full((5,), -1.0))[0]),
            np.array([-1.0, -1.0, -1.0, 0.0, 0.0]),
        )
        # g = +1 (downward): blocked at <=0, passes at interior and >=1
        np.testing.assert_allclose(
            np.asarray(vjp_bb(jnp.full((5,), 1.0))[0]),
            np.array([0.0, 0.0, 1.0, 1.0, 1.0]),
        )
        vmapped_bb = jax.vmap(jax.grad(lambda v: _ste_box_bound(v, 0.0, 1.0)))(ub)
        np.testing.assert_allclose(
            np.asarray(vmapped_bb), np.array([0.0, 0.0, 1.0, 1.0, 1.0])
        )

        # _hard_clip exact boundary derivative
        assert (
            float(jax.grad(lambda v: _hard_clip(v, -1.0, 1.0))(jnp.float32(1.0))) == 1.0
        )
        assert (
            float(jax.grad(lambda v: _hard_clip(v, -1.0, 1.0))(jnp.float32(-1.0)))
            == 1.0
        )


class TestMicroscalingAndSpecValidation:
    def test_e8m0_ieee_exponent_edge_case_and_zero_block_clamps(self) -> None:
        # 8.0 - 2^-21 has biased f32 exponent 129 (unbiased 2), whereas jnp.log2 rounds up to 3.0!
        edge_val = np.float32(8.0 - 2.0**-21)
        x = jnp.zeros((2, 32), dtype=jnp.float32).at[0, 0].set(edge_val)
        # Block 0 has amax = 8.0 - 2^-21 -> unbiased=2, floor(log2(6.0))=2 -> scale = 2^0 = 1.0
        # Block 1 is all zeros -> scale = 2^-127 (0x00, minimum finite E8M0)
        _, s_mx, zp_mx, gs_mx = quantize_raw(x, presets.mxfp4)
        assert zp_mx is None and gs_mx is None
        assert s_mx.dtype == jnp.dtype("float8_e8m0fnu")
        s_f32 = np.asarray(s_mx.astype(jnp.float32))
        assert s_f32[0, 0] == np.float32(1.0)
        assert s_f32[1, 0] == np.float32(2.0**-127)
        assert not np.any(np.isnan(s_f32))

        # All-zero and sub-2^-118 blocks on mxfp4/mxfp8 stay finite with unit STE gradients (DAZ/FTZ safe!)
        for mx_spec in (presets.mxfp4, presets.mxfp8):
            for x_sub in (
                jnp.zeros((2, 32), dtype=jnp.float32),
                jnp.full((2, 32), 2.0**-120, dtype=jnp.float32),
            ):
                c_sub, s_sub, _, _ = quantize_raw(x_sub, mx_spec)
                dq_sub = dequantize(
                    c_sub, s_sub, encoding=mx_spec.encoding, out_dtype=jnp.float32
                )
                fq_sub, dx_sub = jax.jit(
                    jax.value_and_grad(lambda v, _s=mx_spec: jnp.sum(fake_quant(v, _s)))
                )(x_sub)
                assert bool(jnp.isfinite(fq_sub)) and bool(
                    jnp.all(jnp.isfinite(dq_sub))
                )
                np.testing.assert_allclose(np.asarray(dx_sub), np.ones_like(x_sub))
                lo_mx, hi_mx = representable_range(mx_spec.encoding, s_sub)
                assert bool(jnp.all(hi_mx > 0.0)) and bool(jnp.all(lo_mx < 0.0))

        # +Inf block saturates E8M0 scale to 2^127 (0xFE) without NaN; float32 subnormal clamps to 2^-127
        x_inf_sub = (
            jnp.zeros((2, 32), dtype=jnp.float32)
            .at[0, 0]
            .set(jnp.inf)
            .at[1, 0]
            .set(np.float32(2.0**-130))
        )
        _, s_edge, _, _ = quantize_raw(x_inf_sub, presets.mxfp4)
        s_edge_u8 = np.asarray(jax.lax.bitcast_convert_type(s_edge, jnp.uint8))
        assert s_edge_u8[0, 0] == 254  # 2^127
        assert s_edge_u8[1, 0] == 0  # 2^-127

        # Custom GradientEstimator is invoked (not bypassed) on E8M0 code 0x00 (2^-127)
        s_e8m0_zero = jax.lax.bitcast_convert_type(
            jnp.zeros((2, 1), dtype=jnp.uint8), jnp.float8_e8m0fnu
        )
        sp_custom_mx = QSpec(
            presets.mxfp4.encoding, fixed, estimator=_custom_scale_equivariant_estimator
        )
        out_custom_mx = fake_quant(
            jnp.zeros((2, 32), dtype=jnp.float32), sp_custom_mx, scale=s_e8m0_zero
        )
        np.testing.assert_allclose(
            np.asarray(out_custom_mx),
            np.full((2, 32), 2.0 * (2.0**-127), dtype=np.float32),
        )

        # NVFP4 zero block clamps inner float8_e4m3fn scale to 2^-9, global scale = 1.0 on all-zero tensor
        x_zero = jnp.zeros((16, 16), dtype=jnp.float32)
        _, s_nv, _, gs_nv = quantize_raw(x_zero, presets.nvfp4_2d)
        assert s_nv.dtype == jnp.dtype("float8_e4m3fn")
        assert gs_nv is not None and gs_nv.dtype == jnp.float32
        np.testing.assert_array_equal(
            np.asarray(s_nv.astype(jnp.float32)),
            np.full((1, 1), 2.0**-9, dtype=np.float32),
        )
        np.testing.assert_array_equal(
            np.asarray(gs_nv), np.ones((1, 1), dtype=np.float32)
        )

        # Verify representable_range on two-level NVFP4
        lo, hi = representable_range(
            presets.nvfp4_2d.encoding, s_nv, global_scale=gs_nv
        )
        np.testing.assert_allclose(
            np.asarray(hi), np.full((1, 1), 6.0 * (2.0**-9), dtype=np.float32)
        )
        np.testing.assert_allclose(
            np.asarray(lo), np.full((1, 1), -6.0 * (2.0**-9), dtype=np.float32)
        )

    def test_block_with_reduce_axes_and_conv2d(self) -> None:
        # Conv2d (L, out, in, kh, kw) blocking in along -3 with reduce_axes=(-2, -1)
        x = jax.random.normal(jax.random.key(5), (2, 8, 16, 3, 3), dtype=jnp.float32)
        enc = Encoding(
            formats.get("int4_narrow"),
            (ScaleLevel(Block(-3, 4, reduce_axes=(-2, -1)), "float32", True),),
        )
        spec = QSpec(enc, absmax)
        codes, scale, zp, gs = quantize_raw(x, spec)
        assert scale.shape == (2, 8, 4, 1, 1)
        assert zp is None and gs is None
        fq = fake_quant(x, spec)
        dq = dequantize(codes, scale, encoding=enc, out_dtype=jnp.float32)
        _assert_f32_bitwise_equal(fq, dq)

        # per_channel_conv2d and per_token helpers
        assert per_channel_conv2d() == Channel((-3, -2, -1))
        assert per_token() == Channel((-1,))

    def test_qspec_and_encoding_validation_and_serialization(self) -> None:
        # Valid JSON round-trips and aux_data allowlist compliance
        for spec in (
            presets.w4_per_channel,
            presets.w8_per_channel,
            presets.a8_per_tensor,
            presets.mxfp4,
            presets.mxfp8,
            presets.nf4,
            presets.make_nf4(32),
            presets.make_nf4(16, two_level_scale=True),
            presets.nvfp4,
            presets.nvfp4_2d,
            QSpec(
                Encoding(
                    formats.get("uint4"),
                    (ScaleLevel(Tensor((-2, -1)), "float32", False),),
                ),
                learned(init="minmax", grad_scale="lsq", zero_init_scale=0.05),
            ),
        ):
            assert_aux_data_allowed(spec)
            assert QSpec.from_dict(spec.to_dict()) == spec

        # storage_bits matches Encoding.layout
        enc = presets.w4_per_channel.encoding
        assert (
            storage_bits(enc, (8, 16), packed=True)
            == enc.layout((8, 16), "float32", packed=True).nbytes * 8
        )

        # Rejections
        class _BadEnum(enum.StrEnum):
            A = "a"

        @dataclass(frozen=True)
        class _BadEstimator:
            tag: _BadEnum = _BadEnum.A

            def estimate(
                self, x_f32: jax.Array, encoding: Encoding, eps: float
            ) -> tuple[jax.Array, None, None]:
                del encoding, eps
                return jnp.ones((1,) * x_f32.ndim, dtype=jnp.float32), None, None

        with pytest.raises(ValueError, match="Enum"):
            QSpec(enc, _BadEstimator())
        with pytest.raises(ValueError, match="ste_identity"):
            QSpec(enc, learned(), estimator=ste_identity)
        with pytest.raises(ValueError, match="grad_scale='lsq'"):
            QSpec(
                Encoding(
                    formats.get("fp8_e4m3fn"), (ScaleLevel(Tensor(), "float32", True),)
                ),
                learned(grad_scale="lsq"),
            )
        with pytest.raises(ValueError, match="float32 scale_dtype"):
            QSpec(presets.mxfp4.encoding, learned())
        with pytest.raises(ValueError, match="symmetric=True"):
            QSpec(
                Encoding(
                    formats.get("uint4"), (ScaleLevel(Tensor(), "float32", False),)
                ),
                absmax,
            )
        with pytest.raises(ValueError, match="symmetric=False"):
            QSpec(enc, minmax)
        with pytest.raises(ValueError, match="zero_init_scale"):
            Learned(zero_init_scale=-1.0)
        with pytest.raises(ValueError, match="non-negative|negative|>= 2|overlap"):
            Block(-1, 4, reduce_axes=(-1,))
        with pytest.raises(ValueError, match="Two-level"):
            Encoding(
                formats.get("fp4_e2m1fn"),
                (
                    ScaleLevel(Block(-1, 32), "float8_e8m0fnu", True),
                    ScaleLevel(Tensor(), "float32", True),
                ),
            )

        # Custom range estimator works in fake_quant but rejects to_dict() with TypeError
        @dataclass(frozen=True)
        class _ConstRange:
            val: float = 0.5

            def estimate(
                self, x_f32: jax.Array, encoding: Encoding, eps: float
            ) -> tuple[jax.Array, None, None]:
                del encoding, eps
                return (
                    jnp.full((1,) * x_f32.ndim, self.val, dtype=jnp.float32),
                    None,
                    None,
                )

        custom_spec = QSpec(
            Encoding(formats.get("int8"), (ScaleLevel(Tensor(), "float32", True),)),
            _ConstRange(),
        )
        out = fake_quant(
            jnp.ones((4, 4), dtype=jnp.float32), custom_spec, out_dtype=jnp.bfloat16
        )
        assert out.dtype == jnp.bfloat16
        with pytest.raises(TypeError, match="Cannot serialize custom RangeEstimator"):
            custom_spec.to_dict()

        # Fail-closed deserialization & aux_data allowlist validation
        from lignax.spec import (
            Block2D,
            granularity_from_dict,
            normalize_float_dtype_name,
            scale_to_blocked_view_shape,
            validate_aux_data_object,
        )

        # Valid aux_data types
        validate_aux_data_object(None)
        validate_aux_data_object(frozenset({"a", "b"}))
        validate_aux_data_object(np.dtype("float32"))

        @dataclass
        class _MutableDC:
            x: int = 1

        captured = 3
        with pytest.raises(ValueError, match="must be frozen"):
            validate_aux_data_object(_MutableDC())
        with pytest.raises(ValueError, match="lambdas and closures"):
            validate_aux_data_object(lambda v: v)
        with pytest.raises(ValueError, match="lambdas and closures"):

            def _closure(v: int) -> int:
                return v + captured

            validate_aux_data_object(_closure)
        with pytest.raises(ValueError, match="non-finite"):
            validate_aux_data_object(float("inf"))
        with pytest.raises(ValueError, match="unsupported aux_data type"):
            validate_aux_data_object(object())

        # normalize_float_dtype_name rejections
        with pytest.raises(ValueError, match="real floating dtype"):
            normalize_float_dtype_name("int32")
        with pytest.raises(ValueError, match="real floating dtype"):
            normalize_float_dtype_name("float8_e8m0fnu")
        with pytest.raises(ValueError, match="None"):
            normalize_float_dtype_name(None)  # ty: ignore[invalid-argument-type]

        # Unhashable estimator in QSpec.from_dict raises ValueError; eq=False dataclass rejected by aux_data
        with pytest.raises(ValueError, match="Unknown QSpec estimator"):
            QSpec.from_dict({**presets.a8_per_tensor.to_dict(), "estimator": []})

        @dataclass(frozen=True, eq=False)
        class _IdentityEqDC:
            x: int = 1

        with pytest.raises(ValueError, match="eq=True"):
            validate_aux_data_object(_IdentityEqDC())

        # Granularity validation and fail-closed from_dict
        with pytest.raises(ValueError, match="negative"):
            Block(0, 4)
        with pytest.raises(ValueError, match=">= 2"):
            Block(-1, 1)
        with pytest.raises(ValueError, match="distinct negative"):
            Block2D((-1, -1), (4, 4))
        with pytest.raises(ValueError, match=">= 2"):
            Block2D((-2, -1), (1, 4))
        with pytest.raises(ValueError, match="duplicate"):
            Channel((-1, -1))
        with pytest.raises(ValueError, match="Unknown granularity kind"):
            granularity_from_dict({"kind": "bad"})
        with pytest.raises(ValueError, match="Invalid Tensor descriptor keys"):
            granularity_from_dict({"kind": "tensor", "reduce_axes": None, "extra": 1})
        with pytest.raises(ValueError, match="Block2D axes and sizes"):
            granularity_from_dict({"kind": "block2d", "axes": [-1], "sizes": [4, 4]})
        with pytest.raises(ValueError, match="too few dimensions"):
            scale_to_blocked_view_shape(Block(-3, 4), (4, 4))
        with pytest.raises(ValueError, match="too few dimensions"):
            scale_to_blocked_view_shape(Block2D((-3, -1), (4, 4)), (4, 4))

        # QSpec / Encoding / Learned validation edge cases
        with pytest.raises(ValueError, match="Unknown QSpec range kind"):
            QSpec.from_dict(
                {**presets.a8_per_tensor.to_dict(), "range": {"kind": "bogus"}}
            )
        with pytest.raises(ValueError, match="Unknown QSpec estimator"):
            QSpec.from_dict({**presets.a8_per_tensor.to_dict(), "estimator": "bogus"})
        with pytest.raises(ValueError, match="Learned.init"):
            Learned(init="bad")
        with pytest.raises(ValueError, match="Learned.grad_scale"):
            Learned(grad_scale="bad")
        with pytest.raises(ValueError, match="positive finite float"):
            Learned(grad_scale=-0.5)
        assert Learned(grad_scale=2, zero_init_scale=1).grad_scale == 2.0

        # Local function estimator rejected by aux_data; top-level custom estimator valid in QSpec but rejects to_dict
        def _local_dummy_est(
            x_f32: jax.Array,
            scale: jax.Array,
            zp_f32: jax.Array | None,
            format: Format,
            rounding: str,
            key: jax.Array | None,
            out_dtype: object,
            *,
            global_scale: jax.Array | None = None,
        ) -> jax.Array:
            del scale, zp_f32, format, rounding, key, out_dtype, global_scale
            return x_f32

        with pytest.raises(ValueError, match="lambdas and closures"):
            QSpec(enc, absmax, estimator=_local_dummy_est)
        custom_est_spec = QSpec(enc, absmax, estimator=_custom_top_level_estimator)
        with pytest.raises(
            TypeError, match="Cannot serialize custom GradientEstimator"
        ):
            custom_est_spec.to_dict()

        # Single-level float8_e4m3fn scale estimation & 0D minmax
        enc_s_e4m3 = Encoding(
            formats.get("fp4_e2m1fn"),
            (ScaleLevel(Block(-1, 4), "float8_e4m3fn", True),),
        )
        _, s_e4, _, gs_e4 = quantize_raw(
            jnp.ones((2, 8), dtype=jnp.float32), QSpec(enc_s_e4m3, absmax)
        )
        assert s_e4.dtype == jnp.dtype("float8_e4m3fn") and gs_e4 is None
        enc_u8_0d = Encoding(
            formats.get("uint8"), (ScaleLevel(Tensor(), "float32", False),)
        )
        c0, s0, zp0, _ = quantize_raw(jnp.float32(1.5), QSpec(enc_u8_0d, minmax))
        assert c0.shape == () and s0.shape == () and zp0 is not None and zp0.shape == ()

        # Additional spec validation branches
        bad_any: object = "bad"
        with pytest.raises(ValueError, match="tuple of negative ints"):
            Channel([-1])  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="exact int"):
            Channel((True,))
        with pytest.raises(ValueError, match="negative-from-right"):
            Channel((0,))
        with pytest.raises(ValueError, match="2-tuple of negative ints"):
            Block2D((-1,), (4, 4))  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="2-tuple of ints"):
            Block2D((-2, -1), (4,))  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="must be a dict"):
            granularity_from_dict(bad_any)  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="list or None"):
            granularity_from_dict({"kind": "tensor", "reduce_axes": 1})
        with pytest.raises(ValueError, match="must be a list"):
            granularity_from_dict({"kind": "channel", "reduce_axes": 1})
        with pytest.raises(ValueError, match="must be a list"):
            granularity_from_dict(
                {"kind": "block", "axis": -1, "size": 4, "reduce_axes": 1}
            )
        with pytest.raises(ValueError, match="Invalid granularity"):
            ScaleLevel(bad_any)  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="Invalid scale_dtype"):
            ScaleLevel(Tensor(), "float16", True)
        with pytest.raises(ValueError, match="symmetric must be a bool"):
            ScaleLevel(Tensor(), "float32", 1)  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="tuple of 1 or 2"):
            Encoding(formats.get("int8"), ())
        with pytest.raises(ValueError, match="must be ScaleLevel"):
            Encoding(formats.get("int8"), (bad_any,))  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="float32 scale_dtype"):
            Encoding(
                formats.get("int8"), (ScaleLevel(Tensor(), "float8_e4m3fn", False),)
            )
        with pytest.raises(ValueError, match="must be a list"):
            Encoding.from_dict(
                {"format": formats.get("int8").to_descriptor(), "scales": "bad"}
            )
        with pytest.raises(ValueError, match="must be an Encoding"):
            QSpec(bad_any, absmax)  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="Invalid QSpec.rounding"):
            QSpec(enc, absmax, rounding="bad")
        with pytest.raises(ValueError, match="must be callable"):
            QSpec(enc, absmax, estimator=bad_any)  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="Learned\\(init='absmax'\\)"):
            QSpec(
                Encoding(
                    formats.get("uint4"), (ScaleLevel(Tensor(), "float32", False),)
                ),
                learned(init="absmax"),
            )
        with pytest.raises(ValueError, match="Learned\\(init='minmax'\\)"):
            QSpec(enc, learned(init="minmax"))
        with pytest.raises(ValueError, match="estimate"):
            QSpec(enc, object())  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="must be a dict"):
            QSpec.from_dict({**presets.a8_per_tensor.to_dict(), "range": "bad"})
        with pytest.raises(ValueError, match="Block2D shape mismatch"):
            presets.nvfp4_2d.encoding.layout((16, 10), "float32")
        with pytest.raises(ValueError, match="has length 0"):
            Encoding(
                formats.get("int8"), (ScaleLevel(Tensor((-1,)), "float32", True),)
            ).layout((4, 0), "float32")
        with pytest.raises(ValueError, match="has length 0"):
            Encoding(
                formats.get("int8"), (ScaleLevel(Tensor(), "float32", True),)
            ).layout((4, 0), "float32")
        with pytest.raises(ValueError, match="has length 0"):
            Encoding(
                formats.get("int8"),
                (ScaleLevel(Block(-2, 2, reduce_axes=(-1,)), "float32", True),),
            ).layout((4, 0), "float32")
        assert presets.nf4 == presets.make_nf4(64, two_level_scale=False)
        assert len(presets.make_nf4(32, two_level_scale=True).encoding.scales) == 2
        with pytest.raises(ValueError, match="two_level_scale must be a bool"):
            presets.make_nf4(64, two_level_scale=1)  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="Block.size"):
            presets.make_nf4(1)

    def test_scales_from_range_all_scale_dtypes_and_fallbacks(self) -> None:
        # 1. Single-level symmetric float32 + zero-span eps_clamped
        r_min = jnp.array([[-3.0], [0.0]], dtype=jnp.float32)
        r_max = jnp.array([[3.0], [0.0]], dtype=jnp.float32)
        s_f32, zp_f32, gs_f32, clamped_f32, sc_f32 = scales_from_range(
            r_min, r_max, presets.w4_per_channel.encoding, eps=1e-7
        )
        assert s_f32.dtype == jnp.float32 and zp_f32 is None and gs_f32 is None
        np.testing.assert_array_equal(
            np.asarray(clamped_f32), np.array([[False], [False]])
        )
        np.testing.assert_array_equal(np.asarray(sc_f32), np.array([[False], [False]]))
        assert float(s_f32[0, 0]) == pytest.approx(3.0 / 7.0)
        assert float(s_f32[1, 0]) == pytest.approx(1.0)

        # Zero-span with zero_fallback_scale=0.0 (< eps) triggers eps_clamped=True
        s_zf, _, _, clamped_zf, _ = scales_from_range(
            r_min,
            r_max,
            presets.w4_per_channel.encoding,
            eps=1e-7,
            zero_fallback_scale=0.0,
        )
        np.testing.assert_array_equal(
            np.asarray(clamped_zf), np.array([[False], [True]])
        )
        assert float(s_zf[1, 0]) == pytest.approx(1e-7)

        # 2. Single-level float8_e8m0fnu (DAZ-safe zero-span with zero_fallback_scale=0.0 and eps=0.0 -> 2^-127)
        s_mx, zp_mx, gs_mx, clamped_mx, sc_mx = scales_from_range(
            jnp.array([[-6.0], [0.0]], dtype=jnp.float32),
            jnp.array([[6.0], [0.0]], dtype=jnp.float32),
            presets.mxfp4.encoding,
            eps=1e-7,
            zero_fallback_scale=2.0**-130,
        )
        assert s_mx.dtype == jnp.dtype("float8_e8m0fnu")
        assert zp_mx is None and gs_mx is None
        np.testing.assert_array_equal(
            np.asarray(clamped_mx), np.array([[False], [True]])
        )
        np.testing.assert_array_equal(np.asarray(sc_mx), np.array([[False], [False]]))
        assert float(s_mx.astype(jnp.float32)[0, 0]) == 1.0

        # Sub-2^-127 non-zero range triggers scale_clamped=True and clamps to code 0x00 = 2^-127
        s_mx_sub, _, _, _, sc_mx_sub = scales_from_range(
            jnp.array([[0.0]], dtype=jnp.float32),
            jnp.array([[2.0**-126]], dtype=jnp.float32),
            presets.mxfp4.encoding,
            eps=1e-7,
        )
        assert float(s_mx_sub.astype(jnp.float32)[0, 0]) == np.float32(2.0**-127)
        np.testing.assert_array_equal(np.asarray(sc_mx_sub), np.array([[True]]))

        # 3. Single-level float8_e4m3fn
        enc_e4 = Encoding(
            formats.get("fp4_e2m1fn"),
            (ScaleLevel(Block(-1, 4), "float8_e4m3fn", True),),
        )
        s_e4, _, gs_e4, clamped_e4, sc_e4 = scales_from_range(
            jnp.array([[-6.0], [0.0]], dtype=jnp.float32),
            jnp.array([[6.0], [1e-6]], dtype=jnp.float32),
            enc_e4,
            eps=1e-7,
        )
        assert s_e4.dtype == jnp.dtype("float8_e4m3fn") and gs_e4 is None
        np.testing.assert_array_equal(
            np.asarray(clamped_e4), np.array([[False], [False]])
        )
        np.testing.assert_array_equal(np.asarray(sc_e4), np.array([[False], [True]]))
        assert float(s_e4.astype(jnp.float32)[1, 0]) == np.float32(2.0**-9)

        # 4. Asymmetric zero_point in fmt.native_dtype, zero_fallback_scale, and centered_zero_point
        enc_u8 = Encoding(
            formats.get("uint8"), (ScaleLevel(per_channel_linear(), "float32", False),)
        )
        s_asym, zp_asym, _, clamped_asym, _ = scales_from_range(
            jnp.array([[0.0], [-1.0]], dtype=jnp.float32),
            jnp.array([[0.0], [3.0]], dtype=jnp.float32),
            enc_u8,
            eps=1e-7,
            zero_fallback_scale=0.05,
        )
        assert zp_asym is not None and zp_asym.dtype == jnp.uint8
        np.testing.assert_array_equal(
            np.asarray(clamped_asym), np.array([[False], [False]])
        )
        assert float(s_asym[0, 0]) == pytest.approx(0.05)

        s_cent, zp_cent, _, _, _ = scales_from_range(
            jnp.float32(0.0),
            jnp.float32(0.0),
            Encoding(formats.get("uint8"), (ScaleLevel(Tensor(), "float32", False),)),
            eps=1e-7,
            zero_fallback_scale=0.05,
            centered_zero_point=True,
        )
        assert float(s_cent) == pytest.approx(0.05)
        assert zp_cent is not None and zp_cent.dtype == jnp.uint8
        assert int(zp_cent) == 128

        # 5. Two-level NVFP4 with explicit global_amax and OR-broadcast outer eps_clamped
        s_nv, zp_nv, gs_nv, clamped_nv, sc_nv = scales_from_range(
            jnp.array([[-3.0, 0.0]], dtype=jnp.float32),
            jnp.array([[3.0, 0.0]], dtype=jnp.float32),
            presets.nvfp4.encoding,
            eps=1e-7,
            zero_fallback_scale=0.0,
            global_amax=jnp.array([[6.0]], dtype=jnp.float32),
        )
        assert s_nv.dtype == jnp.dtype("float8_e4m3fn")
        assert zp_nv is None and gs_nv is not None and gs_nv.shape == (1, 1)
        np.testing.assert_array_equal(np.asarray(clamped_nv), np.array([[False, True]]))
        np.testing.assert_array_equal(np.asarray(sc_nv), np.array([[False, True]]))
        assert float(gs_nv[0, 0]) == pytest.approx(6.0 / (6.0 * 448.0))

        # All-zero global_amax with zero_fallback_scale=0.0 broadcasts outer clamp across all blocks
        _, _, gs_nv_zero, clamped_nv_zero, _ = scales_from_range(
            jnp.zeros((1, 2), dtype=jnp.float32),
            jnp.zeros((1, 2), dtype=jnp.float32),
            presets.nvfp4.encoding,
            eps=1e-7,
            zero_fallback_scale=0.0,
        )
        assert gs_nv_zero is not None and float(gs_nv_zero[0, 0]) == pytest.approx(1e-7)
        np.testing.assert_array_equal(
            np.asarray(clamped_nv_zero), np.array([[True, True]])
        )
