"""Format grids, integer-ALU FP8/FP4 oracle conformance, and registry tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from tests.conftest import assert_bitwise_equal

from lignax import formats
from lignax.formats import (
    NF4_LEVELS,
    CodebookFormat,
    FloatFormat,
    IntFormat,
    compute_pad_last,
    lanes_per_byte,
)
from lignax.packing import _to_whole_bytes
from lignax.spec import Encoding, ScaleLevel, Tensor


def _assert_f32_bitwise_equal(actual: Any, expected: Any) -> None:
    assert_bitwise_equal(actual, expected, check_dtype=False)


def _all_codepoint_f32(ml_dtype: Any) -> np.ndarray:
    if ml_dtype is ml_dtypes.float4_e2m1fn:
        raw = np.arange(16, dtype=np.uint8)
        # Reinterpret each 4-bit code via JAX uint4 -> float4_e2m1fn
        u4 = jnp.asarray(raw, dtype=jnp.uint4)
        f4 = jax.lax.bitcast_convert_type(u4, jnp.float4_e2m1fn)
        return np.asarray(f4.astype(jnp.float32))
    raw = np.arange(256, dtype=np.uint8)
    return raw.view(ml_dtype).astype(np.float32)


def _diagnose_xla_cast_elision(fmt: FloatFormat) -> bool:
    """Non-failing diagnostic comparing unsnapped jit narrow-float casts against the oracle."""
    rng = np.random.default_rng(123)
    x = jnp.asarray(rng.uniform(-fmt.qmax, fmt.qmax, size=(256,)).astype(np.float32))
    target_dt = jnp.dtype(fmt.native_dtype)

    @jax.jit
    def _naive_cast(v: jax.Array) -> jax.Array:
        return v.astype(target_dt).astype(jnp.float32)

    naive = np.asarray(_naive_cast(x), dtype=np.float32)
    oracle = np.asarray(fmt.quantize_elements(x, "nearest", None), dtype=np.float32)
    return bool(np.array_equal(naive.view(np.uint32), oracle.view(np.uint32)))


class TestFloatFormatOracleConformance:
    @pytest.mark.parametrize(
        ("fmt_name", "ml_dtype", "expected_codes"),
        [
            ("fp8_e4m3fn", ml_dtypes.float8_e4m3fn, 256),
            ("fp8_e5m2", ml_dtypes.float8_e5m2, 256),
            ("fp4_e2m1fn", ml_dtypes.float4_e2m1fn, 16),
        ],
    )
    def test_all_codepoints_and_boundary_ties_match_ml_dtypes(
        self,
        fmt_name: str,
        ml_dtype: Any,
        expected_codes: int,
    ) -> None:
        fmt = formats.get(fmt_name)
        assert isinstance(fmt, FloatFormat)

        # 1. Every exact codepoint (256 for FP8, 16 for FP4)
        all_vals = _all_codepoint_f32(ml_dtype)
        assert all_vals.shape == (expected_codes,)
        x_all = jnp.asarray(all_vals, dtype=jnp.float32)
        for fn in (
            lambda v: fmt.quantize_elements(v, "nearest", None),
            jax.jit(lambda v: fmt.quantize_elements(v, "nearest", None)),
        ):
            out = fn(x_all)
            _assert_f32_bitwise_equal(out, all_vals)

        # 2. All midpoints between consecutive finite codepoints (including subnormal/normal boundary)
        finite_sorted = np.unique(all_vals[np.isfinite(all_vals)])
        midpoints = (
            (
                finite_sorted[:-1].astype(np.float64)
                + finite_sorted[1:].astype(np.float64)
            )
            / 2.0
        ).astype(np.float32)
        # Include just-below and just-above every midpoint plus -0.0 and tiny negative subnormals
        below = np.nextafter(midpoints, np.float32(-np.inf))
        above = np.nextafter(midpoints, np.float32(np.inf))
        specials = np.array(
            [
                -0.0,
                0.0,
                -1e-30,
                1e-30,
                -(2.0 ** (1 - fmt.bias - fmt.m)) * 0.5,
                (2.0 ** (1 - fmt.bias - fmt.m)) * 0.5,
                -(2.0 ** (1 - fmt.bias)),
                2.0 ** (1 - fmt.bias),
            ],
            dtype=np.float32,
        )
        probes = np.concatenate([finite_sorted, midpoints, below, above, specials])
        ref = probes.astype(ml_dtype).astype(np.float32)

        x_probes = jnp.asarray(probes, dtype=jnp.float32)
        eager_out = fmt.quantize_elements(x_probes, "nearest", None)
        jit_out = jax.jit(lambda v: fmt.quantize_elements(v, "nearest", None))(x_probes)
        _assert_f32_bitwise_equal(eager_out, ref)
        _assert_f32_bitwise_equal(jit_out, ref)

        # Non-failing XLA cast-elision diagnostic executes cleanly
        assert isinstance(_diagnose_xla_cast_elision(fmt), bool)

    def test_overflow_inf_nan_and_encode_semantics(self) -> None:
        e4m3 = formats.get("fp8_e4m3fn")
        e5m2 = formats.get("fp8_e5m2")
        fp4 = formats.get("fp4_e2m1fn")
        assert isinstance(e4m3, FloatFormat)
        assert isinstance(e5m2, FloatFormat)
        assert isinstance(fp4, FloatFormat)

        # fp8_e4m3fn: NaN propagates, ±Inf and finite overflows clamp to ±448.0
        vals = jnp.array(
            [-np.inf, -1000.0, -448.0, -0.0, 0.0, 448.0, 1000.0, np.inf, np.nan],
            dtype=jnp.float32,
        )
        q_e4m3 = e4m3.quantize_elements(vals, "nearest", None)
        expected_e4m3 = np.array(
            [-448.0, -448.0, -448.0, -0.0, 0.0, 448.0, 448.0, 448.0, np.nan],
            dtype=np.float32,
        )
        _assert_f32_bitwise_equal(q_e4m3, expected_e4m3)
        enc_e4m3 = e4m3.encode(vals)
        assert enc_e4m3.dtype == jnp.dtype("float8_e4m3fn")
        _assert_f32_bitwise_equal(e4m3.decode(enc_e4m3), expected_e4m3)

        # fp8_e5m2: NaN and ±Inf preserved, finite overflows saturate to ±57344.0
        vals_e5 = jnp.array(
            [
                -np.inf,
                -1e10,
                -61440.0,
                -57344.0,
                -0.0,
                0.0,
                57344.0,
                61440.0,
                1e10,
                np.inf,
                np.nan,
            ],
            dtype=jnp.float32,
        )
        expected_e5 = np.array(
            [
                -np.inf,
                -57344.0,
                -57344.0,
                -57344.0,
                -0.0,
                0.0,
                57344.0,
                57344.0,
                57344.0,
                np.inf,
                np.nan,
            ],
            dtype=np.float32,
        )
        _assert_f32_bitwise_equal(
            e5m2.quantize_elements(vals_e5, "nearest", None), expected_e5
        )
        enc_e5 = e5m2.encode(vals_e5)
        assert enc_e5.dtype == jnp.dtype("float8_e5m2")
        _assert_f32_bitwise_equal(e5m2.decode(enc_e5), expected_e5)

        # float64 finite values above float32 max (1e100) still saturate to ±57344.0 on fp8_e5m2
        with jax.enable_x64(True):
            vals_f64 = jnp.array([-np.inf, -1e100, 1e100, np.inf], dtype=jnp.float64)
            expected_f64 = np.array(
                [-np.inf, -57344.0, 57344.0, np.inf], dtype=np.float32
            )
            _assert_f32_bitwise_equal(
                e5m2.quantize_elements(vals_f64, "nearest", None), expected_f64
            )
            _assert_f32_bitwise_equal(e5m2.decode(e5m2.encode(vals_f64)), expected_f64)

        # fp4_e2m1fn: quantize_elements propagates NaN and clamps ±Inf to ±6.0; encode sanitizes NaN -> +0.0
        vals_fp4 = jnp.array(
            [-np.inf, -10.0, -6.0, -0.0, 0.0, 6.0, 10.0, np.inf, np.nan],
            dtype=jnp.float32,
        )
        expected_fp4_q = np.array(
            [-6.0, -6.0, -6.0, -0.0, 0.0, 6.0, 6.0, 6.0, np.nan], dtype=np.float32
        )
        expected_fp4_enc = np.array(
            [-6.0, -6.0, -6.0, -0.0, 0.0, 6.0, 6.0, 6.0, 0.0], dtype=np.float32
        )
        _assert_f32_bitwise_equal(
            fp4.quantize_elements(vals_fp4, "nearest", None), expected_fp4_q
        )
        enc_fp4 = fp4.encode(vals_fp4)
        assert enc_fp4.dtype == jnp.dtype("float4_e2m1fn")
        _assert_f32_bitwise_equal(fp4.decode(enc_fp4), expected_fp4_enc)

        for fmt, values, expected in (
            (fp4, vals_fp4, expected_fp4_enc),
            (e4m3, vals, expected_e4m3),
            (e5m2, vals_e5, expected_e5),
        ):
            _assert_f32_bitwise_equal(fmt.decode(jax.jit(fmt.encode)(values)), expected)

    def test_floor_and_unbiased_stochastic_subnormal_and_normal(self) -> None:
        fp4 = formats.get("fp4_e2m1fn")
        assert isinstance(fp4, FloatFormat)

        # Floor mode on positive and negative subnormal/normal/overflow values
        x_floor = jnp.array(
            [-7.0, -1.7, -1.5, -0.6, -0.1, -0.0, 0.0, 0.1, 0.6, 1.5, 1.7, 7.0],
            dtype=jnp.float32,
        )
        out_floor = fp4.quantize_elements(x_floor, "floor", None)
        expected_floor = np.array(
            [-6.0, -2.0, -1.5, -1.0, -0.5, -0.0, 0.0, 0.0, 0.5, 1.5, 1.5, 6.0],
            dtype=np.float32,
        )
        _assert_f32_bitwise_equal(out_floor, expected_floor)

        # Unbiased stochastic rounding on tiny subnormal AND normal values
        key = jax.random.key(7)
        for target in (-2.7, -0.13, 0.05, 1.25, 5.25):
            arr = jnp.full((50_000,), target, dtype=jnp.float32)
            samples = fp4.quantize_elements(arr, "stochastic", key)
            mean = float(jnp.mean(samples))
            assert abs(mean - target) < 0.03, f"target={target}, mean={mean}"

        # Subnormal unbiasedness on fp8_e4m3fn down to very small magnitudes
        e4m3 = formats.get("fp8_e4m3fn")
        sub_target = 0.37 * (2.0**-9)
        sub_samples = e4m3.quantize_elements(
            jnp.full((50_000,), sub_target, dtype=jnp.float32), "stochastic", key
        )
        assert abs(float(jnp.mean(sub_samples)) - sub_target) < 0.02 * (2.0**-9)

        with pytest.raises(ValueError, match="Stochastic rounding"):
            fp4.quantize_elements(jnp.ones((4,), dtype=jnp.float32), "stochastic", None)
        with pytest.raises(ValueError, match="Invalid rounding mode"):
            fp4.quantize_elements(jnp.ones((4,), dtype=jnp.float32), "ceil", None)


class TestIntFormatAndRegistry:
    def test_builtin_int_formats_ranges_and_properties(self) -> None:
        expected = [
            ("int2", 2, True, False, -2.0, 1.0, "int2", True),
            ("int2_narrow", 2, True, True, -1.0, 1.0, "int2", False),
            ("ternary", 2, True, True, -1.0, 1.0, "int2", False),
            ("int3", 3, True, False, -4.0, 3.0, "int4", True),
            ("int3_narrow", 3, True, True, -3.0, 3.0, "int4", True),
            ("int4", 4, True, False, -8.0, 7.0, "int4", True),
            ("int4_narrow", 4, True, True, -7.0, 7.0, "int4", True),
            ("int5", 5, True, False, -16.0, 15.0, "int8", True),
            ("int5_narrow", 5, True, True, -15.0, 15.0, "int8", True),
            ("int6", 6, True, False, -32.0, 31.0, "int8", True),
            ("int6_narrow", 6, True, True, -31.0, 31.0, "int8", True),
            ("int7", 7, True, False, -64.0, 63.0, "int8", True),
            ("int7_narrow", 7, True, True, -63.0, 63.0, "int8", True),
            ("int8", 8, True, False, -128.0, 127.0, "int8", True),
            ("int8_narrow", 8, True, True, -127.0, 127.0, "int8", True),
            ("int16", 16, True, False, -32768.0, 32767.0, "int16", True),
            ("int16_narrow", 16, True, True, -32767.0, 32767.0, "int16", True),
            ("uint2", 2, False, False, 0.0, 3.0, "uint2", True),
            ("uint3", 3, False, False, 0.0, 7.0, "uint4", True),
            ("uint4", 4, False, False, 0.0, 15.0, "uint4", True),
            ("uint5", 5, False, False, 0.0, 31.0, "uint8", True),
            ("uint6", 6, False, False, 0.0, 63.0, "uint8", True),
            ("uint7", 7, False, False, 0.0, 127.0, "uint8", True),
            ("uint8", 8, False, False, 0.0, 255.0, "uint8", True),
            ("uint16", 16, False, False, 0.0, 65535.0, "uint16", True),
        ]
        for name, bits, signed, narrow, qmin, qmax, native_dt, supports_zp in expected:
            fmt = formats.get(name)
            assert isinstance(fmt, IntFormat)
            assert fmt.bits == bits
            assert fmt.signed is signed
            assert fmt.narrow is narrow
            assert fmt.qmin == qmin
            assert fmt.qmax == qmax
            assert fmt.outer_step_width == 1.0
            assert fmt.native_dtype == native_dt
            assert fmt.is_floating is False
            assert fmt.supports_zero_point is supports_zp
            assert formats.from_descriptor(fmt.to_descriptor()) == fmt

        assert formats.get("ternary") is formats.get("int2_narrow")
        assert formats.get("ternary").name == "int2_narrow"

        # Invalid IntFormat constructions
        with pytest.raises(ValueError, match="narrow=True"):
            IntFormat(bits=8, signed=False, narrow=True)
        for bad_bits in (0, 1, 9, 12, 32, True):
            with pytest.raises(ValueError, match="bits"):
                IntFormat(bits=bad_bits)  # type: ignore[arg-type]

        # Unsigned + symmetric rejected by Encoding
        with pytest.raises(ValueError, match="Symmetric"):
            Encoding(formats.get("uint8"), (ScaleLevel(Tensor(), "float32", True),))
        # ternary + asymmetric rejected by Encoding
        with pytest.raises(ValueError, match="Asymmetric"):
            Encoding(formats.get("ternary"), (ScaleLevel(Tensor(), "float32", False),))

        # IntFormat.encode sanitizes NaN -> 0, ±Inf -> [qmin, qmax]
        i4n = formats.get("int4_narrow")
        encoded = i4n.encode(
            jnp.array([np.nan, -np.inf, np.inf, -99.0, 99.0, -0.0], dtype=jnp.float32)
        )
        np.testing.assert_array_equal(
            np.asarray(i4n.decode(encoded)), np.array([0.0, -7.0, 7.0, -7.0, 7.0, 0.0])
        )

    @pytest.mark.parametrize("name", ["int2", "uint2"])
    def test_two_bit_casts_can_share_a_program_with_reductions(self, name: str) -> None:
        # Fusing either side of the cast with a reduction has corrupted CUDA
        # input and output buffers on small matrices.
        fmt = formats.get(name)
        x = np.random.default_rng(42).standard_normal((12, 8), dtype=np.float32) * 1.5
        expected = np.clip(np.rint(x), fmt.qmin, fmt.qmax)
        codes, total = jax.jit(lambda a: (fmt.encode(jnp.rint(a)), jnp.sum(a)))(
            jnp.asarray(x)
        )
        np.testing.assert_array_equal(np.asarray(codes, np.int8), expected)
        np.testing.assert_allclose(total, x.sum(), atol=1e-5)
        decoded_sum = jax.jit(lambda c: jnp.sum(fmt.decode(c)))(codes)
        assert float(decoded_sum) == expected.sum()

        # A channel scale and a boolean reduction exercise a different
        # CUDA kernel from summing the decoded values directly.
        @jax.jit
        def finite(codes, scale):
            return jnp.all(jnp.isfinite(fmt.decode(codes) * scale))

        matrix = jnp.tile(codes[:8], (2, 8))
        scale = jnp.ones((16, 1), dtype=jnp.float32)
        assert finite(matrix, scale)
        assert not finite(matrix, scale.at[-1, 0].set(jnp.inf))

    @pytest.mark.parametrize(
        ("width", "whole_bytes"),
        [(3, False), (7, True), (16, False), (64, False)],
    )
    def test_fused_matrix_vector_products_read_both_signed_nibbles(
        self, width, whole_bytes
    ):
        fmt = formats.get("int4")
        rng = np.random.default_rng(16)
        weights = rng.integers(-8, 8, (2, width, width), dtype=np.int8)
        scales = rng.choice([0.5, 1.0], (2, width, 1)).astype(np.float32)
        row = rng.integers(-1, 2, (1, width)).astype(np.float32)
        target = rng.integers(-2, 3, (1, width)).astype(np.float32)

        def decode(codes):
            if whole_bytes:
                return _to_whole_bytes(codes).astype(jnp.float32)
            return fmt.decode(codes)

        @jax.jit
        def loss(a, b, sa, sb, x, y):
            hidden = x @ (decode(a) * sa).T
            prediction = hidden @ (decode(b) * sb).T
            return jnp.square(prediction - y).mean()

        first, second = weights * scales
        expected = np.square(row @ first.T @ second.T - target).mean()
        actual = loss(
            *(jnp.asarray(w, jnp.int4) for w in weights), *scales, row, target
        )
        np.testing.assert_allclose(actual, expected, rtol=2e-6)

    def test_from_native_dtype_disambiguation(self) -> None:
        assert formats.from_native_dtype("int8") == formats.get("int8")
        assert formats.from_native_dtype(
            "int8", qmin=-127.0, qmax=127.0
        ) == formats.get("int8_narrow")
        assert formats.from_native_dtype("int4", qmin=-7.0, qmax=7.0) == formats.get(
            "int4_narrow"
        )
        assert formats.from_native_dtype("int4", qmin=-4.0, qmax=3.0) == formats.get(
            "int3"
        )
        assert formats.from_native_dtype("int4", qmin=-3.0, qmax=3.0) == formats.get(
            "int3_narrow"
        )
        assert formats.from_native_dtype("uint4", qmin=0.0, qmax=7.0) == formats.get(
            "uint3"
        )
        assert formats.from_native_dtype("int8", qmin=-32.0, qmax=31.0) == formats.get(
            "int6"
        )
        assert formats.from_native_dtype("int8", qmin=-15.0, qmax=15.0) == formats.get(
            "int5_narrow"
        )
        assert formats.from_native_dtype("float8_e4m3fn") == formats.get("fp8_e4m3fn")
        assert formats.from_native_dtype(
            "float8_e4m3fn", qmin=-448.0, qmax=448.0
        ) == formats.get("fp8_e4m3fn")
        assert formats.from_native_dtype(
            "float8_e5m2", qmin=-57344.0, qmax=57344.0
        ) == formats.get("fp8_e5m2")
        assert formats.from_native_dtype(
            "float4_e2m1fn", qmin=-6.0, qmax=6.0
        ) == formats.get("fp4_e2m1fn")

        with pytest.raises(ValueError, match="float8_e8m0fnu"):
            formats.from_native_dtype("float8_e8m0fnu")
        with pytest.raises(ValueError, match="both be provided"):
            formats.from_native_dtype("int8", qmin=-128.0)
        with pytest.raises(ValueError, match="both be provided"):
            formats.from_native_dtype("int8", qmax=127.0)
        with pytest.raises(ValueError, match="do not match"):
            formats.from_native_dtype("float8_e4m3fn", qmin=-400.0, qmax=400.0)
        with pytest.raises(ValueError, match="No built-in IntFormat"):
            formats.from_native_dtype("int8", qmin=-100.0, qmax=100.0)
        with pytest.raises(ValueError, match="Unknown native_dtype"):
            formats.from_native_dtype("float32")

    def test_codebook_format_and_nf4(self) -> None:
        nf4 = formats.get("nf4")
        assert isinstance(nf4, CodebookFormat)
        assert nf4.levels == NF4_LEVELS
        assert nf4.bits == 4
        assert nf4.native_dtype == "uint4"
        assert nf4.is_floating is False
        assert nf4.supports_zero_point is False
        assert nf4.qmin == -1.0
        assert nf4.qmax == 1.0
        assert nf4.outer_step_width == pytest.approx(1.0 - NF4_LEVELS[-2])
        assert formats.from_descriptor(nf4.to_descriptor()) == nf4

        # Round-trip exact levels via uint4 encode/decode
        lvls = jnp.asarray(NF4_LEVELS, dtype=jnp.float32)
        codes = nf4.encode(lvls)
        assert codes.dtype == jnp.dtype("uint4")
        np.testing.assert_array_equal(
            np.asarray(codes, dtype=np.int32), np.arange(16, dtype=np.int32)
        )
        _assert_f32_bitwise_equal(nf4.decode(codes), lvls)

        # Test both sides of each FP32 decision, including boundaries that
        # move by one ULP when the exact midpoint is stored in float32.
        values = np.asarray(NF4_LEVELS, np.float32)
        mids = (values[:-1] + values[1:]) / 2
        probes = np.stack(
            [np.nextafter(mids, -np.inf), mids, np.nextafter(mids, np.inf)]
        )
        distances = np.abs(probes[..., None] - values)
        nearest = distances == distances.min(axis=-1, keepdims=True)
        # An exact tie chooses the even code.
        expected = np.argmax(nearest * (2 - (np.arange(16) % 2)), axis=-1)
        np.testing.assert_array_equal(
            jax.jit(nf4.encode)(jnp.asarray(probes)).astype(jnp.int32), expected
        )

        # Tie-breaking toward even index
        cb = CodebookFormat("sym4", (-1.0, -0.5, 0.5, 1.0))
        # Midpoints: -0.75 (between idx 0 even and idx 1 odd -> idx 0), 0.0 (idx 1 odd vs idx 2 even -> idx 2),
        # 0.75 (idx 2 even vs idx 3 odd -> idx 2)
        mids = jnp.array([-0.75, 0.0, 0.75], dtype=jnp.float32)
        _assert_f32_bitwise_equal(
            cb.quantize_elements(mids, "nearest", None), np.array([-1.0, 0.5, 0.5])
        )

        # Floor and unbiased stochastic on CodebookFormat
        _assert_f32_bitwise_equal(
            cb.quantize_elements(
                jnp.array([-2.0, -0.6, 0.0, 0.9, 2.0], dtype=jnp.float32), "floor", None
            ),
            np.array([-1.0, -1.0, -0.5, 0.5, 1.0]),
        )
        samples = cb.quantize_elements(
            jnp.full((40_000,), 0.25, dtype=jnp.float32),
            "stochastic",
            jax.random.key(9),
        )
        assert abs(float(jnp.mean(samples)) - 0.25) < 0.02

        # Validation failures: float32 monotonicity, zero-spanning, length
        with pytest.raises(ValueError, match="strictly ascending"):
            CodebookFormat("dup_f32", (-1.0, 0.0, 1.0, 1.0 + 1e-12))
        with pytest.raises(ValueError, match="span zero"):
            CodebookFormat("pos_only", (0.1, 0.5, 1.0))
        with pytest.raises(ValueError, match="between 2 and 256"):
            CodebookFormat("too_small", (0.0,))
        with pytest.raises(ValueError, match="finite"):
            CodebookFormat("inf_lvl", (-1.0, 0.0, float("inf")))

        # >16 levels uses uint8 and round-trips encode/decode cleanly
        cb20 = CodebookFormat("cb20", tuple(np.linspace(-1.0, 1.0, 20).tolist()))
        assert cb20.native_dtype == "uint8"
        assert cb20.bits == 5
        cb20_lvls = jnp.asarray(cb20.levels, dtype=jnp.float32)
        cb20_codes = cb20.encode(cb20_lvls)
        assert cb20_codes.dtype == jnp.uint8
        _assert_f32_bitwise_equal(cb20.decode(cb20_codes), cb20_lvls)

        # -0.0 level canonicalized to +0.0, and wide-span stochastic rounding avoids float32 overflow
        cb_neg0 = CodebookFormat("neg_zero", (-1.0, -0.0, 1.0))
        assert np.copysign(1.0, cb_neg0.levels[1]) == 1.0
        cb_wide = CodebookFormat("wide", (-3e38, 0.0, 3e38))
        wide_out = cb_wide.quantize_elements(
            jnp.array([-1.5e38, 1.5e38], dtype=jnp.float32),
            "stochastic",
            jax.random.key(17),
        )
        assert bool(jnp.all(jnp.isfinite(wide_out)))

    def test_registry_errors_and_custom_registration(self) -> None:
        assert "int4_narrow" in formats.list_formats()
        assert "nf4" in formats.list_formats()

        with pytest.raises(ValueError, match="Unknown format"):
            formats.get("nonexistent_fmt")
        with pytest.raises(ValueError, match="Cannot overwrite built-in format kind"):
            formats.register("int", lambda d: formats.get("int4"))
        with pytest.raises(ValueError, match="Cannot overwrite built-in format name"):
            formats.register(
                "custom_tmp_reject",
                lambda d: formats.get("int4"),
                aliases=[("int4", formats.get("int4"))],
            )
        with pytest.raises(ValueError, match="Unknown format descriptor kind"):
            formats.from_descriptor({"kind": "unknown_kind"})
        with pytest.raises(ValueError, match="exact keys"):
            formats.from_descriptor(
                {"kind": "int", "bits": 4, "signed": True, "narrow": False, "extra": 1}
            )

        @dataclass(frozen=True)
        class _DummyFormat:
            name: str = "dummy_custom"
            bits: int = 4
            native_dtype: str = "int4"
            is_floating: bool = False
            supports_zero_point: bool = False
            qmin: float = -1.0
            qmax: float = 1.0
            outer_step_width: float = 1.0

            def quantize_elements(
                self, x_scaled: jax.Array, rounding: str, key: jax.Array | None
            ) -> jax.Array:
                del rounding, key
                return jnp.clip(jnp.rint(x_scaled), -1.0, 1.0)

            def encode(self, q_float32: jax.Array) -> jax.Array:
                return q_float32.astype(jnp.int4)

            def decode(self, codes: jax.Array) -> jax.Array:
                return codes.astype(jnp.float32)

            def to_descriptor(self) -> dict[str, Any]:
                return {"kind": "dummy_test_kind"}

        dummy = _DummyFormat()
        saved_kinds = dict(formats._KIND_FACTORIES)
        saved_names = dict(formats._NAME_REGISTRY)
        try:
            formats.register(
                "dummy_test_kind", lambda _d: dummy, aliases=[("dummy_alias", dummy)]
            )
            assert formats.get("dummy_alias") == dummy
            assert formats.from_descriptor({"kind": "dummy_test_kind"}) == dummy
        finally:
            formats._KIND_FACTORIES.clear()
            formats._KIND_FACTORIES.update(saved_kinds)
            formats._NAME_REGISTRY.clear()
            formats._NAME_REGISTRY.update(saved_names)

    def test_lanes_and_pad_helpers(self) -> None:
        assert lanes_per_byte(2) == 4
        assert lanes_per_byte(3) == 2
        assert lanes_per_byte(4) == 2
        assert lanes_per_byte(5) == 1
        assert lanes_per_byte(8) == 1
        assert compute_pad_last(5, 4) == 1
        assert compute_pad_last(6, 4) == 0
        assert compute_pad_last(5, 2) == 3
        assert compute_pad_last(0, 4) == 0
        assert compute_pad_last(5, 8) == 0

        with pytest.raises(ValueError, match="positive int"):
            lanes_per_byte(0)
        with pytest.raises(ValueError, match="non-negative int"):
            compute_pad_last(-1, 4)

    def test_format_validation_and_error_paths(self) -> None:
        any_val: Any = 1
        # IntFormat bool checks
        with pytest.raises(ValueError, match="signed"):
            IntFormat(4, signed=any_val)
        with pytest.raises(ValueError, match="narrow"):
            IntFormat(4, narrow=any_val)

        # FloatFormat validation
        with pytest.raises(ValueError, match="Unsupported FloatFormat name"):
            FloatFormat("fp8_bad", e=4, m=3, bias=7, has_inf=False)
        with pytest.raises(ValueError, match="positive int"):
            FloatFormat("fp8_e4m3fn", e=0, m=3, bias=7, has_inf=False)
        with pytest.raises(ValueError, match="has_inf and has_nan"):
            FloatFormat("fp8_e4m3fn", e=4, m=3, bias=7, has_inf=any_val)
        with pytest.raises(ValueError, match="mantissa bits"):
            FloatFormat("fp8_e4m3fn", e=4, m=23, bias=7, has_inf=False)
        with pytest.raises(ValueError, match="do not match canonical"):
            FloatFormat("fp8_e4m3fn", e=5, m=2, bias=15, has_inf=True)

        # CodebookFormat validation & rounding errors
        with pytest.raises(ValueError, match="non-empty str"):
            CodebookFormat("", (-1.0, 1.0))
        with pytest.raises(ValueError, match="tuple of floats"):
            CodebookFormat("cb", cast(Any, [-1.0, 1.0]))
        with pytest.raises(ValueError, match="finite floats"):
            CodebookFormat("cb", cast(Any, (-1.0, "bad", 1.0)))
        assert CodebookFormat("int_lvls", (-1, 0, 1)).levels == (-1.0, 0.0, 1.0)
        cb = formats.get("nf4")
        with pytest.raises(ValueError, match="Invalid rounding mode"):
            cb.quantize_elements(jnp.zeros((2,), dtype=jnp.float32), "bad", None)
        with pytest.raises(ValueError, match="PRNG key"):
            cb.quantize_elements(jnp.zeros((2,), dtype=jnp.float32), "stochastic", None)

        # Registry & descriptor error paths
        with pytest.raises(ValueError, match="must be a dict"):
            formats.from_descriptor(cast(Any, "not_a_dict"))
        with pytest.raises(ValueError, match="exact keys"):
            formats.from_descriptor({"kind": "float", "name": "fp8_e4m3fn", "extra": 1})
        with pytest.raises(ValueError, match="Unknown FloatFormat"):
            formats.from_descriptor({"kind": "float", "name": "fp8_unknown"})
        with pytest.raises(ValueError, match="exact keys"):
            formats.from_descriptor({"kind": "codebook", "name": "x"})
        with pytest.raises(ValueError, match="list or tuple"):
            formats.from_descriptor({"kind": "codebook", "name": "x", "levels": "bad"})
        with pytest.raises(ValueError, match="non-empty str"):
            formats.register("", lambda d: formats.get("int4"))
        with pytest.raises(ValueError, match="callable"):
            formats.register("non_callable_kind", cast(Any, "not_fn"))
        with pytest.raises(ValueError, match="non-empty str"):
            formats.register(
                "bad_alias_kind",
                lambda d: formats.get("int4"),
                aliases=[("", formats.get("int4"))],
            )
        with pytest.raises(ValueError, match="native_dtype must be a str"):
            formats.from_native_dtype(cast(Any, 123))
        with pytest.raises(ValueError, match="finite real numbers"):
            formats.from_native_dtype("int8", qmin=float("nan"), qmax=127.0)

    def test_single_draw_float_sr_and_codebook_explicit_sharding(self) -> None:
        # FloatFormat.quantize_elements uses a single Threefry draw across subnormal & normal lanes
        fmt_e4 = formats.get("fp8_e4m3fn")
        key = jax.random.key(99)
        x_mix = jnp.array(
            [1e-3, 3e-3, 1.25, 1.375, -0.005, -2.125, 5.75, 0.0], dtype=jnp.float32
        )
        jaxpr = jax.make_jaxpr(
            lambda v, k: fmt_e4.quantize_elements(v, "stochastic", k)
        )(x_mix, key)
        threefry_calls = [
            e
            for e in jaxpr.jaxpr.eqns
            if e.primitive.name == "jit"
            and e.params.get("name") == "_threefry_u32_impl"
        ]
        assert len(threefry_calls) == 1

        # Verify unbiased expectation across subnormal and normal values
        keys = jax.random.split(key, 512)
        samples = jax.vmap(lambda k: fmt_e4.quantize_elements(x_mix, "stochastic", k))(
            keys
        )
        np.testing.assert_allclose(
            np.asarray(jnp.mean(samples, axis=0)),
            np.asarray(x_mix),
            atol=5e-2,
            rtol=5e-2,
        )

        # CodebookFormat stochastic rounding respects AxisType.Explicit sharding via like=x
        devices = jax.devices()
        if len(devices) >= 4:
            mesh_exp = jax.sharding.Mesh(
                np.array(devices[:4]).reshape(2, 2),
                ("dp", "tp"),
                axis_types=(
                    jax.sharding.AxisType.Explicit,
                    jax.sharding.AxisType.Explicit,
                ),
            )
            nf4 = formats.get("nf4")
            x_host = jnp.linspace(-0.9, 0.9, 32, dtype=jnp.float32).reshape(4, 8)
            with jax.set_mesh(mesh_exp):
                sh = jax.sharding.NamedSharding(
                    mesh_exp, jax.sharding.PartitionSpec("dp", "tp")
                )
                x_sh = jax.device_put(x_host, sh)
                out_sh = jax.jit(lambda v: nf4.quantize_elements(v, "stochastic", key))(
                    x_sh
                )
                assert out_sh.sharding == sh
            np.testing.assert_array_equal(
                np.asarray(out_sh),
                np.asarray(nf4.quantize_elements(x_host, "stochastic", key)),
            )
