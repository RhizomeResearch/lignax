"""Unit, conformance, AD/vmap coalescing, QArray isolation, statistical, and multi-device CPU tests for lignax.compute."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import jax
import jax.export
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from tests.conftest import (
    assert_aux_data_allowed,
    assert_bitwise_equal,
    assert_int4_scan_gradient,
    combine_tree_with_none,
    partition_tree_with_none,
)

import lignax
from lignax import export_ops, formats
from lignax import presets as core_presets
from lignax.compute import (
    HIGH_PRECISION,
    Capabilities,
    FourOverSixQuantizer,
    GemmSpec,
    HighPrecisionPass,
    MsEdenQuantizer,
    Policy,
    QSpecQuantizer,
    QuantizeContext,
    RHTConfig,
    ShardAxes,
    _backends,
    _capabilities,
    _policy,
    capabilities,
    dot_general,
    einsum,
    explain_policy,
    linear,
    presets,
)
from lignax.errors import ComputeCompatibilityError
from lignax.qarray import QArray, quantize
from lignax.quantizer import DynamicQuantizer, FakeQuantized
from lignax.spec import (
    AbsMax,
    Block,
    Block2D,
    Channel,
    Encoding,
    QSpec,
    ScaleLevel,
    Tensor,
    absmax,
    minmax,
)

# ---------------------------------------------------------------------------
# Standalone Paper Reference Oracles & Researcher Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _CustomInt8Quantizer:
    """Custom researcher OperandQuantizer validating extensibility & JSON fail-closed behavior."""

    scale_mult: float = 1.0

    @property
    def encoding(self) -> Encoding:
        return Encoding(formats.get("int8"), (ScaleLevel(Tensor(), "float32", True),))

    @property
    def requires_key(self) -> bool:
        return False

    @property
    def contracting_multiple(self) -> int:
        return 1

    def quantize_operand(
        self, x_canon: jax.Array, *, key: jax.Array | None, ctx: QuantizeContext
    ) -> QArray:
        del key
        x_f32 = x_canon.astype(jnp.float32)
        amax = jnp.max(jnp.abs(x_f32), keepdims=True)
        s = jnp.where(amax == 0.0, 1.0, amax / jnp.float32(127.0)) * jnp.float32(
            self.scale_mult
        )
        codes = ctx.quantize(x_f32 / s, "int8", rounding="nearest")
        return QArray.from_parts(
            codes, s, self.encoding, compute_dtype=x_canon.dtype, packed=False
        )


def _ref_four_over_six_np(
    x_np: np.ndarray, *, block2d: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standalone NumPy reference for Four-Over-Six NVFP4 (arXiv:2512.02010 §3.3)."""
    x = np.asarray(x_np, dtype=np.float32)
    b_dim, m_dim, k_dim = x.shape
    if block2d:
        xv = x.reshape(b_dim, m_dim // 16, 16, k_dim // 16, 16)
        red_axes = (2, 4)
        s_shape = (b_dim, m_dim // 16, k_dim // 16)
        sv_shape = (b_dim, m_dim // 16, 1, k_dim // 16, 1)
    else:
        xv = x.reshape(b_dim, m_dim, k_dim // 16, 16)
        red_axes = (3,)
        s_shape = (b_dim, m_dim, k_dim // 16)
        sv_shape = (b_dim, m_dim, k_dim // 16, 1)

    amax_b = np.max(np.abs(xv), axis=red_axes)
    amax_g = np.max(amax_b, keepdims=True)
    scale_floor = np.finfo(np.float32).tiny / 2.0**-9
    s_global = np.where(
        amax_g == 0.0,
        1.0,
        np.maximum(amax_g.astype(np.float64) / (6.0 * 256.0), scale_floor),
    ).astype(np.float32)
    ab = amax_b / s_global

    def _q_e4m3(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        clamped = np.clip(raw, np.float32(2.0**-9), np.float32(448.0)).astype(
            np.float32
        )
        codes = clamped.astype(ml_dtypes.float8_e4m3fn)
        return codes, codes.astype(np.float32)

    def _q_fp4(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        clamped = np.clip(v, np.float32(-6.0), np.float32(6.0)).astype(np.float32)
        codes = clamped.astype(ml_dtypes.float4_e2m1fn)
        return codes, codes.astype(np.float32)

    s6_c, s6_f = _q_e4m3(ab / np.float32(6.0))
    s4_c, s4_f = _q_e4m3(ab / np.float32(4.0))
    q6_c, q6_f = _q_fp4(xv / (s6_f.reshape(sv_shape) * s_global.item()))
    q4_c, q4_f = _q_fp4(xv / (s4_f.reshape(sv_shape) * s_global.item()))

    # Compute reference errors directly on the decoded grids in
    # float64, including at the smallest and largest FP32 scales.
    g = np.float64(s_global.item())
    err6 = (
        xv.astype(np.float64) - (s6_f.reshape(sv_shape) * q6_f).astype(np.float64) * g
    )
    err4 = (
        xv.astype(np.float64) - (s4_f.reshape(sv_shape) * q4_f).astype(np.float64) * g
    )
    mse6 = np.sum(err6 * err6, axis=red_axes)
    mse4 = np.sum(err4 * err4, axis=red_axes)
    use_four = mse4 < mse6
    s_best = np.where(use_four, s4_c, s6_c).reshape(s_shape)
    q_best = np.where(use_four.reshape(sv_shape), q4_c, q6_c).reshape(x.shape)
    return q_best, s_best, s_global


def _ref_decoded_four_over_six(x: jax.Array | np.ndarray) -> np.ndarray:
    k = x.shape[-1]
    padded = np.pad(np.asarray(x), ((0, 0), (0, -k % 16)))
    codes, scale, outer = _ref_four_over_six_np(padded[None])
    steps = np.repeat(scale.astype(np.float32), 16, axis=-1) * outer.item()
    return (codes.astype(np.float32) * steps)[0, :, :k]


def _ref_deepseek_fp8_blockwise_np(x_np: np.ndarray, w_np: np.ndarray) -> np.ndarray:
    """Standalone NumPy reference for DeepSeek-V3 1x128 x 128x128 FP8 blockwise linear."""
    x = np.asarray(x_np, dtype=np.float32)
    w = np.asarray(w_np, dtype=np.float32)
    m_dim, k_dim = x.shape
    n_dim, _ = w.shape

    xv = x.reshape(m_dim, k_dim // 128, 128)
    sx = np.max(np.abs(xv), axis=-1, keepdims=True) / np.float32(448.0)
    sx = np.where(sx == 0.0, np.float32(1.0), np.maximum(sx, np.float32(1e-7)))
    qx = np.clip(xv / sx, np.float32(-448.0), np.float32(448.0)).astype(
        ml_dtypes.float8_e4m3fn
    )
    xdq = (qx.astype(np.float32) * sx).reshape(m_dim, k_dim)

    wv = w.reshape(n_dim // 128, 128, k_dim // 128, 128)
    sw = np.max(np.abs(wv), axis=(1, 3), keepdims=True) / np.float32(448.0)
    sw = np.where(sw == 0.0, np.float32(1.0), np.maximum(sw, np.float32(1e-7)))
    qw = np.clip(wv / sw, np.float32(-448.0), np.float32(448.0)).astype(
        ml_dtypes.float8_e4m3fn
    )
    wdq = (qw.astype(np.float32) * sw).reshape(n_dim, k_dim)
    return xdq @ wdq.T


def _make_deepseek_v3_policy() -> Policy:
    act_q = QSpec(
        Encoding(
            formats.get("fp8_e4m3fn"),
            (ScaleLevel(Block(-1, 128), "float32", True),),
        ),
        absmax,
    )
    wt_q = QSpec(
        Encoding(
            formats.get("fp8_e4m3fn"),
            (ScaleLevel(Block2D((-2, -1), (128, 128)), "float32", True),),
        ),
        absmax,
    )
    return Policy(
        fprop=GemmSpec(act_q, wt_q),
        grad_lhs=GemmSpec(act_q, wt_q),
        grad_rhs=GemmSpec(act_q, act_q),
    )


_ALL_HP_POLICY = Policy(HIGH_PRECISION, HIGH_PRECISION, HIGH_PRECISION)


def _rel_norm_err(actual: jax.Array, expected: jax.Array) -> float:
    a = np.asarray(actual, dtype=np.float64)
    b = np.asarray(expected, dtype=np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def _without_grad_rhs_rht(pol: Policy) -> Policy:
    assert isinstance(pol.grad_rhs, GemmSpec)
    return replace(
        pol,
        grad_rhs=GemmSpec(pol.grad_rhs.lhs, pol.grad_rhs.rhs, rht=None),
    )


def _make_w4a16_policy() -> Policy:
    w4 = QSpec(
        Encoding(
            formats.get("int4_narrow"),
            (ScaleLevel(Channel((-1,)), "float32", True),),
        ),
        absmax,
    )
    return Policy(
        fprop=GemmSpec(HIGH_PRECISION, w4),
        grad_lhs=HIGH_PRECISION,
        grad_rhs=HIGH_PRECISION,
    )


# ---------------------------------------------------------------------------
# 1. Policy Descriptors, Quantizer Validation, JSON/Fingerprint, & PRNG Split
# ---------------------------------------------------------------------------


class TestPolicyDescriptorsAndSerialization:
    def test_aux_data_validation_json_and_fingerprints_all_presets(self) -> None:
        assert HIGH_PRECISION == HighPrecisionPass()
        assert HIGH_PRECISION.requires_key is False
        assert_aux_data_allowed(HIGH_PRECISION)
        assert_aux_data_allowed(RHTConfig(16))
        assert_aux_data_allowed(ShardAxes.column_parallel(tp=("tp",), dp=("dp",)))

        seen_fps: set[str] = set()
        for name in presets.__all__:
            pol = getattr(presets, name)
            assert isinstance(pol, Policy)
            assert_aux_data_allowed(pol)
            d = pol.to_dict()
            assert d["schema_version"] == (2 if name == "nvfp4_quartet_ii" else 1)
            assert Policy.from_dict(d) == pol
            j = pol.to_json()
            assert Policy.from_json(j) == pol
            fp = pol.fingerprint()
            assert fp.startswith("sha256:") and len(fp) == len("sha256:") + 64
            assert fp not in seen_fps
            seen_fps.add(fp)

        # Version 1 cast descriptors preserve their numeric meaning even as presets evolve.
        quartet = presets.nvfp4_quartet_ii
        descriptor = quartet.to_dict()
        descriptor.pop("backward_from_forward")
        descriptor["schema_version"] = 1
        independent = Policy.from_dict(descriptor)
        assert independent == replace(quartet, backward_from_forward=False)
        assert independent.to_dict() == descriptor

        # Policy.requires_key reflects stochastic/RHT passes accurately
        assert presets.fp8_tensorwise.requires_key is False
        assert presets.fp8_rowwise.requires_key is False
        assert presets.mxfp8.requires_key is False
        assert presets.mxfp8_hybrid.requires_key is False
        assert presets.mxfp8.grad_lhs == presets.mxfp8.grad_rhs == presets.mxfp8.fprop
        assert presets.mxfp8_hybrid.grad_lhs == presets.mxfp8_hybrid.grad_rhs
        assert presets.mxfp8_hybrid.fprop == presets.mxfp8.fprop
        assert presets.nvfp4.requires_key is True
        assert presets.nvfp4.fprop.requires_key is False
        assert presets.mxfp4.requires_key is True
        assert presets.nvfp4_four_over_six.requires_key is True
        assert presets.nvfp4_quartet_ii.requires_key is True

        # Policy.with_high_precision replaces selected passes cleanly
        row_gw_hp = presets.fp8_rowwise.with_high_precision(grad_rhs=True)
        assert row_gw_hp.fprop == presets.fp8_rowwise.fprop
        assert row_gw_hp.grad_lhs == presets.fp8_rowwise.grad_lhs
        assert row_gw_hp.grad_rhs is HIGH_PRECISION
        assert Policy.from_json(row_gw_hp.to_json()) == row_gw_hp
        assert (
            presets.fp8_rowwise.with_high_precision(
                fprop=True, grad_lhs=True, grad_rhs=True
            )
            == _ALL_HP_POLICY
        )

    @pytest.mark.parametrize(
        ("payload", "match"),
        [
            ('{"schema_version": NaN}', "Non-finite"),
            (
                '{"schema_version":1,"fprop":"high_precision","grad_lhs":"high_precision","grad_rhs":"high_precision","pad_contracting":true,"qarray_bwd":NaN}',
                "Non-finite",
            ),
            ("[]", "got list"),
            ('{"schema_version":99}', "Invalid Policy descriptor keys"),
            ('{"schema_version":1,"extra":1}', "Invalid Policy descriptor keys"),
            (
                '{"schema_version":1,"fprop":"high_precision","grad_lhs":"high_precision","grad_rhs":"high_precision","pad_contracting":true,"qarray_bwd":"error","unexpected":1}',
                "Invalid Policy descriptor keys",
            ),
            (
                '{"schema_version":1,"fprop":{"kind":"bad"},"grad_lhs":"high_precision","grad_rhs":"high_precision","pad_contracting":true,"qarray_bwd":"error"}',
                "Unknown pass descriptor kind",
            ),
        ],
    )
    def test_policy_from_json_rejects_malformed_payloads(
        self, payload: str, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            Policy.from_json(payload)

    def test_policy_from_dict_rejects_bad_version_and_extra_keys(self) -> None:
        with pytest.raises(ValueError, match="schema_version"):
            Policy.from_dict({**presets.fp8_rowwise.to_dict(), "schema_version": 3})
        with pytest.raises(ValueError, match="backward_from_forward"):
            Policy.from_dict({**presets.fp8_rowwise.to_dict(), "schema_version": 2})
        with pytest.raises(ValueError, match="Invalid Policy descriptor keys"):
            Policy.from_dict(
                {**presets.nvfp4_quartet_ii.to_dict(), "schema_version": 1}
            )
        with pytest.raises(ValueError, match="must be a bool"):
            Policy.from_dict(
                {**presets.nvfp4_quartet_ii.to_dict(), "backward_from_forward": 1}
            )
        with pytest.raises(ValueError, match="deterministic"):
            replace(presets.nvfp4_quartet_ii, fprop=presets.nvfp4.grad_rhs)
        with pytest.raises(ValueError, match="Invalid Policy descriptor keys"):
            Policy.from_dict({**presets.fp8_rowwise.to_dict(), "extra": 1})

    def test_custom_quantizer_serialization_fails_closed_and_descriptor_guards(
        self,
    ) -> None:
        custom_pol = Policy(
            fprop=GemmSpec(_CustomInt8Quantizer(), _CustomInt8Quantizer()),
            grad_lhs=HIGH_PRECISION,
            grad_rhs=HIGH_PRECISION,
        )
        assert_aux_data_allowed(custom_pol)
        with pytest.raises(TypeError, match="custom OperandQuantizer"):
            custom_pol.to_dict()
        with pytest.raises(TypeError, match="custom OperandQuantizer"):
            custom_pol.to_json()
        with pytest.raises(TypeError, match="custom OperandQuantizer"):
            custom_pol.fingerprint()

        # RHTConfig guards
        for bad_bs in (8, 24, 256, True, "16"):
            with pytest.raises(ValueError, match="block_size"):
                RHTConfig(bad_bs)  # ty: ignore[invalid-argument-type]

        # ShardAxes constructors and validation guards
        assert ShardAxes.data_parallel(("dp",)) == ShardAxes(lhs_free=("dp",))
        assert ShardAxes.column_parallel(tp=("tp",), dp=("dp",)) == ShardAxes(
            lhs_free=("dp",), rhs_free=("tp",)
        )
        assert ShardAxes.row_parallel(tp=("tp",), dp=("dp",)) == ShardAxes(
            lhs_free=("dp",), contract=("tp",)
        )
        with pytest.raises(TypeError, match="not a bare str"):
            ShardAxes(batch="dp")  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="empty axis"):
            ShardAxes(batch=("",))
        with pytest.raises(ValueError, match="more than once"):
            ShardAxes(lhs_free=("dp",), contract=("dp",))
        with pytest.raises(ValueError, match="more than once"):
            ShardAxes(batch=("a", "a"))

        # QSpecQuantizer rejects Fixed and Learned
        with pytest.raises(ValueError, match="dynamic RangeEstimator"):
            QSpecQuantizer(core_presets.a8_static_per_tensor)
        with pytest.raises(ValueError, match="dynamic RangeEstimator"):
            QSpecQuantizer(core_presets.w4_per_channel)

        # FourOverSixQuantizer and MsEdenQuantizer validation
        with pytest.raises(ValueError, match="FourOverSixQuantizer requires"):
            FourOverSixQuantizer(core_presets.mxfp4.encoding)
        with pytest.raises(ValueError, match="rounding"):
            FourOverSixQuantizer(core_presets.nvfp4.encoding, rounding="floor")  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="block_size"):
            MsEdenQuantizer(block_size=1)
        with pytest.raises(ValueError, match="rht_group_size"):
            MsEdenQuantizer(block_size=16, rht_group_size=24)
        with pytest.raises(ValueError, match="global_scale_headroom"):
            MsEdenQuantizer(global_scale_headroom=500.0)
        with pytest.raises(ValueError, match="eps"):
            MsEdenQuantizer(eps=0.0)

        # GemmSpec rejects RHT + HIGH_PRECISION and enforces MsEden + RHT coupling
        with pytest.raises(ValueError, match="HIGH_PRECISION"):
            GemmSpec(HIGH_PRECISION, core_presets.nvfp4, rht=RHTConfig(16))
        with pytest.raises(ValueError, match="requires rht=RHTConfig"):
            GemmSpec(MsEdenQuantizer(16, 128), core_presets.nvfp4, rht=None)
        with pytest.raises(ValueError, match="requires rht=RHTConfig"):
            GemmSpec(MsEdenQuantizer(16, 128), core_presets.nvfp4, rht=RHTConfig(64))

        # Policy validation guards
        with pytest.raises(ValueError, match="pad_contracting"):
            Policy(HIGH_PRECISION, HIGH_PRECISION, HIGH_PRECISION, pad_contracting=1)  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="qarray_bwd"):
            Policy(HIGH_PRECISION, HIGH_PRECISION, HIGH_PRECISION, qarray_bwd="bad")  # ty: ignore[invalid-argument-type]

    def test_nine_way_prng_splitting_and_shard_axes_roles(self) -> None:
        base_key = jax.random.key(42)
        seen: set[tuple[int, ...]] = set()
        for gemm in ("fprop", "grad_lhs", "grad_rhs"):
            for role in ("lhs_sr", "rhs_sr", "rht"):
                sub = _policy._derive_role_key(base_key, gemm, role, None)
                words = tuple(int(w) for w in np.asarray(jax.random.key_data(sub)))
                assert words not in seen
                seen.add(words)
        assert len(seen) == 9

        with pytest.raises(ValueError, match="requires a PRNG key"):
            _policy._derive_role_key(None, "grad_lhs", "lhs_sr", None)

        sa = ShardAxes(
            batch=("b",), lhs_free=("dp",), rhs_free=("tp",), contract=("k",)
        )
        assert _policy._shard_axes_for_role("fprop", "rht", sa) == ("b",)
        assert _policy._shard_axes_for_role("grad_lhs", "rht", sa) == ("b",)
        assert _policy._shard_axes_for_role("grad_rhs", "rht", sa) == ("b",)
        assert _policy._shard_axes_for_role("fprop", "lhs_sr", sa) == ("b", "dp", "k")
        assert _policy._shard_axes_for_role("fprop", "rhs_sr", sa) == ("b", "tp", "k")
        assert _policy._shard_axes_for_role("grad_lhs", "lhs_sr", sa) == (
            "b",
            "dp",
            "tp",
        )
        assert _policy._shard_axes_for_role("grad_lhs", "rhs_sr", sa) == (
            "b",
            "tp",
            "k",
        )
        assert _policy._shard_axes_for_role("grad_rhs", "lhs_sr", sa) == (
            "b",
            "dp",
            "tp",
        )
        assert _policy._shard_axes_for_role("grad_rhs", "rhs_sr", sa) == (
            "b",
            "dp",
            "k",
        )


# ---------------------------------------------------------------------------
# 2. Classifier, Capabilities, & explain_policy
# ---------------------------------------------------------------------------


class TestClassifierCapabilitiesAndExplainPolicy:
    def test_classify_gemm_operands_exhaustive(self) -> None:
        def gemm(spec: _policy.PassSpec) -> GemmSpec:
            assert isinstance(spec, GemmSpec)
            return spec

        e4_t = gemm(presets.fp8_tensorwise.fprop).lhs
        e5_t = gemm(presets.fp8_tensorwise.grad_lhs).lhs
        e4_floor = QSpecQuantizer(replace(e4_t.spec, rounding="floor"))
        mx8_e4 = gemm(presets.mxfp8.fprop).lhs
        mx8_e5 = gemm(presets.mxfp8_hybrid.grad_lhs).lhs
        nv4_1d = gemm(presets.nvfp4.fprop).lhs
        nv4_2d = gemm(presets.nvfp4.fprop).rhs
        mx4 = gemm(presets.mxfp4.fprop).lhs
        int4_q = QSpecQuantizer(
            QSpec(
                Encoding(
                    formats.get("int4"), (ScaleLevel(Channel((-1,)), "float32", True),)
                ),
                absmax,
            )
        )

        assert (
            _policy.classify_gemm_operands(
                HIGH_PRECISION, HIGH_PRECISION, "native"
            ).lowering
            == "high_precision"
        )
        assert (
            _policy.classify_gemm_operands(e4_t, e4_t, "native").lowering == "xla_fp8"
        )
        assert (
            _policy.classify_gemm_operands(e5_t, e4_t, "native").lowering == "xla_fp8"
        )
        assert (
            _policy.classify_gemm_operands(e5_t, e5_t, "native").lowering
            == "unsupported"
        )
        assert (
            _policy.classify_gemm_operands(e4_floor, e4_t, "native").lowering
            == "unsupported"
        )
        assert (
            _policy.classify_gemm_operands(e4_floor, e4_t, "emulated").lowering
            == "emulated"
        )
        assert (
            _policy.classify_gemm_operands(HIGH_PRECISION, int4_q, "native").lowering
            == "unsupported"
        )
        assert (
            _policy.classify_gemm_operands(HIGH_PRECISION, int4_q, "emulated").lowering
            == "emulated"
        )

        c_mx8 = _policy.classify_gemm_operands(mx8_e5, mx8_e4, "native")
        assert (
            c_mx8.lowering == "scaled_matmul" and c_mx8.scaled_matmul_format == "mxfp8"
        )
        assert (
            _policy.classify_gemm_operands(mx8_e5, mx8_e5, "native").lowering
            == "unsupported"
        )
        c_nv4 = _policy.classify_gemm_operands(nv4_1d, nv4_2d, "native")
        assert (
            c_nv4.lowering == "scaled_matmul" and c_nv4.scaled_matmul_format == "nvfp4"
        )
        eden = MsEdenQuantizer()
        assert eden.encoding == core_presets.nvfp4.encoding
        smaller = replace(eden, block_size=8)
        assert smaller == MsEdenQuantizer(block_size=8) != eden
        assert smaller.encoding.scales[0].granularity == Block(-1, 8)
        assert (
            _policy.classify_gemm_operands(eden, eden, "native").scaled_matmul_format
            == "nvfp4"
        )
        assert (
            _policy.classify_gemm_operands(smaller, smaller, "native").lowering
            == "unsupported"
        )
        c_mx4 = _policy.classify_gemm_operands(mx4, mx4, "native")
        assert (
            c_mx4.lowering == "scaled_matmul" and c_mx4.scaled_matmul_format == "mxfp4"
        )
        # Cross-family mismatch fails closed on native
        assert (
            _policy.classify_gemm_operands(mx8_e4, nv4_1d, "native").lowering
            == "unsupported"
        )
        assert (
            _policy.classify_gemm_operands(int4_q, int4_q, "native").lowering
            == "unsupported"
        )

    def test_capabilities_lazy_memoization_and_require_hardware_enforcement(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _capabilities._clear_capabilities_cache()
        with jax.default_device(jax.devices("cpu")[0]):
            caps = capabilities()
        assert caps.platform == "cpu"
        assert caps.compute_capability is None
        assert caps.native_fp8 is False
        assert caps.native_scaled_matmul_mxfp8 is False
        assert caps.native_scaled_matmul_nvfp4 is False
        assert caps.native_scaled_matmul_mxfp4 is False
        d = caps.to_dict()
        assert d["platform"] == "cpu" and d["compute_capability"] is None

        # Monkeypatch _probe_fn to verify lazy per-lowering memoization
        probe_calls: list[str] = []

        def _fake_probe(kind: str, device: Any) -> bool:
            del device
            probe_calls.append(kind)
            return kind == "xla_fp8"

        monkeypatch.setattr(_capabilities, "_probe_fn", _fake_probe)
        _capabilities._clear_capabilities_cache()

        x = jnp.ones((16, 32), dtype=jnp.bfloat16)
        w = jnp.ones((32, 32), dtype=jnp.bfloat16)

        # require_hardware=False runs ZERO probes!
        _ = linear(
            x, w, policy=presets.fp8_rowwise, backend="native", require_hardware=False
        )
        assert probe_calls == []

        # require_hardware=True on fp8_rowwise probes ONLY xla_fp8 (once, memoized)
        _ = jax.jit(
            lambda a, b: linear(
                a,
                b,
                policy=presets.fp8_rowwise,
                backend="native",
                require_hardware=True,
            )
        )(x, w)
        assert probe_calls == ["xla_fp8"]
        _ = linear(
            x, w, policy=presets.fp8_rowwise, backend="native", require_hardware=True
        )
        assert probe_calls == ["xla_fp8"]

        # require_hardware=True on mxfp8 probes ONLY mxfp8 and fails closed
        with pytest.raises(ComputeCompatibilityError) as exc_info:
            linear(x, w, policy=presets.mxfp8, backend="native", require_hardware=True)
        assert exc_info.value.backend == "native"
        assert exc_info.value.gemm == "fprop"
        assert probe_calls == ["xla_fp8", "mxfp8"]

        # require_hardware=True + backend='emulated' raises ValueError
        with pytest.raises(ValueError, match="require_hardware=True"):
            linear(
                x,
                w,
                policy=presets.fp8_rowwise,
                backend="emulated",
                require_hardware=True,
            )

        _capabilities._clear_capabilities_cache()

    def test_explain_policy_pure_python_zero_probe_and_all_input_forms(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _boom(*_args: Any, **_kwargs: Any) -> bool:
            raise AssertionError("explain_policy must never run hardware probes")

        monkeypatch.setattr(_capabilities, "_probe_fn", _boom)

        # Shapes, Arrays, ShapeDtypeStructs
        exp_vit = explain_policy(
            presets.nvfp4,
            (197, 768),
            jax.ShapeDtypeStruct((3072, 768), jnp.bfloat16),
            backend="native",
        )
        assert exp_vit.compatible is True
        assert exp_vit.fprop.lowering == "scaled_matmul"
        assert exp_vit.fprop.hardware_native is None
        assert exp_vit.fprop.contracting_pad == 0
        # wgrad K = 197 padded to ceil(197/32)*32 = 224 -> pad_k = 27
        assert exp_vit.grad_rhs.contracting_pad == 27
        assert "PolicyExplanation:" in str(exp_vit)
        assert exp_vit.to_dict()["compatible"] is True

        # With explicit Ada Capabilities override: fp8_rowwise compatible, nvfp4 incompatible
        ada_caps = Capabilities(
            platform="gpu",
            device_kind="NVIDIA GeForce RTX 4080",
            compute_capability=(8, 9),
            jax_version=jax.__version__,
            ml_dtypes_version=ml_dtypes.__version__,
            native_fp8=True,
            native_scaled_matmul_mxfp8=False,
            native_scaled_matmul_nvfp4=False,
            native_scaled_matmul_mxfp4=False,
        )
        b200_caps = replace(
            ada_caps,
            device_kind="NVIDIA B200",
            compute_capability=(10, 0),
            native_scaled_matmul_mxfp8=True,
            native_scaled_matmul_nvfp4=True,
            native_scaled_matmul_mxfp4=True,
        )
        assert explain_policy(
            presets.fp8_rowwise, (197, 768), (3072, 768), capabilities=ada_caps
        ).compatible
        exp_nv_ada = explain_policy(
            presets.nvfp4, (197, 768), (3072, 768), capabilities=ada_caps
        )
        assert not exp_nv_ada.compatible
        assert exp_nv_ada.fprop.hardware_native is False
        assert explain_policy(
            presets.nvfp4, (197, 768), (3072, 768), capabilities=b200_caps
        ).compatible

        # Block2D non-divisible free axis fails closed in explain_policy
        exp_bad_free = explain_policy(presets.nvfp4, (16, 32), (20, 32))
        assert not exp_bad_free.compatible
        assert exp_bad_free.fprop.free_axis_aligned is False
        assert exp_bad_free.fprop.to_dict()["misaligned_axes"] == ["rhs_free"]

        # Frozen QArray inputs: transposition-invariant vs 1D-block with qarray_bwd
        qw_2d = quantize(jnp.ones((32, 32), dtype=jnp.bfloat16), core_presets.nvfp4_2d)
        exp_q2d = explain_policy(presets.nvfp4, (16, 32), qw_2d)
        assert exp_q2d.compatible is True
        assert exp_q2d.grad_rhs.lowering == "skipped"
        assert exp_q2d.grad_lhs.lowering == "scaled_matmul"

        qw_1d = quantize(jnp.ones((32, 32), dtype=jnp.bfloat16), core_presets.mxfp8)
        exp_q1d_err = explain_policy(presets.mxfp8, (16, 32), qw_1d)
        assert not exp_q1d_err.compatible
        assert exp_q1d_err.grad_rhs.lowering == "skipped"
        assert exp_q1d_err.grad_lhs.lowering == "unsupported"

        pol_dq_hp = replace(presets.mxfp8, qarray_bwd="dequantize_hp")
        exp_q1d_hp = explain_policy(pol_dq_hp, (16, 32), qw_1d)
        assert exp_q1d_hp.compatible is True
        assert exp_q1d_hp.grad_lhs.lowering == "high_precision"

        # Packed QArray reported as incompatible
        qw_packed = qw_2d.pack()
        exp_packed = explain_policy(presets.nvfp4, (16, 32), qw_packed)
        assert not exp_packed.compatible
        assert "[ERROR:" in str(exp_nv_ada) and "errors (" in str(exp_nv_ada)

        # Additional explain_policy edge cases: HP pass with caps, lhs QArray (native/emulated/RHT/bad orient),
        # pad_contracting=False, symbolic contracting dim, lhs Block2D free-axis misalignment, invalid types
        exp_hp = explain_policy(
            _ALL_HP_POLICY, (16, 32), (32, 32), capabilities=ada_caps
        )
        assert exp_hp.compatible and exp_hp.fprop.hardware_native is True

        qx_2d = quantize(jnp.ones((32, 32), dtype=jnp.bfloat16), core_presets.nvfp4_2d)
        exp_qlhs_rht = explain_policy(presets.nvfp4, qx_2d, (32, 32))
        assert not exp_qlhs_rht.compatible and "online RHT" in (
            exp_qlhs_rht.grad_rhs.error or ""
        )
        exp_qlhs_emu = explain_policy(
            presets.nvfp4, qx_2d, (32, 32), backend="emulated"
        )
        assert exp_qlhs_emu.fprop.lowering == "emulated"
        assert (
            explain_policy(
                presets.nvfp4, (16, 32), qw_2d, backend="emulated"
            ).fprop.lowering
            == "emulated"
        )

        # Bad QArray orientation on lhs and rhs (channel scale along contracting axis)
        q_bad_orient = quantize(
            jnp.ones((32, 32), dtype=jnp.bfloat16),
            QSpec(
                Encoding(
                    formats.get("fp8_e4m3fn"),
                    (ScaleLevel(Channel((-2,)), "float32", True),),
                ),
                absmax,
            ),
        )
        assert not explain_policy(
            presets.fp8_rowwise, q_bad_orient, (32, 32)
        ).compatible
        assert not explain_policy(
            presets.fp8_rowwise, (32, 32), q_bad_orient
        ).compatible

        # Unsupported native preset, pad_contracting=False, symbolic K, lhs Block2D misalignment
        assert not explain_policy(
            _make_w4a16_policy(), (16, 32), (32, 32), backend="native"
        ).compatible
        strict = explain_policy(
            replace(presets.fp8_rowwise, pad_contracting=False), (16, 20), (32, 20)
        )
        assert not strict.compatible and strict.fprop.misaligned_axes == (
            "contracting",
        )
        sym_k = jax.export.symbolic_shape("K")[0]
        assert not explain_policy(
            presets.fp8_rowwise, (16, sym_k), (32, sym_k)
        ).compatible
        b2d_lhs_pol = Policy(
            GemmSpec(core_presets.nvfp4_2d, core_presets.nvfp4_2d),
            HIGH_PRECISION,
            HIGH_PRECISION,
        )
        exp_bad_lhs_free = explain_policy(b2d_lhs_pol, (20, 32), (32, 32))
        assert (
            not exp_bad_lhs_free.compatible
            and not exp_bad_lhs_free.fprop.free_axis_aligned
            and exp_bad_lhs_free.fprop.misaligned_axes == ("lhs_free",)
        )

        with pytest.raises(TypeError, match="Policy"):
            explain_policy("bad", (16, 32), (32, 32))  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="backend"):
            explain_policy(presets.fp8_rowwise, (16, 32), (32, 32), backend="auto")
        with pytest.raises(TypeError, match="Capabilities"):
            explain_policy(presets.fp8_rowwise, (16, 32), (32, 32), capabilities="bad")  # ty: ignore[invalid-argument-type]

        # _parse_compute_capability and _resolve_target_device helper paths
        class _FakeDev:
            def __init__(self, platform: str, cc: Any) -> None:
                self.platform = platform
                self.device_kind = "fake"
                self.compute_capability = cc

        assert _capabilities._parse_compute_capability(_FakeDev("cpu", "8.9")) is None
        assert _capabilities._parse_compute_capability(_FakeDev("gpu", None)) is None
        assert _capabilities._parse_compute_capability(_FakeDev("gpu", (10, 0))) == (
            10,
            0,
        )
        assert _capabilities._parse_compute_capability(_FakeDev("gpu", "8.9")) == (8, 9)
        assert (
            _capabilities._parse_compute_capability(_FakeDev("gpu", "bad.cc")) is None
        )
        assert _capabilities._parse_compute_capability(_FakeDev("gpu", 90)) is None

        with jax.default_device(jax.devices()[0]):
            assert _capabilities._resolve_target_device(None) == jax.devices()[0]
        monkeypatch.setattr(jax, "devices", list)
        with pytest.raises(ComputeCompatibilityError, match="No concrete JAX device"):
            _capabilities._resolve_target_device(None)


# ---------------------------------------------------------------------------
# 3. QuantizeContext, xla_fp8 Barrier, FourOverSix, MS-EDEN, RHT, & Backends
# ---------------------------------------------------------------------------


class TestQuantizersRhtAndBackends:
    def test_quantize_context_decode_barrier_and_int_rtn(self) -> None:
        x = jnp.array([-0.0, 0.25, -1.5, 3.0], dtype=jnp.float32)
        nat_ctx = _backends._NATIVE_CTX
        emu_ctx = _backends._EMULATED_CTX

        # Native FloatFormat decode emits optimization_barrier; emulated does not; IntFormat does not
        jaxpr_nat_dec = jax.make_jaxpr(
            lambda v: nat_ctx.decode(nat_ctx.quantize(v, "fp8_e4m3fn"), "fp8_e4m3fn")
        )(x)
        jaxpr_emu_dec = jax.make_jaxpr(
            lambda v: emu_ctx.decode(emu_ctx.quantize(v, "fp8_e4m3fn"), "fp8_e4m3fn")
        )(x)
        jaxpr_int_dec = jax.make_jaxpr(
            lambda v: nat_ctx.decode(nat_ctx.quantize(v, "int8"), "int8")
        )(x)
        assert any(
            e.primitive.name == "optimization_barrier" for e in jaxpr_nat_dec.jaxpr.eqns
        )
        assert not any(
            e.primitive.name == "optimization_barrier" for e in jaxpr_emu_dec.jaxpr.eqns
        )
        assert not any(
            e.primitive.name == "optimization_barrier" for e in jaxpr_int_dec.jaxpr.eqns
        )

        # IntFormat -0.0 canonicalization and CodebookFormat support
        codes_i8 = nat_ctx.quantize(
            jnp.array([-0.0, -0.4, 2.6], dtype=jnp.float32), "int8"
        )
        np.testing.assert_array_equal(
            np.asarray(codes_i8), np.array([0, 0, 3], dtype=np.int8)
        )
        codes_nf4 = nat_ctx.quantize(
            jnp.array([-1.0, 0.0, 1.0], dtype=jnp.float32), "nf4"
        )
        np.testing.assert_allclose(
            np.asarray(nat_ctx.decode(codes_nf4, "nf4")), np.array([-1.0, 0.0, 1.0])
        )

    def test_xla_fp8_one_row_and_symbolic_barrier_placement(self) -> None:
        # Concrete M>1 and N>1: ZERO optimization_barrier in xla_fp8 fprop
        x_big = jnp.ones((4, 32), dtype=jnp.bfloat16)
        w_big = jnp.ones((8, 32), dtype=jnp.bfloat16)
        j_big = jax.make_jaxpr(
            lambda a, b: _backends._execute_canonical_gemm(
                a[None, ...],
                b[None, ...],
                pass_spec=presets.fp8_rowwise.fprop,
                gemm="fprop",
                backend="native",
                pad_contracting=True,
                preferred_element_type=jnp.bfloat16,
            )[0]
        )(x_big, w_big)
        assert not any(
            e.primitive.name == "optimization_barrier" for e in j_big.jaxpr.eqns
        )

        # M == 1 OR N == 1: barrier present on codes!
        for x_s, w_s in (
            (
                jnp.ones((1, 32), dtype=jnp.bfloat16),
                jnp.ones((8, 32), dtype=jnp.bfloat16),
            ),
            (
                jnp.ones((4, 32), dtype=jnp.bfloat16),
                jnp.ones((1, 32), dtype=jnp.bfloat16),
            ),
        ):
            j_one = jax.make_jaxpr(
                lambda a, b: _backends._execute_canonical_gemm(
                    a[None, ...],
                    b[None, ...],
                    pass_spec=presets.fp8_rowwise.fprop,
                    gemm="fprop",
                    backend="native",
                    pad_contracting=True,
                    preferred_element_type=jnp.bfloat16,
                )[0]
            )(x_s, w_s)
            barriers = [
                e
                for e in j_one.jaxpr.eqns
                if e.primitive.name == "optimization_barrier"
            ]
            assert len(barriers) == 2

        # Symbolic free dim B: barrier present!
        sym_b = jax.export.symbolic_shape("B")[0]
        j_sym = jax.make_jaxpr(
            lambda a, b: _backends._execute_canonical_gemm(
                a,
                b,
                pass_spec=presets.fp8_rowwise.fprop,
                gemm="fprop",
                backend="native",
                pad_contracting=True,
                preferred_element_type=jnp.bfloat16,
            )[0]
        )(
            jax.ShapeDtypeStruct((1, sym_b, 32), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 8, 32), jnp.bfloat16),
        )
        assert any(e.primitive.name == "optimization_barrier" for e in j_sym.jaxpr.eqns)

    def test_short_fp8_products_accumulate_finite_codes_in_all_three_passes(
        self,
    ) -> None:
        def loss(x, w):
            y = linear(x, w, policy=presets.fp8_tensorwise, backend="native")
            return y.sum()

        x, w = jnp.ones((2, 2)), jnp.ones((3, 2))
        value, (dx, dw) = jax.jit(jax.value_and_grad(loss, argnums=(0, 1)))(x, w)
        np.testing.assert_allclose(value, 12, rtol=2e-6)
        np.testing.assert_allclose(dx, 3, rtol=2e-6)
        np.testing.assert_allclose(dw, 2, rtol=2e-6)

    @pytest.mark.parametrize("policy", ["fp8_tensorwise", "fp8_rowwise", "nvfp4"])
    def test_compute_scales_preserve_small_gradients(self, policy: str) -> None:
        spec = getattr(presets, policy).grad_lhs
        key = jax.random.key(42)
        x = jnp.arange(-128, 128, dtype=jnp.float32).reshape(1, 16, 16) / 128
        x = x.at[:, 0].set(0)

        @jax.jit
        def rounded(a):
            return tuple(
                operand.quantize_operand(
                    a, key=key, ctx=_backends._EMULATED_CTX
                ).dequantize(jnp.float32)
                for operand in (spec.lhs, spec.rhs)
            )

        for normal, small in zip(rounded(x), rounded(x * 2.0**-80), strict=True):
            assert jnp.any(normal) and jnp.all(jnp.isfinite(small))
            np.testing.assert_array_equal(normal, small * 2.0**80)

    @pytest.mark.parametrize("policy", ["fp8_tensorwise", "fp8_rowwise", "nvfp4"])
    def test_product_rescaling_keeps_finite_results_at_extreme_ranges(
        self, policy: str
    ) -> None:
        def product(x, weight):
            return linear(
                x,
                weight,
                policy=getattr(presets, policy),
                backend="native",
                preferred_element_type=jnp.float32,
            )

        direct = jax.jit(product)
        mapped = jax.jit(jax.vmap(product, (0, None)))
        for x_exp, w_exp in ((120, -40), (-40, 120), (-50, -65)):
            x = jnp.full((32, 64), 2.0**x_exp, jnp.float32)
            w = jnp.full((48, 64), 2.0**w_exp, jnp.float32)
            expected = 64 * 2.0 ** (x_exp + w_exp)
            np.testing.assert_allclose(direct(x, w), expected, rtol=2e-6)
            batched = mapped(jnp.stack([x, -x / 2]), w)
            np.testing.assert_allclose(batched[0], expected, rtol=2e-6)
            np.testing.assert_allclose(batched[1], -expected / 2, rtol=2e-6)

    @pytest.mark.parametrize("block2d", [False, True])
    def test_four_over_six_reference_parity_and_scale_invariance(
        self, block2d: bool
    ) -> None:
        rng = np.random.default_rng(123 if block2d else 456)
        x_np = rng.normal(0.0, 2.0, size=(1, 32, 64)).astype(np.float32)
        # Include an all-zero block and a peak outlier block
        x_np[0, :16, :16] = 0.0
        x_np[0, 16, 16] = 100.0

        enc = core_presets.nvfp4_2d.encoding if block2d else core_presets.nvfp4.encoding
        q_op = FourOverSixQuantizer(enc, rounding="nearest")
        ref_q, ref_s, ref_gs = _ref_four_over_six_np(x_np, block2d=block2d)

        for ctx in (_backends._NATIVE_CTX, _backends._EMULATED_CTX):
            qa = q_op.quantize_operand(jnp.asarray(x_np), key=None, ctx=ctx)
            assert_bitwise_equal(qa.values, ref_q)
            assert_bitwise_equal(qa.scale, ref_s)
            assert_bitwise_equal(qa.global_scale, ref_gs)
            # Peak block s4 <= 384 <= 448 (zero E4M3 overflow / NaN)
            assert bool(jnp.all(jnp.isfinite(qa.scale.astype(jnp.float32))))

        # Scale invariance across 1e-30 .. 1e30 (MSE normalization prevents float32 overflow/underflow)
        qa_base = q_op.quantize_operand(
            jnp.asarray(x_np), key=None, ctx=_backends._EMULATED_CTX
        )
        for mult in (1e-30, 1e-15, 1e15, 1e30):
            qa_scaled = q_op.quantize_operand(
                jnp.asarray(x_np * np.float32(mult)),
                key=None,
                ctx=_backends._EMULATED_CTX,
            )
            assert_bitwise_equal(qa_scaled.values, qa_base.values)
            assert bool(jnp.all(jnp.isfinite(qa_scaled.scale.astype(jnp.float32))))

    def test_four_over_six_rounds_midpoints_on_the_decoded_grid(self) -> None:
        # The second tile uses scale 192. Its grid step is peak / 8, exactly
        # representable even though the global scale peak / 1536 is inexact.
        peak = 133 / 32
        x = np.full((1, 16, 80), peak / 8, dtype=np.float32)
        x[0, 0, :4] = [peak, 0, 0, 0]
        x[0, 0, 16:19] = [6 * peak / 8, peak / 32, -peak / 32]

        # Place the last three tile peaks one ULP below, on, and one ULP
        # below E4M3 midpoints. Fill each tile with an exact code on its
        # intended grid so a changed scale also changes the winning codes.
        g = np.float32(peak / (6 * 256))
        boundaries = g * np.array([6 * 152, 6 * 232, 4 * 368], dtype=np.float32)
        boundaries[[0, 2]] = np.nextafter(boundaries[[0, 2]], 0)
        x[:, :, 32:] = np.repeat(g * np.array([72, 112, 176], dtype=np.float32), 16)
        x[0, 0, 32::16] = boundaries
        op = FourOverSixQuantizer(core_presets.nvfp4_2d.encoding)
        ref_q, ref_s, _ = _ref_four_over_six_np(x, block2d=True)
        np.testing.assert_array_equal(ref_q[0, 0, 17:19].astype(np.float32), 0)
        np.testing.assert_array_equal(
            ref_s[0, 0, 2:].astype(np.float32), [144, 224, 352]
        )
        for ctx in (_backends._NATIVE_CTX, _backends._EMULATED_CTX):

            def encode(a, context=ctx):
                return op.quantize_operand(a, key=None, ctx=context)

            for fn in (encode, jax.jit(encode)):
                q = fn(jnp.asarray(x))
                assert_bitwise_equal(q.values, ref_q)
                assert_bitwise_equal(q.scale, ref_s)

    def test_four_over_six_prefers_six_on_equal_error_and_rounds_grid_ties_even(
        self,
    ) -> None:
        # A peak of 81/16 makes the global scale exactly 27/8192.
        # [2.25, 1.3125] has equal squared error with scales 176 and
        # 112, even though the decoded values differ in both positions.
        g = 27.0 / 8192
        x = np.zeros((1, 3, 16), dtype=np.float32)
        x[0, 0, 0] = 81.0 / 16
        x[0, 1, :2] = [2.25, 1.3125]
        step = 144 * g
        x[0, 2] = 6 * step
        x[0, 2, :2] = [step / 4, -step / 4]

        ref_q, ref_s, ref_g = _ref_four_over_six_np(x)
        np.testing.assert_array_equal(ref_s[0, 1:, 0].astype(np.float32), [112, 144])
        np.testing.assert_array_equal(ref_q[0, 2, :2].astype(np.float32), 0)
        cases = [
            (x * factor, ref_q, ref_s, ref_g * factor)
            for factor in (2.0**-90, 1.0, 2.0**90)
        ]

        # The exact decoded midpoint is just below its FP32 image. Rounding
        # the sum of the reconstructions first would incorrectly select six.
        near = np.zeros_like(x)
        near[0, 0, 0] = 1.0
        near[0, 1, 0] = np.float32(1 / 1536) * (7 / 256)
        near_q, near_s, near_g = _ref_four_over_six_np(near)
        assert float(near_s[0, 1, 0]) == 2**-7
        cases.append((near, near_q, near_s, near_g))

        # Below the tensor floor even the smallest positive E4M3 scale
        # must leave a normal FP32 quantization step.
        small = x * np.float32(2.0**-114)
        cases.append((small, *_ref_four_over_six_np(small)))

        op = FourOverSixQuantizer(core_presets.nvfp4.encoding)
        for ctx in (_backends._NATIVE_CTX, _backends._EMULATED_CTX):

            @jax.jit
            def encode(a, context=ctx):
                return op.quantize_operand(a, key=None, ctx=context)

            for value, codes, scale, outer in cases:
                q = encode(jnp.asarray(value))
                assert_bitwise_equal(q.values, codes)
                assert_bitwise_equal(q.scale, scale)
                assert_bitwise_equal(q.global_scale, outer)

    def test_ms_eden_corrects_each_rotation_group_in_expectation(self) -> None:
        # Quartet II, Algorithm 1. Unequal block magnitudes distinguish the
        # dot product in rotated coordinates from one on normalized codes.
        rng = np.random.default_rng(814)
        blocks = rng.normal(size=(2, 8, 16)).astype(np.float32)
        blocks *= np.exp2(np.arange(8, dtype=np.float32))[None, :, None]
        x = blocks.reshape(1, 1, 256)
        outer = np.max(np.abs(x)) / np.float32(6 * 256)
        scales = (
            (np.max(np.abs(blocks), axis=-1) / (6 * outer))
            .astype(ml_dtypes.float8_e4m3fn)
            .astype(np.float32)
        )
        step = scales[..., None] * outer
        codes = np.clip(blocks / step, -6, 6).astype(ml_dtypes.float4_e2m1fn)
        decoded = codes.astype(np.float32) * step
        values = blocks.astype(np.float64)
        correction = np.sum(values**2, axis=(1, 2)) / np.sum(
            values * decoded, axis=(1, 2)
        )
        expected = scales * correction[:, None]

        def encode(key):
            return MsEdenQuantizer().quantize_operand(
                jnp.asarray(x), key=key, ctx=_backends._EMULATED_CTX
            )

        q = encode(jax.random.key(42))
        assert_bitwise_equal(q.values, codes.reshape(x.shape))
        np.testing.assert_allclose(q.global_scale, outer, rtol=1e-6)
        keys = jax.random.split(jax.random.key(15), 4096)
        samples = jax.jit(jax.vmap(lambda k: encode(k).scale.astype(jnp.float32)))(keys)
        # Six standard errors at the coarsest E4M3 spacing (1/8).
        np.testing.assert_allclose(
            np.asarray(samples).mean(axis=0).reshape(2, 8), expected, rtol=0.006
        )

    def test_ms_eden_scale_invariance_tails_and_lower_mse_than_nvfp4_sr(self) -> None:
        eden = MsEdenQuantizer(block_size=16, rht_group_size=128)
        key = jax.random.key(77)
        rng = np.random.default_rng(77)
        x_np = rng.normal(0.0, 1.0, size=(1, 16, 128)).astype(np.float32)

        # Scale invariance across 1e-30..1e30 (same quantized FP4 codes & finite scales)
        qa_base = eden.quantize_operand(
            jnp.asarray(x_np), key=key, ctx=_backends._EMULATED_CTX
        )
        for mult in (1e-30, 1e-5, 1e30):
            qa_s = eden.quantize_operand(
                jnp.asarray(x_np * np.float32(mult)),
                key=key,
                ctx=_backends._EMULATED_CTX,
            )
            assert_bitwise_equal(qa_s.values, qa_base.values)
            assert bool(jnp.all(jnp.isfinite(qa_s.scale.astype(jnp.float32))))

        # Unclamped lower subnormal tail may emit 0.0 (unbiased) and peak gamma saturates at 448.0
        x_tiny_tail = np.zeros((1, 1, 128), dtype=np.float32)
        x_tiny_tail[0, 0, :16] = 1e4  # sets large global scale
        x_tiny_tail[0, 0, 16:32] = 1e-3  # sub-2^-9 micro-scale block
        qa_tail = eden.quantize_operand(
            jnp.asarray(x_tiny_tail), key=key, ctx=_backends._EMULATED_CTX
        )
        assert bool(jnp.all(jnp.isfinite(qa_tail.scale.astype(jnp.float32))))
        assert float(jnp.max(qa_tail.scale.astype(jnp.float32))) <= 448.0

        # Strictly lower quantization MSE than elementwise NVFP4 SR on Gaussian & Student-t(nu=3)
        nv_sr = QSpecQuantizer(replace(core_presets.nvfp4, rounding="stochastic"))
        keys = jax.random.split(jax.random.key(901), 64)
        for dist_name, arr_np in (
            ("gaussian", rng.normal(0.0, 1.0, size=(1, 32, 128)).astype(np.float32)),
            ("student_t3", rng.standard_t(3, size=(1, 32, 128)).astype(np.float32)),
        ):
            x_j = jnp.asarray(arr_np)

            def _mse_eden(k: jax.Array, arr: jax.Array = x_j) -> jax.Array:
                signs = _backends._draw_rht_signs(jax.random.fold_in(k, 1), 128)
                xr = _backends._apply_rht_operand(arr, signs, 128, is_native=False)
                qa = eden.quantize_operand(
                    xr, key=jax.random.fold_in(k, 2), ctx=_backends._EMULATED_CTX
                )
                dq = _backends._dequantize_canonical_qarray(qa, jnp.float32)
                return jnp.mean((dq - xr) ** 2)

            def _mse_nv_sr(k: jax.Array, arr: jax.Array = x_j) -> jax.Array:
                qa = nv_sr.quantize_operand(arr, key=k, ctx=_backends._EMULATED_CTX)
                dq = _backends._dequantize_canonical_qarray(qa, jnp.float32)
                return jnp.mean((dq - arr) ** 2)

            mse_eden = float(jnp.mean(jax.jit(jax.vmap(_mse_eden))(keys)))
            mse_nv = float(jnp.mean(jax.jit(jax.vmap(_mse_nv_sr))(keys)))
            assert mse_eden < mse_nv, f"{dist_name}: {mse_eden} not < {mse_nv}"

    @pytest.mark.parametrize("block_size", [16, 32, 64, 128])
    def test_sylvester_rht_orthogonality_and_inner_product_invariance(
        self, block_size: int
    ) -> None:
        h = _backends._sylvester_pm1(block_size) / np.sqrt(block_size)
        err = float(np.max(np.abs(h @ h.T - np.eye(block_size, dtype=np.float32))))
        assert err <= 1e-6

        rng = np.random.default_rng(block_size)
        a = jnp.asarray(rng.normal(size=(1, 8, block_size * 2)), dtype=jnp.bfloat16)
        b = jnp.asarray(rng.normal(size=(1, 6, block_size * 2)), dtype=jnp.bfloat16)
        signs = _backends._draw_rht_signs(jax.random.key(block_size), block_size)

        ref_dot = np.einsum(
            "bmk,bnk->bmn", np.asarray(a, np.float64), np.asarray(b, np.float64)
        )
        for is_native in (False, True):
            a_r = _backends._apply_rht_operand(
                a, signs, block_size, is_native=is_native
            )
            b_r = _backends._apply_rht_operand(
                b, signs, block_size, is_native=is_native
            )
            rot_dot = np.einsum(
                "bmk,bnk->bmn", np.asarray(a_r, np.float64), np.asarray(b_r, np.float64)
            )
            np.testing.assert_allclose(
                np.asarray(rot_dot), np.asarray(ref_dot), rtol=1e-3, atol=1e-3
            )

    @pytest.mark.parametrize(
        "preset_name",
        [
            "fp8_tensorwise",
            "fp8_rowwise",
            "mxfp8",
            "nvfp4",
            "mxfp4",
            "nvfp4_four_over_six",
        ],
    )
    def test_native_vs_emulated_deterministic_fprop_parity(
        self, preset_name: str
    ) -> None:
        pol = getattr(presets, preset_name)
        rng = np.random.default_rng(11)
        x = jnp.asarray(rng.normal(0.0, 1.0, size=(32, 64)), dtype=jnp.bfloat16)
        w = jnp.asarray(rng.normal(0.0, 1.0, size=(48, 64)), dtype=jnp.bfloat16)

        # Quantized operands & scales match bit-for-bit on RHT-free RTN fprop
        x_c = x[None, ...]
        w_c = w[None, ...]
        fprop = pol.fprop
        assert isinstance(fprop, GemmSpec)
        qa_l_nat = fprop.lhs.quantize_operand(x_c, key=None, ctx=_backends._NATIVE_CTX)
        qa_l_emu = fprop.lhs.quantize_operand(
            x_c, key=None, ctx=_backends._EMULATED_CTX
        )
        qa_r_nat = fprop.rhs.quantize_operand(w_c, key=None, ctx=_backends._NATIVE_CTX)
        qa_r_emu = fprop.rhs.quantize_operand(
            w_c, key=None, ctx=_backends._EMULATED_CTX
        )
        assert_bitwise_equal(qa_l_nat.values, qa_l_emu.values)
        assert_bitwise_equal(qa_l_nat.scale, qa_l_emu.scale)
        assert_bitwise_equal(qa_r_nat.values, qa_r_emu.values)
        assert_bitwise_equal(qa_r_nat.scale, qa_r_emu.scale)

        # Compare FP32 reductions on CPU. CUDA tensor cores have a different
        # accumulator and are qualified against the decoded product separately.
        x, w = jax.device_put((x, w), jax.devices("cpu")[0])
        y_nat_f32 = jax.jit(
            lambda a, b: linear(
                a, b, policy=pol, backend="native", preferred_element_type=jnp.float32
            )
        )(x, w)
        y_emu_f32 = jax.jit(
            lambda a, b: linear(
                a, b, policy=pol, backend="emulated", preferred_element_type=jnp.float32
            )
        )(x, w)
        np.testing.assert_allclose(
            np.asarray(y_nat_f32, dtype=np.float32),
            np.asarray(y_emu_f32, dtype=np.float32),
            rtol=1e-3,
            atol=1e-3,
        )
        y_nat_bf16 = jax.jit(lambda a, b: linear(a, b, policy=pol, backend="native"))(
            x, w
        )
        y_emu_bf16 = jax.jit(lambda a, b: linear(a, b, policy=pol, backend="emulated"))(
            x, w
        )
        assert _rel_norm_err(y_nat_bf16, y_emu_bf16) <= 1e-3


# ---------------------------------------------------------------------------
# 4. Entry Points (dot_general, linear, einsum), ViT Padding, & Research Recipes
# ---------------------------------------------------------------------------


class TestEntryPointsPresetsAndRecipes:
    def test_entry_point_validation_negative_axes_zero_length_and_bias(self) -> None:
        x = jnp.ones((4, 32), dtype=jnp.bfloat16)
        w = jnp.ones((16, 32), dtype=jnp.bfloat16)

        # Negative axes normalization in dot_general
        y_neg = dot_general(
            x,
            w,
            (((-1,), (-1,)), ((), ())),
            policy=presets.fp8_rowwise,
            backend="native",
        )
        y_pos = dot_general(
            x, w, (((1,), (1,)), ((), ())), policy=presets.fp8_rowwise, backend="native"
        )
        assert_bitwise_equal(y_neg, y_pos)

        # linear bias non-promotion (scalar and 1D FP32 bias keep BF16 output dtype)
        y_b1 = linear(
            x, w, jnp.ones((16,), dtype=jnp.float32), policy=presets.fp8_rowwise
        )
        y_b0 = linear(x, w, jnp.float32(0.5), policy=presets.fp8_rowwise)
        assert y_b1.dtype == jnp.bfloat16 and y_b0.dtype == jnp.bfloat16

        # 1D and 3D linear inputs (including vmap over 1D tokens + grad)
        x_1d = jnp.ones((32,), dtype=jnp.bfloat16)
        b_1d = jnp.ones((16,), dtype=jnp.bfloat16) * 0.25
        y_1d = jax.jit(
            lambda a, wp, bi: linear(
                a, wp, bi, policy=presets.fp8_rowwise, backend="native"
            )
        )(x_1d, w, b_1d)
        assert y_1d.shape == (16,) and y_1d.dtype == jnp.bfloat16
        gx_1d, gw_1d = jax.jit(
            jax.grad(
                lambda a, wp: jnp.sum(
                    linear(a, wp, policy=presets.fp8_rowwise, backend="native")
                ),
                argnums=(0, 1),
            )
        )(x_1d, w)
        assert gx_1d.shape == (32,) and gw_1d.shape == w.shape

        x_3d = jnp.ones((2, 5, 32), dtype=jnp.bfloat16)
        y_3d = jax.jit(
            lambda a, wp, bi: linear(
                a, wp, bi, policy=presets.fp8_rowwise, backend="native"
            )
        )(x_3d, w, b_1d)
        assert y_3d.shape == (2, 5, 16) and y_3d.dtype == jnp.bfloat16
        gx_v1d, gw_v1d = jax.jit(
            jax.grad(
                lambda xb, wp: jnp.sum(
                    jax.vmap(
                        lambda xi: linear(
                            xi, wp, policy=presets.fp8_rowwise, backend="native"
                        )
                    )(xb)
                ),
                argnums=(0, 1),
            )
        )(x, w)
        assert gx_v1d.shape == x.shape and gw_v1d.shape == w.shape

        # Validations execute BEFORE 0-length short-circuit
        x0 = jnp.zeros((0, 32), dtype=jnp.bfloat16)
        with pytest.raises(ValueError, match="vmap_axes"):
            linear(x0, w, policy=presets.fp8_rowwise, vmap_axes="bad")  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="backend"):
            linear(x0, w, policy=presets.fp8_rowwise, backend="auto")  # ty: ignore[invalid-argument-type]
        with pytest.raises(TypeError, match="precision"):
            dot_general(
                x0,
                w,
                (((-1,), (-1,)), ((), ())),
                policy=presets.fp8_rowwise,
                precision=jax.lax.Precision.HIGHEST,
            )
        fq = FakeQuantized(w, DynamicQuantizer(core_presets.w8_per_channel), "bfloat16")
        with pytest.raises(TypeError, match="FakeQuantized"):
            linear(x0, fq, policy=presets.fp8_rowwise)  # ty: ignore[invalid-argument-type]
        with pytest.raises(TypeError, match="dtype in"):
            linear(jnp.zeros((0, 32), dtype=jnp.int32), w, policy=presets.fp8_rowwise)
        with pytest.raises(TypeError, match="dtype in"):
            linear(
                jnp.zeros((4, 32), dtype=jnp.float8_e4m3fn),
                w,
                policy=presets.fp8_rowwise,
            )
        # Valid 0-length returns exact zeros of output shape
        y0 = linear(x0, w, policy=presets.fp8_rowwise)
        assert y0.shape == (0, 16) and y0.dtype == jnp.bfloat16

        # With K=0 the result is nonempty and the bias still contributes.
        def empty(bias):
            return linear(x[:, :0], w[:, :0], bias, policy=presets.fp8_rowwise)

        b = jnp.arange(16, dtype=jnp.float32)
        y, pullback = jax.vjp(jax.jit(empty), b)
        assert y.dtype == jnp.bfloat16
        np.testing.assert_array_equal(y, jnp.broadcast_to(b, (4, 16)))
        np.testing.assert_array_equal(pullback(jnp.ones_like(y))[0], 4)

        # All-HIGH_PRECISION allows precision=...
        y_hp = dot_general(
            x,
            w,
            (((-1,), (-1,)), ((), ())),
            policy=_ALL_HP_POLICY,
            precision=jax.lax.Precision.HIGHEST,
        )
        assert y_hp.shape == (4, 16)

    def test_einsum_parser_supported_forms_and_fail_closed_rejections(self) -> None:
        rng = np.random.default_rng(5)
        a = jnp.asarray(rng.normal(size=(2, 4, 32)), dtype=jnp.float32)
        b = jnp.asarray(rng.normal(size=(2, 6, 32)), dtype=jnp.float32)
        w = jnp.asarray(rng.normal(size=(16, 32)), dtype=jnp.float32)

        # Explicit, implicit, post-transpose, two-sided ellipsis (batch & contracting), one-sided ellipsis
        cases = [
            ("bmk,bnk->bmn", a, b),
            ("bmk,bnk->bnm", a, b),  # post-transpose
            ("...k,nk->...n", a, w),  # one-sided ellipsis (free dims)
            ("...mk,...nk->...mn", a, b),  # two-sided ellipsis (batch)
            ("...k,...k->", a, a),  # two-sided ellipsis (contracting)
            ("ij,jk", a[0], w.T),  # implicit output
            ("...k,nk", a, w),  # implicit with one-sided ellipsis
        ]
        for sub, lhs_t, rhs_t in cases:
            got = einsum(sub, lhs_t, rhs_t, policy=_ALL_HP_POLICY, backend="native")
            ref = jnp.einsum(sub, lhs_t, rhs_t)
            np.testing.assert_allclose(
                np.asarray(got), np.asarray(ref), atol=1e-4, rtol=1e-4
            )

        # Reject unary, 3-operand, trace/diagonal, single-operand sum, outer product, mismatched ellipsis
        bad_cases: list[tuple[str, jax.Array, jax.Array]] = [
            ("ij->ji", a[0], w),  # unary
            ("ij,jk,kl->il", a[0], w),  # 3 operands
            (
                "ii,ij->j",
                jnp.ones((4, 4), dtype=jnp.float32),
                jnp.ones((4, 4), dtype=jnp.float32),
            ),
            ("ij,jk->k", a[0], w.T),  # single-operand sum over i
            ("...k,nk->n", a, w),  # single-operand ellipsis sum
            (
                "i,j->ij",
                jnp.ones((4,), dtype=jnp.float32),
                jnp.ones((6,), dtype=jnp.float32),
            ),  # outer
            (
                "bi,bj->bij",
                a[:, 0, :4],
                b[:, 0, :4],
            ),  # batch-only outer product (0 contracting)
            ("...k,...k->...", a, w),  # mismatched two-sided ellipsis ranks
            ("ij,jk->ii", a[0], w.T),  # repeated output index
            ("ij,jk->iz", a[0], w.T),  # unknown output index
        ]
        for sub, lhs_t, rhs_t in bad_cases:
            with pytest.raises(ValueError):
                einsum(sub, lhs_t, rhs_t, policy=_ALL_HP_POLICY)

    def test_vit_prime_tokens_padding_and_research_recipes(self) -> None:
        rng = np.random.default_rng(19)
        key = jax.random.key(19)
        for tokens in (197, 201):
            x = jnp.asarray(rng.normal(size=(tokens, 64)), dtype=jnp.bfloat16)
            w = jnp.asarray(rng.normal(size=(128, 64)), dtype=jnp.bfloat16)
            # pad_contracting=True succeeds across fprop, dgrad, and prime-K wgrad
            val, (gx, gw) = jax.jit(
                jax.value_and_grad(
                    lambda a, b: jnp.mean(
                        linear(
                            a, b, policy=presets.nvfp4, backend="native", key=key
                        ).astype(jnp.float32)
                        ** 2
                    ),
                    argnums=(0, 1),
                )
            )(x, w)
            assert jnp.isfinite(val) and gx.shape == x.shape and gw.shape == w.shape

        # pad_contracting=False fails closed on non-divisible contracting axis
        no_pad = replace(presets.fp8_rowwise, pad_contracting=False)
        with pytest.raises(ComputeCompatibilityError, match="not divisible"):
            linear(
                jnp.ones((4, 20), dtype=jnp.bfloat16),
                jnp.ones((16, 20), dtype=jnp.bfloat16),
                policy=no_pad,
                backend="native",
            )

        # Researcher composition 1: fp8_rowwise.with_high_precision(grad_rhs=True)
        row_gw_hp = presets.fp8_rowwise.with_high_precision(grad_rhs=True)
        x_s = jnp.asarray(rng.normal(size=(32, 64)), dtype=jnp.bfloat16)
        w_s = jnp.asarray(rng.normal(size=(48, 64)), dtype=jnp.bfloat16)
        _, (gx_hp, gw_hp) = jax.jit(
            jax.value_and_grad(
                lambda a, b: jnp.sum(linear(a, b, policy=row_gw_hp, backend="native")),
                argnums=(0, 1),
            )
        )(x_s, w_s)
        assert gx_hp.shape == x_s.shape and gw_hp.shape == w_s.shape

        # Researcher composition 2: emulated W4A16 (fails closed on native)
        w4a16 = _make_w4a16_policy()
        y_w4 = jax.jit(lambda a, b: linear(a, b, policy=w4a16, backend="emulated"))(
            x_s, w_s
        )
        assert y_w4.shape == (32, 48)
        with pytest.raises(ComputeCompatibilityError):
            linear(x_s, w_s, policy=w4a16, backend="native")

        # Researcher composition 3: DeepSeek-V3 1x128 x 128x128 FP8 (reference parity + fails closed on native)
        ds_pol = _make_deepseek_v3_policy()
        x_ds = rng.normal(size=(32, 256)).astype(np.float32)
        w_ds = rng.normal(size=(128, 256)).astype(np.float32)
        y_ds = jax.jit(lambda a, b: linear(a, b, policy=ds_pol, backend="emulated"))(
            jnp.asarray(x_ds), jnp.asarray(w_ds)
        )
        ref_ds = _ref_deepseek_fp8_blockwise_np(x_ds, w_ds)
        np.testing.assert_allclose(np.asarray(y_ds), ref_ds, rtol=1e-5, atol=1e-5)
        with pytest.raises(ComputeCompatibilityError):
            linear(
                jnp.asarray(x_ds), jnp.asarray(w_ds), policy=ds_pol, backend="native"
            )

        # Researcher composition 4: custom OperandQuantizer dataclass
        custom_pol = Policy(
            fprop=GemmSpec(_CustomInt8Quantizer(), _CustomInt8Quantizer()),
            grad_lhs=HIGH_PRECISION,
            grad_rhs=HIGH_PRECISION,
        )
        _, (gx_c, gw_c) = jax.jit(
            jax.value_and_grad(
                lambda a, b: jnp.sum(
                    linear(a, b, policy=custom_pol, backend="emulated")
                ),
                argnums=(0, 1),
            )
        )(x_s, w_s)
        assert jnp.all(jnp.isfinite(gx_c)) and jnp.all(jnp.isfinite(gw_c))


# ---------------------------------------------------------------------------
# 5. Unified custom_jvp, _prim.py vmap Coalescing, & Frozen QArray Isolation
# ---------------------------------------------------------------------------


class TestAutodiffVmapCoalescingAndQArrayIsolation:
    @pytest.mark.parametrize("preset_name", ["fp8_tensorwise", "fp8_rowwise", "nvfp4"])
    def test_vmap_coalesce_per_example_outer_scale_and_native_emulated_parity(
        self, preset_name: str
    ) -> None:
        pol = getattr(presets, preset_name)
        rng = np.random.default_rng(31)
        x_b = jnp.asarray(rng.normal(size=(4, 32, 64)), dtype=jnp.bfloat16)
        w = jnp.asarray(rng.normal(size=(48, 64)), dtype=jnp.bfloat16)
        key = jax.random.key(31)

        # Per-example (B, 1, 1) outer scale bit-identity independent of batch size B on fprop
        def _f(x_i: jax.Array, w_p: jax.Array, backend: Any) -> jax.Array:
            return linear(
                x_i, w_p, policy=pol, backend=backend, vmap_axes="coalesce", key=key
            )

        y_batch4 = jax.jit(jax.vmap(lambda xi: _f(xi, w, "emulated")))(x_b)
        y_single0 = jax.jit(lambda xi: _f(xi, w, "emulated"))(x_b[0])
        y_single2 = jax.jit(lambda xi: _f(xi, w, "emulated"))(x_b[2])
        assert_bitwise_equal(y_batch4[0], y_single0)
        assert_bitwise_equal(y_batch4[2], y_single2)

        # Keep the nonlinear loss on the CPU reference backend. A different
        # forward reduction can change dY before the quantized backward pass.
        x_b, w, key = jax.device_put((x_b, w, key), jax.devices("cpu")[0])

        def _loss(xb: jax.Array, wp: jax.Array, backend: Any) -> jax.Array:
            y = jax.vmap(lambda xi: _f(xi, wp, backend))(xb)
            return jnp.mean(y.astype(jnp.float32) ** 2)

        val_n, (gx_n, gw_n) = jax.jit(
            jax.value_and_grad(lambda a, b: _loss(a, b, "native"), argnums=(0, 1))
        )(x_b, w)
        val_e, (gx_e, gw_e) = jax.jit(
            jax.value_and_grad(lambda a, b: _loss(a, b, "emulated"), argnums=(0, 1))
        )(x_b, w)
        np.testing.assert_allclose(float(val_n), float(val_e), rtol=2e-3, atol=2e-3)
        np.testing.assert_allclose(
            np.asarray(gx_n, dtype=np.float32),
            np.asarray(gx_e, dtype=np.float32),
            rtol=5e-3,
            atol=5e-3,
        )
        np.testing.assert_allclose(
            np.asarray(gw_n, dtype=np.float32),
            np.asarray(gw_e, dtype=np.float32),
            rtol=5e-3,
            atol=5e-3,
        )

    def test_vmap_grad_nested_vmap_checkpoint_block2d_and_mapping_modes(self) -> None:
        rng = np.random.default_rng(44)
        key = jax.random.key(44)
        x_b = jnp.asarray(rng.normal(size=(3, 197, 64)), dtype=jnp.bfloat16)
        w = jnp.asarray(rng.normal(size=(48, 64)), dtype=jnp.bfloat16)

        # 1. vmap(grad(f)) produces exact per-example (B, N, K) gradients
        def _scalar_loss(xi: jax.Array, wp: jax.Array) -> jax.Array:
            y = linear(xi, wp, policy=presets.fp8_rowwise, backend="emulated")
            return jnp.sum(y.astype(jnp.float32) ** 2)

        # CPU reductions give an exact per-example control for this loss.
        xc, wc = jax.device_put((x_b, w), jax.devices("cpu")[0])
        gx_vg, gw_vg = jax.jit(
            jax.vmap(jax.grad(_scalar_loss, argnums=(0, 1)), in_axes=(0, None))
        )(xc, wc)
        assert gw_vg.shape == (3, 48, 64)
        gx_0, gw_0 = jax.jit(jax.grad(_scalar_loss, argnums=(0, 1)))(xc[0], wc)
        assert_bitwise_equal(gw_vg[0], gw_0)
        assert_bitwise_equal(gx_vg[0], gx_0)

        # 2. Nested vmap(vmap(f)) and grad(vmap(vmap(f))) with checkpointing
        x_2d = jnp.asarray(rng.normal(size=(2, 3, 32, 64)), dtype=jnp.bfloat16)

        def _nested_loss(x_in: jax.Array, wp: jax.Array) -> jax.Array:
            def _inner(xi: jax.Array) -> jax.Array:
                return linear(xi, wp, policy=presets.fp8_tensorwise, backend="native")

            ckpt_inner = jax.checkpoint(
                _inner, policy=jax.checkpoint_policies.nothing_saveable
            )
            y = jax.vmap(jax.vmap(ckpt_inner))(x_2d if x_in is None else x_in)
            return jnp.mean(y.astype(jnp.float32) ** 2)

        v_nest, (gx_nest, gw_nest) = jax.jit(
            jax.value_and_grad(_nested_loss, argnums=(0, 1))
        )(x_2d, w)
        assert (
            jnp.isfinite(v_nest)
            and gx_nest.shape == x_2d.shape
            and gw_nest.shape == w.shape
        )

        # 3. Block2D T=197 coalesced padding discards padded rows and contributes zero to wgrad
        b2d_pol = Policy(
            fprop=GemmSpec(core_presets.nvfp4_2d, core_presets.nvfp4_2d),
            grad_lhs=GemmSpec(core_presets.nvfp4_2d, core_presets.nvfp4_2d),
            grad_rhs=presets.nvfp4.grad_rhs,
        )
        v_b2d, (gx_b2d, gw_b2d) = jax.jit(
            jax.value_and_grad(
                lambda xb, wp: jnp.mean(
                    jax.vmap(
                        lambda xi: linear(
                            xi, wp, policy=b2d_pol, backend="native", key=key
                        )
                    )(xb).astype(jnp.float32)
                    ** 2
                ),
                argnums=(0, 1),
            )
        )(x_b, w)
        assert (
            jnp.isfinite(v_b2d)
            and gx_b2d.shape == x_b.shape
            and gw_b2d.shape == w.shape
        )

        # 4. Mapped key fails closed under vmap_axes='coalesce', works under 'independent'
        keys_b = jax.random.split(key, 3)
        with pytest.raises(ValueError, match="vmap_axes='coalesce'"):
            jax.vmap(
                lambda xi, ki: linear(
                    xi, w, policy=presets.nvfp4, backend="native", key=ki
                )
            )(x_b, keys_b)
        y_indep_k = jax.vmap(
            lambda xi, ki: linear(
                xi,
                w,
                policy=presets.nvfp4,
                backend="native",
                vmap_axes="independent",
                key=ki,
            )
        )(x_b, keys_b)
        assert y_indep_k.shape == (3, 197, 48)

        # 5. Both operands mapped (in_axes=(0, 0)) & lhs unmapped/rhs mapped (in_axes=(None, 0))
        w_b = jnp.broadcast_to(w[None, ...], (3, 48, 64))
        _, (gx_bb, gw_bb) = jax.jit(
            jax.value_and_grad(
                lambda xb, wb: jnp.sum(
                    jax.vmap(
                        lambda xi, wi: linear(
                            xi, wi, policy=presets.fp8_rowwise, backend="native"
                        )
                    )(xb, wb)
                ),
                argnums=(0, 1),
            )
        )(x_b, w_b)
        assert gx_bb.shape == x_b.shape and gw_bb.shape == w_b.shape

        _, (gx_nb, gw_nb) = jax.jit(
            jax.value_and_grad(
                lambda x1, wb: jnp.sum(
                    jax.vmap(
                        lambda wi: linear(
                            x1, wi, policy=presets.fp8_rowwise, backend="native"
                        )
                    )(wb)
                ),
                argnums=(0, 1),
            )
        )(x_b[0], w_b)
        assert gx_nb.shape == x_b[0].shape and gw_nb.shape == w_b.shape

        # 6. spmd_axis_name preservation inside vmap
        devices = jax.devices()
        if len(devices) >= 4:
            mesh = Mesh(np.array(devices[:4]).reshape(2, 2), ("dp", "tp"))
            with jax.set_mesh(mesh):
                x_spmd = jax.device_put(
                    jnp.ones((4, 32, 64), dtype=jnp.bfloat16),
                    NamedSharding(mesh, P("dp", None, None)),
                )
                for vm_mode in ("coalesce", "independent"):
                    y_spmd = jax.jit(
                        jax.vmap(
                            lambda xi, mode=vm_mode: linear(
                                xi,
                                w,
                                policy=presets.fp8_rowwise,
                                backend="native",
                                vmap_axes=mode,
                            ),
                            spmd_axis_name="dp",
                        )
                    )(x_spmd)
                    assert y_spmd.shape == (4, 32, 48)

    @pytest.mark.parametrize("tiled_axis", [-1, -2])
    def test_batch_tiles_preserve_rows_and_forward_casts_under_vmap(
        self, tiled_axis: int
    ) -> None:
        # A tile spans two batch members and either eight columns or four
        # rows. The last column/row tile is short in each case.
        tile = Block2D((-3, tiled_axis), (2, 8 if tiled_axis == -1 else 4))
        q = QSpec(Encoding(formats.get("fp8_e4m3fn"), (ScaleLevel(tile),)), absmax)
        tensorwise = presets.fp8_tensorwise.fprop
        assert isinstance(tensorwise, GemmSpec)
        policy = Policy(
            fprop=GemmSpec(q, HIGH_PRECISION),
            grad_lhs=HIGH_PRECISION,
            grad_rhs=GemmSpec(tensorwise.lhs, HIGH_PRECISION),
            backward_from_forward=True,
        )
        dims = (((2,), (2,)), ((0,), (0,)))
        report = explain_policy(
            policy, (3, 8, 16), (3, 3, 16), dims, backend="emulated"
        )
        assert report.fprop.misaligned_axes == ("batch",)

        # The first member sets a scale of one. In E4M3, 1.07 rounds up
        # to 1.125. The second vmapped lane has a scale of one eighth.
        lane = jnp.broadcast_to(jnp.array([448.0, 1.07])[:, None, None], (2, 7, 13))
        x = jnp.stack([lane, lane / 8])
        w = jnp.ones((2, 3, 13))

        @jax.jit
        def products(x, w):
            def project(w):
                return jax.vmap(
                    lambda a: dot_general(a, w, dims, policy=policy, backend="emulated")
                )(x)

            y, vjp = jax.vjp(project, w)
            return y, vjp(jnp.ones_like(y))[0]

        y, dw = products(x, w)
        values = np.array([448.0, 1.125])[:, None, None]
        expected = 13 * np.stack([values, values / 8])
        np.testing.assert_array_equal(y, np.broadcast_to(expected, y.shape))
        np.testing.assert_array_equal(dw, np.broadcast_to(7 * 1.125 * values, w.shape))

    @pytest.mark.parametrize("k", [16, 19])
    def test_quartet_transposes_decoded_forward_casts_per_lane(self, k: int) -> None:
        # The aligned case saves compact X. A ragged K replays its cast with
        # padding. W is always replayed, avoiding a second weight buffer.
        rng = np.random.default_rng(42)
        x = rng.normal(size=(2, 64, k)).astype(np.float32)
        x[0] *= 2.0**-14
        w = rng.normal(size=(128, k)).astype(np.float32)
        dy = jnp.asarray(rng.normal(size=(2, 64, 128)), jnp.float32)
        key = jax.random.key(42)

        def backward(a, b, policy):
            def project(x, w):
                return jax.vmap(
                    lambda lane: linear(
                        lane, w, policy=policy, key=key, backend="emulated"
                    )
                )(x)

            _, vjp = jax.vjp(project, a, b)
            return vjp(dy)

        policy = presets.nvfp4_quartet_ii
        legacy = replace(policy, backward_from_forward=False)
        x_fwd = np.stack([_ref_decoded_four_over_six(lane) for lane in x])
        w_fwd = _ref_decoded_four_over_six(w)
        compute_grad = jax.jit(backward, static_argnums=2)
        actual = compute_grad(x, w, policy)
        expected = compute_grad(x_fwd, w_fwd, legacy)
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a, b, rtol=2e-5, atol=1e-6)

    def test_static_cache_lhs_xq_symbolic_zeros_and_ad_boundaries(self) -> None:
        x = jnp.ones((32, 64), dtype=jnp.bfloat16)
        w = jnp.ones((48, 64), dtype=jnp.bfloat16)
        key = jax.random.key(5)

        # cache_lhs_xq: disabled on fp8_tensorwise under vmap_axes="coalesce", enabled under "independent"
        def _loss_with_mode(a: jax.Array, b: jax.Array, mode: Any) -> jax.Array:
            return jnp.sum(
                linear(
                    a,
                    b,
                    policy=presets.fp8_tensorwise,
                    backend="native",
                    vmap_axes=mode,
                )
            )

        jp_coal = jax.make_jaxpr(
            jax.value_and_grad(
                lambda a, b: _loss_with_mode(a, b, "coalesce"), argnums=(0, 1)
            )
        )(x, w)
        jp_indep = jax.make_jaxpr(
            jax.value_and_grad(
                lambda a, b: _loss_with_mode(a, b, "independent"), argnums=(0, 1)
            )
        )(x, w)
        fprop_coal = [
            e
            for e in jp_coal.jaxpr.eqns
            if e.primitive.name == "lignax_compute_fprop"
            and e.params["gemm"] == "fprop"
        ]
        fprop_indep = [
            e
            for e in jp_indep.jaxpr.eqns
            if e.primitive.name == "lignax_compute_fprop"
            and e.params["gemm"] == "fprop"
        ]
        assert len(fprop_coal) == 1 and fprop_coal[0].params["return_lhs_xq"] is False
        assert len(fprop_indep) == 1 and fprop_indep[0].params["return_lhs_xq"] is True

        # stop_gradient float weight skips grad_rhs completely (and disables cache_lhs_xq)
        jp_frozen_w = jax.make_jaxpr(
            jax.grad(
                lambda a, b: jnp.sum(
                    linear(
                        a,
                        jax.lax.stop_gradient(b),
                        policy=presets.fp8_tensorwise,
                        backend="native",
                        vmap_axes="independent",
                    )
                ),
                argnums=0,
            )
        )(x, w)
        gemms_fw = [
            e.params["gemm"]
            for e in jp_frozen_w.jaxpr.eqns
            if e.primitive.name == "lignax_compute_fprop"
        ]
        assert "grad_rhs" not in gemms_fw
        assert "grad_lhs" in gemms_fw

        # Unperturbed float lhs skips grad_lhs (still runs grad_rhs with cached x_q under independent)
        jp_frozen_x = jax.make_jaxpr(
            jax.grad(
                lambda a, b: jnp.sum(
                    linear(
                        jax.lax.stop_gradient(a),
                        b,
                        policy=presets.fp8_tensorwise,
                        backend="native",
                        vmap_axes="independent",
                    )
                ),
                argnums=1,
            )
        )(x, w)
        gemms_fx = [
            e.params["gemm"]
            for e in jp_frozen_x.jaxpr.eqns
            if e.primitive.name == "lignax_compute_fprop"
        ]
        assert "grad_lhs" not in gemms_fx
        assert "grad_rhs" in gemms_fx

        # Forward-mode jvp & jacfwd raise TypeError; grad(grad) raises NotImplementedError across ALL backends
        for pol, bk in (
            (presets.fp8_rowwise, "native"),
            (presets.nvfp4, "native"),
            (presets.fp8_rowwise, "emulated"),
            (_ALL_HP_POLICY, "native"),
        ):
            fn = lambda a, b, p=pol, be=bk: linear(
                a, b, policy=p, backend=be, key=key if p.requires_key else None
            )
            with pytest.raises(TypeError, match="Forward-mode AD"):
                jax.jvp(fn, (x, w), (jnp.ones_like(x), jnp.ones_like(w)))
            with pytest.raises(TypeError, match="Forward-mode AD"):
                jax.jacfwd(lambda a, f=fn: f(a, w))(x[:2])
            with pytest.raises(NotImplementedError):
                jax.grad(
                    lambda a, f=fn: jnp.sum(
                        jax.grad(lambda z, f2=f: jnp.sum(f2(z, w)))(a)
                    )
                )(x)

    @pytest.mark.parametrize("backend", ["emulated", "native"])
    def test_frozen_operand_preserves_its_grid_in_both_directions(
        self, backend: _policy.BackendName
    ) -> None:
        # An identity peer and cotangent expose every stored code directly.
        # INT8 includes values off the FP8 grid. Native execution instead
        # exercises a full-precision forward pass followed by an FP8 adjoint.
        policy = presets.fp8_tensorwise
        if backend == "native":
            policy = policy.with_high_precision(fprop=True)
            fmt = formats.get("fp8_e4m3fn")
        else:
            fmt = formats.get("int8")
        encoding = Encoding(fmt, (ScaleLevel(Tensor()),))
        codes = (
            jnp.arange(-128, 128, dtype=jnp.float32)
            .reshape(16, 16)
            .astype(fmt.native_dtype)
        )
        q = QArray.from_parts(codes, jnp.full((1, 1), 0.125), encoding)
        decoded = codes.astype(jnp.float32) * 0.125
        # Unit dynamic scale for the E4M3 forward and E5M2 incoming gradient.
        eye = jnp.eye(16, dtype=jnp.float32)
        peer = eye * 448
        cotangent = eye * 57344

        def apply(x, w):
            return linear(x, w, policy=policy, backend=backend)

        for fn, expected in (
            (lambda x: apply(x, q), decoded.T),
            (lambda w: apply(q, w), decoded),
        ):
            y, backward = jax.vjp(jax.jit(fn), peer)
            np.testing.assert_array_equal(y, expected * 448)
            np.testing.assert_array_equal(backward(cotangent)[0], decoded * 57344)

        batch = jnp.stack([peer, -peer])
        y, backward = jax.vjp(jax.jit(jax.vmap(lambda x: apply(x, q))), batch)
        np.testing.assert_array_equal(y, jnp.stack([decoded.T, -decoded.T]) * 448)
        grad = backward(jnp.stack([cotangent, -cotangent]))[0]
        np.testing.assert_array_equal(grad, jnp.stack([decoded, -decoded]) * 57344)

    def test_scalar_frozen_operand_preserves_outer_product_and_gradient(self) -> None:
        encoding = Encoding(formats.get("int4"), (ScaleLevel(Tensor()),))
        q = QArray.from_parts(jnp.int4(3), jnp.float32(0.5), encoding)
        x = jnp.array([1.0, -2.0])

        def product(a):
            return dot_general(q, a, (((), ()), ((), ())), policy=_ALL_HP_POLICY)

        y, pullback = jax.vjp(jax.jit(product), x)
        np.testing.assert_array_equal(y, 1.5 * x)
        np.testing.assert_array_equal(pullback(jnp.ones_like(y))[0], 1.5)

    @pytest.mark.parametrize("backend", ["native", "emulated"])
    def test_frozen_activation_scales_keep_their_own_cotangent(
        self, backend: _policy.BackendName
    ) -> None:
        # Each example contributes exactly I. Combining dY across lanes
        # before E5M2 casting would erase the first example completely.
        eye = jnp.eye(16)
        enc = Encoding(formats.get("fp8_e4m3fn"), (ScaleLevel(Tensor()),))
        activations = jax.vmap(
            lambda scale: QArray.from_parts(
                eye.astype(jnp.float8_e4m3fn), scale.reshape((1, 1)), enc
            )
        )(jnp.array([2.0**40, 1.0]))
        dy = jnp.stack([eye * 2.0**-40, eye])

        def loss(w, xs):
            y = jax.vmap(
                lambda x: linear(x, w, policy=presets.fp8_tensorwise, backend=backend)
            )(xs)
            return jnp.sum(y * dy)

        dw = jax.jit(jax.grad(loss))(eye, activations)
        np.testing.assert_allclose(dw, 2 * eye, rtol=2e-6)

    @pytest.mark.parametrize("backend", ["native", "emulated"])
    def test_frozen_quartet_pullback_resolves_high_precision_before_rotation(
        self, backend: _policy.BackendName
    ) -> None:
        w = QArray.from_parts(
            (2 * jnp.eye(16)).astype(jnp.float4_e2m1fn),
            jnp.ones((16, 1), jnp.float8_e4m3fn),
            core_presets.nvfp4.encoding,
            global_scale=jnp.array([[0.25]]),
        )
        policy = replace(presets.nvfp4_quartet_ii, qarray_bwd="dequantize_hp")
        x = jnp.ones((3, 16))
        dy = jnp.arange(x.size, dtype=x.dtype).reshape(x.shape)
        info = explain_policy(policy, x, w, backend=backend)
        assert info.grad_lhs.lowering == "high_precision"
        # This pullback no longer runs an RHT or needs a key.
        _, pullback = jax.vjp(
            jax.jit(lambda a: linear(a, w, policy=policy, backend=backend)), x
        )
        np.testing.assert_array_equal(pullback(dy)[0], dy / 2)

    def test_frozen_qarray_inference_qlora_and_bwd_guards(self) -> None:
        rng = np.random.default_rng(88)
        x = jnp.asarray(rng.normal(size=(32, 64)), dtype=jnp.bfloat16)
        w = jnp.asarray(rng.normal(size=(48, 64)), dtype=jnp.bfloat16)
        key = jax.random.key(88)

        # Forward-only NVFP4 frozen QArray inference needs key=None; packed QArray fails closed.
        qw_nv2d = jax.jit(lambda a: quantize(a, core_presets.nvfp4_2d))(w)
        y_inf = jax.jit(
            lambda a, b: linear(a, b, policy=presets.nvfp4, backend="native", key=None)
        )(x, qw_nv2d)
        assert y_inf.shape == (32, 48) and jnp.all(jnp.isfinite(y_inf))
        with pytest.raises(ValueError, match="packed QArray"):
            linear(x, qw_nv2d.pack(), policy=presets.nvfp4, backend="native")

        # QLoRA differentiation with partitioned frozen nvfp4_2d QArray.
        lora_a = jnp.asarray(rng.normal(size=(8, 64)) * 0.05, dtype=jnp.bfloat16)
        lora_b = jnp.asarray(rng.normal(size=(48, 8)) * 0.05, dtype=jnp.bfloat16)
        model = {"qw": qw_nv2d, "la": lora_a, "lb": lora_b}
        train_slice, frozen_slice = partition_tree_with_none(
            model, lignax.trainable_mask(model)
        )
        assert train_slice["qw"].values is None

        def _part_loss(x_in: jax.Array, tr: Any) -> jax.Array:
            full = combine_tree_with_none(tr, frozen_slice)
            base = linear(
                x_in, full["qw"], policy=presets.nvfp4, backend="native", key=key
            )
            delta = (x_in @ full["la"].T) @ full["lb"].T
            return jnp.mean((base + delta).astype(jnp.float32) ** 2)

        val, (gx, g_tr) = jax.jit(jax.value_and_grad(_part_loss, argnums=(0, 1)))(
            x, train_slice
        )
        assert jnp.isfinite(val) and jnp.all(jnp.isfinite(gx))
        assert jnp.all(jnp.isfinite(g_tr["la"])) and jnp.all(jnp.isfinite(g_tr["lb"]))

        # Positional-role symmetry: frozen QArray as lhs, trainable float as rhs.
        qx_nv2d = jax.jit(lambda a: quantize(a, core_presets.nvfp4_2d))(x)
        pol_no_rht = _without_grad_rhs_rht(presets.nvfp4)
        gw_from_qlhs = jax.jit(
            jax.grad(
                lambda wp: jnp.sum(
                    linear(qx_nv2d, wp, policy=pol_no_rht, backend="native", key=key)
                )
            )
        )(w)
        assert gw_from_qlhs.shape == w.shape and jnp.all(jnp.isfinite(gw_from_qlhs))

        # Non-transposition-invariant 1D-block QArray (mxfp8 / e8m0fnu):
        # qarray_bwd="error" fails closed; qarray_bwd="dequantize_hp" succeeds without NaN cotangents.
        qw_mx8 = jax.jit(lambda a: quantize(a, core_presets.mxfp8))(w)
        with pytest.raises(
            ComputeCompatibilityError, match="not transposition-invariant"
        ):
            jax.jit(
                jax.grad(
                    lambda xi: jnp.sum(
                        linear(xi, qw_mx8, policy=presets.mxfp8, backend="native")
                    )
                )
            )(x)
        pol_mx8_hp = replace(presets.mxfp8, qarray_bwd="dequantize_hp")
        gx_mx8 = jax.jit(
            jax.grad(
                lambda xi: jnp.sum(
                    linear(xi, qw_mx8, policy=pol_mx8_hp, backend="native")
                )
            )
        )(x)
        assert gx_mx8.shape == x.shape and jnp.all(jnp.isfinite(gx_mx8))

        # Online RHT + frozen QArray fails closed.
        with pytest.raises(ComputeCompatibilityError, match="online RHT"):
            jax.jit(
                jax.grad(
                    lambda wp: jnp.sum(
                        linear(
                            qx_nv2d, wp, policy=presets.nvfp4, backend="native", key=key
                        )
                    )
                )
            )(w)

    def test_frozen_qarray_subbyte_scan_emulated_and_export_isolation(self) -> None:
        rng = np.random.default_rng(88)
        x = jnp.asarray(rng.normal(size=(32, 64)), dtype=jnp.bfloat16)
        w = jnp.asarray(rng.normal(size=(48, 64)), dtype=jnp.bfloat16)

        sp_u4 = QSpec(
            Encoding(
                formats.get("uint4"),
                (ScaleLevel(Channel((-1,)), "float32", False),),
            ),
            minmax,
        )
        sp_i4 = QSpec(
            Encoding(
                formats.get("int4"),
                (ScaleLevel(Channel((-1,)), "float32", True),),
            ),
            absmax,
        )
        pol_emu_hp = Policy(
            fprop=GemmSpec(HIGH_PRECISION, HIGH_PRECISION),
            grad_lhs=HIGH_PRECISION,
            grad_rhs=HIGH_PRECISION,
            qarray_bwd="dequantize_hp",
        )

        # Only CPU can slice a pre-stacked 84.5-byte int4 array. The CUDA
        # suite scans aligned slices and also builds odd residuals in the body.
        cpu = jax.devices("cpu")[0]
        for sp_sub in (sp_i4, sp_u4):
            w_stack = jnp.asarray(
                rng.normal(size=(3, 13, 13)), dtype=jnp.bfloat16, device=cpu
            )
            q_stack = jax.jit(jax.vmap(lambda wi, sp_s=sp_sub: quantize(wi, sp_s)))(
                w_stack
            )
            x_odd = jnp.asarray(
                rng.normal(size=(5, 13)), dtype=jnp.bfloat16, device=cpu
            )

            def _scan_loss(x0: jax.Array, qs: QArray = q_stack) -> jax.Array:
                def _step(carry: jax.Array, q_layer: QArray) -> tuple[jax.Array, None]:
                    return linear(
                        carry, q_layer, policy=pol_emu_hp, backend="emulated"
                    ), None

                xf, _ = jax.lax.scan(_step, x0, qs)
                return jnp.sum(xf.astype(jnp.float32) ** 2)

            gx_odd = jax.jit(jax.grad(_scan_loss))(x_odd)
            assert_int4_scan_gradient(gx_odd, x_odd, w_stack, signed=sp_sub is sp_i4)

        # NF4 (emulated) and asymmetric uint4 (native HIGH_PRECISION) dequantize before padding.
        qw_nf4 = jax.jit(lambda a: quantize(a, core_presets.nf4))(w)
        y_nf4 = jax.jit(
            lambda a, b: linear(a, b, policy=pol_emu_hp, backend="emulated")
        )(x, qw_nf4)
        np.testing.assert_allclose(
            np.asarray(y_nf4, dtype=np.float32),
            np.asarray(
                x.astype(jnp.float32) @ qw_nf4.dequantize().astype(jnp.float32).T
            ),
            rtol=1e-2,
            atol=1e-2,
        )
        qw_u4 = jax.jit(lambda a: quantize(a, sp_u4))(w)
        y_u4_hp = jax.jit(
            lambda a, b: linear(a, b, policy=_ALL_HP_POLICY, backend="native")
        )(x, qw_u4)
        np.testing.assert_allclose(
            np.asarray(y_u4_hp, dtype=np.float32),
            np.asarray(
                x.astype(jnp.float32) @ qw_u4.dequantize().astype(jnp.float32).T
            ),
            rtol=1e-2,
            atol=1e-2,
        )

        # Zero export_ops ContextVar leakage under mode='qdq' and mode='plain_onnx'.
        qw_mx8 = jax.jit(lambda a: quantize(a, core_presets.mxfp8))(w)
        pol_mx8_hp = replace(presets.mxfp8, qarray_bwd="dequantize_hp")
        for mode in ("qdq", "plain_onnx"):
            with export_ops.lowering_context(mode=mode):
                y_iso = jax.jit(
                    lambda a, b: linear(a, b, policy=pol_mx8_hp, backend="native")
                )(x, qw_mx8)
                gx_iso = jax.jit(
                    jax.grad(
                        lambda xi: jnp.sum(
                            linear(xi, qw_mx8, policy=pol_mx8_hp, backend="native")
                        )
                    )
                )(x)
                assert y_iso.shape == (32, 48) and gx_iso.shape == x.shape

    def test_frozen_qarray_vmap_coalescing_and_rht(self) -> None:
        rng = np.random.default_rng(89)
        key = jax.random.key(89)
        x_b = jnp.asarray(rng.normal(size=(2, 32, 64)), dtype=jnp.bfloat16)
        w = jnp.asarray(rng.normal(size=(48, 64)), dtype=jnp.bfloat16)
        sp_u4 = QSpec(
            Encoding(
                formats.get("uint4"),
                (ScaleLevel(Channel((-1,)), "float32", False),),
            ),
            minmax,
        )
        pol_emu_hp = Policy(
            fprop=GemmSpec(HIGH_PRECISION, HIGH_PRECISION),
            grad_lhs=HIGH_PRECISION,
            grad_rhs=HIGH_PRECISION,
            qarray_bwd="dequantize_hp",
        )
        qw_nv2d = jax.jit(lambda a: quantize(a, core_presets.nvfp4_2d))(w)
        qw_u4 = jax.jit(lambda a: quantize(a, sp_u4))(w)

        # QLoRA under vmap (unmapped frozen nvfp4_2d, emulated uint4, and HIGH_PRECISION).
        for cur_qw, cur_pol, cur_bk in (
            (qw_nv2d, presets.nvfp4, "native"),
            (qw_u4, pol_emu_hp, "emulated"),
            (qw_nv2d, _ALL_HP_POLICY, "native"),
        ):
            gx_vq = jax.jit(
                jax.grad(
                    lambda xb, q=cur_qw, p=cur_pol, b=cur_bk: jnp.sum(
                        jax.vmap(
                            lambda xi: linear(
                                xi,
                                q,
                                policy=p,
                                backend=b,
                                key=key if p.requires_key else None,
                            )
                        )(xb)
                    )
                )
            )(x_b)
            assert gx_vq.shape == x_b.shape and jnp.all(jnp.isfinite(gx_vq))

        # Mapped frozen QArray lhs (nvfp4_2d native, emulated uint4, 1-level Block2D square, HIGH_PRECISION).
        pol_no_rht = _without_grad_rhs_rht(presets.nvfp4)
        qx_b_nv2d = jax.jit(jax.vmap(lambda xi: quantize(xi, core_presets.nvfp4_2d)))(
            x_b
        )
        qx_b_u4 = jax.jit(jax.vmap(lambda xi: quantize(xi, sp_u4)))(x_b)
        b2d_1lvl_sp = QSpec(
            Encoding(
                formats.get("fp8_e4m3fn"),
                (ScaleLevel(Block2D((-2, -1), (16, 16)), "float32", True),),
            ),
            absmax,
        )
        qx_b_1lvl = jax.jit(jax.vmap(lambda xi: quantize(xi, b2d_1lvl_sp)))(x_b)
        for cur_qx, cur_pol, cur_bk in (
            (qx_b_nv2d, pol_no_rht, "native"),
            (qx_b_u4, pol_emu_hp, "emulated"),
            (qx_b_nv2d, _ALL_HP_POLICY, "native"),
            (
                qx_b_1lvl,
                Policy(
                    GemmSpec(b2d_1lvl_sp, b2d_1lvl_sp),
                    HIGH_PRECISION,
                    GemmSpec(b2d_1lvl_sp, b2d_1lvl_sp),
                ),
                "emulated",
            ),
        ):
            gw_vq = jax.jit(
                jax.grad(
                    lambda wp, qx=cur_qx, p=cur_pol, b=cur_bk: jnp.sum(
                        jax.vmap(
                            lambda qxi: linear(
                                qxi,
                                wp,
                                policy=p,
                                backend=b,
                                key=key if p.requires_key else None,
                            )
                        )(qx)
                    )
                )
            )(w)
            assert gw_vq.shape == w.shape and jnp.all(jnp.isfinite(gw_vq))

        # Coalesced vmap with online RHT on fprop.
        rht_fprop_pol = Policy(
            fprop=GemmSpec(core_presets.nvfp4, core_presets.nvfp4, rht=RHTConfig(16)),
            grad_lhs=HIGH_PRECISION,
            grad_rhs=HIGH_PRECISION,
        )
        y_vrht = jax.jit(
            jax.vmap(
                lambda xi: linear(
                    xi, w, policy=rht_fprop_pol, backend="native", key=key
                )
            )
        )(x_b)
        assert y_vrht.shape == (2, 32, 48) and jnp.all(jnp.isfinite(y_vrht))


# ---------------------------------------------------------------------------
# 6. Tracing, Symbolic Export, Statistical Oracles, & Multi-Device CPU Parity
# ---------------------------------------------------------------------------


class TestTracingStatisticalOraclesAndMultiDeviceCPU:
    def test_zero_probe_eval_shape_and_symbolic_jax_export(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _boom(*_args: Any, **_kwargs: Any) -> bool:
            raise AssertionError("Default require_hardware=False must never probe")

        monkeypatch.setattr(_capabilities, "_probe_fn", _boom)

        x_sds = jax.ShapeDtypeStruct((16, 64), jnp.bfloat16)
        w_sds = jax.ShapeDtypeStruct((48, 64), jnp.bfloat16)
        out_sds = jax.eval_shape(
            lambda a, b: linear(a, b, policy=presets.nvfp4, backend="native"),
            x_sds,
            w_sds,
        )
        assert out_sds.shape == (16, 48) and out_sds.dtype == jnp.bfloat16

        # Symbolic batch/free dim "B" on direct and vmap-coalesced RTN fprop
        sym_b = jax.export.symbolic_shape("B")[0]
        exp_direct = jax.export.export(
            jax.jit(
                lambda a, b: linear(a, b, policy=presets.fp8_rowwise, backend="native")
            )
        )(
            jax.ShapeDtypeStruct((sym_b, 64), jnp.bfloat16),
            jax.ShapeDtypeStruct((48, 64), jnp.bfloat16),
        )
        assert exp_direct.out_avals[0].shape == (sym_b, 48)

        exp_vmap = jax.export.export(
            jax.jit(
                lambda xb, b: jax.vmap(
                    lambda xi: linear(xi, b, policy=presets.nvfp4, backend="native")
                )(xb)
            ),
            platforms=("cpu",),
        )(
            jax.ShapeDtypeStruct((sym_b, 16, 64), jnp.bfloat16),
            jax.ShapeDtypeStruct((48, 64), jnp.bfloat16),
        )
        assert exp_vmap.out_avals[0].shape == (sym_b, 16, 48)

        # Symbolic contracting dim fails closed with ValueError
        sym_k = jax.export.symbolic_shape("K")[0]
        with pytest.raises(ValueError, match="concrete integer"):
            jax.export.export(
                jax.jit(
                    lambda a, b: linear(
                        a, b, policy=presets.fp8_rowwise, backend="native"
                    )
                )
            )(
                jax.ShapeDtypeStruct((16, sym_k), jnp.bfloat16),
                jax.ShapeDtypeStruct((48, sym_k), jnp.bfloat16),
            )

        # Symbolic stochastic shape fails closed with ValueError
        sr_fprop = Policy(
            fprop=presets.mxfp4.grad_lhs,
            grad_lhs=HIGH_PRECISION,
            grad_rhs=HIGH_PRECISION,
        )
        with pytest.raises(ValueError, match="concrete ints"):
            jax.export.export(
                jax.jit(
                    lambda a, b, k: linear(
                        a, b, policy=sr_fprop, backend="emulated", key=k
                    )
                )
            )(
                jax.ShapeDtypeStruct((sym_b, 64), jnp.bfloat16),
                jax.ShapeDtypeStruct((48, 64), jnp.bfloat16),
                jax.ShapeDtypeStruct((), jax.random.key(0).dtype),
            )

    def test_monte_carlo_unbiasedness_and_convergence_oracles(self) -> None:
        rng = np.random.default_rng(2026)
        n_trials = 2048
        keys = jax.random.split(jax.random.key(2026), n_trials)

        def _make_nvfp4_inrange(raw: np.ndarray, scale: float = 1.0) -> jax.Array:
            """Anchor each 16-block's absmax to an exact power of 2 in {0.5, 1, 2, 4}*scale.

            That makes ab/6 in {56, 112, 224, 448} (NVFP4) and {32, 64, 128, 256} and
            ab/4 in {48, 96, 192, 384} (FourOverSix) exact in E4M3 with zero peak clipping.
            """
            arr = raw.astype(np.float32).copy()
            orig_shape = arr.shape
            blocks = arr.reshape(-1, 16)
            powers = np.array([0.5, 1.0, 2.0, 4.0], dtype=np.float32) * np.float32(
                scale
            )
            targets = powers[np.arange(blocks.shape[0]) % len(powers)]
            cur_max = np.max(np.abs(blocks), axis=-1, keepdims=True)
            blocks = np.where(
                cur_max > 0.0, blocks * (0.95 * targets[:, None] / cur_max), 0.0
            )
            blocks[:, 0] = targets
            return jnp.asarray(blocks.reshape(orig_shape), dtype=jnp.float32)

        def _assert_sr_unbiased(
            samples: jax.Array, ref: np.ndarray, label: str
        ) -> None:
            s_f64 = np.asarray(samples, dtype=np.float64)
            ref_f64 = np.asarray(ref, dtype=np.float64)
            mean_full = np.mean(s_f64, axis=0)
            se_full = np.std(s_f64, axis=0) / np.sqrt(n_trials)
            err_full = np.abs(mean_full - ref_f64)
            max_ref = float(np.max(np.abs(ref_f64)))
            nz = se_full > 0.0
            assert np.all(err_full[nz] <= 5.5 * se_full[nz] + 1e-6 * max_ref), (
                f"{label} nonzero-SE unbiasedness failed"
            )
            if np.any(~nz):
                # Elements within ~1/N of a grid point can experience 0/N Bernoulli flips
                # (emp_se == 0); bound their error by the 12/N single-step Wilson ceiling.
                step_bound = 0.5 * np.abs(ref_f64[~nz]) + (max_ref / 12.0)
                assert np.all(
                    err_full[~nz] <= (12.0 / n_trials) * step_bound + 1e-6 * max_ref
                ), f"{label} zero-SE Bernoulli unbiasedness failed"
            err_256 = float(
                np.sqrt(np.mean((np.mean(s_f64[:256], axis=0) - ref_f64) ** 2))
            )
            err_2048 = float(np.sqrt(np.mean((mean_full - ref_f64) ** 2)))
            assert err_256 / max(err_2048, 1e-12) >= 2.0, (
                f"{label} O(1/sqrt(N)) convergence ratio too low: {err_256 / max(err_2048, 1e-12):.2f}"
            )

        # 1. Single-operand SR unbiasedness + O(1/sqrt(N)) convergence across distributions & 1e-5 scale
        x_norm = jnp.asarray(rng.normal(0.0, 1.0, size=(1, 32, 128)), dtype=jnp.float32)
        x_t3 = jnp.asarray(rng.standard_t(3.0, size=(1, 32, 128)), dtype=jnp.float32)
        x_small = x_norm * jnp.float32(1e-5)
        x_nv_norm = _make_nvfp4_inrange(
            rng.normal(0.0, 1.0, size=(1, 32, 128)), scale=1.0
        )
        x_nv_small = _make_nvfp4_inrange(
            rng.normal(0.0, 1.0, size=(1, 32, 128)), scale=1e-5
        )

        mx4_sr = QSpecQuantizer(
            replace(core_presets.mxfp4, range=AbsMax("ceil"), rounding="stochastic")
        )
        nv4_sr = QSpecQuantizer(replace(core_presets.nvfp4, rounding="stochastic"))
        nv4_sr_small_eps = QSpecQuantizer(
            replace(core_presets.nvfp4, eps=1e-12, rounding="stochastic")
        )
        fos_sr = FourOverSixQuantizer(
            core_presets.nvfp4.encoding, rounding="stochastic"
        )

        for label, qop, x_t in (
            ("mxfp4-normal", mx4_sr, x_norm),
            ("mxfp4-student-t3", mx4_sr, x_t3),
            ("mxfp4-1e-5", mx4_sr, x_small),
            ("nvfp4-normal", nv4_sr, x_nv_norm),
            ("nvfp4-1e-5", nv4_sr_small_eps, x_nv_small),
            ("four_over_six-normal", fos_sr, x_nv_norm),
            ("four_over_six-1e-5", fos_sr, x_nv_small),
        ):
            samples = jax.jit(
                jax.vmap(
                    lambda k, q_o=qop, x_in=x_t: _backends._dequantize_canonical_qarray(
                        q_o.quantize_operand(x_in, key=k, ctx=_backends._EMULATED_CTX),
                        jnp.float32,
                    )
                )
            )(keys)
            _assert_sr_unbiased(samples, np.asarray(x_t), label)

        # 2. 3-GEMM backward unbiasedness: mxfp4 & in-range nvfp4/nvfp4_four_over_six
        #    grad_lhs/grad_rhs -> dY @ Q_RTN(W) and dY^T @ Q_RTN(X)
        x_m = jnp.asarray(rng.normal(0.0, 1.0, size=(128, 32)), dtype=jnp.float32)
        w_m = jnp.asarray(rng.normal(0.0, 1.0, size=(128, 32)), dtype=jnp.float32)
        dy_m = jnp.asarray(rng.normal(0.0, 1.0, size=(128, 128)), dtype=jnp.float32)

        def _check_3gemm_bwd(
            label: str, pol: Policy, x_in: jax.Array, w_in: jax.Array, dy_in: jax.Array
        ) -> None:
            def _bwd(k: jax.Array) -> tuple[jax.Array, jax.Array]:
                return jax.grad(
                    lambda a, b: jnp.sum(
                        linear(a, b, policy=pol, backend="emulated", key=k) * dy_in
                    ),
                    argnums=(0, 1),
                )(x_in, w_in)

            gxs, gws = jax.jit(jax.vmap(_bwd))(keys)
            assert isinstance(pol.grad_lhs, GemmSpec) and isinstance(
                pol.grad_rhs, GemmSpec
            )
            w_t_q = _backends._dequantize_canonical_qarray(
                pol.grad_lhs.rhs.quantize_operand(  # type: ignore[union-attr]
                    w_in.T[None, ...], key=None, ctx=_backends._EMULATED_CTX
                ),
                jnp.float32,
            )[0]
            x_t_q = _backends._dequantize_canonical_qarray(
                pol.grad_rhs.rhs.quantize_operand(  # type: ignore[union-attr]
                    x_in.T[None, ...], key=None, ctx=_backends._EMULATED_CTX
                ),
                jnp.float32,
            )[0]
            dy_ref = np.asarray(dy_in, np.float64)
            gx_ref = dy_ref @ np.asarray(w_t_q.T)
            gw_ref = dy_ref.T @ np.asarray(x_t_q.T)
            for name, samples, ref in (
                ("grad_lhs", gxs, gx_ref),
                ("grad_rhs", gws, gw_ref),
            ):
                s_f64 = np.asarray(samples, dtype=np.float64)
                ref_f64 = np.asarray(ref, dtype=np.float64)
                m_arr = np.mean(s_f64, axis=0)
                se_arr = np.std(s_f64, axis=0) / np.sqrt(n_trials)
                assert np.all(
                    np.abs(m_arr - ref_f64)
                    <= 5.5 * se_arr + 1e-5 * np.max(np.abs(ref_f64))
                ), f"{label} {name} unbiasedness failed"

        _check_3gemm_bwd("mxfp4", presets.mxfp4, x_m, w_m, dy_m)
        # In-range dY (blocks along both rows for dgrad and columns for wgrad) without RHT
        dy_inrange = jnp.asarray(
            _make_nvfp4_inrange(rng.normal(0.0, 1.0, size=(128, 128))),
            dtype=jnp.float32,
        )
        # Ensure columns of dy_inrange (dY^T rows) also have exact power-of-2 block maxes.
        dy_sym = jnp.where(
            jnp.arange(128)[:, None] % 16 == 0,
            jnp.float32(2.0),
            jnp.where(
                jnp.arange(128)[None, :] % 16 == 0,
                jnp.float32(2.0),
                jnp.clip(dy_inrange * 0.4, -1.8, 1.8),
            ),
        )
        _check_3gemm_bwd(
            "nvfp4", _without_grad_rhs_rht(presets.nvfp4), x_m, w_m, dy_sym
        )
        _check_3gemm_bwd(
            "nvfp4_four_over_six",
            _without_grad_rhs_rht(presets.nvfp4_four_over_six),
            x_m,
            w_m,
            dy_sym,
        )

        # Quartet II §4 conditions the two MS-EDEN products on the saved
        # forward casts. The deterministic Four-Over-Six bias remains.
        x_fwd = _ref_decoded_four_over_six(x_m)
        w_fwd = _ref_decoded_four_over_six(w_m)
        for scale in (1.0, 1e-5):
            dy_s = dy_m * jnp.float32(scale)
            gx_fp32 = np.asarray(dy_s) @ w_fwd
            gw_fp32 = np.asarray(dy_s).T @ x_fwd

            def _bwd_q2(
                k: jax.Array, dy_cur: jax.Array = dy_s
            ) -> tuple[jax.Array, jax.Array]:
                return jax.grad(
                    lambda a, b: jnp.sum(
                        linear(
                            a,
                            b,
                            policy=presets.nvfp4_quartet_ii,
                            backend="emulated",
                            key=k,
                        )
                        * dy_cur
                    ),
                    argnums=(0, 1),
                )(x_m, w_m)

            gxs_q, gws_q = jax.jit(jax.vmap(_bwd_q2))(keys)
            for name, samples, ref in (
                ("grad_lhs", gxs_q, gx_fp32),
                ("grad_rhs", gws_q, gw_fp32),
            ):
                s_f64 = np.asarray(samples, dtype=np.float64)
                ref_f64 = np.asarray(ref, dtype=np.float64)
                m_arr = np.mean(s_f64, axis=0)
                se_arr = np.std(s_f64, axis=0) / np.sqrt(n_trials)
                assert np.all(
                    np.abs(m_arr - ref_f64)
                    <= 5.5 * se_arr + 5e-3 * np.max(np.abs(ref_f64))
                ), f"quartet_ii scale={scale} {name} unbiasedness failed"

    @pytest.mark.parametrize(
        "preset_name", ["fp8_tensorwise", "fp8_rowwise", "mxfp8", "nvfp4"]
    )
    def test_gspmd_auto_parity(self, preset_name: str) -> None:
        devices = jax.devices()
        if len(devices) < 4:
            pytest.skip(
                "Requires >= 4 CPU devices (--xla_force_host_platform_device_count=4)"
            )

        pol = getattr(presets, preset_name)
        rng = np.random.default_rng(707)
        # M=64 gives M_local=32 on dp=2, divisible by both 16 (nvfp4) and 32 (mxfp8) blocks.
        x_host = jnp.asarray(rng.normal(size=(64, 64)), dtype=jnp.bfloat16)
        w_host = jnp.asarray(rng.normal(size=(64, 64)), dtype=jnp.bfloat16)
        key = jax.random.key(707)
        mesh_auto = Mesh(
            np.array(devices[:4]).reshape(2, 2),
            ("dp", "tp"),
            axis_types=(AxisType.Auto, AxisType.Auto),
        )

        def _step(
            a: jax.Array, b: jax.Array
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            return jax.value_and_grad(
                lambda xa, wb: jnp.mean(
                    linear(xa, wb, policy=pol, backend="native", key=key).astype(
                        jnp.float32
                    )
                    ** 2
                ),
                argnums=(0, 1),
            )(a, b)

        v1, (gx1, gw1) = jax.jit(_step)(x_host, w_host)
        with jax.set_mesh(mesh_auto):
            x_sh = jax.device_put(x_host, NamedSharding(mesh_auto, P("dp", None)))
            w_sh = jax.device_put(w_host, NamedSharding(mesh_auto, P("tp", None)))
            v4, (gx4, gw4) = jax.jit(_step)(x_sh, w_sh)
        np.testing.assert_allclose(float(v4), float(v1), rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(
            np.asarray(gx4, dtype=np.float32),
            np.asarray(gx1, dtype=np.float32),
            rtol=1e-3,
            atol=1e-3,
        )
        np.testing.assert_allclose(
            np.asarray(gw4, dtype=np.float32),
            np.asarray(gw1, dtype=np.float32),
            rtol=1e-3,
            atol=1e-3,
        )

    def test_gspmd_explicit_auto_axes_parity(self) -> None:
        devices = jax.devices()
        if len(devices) < 4:
            pytest.skip(
                "Requires >= 4 CPU devices (--xla_force_host_platform_device_count=4)"
            )

        rng = np.random.default_rng(707)
        x_host = jnp.asarray(rng.normal(size=(64, 64)), dtype=jnp.bfloat16)
        w_host = jnp.asarray(rng.normal(size=(64, 64)), dtype=jnp.bfloat16)
        b_host = jnp.asarray(rng.normal(size=(64,)) * 0.1, dtype=jnp.bfloat16)
        mesh_exp = Mesh(
            np.array(devices[:4]).reshape(2, 2),
            ("dp", "tp"),
            axis_types=(AxisType.Explicit, AxisType.Explicit),
        )

        # Passing out_sharding outside explicit mesh or with shard_axes fails closed.
        with pytest.raises(ValueError, match="AxisType.Explicit"):
            linear(
                x_host,
                w_host,
                policy=presets.fp8_rowwise,
                out_sharding=P("dp", "tp"),
            )
        with pytest.raises(ValueError, match="both out_sharding and shard_axes"):
            linear(
                x_host,
                w_host,
                policy=presets.fp8_rowwise,
                out_sharding=P("dp", "tp"),
                shard_axes=ShardAxes.data_parallel(("dp",)),
            )

        y_ref = jax.jit(
            lambda a, w_, bi: linear(
                a, w_, bi, policy=presets.fp8_rowwise, backend="native"
            )
        )(x_host, w_host, b_host)

        with jax.set_mesh(mesh_exp):
            # Column-parallel (inferred out_sharding = P("dp", "tp")) with bias.
            x_e = jax.device_put(x_host, NamedSharding(mesh_exp, P("dp", None)))
            w_e = jax.device_put(w_host, NamedSharding(mesh_exp, P("tp", None)))
            b_e = jax.device_put(b_host, NamedSharding(mesh_exp, P("tp")))
            y_e = jax.jit(
                lambda a, w_, bi: linear(
                    a, w_, bi, policy=presets.fp8_rowwise, backend="native"
                )
            )(x_e, w_e, b_e)
            assert y_e.sharding == NamedSharding(mesh_exp, P("dp", "tp"))
            np.testing.assert_allclose(
                np.asarray(y_e, dtype=np.float32),
                np.asarray(y_ref, dtype=np.float32),
                rtol=1e-3,
                atol=1e-3,
            )

            # Einsum post-transpose preserves explicit output sharding.
            ye_t = jax.jit(
                lambda a, w_: einsum(
                    "mk,nk->nm", a, w_, policy=presets.fp8_rowwise, backend="emulated"
                )
            )(x_e, w_e)
            assert ye_t.sharding == NamedSharding(mesh_exp, P("tp", "dp"))

            # Row-parallel contracting sharding requires explicit out_sharding=.
            x_rp = jax.device_put(x_host, NamedSharding(mesh_exp, P("dp", "tp")))
            w_rp = jax.device_put(w_host, NamedSharding(mesh_exp, P(None, "tp")))
            with pytest.raises(Exception, match="out_sharding"):
                jax.jit(
                    lambda a, w_: linear(
                        a, w_, policy=presets.fp8_rowwise, backend="native"
                    )
                )(x_rp, w_rp)
            y_rp = jax.jit(
                lambda a, w_: linear(
                    a,
                    w_,
                    policy=presets.fp8_rowwise,
                    backend="native",
                    out_sharding=P("dp", None),
                )
            )(x_rp, w_rp)
            assert y_rp.sharding == NamedSharding(mesh_exp, P("dp", None))

            # 0-length short-circuit preserves explicit out_sharding.
            x0_e = jax.device_put(
                jnp.zeros((0, 64), dtype=jnp.bfloat16),
                NamedSharding(mesh_exp, P("dp", None)),
            )
            y0_e = jax.jit(
                lambda a, w_: linear(
                    a, w_, policy=presets.fp8_rowwise, backend="native"
                )
            )(x0_e, w_e)
            assert y0_e.shape == (0, 64) and y0_e.sharding == NamedSharding(
                mesh_exp, P("dp", "tp")
            )

    def test_manual_shard_map_shard_axes_parity(self) -> None:
        devices = jax.devices()
        if len(devices) < 4:
            pytest.skip(
                "Requires >= 4 CPU devices (--xla_force_host_platform_device_count=4)"
            )

        rng = np.random.default_rng(707)
        x_host = jnp.asarray(rng.normal(size=(64, 64)), dtype=jnp.bfloat16)
        w_host = jnp.asarray(rng.normal(size=(64, 64)), dtype=jnp.bfloat16)
        key = jax.random.key(707)
        mesh_auto = Mesh(
            np.array(devices[:4]).reshape(2, 2),
            ("dp", "tp"),
            axis_types=(AxisType.Auto, AxisType.Auto),
        )

        y_1d_row = jax.jit(
            lambda a, w_: linear(a, w_, policy=presets.fp8_rowwise, backend="native")
        )(x_host, w_host)
        y_1d_mx8 = jax.jit(
            lambda a, w_: linear(
                a,
                w_,
                policy=presets.mxfp8,
                backend="native",
                preferred_element_type=jnp.float32,
            )
        )(x_host, w_host)

        with jax.set_mesh(mesh_auto):
            # Column-parallel shard_map on shard-exact fp8_rowwise matches 1-device.
            x_sh = jax.device_put(x_host, NamedSharding(mesh_auto, P("dp", None)))
            w_sh = jax.device_put(w_host, NamedSharding(mesh_auto, P("tp", None)))
            sa_col = ShardAxes.column_parallel(tp=("tp",), dp=("dp",))
            y_sm_col = jax.shard_map(
                lambda xl, wl: linear(
                    xl,
                    wl,
                    policy=presets.fp8_rowwise,
                    backend="native",
                    shard_axes=sa_col,
                ),
                mesh=mesh_auto,
                in_specs=(P("dp", None), P("tp", None)),
                out_specs=P("dp", "tp"),
            )(x_sh, w_sh)
            np.testing.assert_allclose(
                np.asarray(y_sm_col, dtype=np.float32),
                np.asarray(y_1d_row, dtype=np.float32),
                rtol=1e-3,
                atol=1e-3,
            )

            # Row-parallel shard_map on shard-exact mxfp8 (local K=32 divisible by 32) + caller psum.
            x_rp = jax.device_put(x_host, NamedSharding(mesh_auto, P("dp", "tp")))
            w_rp = jax.device_put(w_host, NamedSharding(mesh_auto, P(None, "tp")))
            sa_row = ShardAxes.row_parallel(tp=("tp",), dp=("dp",))
            y_sm_row = jax.shard_map(
                lambda xl, wl: jax.lax.psum(
                    linear(
                        xl,
                        wl,
                        policy=presets.mxfp8,
                        backend="native",
                        shard_axes=sa_row,
                        preferred_element_type=jnp.float32,
                    ),
                    "tp",
                ),
                mesh=mesh_auto,
                in_specs=(P("dp", "tp"), P(None, "tp")),
                out_specs=P("dp", None),
            )(x_rp, w_rp)
            np.testing.assert_allclose(
                np.asarray(y_sm_row, dtype=np.float32),
                np.asarray(y_1d_mx8, dtype=np.float32),
                rtol=1e-3,
                atol=1e-3,
            )

            # Cross-rank RHT sign vector bit-identity across contracting ("tp") shards.
            signs_all = jax.shard_map(
                lambda _dummy: _backends._draw_rht_signs(
                    _policy._derive_role_key(key, "grad_rhs", "rht", sa_row), 16
                )[None, None, :],
                mesh=mesh_auto,
                in_specs=P("dp", "tp"),
                out_specs=P("dp", "tp", None),
            )(jnp.zeros((2, 2), dtype=jnp.float32))
            ref_signs = np.asarray(
                _backends._draw_rht_signs(
                    _policy._derive_role_key(key, "grad_rhs", "rht", None), 16
                )
            )
            for di in range(2):
                for ti in range(2):
                    assert_bitwise_equal(signs_all[di, ti], ref_signs)

            # Column+row-parallel shard_map(..., check_vma=True) value_and_grad matches 1-device
            # on shard-exact mxfp8 (local K=32, local M=32 divisible by block_size=32).
            w1_h = (
                jax.random.normal(jax.random.PRNGKey(211), (64, 64), dtype=jnp.bfloat16)
                / 8.0
            )
            w2_h = (
                jax.random.normal(jax.random.PRNGKey(212), (64, 64), dtype=jnp.bfloat16)
                / 8.0
            )
            x3_h = jax.random.normal(
                jax.random.PRNGKey(213), (4, 16, 64), dtype=jnp.bfloat16
            )

            def _ref_loss(w1_l, w2_l):
                h = jax.vmap(
                    lambda xi: linear(
                        xi, w1_l, policy=presets.mxfp8, backend="emulated"
                    )
                )(x3_h)
                y = jax.vmap(
                    lambda hi: linear(
                        hi, w2_l, policy=presets.mxfp8, backend="emulated"
                    )
                )(jax.nn.gelu(h))
                return jnp.mean(y.astype(jnp.float32) ** 2)

            ref_v, (ref_g1, ref_g2) = jax.jit(jax.value_and_grad(_ref_loss, (0, 1)))(
                w1_h, w2_h
            )
            w1_s = jax.device_put(w1_h, NamedSharding(mesh_auto, P("tp", None)))
            w2_s = jax.device_put(w2_h, NamedSharding(mesh_auto, P(None, "tp")))
            x3_s = jax.device_put(x3_h, NamedSharding(mesh_auto, P("dp", None, None)))

            def _sm_body(w1_l, w2_l, x_l):
                def _local_loss(a, b):
                    h = jax.vmap(
                        lambda xi: linear(
                            xi,
                            a,
                            policy=presets.mxfp8,
                            backend="emulated",
                            shard_axes=sa_col,
                        )
                    )(x_l)
                    y = jax.vmap(
                        lambda hi: linear(
                            hi,
                            b,
                            policy=presets.mxfp8,
                            backend="emulated",
                            shard_axes=sa_row,
                        )
                    )(jax.nn.gelu(h))
                    y = jax.lax.psum(y, "tp")
                    return jax.lax.pmean(jnp.mean(y.astype(jnp.float32) ** 2), "dp")

                return jax.value_and_grad(_local_loss, (0, 1))(w1_l, w2_l)

            sm_v, (sm_g1, sm_g2) = jax.jit(
                jax.shard_map(
                    _sm_body,
                    mesh=mesh_auto,
                    in_specs=(P("tp", None), P(None, "tp"), P("dp", None, None)),
                    out_specs=(P(), (P("tp", None), P(None, "tp"))),
                    check_vma=True,
                )
            )(w1_s, w2_s, x3_s)
            np.testing.assert_allclose(float(sm_v), float(ref_v), rtol=5e-3, atol=5e-3)
            np.testing.assert_allclose(
                np.asarray(sm_g1, dtype=np.float32),
                np.asarray(ref_g1, dtype=np.float32),
                rtol=2e-2,
                atol=5e-3,
            )
            np.testing.assert_allclose(
                np.asarray(sm_g2, dtype=np.float32),
                np.asarray(ref_g2, dtype=np.float32),
                rtol=2e-2,
                atol=5e-3,
            )


def _observed_loss(loss, params, count, factor, reference=None, *batch):
    from benchmarks.fp8_observation import observation_transform

    def scaled(p, _, state, key, quant_key, scale, frozen, ref, *inputs):
        value = loss(p, *inputs)
        return value * scale, (value, state)

    transform = observation_transform(count, delayed=reference is not None, margin=0)
    if reference is None:
        reference = jnp.ones((count, 3))
    return jax.jit(transform(scaled))(
        params, None, None, None, None, jnp.float32(factor), None, reference, *batch
    )


def test_observed_rematerialized_scan_matches_explicit_pullbacks():
    from benchmarks.fp8_observation import site

    x = jnp.ones((2, 4), jnp.bfloat16)
    weights = jnp.stack([f * jnp.eye(4, dtype=x.dtype) for f in (0.25, 2, 0.5, 4)])

    def product(a, b):
        with site(0, scanned=True):
            return linear(a, b, policy=presets.fp8_tensorwise, backend="emulated")

    def loss(p):
        def project(a, b):
            return jax.jit(jax.checkpoint(product))(a, b), None

        def block(a, b):
            return jax.lax.scan(project, a, b)

        y, _ = jax.lax.scan(block, x, p.reshape(2, 2, 4, 4))
        return jnp.sum(y.astype(jnp.float32) ** 2)

    factor = 32
    ((_, grad), (peaks, seen, failed)) = _observed_loss(loss, weights, 4, factor)
    # Explicit VJPs keep the incoming dY observable without inspecting a graph.
    history = []
    a = x
    for w in weights:
        y, pullback = jax.vjp(product, a, w)
        history.append((a, w, pullback))
        a = y
    dy = (2 * factor) * a
    expected = []
    for h, w, pullback in reversed(history):
        expected.append(
            [np.max(np.abs(np.asarray(t, jnp.float32))) for t in (h, w, dy / factor)]
        )
        dy, dw = pullback(dy)
        np.testing.assert_array_equal(grad[len(history) - len(expected)], dw)
    np.testing.assert_allclose(peaks, expected[::-1], rtol=1e-5)
    assert bool(seen.all()) and not bool(failed.any())


def test_observed_delayed_fp8_scales_only_incoming_derivative_in_fp32():
    from benchmarks.fp8_observation import site

    def product(operands):
        with site(0):
            y = linear(*operands, policy=presets.fp8_tensorwise, backend="emulated")
        return jnp.sum(y.astype(jnp.float32)) * 0.25

    x = jnp.ones((1, 1), jnp.float16)
    w = x / 8
    # E5M2 scale is 2. At 2**16 loss scaling its effective value exceeds FP16.
    ref = jnp.array([[56, 56, 2 * 57344]], jnp.float32)
    for factor in (1, 32768, 65536):
        ((_, (dx, dw)), (peaks, seen, failed)) = _observed_loss(
            product, (x, w), 1, factor, ref
        )
        np.testing.assert_array_equal(peaks, [[1, 0.125, 0.25]])
        assert bool(seen.all()) and not bool(failed.any())
        np.testing.assert_array_equal(dx, [[factor / 32]])
        np.testing.assert_array_equal(dw, [[factor / 4]])


@pytest.mark.parametrize("backend", ["native", "emulated"])
def test_delayed_fp8_resolves_small_derivatives_and_separate_operand_scales(backend):
    from benchmarks.fp8_observation import site

    def product(operands):
        with site(0):
            y = linear(*operands, policy=presets.fp8_tensorwise, backend=backend)
        return jnp.sum(y) * 2.0**-80

    x = jnp.full((2, 16), 2.0**-50)
    w = jnp.full((16, 16), 2.0**-38)
    ref = jnp.array([[2.0**-50, 2.0**-38, 2.0**-80]], jnp.float32)
    ((_, (dx, dw)), (peaks, seen, failed)) = _observed_loss(product, (x, w), 1, 16, ref)
    np.testing.assert_array_equal(peaks, ref)
    assert bool(seen.all()) and not bool(failed.any())
    np.testing.assert_allclose(dx, 16 * 16 * 2.0**-118, rtol=2e-6)
    np.testing.assert_allclose(dw, 2 * 16 * 2.0**-130, rtol=2e-6)


def test_delayed_fp8_and_shared_current_emulate_the_same_batch_grid():
    from benchmarks.fp8_observation import observation_transform, site

    def loss(operands, visible, state, key, quant_key, scale, frozen, ref, dy):
        x, w = operands

        def project(row):
            with site(0):
                return linear(row, w, policy=presets.fp8_tensorwise, backend="emulated")

        y = jax.vmap(project)(x)
        return scale * jnp.sum(y * dy), y

    # Both X and dY underflow on the second row only when sharing the
    # grid. A half-unit history and margin 1 yield unit capacity under
    # Transformer Engine's (limit / amax) / 2**margin rule. Decode both
    # operands before multiplication to recover exact ones.
    x = jnp.stack([jnp.ones(4), jnp.full((4,), 2.0**-40)])
    operands = x, jnp.eye(4)
    reference = jnp.full((1, 3), 0.5)
    for delayed in (False, True):
        measure = jax.jit(observation_transform(1, delayed=delayed, margin=1)(loss))
        ((_, y), (dx, dw)), (peaks, seen, failed) = measure(
            operands, None, None, None, None, jnp.float32(1), None, reference, x
        )
        np.testing.assert_array_equal(peaks, 1)
        assert bool(seen.all()) and not bool(failed.any())
        for result in (y, dx):
            np.testing.assert_array_equal(result[0], 1)
            np.testing.assert_array_equal(result[1], 0)
        np.testing.assert_array_equal(dw, 1)


def test_observed_shared_site_tracks_max_across_calls_and_unseen_branches():
    from benchmarks.fp8_observation import site

    def loss(w, flag):
        def project(idx, x):
            with site(idx):
                return linear(x, w, policy=presets.fp8_tensorwise, backend="emulated")

        x = jnp.ones((2, 4))
        y = project(0, 2 * x) + project(0, x)
        z = jax.lax.cond(flag, lambda a: project(1, a), lambda a: a, x)
        return (y + z).sum()

    w = jnp.eye(4)
    for flag in (True, False):
        ((_, dw), (peaks, seen, _)) = _observed_loss(loss, w, 2, 1, None, flag)
        np.testing.assert_array_equal(peaks[0], [2, 1, 1])
        np.testing.assert_array_equal(seen[1], flag)
        np.testing.assert_array_equal(peaks[1], float(flag))
        np.testing.assert_array_equal(dw, jax.grad(loss)(w, flag))


def test_delayed_fp8_replays_device_loop_and_distinguishes_cold_and_live_zero():
    from benchmarks.fp8_observation import observed_value_and_grad, seed_amax, site

    def loss(w, x):
        with site(0):
            return linear(x, w, policy=presets.fp8_tensorwise, backend="emulated").sum()

    w, x = jnp.eye(4), jnp.ones((2, 4))
    with pytest.raises(ValueError, match="positive initial maximum"):
        seed_amax(loss, 1, w, x * 0)

    measure = observed_value_and_grad(loss, 1, margin=0)
    seed = seed_amax(loss, 1, w, x)

    def step(reference, batch):
        result, (peaks, seen, failed) = measure(w, batch, reference=reference)
        return jnp.maximum(reference, peaks), (result, peaks, seen, failed)

    levels = jnp.array([0, 0.125, 1, 2, 2, 0])
    _, ((losses, grads), peaks, seen, failed) = jax.jit(
        lambda history, xs: jax.lax.scan(step, history, xs)
    )(seed, levels[:, None, None] * x)

    # The first doubled batch clips against its previous limit. The next
    # sees the new maximum. The zero batches are present in both products.
    effective = np.array([0, 0.125, 1, 1, 2, 0])
    np.testing.assert_allclose(losses, 8 * effective, rtol=2e-6)
    expected = np.broadcast_to(2 * effective[:, None, None], grads.shape)
    np.testing.assert_allclose(grads, expected, rtol=2e-6)
    assert bool(seen.all())
    np.testing.assert_array_equal(peaks[:, 0, 0], levels)
    np.testing.assert_array_equal(peaks[:, 0, 1:], 1)
    np.testing.assert_array_equal(np.argwhere(failed), [[3, 0, 0]])


def test_observed_nonfinite_peak_cannot_seed_or_trigger_a_range_retry():
    from benchmarks.fp8_observation import observed_value_and_grad, seed_amax, site

    def loss(w, x):
        with site(0):
            return linear(x, w, policy=presets.fp8_tensorwise, backend="emulated").sum()

    # A vectorized max can discard one interior NaN on CPU.
    w, x = jnp.eye(128), jnp.ones((128, 128))
    invalid = x.at[0, 31].set(jnp.nan)
    with pytest.raises(ValueError, match="positive initial maximum"):
        seed_amax(loss, 1, w, invalid)

    measure = jax.jit(observed_value_and_grad(loss, 1, margin=0))
    reference = jnp.ones((1, 3))
    _, (peaks, seen, failed) = measure(w, invalid, reference=reference)
    assert bool(seen.all()) and not bool(failed.any())
    np.testing.assert_array_equal(jnp.isfinite(peaks), [[False, True, True]])
    _, (peaks, _, _) = measure(w, x, reference=reference)
    np.testing.assert_array_equal(peaks, reference)


def test_observed_site_declarations_cannot_shadow_or_overlap():
    from benchmarks.fp8_observation import observed_value_and_grad, site

    def product(x, w):
        with site(0, scanned=True):
            return linear(x, w, policy=presets.fp8_tensorwise, backend="emulated"), None

    def overlap(w, x):
        y, _ = jax.lax.scan(product, x, jnp.stack([w, 2 * w]))
        with site(1):
            return linear(y, w, policy=presets.fp8_tensorwise, backend="emulated").sum()

    def nested(w, x):
        with site(1):
            return product(x, w)[0].sum()

    for loss, error in ((overlap, "overlap"), (nested, "nested")):
        with pytest.raises(ValueError, match=error):
            observed_value_and_grad(loss, 2)(jnp.eye(4), jnp.ones((2, 4)))


@pytest.mark.parametrize("nested", [False, True])
def test_observed_independent_batching_reports_missing_products(nested):
    from benchmarks.fp8_observation import site

    def loss(w):
        def project(x):
            with site(0):
                return linear(
                    x,
                    w,
                    policy=presets.fp8_tensorwise,
                    backend="emulated",
                    vmap_axes="independent",
                )

        x = jnp.ones((2, 4))
        if nested:
            # One live product covers the same slot. A hidden independent
            # call must still fail before it can silently escape observation.
            with site(0):
                y = linear(x, w, policy=presets.fp8_tensorwise, backend="emulated")
            return (y + jax.jit(jax.vmap(project))(7 * x)).sum()
        return jax.vmap(project)(x).sum()

    with pytest.raises(ValueError, match="lost its primitive|Missing live forward"):
        _observed_loss(loss, jnp.eye(4), 1, 1)
