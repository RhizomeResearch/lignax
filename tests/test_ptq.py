"""Unit tests for second-order InputStats, damped reversed-Cholesky, GPTQ, soft-rounding, and quantize_plan."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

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
    FakeQuantized,
    LearnedQuantizer,
    PartitionedNodeError,
    QArray,
    QSpec,
    QuantPlan,
    Rule,
    ScaleLevel,
    Tensor,
    absmax,
    calibrate,
    compile_plan,
    extract_manifest,
    formats,
    pack_tree,
    per_channel_conv2d,
    per_channel_linear,
    presets,
    ptq,
    validate_codes_host,
)
from lignax import (
    minmax as spec_minmax,
)
from lignax.ptq import (
    CholeskyStatus,
    GPTQDiagnostics,
    GridBrackets,
    HessianFactor,
    InputStats,
    LeafPTQReport,
    PTQReport,
    asymmetric_weight_target,
    damped_cholesky,
    factor_hessian,
    fold_weight_2d,
    gptq,
    gptq_conv,
    grid_brackets,
    quantize_plan,
    soft_round,
    soft_round_init,
    unfold_qarray_nd,
)


def _reference_ist_daslab_gptq(
    w_np: np.ndarray,
    h_np: np.ndarray,
    spec: QSpec,
    *,
    percdamp: float = 0.01,
    actorder: bool = False,
    dynamic_groups: bool = False,
    block_size: int = 16,
) -> np.ndarray:
    """Standalone right-looking IST-DASLab/gptq reference returning float32 dequantized weights."""
    w = np.array(w_np, dtype=np.float64, copy=True)
    h = 0.5 * (np.array(h_np, dtype=np.float64) + np.array(h_np, dtype=np.float64).T)
    d_out, d_in = w.shape
    enc = spec.encoding
    fmt = enc.format
    gran = enc.scales[0].granularity

    # Precompute frozen scales in original column order unless dynamic_groups=True
    if not dynamic_groups:
        cal = calibrate.estimate_scales(jnp.asarray(w_np, dtype=jnp.float32), spec)
        s_full = np.broadcast_to(
            np.asarray(
                cal.scale.astype(jnp.float32)
                if not isinstance(gran, Block)
                else jnp.repeat(cal.scale.astype(jnp.float32), gran.size, axis=1)
            ),
            (d_out, d_in),
        ).copy()
        zp_full = (
            np.zeros((d_out, d_in), dtype=np.float64)
            if cal.zero_point is None
            else np.broadcast_to(
                np.asarray(
                    fmt.decode(cal.zero_point)
                    if not isinstance(gran, Block)
                    else jnp.repeat(fmt.decode(cal.zero_point), gran.size, axis=1)
                ),
                (d_out, d_in),
            ).copy()
        )
    else:
        assert isinstance(gran, Block) and gran.axis == -1
        s_full = np.ones((d_out, d_in), dtype=np.float64)
        zp_full = np.zeros((d_out, d_in), dtype=np.float64)

    dead = np.diag(h) <= 0.0
    if actorder:
        perm = np.argsort(-np.diag(h), kind="stable")
    else:
        perm = np.arange(d_in)
    inv_perm = np.argsort(perm)

    w = w[:, perm]
    h = h[np.ix_(perm, perm)]
    dead_p = dead[perm]
    s_p = s_full[:, perm]
    zp_p = zp_full[:, perm]

    active_p = ~dead_p
    h_dec = np.where(active_p[:, None] & active_p[None, :], h, 0.0) + np.diag(
        dead_p.astype(np.float64)
    )
    if np.any(active_p):
        lam = percdamp * float(np.mean(np.diag(h)[active_p]))
        h_damped = h_dec + np.diag(np.where(active_p, lam, 0.0))
    else:
        h_damped = np.eye(d_in, dtype=np.float64)

    # IST-DASLab/gptq inverse Hessian Cholesky: U = cholesky(H^{-1}, upper=True)
    h_inv = np.linalg.inv(h_damped)
    # Upper-triangular Cholesky of h_inv via reversed lower Cholesky: L_rev L_rev^T = P H^{-1} P -> U^T U = H^{-1}?
    # Wait: IST-DASLab computes Hinv = cholesky(inv(H_damped))^T (upper triangular such that Hinv @ Hinv.T = H^{-1})!
    u_ref = np.linalg.cholesky(h_inv).T

    q_deq = np.zeros_like(w)
    grp_size = gran.size if isinstance(gran, Block) else d_in

    for i1 in range(0, d_in, block_size):
        i2 = min(i1 + block_size, d_in)
        count = i2 - i1
        w1 = w[:, i1:i2].copy()
        q1 = np.zeros_like(w1)
        err1 = np.zeros_like(w1)
        hinv1 = u_ref[i1:i2, i1:i2]

        for i in range(count):
            col = i1 + i
            if dynamic_groups and (col % grp_size == 0):
                g_slice = jnp.asarray(w1[:, i : i + grp_size], dtype=jnp.float32)
                g_cal = calibrate.estimate_scales(g_slice, spec)
                s_g = np.asarray(g_cal.scale.astype(jnp.float32))
                zp_g = (
                    np.zeros_like(s_g)
                    if g_cal.zero_point is None
                    else np.asarray(fmt.decode(g_cal.zero_point))
                )
                s_p[:, col : col + grp_size] = s_g
                zp_p[:, col : col + grp_size] = zp_g

            w_col = w1[:, i]
            s_col = s_p[:, col]
            zp_col = zp_p[:, col]
            v_col = jnp.asarray(w_col / s_col, dtype=jnp.float32)
            if enc.scales[0].symmetric:
                q_scaled = np.asarray(fmt.quantize_elements(v_col, "nearest", None))
                w_hat = q_scaled * s_col
            else:
                q_int = np.clip(np.rint(w_col / s_col) + zp_col, fmt.qmin, fmt.qmax)
                w_hat = (q_int - zp_col) * s_col

            q1[:, i] = w_hat
            err_col = (w_col - w_hat) / hinv1[i, i]
            err1[:, i] = err_col
            if i + 1 < count:
                w1[:, i + 1 :] -= np.outer(err_col, hinv1[i, i + 1 :])

        q_deq[:, i1:i2] = q1
        if i2 < d_in:
            w[:, i2:] -= err1 @ u_ref[i1:i2, i2:]

    return q_deq[:, inv_perm].astype(np.float32)


@dataclass(frozen=True)
class _TernaryCustomFormat:
    """Minimal custom Format implementing required Design 01 methods; optionally with grid_brackets."""

    name: str = "ternary_test"
    bits: int = 2
    native_dtype: str = "int8"
    is_floating: bool = False
    supports_zero_point: bool = False
    qmin: float = -1.0
    qmax: float = 1.0
    outer_step_width: float = 1.0

    def quantize_elements(
        self, v: jax.Array, rounding: str, key: jax.Array | None
    ) -> jax.Array:
        del rounding, key
        return jnp.clip(jnp.rint(v), -1.0, 1.0)

    def encode(self, q_f32: jax.Array) -> jax.Array:
        return jnp.rint(q_f32).astype(jnp.int8)

    def decode(self, codes: jax.Array) -> jax.Array:
        return codes.astype(jnp.float32)

    def to_descriptor(self) -> dict[str, Any]:
        return {"kind": "custom", "name": self.name}


@dataclass(frozen=True)
class _TernaryFormatWithBrackets(_TernaryCustomFormat):
    def grid_brackets(self, v: jax.Array) -> tuple[jax.Array, jax.Array]:
        q_lo = jnp.clip(jnp.floor(v), -1.0, 1.0)
        q_hi = jnp.where(v <= -1.0, -1.0, jnp.minimum(q_lo + 1.0, 1.0))
        return q_lo, q_hi


class TestInputStatsAndCholesky:
    def test_input_stats_monoid_fp16_overflow_u64_and_masks(self) -> None:
        # 1. FP16 inputs with entries 400.0 (400^2 = 160,000 > FP16 max 65,504) do not overflow
        x1 = jnp.full((2, 3, 4), 400.0, dtype=jnp.float16)
        x2 = jnp.full((2, 2, 4), -200.0, dtype=jnp.float16)
        m1 = jnp.array([[True, True, False], [True, False, False]])  # 3 valid rows
        s1 = InputStats.observe(x1, valid_mask=m1)
        s2 = InputStats.observe(x2)  # 4 valid rows

        for node in (s1,):
            nd = jtu.tree_structure(node).node_data()
            assert nd is not None
            assert_aux_data_allowed(nd[1])

        s_merged = jax.jit(InputStats.merge)(s1, s2)
        s_host = InputStats.merge_host([s2, s1])
        assert int(s_merged.sample_count_lo) == 7
        expected_h = (3 * (400.0**2) + 4 * (200.0**2)) / 7.0
        np.testing.assert_allclose(
            np.asarray(s_merged.hessian()), np.full((4, 4), expected_h), rtol=1e-5
        )
        np.testing.assert_allclose(
            np.asarray(s_host.hessian()), np.full((4, 4), expected_h), rtol=1e-5
        )
        np.testing.assert_allclose(
            np.asarray(s_merged.mean()), np.full((4,), (3 * 400.0 - 4 * 200.0) / 7.0)
        )
        np.testing.assert_allclose(
            np.asarray(s_merged.act_abs_mean()),
            np.full((4,), (3 * 400.0 + 4 * 200.0) / 7.0),
        )

        # Strict valid_mask shape validation (rejects full elementwise mask of shape x.shape)
        with pytest.raises(ValueError, match="valid_mask.shape"):
            InputStats.observe(x1, valid_mask=jnp.ones(x1.shape, dtype=jnp.bool_))

        # Non-finite row accounting and fail-closed concrete .hessian()
        x_nan = jnp.ones((3, 4), dtype=jnp.float32).at[1, 2].set(jnp.nan)
        s_nan = InputStats.observe(x_nan)
        assert int(s_nan.sample_count_lo) == 2
        assert int(s_nan.nonfinite_count_lo) == 1
        with pytest.raises(ValueError, match="non-finite"):
            s_nan.hessian()

        # Empty batch identity
        s_empty = InputStats.observe(jnp.zeros((0, 4), dtype=jnp.float32))
        with pytest.raises(ValueError, match="zero valid samples"):
            s_empty.hessian()

        # 64-bit sample count > 2^32
        s_big = InputStats.merge(
            replace(s1, sample_count_lo=jnp.uint32(0xFFFFFFFE)),
            replace(s2, sample_count_lo=jnp.uint32(10)),
        )
        assert int(s_big.sample_count_hi) == 1 and int(s_big.sample_count_lo) == 8
        assert bool(jnp.all(jnp.isfinite(s_big.hessian())))

    def test_damped_cholesky_and_single_reversed_cholesky_factor_hessian(self) -> None:
        # 1. Rank-deficient N < d_in + dead column decoupling
        x = jax.random.normal(jax.random.key(5), (4, 12), dtype=jnp.float32)
        x = x.at[:, 3].set(0.0).at[:, 9].set(0.0)  # 2 dead columns!
        stats = InputStats.observe(x)
        h = stats.hessian()

        l_mat, status = jax.jit(damped_cholesky)(h, percdamp=0.01)
        assert isinstance(status, CholeskyStatus)
        assert bool(status.converged)
        assert int(status.dead_columns) == 2
        assert not bool(status.nonfinite_input)
        assert l_mat.shape == (12, 12)

        # Verify single reversed-Cholesky mathematical identity: U @ U^T == P (H_damped)^{-1} P^T
        for act in (False, True):
            hf = factor_hessian(stats, percdamp=0.02, actorder=act)
            assert isinstance(hf, HessianFactor)
            assert bool(hf.status.converged)
            assert int(hf.status.dead_columns) == 2

            u_np = np.asarray(hf.u_inv, dtype=np.float64)
            # Upper triangular check
            np.testing.assert_allclose(np.tril(u_np, k=-1), 0.0, atol=1e-7)

            p_np = np.asarray(hf.perm)
            inv_p_np = np.asarray(hf.inv_perm)
            np.testing.assert_array_equal(p_np[inv_p_np], np.arange(12))

            h_p = np.asarray(h, dtype=np.float64)[np.ix_(p_np, p_np)]
            dead_p = np.diag(h_p) <= 0.0
            act_p = ~dead_p
            h_dec = np.where(act_p[:, None] & act_p[None, :], h_p, 0.0) + np.diag(
                dead_p.astype(np.float64)
            )
            lam = float(hf.status.effective_damping)
            h_damped = h_dec + np.diag(np.where(act_p, lam, 0.0))
            # In IST-DASLab / Design 02, U^T U = H_damped^{-1} (unique upper-triangular inverse Cholesky factor):
            np.testing.assert_allclose(
                u_np.T @ u_np, np.linalg.inv(h_damped), rtol=1e-4, atol=1e-4
            )

        # Zero sort ops in lowered HLO when actorder=False
        hlo_no_act = (
            jax.jit(lambda m: factor_hessian(m, actorder=False)).lower(h).as_text()
        )
        assert "sort(" not in hlo_no_act

        # Adaptive damping heals indefinite matrix (tiny negative eigenvalue)
        h_indef = jnp.eye(6, dtype=jnp.float32).at[0, 1].set(1.05).at[1, 0].set(1.05)
        _, st_healed = damped_cholesky(h_indef, percdamp=0.01, adaptive_damping=True)
        assert bool(st_healed.converged)
        assert int(st_healed.damp_retries) >= 1

        _, st_no_adapt = damped_cholesky(h_indef, percdamp=0.01, adaptive_damping=False)
        assert not bool(st_no_adapt.converged)

        # All-dead Hessian converges trivially with dead_columns == d_in
        _, st_dead = damped_cholesky(jnp.zeros((4, 4), dtype=jnp.float32))
        assert bool(st_dead.converged) and int(st_dead.dead_columns) == 4

        # Non-finite Hessian short-circuits cleanly on device
        _, st_nf = damped_cholesky(jnp.eye(4, dtype=jnp.float32).at[0, 0].set(jnp.nan))
        assert not bool(st_nf.converged) and bool(st_nf.nonfinite_input)

        # Invalid percdamp / perm rejections
        with pytest.raises(ValueError, match="percdamp"):
            damped_cholesky(h, percdamp=0.0)
        with pytest.raises(ValueError, match="bijection"):
            factor_hessian(h, perm=jnp.zeros((12,), dtype=jnp.int32))


class TestGPTQAndConvAndSharding:
    def test_gptq_ist_daslab_parity_all_encodings_and_hlo_no_sort(self) -> None:
        rng = jax.random.key(77)
        x = jax.random.normal(rng, (128, 32), dtype=jnp.float32) @ jax.random.normal(
            jax.random.key(78), (32, 32), dtype=jnp.float32
        )
        x = x.at[:, 5].set(
            0.0
        )  # include a dead input column to verify non-zeroing RTN degradation!
        w = jax.random.normal(jax.random.key(79), (16, 32), dtype=jnp.float32)
        stats = InputStats.observe(x)
        h_np = np.asarray(stats.hessian())
        w_np = np.asarray(w)

        spec_blk_sym = QSpec(
            Encoding(
                formats.get("int4_narrow"),
                (ScaleLevel(Block(-1, 8), "float32", True),),
            ),
            absmax,
        )
        spec_blk_asym = QSpec(
            Encoding(
                formats.get("uint4"),
                (ScaleLevel(Block(-1, 8), "float32", False),),
            ),
            spec_minmax,
        )

        # 1. Exact 1-to-1 IST-DASLab numerical parity across frozen & dynamic_groups modes
        for sp, act, dyn in (
            (presets.w4_per_channel, False, False),
            (presets.w4_per_channel, True, False),
            (spec_blk_sym, False, False),
            (spec_blk_sym, True, False),
            (spec_blk_sym, False, True),
            (spec_blk_asym, False, False),
            (spec_blk_asym, False, True),
        ):
            res = gptq(
                w,
                stats,
                sp,
                percdamp=0.01,
                actorder=act,
                dynamic_groups=dyn,
                block_size=16,
                return_info=True,
            )
            assert isinstance(res, tuple)
            qa, diag = res
            assert isinstance(qa, QArray) and isinstance(diag, GPTQDiagnostics)
            validate_codes_host(np.asarray(qa.values), sp.encoding.format)
            assert bool(diag.cholesky_converged)
            assert int(diag.dead_columns) == 1
            assert not bool(diag.fell_back_to_rtn)
            assert int(diag.nonfinite_output_count) == 0
            # GPTQ lowers damped Hessian reconstruction loss below RTN
            assert float(diag.hessian_loss_after) < float(diag.rtn_hessian_loss)

            ref_deq = _reference_ist_daslab_gptq(
                w_np,
                h_np,
                sp,
                percdamp=0.01,
                actorder=act,
                dynamic_groups=dyn,
                block_size=16,
            )
            np.testing.assert_allclose(
                np.asarray(qa.dequantize(jnp.float32)), ref_deq, atol=1e-4, rtol=1e-4
            )
            # Dead column 5 was NOT zeroed!
            assert float(jnp.max(jnp.abs(qa.dequantize(jnp.float32)[:, 5]))) > 0.0

        # 2. NF4, MXFP4 (including all-zero row -> E8M0 code 0x00), NVFP4 1D, and NVFP4 2D (Block2D)
        w_64 = jax.random.normal(jax.random.key(80), (16, 64), dtype=jnp.float32)
        w_64_zero_row = w_64.at[0, :].set(0.0)
        x_64 = jax.random.normal(jax.random.key(81), (256, 64), dtype=jnp.float32)
        hf_64 = factor_hessian(InputStats.observe(x_64), actorder=False)
        hf_64_act = factor_hessian(InputStats.observe(x_64), actorder=True)

        for sp_64, hf_use in (
            (presets.nf4, hf_64),
            (presets.nf4, hf_64_act),
            (presets.mxfp4, hf_64),
            (presets.mxfp4, hf_64_act),
            (presets.nvfp4, hf_64),
            (presets.nvfp4_2d, hf_64),
            (presets.nvfp4_2d, hf_64_act),
        ):
            qa_64, d_64 = gptq(
                w_64_zero_row, hf_use, sp_64, block_size=32, return_info=True
            )
            validate_codes_host(np.asarray(qa_64.values), sp_64.encoding.format)
            assert int(d_64.nonfinite_output_count) == 0
            assert bool(jnp.all(jnp.isfinite(qa_64.dequantize(jnp.float32))))
            assert float(d_64.hessian_loss_after) <= float(d_64.rtn_hessian_loss) + 1e-4

        # 3. Verify lowered HLO of actorder=False NF4 and INT4 GPTQ emits ZERO sort ops
        for sp_hlo in (presets.nf4, presets.w4_per_channel):
            hlo_txt = (
                jax.jit(lambda mw, mhf, s=sp_hlo: gptq(mw, mhf, s, block_size=32))
                .lower(w_64, hf_64)
                .as_text()
            )
            assert "sort(" not in hlo_txt

        # 4. Pre-encode nonfinite_output_count catches NaN in W before Format.encode turns NaN -> 0
        w_bad = w.at[2, 7].set(jnp.nan)
        _, diag_bad = gptq(w_bad, stats, presets.w4_per_channel, return_info=True)
        assert int(diag_bad.nonfinite_output_count) >= 1

        # All-dead fallback sets fell_back_to_rtn=True
        _, diag_all_dead = gptq(
            w,
            jnp.zeros((32, 32), dtype=jnp.float32),
            presets.w4_per_channel,
            return_info=True,
        )
        assert bool(diag_all_dead.fell_back_to_rtn)

        # Rejections: kwarg conflicts and invalid dynamic_groups
        hf_32 = factor_hessian(stats)
        with pytest.raises(ValueError, match="pre-factored HessianFactor"):
            gptq(w, hf_32, presets.w4_per_channel, percdamp=0.05)
        with pytest.raises(ValueError, match="dynamic_groups=True cannot be combined"):
            gptq(
                w,
                stats,
                spec_blk_sym,
                dynamic_groups=True,
                actorder=True,
                block_size=16,
            )
        with pytest.raises(ValueError, match="divisible by Block.size"):
            gptq(w, stats, spec_blk_sym, dynamic_groups=True, block_size=4)

    def test_gptq_conv_folding_equivalence_and_rejections(self) -> None:
        w_conv = jax.random.normal(jax.random.key(90), (8, 4, 3, 3), dtype=jnp.float32)
        x_patches = jax.random.normal(jax.random.key(91), (64, 36), dtype=jnp.float32)
        stats_conv = InputStats.observe(x_patches)

        spec_conv = QSpec(
            Encoding(
                formats.get("int4_narrow"),
                (ScaleLevel(per_channel_conv2d(), "float32", True),),
            ),
            absmax,
        )
        q_conv, diag_conv = gptq_conv(
            w_conv, stats_conv, spec_conv, out_axis=0, block_size=12, return_info=True
        )
        assert q_conv.logical_shape == (8, 4, 3, 3)
        assert q_conv.scale.shape == (8, 1, 1, 1)
        assert float(diag_conv.hessian_loss_after) < float(diag_conv.rtn_hessian_loss)

        # Equivalence to direct 2D im2col-folded gptq
        w_2d, orig_sh, enc_2d = fold_weight_2d(w_conv, spec_conv.encoding, out_axis=0)
        q_2d = gptq(w_2d, stats_conv, QSpec(enc_2d, absmax), block_size=12)
        assert isinstance(q_2d, QArray)
        np.testing.assert_allclose(
            np.asarray(q_conv.dequantize(jnp.float32)),
            np.asarray(q_2d.dequantize(jnp.float32)).reshape(orig_sh),
        )

        # Packed unfold_qarray_nd preserves packed=True; explicit N-D scale folding works
        q_packed_nd = unfold_qarray_nd(
            pack_tree(q_2d), orig_sh, spec_conv.encoding, out_axis=0
        )
        assert q_packed_nd.packed
        np.testing.assert_allclose(
            np.asarray(q_packed_nd.dequantize(jnp.float32)),
            np.asarray(q_conv.dequantize(jnp.float32)),
        )

        cal_conv = calibrate.estimate_scales(w_conv, spec_conv)
        q_conv_ext = gptq_conv(
            w_conv, stats_conv, spec_conv, scale=cal_conv.scale * 0.95, block_size=12
        )
        assert isinstance(q_conv_ext, QArray) and q_conv_ext.scale.shape == (8, 1, 1, 1)

        # HWIO (out_axis=-1)
        w_hwio = jnp.moveaxis(w_conv, 0, -1)
        spec_hwio = QSpec(
            Encoding(
                formats.get("int4_narrow"),
                (ScaleLevel(Channel((-4, -3, -2)), "float32", True),),
            ),
            absmax,
        )
        q_hwio = gptq_conv(w_hwio, stats_conv, spec_hwio, out_axis=-1, block_size=12)
        assert isinstance(q_hwio, QArray) and q_hwio.logical_shape == (4, 3, 3, 8)

        # Rejections: Block2D and non-divisible / non-trailing Block
        with pytest.raises(ValueError, match="Block2D"):
            fold_weight_2d(
                jnp.ones((16, 16, 2, 2), dtype=jnp.float32), presets.nvfp4_2d.encoding
            )
        with pytest.raises(ValueError, match="Block"):
            fold_weight_2d(w_conv, presets.nvfp4.encoding)

    @pytest.mark.skipif(
        jax.device_count() < 4,
        reason="Requires 4 CPU devices for GSPMD TP sharding test",
    )
    def test_gspmd_tp_and_2d_fsdp_tp_sharding_parity(self) -> None:
        from jax.sharding import Mesh, NamedSharding
        from jax.sharding import PartitionSpec as P

        devices = np.array(jax.devices()[:4])
        mesh_1d = Mesh(devices, ("tp",))
        mesh_2d = Mesh(devices.reshape(2, 2), ("fsdp", "tp"))

        w = jax.random.normal(jax.random.key(101), (16, 64), dtype=jnp.bfloat16)
        x = jax.random.normal(jax.random.key(102), (128, 64), dtype=jnp.float32)
        hf = factor_hessian(InputStats.observe(x), actorder=True)

        for sp in (presets.w4_per_channel, presets.nvfp4):
            q_ref = gptq(w, hf, sp, block_size=32)
            assert isinstance(q_ref, QArray)
            deq_ref = np.asarray(q_ref.dequantize(jnp.float32))

            # Row-sharded P("tp", None), Column-sharded P(None, "tp"), and 2D P("fsdp", "tp")
            for sharding, expected_val_spec, expected_gs_spec in (
                (NamedSharding(mesh_1d, P("tp", None)), P("tp", None), P(None, None)),
                (NamedSharding(mesh_1d, P(None, "tp")), P(None, "tp"), P(None, None)),
                (
                    NamedSharding(mesh_2d, P("fsdp", "tp")),
                    P("fsdp", "tp"),
                    P(None, None),
                ),
            ):
                w_sh = jax.device_put(w, sharding)
                q_sh = gptq(w_sh, hf, sp, block_size=32)
                assert isinstance(q_sh, QArray)
                assert q_sh.compute_dtype == "bfloat16"
                assert isinstance(q_sh.values.sharding, NamedSharding)
                assert q_sh.values.sharding.spec == expected_val_spec
                if q_sh.global_scale is not None:
                    assert isinstance(q_sh.global_scale.sharding, NamedSharding)
                    assert q_sh.global_scale.sharding.spec == expected_gs_spec
                np.testing.assert_allclose(
                    np.asarray(q_sh.dequantize(jnp.float32)), deq_ref, atol=1e-5
                )

        # Indivisible d_out=6 (tp=4) and indivisible Block(-1, 32) group count (96 // 32 = 3, tp=4)
        tp_col_sharding = NamedSharding(mesh_1d, P(None, "tp"))
        w_indiv_out = jax.random.normal(
            jax.random.key(103), (6, 64), dtype=jnp.bfloat16
        )
        q_indiv_ref = gptq(w_indiv_out, hf, presets.w4_per_channel, block_size=32)
        q_indiv_sh = gptq(
            jax.device_put(w_indiv_out, tp_col_sharding),
            hf,
            presets.w4_per_channel,
            block_size=32,
        )
        assert q_indiv_sh.values.sharding.spec == P(None, "tp")
        np.testing.assert_allclose(
            np.asarray(q_indiv_sh.dequantize(jnp.float32)),
            np.asarray(q_indiv_ref.dequantize(jnp.float32)),
            atol=1e-5,
        )

        w_indiv_grp = jax.random.normal(
            jax.random.key(104), (16, 96), dtype=jnp.bfloat16
        )
        hf_96 = factor_hessian(
            InputStats.observe(
                jax.random.normal(jax.random.key(105), (128, 96), dtype=jnp.float32)
            )
        )
        blk32_spec = QSpec(
            Encoding(
                formats.get("int4_narrow"),
                (ScaleLevel(Block(-1, 32), "float32", True),),
            ),
            absmax,
        )
        q_grp_ref = gptq(w_indiv_grp, hf_96, blk32_spec, block_size=32)
        q_grp_sh = gptq(
            jax.device_put(w_indiv_grp, tp_col_sharding),
            hf_96,
            blk32_spec,
            block_size=32,
        )
        assert q_grp_sh.values.sharding.spec == P(None, "tp")
        assert q_grp_sh.scale.sharding.spec == P(None, None)
        np.testing.assert_allclose(
            np.asarray(q_grp_sh.dequantize(jnp.float32)),
            np.asarray(q_grp_ref.dequantize(jnp.float32)),
            atol=1e-5,
        )


class TestSoftRoundingGPTAQAndQuantizePlan:
    def test_grid_brackets_soft_round_zero_nan_vjp_and_custom_format(self) -> None:
        # Include exact grid points, interior points, and negative/positive saturated outliers!
        x = jnp.array(
            [[-100.0, -3.5, -1.0, 0.0, 0.25, 1.0, 3.5, 100.0]] * 4,
            dtype=jnp.float32,
        )
        x_32 = jnp.tile(x, (1, 4))  # (4, 32) divisible by 32 for mxfp4 / nvfp4

        for sp in (
            presets.w4_per_channel,
            QSpec(
                Encoding(
                    formats.get("uint4"),
                    (ScaleLevel(per_channel_linear(), "float32", False),),
                ),
                spec_minmax,
            ),
            presets.make_nf4(block_size=16),
            presets.mxfp4,
            presets.nvfp4,
        ):
            # Also verify default scale=None auto-estimation works
            b_auto = grid_brackets(x_32, sp)
            assert isinstance(b_auto, GridBrackets)

            # Use clipped scale (calibrated on [-5, 5]) so -100.0 and +100.0 are true saturated outliers!
            cal_clip = calibrate.estimate_scales(jnp.clip(x_32, -5.0, 5.0), sp)
            b = grid_brackets(
                x_32,
                sp,
                scale=cal_clip.scale,
                zero_point=cal_clip.zero_point,
                global_scale=cal_clip.global_scale,
            )
            assert isinstance(b, GridBrackets)
            # Saturated low/high outliers collapse to x_lo == x_hi (no inward rounding!)
            assert float(b.x_lo[0, 0]) == float(b.x_hi[0, 0])
            assert float(b.x_lo[0, 7]) == float(b.x_hi[0, 7])
            assert bool(jnp.all(b.x_lo <= b.x_hi))

            # Format.encode works uniformly on q_lo and q_hi
            codes_lo = sp.encoding.format.encode(b.q_lo)
            codes_hi = sp.encoding.format.encode(b.q_hi)
            assert codes_lo.shape == x_32.shape and codes_hi.shape == x_32.shape

            # soft_round(soft_round_init(x, b), b) reconstructs clamped x within bracket intervals
            v0 = soft_round_init(x_32, b)
            x_rec = soft_round(v0, b)
            x_clamped = jnp.clip(x_32, b.x_lo, b.x_hi)
            np.testing.assert_allclose(
                np.asarray(x_rec), np.asarray(x_clamped), atol=1e-4, rtol=1e-4
            )

            # Zero-NaN VJP gradients through both soft_round and soft_round_init at x_hi == x_lo!
            grad_v = jax.grad(lambda v, br=b: jnp.sum(soft_round(v, br) ** 2))(v0)
            grad_x = jax.grad(
                lambda x_in, br=b: jnp.sum(soft_round(soft_round_init(x_in, br), br))
            )(x_32)
            assert bool(jnp.all(jnp.isfinite(grad_v)))
            assert bool(jnp.all(jnp.isfinite(grad_x)))

        # Custom Format hook: TypeError without grid_brackets, works when grid_brackets(v) is defined
        enc_no_hook = Encoding(
            _TernaryCustomFormat(),
            (ScaleLevel(Tensor(), "float32", True),),  # ty: ignore[invalid-argument-type]
        )
        with pytest.raises(TypeError, match="grid_brackets"):
            grid_brackets(x, enc_no_hook)

        enc_hook = Encoding(
            _TernaryFormatWithBrackets(),
            (ScaleLevel(Tensor(), "float32", True),),  # ty: ignore[invalid-argument-type]
        )
        b_custom = grid_brackets(x, enc_hook, scale=jnp.ones((1, 1), dtype=jnp.float32))
        assert float(b_custom.q_lo[0, 0]) == -1.0 and float(b_custom.q_hi[0, 0]) == -1.0

    def test_asymmetric_weight_target_gptaq_drift_compensation(self) -> None:
        # Simulate correlated upstream activation quantization & scaling drift: X_tilde = 0.8 * X + noise
        k1, k2, k3 = jax.random.split(jax.random.key(303), 3)
        x_fp = jax.random.normal(k1, (256, 32), dtype=jnp.float32)
        drift = jax.random.normal(k2, (256, 32), dtype=jnp.float32) * 0.1
        x_tilde = 0.8 * x_fp + drift
        # Make column 4 dead in x_tilde
        x_fp = x_fp.at[:, 4].set(0.0)
        x_tilde = x_tilde.at[:, 4].set(0.0)

        w = jax.random.normal(k3, (16, 32), dtype=jnp.float32)
        n = float(x_fp.shape[0])
        h_tilde = (x_tilde.T @ x_tilde) / n
        # Cross-covariance G = X_tilde^T (X - X_tilde) / N (Design 02 / ICML 2025 GPTAQ)
        g_cov = (x_tilde.T @ (x_fp - x_tilde)) / n

        for act in (False, True):
            hf_tilde = factor_hessian(h_tilde, percdamp=0.01, actorder=act)
            w_star = asymmetric_weight_target(w, g_cov, hf_tilde, alpha=1.0)
            # Dead column 4 receives zero shift
            np.testing.assert_array_equal(np.asarray(w_star[:, 4]), np.asarray(w[:, 4]))

            # Continuous asymmetric error ||X_tilde W_*^T - X W^T||_F^2 < ||X_tilde W^T - X W^T||_F^2
            err_unshifted = float(jnp.mean((x_tilde @ w.T - x_fp @ w.T) ** 2))
            err_shifted = float(jnp.mean((x_tilde @ w_star.T - x_fp @ w.T) ** 2))
            assert err_shifted < err_unshifted * 0.5

            # GPTQ on W_* reduces asymmetric quantized layer error vs symmetric GPTQ on W!
            q_sym = gptq(w, hf_tilde, presets.w4_per_channel)
            q_asym = gptq(w_star, hf_tilde, presets.w4_per_channel)
            assert isinstance(q_sym, QArray) and isinstance(q_asym, QArray)
            qerr_sym = float(
                jnp.mean((x_tilde @ q_sym.dequantize(jnp.float32).T - x_fp @ w.T) ** 2)
            )
            qerr_asym = float(
                jnp.mean((x_tilde @ q_asym.dequantize(jnp.float32).T - x_fp @ w.T) ** 2)
            )
            assert qerr_asym < qerr_sym

        # Unconverged HessianFactor returns W unchanged
        hf_unconv = factor_hessian(jnp.eye(32, dtype=jnp.float32).at[0, 0].set(jnp.nan))
        w_noop = asymmetric_weight_target(w, g_cov, hf_unconv)
        np.testing.assert_allclose(np.asarray(w_noop), np.asarray(w))

    def test_quantize_plan_group_factoring_reports_and_json(self) -> None:
        rng = jax.random.key(404)
        model = {
            "attn": {
                "q_proj": jax.random.normal(
                    jax.random.fold_in(rng, 0), (16, 32), dtype=jnp.bfloat16
                ),
                "k_proj": jax.random.normal(
                    jax.random.fold_in(rng, 1), (8, 32), dtype=jnp.bfloat16
                ),
                "v_proj": jax.random.normal(
                    jax.random.fold_in(rng, 2), (8, 32), dtype=jnp.bfloat16
                ),
            },
            "mlp": {
                "down_proj": jax.random.normal(
                    jax.random.fold_in(rng, 3), (16, 24), dtype=jnp.bfloat16
                ),
            },
            "norm": jnp.ones((32,), dtype=jnp.bfloat16),
        }
        plan = QuantPlan(
            [
                Rule(pattern="attn.*", spec=presets.w4_per_channel),
                Rule(pattern="mlp.*", spec=presets.w8_per_channel),
            ]
        )

        x_attn = jax.random.normal(jax.random.key(405), (64, 32), dtype=jnp.float32)
        x_mlp = jax.random.normal(jax.random.key(406), (64, 24), dtype=jnp.float32)
        stats_store = {
            "attn_in": InputStats.observe(x_attn),
            "mlp.down_proj": InputStats.observe(x_mlp),
        }
        provider_calls: list[str] = []

        def _lazy_provider(key: str) -> InputStats | None:
            provider_calls.append(key)
            return stats_store.get(key)

        stats_groups = {
            "attn.q_proj": "attn_in",
            "attn.k_proj": "attn_in",
            "attn.v_proj": "attn_in",
        }
        seen_leaves: list[str] = []
        q_model, report = quantize_plan(
            model,
            plan,
            _lazy_provider,
            stats_groups=stats_groups,
            method="gptq",
            actorder=True,
            block_size=16,
            on_leaf=lambda p, _lr: seen_leaves.append(p),
        )
        # Shared group 'attn_in' was fetched & factored ONCE for all 3 q/k/v projections!
        assert provider_calls == ["attn_in", "mlp.down_proj"]
        assert len(seen_leaves) == 4
        assert isinstance(q_model["attn"]["q_proj"], QArray)
        assert q_model["attn"]["q_proj"].compute_dtype == "bfloat16"
        assert not isinstance(q_model["norm"], QArray)

        # Manifest fingerprint matches compile_plan(..., compute_dtype="bfloat16") and extract_manifest!
        expected_fp = compile_plan(model, plan, compute_dtype="bfloat16").fingerprint()
        assert extract_manifest(q_model).fingerprint() == expected_fp
        assert report.manifest_fingerprint == expected_fp

        # PTQReport & LeafPTQReport JSON round-trips, str summary, and version-independent fingerprint
        assert "PTQReport:" in str(report)
        assert "LeafPTQReport(" in str(report.leaves[0])
        rep_json = report.to_json()
        rep_rt = PTQReport.from_json(rep_json)
        assert rep_rt == report
        assert (
            replace(rep_rt, lignax_version="9.9.9").fingerprint()
            == report.fingerprint()
        )
        with pytest.raises(ValueError, match="Non-finite JSON constant"):
            LeafPTQReport.from_json(
                report.leaves[0]
                .to_json()
                .replace(str(report.leaves[0].dead_columns), "NaN", 1)
            )

        # PlanManifest input + method="rtn" and method="mse"
        manifest = compile_plan(model, plan, compute_dtype="bfloat16")
        q_rtn, rep_rtn = quantize_plan(model, manifest, method="rtn")
        assert isinstance(q_rtn["mlp"]["down_proj"], QArray)
        assert rep_rtn.manifest_fingerprint == expected_fp
        assert rep_rtn.leaves[0].rtn_hessian_loss is None
        assert PTQReport.from_json(rep_rtn.to_json()) == rep_rtn

        q_mse, rep_mse = quantize_plan(model, plan, method="mse", num_candidates=16)
        assert isinstance(q_mse["mlp"]["down_proj"], QArray)
        assert rep_mse.method == "mse"

        # on_missing_stats="rtn" falls back cleanly with null Hessian fields
        _, rep_fb = quantize_plan(
            model,
            plan,
            {"mlp.down_proj": stats_store["mlp.down_proj"]},
            stats_groups=stats_groups,
            method="gptq",
            on_missing_stats="rtn",
        )
        assert rep_fb.leaves[0].fell_back_to_rtn is True
        assert rep_fb.leaves[0].rtn_hessian_loss is None

        # Pre-existing FakeQuantized leaf sets manifest_fingerprint=None
        model_with_fq = {
            **model,
            "extra_fq": FakeQuantized(
                jnp.ones((4, 4), dtype=jnp.float32),
                LearnedQuantizer.init(
                    presets.w4_per_channel, jnp.ones((4, 4), dtype=jnp.float32)
                ),
                "float32",
            ),
        }
        _, rep_fq = quantize_plan(model_with_fq, plan, method="rtn")
        assert rep_fq.manifest_fingerprint is None

        # Conv model via conv_out_axis=0
        conv_model = {
            "conv": jax.random.normal(
                jax.random.key(407), (8, 4, 3, 3), dtype=jnp.float32
            )
        }
        conv_plan = QuantPlan(
            [
                Rule(
                    pattern="conv",
                    spec=QSpec(
                        Encoding(
                            formats.get("int8_narrow"),
                            (ScaleLevel(per_channel_conv2d(), "float32", True),),
                        ),
                        absmax,
                    ),
                )
            ]
        )
        q_conv_m, _ = quantize_plan(
            conv_model,
            conv_plan,
            {
                "conv": InputStats.observe(
                    jax.random.normal(jax.random.key(408), (32, 36))
                )
            },
            method="gptq",
            conv_out_axis=0,
        )
        assert q_conv_m["conv"].logical_shape == (8, 4, 3, 3)

        # Fail-closed errors: missing stats, unused stats, conv without conv_out_axis
        with pytest.raises(ValueError, match="Missing stats keys"):
            quantize_plan(
                model,
                plan,
                {"mlp.down_proj": stats_store["mlp.down_proj"]},
                stats_groups=stats_groups,
                method="gptq",
            )
        with pytest.raises(ValueError, match="Unused/stale stats keys"):
            quantize_plan(
                model,
                plan,
                {**stats_store, "stale.layer": stats_store["mlp.down_proj"]},
                stats_groups=stats_groups,
                method="gptq",
            )
        with pytest.raises(ValueError, match="conv_out_axis"):
            quantize_plan(conv_model, conv_plan, {"conv": jnp.eye(36)}, method="gptq")
        assert ptq.quantize_plan is quantize_plan

    def test_ptq_edge_cases_repr_external_scales_and_error_contracts(self) -> None:
        key = jax.random.key(555)
        w = jax.random.normal(key, (6, 16), dtype=jnp.float32)
        x = jax.random.normal(jax.random.key(556), (24, 16), dtype=jnp.float32)
        st = InputStats.observe(x)

        # 1. PyTree roundtrips + __repr__ + __str__ + adaptive_damping=False
        l_mat, c_stat = damped_cholesky(st.hessian(), adaptive_damping=False)
        assert l_mat.shape == (16, 16) and bool(c_stat.converged)
        hf = factor_hessian(
            st,
            adaptive_damping=False,
            perm=jnp.arange(15, -1, -1, dtype=jnp.int32),
        )
        q_res, g_diag = gptq(w, hf, presets.nvfp4.encoding, return_info=True)
        assert isinstance(q_res, QArray)
        gb_nv = grid_brackets(
            w,
            presets.nvfp4,
            scale=q_res.scale,
            global_scale=q_res.global_scale,
        )
        enc_u4 = Encoding(
            formats.get("uint4"), (ScaleLevel(per_channel_linear(), "float32", False),)
        )
        cal_u4 = calibrate.estimate_scales(w, enc_u4)
        q_u4 = gptq(
            w,
            hf,
            enc_u4,
            scale=cal_u4.scale,
            zero_point=cal_u4.zero_point,
        )
        assert isinstance(q_u4, QArray)
        gb_u4 = grid_brackets(
            w, enc_u4, scale=cal_u4.scale, zero_point=cal_u4.zero_point
        )
        for node in (st, c_stat, hf, g_diag, gb_nv, gb_u4):
            assert isinstance(repr(node), str)
            leaves, td = jtu.tree_flatten(node)
            rebuilt = jtu.tree_unflatten(td, leaves)
            assert type(rebuilt) is type(node)

        # Tensor() scalar external scale/zero_point in gptq & gptq_conv + packed unfold_qarray_nd
        enc_t_u8 = Encoding(
            formats.get("uint8"), (ScaleLevel(Tensor(), "float32", False),)
        )
        q_t = gptq(
            w,
            st,
            enc_t_u8,
            scale=jnp.float32(0.1),
            zero_point=jnp.uint8(128),
        )
        assert isinstance(q_t, QArray)

        w_conv = jax.random.normal(jax.random.key(557), (4, 2, 2, 2), dtype=jnp.float32)
        h_conv = jnp.eye(8, dtype=jnp.float32)
        enc_conv_u4 = Encoding(
            formats.get("uint4"),
            (ScaleLevel(per_channel_conv2d(), "float32", False),),
        )
        cal_conv = calibrate.estimate_scales(w_conv, enc_conv_u4)
        q_conv, d_conv = gptq_conv(
            w_conv,
            h_conv,
            enc_conv_u4,
            scale=cal_conv.scale,
            zero_point=cal_conv.zero_point,
            return_info=True,
        )
        assert q_conv.logical_shape == (4, 2, 2, 2) and bool(d_conv.cholesky_converged)
        w_2d, orig_sh, enc_2d = fold_weight_2d(w_conv, enc_conv_u4)
        q_2d_packed = gptq(w_2d, h_conv, enc_2d).pack()
        q_unfolded_packed = unfold_qarray_nd(q_2d_packed, orig_sh, enc_conv_u4)
        assert q_unfolded_packed.packed and q_unfolded_packed.logical_shape == (
            4,
            2,
            2,
            2,
        )

        # 2. quantize_plan: pre-factored HessianFactor, on_leaf callback, PTQReport/LeafPTQReport str & fingerprint
        seen_leaves: list[str] = []
        mini_model = {"lin": w}
        mini_plan = QuantPlan([Rule(pattern="lin", spec=presets.w4_per_channel)])
        _, rep_hf = quantize_plan(
            mini_model,
            mini_plan,
            lambda _k: hf,
            method="gptq",
            on_leaf=lambda p, lr: seen_leaves.append(f"{p}:{lr.method}"),
        )
        assert seen_leaves == ["lin:gptq"]
        assert "PTQReport:" in str(rep_hf)
        assert "LeafPTQReport(" in str(rep_hf.leaves[0])
        assert (
            replace(rep_hf, lignax_version="9.9.9").fingerprint()
            == rep_hf.fingerprint()
        )

        # 3. Comprehensive validation errors across ptq APIs
        with pytest.raises(ValueError, match="d_in > 0"):
            InputStats.observe(jnp.zeros((2, 0), dtype=jnp.float32))
        with pytest.raises(TypeError, match="boolean dtype"):
            InputStats.observe(x, valid_mask=jnp.ones((24,), dtype=jnp.int32))
        with pytest.raises(ValueError, match=r"valid_mask\.shape"):
            InputStats.observe(x, valid_mask=jnp.ones((24, 1), dtype=jnp.bool_))
        with pytest.raises(TypeError, match="InputStats instances"):
            InputStats.merge(st, "bad")  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="mismatched shapes"):
            InputStats.merge(st, InputStats.observe(jnp.ones((2, 4))))
        with pytest.raises(ValueError, match="at least one InputStats"):
            InputStats.merge_host([])
        with pytest.raises(TypeError, match="Expected InputStats"):
            InputStats.merge_host(["bad"])  # ty: ignore[list-item]
        with pytest.raises(ValueError, match="mismatched shapes"):
            InputStats.merge_host([st, InputStats.observe(jnp.ones((2, 4)))])
        with pytest.raises(ValueError, match="square 2D"):
            damped_cholesky(jnp.ones((3, 4), dtype=jnp.float32))
        with pytest.raises(ValueError, match="percdamp"):
            damped_cholesky(jnp.eye(4), percdamp=-0.1)
        with pytest.raises(ValueError, match="adaptive_damping"):
            damped_cholesky(jnp.eye(4), adaptive_damping=1)  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="max_damp_retries"):
            damped_cholesky(jnp.eye(4), max_damp_retries=-1)
        with pytest.raises(ValueError, match="cannot both be specified"):
            factor_hessian(
                jnp.eye(4), actorder=True, perm=jnp.arange(4, dtype=jnp.int32)
            )
        with pytest.raises(ValueError, match="bijection"):
            factor_hessian(jnp.eye(4), perm=jnp.array([0, 1, 1, 2], dtype=jnp.int32))
        with pytest.raises(ValueError, match="2D"):
            gptq(jnp.ones((4,), dtype=jnp.float32), jnp.eye(4), presets.w4_per_channel)
        with pytest.raises(ValueError, match="block_size"):
            gptq(w, st, presets.w4_per_channel, block_size=0)
        with pytest.raises(ValueError, match="stochastic"):
            gptq(
                w,
                st,
                QSpec(presets.w4_per_channel.encoding, absmax, rounding="stochastic"),
            )
        with pytest.raises(ValueError, match="pre-factored HessianFactor"):
            gptq(w, hf, presets.w4_per_channel, percdamp=0.05)
        blk8_enc = Encoding(
            formats.get("int4"), (ScaleLevel(Block(-1, 8), "float32", True),)
        )
        with pytest.raises(ValueError, match="dynamic_groups=True cannot be combined"):
            gptq(w, hf, blk8_enc, dynamic_groups=True)
        with pytest.raises(ValueError, match="single-level Block"):
            gptq(w, st, presets.nvfp4, dynamic_groups=True)
        with pytest.raises(ValueError, match="divisible by Block.size"):
            gptq(w, st, blk8_enc, block_size=12, dynamic_groups=True)
        with pytest.raises(ValueError, match="require scale to also be provided"):
            gptq(w, st, presets.nvfp4, global_scale=jnp.float32(1.0))
        with pytest.raises(ValueError, match="Block2D"):
            fold_weight_2d(
                jnp.ones((16, 16, 1, 1), dtype=jnp.float32), presets.nvfp4_2d.encoding
            )
        with pytest.raises(ValueError, match="require scale to also be provided"):
            grid_brackets(w, presets.nvfp4, global_scale=jnp.float32(1.0))
        with pytest.raises(ValueError, match="gamma < 0.0 and zeta > 1.0"):
            soft_round(w, gb_nv, gamma=0.1, zeta=1.1)
        with pytest.raises(ValueError, match="eps must satisfy"):
            soft_round_init(w, gb_nv, eps=0.6)
        with pytest.raises(ValueError, match="alpha must satisfy"):
            asymmetric_weight_target(w, jnp.zeros((16, 16)), hf, alpha=1.5)
        with pytest.raises(ValueError, match="stats_groups contains non-quantized"):
            quantize_plan(
                mini_model,
                mini_plan,
                {"g": st},
                stats_groups={"unknown.path": "g"},
            )
        with pytest.raises(ValueError, match="Unused stats keys"):
            quantize_plan(mini_model, mini_plan, {"lin": st}, method="rtn")
        with pytest.raises(ValueError, match="Unexpected solver_kwargs"):
            quantize_plan(mini_model, mini_plan, method="rtn", bad_kw=1)
        with pytest.raises(ValueError, match="Unexpected solver_kwargs"):
            quantize_plan(mini_model, mini_plan, {"lin": st}, method="gptq", bad_kw=1)

        # @jax.jit factor_hessian(actorder=False) + gptq(dynamic_groups=True) parity
        @jax.jit
        def _jit_dyn_gptq(w_in: jax.Array, h_in: jax.Array) -> QArray:
            hf_jit = factor_hessian(h_in, actorder=False)
            out = gptq(w_in, hf_jit, blk8_enc, block_size=8, dynamic_groups=True)
            assert isinstance(out, QArray)
            return out

        q_dyn_jit = _jit_dyn_gptq(w, st.hessian())
        q_dyn_eager = gptq(
            w,
            factor_hessian(st.hessian(), actorder=False),
            blk8_enc,
            block_size=8,
            dynamic_groups=True,
        )
        assert isinstance(q_dyn_eager, QArray)
        np.testing.assert_array_equal(
            np.asarray(q_dyn_jit.values), np.asarray(q_dyn_eager.values)
        )

        # Multi-arg exception inside quantize_plan preserves original exception type + note
        @dataclass(frozen=True)
        class _RaisingEstimator:
            def estimate(
                self, x_f32: jax.Array, encoding: Encoding, eps: float
            ) -> tuple[jax.Array, None, None]:
                del x_f32, encoding, eps
                raise PartitionedNodeError("quantize_plan", "FakeQuantized", ("scale",))

        bad_plan = QuantPlan(
            [
                Rule(
                    pattern="lin",
                    spec=QSpec(presets.w4_per_channel.encoding, _RaisingEstimator()),
                )
            ]
        )
        with pytest.raises(PartitionedNodeError) as exc_info:
            quantize_plan(mini_model, bad_plan, {"lin": st}, method="gptq")
        assert any(
            "GPTQ failed at leaf 'lin'" in note
            for note in getattr(exc_info.value, "__notes__", [])
        )
        with pytest.raises(PartitionedNodeError) as exc_rtn:
            quantize_plan(mini_model, bad_plan, method="rtn")
        assert any(
            "PTQ failed at leaf 'lin'" in note
            for note in getattr(exc_rtn.value, "__notes__", [])
        )
        with pytest.raises(ValueError, match="PTQ failed at leaf 'lin'"):
            quantize_plan(mini_model, mini_plan, method="mse", num_candidates=1)

        # @jax.jit asymmetric_weight_target parity (actorder=False and actorder=True) + inconsistent is_permuted guard
        g_cov = jax.random.normal(jax.random.key(912), (16, 16), dtype=jnp.float32)
        for act_flag in (False, True):
            hf_a = factor_hessian(st.hessian(), actorder=act_flag)
            ref_shift = asymmetric_weight_target(w, g_cov, hf_a, alpha=0.5)
            jit_shift = jax.jit(
                lambda w_i, g_i, hf_i: asymmetric_weight_target(
                    w_i, g_i, hf_i, alpha=0.5
                )
            )(w, g_cov, hf_a)
            np.testing.assert_allclose(
                np.asarray(jit_shift), np.asarray(ref_shift), atol=1e-6
            )

        hf_true = factor_hessian(st.hessian(), actorder=True)
        hf_contradict = HessianFactor(
            u_inv=hf_true.u_inv,
            perm=hf_true.perm,
            inv_perm=hf_true.inv_perm,
            dead_mask=hf_true.dead_mask,
            status=hf_true.status,
            is_permuted=False,
        )
        with pytest.raises(ValueError, match="disagrees with concrete perm"):
            gptq(w, hf_contradict, presets.w4_per_channel, block_size=8)
        with pytest.raises(ValueError, match="disagrees with concrete perm"):
            asymmetric_weight_target(w, g_cov, hf_contradict)
        hf_bad_type = HessianFactor(
            u_inv=hf_true.u_inv,
            perm=hf_true.perm,
            inv_perm=hf_true.inv_perm,
            dead_mask=hf_true.dead_mask,
            status=hf_true.status,
            is_permuted="bad",  # ty: ignore[invalid-argument-type]
        )
        with pytest.raises(ValueError, match="is_permuted must be a bool or None"):
            gptq(w, hf_bad_type, presets.w4_per_channel, block_size=8)

        # Manual HessianFactor structural guards: non-bijective perm, wrong inv_perm, wrong dead_mask shape, None child
        hf_nonbij = HessianFactor(
            u_inv=hf_true.u_inv,
            perm=jnp.zeros((16,), dtype=jnp.int32),
            inv_perm=jnp.zeros((16,), dtype=jnp.int32),
            dead_mask=hf_true.dead_mask,
            status=hf_true.status,
        )
        with pytest.raises(ValueError, match="bijection"):
            gptq(w, hf_nonbij, presets.w4_per_channel, block_size=8)
        hf_bad_inv = HessianFactor(
            u_inv=hf_true.u_inv,
            perm=jnp.arange(15, -1, -1, dtype=jnp.int32),
            inv_perm=jnp.arange(16, dtype=jnp.int32),
            dead_mask=hf_true.dead_mask,
            status=hf_true.status,
            is_permuted=True,
        )
        with pytest.raises(ValueError, match="exact inverse"):
            gptq(w, hf_bad_inv, presets.w4_per_channel, block_size=8)
        hf_bad_dead = HessianFactor(
            u_inv=hf_true.u_inv,
            perm=hf_true.perm,
            inv_perm=hf_true.inv_perm,
            dead_mask=jnp.array([True]),
            status=hf_true.status,
            is_permuted=True,
        )
        with pytest.raises(ValueError, match="dead_mask"):
            asymmetric_weight_target(w, g_cov, hf_bad_dead)
        hf_none = HessianFactor(
            u_inv=None,
            perm=hf_true.perm,
            inv_perm=hf_true.inv_perm,
            dead_mask=hf_true.dead_mask,
            status=hf_true.status,
        )
        with pytest.raises(ValueError, match="must not be None"):
            gptq(w, hf_none, presets.w4_per_channel, block_size=8)

        # Malformed InputStats and GridBrackets structural guards
        bad_st = InputStats(
            xxt=jnp.ones((4, 5), dtype=jnp.float32),
            x_sum=jnp.ones((4,), dtype=jnp.float32),
            act_abs_sum=jnp.ones((4,), dtype=jnp.float32),
            sample_count_lo=jnp.uint32(4),
            sample_count_hi=jnp.uint32(0),
            nonfinite_count_lo=jnp.uint32(0),
            nonfinite_count_hi=jnp.uint32(0),
        )
        with pytest.raises(ValueError, match="square 2D"):
            bad_st.hessian()
        with pytest.raises(ValueError, match="square 2D"):
            InputStats.merge_host([bad_st])

        gb_bad_hi = replace(gb_nv, x_hi=jnp.ones((1, 16), dtype=jnp.float32))
        with pytest.raises(ValueError, match="x_lo shape"):
            soft_round(w, gb_bad_hi)
        with pytest.raises(ValueError, match="x_lo shape"):
            soft_round_init(w, gb_bad_hi)

        # Multi-row-block Block2D (32, 64) gptq (s_rows=2 -> row_repeat=16) + trailing-Block gptq_conv
        w_32_64 = jax.random.normal(jax.random.key(913), (32, 64), dtype=jnp.float32)
        hf_64 = factor_hessian(
            InputStats.observe(
                jax.random.normal(jax.random.key(914), (64, 64), dtype=jnp.float32)
            )
        )
        q_b2d = gptq(w_32_64, hf_64, presets.nvfp4_2d, block_size=32)
        assert isinstance(q_b2d, QArray) and q_b2d.scale.shape == (2, 4)

        w_conv_blk = jax.random.normal(
            jax.random.key(915), (4, 2, 8), dtype=jnp.float32
        )
        spec_conv_blk = QSpec(
            Encoding(formats.get("int4"), (ScaleLevel(Block(-1, 4), "float32", True),)),
            absmax,
        )
        q_conv_blk = gptq_conv(
            w_conv_blk, jnp.eye(16, dtype=jnp.float32), spec_conv_blk, out_axis=0
        )
        assert isinstance(q_conv_blk, QArray) and q_conv_blk.scale.shape == (4, 2, 2)

        # quantize_plan fail-closed guards on non-finite Hessian input and non-finite weight output
        with pytest.raises(ValueError, match="Non-finite Hessian"):
            quantize_plan(
                mini_model,
                mini_plan,
                {"lin": jnp.full((16, 16), jnp.nan, dtype=jnp.float32)},
                method="gptq",
            )
        with pytest.raises(ValueError, match="Non-finite values detected during GPTQ"):
            quantize_plan(
                {"lin": w.at[0, 0].set(jnp.nan)},
                mini_plan,
                {"lin": st},
                method="gptq",
            )
