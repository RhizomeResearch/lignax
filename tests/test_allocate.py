"""Unit tests for SensitivityTable, additive scorers, allocate_lp_hull, allocate_milp, and bisect_budget."""

from __future__ import annotations

import importlib.util
import math
import sys
import time
from dataclasses import replace
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lignax import (
    DynamicQuantizer,
    Encoding,
    FakeQuantized,
    Or,
    Pattern,
    QSpec,
    ScaleLevel,
    Tensor,
    absmax,
    allocate,
    calibrate,
    explain,
    formats,
    pack_tree,
    presets,
    ptq,
    quantize,
    tree_nbytes,
)
from lignax.allocate import (
    AllocationReport,
    AllocationResult,
    CandidateScore,
    GroupSensitivity,
    SensitivityTable,
    _exact_budget_overshoots,
    _greedy_downgrade_repair,
    allocate_lp_hull,
    allocate_milp,
    bisect_budget,
    budget_from_avg_bits,
    budget_from_bytes,
    candidate_storage_bits,
    score_fisher_diagonal,
    score_hessian_trace,
    score_sse,
)


class TestSensitivityTableAndScorers:
    def test_sensitivity_table_json_fingerprints_and_merges(self) -> None:
        g_attn = GroupSensitivity(
            group_id="layer0.qkv",
            members=("l0.q", "l0.k", "l0.v"),
            candidates=(
                CandidateScore(
                    "w4", 1.2, {"storage_bits": 1024.0}, metadata={"tag": "a"}
                ),
                CandidateScore("w8", 0.3, {"storage_bits": 2048.0}),
                CandidateScore("keep_float", 0.0, {"storage_bits": 4096.0}),
            ),
            sample_count=100,
        )
        g_mlp = GroupSensitivity(
            group_id="layer0.mlp",
            members=("l0.down",),
            candidates=(
                CandidateScore("w4", 2.0, {"storage_bits": 2048.0}),
                CandidateScore("w8", 0.5, {"storage_bits": 4096.0}),
            ),
            sample_count=100,
        )
        t1 = SensitivityTable(
            groups=(g_attn,),
            metric="hessian_trace",
            metadata={"host": "shard-0"},
        )
        t2 = SensitivityTable(
            groups=(g_mlp,),
            metric="hessian_trace",
            metadata={"host": "shard-1"},
        )

        # merge_groups disjoint union + JSON round-trip + metadata-invariant fingerprint
        merged = SensitivityTable.merge_groups(t1, t2)
        assert "SensitivityTable:" in str(merged)
        rt = SensitivityTable.from_json(merged.to_json())
        assert rt == merged

        reordered = SensitivityTable(
            groups=(
                g_mlp,
                replace(g_attn, candidates=tuple(reversed(g_attn.candidates))),
            ),
            metric="hessian_trace",
            metadata={"host": "completely-different"},
        )
        assert reordered.fingerprint() == merged.fingerprint()

        # merge_samples computes sample-count-weighted damage average
        g_attn_s2 = GroupSensitivity(
            group_id="layer0.qkv",
            members=("l0.q", "l0.k", "l0.v"),
            candidates=(
                CandidateScore("w4", 2.4, {"storage_bits": 1024.0}),
                CandidateScore("w8", 0.9, {"storage_bits": 2048.0}),
                CandidateScore("keep_float", 0.0, {"storage_bits": 4096.0}),
            ),
            sample_count=300,
        )
        t1_s2 = SensitivityTable(groups=(g_attn_s2,), metric="hessian_trace")
        avg_t = SensitivityTable.merge_samples(t1, t1_s2)
        assert avg_t.groups[0].sample_count == 400
        w4_cand = next(c for c in avg_t.groups[0].candidates if c.choice_id == "w4")
        assert w4_cand.damage == pytest.approx((100 * 1.2 + 300 * 2.4) / 400.0)

        # Fail-closed validation: NaN/Infinity JSON, duplicate group_id, overlapping members, missing sample_count
        with pytest.raises(ValueError, match="Non-finite JSON constant"):
            SensitivityTable.from_json(merged.to_json().replace("1.2", "Infinity", 1))
        with pytest.raises(ValueError, match="Duplicate group_id"):
            SensitivityTable.merge_groups(t1, t1)
        with pytest.raises(ValueError, match="Overlapping member paths"):
            SensitivityTable(
                groups=(
                    g_attn,
                    GroupSensitivity(
                        group_id="conflict",
                        members=("l0.k",),
                        candidates=(
                            CandidateScore("w4", 0.1, {"storage_bits": 512.0}),
                        ),
                    ),
                ),
                metric="hessian_trace",
            )
        with pytest.raises(ValueError, match="sample_count"):
            SensitivityTable.merge_samples(
                SensitivityTable(
                    groups=(replace(g_attn, sample_count=None),), metric="hessian_trace"
                )
            )

    def test_additive_scorers_and_storage_cost_helpers(self) -> None:
        w = jax.random.normal(jax.random.key(12), (8, 16), dtype=jnp.float32)
        q_unpacked = calibrate.estimate_scales(w, presets.w4_per_channel).quantize(
            w, presets.w4_per_channel, compute_dtype="bfloat16"
        )
        q_packed = pack_tree(q_unpacked)

        spec_stoch = QSpec(
            Encoding(
                formats.get("int8_narrow"), (ScaleLevel(Tensor(), "float32", True),)
            ),
            absmax,
            rounding="stochastic",
        )
        fq_stoch = FakeQuantized(w, DynamicQuantizer(spec_stoch), "bfloat16")

        # score_sse: packed vs unpacked QArray identical, deterministic on stochastic FakeQuantized
        sse_u = float(jax.jit(score_sse)(w, q_unpacked))
        sse_p = float(score_sse(w, q_packed))
        residual = np.asarray(
            q_unpacked.dequantize(jnp.float32), dtype=np.float64
        ) - np.asarray(w)
        assert sse_u == pytest.approx(np.sum(residual**2))
        assert sse_u == pytest.approx(sse_p)
        assert float(score_sse(w, fq_stoch)) == pytest.approx(
            float(score_sse(w, quantize(w, presets.a8_per_tensor)))
        )

        # score_hessian_trace: InputStats vs explicit H, plus zero error -> 0.0
        x = jax.random.normal(jax.random.key(13), (32, 16), dtype=jnp.float32)
        istats = ptq.InputStats.observe(x)
        ht_stats = float(score_hessian_trace(w, q_unpacked, istats))
        ht_mat = float(jax.jit(score_hessian_trace)(w, q_packed, istats.hessian()))
        expected = np.sum((np.asarray(x) @ residual.T) ** 2) / len(x)
        assert ht_stats == pytest.approx(expected, rel=1e-5)
        assert ht_stats == pytest.approx(ht_mat, rel=1e-5)
        assert float(score_hessian_trace(w, w, istats)) == 0.0

        # score_fisher_diagonal: positive damage and rejects negative Fisher entries
        fisher = jnp.abs(
            jax.random.normal(jax.random.key(14), (8, 16), dtype=jnp.float32)
        )
        fd = float(jax.jit(score_fisher_diagonal)(w, q_packed, fisher))
        assert fd == pytest.approx(np.sum(np.asarray(fisher) * residual**2))
        with pytest.raises(ValueError, match="non-negative"):
            score_fisher_diagonal(w, q_unpacked, fisher.at[0, 0].set(-0.1))

        # candidate_storage_bits matches tree_nbytes * 8 for both quantized and keep_float (encoding=None)
        shapes = [((8, 16), "bfloat16"), ((4, 16), "bfloat16")]
        assert (
            candidate_storage_bits(
                [((8, 16), "bfloat16")], presets.w4_per_channel.encoding, packed=True
            )
            == tree_nbytes(q_packed, packed=True) * 8
        )
        assert candidate_storage_bits(shapes, None) == (8 * 16 + 4 * 16) * 16
        assert budget_from_avg_bits(1000, 4.5) == 4500.0
        assert budget_from_bytes(128.0) == 1024.0

    def test_diagonal_weighting_preserves_representable_extreme_products(self):
        delta = jnp.array([2.0**-80, 2.0**80])
        weights = jnp.array([2.0**100, 2.0**-100])
        for i in range(2):
            observed = jax.jit(score_fisher_diagonal)(
                jnp.zeros(()), delta[i], weights[i]
            )
            np.testing.assert_allclose(
                observed, 2.0 ** (-60 if i == 0 else 60), rtol=1e-6
            )

    def test_invalid_scorer_inputs_and_budgets(self):
        a = jnp.ones((3, 4), dtype=jnp.float32)
        b = jnp.ones((3, 5), dtype=jnp.float32)
        with pytest.raises(ValueError, match="shape mismatch"):
            score_sse(a, b)
        with pytest.raises(ValueError, match="requires 2D"):
            score_hessian_trace(jnp.ones((2, 3, 4)), jnp.ones((2, 3, 4)), jnp.eye(4))
        with pytest.raises(ValueError, match="hessian shape"):
            score_hessian_trace(a, a, jnp.eye(3))
        with pytest.raises(ValueError, match="non-finite"):
            score_hessian_trace(a, a, jnp.full((4, 4), jnp.nan))
        with pytest.raises(ValueError, match="shape mismatch"):
            score_fisher_diagonal(a, a, b)
        with pytest.raises(ValueError, match="non-finite"):
            score_fisher_diagonal(a, a, jnp.full((3, 4), jnp.nan))
        with pytest.raises(ValueError, match="non-negative"):
            score_fisher_diagonal(a, a, jnp.full((3, 4), -0.1))
        with pytest.raises(ValueError, match="packed must be a bool"):
            candidate_storage_bits([((4, 4), "float32")], None, packed=1)  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="total_params"):
            budget_from_avg_bits(-1, 4.0)
        with pytest.raises(ValueError, match="avg_bits"):
            budget_from_avg_bits(10, 0.0)
        with pytest.raises(ValueError, match="nbytes"):
            budget_from_bytes(-1.0)


class TestLPHullMILPBisectAndToQuantPlan:
    @pytest.mark.parametrize("method", ["lp_hull", "milp"])
    def test_exact_costs_across_integer_and_fractional_boundaries(self, method: str):
        if method == "milp":
            pytest.importorskip("scipy")

        def upgrades(count, base, extra, budget):
            candidates = (
                CandidateScore("low", 1.0, {"cost": base}),
                CandidateScore("high", 0.0, {"cost": base + extra}),
            )
            groups = tuple(
                GroupSensitivity(str(i), (f"w{i}",), candidates) for i in range(count)
            )
            table = SensitivityTable(groups, metric="sse", cost_units={"cost": "units"})
            if method == "milp":
                result = allocate_milp(table, budgets={"cost": budget})
            else:
                result = allocate_lp_hull(table, cost_key="cost", budget=budget)
            assert result.report.exact_budget_slack is not None
            assert result.report.exact_budget_slack["cost"] >= 0
            assert AllocationResult.from_json(result.to_json()) == result
            return list(result.choices.values()).count("high")

        # Both each individual cost and the budget can exceed binary64's precision.
        assert upgrades(1, 2**53, 1, 2**53) == 0
        assert upgrades(10, 2**50, 1, 10 * 2**50 + 3) == 3
        assert upgrades(2, 2**63, 1, 2**64 + 1) == 1
        assert upgrades(100, 0, 0.1, math.nextafter(10.0, 0.0)) == 99
        assert upgrades(100, 0, 0.1, 10.0) == 100

    def test_bisection_stops_at_adjacent_budgets_even_for_cached_plans(self):
        for low, high in ((2**53, 2**53 + 1), (0.25, math.nextafter(0.25, 1.0))):
            group = GroupSensitivity(
                "g",
                ("w",),
                (
                    CandidateScore("low", 1.0, {"storage_bits": low}),
                    CandidateScore("high", 0.0, {"storage_bits": high}),
                ),
            )
            table = SensitivityTable((group,), metric="sse")
            result = bisect_budget(
                table, lambda r: r.choices["g"] == "high", rel_tol=1e-20
            )
            assert result.report.eval_count == 2
            assert result.report.stop_reason == "budget_resolution_reached"
            assert result.report.target_budgets == {"storage_bits": high}

    def test_lp_bound_and_nonconvex_slack_fill(self) -> None:
        # 1. Non-convex interior Pareto point slack fill:
        # Group A has (0, 10), (4, 7) [above hull line y = 10 - x!], (10, 0).
        # Group B has (0, 100), (10, 0) [steepest slope -10].
        # At budget = 14: LP hull takes Group B -> (10, 0) and splits Group A 40% along (0, 10)->(10, 0),
        # leaving integer hull point (0, 10) with remaining slack = 4.
        # Pareto slack fill MUST upgrade Group A to non-convex interior point (4, 7) -> total damage = 7.0!
        g_a = GroupSensitivity(
            "g_a",
            ("a",),
            (
                CandidateScore("c0", 10.0, {"storage_bits": 0.0}),
                CandidateScore("c_mid", 7.0, {"storage_bits": 4.0}),
                CandidateScore("c_hi", 0.0, {"storage_bits": 10.0}),
            ),
        )
        g_b = GroupSensitivity(
            "g_b",
            ("b",),
            (
                CandidateScore("c0", 100.0, {"storage_bits": 0.0}),
                CandidateScore("c_hi", 0.0, {"storage_bits": 10.0}),
            ),
        )
        tbl_nc = SensitivityTable((g_a, g_b), metric="sse")
        res_nc = allocate_lp_hull(tbl_nc, budget=14.0)
        assert res_nc.choices == {"g_a": "c_mid", "g_b": "c_hi"}
        assert res_nc.report.upper_bound == pytest.approx(7.0)
        assert res_nc.report.lower_bound == pytest.approx(6.0)
        assert res_nc.report.status == "feasible"
        assert res_nc.report.achieved_budgets == {"storage_bits": 14.0}
        assert res_nc.report.exact_budget_slack == {"storage_bits": 0.0}

        # A large early upgrade must leave the later fractional damage intact.
        huge = replace(
            g_b, candidates=(replace(g_b.candidates[0], damage=1e20), g_b.candidates[1])
        )
        assert allocate_lp_hull(
            SensitivityTable((g_a, huge), metric="sse"), budget=14
        ).report.lower_bound == pytest.approx(6.0)

        # Exact LP vertex budget = 10 -> status == "optimal", gap == 0.0
        res_opt = allocate_lp_hull(tbl_nc, budget=10.0)
        assert res_opt.report.status == "optimal"
        assert res_opt.report.optimality_gap == 0.0

    def test_infeasible_allocations_do_not_produce_plans(self):
        tbl_pos = SensitivityTable(
            (
                GroupSensitivity(
                    "g1",
                    ("w1",),
                    (CandidateScore("w4", 1.0, {"storage_bits": 64.0}),),
                ),
            ),
            metric="sse",
        )
        res_inf = allocate_lp_hull(tbl_pos, budget=32.0)
        assert res_inf.report.status == "infeasible"
        assert res_inf.choices == {}
        assert res_inf.report.lower_bound is None
        assert AllocationResult.from_json(res_inf.to_json()) == res_inf
        with pytest.raises(ValueError, match="infeasible"):
            res_inf.to_quant_plan(tbl_pos, {"w4": presets.w4_per_channel})

    def test_hull_prunes_dominated_choices_and_bounds_the_gap(self):
        rng = np.random.default_rng(2026)
        groups_256: list[GroupSensitivity] = []
        for i in range(256):
            n_params = int(rng.choice([4096, 8192, 16384]))
            scale_d = float(rng.uniform(0.5, 2.5))
            # Include one dominated choice ("bad_w6") to verify pruned_dominated_count > 0
            cands = (
                CandidateScore(
                    "w3", scale_d * 4.0, {"storage_bits": float(n_params * 3)}
                ),
                CandidateScore(
                    "w4", scale_d * 1.4, {"storage_bits": float(n_params * 4)}
                ),
                CandidateScore(
                    "bad_w6", scale_d * 1.6, {"storage_bits": float(n_params * 6)}
                ),
                CandidateScore(
                    "w8", scale_d * 0.25, {"storage_bits": float(n_params * 8)}
                ),
                CandidateScore(
                    "keep_float", 0.0, {"storage_bits": float(n_params * 16)}
                ),
            )
            groups_256.append(GroupSensitivity(f"layer.{i}", (f"layers.{i}.w",), cands))
        tbl_256 = SensitivityTable(tuple(groups_256), metric="hessian_trace")
        mid_budget = 0.5 * (
            tbl_256.groups[0].candidates[0].costs["storage_bits"]
            + sum(g.candidates[1].costs["storage_bits"] for g in tbl_256.groups)
            + sum(g.candidates[3].costs["storage_bits"] for g in tbl_256.groups) * 0.5
        )
        t0 = time.perf_counter()
        res_256 = allocate_lp_hull(tbl_256, budget=mid_budget)
        dt = time.perf_counter() - t0
        assert dt < 0.5  # ~2 ms normally; allow headroom under sys.settrace coverage
        assert res_256.report.pruned_dominated_count == 256
        assert res_256.report.optimality_gap is not None
        assert res_256.report.optimality_gap < 0.005

    def test_missing_scipy_raises_actionable_import_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tbl = SensitivityTable(
            (
                GroupSensitivity(
                    "g0", ("w0",), (CandidateScore("w4", 1.0, {"storage_bits": 64.0}),)
                ),
            ),
            metric="sse",
        )
        monkeypatch.setitem(sys.modules, "scipy.optimize", None)
        with pytest.raises(ImportError, match=r"lignax\[milp\].*allocate_lp_hull"):
            allocate_milp(tbl, budgets={"storage_bits": 128.0})

    @pytest.mark.parametrize(
        ("menus", "budget"),
        [
            # Each option is (storage bits, damage). The middle choice in
            # the first group leaves room for the second group's upgrade.
            ((((0, 1e8), (1, 1), (2, 0)), ((0, 2), (1, 0))), 2),
            ((((0, 1e240), (1, 1e-120), (2, 0)), ((0, 2e-120), (1, 0))), 2),
            # Near-equal upgrades compete for the last bit.
            ((((0, 1), (1, 0)), ((0, 1 + 1e-10), (1, 0))), 1),
            # One large loss is unavoidable, either because the other group
            # has a fixed cost or because only one large upgrade fits.
            ((((0, 1e12), (2, 0)), ((1, 1), (2, 0))), 2),
            ((((0, 1e12), (2, 0)), ((0, 1e12), (2, 0)), ((0, 1), (1, 0))), 3),
        ],
    )
    def test_milp_matches_exhaustive_search_across_damage_scales(self, menus, budget):
        pytest.importorskip("scipy")
        table = SensitivityTable(
            tuple(
                GroupSensitivity(
                    str(group),
                    (str(group),),
                    tuple(
                        CandidateScore(str(i), damage, {"storage_bits": cost})
                        for i, (cost, damage) in enumerate(menu)
                    ),
                )
                for group, menu in enumerate(menus)
            ),
            metric="sse",
        )
        result = allocate_milp(table, budgets={"storage_bits": budget}, mip_rel_gap=0)
        optimum = min(
            math.fsum(damage for _, damage in choices)
            for choices in product(*menus)
            if sum(cost for cost, _ in choices) <= budget
        )
        selected = [menu[int(result.choices[str(i)])] for i, menu in enumerate(menus)]
        assert sum(cost for cost, _ in selected) <= budget
        assert math.fsum(damage for _, damage in selected) == optimum
        assert result.report.lower_bound is not None
        assert result.report.lower_bound <= optimum == result.report.upper_bound
        assert result.report.status == "optimal"

    def test_milp_unresolved_tie_has_a_conservative_bound(self, monkeypatch):
        optimize = pytest.importorskip("scipy.optimize")
        # A decimal rescaling of 0.11 by 5e-6 can round it up by one ULP.
        worse = math.nextafter(0.11, math.inf)
        groups = tuple(
            GroupSensitivity(
                name,
                (name,),
                (
                    CandidateScore("low", damage, {"storage_bits": 0}),
                    CandidateScore("high", 0.0, {"storage_bits": 1}),
                ),
            )
            for name, damage in (("a", 0.11), ("b", worse), ("c", 5.0))
        )

        def solve(*, c, **kwargs):
            # A solver is free to pick the worse of two indistinguishable
            # upgrades and report the chosen objective as the dual bound.
            return optimize.OptimizeResult(
                status=0, x=np.array([0, 1, 1, 0, 0, 1]), mip_dual_bound=c[2]
            )

        monkeypatch.setattr(optimize, "milp", solve)
        result = allocate_milp(
            SensitivityTable(groups, metric="sse"), budgets={"storage_bits": 2}
        )
        assert result.report.lower_bound == 0.11
        assert result.report.upper_bound == worse
        assert result.report.status == "feasible"

    @pytest.mark.parametrize(
        ("timeout_at", "choice", "damage", "gap"),
        [(1, "low", 1e300, None), (2, "mid", 1.0, 1e12)],
    )
    def test_milp_timeout_keeps_the_feasible_incumbent(
        self, monkeypatch, timeout_at, choice, damage, gap
    ):
        optimize = pytest.importorskip("scipy.optimize")
        group = GroupSensitivity(
            "g",
            ("w",),
            (
                CandidateScore("low", 1e300, {"storage_bits": 0}),
                CandidateScore("mid", 1.0, {"storage_bits": 1}),
                CandidateScore("high", 0.0, {"storage_bits": 2}),
            ),
        )
        times = []

        def solve(*, options, **kwargs):
            times.append(options["time_limit"])
            if len(times) < timeout_at:
                return optimize.OptimizeResult(
                    status=0, x=np.array([0, 1, 0]), mip_dual_bound=0.0
                )
            incumbent = np.array([1, 0, 0]) if timeout_at == 1 else None
            return optimize.OptimizeResult(status=1, x=incumbent, mip_dual_bound=None)

        monkeypatch.setattr(optimize, "milp", solve)
        result = allocate_milp(
            SensitivityTable((group,), metric="sse"), budgets={"storage_bits": 2}
        )
        assert len(times) == timeout_at and 0 < times[-1] <= times[0]
        assert result.choices == {"g": choice}
        assert result.report.status == "feasible_time_limit"
        assert result.report.lower_bound == 0.0 and result.report.upper_bound == damage
        assert result.report.optimality_gap == gap
        assert AllocationResult.from_json(result.to_json()) == result

    def test_allocate_milp_70b_scaling_multibudget_and_repair(self) -> None:
        pytest.importorskip("scipy")

        # 1. Synthetic 70B-scale integer bit costs (~3e11 bits) + tiny ~1e-9 Fisher damages + multi-budget
        groups_70b: list[GroupSensitivity] = []
        for i in range(64):
            base_bits = (
                4_000_000_000 + i * 10_000_000
            )  # ~4e9 bits per group -> ~2.7e11 total
            d_base = 1.0e-9 * (1.0 + 0.1 * (i % 7))
            groups_70b.append(
                GroupSensitivity(
                    f"blk.{i}",
                    (f"blk.{i}.w",),
                    (
                        CandidateScore(
                            "w4",
                            d_base * 3.0,
                            {
                                "storage_bits": float(base_bits),
                                "bops": float(base_bits * 4),
                            },
                        ),
                        CandidateScore(
                            "w8",
                            d_base * 0.4,
                            {
                                "storage_bits": float(base_bits * 2),
                                "bops": float(base_bits * 16),
                            },
                        ),
                    ),
                )
            )
        tbl_70b = SensitivityTable(
            tuple(groups_70b),
            metric="fisher_diagonal",
            cost_units={"storage_bits": "bits", "bops": "ops"},
        )
        min_b = sum(
            round(g.candidates[0].costs["storage_bits"]) for g in tbl_70b.groups
        )
        extra_one = round(
            tbl_70b.groups[0].candidates[1].costs["storage_bits"]
            - tbl_70b.groups[0].candidates[0].costs["storage_bits"]
        )
        # Tight integer budget allowing upgrades with exact integer boundary
        target_bits = float(min_b + 15 * extra_one)
        target_bops = float(
            sum(round(g.candidates[0].costs["bops"]) for g in tbl_70b.groups)
            + 10
            * round(
                tbl_70b.groups[0].candidates[1].costs["bops"]
                - tbl_70b.groups[0].candidates[0].costs["bops"]
            )
        )

        res_milp = allocate_milp(
            tbl_70b, budgets={"storage_bits": target_bits, "bops": target_bops}
        )
        assert res_milp.report.status in ("optimal", "feasible")
        assert res_milp.report.achieved_budgets is not None
        # Exact Python big-int verification (zero floating-point overshoot!)
        cand_lookup = {
            g.group_id: {c.choice_id: c for c in g.candidates} for g in tbl_70b.groups
        }
        ach_bits_int = sum(
            round(cand_lookup[gid][cid].costs["storage_bits"])
            for gid, cid in res_milp.choices.items()
        )
        ach_bops_int = sum(
            round(cand_lookup[gid][cid].costs["bops"])
            for gid, cid in res_milp.choices.items()
        )
        assert ach_bits_int <= round(target_bits)
        assert ach_bops_int <= round(target_bops)
        assert AllocationResult.from_json(res_milp.to_json()) == res_milp
        assert (
            replace(res_milp.report, elapsed_seconds=99.0).fingerprint()
            == res_milp.report.fingerprint()
        )

        # 2. Direct unit verification of _greedy_downgrade_repair
        group_cands = [list(g.candidates) for g in tbl_70b.groups[:4]]
        sub_tbl = SensitivityTable(
            tbl_70b.groups[:4],
            metric="fisher_diagonal",
            cost_units={"storage_bits": "bits", "bops": "ops"},
        )
        tight_b = sum(g.candidates[0].costs["storage_bits"] for g in sub_tbl.groups)
        repaired = _greedy_downgrade_repair(
            sub_tbl,
            group_cands,
            [1, 1, 0, 0],  # overshoots tight_b by 2 upgrades
            {"storage_bits": tight_b, "bops": 1e15},
        )
        assert repaired == [0, 0, 0, 0]

        # 3. Single-budget HAWQ-V3 MILP parity against zero-SciPy allocate_lp_hull
        res_lp_70b = allocate_lp_hull(
            tbl_70b, budget=target_bits, cost_key="storage_bits"
        )
        res_milp_1d = allocate_milp(tbl_70b, budgets={"storage_bits": target_bits})
        assert res_lp_70b.report.upper_bound is not None
        assert res_milp_1d.report.upper_bound is not None
        assert res_lp_70b.report.lower_bound is not None
        assert res_lp_70b.report.lower_bound <= res_milp_1d.report.upper_bound + 1e-18
        assert res_lp_70b.report.upper_bound == pytest.approx(
            res_milp_1d.report.upper_bound, rel=1e-3
        )

    def test_bisect_budget_caching_and_to_quant_plan_escaping(self) -> None:
        # Include literal glob metacharacters in member path + an activation group with storage_bits=0!
        groups = (
            GroupSensitivity(
                "g_qkv",
                ("layers.block[0].q_proj*", "layers.block[0].k_proj"),
                (
                    CandidateScore("w4", 4.0, {"storage_bits": 100.0}),
                    CandidateScore("w8", 1.0, {"storage_bits": 200.0}),
                    CandidateScore("keep_float", 0.0, {"storage_bits": 400.0}),
                ),
            ),
            GroupSensitivity(
                "g_head",
                ("lm_head.weight",),
                (
                    CandidateScore("w4", 8.0, {"storage_bits": 100.0}),
                    CandidateScore("keep_float", 0.0, {"storage_bits": 400.0}),
                ),
            ),
            GroupSensitivity(
                "g_act_only",
                ("act_site.0",),
                (CandidateScore("act_fp8", 0.1, {"storage_bits": 0.0}),),
            ),
        )
        tbl = SensitivityTable(groups, metric="hessian_trace")

        # bisect_budget finds smallest budget achieving upper_bound <= 1.5 with signature caching
        calls = 0

        def _eval_fn(res: AllocationResult) -> bool:
            nonlocal calls
            calls += 1
            assert res.report.upper_bound is not None
            return res.report.upper_bound <= 1.5

        res_bisect = bisect_budget(tbl, _eval_fn, max_evals=10, rel_tol=1e-2)
        assert res_bisect.report.status == "tolerance_reached"
        assert res_bisect.report.eval_count == calls
        assert any(
            entry.get("cached") is True for entry in res_bisect.report.eval_history
        )
        assert res_bisect.choices["g_head"] == "keep_float"
        assert res_bisect.choices["g_qkv"] == "w8"

        # Max budget failing eval returns infeasible
        res_fail = bisect_budget(tbl, lambda _r: False, max_evals=4)
        assert res_fail.report.status == "infeasible"
        assert res_fail.report.stop_reason == "max_budget_failed_eval"

        # to_quant_plan: filter_paths drops act_site.0 (omitting empty act_fp8 rule!),
        # emits Or for 2-member w8, Pattern + skip=True for 1-member keep_float, and matches metacharacters!
        plan = res_bisect.to_quant_plan(
            tbl,
            {
                "w4": presets.w4_per_channel,
                "w8": presets.w8_per_channel,
                "keep_float": None,
                "act_fp8": presets.a8_per_tensor,
            },
            filter_paths=lambda p: not p.startswith("act_site."),
        )
        assert len(plan.rules) == 2
        w8_rule = next(r for r in plan.rules if not r.skip)
        skip_rule = next(r for r in plan.rules if r.skip)
        assert isinstance(w8_rule.predicate, Or)
        assert isinstance(skip_rule.predicate, Pattern)

        # Verify QuantPlan matches literal 'block[0].q_proj*' and skips 'lm_head.weight'
        model = {
            "layers": {
                "block[0]": {
                    "q_proj*": jnp.ones((4, 8), dtype=jnp.float32),
                    "k_proj": jnp.ones((4, 8), dtype=jnp.float32),
                    "q_proj_other": jnp.ones(
                        (4, 8), dtype=jnp.float32
                    ),  # MUST NOT match q_proj*!
                }
            },
            "lm_head": {"weight": jnp.ones((4, 8), dtype=jnp.float32)},
        }
        rep = explain(model, plan)
        assert set(rep.matched.keys()) == {
            "layers.block[0].q_proj*",
            "layers.block[0].k_proj",
        }
        assert allocate.allocate_lp_hull is allocate_lp_hull

    def test_allocate_non_integral_budgets_merges_json_and_error_contracts(
        self,
    ) -> None:
        # 1. Non-integral fractional costs & budgets in allocate_lp_hull, allocate_milp, and bisect_budget
        g0 = GroupSensitivity(
            "g0",
            ("w0",),
            (
                CandidateScore("c4", 3.25, {"latency_ms": 0.75, "storage_bits": 100.0}),
                CandidateScore("c8", 0.5, {"latency_ms": 1.35, "storage_bits": 200.0}),
            ),
            sample_count=16,
        )
        g1 = GroupSensitivity(
            "g1",
            ("w1",),
            (
                CandidateScore("c4", 1.5, {"latency_ms": 0.50, "storage_bits": 100.0}),
                CandidateScore("c8", 0.1, {"latency_ms": 1.10, "storage_bits": 200.0}),
            ),
            sample_count=16,
        )
        tbl_flt = SensitivityTable(
            (g0, g1),
            metric="sse",
            cost_units={"latency_ms": "ms", "storage_bits": "bits"},
        )
        assert "SensitivityTable:" in str(tbl_flt)

        res_flt = allocate_lp_hull(tbl_flt, budget=1.90, cost_key="latency_ms")
        assert res_flt.choices == {"g0": "c8", "g1": "c4"}
        assert "AllocationResult(" in str(res_flt)
        assert AllocationReport.from_json(res_flt.report.to_json()) == res_flt.report

        # Early pass at min_budget in bisect_budget
        res_min = bisect_budget(
            tbl_flt, lambda _r: True, cost_key="latency_ms", max_evals=5
        )
        assert res_min.choices == {"g0": "c4", "g1": "c4"}

        # MILP with fractional costs, infeasible below min, and bisect_budget(allocator="milp", secondary_budgets=...)
        if importlib.util.find_spec("scipy") is not None:
            res_m_inf = allocate_milp(tbl_flt, budgets={"latency_ms": 0.5})
            assert res_m_inf.report.status == "infeasible"
            res_m_bi = bisect_budget(
                tbl_flt,
                lambda r: (r.report.upper_bound or 99.0) <= 2.1,
                cost_key="latency_ms",
                allocator="milp",
                secondary_budgets={"storage_bits": 350.0},
                max_evals=6,
            )
            assert res_m_bi.report.status == "tolerance_reached"

        # 3. Schema, merge_groups / merge_samples, and allocator validation errors
        with pytest.raises(ValueError, match="Duplicate choice_id"):
            GroupSensitivity(
                "g",
                ("w",),
                (
                    CandidateScore("c", 1.0, {"storage_bits": 1.0}),
                    CandidateScore("c", 2.0, {"storage_bits": 2.0}),
                ),
            )
        with pytest.raises(ValueError, match="Inconsistent cost keys"):
            GroupSensitivity(
                "g",
                ("w",),
                (
                    CandidateScore("c1", 1.0, {"storage_bits": 1.0}),
                    CandidateScore("c2", 2.0, {"bops": 2.0}),
                ),
            )
        with pytest.raises(ValueError, match="Overlapping member paths"):
            SensitivityTable(
                (
                    GroupSensitivity(
                        "g1",
                        ("shared.w",),
                        (CandidateScore("c", 1.0, {"storage_bits": 1.0}),),
                    ),
                    GroupSensitivity(
                        "g2",
                        ("shared.w",),
                        (CandidateScore("c", 1.0, {"storage_bits": 1.0}),),
                    ),
                ),
                metric="sse",
            )
        with pytest.raises(ValueError, match="at least one table"):
            SensitivityTable.merge_groups()
        with pytest.raises(ValueError, match="at least one table"):
            SensitivityTable.merge_samples()
        tbl_other_metric = SensitivityTable(
            (g0,), metric="fisher_diagonal", cost_units=tbl_flt.cost_units
        )
        with pytest.raises(ValueError, match="mismatched"):
            SensitivityTable.merge_groups(tbl_flt, tbl_other_metric)
        with pytest.raises(ValueError, match="identical group_id sets"):
            SensitivityTable.merge_samples(
                tbl_flt,
                SensitivityTable((g0,), metric="sse", cost_units=tbl_flt.cost_units),
            )
        with pytest.raises(ValueError, match="missing positive sample_count"):
            SensitivityTable.merge_samples(
                SensitivityTable(
                    (replace(g0, sample_count=None),),
                    metric="sse",
                    cost_units=tbl_flt.cost_units,
                )
            )
        with pytest.raises(ValueError, match="Unknown cost_key"):
            allocate_lp_hull(tbl_flt, budget=1.0, cost_key="missing")
        with pytest.raises(
            ValueError, match="secondary_budgets requires allocator='milp'"
        ):
            bisect_budget(
                tbl_flt,
                lambda _r: True,
                cost_key="latency_ms",
                secondary_budgets={"storage_bits": 300.0},
            )
        with pytest.raises(ValueError, match="min_budget"):
            bisect_budget(
                tbl_flt,
                lambda _r: True,
                cost_key="latency_ms",
                min_budget=10.0,
                max_budget=5.0,
            )
        with pytest.raises(ValueError, match="missing from choice_specs"):
            res_flt.to_quant_plan(tbl_flt, {"c4": presets.w4_per_channel})

        # bisect_budget secondary_budgets validation (primary cost_key collision, unknown key, bad type)
        tbl_dual = SensitivityTable(
            (
                GroupSensitivity(
                    "g0",
                    ("w",),
                    (
                        CandidateScore(
                            "c4", 10.0, {"storage_bits": 100.0, "bops": 1000.0}
                        ),
                        CandidateScore(
                            "c8", 1.0, {"storage_bits": 200.0, "bops": 2000.0}
                        ),
                    ),
                ),
            ),
            metric="sse",
            cost_units={"storage_bits": "bits", "bops": "bops"},
        )
        with pytest.raises(ValueError, match="cannot contain the primary"):
            bisect_budget(
                tbl_dual,
                lambda _r: True,
                cost_key="storage_bits",
                allocator="milp",
                secondary_budgets={"storage_bits": 150.0},
            )
        with pytest.raises(ValueError, match="Unknown secondary_budgets key"):
            bisect_budget(
                tbl_dual,
                lambda _r: True,
                cost_key="storage_bits",
                allocator="milp",
                secondary_budgets={"unknown_cost": 150.0},
            )
        with pytest.raises(TypeError, match="Mapping"):
            bisect_budget(
                tbl_dual,
                lambda _r: True,
                cost_key="storage_bits",
                allocator="milp",
                secondary_budgets=[("bops", 1500.0)],  # ty: ignore[invalid-argument-type]
            )

    def test_downgrade_repairs_only_overdrawn_budgets(self):

        grp_a = GroupSensitivity(
            "ga",
            ("wa",),
            (
                CandidateScore("c4", 5.0, {"storage_bits": 100.0, "bops": 1000.0}),
                CandidateScore("c8", 1.0, {"storage_bits": 101.0, "bops": 5000.0}),
            ),
        )
        grp_b = GroupSensitivity(
            "gb",
            ("wb",),
            (
                CandidateScore("c4", 5.0, {"storage_bits": 100.0, "bops": 1000.0}),
                CandidateScore("c8", 2.0, {"storage_bits": 200.0, "bops": 1001.0}),
            ),
        )
        tbl_rep = SensitivityTable(
            (grp_a, grp_b),
            metric="sse",
            cost_units={"storage_bits": "bits", "bops": "bops"},
        )
        # Fractional budget 200.5 on integral storage_bits must reject sum=201 > floor(200.5)=200
        overs_frac = _exact_budget_overshoots(
            tbl_rep,
            [grp_a.candidates[1], grp_b.candidates[0]],
            {"storage_bits": 200.5, "bops": 6000.0},
        )
        assert overs_frac == {"storage_bits": 0.5}
        # Only storage_bits is overshot (301 > 201), while bops=6001 <= 10000: normalized repair
        # downgrades gb (saves 100 bits for +3 damage) rather than ga (saves 1 bit, 4000 unneeded bops for +4 damage)
        repaired = _greedy_downgrade_repair(
            tbl_rep,
            [list(grp_a.candidates), list(grp_b.candidates)],
            [1, 1],
            {"storage_bits": 201.0, "bops": 10000.0},
        )
        assert repaired == [1, 0]

    def test_hull_at_model_scale(self):
        rng = np.random.default_rng(42)
        groups_3k = tuple(
            GroupSensitivity(
                f"layer_{i}",
                (f"layers.{i}.weight",),
                tuple(
                    CandidateScore(lbl, float(dist), {"storage_bits": float(cost)})
                    for lbl, dist, cost in zip(
                        ("nvfp4", "nf4", "int4", "int8"),
                        sorted(rng.uniform(0.1, 10.0, size=4), reverse=True),
                        sorted(rng.integers(1000, 10000, size=4)),
                        strict=True,
                    )
                ),
            )
            for i in range(3000)
        )
        tbl_3k = SensitivityTable(
            groups_3k, metric="sse", cost_units={"storage_bits": "bits"}
        )
        b_mid_3k = float(
            round(
                0.5
                * (
                    tbl_3k._min_costs["storage_bits"]
                    + tbl_3k._max_costs["storage_bits"]
                )
            )
        )
        res_3k = allocate_lp_hull(tbl_3k, budget=b_mid_3k)
        assert res_3k.report.status in ("optimal", "feasible")
        assert res_3k.report.achieved_budgets is not None
        assert res_3k.report.achieved_budgets["storage_bits"] <= b_mid_3k
        assert len(res_3k.choices) == 3000

    def test_hull_handles_ragged_choices_tied_slopes_and_singletons(self):
        tbl_ragged_ties = SensitivityTable(
            (
                GroupSensitivity(
                    "g_fixed",
                    ("w0",),
                    (CandidateScore("c4", 1.0, {"storage_bits": 100.0}),),
                ),
                GroupSensitivity(
                    "g_sym_b",
                    ("w1",),
                    (
                        CandidateScore("c8", 1.0, {"storage_bits": 300.0}),
                        CandidateScore("c6", 4.0, {"storage_bits": 150.0}),
                        CandidateScore("c4", 10.0, {"storage_bits": 100.0}),
                    ),
                ),
                GroupSensitivity(
                    "g_sym_a",
                    ("w2",),
                    (
                        CandidateScore("c8", 1.0, {"storage_bits": 300.0}),
                        CandidateScore("c6", 4.0, {"storage_bits": 150.0}),
                        CandidateScore("c4", 10.0, {"storage_bits": 100.0}),
                    ),
                ),
            ),
            metric="sse",
        )
        res_ties = allocate_lp_hull(tbl_ragged_ties, budget=460.0)
        assert res_ties.choices["g_sym_a"] == "c6"
        assert res_ties.choices["g_fixed"] == "c4"

        tbl_single = SensitivityTable(
            (
                GroupSensitivity(
                    "only",
                    ("w",),
                    (CandidateScore("c4", 2.0, {"storage_bits": 64.0}),),
                ),
            ),
            metric="sse",
        )
        res_single = allocate_lp_hull(tbl_single, budget=128.0)
        assert res_single.report.status == "optimal"
        assert res_single.choices == {"only": "c4"}
        below = allocate_lp_hull(tbl_single, budget=63.9)
        assert below.report.status == "infeasible"
        assert below.report.stop_reason == "budget_below_minimum"
        if importlib.util.find_spec("scipy") is not None:
            below = allocate_milp(tbl_single, budgets={"storage_bits": 63.9})
            assert below.report.status == "infeasible"
            assert below.report.stop_reason == "budget_below_minimum"

    def test_aggregate_costs_and_bisection_bounds_above_binary64_precision(self):
        big_base = float(2**46 + 1)
        groups_big = tuple(
            GroupSensitivity(
                f"gb.{i:03d}",
                (f"wb.{i:03d}",),
                (
                    CandidateScore("c4", 10.0, {"storage_bits": big_base}),
                    CandidateScore(
                        "c6",
                        6.0,
                        {"storage_bits": big_base + float(1 if i == 0 else 4)},
                    ),
                    CandidateScore("c8", 1.0, {"storage_bits": big_base + 10.0}),
                ),
            )
            for i in range(300)
        )
        tbl_big = SensitivityTable(groups_big, metric="sse")
        # Exact sum = 300 * (2**46 + 1) = 21,110,623,253,299,500 (> 2**54, exact in float64 if summed as int first).
        exact_min_i64 = 300 * (2**46 + 1)
        assert round(tbl_big._min_costs["storage_bits"]) == exact_min_i64
        res_big_exact = allocate_lp_hull(tbl_big, budget=float(exact_min_i64 + 4))
        assert res_big_exact.report.status in ("optimal", "feasible")
        assert res_big_exact.report.achieved_budgets is not None
        assert res_big_exact.choices["gb.000"] == "c6"

        # Odd >2**53 integer bounds (min = 2**53 + 1, max = 2**53 + 301) where float(M) rounds down by 1 bit
        tbl_odd_53 = SensitivityTable(
            (
                GroupSensitivity(
                    "g0",
                    ("w0",),
                    (
                        CandidateScore("c4", 10.0, {"storage_bits": float(2**52)}),
                        CandidateScore("c8", 1.0, {"storage_bits": float(2**52 + 100)}),
                    ),
                ),
                GroupSensitivity(
                    "g1",
                    ("w1",),
                    (
                        CandidateScore("c4", 10.0, {"storage_bits": float(2**52)}),
                        CandidateScore("c8", 1.0, {"storage_bits": float(2**52 + 100)}),
                    ),
                ),
                GroupSensitivity(
                    "g2",
                    ("w2",),
                    (
                        CandidateScore("c4", 10.0, {"storage_bits": 1.0}),
                        CandidateScore("c8", 1.0, {"storage_bits": 101.0}),
                    ),
                ),
            ),
            metric="sse",
        )
        res_bi_min = bisect_budget(tbl_odd_53, lambda _r: True, max_evals=12)
        assert res_bi_min.choices == {"g0": "c4", "g1": "c4", "g2": "c4"}
        res_bi_max = bisect_budget(
            tbl_odd_53,
            lambda r: all(v == "c8" for v in r.choices.values()),
            max_evals=12,
        )
        assert res_bi_max.choices == {"g0": "c8", "g1": "c8", "g2": "c8"}

        res_lp_frac_infeas = allocate_lp_hull(tbl_odd_53, budget=float(2**53))
        assert res_lp_frac_infeas.report.status == "infeasible"
        assert res_lp_frac_infeas.report.stop_reason == "budget_below_minimum"

        if importlib.util.find_spec("scipy") is not None:
            res_frac_infeas = allocate_milp(
                tbl_big,
                budgets={"storage_bits": math.nextafter(float(exact_min_i64), 0.0)},
            )
            assert res_frac_infeas.report.status == "infeasible"
            assert res_frac_infeas.report.stop_reason == "budget_below_minimum"
            res_milp_odd_min = bisect_budget(
                tbl_odd_53, lambda _r: True, allocator="milp", max_evals=12
            )
            assert res_milp_odd_min.choices == {"g0": "c4", "g1": "c4", "g2": "c4"}
