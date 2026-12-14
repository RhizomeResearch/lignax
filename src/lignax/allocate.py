"""Key-agnostic mixed-precision sensitivity tables, additive scorers, and LP-hull / MILP allocators."""

from __future__ import annotations

import hashlib
import math
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

import jax
import jax.core
import jax.numpy as jnp
import numpy as np

from lignax import hygiene, ptq
from lignax.paths import escape_glob_path
from lignax.plan import (
    _MAX_MANIFEST_ENTRIES,
    _MAX_PLAN_RULES,
    Or,
    Pattern,
    QuantPlan,
    Rule,
    _require_nonempty_str,
)
from lignax.ptq import _strict_json_dumps, _strict_json_loads
from lignax.qarray import QArray
from lignax.quantizer import FakeQuantized
from lignax.rounding import _check_real_floating
from lignax.spec import (
    Encoding,
    QSpec,
    _require_exact_keys,
    normalize_float_dtype_name,
    storage_bits,
)

if TYPE_CHECKING:
    from jax import Array
    from jax.typing import DTypeLike

AllocationStatus = Literal[
    "optimal",
    "feasible",
    "feasible_time_limit",
    "infeasible",
    "tolerance_reached",
]

_VALID_ALLOC_STATUSES: frozenset[str] = frozenset(
    {
        "optimal",
        "feasible",
        "feasible_time_limit",
        "infeasible",
        "tolerance_reached",
    }
)
_UNSET: Any = object()


def _require_nonneg_finite_float(val: Any, name: str) -> float:
    if (
        isinstance(val, bool)
        or not isinstance(val, (int, float))
        or not math.isfinite(val)
        or float(val) < 0.0
    ):
        msg = f"{name} must be a non-negative finite float, got {val!r}"
        raise ValueError(msg)
    return float(val)


def _require_finite_float(val: Any, name: str) -> float:
    if (
        isinstance(val, bool)
        or not isinstance(val, (int, float))
        or not math.isfinite(val)
    ):
        msg = f"{name} must be a finite float, got {val!r}"
        raise ValueError(msg)
    return float(val)


def _require_positive_finite_float(val: Any, name: str) -> float:
    f = _require_finite_float(val, name)
    if f <= 0.0:
        msg = f"{name} must be a positive finite float, got {val!r}"
        raise ValueError(msg)
    return f


def _f64_at_least_int(val: int) -> float:
    """Return the smallest IEEE-754 ``float64`` whose exact integer value is ``>= val``."""
    f = float(val)
    return math.nextafter(f, math.inf) if round(f) < val else f


def _validate_metadata_dict(meta: Any, label: str) -> dict[str, Any]:
    if not isinstance(meta, dict):
        msg = f"{label} must be a dict, got {type(meta).__name__}"
        raise ValueError(msg)
    for k in meta:
        if type(k) is not str:
            msg = f"{label} keys must be str, got {type(k).__name__}"
            raise ValueError(msg)
    try:
        _strict_json_dumps(meta)
    except (TypeError, ValueError) as exc:
        msg = f"{label} must contain strictly JSON-serializable finite values: {exc}"
        raise ValueError(msg) from exc
    return dict(meta)


# ---------------------------------------------------------------------------
# SensitivityTable Schema (schema_version=1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateScore:
    """Single candidate quantization choice score and multi-metric cost dictionary."""

    choice_id: str
    damage: float
    costs: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_nonempty_str(self.choice_id, "CandidateScore.choice_id")
        object.__setattr__(
            self,
            "damage",
            _require_nonneg_finite_float(self.damage, "CandidateScore.damage"),
        )
        if not isinstance(self.costs, dict) or not self.costs:
            msg = "CandidateScore.costs must be a non-empty dict[str, float]"
            raise ValueError(msg)
        clean_costs: dict[str, float] = {}
        for k, v in self.costs.items():
            _require_nonempty_str(k, "CandidateScore.costs key")
            clean_costs[k] = _require_nonneg_finite_float(
                v, f"CandidateScore.costs[{k!r}]"
            )
        object.__setattr__(self, "costs", clean_costs)
        object.__setattr__(
            self,
            "metadata",
            _validate_metadata_dict(self.metadata, "CandidateScore.metadata"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "choice_id": self.choice_id,
            "damage": self.damage,
            "costs": dict(sorted(self.costs.items())),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CandidateScore:
        _require_exact_keys(
            d, {"choice_id", "damage", "costs", "metadata"}, "CandidateScore"
        )
        return cls(
            choice_id=d["choice_id"],
            damage=d["damage"],
            costs=d["costs"],
            metadata=d["metadata"],
        )


@dataclass(frozen=True)
class GroupSensitivity:
    """Decision group binding one or more canonical member paths to candidate choices."""

    group_id: str
    members: tuple[str, ...]
    candidates: tuple[CandidateScore, ...]
    sample_count: int | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str(self.group_id, "GroupSensitivity.group_id")
        if (
            not isinstance(self.members, Sequence)
            or isinstance(self.members, (str, bytes))
            or len(self.members) == 0
        ):
            msg = "GroupSensitivity.members must be a non-empty sequence of strings"
            raise ValueError(msg)
        members_t = tuple(
            _require_nonempty_str(m, "GroupSensitivity.members entry")
            for m in self.members
        )
        if len(set(members_t)) != len(members_t):
            msg = f"Duplicate member paths in group {self.group_id!r}: {members_t}"
            raise ValueError(msg)
        object.__setattr__(self, "members", members_t)

        if (
            not isinstance(self.candidates, Sequence)
            or isinstance(self.candidates, (str, bytes))
            or len(self.candidates) == 0
        ):
            msg = "GroupSensitivity.candidates must be a non-empty sequence of CandidateScore"
            raise ValueError(msg)
        cands_t = tuple(self.candidates)
        seen_choices: set[str] = set()
        ref_cost_keys: set[str] | None = None
        for c in cands_t:
            if not isinstance(c, CandidateScore):
                msg = f"Expected CandidateScore in group {self.group_id!r}, got {type(c).__name__}"
                raise ValueError(msg)
            if c.choice_id in seen_choices:
                msg = f"Duplicate choice_id {c.choice_id!r} in group {self.group_id!r}"
                raise ValueError(msg)
            seen_choices.add(c.choice_id)
            ck = set(c.costs.keys())
            if ref_cost_keys is None:
                ref_cost_keys = ck
            elif ck != ref_cost_keys:
                msg = (
                    f"Inconsistent cost keys in group {self.group_id!r}: "
                    f"expected {sorted(ref_cost_keys)}, got {sorted(ck)}"
                )
                raise ValueError(msg)
        object.__setattr__(self, "candidates", cands_t)

        if self.sample_count is not None and (
            type(self.sample_count) is not int or self.sample_count <= 0
        ):
            msg = f"GroupSensitivity.sample_count must be a positive int or None, got {self.sample_count!r}"
            raise ValueError(msg)

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "members": list(self.members),
            "candidates": [c.to_dict() for c in self.candidates],
            "sample_count": self.sample_count,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GroupSensitivity:
        _require_exact_keys(
            d,
            {"group_id", "members", "candidates", "sample_count"},
            "GroupSensitivity",
        )
        raw_members = d["members"]
        raw_cands = d["candidates"]
        if not isinstance(raw_members, list) or not isinstance(raw_cands, list):
            msg = "GroupSensitivity.members and candidates must be lists"
            raise ValueError(msg)
        return cls(
            group_id=d["group_id"],
            members=tuple(raw_members),
            candidates=tuple(CandidateScore.from_dict(c) for c in raw_cands),
            sample_count=d["sample_count"],
        )


@dataclass(frozen=True)
class SensitivityTable:
    """Versioned JSON-serializable key-agnostic sensitivity table (``schema_version=1``)."""

    groups: tuple[GroupSensitivity, ...]
    metric: str
    cost_units: dict[str, str] = field(default_factory=lambda: {"storage_bits": "bits"})
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: int = 1
    _min_costs: dict[str, float] = field(
        init=False, repr=False, compare=False, hash=False
    )
    _max_costs: dict[str, float] = field(
        init=False, repr=False, compare=False, hash=False
    )
    _min_int_costs: dict[str, int] = field(
        init=False, repr=False, compare=False, hash=False
    )
    _max_int_costs: dict[str, int] = field(
        init=False, repr=False, compare=False, hash=False
    )
    _integral_cost_keys: frozenset[str] = field(
        init=False, repr=False, compare=False, hash=False
    )
    _safe_int64_cost_keys: frozenset[str] = field(
        init=False, repr=False, compare=False, hash=False
    )
    _group_ids: tuple[str, ...] = field(
        init=False, repr=False, compare=False, hash=False
    )
    _member_counts: np.ndarray = field(
        init=False, repr=False, compare=False, hash=False
    )
    _unique_choice_ids: tuple[str, ...] = field(
        init=False, repr=False, compare=False, hash=False
    )
    _cand_lens: np.ndarray = field(init=False, repr=False, compare=False, hash=False)
    _flat_damage: np.ndarray = field(init=False, repr=False, compare=False, hash=False)
    _flat_choice_codes: np.ndarray = field(
        init=False, repr=False, compare=False, hash=False
    )
    _flat_costs: dict[str, np.ndarray] = field(
        init=False, repr=False, compare=False, hash=False
    )
    _hull_cache: dict[str, Any] = field(
        init=False, repr=False, compare=False, hash=False, default_factory=dict
    )

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            msg = f"Unsupported SensitivityTable schema_version {self.schema_version!r}"
            raise ValueError(msg)
        _require_nonempty_str(self.metric, "SensitivityTable.metric")
        if not isinstance(self.cost_units, dict) or not self.cost_units:
            msg = "SensitivityTable.cost_units must be a non-empty dict[str, str]"
            raise ValueError(msg)
        clean_units: dict[str, str] = {}
        for k, u in self.cost_units.items():
            _require_nonempty_str(k, "SensitivityTable.cost_units key")
            if type(u) is not str:
                msg = f"SensitivityTable.cost_units[{k!r}] must be a str, got {type(u).__name__}"
                raise ValueError(msg)
            clean_units[k] = u
        object.__setattr__(self, "cost_units", clean_units)
        cost_keys = tuple(clean_units.keys())
        expected_cost_keys = set(cost_keys)

        if (
            not isinstance(self.groups, Sequence)
            or isinstance(self.groups, (str, bytes))
            or len(self.groups) == 0
        ):
            msg = "SensitivityTable.groups must be a non-empty sequence of GroupSensitivity"
            raise ValueError(msg)
        groups_t = tuple(self.groups)
        seen_group_ids: set[str] = set()
        seen_members: set[str] = set()
        total_entries = 0
        min_lists: dict[str, list[float]] = {k: [] for k in cost_keys}
        max_lists: dict[str, list[float]] = {k: [] for k in cost_keys}
        is_int_key = {k: True for k in cost_keys}
        group_ids: list[str] = []
        member_counts: list[int] = []
        cand_lens: list[int] = []
        cid_to_code: dict[str, int] = {}
        unique_cids: list[str] = []
        flat_damage: list[float] = []
        flat_codes: list[int] = []
        flat_cost_lists: dict[str, list[float]] = {k: [] for k in cost_keys}

        for g in groups_t:
            if not isinstance(g, GroupSensitivity):
                msg = f"Expected GroupSensitivity, got {type(g).__name__}"
                raise ValueError(msg)
            cands = g.candidates
            n_m = len(g.members)
            n_c = len(cands)
            total_entries += n_c + n_m
            if total_entries > _MAX_MANIFEST_ENTRIES:
                msg = (
                    f"SensitivityTable exceeds maximum allowed candidate+member entries "
                    f"({_MAX_MANIFEST_ENTRIES})"
                )
                raise ValueError(msg)
            if g.group_id in seen_group_ids:
                msg = f"Duplicate group_id {g.group_id!r} in SensitivityTable"
                raise ValueError(msg)
            seen_group_ids.add(g.group_id)
            overlap = seen_members.intersection(g.members)
            if overlap:
                msg = f"Overlapping member paths across groups in SensitivityTable: {sorted(overlap)}"
                raise ValueError(msg)
            seen_members.update(g.members)
            c0 = cands[0]
            c0_costs = c0.costs
            if set(c0_costs.keys()) != expected_cost_keys:
                msg = (
                    f"Group {g.group_id!r} cost keys {sorted(c0_costs.keys())} do not match "
                    f"SensitivityTable.cost_units keys {sorted(expected_cost_keys)}"
                )
                raise ValueError(msg)
            group_ids.append(g.group_id)
            member_counts.append(n_m)
            cand_lens.append(n_c)
            for c in cands:
                cid = c.choice_id
                code = cid_to_code.get(cid)
                if code is None:
                    code = len(unique_cids)
                    cid_to_code[cid] = code
                    unique_cids.append(cid)
                flat_codes.append(code)
                flat_damage.append(c.damage)
            for k in cost_keys:
                col_list = flat_cost_lists[k]
                v0 = c0_costs[k]
                col_list.append(v0)
                lo_k = v0
                hi_k = v0
                if is_int_key[k] and not v0.is_integer():
                    is_int_key[k] = False
                for c in cands[1:]:
                    vk = c.costs[k]
                    col_list.append(vk)
                    if vk < lo_k:
                        lo_k = vk
                    elif vk > hi_k:
                        hi_k = vk
                    if is_int_key[k] and not vk.is_integer():
                        is_int_key[k] = False
                min_lists[k].append(lo_k)
                max_lists[k].append(hi_k)

        min_int_costs = {
            k: sum(round(v) for v in min_lists[k]) for k, ok in is_int_key.items() if ok
        }
        max_int_costs = {
            k: sum(round(v) for v in max_lists[k]) for k, ok in is_int_key.items() if ok
        }
        min_costs = {
            k: (
                float(min_int_costs[k])
                if is_int_key[k]
                else float(math.fsum(min_lists[k]))
            )
            for k in cost_keys
        }
        max_costs = {
            k: (
                float(max_int_costs[k])
                if is_int_key[k]
                else float(math.fsum(max_lists[k]))
            )
            for k in cost_keys
        }
        safe_i64_limit = 4_000_000_000_000_000_000

        object.__setattr__(self, "groups", groups_t)
        object.__setattr__(self, "_min_costs", min_costs)
        object.__setattr__(self, "_max_costs", max_costs)
        object.__setattr__(self, "_min_int_costs", min_int_costs)
        object.__setattr__(self, "_max_int_costs", max_int_costs)
        object.__setattr__(
            self,
            "_integral_cost_keys",
            frozenset(k for k, ok in is_int_key.items() if ok),
        )
        object.__setattr__(
            self,
            "_safe_int64_cost_keys",
            frozenset(
                k
                for k, ok in is_int_key.items()
                if ok
                and max(abs(min_int_costs[k]), abs(max_int_costs[k])) <= safe_i64_limit
            ),
        )
        object.__setattr__(self, "_group_ids", tuple(group_ids))
        object.__setattr__(
            self, "_member_counts", np.asarray(member_counts, dtype=np.int64)
        )
        object.__setattr__(self, "_unique_choice_ids", tuple(unique_cids))
        object.__setattr__(self, "_cand_lens", np.asarray(cand_lens, dtype=np.int32))
        object.__setattr__(
            self, "_flat_damage", np.asarray(flat_damage, dtype=np.float64)
        )
        object.__setattr__(
            self, "_flat_choice_codes", np.asarray(flat_codes, dtype=np.int32)
        )
        object.__setattr__(
            self,
            "_flat_costs",
            {
                k: np.asarray(vals, dtype=np.float64)
                for k, vals in flat_cost_lists.items()
            },
        )
        object.__setattr__(
            self,
            "metadata",
            _validate_metadata_dict(self.metadata, "SensitivityTable.metadata"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "metric": self.metric,
            "cost_units": dict(sorted(self.cost_units.items())),
            "groups": [g.to_dict() for g in self.groups],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SensitivityTable:
        _require_exact_keys(
            d,
            {"schema_version", "metric", "cost_units", "groups", "metadata"},
            "SensitivityTable",
        )
        raw_groups = d["groups"]
        if not isinstance(raw_groups, list):
            msg = "SensitivityTable.groups must be a list"
            raise ValueError(msg)
        if len(raw_groups) > _MAX_MANIFEST_ENTRIES:
            msg = f"SensitivityTable exceeds maximum allowed entries ({_MAX_MANIFEST_ENTRIES})"
            raise ValueError(msg)
        return cls(
            groups=tuple(GroupSensitivity.from_dict(g) for g in raw_groups),
            metric=d["metric"],
            cost_units=d["cost_units"],
            metadata=d["metadata"],
            schema_version=d["schema_version"],
        )

    def to_json(self) -> str:
        return _strict_json_dumps(self.to_dict())

    @classmethod
    def from_json(cls, payload: str) -> SensitivityTable:
        return cls.from_dict(_strict_json_loads(payload))

    def fingerprint(self) -> str:
        """Canonical SHA-256 fingerprint over ``(schema_version, metric, cost_units, groups)`` excluding ``metadata``."""
        canonical_groups = [
            {
                "group_id": g.group_id,
                "members": list(g.members),
                "sample_count": g.sample_count,
                "candidates": [
                    {
                        "choice_id": c.choice_id,
                        "damage": c.damage,
                        "costs": dict(sorted(c.costs.items())),
                    }
                    for c in sorted(g.candidates, key=lambda item: item.choice_id)
                ],
            }
            for g in sorted(self.groups, key=lambda grp: grp.group_id)
        ]
        canonical = _strict_json_dumps(
            {
                "schema_version": self.schema_version,
                "metric": self.metric,
                "cost_units": dict(sorted(self.cost_units.items())),
                "groups": canonical_groups,
            }
        ).encode("utf-8")
        return f"sha256:{hashlib.sha256(canonical).hexdigest()}"

    @classmethod
    def merge_groups(cls, *tables: SensitivityTable) -> SensitivityTable:
        """Disjoint group and member union across sharded group-scoring jobs."""
        if not tables:
            msg = "SensitivityTable.merge_groups requires at least one table"
            raise ValueError(msg)
        first = tables[0]
        if not isinstance(first, SensitivityTable):
            msg = f"Expected SensitivityTable, got {type(first).__name__}"
            raise TypeError(msg)
        all_groups: list[GroupSensitivity] = []
        for t in tables:
            if not isinstance(t, SensitivityTable):
                msg = f"Expected SensitivityTable, got {type(t).__name__}"
                raise TypeError(msg)
            if t.metric != first.metric or t.cost_units != first.cost_units:
                msg = (
                    f"Cannot merge_groups across mismatched (metric, cost_units): "
                    f"({first.metric!r}, {first.cost_units}) vs ({t.metric!r}, {t.cost_units})"
                )
                raise ValueError(msg)
            all_groups.extend(t.groups)
        return cls(
            groups=tuple(all_groups),
            metric=first.metric,
            cost_units=dict(first.cost_units),
            metadata=dict(first.metadata),
        )

    @classmethod
    def merge_samples(cls, *tables: SensitivityTable) -> SensitivityTable:
        """Sample-count-weighted damage average across aligned data-shard tables."""
        if not tables:
            msg = "SensitivityTable.merge_samples requires at least one table"
            raise ValueError(msg)
        first = tables[0]
        if not isinstance(first, SensitivityTable):
            msg = f"Expected SensitivityTable, got {type(first).__name__}"
            raise TypeError(msg)

        ref_ids = {g.group_id for g in first.groups}
        by_table: list[dict[str, GroupSensitivity]] = []
        for t in tables:
            if not isinstance(t, SensitivityTable):
                msg = f"Expected SensitivityTable, got {type(t).__name__}"
                raise TypeError(msg)
            if t.metric != first.metric or t.cost_units != first.cost_units:
                msg = (
                    f"Cannot merge_samples across mismatched (metric, cost_units): "
                    f"({first.metric!r}, {first.cost_units}) vs ({t.metric!r}, {t.cost_units})"
                )
                raise ValueError(msg)
            gmap = {g.group_id: g for g in t.groups}
            if set(gmap.keys()) != ref_ids:
                msg = (
                    f"SensitivityTable.merge_samples requires identical group_id sets: "
                    f"{sorted(ref_ids)} vs {sorted(gmap.keys())}"
                )
                raise ValueError(msg)
            for g in t.groups:
                if g.sample_count is None:
                    msg = f"Group {g.group_id!r} is missing positive sample_count required for merge_samples"
                    raise ValueError(msg)
            by_table.append(gmap)

        merged_groups: list[GroupSensitivity] = []
        for ref_g in first.groups:
            gid = ref_g.group_id
            ref_choices = {c.choice_id: c for c in ref_g.candidates}
            ref_choice_set = set(ref_choices.keys())
            total_samples = 0
            weighted_damage = {cid: 0.0 for cid in ref_choice_set}

            for gmap in by_table:
                cur_g = gmap[gid]
                if cur_g.members != ref_g.members:
                    msg = (
                        f"Mismatched members for group {gid!r} in merge_samples: "
                        f"{ref_g.members} vs {cur_g.members}"
                    )
                    raise ValueError(msg)
                cur_choices = {c.choice_id: c for c in cur_g.candidates}
                if set(cur_choices.keys()) != ref_choice_set:
                    msg = (
                        f"Mismatched choice_id set for group {gid!r} in merge_samples: "
                        f"{sorted(ref_choice_set)} vs {sorted(cur_choices.keys())}"
                    )
                    raise ValueError(msg)
                assert cur_g.sample_count is not None
                sc = cur_g.sample_count
                total_samples += sc
                for cid, ref_c in ref_choices.items():
                    cur_c = cur_choices[cid]
                    if cur_c.costs != ref_c.costs:
                        msg = (
                            f"Mismatched costs for ({gid!r}, {cid!r}) in merge_samples: "
                            f"{ref_c.costs} vs {cur_c.costs}"
                        )
                        raise ValueError(msg)
                    weighted_damage[cid] += sc * cur_c.damage

            merged_cands = tuple(
                CandidateScore(
                    choice_id=ref_c.choice_id,
                    damage=weighted_damage[ref_c.choice_id] / float(total_samples),
                    costs=dict(ref_c.costs),
                    metadata=dict(ref_c.metadata),
                )
                for ref_c in ref_g.candidates
            )
            merged_groups.append(
                GroupSensitivity(
                    group_id=gid,
                    members=ref_g.members,
                    candidates=merged_cands,
                    sample_count=total_samples,
                )
            )

        return cls(
            groups=tuple(merged_groups),
            metric=first.metric,
            cost_units=dict(first.cost_units),
            metadata=dict(first.metadata),
        )

    def __str__(self) -> str:
        n_members = sum(len(g.members) for g in self.groups)
        n_cands = sum(len(g.candidates) for g in self.groups)
        return (
            f"SensitivityTable: metric={self.metric!r}, groups={len(self.groups)}, "
            f"members={n_members}, candidates={n_cands}, costs={sorted(self.cost_units)}"
        )


# ---------------------------------------------------------------------------
# Strictly Additive Local Scorers and Cost Helpers
# ---------------------------------------------------------------------------


def score_sse(
    reference: QArray | FakeQuantized | Array,
    quantized: QArray | FakeQuantized | Array,
) -> Array:
    """Compute additive sum of squared errors ``sum((W_hat - W)^2)`` in ``float32``."""
    ref_f32 = hygiene._reconstruct_f32_deterministic(reference)
    q_f32 = hygiene._reconstruct_f32_deterministic(quantized)
    if tuple(ref_f32.shape) != tuple(q_f32.shape):
        msg = f"score_sse shape mismatch: reference={tuple(ref_f32.shape)}, quantized={tuple(q_f32.shape)}"
        raise ValueError(msg)
    diff = q_f32 - ref_f32
    return jnp.sum(diff * diff, dtype=jnp.float32)


def score_hessian_trace(
    reference: QArray | FakeQuantized | Array,
    quantized: QArray | FakeQuantized | Array,
    hessian: Array | ptq.InputStats,
) -> Array:
    """Compute additive second-order proxy ``sum(((W_hat - W) @ H) * (W_hat - W))`` for 2D weights."""
    ref_f32 = hygiene._reconstruct_f32_deterministic(reference)
    q_f32 = hygiene._reconstruct_f32_deterministic(quantized)
    if tuple(ref_f32.shape) != tuple(q_f32.shape):
        msg = f"score_hessian_trace shape mismatch: reference={tuple(ref_f32.shape)}, quantized={tuple(q_f32.shape)}"
        raise ValueError(msg)
    if ref_f32.ndim != 2:
        msg = f"score_hessian_trace requires 2D (d_out, d_in) weights, got shape {tuple(ref_f32.shape)}"
        raise ValueError(msg)

    h_raw = hessian.hessian() if isinstance(hessian, ptq.InputStats) else hessian
    _check_real_floating(h_raw, name="hessian")
    d_in = ref_f32.shape[1]
    if tuple(h_raw.shape) != (d_in, d_in):
        msg = f"hessian shape {tuple(h_raw.shape)} must equal (d_in, d_in)=({d_in}, {d_in})"
        raise ValueError(msg)
    h_f32 = h_raw.astype(jnp.float32)
    if not isinstance(h_f32, jax.core.Tracer) and not bool(
        jnp.all(jnp.isfinite(h_f32))
    ):
        msg = "hessian contains non-finite values"
        raise ValueError(msg)

    delta = q_f32 - ref_f32
    dh = jnp.matmul(delta, h_f32, precision=jax.lax.Precision.HIGHEST)
    raw = jnp.sum(dh * delta, dtype=jnp.float32)
    tol = jnp.float32(1e-5) * jnp.sum(delta * delta, dtype=jnp.float32) + jnp.float32(
        1e-12
    )
    return jnp.where((raw < jnp.float32(0.0)) & (raw >= -tol), jnp.float32(0.0), raw)


def score_fisher_diagonal(
    reference: QArray | FakeQuantized | Array,
    quantized: QArray | FakeQuantized | Array,
    fisher_diag: Array,
) -> Array:
    """Compute additive diagonal-Fisher proxy ``sum(F * (W_hat - W)^2)`` in ``float32``."""
    ref_f32 = hygiene._reconstruct_f32_deterministic(reference)
    q_f32 = hygiene._reconstruct_f32_deterministic(quantized)
    _check_real_floating(fisher_diag, name="fisher_diag")
    if tuple(ref_f32.shape) != tuple(q_f32.shape) or tuple(ref_f32.shape) != tuple(
        fisher_diag.shape
    ):
        msg = (
            f"score_fisher_diagonal shape mismatch: reference={tuple(ref_f32.shape)}, "
            f"quantized={tuple(q_f32.shape)}, fisher_diag={tuple(fisher_diag.shape)}"
        )
        raise ValueError(msg)
    f_f32 = fisher_diag.astype(jnp.float32)
    if not isinstance(fisher_diag, jax.core.Tracer):
        if not bool(jnp.all(jnp.isfinite(f_f32))):
            msg = "fisher_diag contains non-finite values"
            raise ValueError(msg)
        if bool(jnp.any(f_f32 < jnp.float32(0.0))):
            msg = "fisher_diag entries must be non-negative"
            raise ValueError(msg)
    delta = q_f32 - ref_f32
    return jnp.sum(f_f32 * (delta * delta), dtype=jnp.float32)


def candidate_storage_bits(
    shapes_and_dtypes: Sequence[tuple[tuple[int, ...], DTypeLike]],
    encoding: Encoding | None,
    *,
    packed: bool = True,
) -> int:
    """Compute exact stored bits across a group's members for ``encoding`` (or float baseline when ``None``)."""
    if type(packed) is not bool:
        msg = f"packed must be a bool, got {packed!r}"
        raise ValueError(msg)
    if encoding is not None and not isinstance(encoding, Encoding):
        msg = f"encoding must be an Encoding or None, got {type(encoding).__name__}"
        raise ValueError(msg)
    if not isinstance(shapes_and_dtypes, Sequence) or isinstance(
        shapes_and_dtypes, (str, bytes)
    ):
        msg = "shapes_and_dtypes must be a sequence of (shape, dtype) pairs"
        raise ValueError(msg)

    total = 0
    for shape, dtype in shapes_and_dtypes:
        if not isinstance(shape, tuple) or not all(
            type(d) is int and d >= 0 for d in shape
        ):
            msg = f"Invalid shape {shape!r} in shapes_and_dtypes"
            raise ValueError(msg)
        dt_name = normalize_float_dtype_name(dtype)
        if encoding is None:
            total += math.prod(shape) * np.dtype(dt_name).itemsize * 8
        else:
            total += storage_bits(encoding, shape, packed=packed)
    return total


def budget_from_avg_bits(total_params: int, avg_bits: float) -> float:
    """Convert total parameter count and target average bits per parameter into a bit budget."""
    if type(total_params) is not int or total_params < 0:
        msg = f"total_params must be a non-negative int, got {total_params!r}"
        raise ValueError(msg)
    return float(total_params) * _require_positive_finite_float(avg_bits, "avg_bits")


def budget_from_bytes(nbytes: float) -> float:
    """Convert a byte budget into bits."""
    return _require_nonneg_finite_float(nbytes, "nbytes") * 8.0


# ---------------------------------------------------------------------------
# AllocationReport and AllocationResult
# ---------------------------------------------------------------------------


def _opt_nonneg_float(val: Any, name: str) -> float | None:
    if val is None:
        return None
    return _require_nonneg_finite_float(val, name)


def _validate_cost_map(
    m: Any, label: str, *, allow_neg: bool = False
) -> dict[str, float]:
    if not isinstance(m, dict):
        msg = f"{label} must be a dict[str, float], got {type(m).__name__}"
        raise ValueError(msg)
    out: dict[str, float] = {}
    for k, v in m.items():
        _require_nonempty_str(k, f"{label} key")
        out[k] = (
            _require_finite_float(v, f"{label}[{k!r}]")
            if allow_neg
            else _require_nonneg_finite_float(v, f"{label}[{k!r}]")
        )
    return out


@dataclass(frozen=True)
class AllocationReport:
    """Schema-versioned JSON-serializable mixed-precision solver provenance report."""

    schema_version: int = 1
    status: AllocationStatus = _UNSET
    stop_reason: str = _UNSET
    elapsed_seconds: float = _UNSET
    lower_bound: float | None = None
    upper_bound: float | None = None
    optimality_gap: float | None = None
    min_achievable_costs: dict[str, float] = _UNSET
    max_achievable_costs: dict[str, float] = _UNSET
    target_budgets: dict[str, float] = _UNSET
    achieved_budgets: dict[str, float] | None = None
    exact_budget_slack: dict[str, float] | None = None
    binding_budgets: tuple[str, ...] = ()
    pruned_dominated_count: int = 0
    choice_histogram: dict[str, int] = _UNSET
    eval_count: int = 0
    eval_history: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        for req_name in (
            "status",
            "stop_reason",
            "elapsed_seconds",
            "min_achievable_costs",
            "max_achievable_costs",
            "target_budgets",
            "choice_histogram",
        ):
            if getattr(self, req_name) is _UNSET:
                msg = f"AllocationReport missing required argument {req_name!r}"
                raise TypeError(msg)
        if type(self.schema_version) is not int or self.schema_version != 1:
            msg = f"Unsupported AllocationReport schema_version {self.schema_version!r}"
            raise ValueError(msg)
        if type(self.status) is not str or self.status not in _VALID_ALLOC_STATUSES:
            msg = f"AllocationReport.status must be one of {sorted(_VALID_ALLOC_STATUSES)}, got {self.status!r}"
            raise ValueError(msg)
        _require_nonempty_str(self.stop_reason, "AllocationReport.stop_reason")
        object.__setattr__(
            self,
            "elapsed_seconds",
            _require_nonneg_finite_float(
                self.elapsed_seconds, "AllocationReport.elapsed_seconds"
            ),
        )
        object.__setattr__(
            self,
            "lower_bound",
            _opt_nonneg_float(self.lower_bound, "AllocationReport.lower_bound"),
        )
        object.__setattr__(
            self,
            "upper_bound",
            _opt_nonneg_float(self.upper_bound, "AllocationReport.upper_bound"),
        )
        object.__setattr__(
            self,
            "optimality_gap",
            _opt_nonneg_float(self.optimality_gap, "AllocationReport.optimality_gap"),
        )
        object.__setattr__(
            self,
            "min_achievable_costs",
            _validate_cost_map(
                self.min_achievable_costs, "AllocationReport.min_achievable_costs"
            ),
        )
        object.__setattr__(
            self,
            "max_achievable_costs",
            _validate_cost_map(
                self.max_achievable_costs, "AllocationReport.max_achievable_costs"
            ),
        )
        object.__setattr__(
            self,
            "target_budgets",
            _validate_cost_map(
                self.target_budgets,
                "AllocationReport.target_budgets",
                allow_neg=True,
            ),
        )
        if self.achieved_budgets is not None:
            object.__setattr__(
                self,
                "achieved_budgets",
                _validate_cost_map(
                    self.achieved_budgets, "AllocationReport.achieved_budgets"
                ),
            )
        if self.exact_budget_slack is not None:
            object.__setattr__(
                self,
                "exact_budget_slack",
                _validate_cost_map(
                    self.exact_budget_slack,
                    "AllocationReport.exact_budget_slack",
                    allow_neg=True,
                ),
            )

        if self.status == "infeasible":
            for nullable_name in (
                "lower_bound",
                "upper_bound",
                "optimality_gap",
                "achieved_budgets",
                "exact_budget_slack",
            ):
                if getattr(self, nullable_name) is not None:
                    msg = f"AllocationReport.{nullable_name} must be None when status='infeasible'"
                    raise ValueError(msg)

        if not isinstance(self.binding_budgets, (tuple, list)):
            msg = "AllocationReport.binding_budgets must be a tuple of str"
            raise ValueError(msg)
        bb_t = tuple(
            _require_nonempty_str(b, "AllocationReport.binding_budgets entry")
            for b in self.binding_budgets
        )
        object.__setattr__(self, "binding_budgets", bb_t)

        if (
            type(self.pruned_dominated_count) is not int
            or self.pruned_dominated_count < 0
        ):
            msg = f"pruned_dominated_count must be a non-negative int, got {self.pruned_dominated_count!r}"
            raise ValueError(msg)

        if not isinstance(self.choice_histogram, dict):
            msg = "AllocationReport.choice_histogram must be a dict[str, int]"
            raise ValueError(msg)
        clean_hist: dict[str, int] = {}
        for cid, cnt in self.choice_histogram.items():
            _require_nonempty_str(cid, "AllocationReport.choice_histogram key")
            if type(cnt) is not int or cnt < 0:
                msg = (
                    f"choice_histogram[{cid!r}] must be a non-negative int, got {cnt!r}"
                )
                raise ValueError(msg)
            clean_hist[cid] = cnt
        object.__setattr__(self, "choice_histogram", clean_hist)

        if type(self.eval_count) is not int or self.eval_count < 0:
            msg = f"eval_count must be a non-negative int, got {self.eval_count!r}"
            raise ValueError(msg)
        if not isinstance(self.eval_history, (tuple, list)):
            msg = "AllocationReport.eval_history must be a tuple of dicts"
            raise ValueError(msg)
        if len(self.eval_history) > _MAX_MANIFEST_ENTRIES:
            msg = f"AllocationReport.eval_history exceeds {_MAX_MANIFEST_ENTRIES} limit"
            raise ValueError(msg)
        clean_hist_records = tuple(
            _validate_metadata_dict(entry, "AllocationReport.eval_history entry")
            for entry in self.eval_history
        )
        object.__setattr__(self, "eval_history", clean_hist_records)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "status": self.status,
            "stop_reason": self.stop_reason,
            "elapsed_seconds": self.elapsed_seconds,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "optimality_gap": self.optimality_gap,
            "min_achievable_costs": dict(sorted(self.min_achievable_costs.items())),
            "max_achievable_costs": dict(sorted(self.max_achievable_costs.items())),
            "target_budgets": dict(sorted(self.target_budgets.items())),
            "achieved_budgets": None
            if self.achieved_budgets is None
            else dict(sorted(self.achieved_budgets.items())),
            "exact_budget_slack": None
            if self.exact_budget_slack is None
            else dict(sorted(self.exact_budget_slack.items())),
            "binding_budgets": list(self.binding_budgets),
            "pruned_dominated_count": self.pruned_dominated_count,
            "choice_histogram": dict(sorted(self.choice_histogram.items())),
            "eval_count": self.eval_count,
            "eval_history": list(self.eval_history),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AllocationReport:
        _require_exact_keys(
            d,
            {
                "schema_version",
                "status",
                "stop_reason",
                "elapsed_seconds",
                "lower_bound",
                "upper_bound",
                "optimality_gap",
                "min_achievable_costs",
                "max_achievable_costs",
                "target_budgets",
                "achieved_budgets",
                "exact_budget_slack",
                "binding_budgets",
                "pruned_dominated_count",
                "choice_histogram",
                "eval_count",
                "eval_history",
            },
            "AllocationReport",
        )
        if not isinstance(d["binding_budgets"], list) or not isinstance(
            d["eval_history"], list
        ):
            msg = "AllocationReport.binding_budgets and eval_history must be lists"
            raise ValueError(msg)
        return cls(
            schema_version=d["schema_version"],
            status=d["status"],
            stop_reason=d["stop_reason"],
            elapsed_seconds=d["elapsed_seconds"],
            lower_bound=d["lower_bound"],
            upper_bound=d["upper_bound"],
            optimality_gap=d["optimality_gap"],
            min_achievable_costs=d["min_achievable_costs"],
            max_achievable_costs=d["max_achievable_costs"],
            target_budgets=d["target_budgets"],
            achieved_budgets=d["achieved_budgets"],
            exact_budget_slack=d["exact_budget_slack"],
            binding_budgets=tuple(d["binding_budgets"]),
            pruned_dominated_count=d["pruned_dominated_count"],
            choice_histogram=d["choice_histogram"],
            eval_count=d["eval_count"],
            eval_history=tuple(d["eval_history"]),
        )

    def to_json(self) -> str:
        return _strict_json_dumps(self.to_dict())

    @classmethod
    def from_json(cls, payload: str) -> AllocationReport:
        return cls.from_dict(_strict_json_loads(payload))

    def fingerprint(self) -> str:
        """Canonical SHA-256 fingerprint excluding ``elapsed_seconds``."""
        d = self.to_dict()
        d.pop("elapsed_seconds", None)
        canonical = _strict_json_dumps(d).encode("utf-8")
        return f"sha256:{hashlib.sha256(canonical).hexdigest()}"

    def __str__(self) -> str:
        gap_str = (
            f", gap={self.optimality_gap * 100:.4f}%"
            if self.optimality_gap is not None
            else ""
        )
        ub_str = (
            f", damage={self.upper_bound:.4g}" if self.upper_bound is not None else ""
        )
        return (
            f"AllocationReport: status={self.status} ({self.stop_reason})"
            f"{ub_str}{gap_str}, choices={dict(sorted(self.choice_histogram.items()))}"
        )


@dataclass(frozen=True)
class AllocationResult:
    """Solved group-to-choice assignment paired with its ``AllocationReport``."""

    choices: dict[str, str]
    report: AllocationReport

    def __post_init__(self) -> None:
        if not isinstance(self.choices, dict):
            msg = f"AllocationResult.choices must be a dict[str, str], got {type(self.choices).__name__}"
            raise ValueError(msg)
        for gid, cid in self.choices.items():
            if type(gid) is not str or not gid:
                _require_nonempty_str(gid, "AllocationResult.choices group_id")
            if type(cid) is not str or not cid:
                _require_nonempty_str(cid, f"AllocationResult.choices[{gid!r}]")
        object.__setattr__(self, "choices", dict(self.choices))
        if not isinstance(self.report, AllocationReport):
            msg = f"AllocationResult.report must be an AllocationReport, got {type(self.report).__name__}"
            raise ValueError(msg)

    def to_quant_plan(
        self,
        table: SensitivityTable,
        choice_specs: Mapping[str, QSpec | None],
        *,
        filter_paths: Callable[[str], bool] | None = None,
    ) -> QuantPlan:
        """Compile assigned choices into a compact ``QuantPlan`` with glob-escaped member predicates."""
        if self.report.status == "infeasible":
            msg = "Cannot convert an infeasible AllocationResult into a QuantPlan"
            raise ValueError(msg)
        if not isinstance(table, SensitivityTable):
            msg = f"table must be a SensitivityTable, got {type(table).__name__}"
            raise TypeError(msg)
        if not isinstance(choice_specs, Mapping):
            msg = f"choice_specs must be a Mapping[str, QSpec | None], got {type(choice_specs).__name__}"
            raise TypeError(msg)
        if filter_paths is not None and not callable(filter_paths):
            msg = "filter_paths must be callable or None"
            raise TypeError(msg)

        spec_buckets: dict[QSpec | None, list[str]] = {}
        seen_in_bucket: dict[QSpec | None, set[str]] = {}

        for grp in table.groups:
            if grp.group_id not in self.choices:
                msg = f"Group {grp.group_id!r} is missing from AllocationResult.choices"
                raise ValueError(msg)
            cid = self.choices[grp.group_id]
            valid_cids = {c.choice_id for c in grp.candidates}
            if cid not in valid_cids:
                msg = f"Assigned choice {cid!r} is not a candidate of group {grp.group_id!r}"
                raise ValueError(msg)
            if cid not in choice_specs:
                msg = f"Assigned choice_id {cid!r} is missing from choice_specs"
                raise ValueError(msg)
            target_spec = choice_specs[cid]
            if target_spec is not None and not isinstance(target_spec, QSpec):
                msg = f"choice_specs[{cid!r}] must be a QSpec or None, got {type(target_spec).__name__}"
                raise TypeError(msg)

            for member in grp.members:
                if filter_paths is not None and not filter_paths(member):
                    continue
                escaped = escape_glob_path(member)
                if target_spec not in spec_buckets:
                    spec_buckets[target_spec] = []
                    seen_in_bucket[target_spec] = set()
                if escaped not in seen_in_bucket[target_spec]:
                    seen_in_bucket[target_spec].add(escaped)
                    spec_buckets[target_spec].append(escaped)

        if len(spec_buckets) > _MAX_PLAN_RULES:
            msg = (
                f"Distinct QSpec choices ({len(spec_buckets)}) exceed QuantPlan rule limit "
                f"({_MAX_PLAN_RULES})"
            )
            raise ValueError(msg)

        rules: list[Rule] = []
        for target_spec, paths_list in spec_buckets.items():
            if not paths_list:
                continue
            pred = (
                Pattern(paths_list[0])
                if len(paths_list) == 1
                else Or(tuple(Pattern(p) for p in paths_list))
            )
            if target_spec is None:
                rules.append(Rule(predicate=pred, skip=True))
            else:
                rules.append(Rule(predicate=pred, spec=target_spec))
        return QuantPlan(rules=tuple(rules))

    def to_dict(self) -> dict[str, Any]:
        return {
            "choices": dict(sorted(self.choices.items())),
            "report": self.report.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AllocationResult:
        _require_exact_keys(d, {"choices", "report"}, "AllocationResult")
        return cls(
            choices=d["choices"],
            report=AllocationReport.from_dict(d["report"]),
        )

    def to_json(self) -> str:
        return _strict_json_dumps(self.to_dict())

    @classmethod
    def from_json(cls, payload: str) -> AllocationResult:
        return cls.from_dict(_strict_json_loads(payload))

    def __str__(self) -> str:
        return f"AllocationResult(groups={len(self.choices)}, {self.report})"


# ---------------------------------------------------------------------------
# Internal Exact Cost Accounting and Dominance Helpers
# ---------------------------------------------------------------------------


def _table_cost_bounds(
    table: SensitivityTable,
) -> tuple[dict[str, float], dict[str, float]]:
    return dict(table._min_costs), dict(table._max_costs)


def _summarize_assignment(
    table: SensitivityTable,
    selected: Sequence[CandidateScore],
    target_budgets: Mapping[str, float],
) -> tuple[
    dict[str, str],
    float,
    dict[str, float],
    dict[str, float],
    tuple[str, ...],
    dict[str, int],
]:
    choices: dict[str, str] = {}
    choice_hist: dict[str, int] = {}
    total_damage = 0.0
    cost_keys = tuple(table.cost_units.keys())
    int_keys = table._integral_cost_keys
    use_int_budget = {
        k: (k in int_keys and float(b_val).is_integer())
        for k, b_val in target_budgets.items()
    }

    int_sums = {k: 0 for k in cost_keys if k in int_keys}
    flt_sums = {k: 0.0 for k in cost_keys if k not in int_keys}
    for g, cand in zip(table.groups, selected, strict=True):
        cid = cand.choice_id
        choices[g.group_id] = cid
        choice_hist[cid] = choice_hist.get(cid, 0) + len(g.members)
        total_damage += cand.damage
        c_costs = cand.costs
        for k in int_sums:
            int_sums[k] += round(c_costs[k])
        for k in flt_sums:
            flt_sums[k] += c_costs[k]
    achieved = {
        k: (float(int_sums[k]) if k in int_sums else flt_sums[k]) for k in cost_keys
    }

    slack: dict[str, float] = {}
    binding: list[str] = []
    for k, b_val in target_budgets.items():
        if use_int_budget[k]:
            s_val = float(round(b_val) - int_sums[k])
        else:
            s_val = float(b_val) - achieved[k]
        slack[k] = s_val
        scale = max(abs(float(b_val)), 1.0)
        if abs(s_val) <= 1e-3 * scale:
            binding.append(k)

    return (
        choices,
        total_damage,
        achieved,
        slack,
        tuple(sorted(binding)),
        choice_hist,
    )


def _optimality_gap(lower_bound: float, upper_bound: float) -> float:
    if upper_bound <= lower_bound:
        return 0.0
    return (upper_bound - lower_bound) / max(lower_bound, 1e-12)


def _infeasible_result(
    stop_reason: str,
    *,
    t0: float,
    min_costs: dict[str, float],
    max_costs: dict[str, float],
    target_budgets: dict[str, float],
    pruned_dominated: int = 0,
    eval_count: int = 0,
    eval_history: tuple[dict[str, Any], ...] = (),
) -> AllocationResult:
    return AllocationResult(
        choices={},
        report=AllocationReport(
            status="infeasible",
            stop_reason=stop_reason,
            elapsed_seconds=time.perf_counter() - t0,
            lower_bound=None,
            upper_bound=None,
            optimality_gap=None,
            min_achievable_costs=min_costs,
            max_achievable_costs=max_costs,
            target_budgets=target_budgets,
            achieved_budgets=None,
            exact_budget_slack=None,
            binding_budgets=(),
            pruned_dominated_count=pruned_dominated,
            choice_histogram={},
            eval_count=eval_count,
            eval_history=eval_history,
        ),
    )


# ---------------------------------------------------------------------------
# Zero-SciPy Sinha-Zoltners LP-Hull Single-Budget Allocator
# ---------------------------------------------------------------------------


def _trusted_allocation_result(
    choices: dict[str, str], report: AllocationReport
) -> AllocationResult:
    res = object.__new__(AllocationResult)
    object.__setattr__(res, "choices", choices)
    object.__setattr__(res, "report", report)
    return res


@dataclass(frozen=True)
class _CompiledHullIndex:
    is_safe_i64: bool
    rows: np.ndarray
    p_len: np.ndarray
    p_cost_flt: np.ndarray
    p_cost_i64: np.ndarray
    p_damage: np.ndarray
    p_choice_code: np.ndarray
    p_flat_idx: np.ndarray
    next_dc_flt: np.ndarray
    next_dc_i64: np.ndarray
    hull_p: np.ndarray
    pruned_dominated: int
    min_i64: int
    base_lp_damage: float
    edge_g_idx: np.ndarray
    edge_e_idx: np.ndarray
    edge_next_p_idx: np.ndarray
    edge_dc_flt: np.ndarray
    edge_dc_i64: np.ndarray
    edge_dd: np.ndarray
    cum_dc_flt: np.ndarray
    cum_dc_i64: np.ndarray
    cum_dd: np.ndarray


def _get_hull_index(table: SensitivityTable, cost_key: str) -> _CompiledHullIndex:
    cached = table._hull_cache.get(cost_key)
    if cached is not None:
        return cached

    is_safe_i64 = cost_key in table._safe_int64_cost_keys
    g_count = len(table._group_ids)
    cand_lens = table._cand_lens
    k_max = int(cand_lens.max())
    rows = np.arange(g_count, dtype=np.int32)
    flat_cost_col = table._flat_costs[cost_key]
    flat_dmg = table._flat_damage
    flat_codes = table._flat_choice_codes
    n_cands = int(flat_dmg.size)

    if int(cand_lens.min()) == k_max:
        costs_2d = flat_cost_col.reshape(g_count, k_max)
        dmgs_2d = flat_dmg.reshape(g_count, k_max)
        codes_2d = flat_codes.reshape(g_count, k_max)
        fidx_2d = np.arange(n_cands, dtype=np.int32).reshape(g_count, k_max)
        uniform_k = True
    else:
        mask_2d = np.arange(k_max, dtype=np.int32)[None, :] < cand_lens[:, None]
        costs_2d = np.full((g_count, k_max), np.inf, dtype=np.float64)
        dmgs_2d = np.full((g_count, k_max), np.inf, dtype=np.float64)
        codes_2d = np.zeros((g_count, k_max), dtype=np.int32)
        fidx_2d = np.zeros((g_count, k_max), dtype=np.int32)
        costs_2d[mask_2d] = flat_cost_col
        dmgs_2d[mask_2d] = flat_dmg
        codes_2d[mask_2d] = flat_codes
        fidx_2d[mask_2d] = np.arange(n_cands, dtype=np.int32)
        uniform_k = False

    if k_max > 1 and (
        not uniform_k or not bool(np.all(costs_2d[:, :-1] < costs_2d[:, 1:]))
    ):
        uid = table._unique_choice_ids
        uid_order = sorted(range(len(uid)), key=uid.__getitem__)
        choice_lex_rank = np.empty(len(uid), dtype=np.int32)
        for r_pos, u_idx in enumerate(uid_order):
            choice_lex_rank[u_idx] = r_pos
        order = np.lexsort((choice_lex_rank[codes_2d], dmgs_2d, costs_2d), axis=1)
        costs_2d = np.take_along_axis(costs_2d, order, axis=1)
        dmgs_2d = np.take_along_axis(dmgs_2d, order, axis=1)
        codes_2d = np.take_along_axis(codes_2d, order, axis=1)
        fidx_2d = np.take_along_axis(fidx_2d, order, axis=1)

    p_cost = np.full((g_count, k_max), np.inf, dtype=np.float64)
    p_dmg = np.full((g_count, k_max), np.inf, dtype=np.float64)
    p_code = np.zeros((g_count, k_max), dtype=np.int32)
    p_fidx = np.zeros((g_count, k_max), dtype=np.int32)
    p_cost[:, 0] = costs_2d[:, 0]
    p_dmg[:, 0] = dmgs_2d[:, 0]
    p_code[:, 0] = codes_2d[:, 0]
    p_fidx[:, 0] = fidx_2d[:, 0]
    best_d = dmgs_2d[:, 0].copy()
    p_len = np.ones(g_count, dtype=np.int32)
    pruned_dominated = 0

    for k in range(1, k_max):
        valid_k = k < cand_lens
        keep = valid_k & (dmgs_2d[:, k] < best_d)
        pruned_dominated += int(np.count_nonzero(valid_k & ~keep))
        if np.any(keep):
            pos = p_len[keep]
            p_cost[keep, pos] = costs_2d[keep, k]
            p_dmg[keep, pos] = dmgs_2d[keep, k]
            p_code[keep, pos] = codes_2d[keep, k]
            p_fidx[keep, pos] = fidx_2d[keep, k]
            best_d[keep] = dmgs_2d[keep, k]
            p_len[keep] = pos + 1

    k_p = int(p_len.max())
    p_valid = np.arange(k_p, dtype=np.int32)[None, :] < p_len[:, None]
    p_cost = np.where(p_valid, p_cost[:, :k_p], 0.0)
    p_dmg = np.where(p_valid, p_dmg[:, :k_p], 0.0)
    p_code = p_code[:, :k_p]
    p_fidx = p_fidx[:, :k_p]
    base_lp_damage = float(p_dmg[:, 0].sum())
    p_cost_i64 = (
        np.rint(p_cost).astype(np.int64)
        if is_safe_i64
        else np.zeros((g_count, k_p), dtype=np.int64)
    )
    min_i64 = int(p_cost_i64[:, 0].sum()) if is_safe_i64 else 0

    next_dc_flt = np.full((g_count, k_p), np.inf, dtype=np.float64)
    next_dc_i64 = np.full((g_count, k_p), np.iinfo(np.int64).max, dtype=np.int64)
    if k_p > 1:
        has_next = (np.arange(k_p - 1, dtype=np.int32)[None, :] + 1) < p_len[:, None]
        next_dc_flt[:, :-1] = np.where(has_next, p_cost[:, 1:] - p_cost[:, :-1], np.inf)
        if is_safe_i64:
            next_dc_i64[:, :-1] = np.where(
                has_next,
                p_cost_i64[:, 1:] - p_cost_i64[:, :-1],
                np.iinfo(np.int64).max,
            )

    h_c = np.empty((g_count, k_p), dtype=np.float64)
    h_d = np.empty((g_count, k_p), dtype=np.float64)
    h_p = np.zeros((g_count, k_p), dtype=np.int32)
    h_c[:, 0] = p_cost[:, 0]
    h_d[:, 0] = p_dmg[:, 0]
    h_len = np.ones(g_count, dtype=np.int32)

    for k in range(1, k_p):
        active = k < p_len
        cx = p_cost[:, k]
        dy = p_dmg[:, k]
        while True:
            chk = np.flatnonzero(active & (h_len >= 2))
            if chk.size == 0:
                break
            idx1 = h_len[chk] - 1
            idx2 = idx1 - 1
            c_prev, d_prev = h_c[chk, idx1], h_d[chk, idx1]
            c_prev2, d_prev2 = h_c[chk, idx2], h_d[chk, idx2]
            pop_sub = (d_prev - dy[chk]) * (c_prev - c_prev2) >= (d_prev2 - d_prev) * (
                cx[chk] - c_prev
            )
            if not np.any(pop_sub):
                break
            h_len[chk[pop_sub]] -= 1
        pos = h_len[active]
        h_c[active, pos] = cx[active]
        h_d[active, pos] = dy[active]
        h_p[active, pos] = k
        h_len[active] = pos + 1

    k_h = int(h_len.max())
    hull_p = h_p[:, :k_h]
    if k_h > 1:
        e_mask = np.arange(k_h - 1, dtype=np.int32)[None, :] < (h_len[:, None] - 1)
        g_idx_raw, e_idx_raw = np.nonzero(e_mask)
        g_idx = g_idx_raw.astype(np.int32)
        e_idx = e_idx_raw.astype(np.int32)
        p0_e = hull_p[g_idx, e_idx]
        p1_e = hull_p[g_idx, e_idx + 1]
        dc_flt = h_c[g_idx, e_idx + 1] - h_c[g_idx, e_idx]
        dd_flt = h_d[g_idx, e_idx + 1] - h_d[g_idx, e_idx]
        slopes = dd_flt / dc_flt
        order_e = np.argsort(slopes, kind="mergesort")
        s_sorted = slopes[order_e]
        if s_sorted.size > 1 and bool(np.any(s_sorted[:-1] == s_sorted[1:])):
            gids = table._group_ids
            gid_order = sorted(range(g_count), key=gids.__getitem__)
            g_lex_rank = np.empty(g_count, dtype=np.int32)
            for r_pos, gi in enumerate(gid_order):
                g_lex_rank[gi] = r_pos
            order_e = np.lexsort((e_idx, g_idx, g_lex_rank[g_idx], slopes))
        edge_g_idx = g_idx[order_e]
        edge_e_idx = e_idx[order_e]
        edge_next_p_idx = p1_e[order_e]
        edge_dc_flt = dc_flt[order_e]
        edge_dd = dd_flt[order_e]
        cum_dc_flt = np.cumsum(edge_dc_flt)
        cum_dd = np.cumsum(edge_dd)
        edge_dc_i64 = (
            p_cost_i64[edge_g_idx, edge_next_p_idx]
            - p_cost_i64[edge_g_idx, p0_e[order_e]]
            if is_safe_i64
            else np.empty((0,), dtype=np.int64)
        )
        cum_dc_i64 = (
            np.cumsum(edge_dc_i64) if is_safe_i64 else np.empty((0,), dtype=np.int64)
        )
    else:
        edge_g_idx = np.empty((0,), dtype=np.int32)
        edge_e_idx = np.empty((0,), dtype=np.int32)
        edge_next_p_idx = np.empty((0,), dtype=np.int32)
        edge_dc_flt = np.empty((0,), dtype=np.float64)
        edge_dc_i64 = np.empty((0,), dtype=np.int64)
        edge_dd = np.empty((0,), dtype=np.float64)
        cum_dc_flt = np.empty((0,), dtype=np.float64)
        cum_dc_i64 = np.empty((0,), dtype=np.int64)
        cum_dd = np.empty((0,), dtype=np.float64)

    compiled = _CompiledHullIndex(
        is_safe_i64=is_safe_i64,
        rows=rows,
        p_len=p_len,
        p_cost_flt=p_cost,
        p_cost_i64=p_cost_i64,
        p_damage=p_dmg,
        p_choice_code=p_code,
        p_flat_idx=p_fidx,
        next_dc_flt=next_dc_flt,
        next_dc_i64=next_dc_i64,
        hull_p=hull_p,
        pruned_dominated=pruned_dominated,
        min_i64=min_i64,
        base_lp_damage=base_lp_damage,
        edge_g_idx=edge_g_idx,
        edge_e_idx=edge_e_idx,
        edge_next_p_idx=edge_next_p_idx,
        edge_dc_flt=edge_dc_flt,
        edge_dc_i64=edge_dc_i64,
        edge_dd=edge_dd,
        cum_dc_flt=cum_dc_flt,
        cum_dc_i64=cum_dc_i64,
        cum_dd=cum_dd,
    )
    table._hull_cache[cost_key] = compiled
    return compiled


def _fill_pareto_slack(
    rows: np.ndarray,
    pareto_idx_arr: np.ndarray,
    p_cost_arr: np.ndarray,
    p_dmg: np.ndarray,
    p_len: np.ndarray,
    next_dc: np.ndarray,
    slack: float,
    gids: tuple[str, ...],
) -> int | float:
    k_cols = p_dmg.shape[1]
    if slack <= 0 or k_cols <= 1:
        return slack
    rows_e = np.flatnonzero(next_dc[rows, pareto_idx_arr] <= slack)
    if rows_e.size == 0:
        return slack

    is_i64 = p_cost_arr.dtype == np.int64
    j_row = np.arange(k_cols, dtype=np.int32)
    j_all = j_row[None, :]
    e_arange = np.arange(rows_e.size, dtype=np.int32)
    cur_p = pareto_idx_arr[rows_e]
    lim_e = p_len[rows_e]
    c_sub = p_cost_arr[rows_e]
    d_sub = p_dmg[rows_e]
    dc_mat = c_sub - c_sub[e_arange, cur_p][:, None]
    valid_u = (j_all > cur_p[:, None]) & (j_all < lim_e[:, None]) & (dc_mat <= slack)
    dd_mat = d_sub[e_arange, cur_p][:, None] - d_sub
    denom = np.where(valid_u, np.maximum(dc_mat.astype(np.float64), 1e-12), 1.0)
    rates = np.where(valid_u, dd_mat / denom, -np.inf)

    while slack > 0:
        rates[dc_mat > slack] = -np.inf
        flat_arg = int(rates.argmax())
        e_pos, tgt_j = divmod(flat_arg, k_cols)
        max_r = float(rates[e_pos, tgt_j])
        if max_r == -np.inf:
            break
        tie_mask = rates == max_r
        if int(np.count_nonzero(tie_mask)) > 1:
            ties = np.argwhere(tie_mask)
            best_key_t = (gids[int(rows_e[int(ties[0, 0])])], int(ties[0, 1]))
            e_pos, tgt_j = int(ties[0, 0]), int(ties[0, 1])
            for r_t in range(1, ties.shape[0]):
                ep_c, tj_c = int(ties[r_t, 0]), int(ties[r_t, 1])
                kt = (gids[int(rows_e[ep_c])], tj_c)
                if kt < best_key_t:
                    best_key_t = kt
                    e_pos, tgt_j = ep_c, tj_c

        win_i = int(rows_e[e_pos])
        step_cost = dc_mat[e_pos, tgt_j]
        slack = (
            int(slack) - int(step_cost)
            if is_i64
            else max(0.0, float(slack) - float(step_cost))
        )
        pareto_idx_arr[win_i] = tgt_j

        lim_i = int(lim_e[e_pos])
        if tgt_j + 1 >= lim_i or next_dc[win_i, tgt_j] > slack:
            rates[e_pos, :] = -np.inf
        else:
            dc_row = c_sub[e_pos] - c_sub[e_pos, tgt_j]
            dc_mat[e_pos] = dc_row
            v_row = (j_row > tgt_j) & (j_row < lim_i) & (dc_row <= slack)
            dd_row = d_sub[e_pos, tgt_j] - d_sub[e_pos]
            den_row = np.where(v_row, np.maximum(dc_row.astype(np.float64), 1e-12), 1.0)
            rates[e_pos] = np.where(v_row, dd_row / den_row, -np.inf)

    return slack


def allocate_lp_hull(
    table: SensitivityTable,
    *,
    budget: float,
    cost_key: str = "storage_bits",
) -> AllocationResult:
    """Zero-SciPy Sinha-Zoltners LP-hull single-budget allocator with exact LP lower bound."""
    t0 = time.perf_counter()
    if not isinstance(table, SensitivityTable):
        msg = f"table must be a SensitivityTable, got {type(table).__name__}"
        raise TypeError(msg)
    if type(cost_key) is not str or cost_key not in table.cost_units:
        msg = f"Unknown cost_key {cost_key!r}; available: {sorted(table.cost_units)}"
        raise ValueError(msg)
    b_val = _require_finite_float(budget, "budget")

    min_costs, max_costs = _table_cost_bounds(table)
    idx = _get_hull_index(table, cost_key)
    is_int_col = cost_key in table._integral_cost_keys
    if is_int_col:
        limit_int = round(b_val) if float(b_val).is_integer() else math.floor(b_val)
        below_min = limit_int < table._min_int_costs[cost_key]
    else:
        below_min = b_val < min_costs[cost_key]

    if below_min:
        return _infeasible_result(
            "budget_below_minimum",
            t0=t0,
            min_costs=min_costs,
            max_costs=max_costs,
            target_budgets={cost_key: b_val},
            pruned_dominated=idx.pruned_dominated,
        )

    use_i64 = (
        is_int_col
        and float(b_val).is_integer()
        and idx.is_safe_i64
        and abs(b_val) <= 4e18
    )
    b_target = round(b_val) if use_i64 else b_val
    min_target = idx.min_i64 if use_i64 else min_costs[cost_key]

    rows = idx.rows
    n_groups = int(rows.size)
    n_edges = int(idx.edge_g_idx.size)
    p_cost = idx.p_cost_i64 if use_i64 else idx.p_cost_flt
    next_dc = idx.next_dc_i64 if use_i64 else idx.next_dc_flt
    edge_dc = idx.edge_dc_i64 if use_i64 else idx.edge_dc_flt
    cum_dc = idx.cum_dc_i64 if use_i64 else idx.cum_dc_flt
    p_dmg = idx.p_damage
    gids = table._group_ids

    lp_damage = idx.base_lp_damage
    split_group: int | None = None
    split_edge = 0
    k_taken = 0
    rem = b_target - min_target

    if rem > 0 and n_edges > 0:
        k_taken = int(np.searchsorted(cum_dc, rem, side="right"))
        used = cum_dc[k_taken - 1].item() if k_taken > 0 else 0
        if k_taken > 0:
            lp_damage += float(idx.cum_dd[k_taken - 1])
        leftover = rem - used
        if leftover > 0 and k_taken < n_edges:
            split_group = int(idx.edge_g_idx[k_taken])
            split_edge = int(idx.edge_e_idx[k_taken])
            lp_damage += (float(leftover) / float(edge_dc[k_taken])) * float(
                idx.edge_dd[k_taken]
            )

    pareto_idx_arr = np.zeros(n_groups, dtype=np.int32)
    if k_taken > 0:
        np.maximum.at(
            pareto_idx_arr,
            idx.edge_g_idx[:k_taken],
            idx.edge_next_p_idx[:k_taken],
        )

    if split_group is not None:
        cur_cost = p_cost[rows, pareto_idx_arr].sum().item()
        slack_avail = _fill_pareto_slack(
            rows,
            pareto_idx_arr,
            p_cost,
            p_dmg,
            idx.p_len,
            next_dc,
            b_target - cur_cost,
            gids,
        )

        # Check rounding split_group UP to next hull vertex paired with 1 cheapest downgrade.
        up_p = int(idx.hull_p[split_group, split_edge + 1])
        cur_split_p = int(pareto_idx_arr[split_group])
        k_prev = p_dmg.shape[1] - 1
        if up_p > cur_split_p and k_prev > 0 and int(pareto_idx_arr.max()) > 0:
            d_gain_up = float(
                p_dmg[split_group, cur_split_p] - p_dmg[split_group, up_p]
            )
            slack_used = int(slack_avail) if use_i64 else float(slack_avail)
            need = (
                p_cost[split_group, up_p].item()
                - p_cost[split_group, cur_split_p].item()
                - slack_used
            )
            if need > 0:
                valid_dn = (
                    np.arange(k_prev, dtype=np.int32)[None, :] < pareto_idx_arr[:, None]
                )
                valid_dn[split_group, :] = False
                saved_ok = (
                    p_cost[rows, pareto_idx_arr][:, None] - p_cost[:, :-1]
                ) >= need
                feas_dn = valid_dn & saved_ok
                if np.any(feas_dn):
                    d_loss_mat = np.where(
                        feas_dn,
                        p_dmg[:, :-1] - p_dmg[rows, pareto_idx_arr][:, None],
                        np.inf,
                    )
                    best_i, best_j = divmod(int(np.argmin(d_loss_mat)), k_prev)
                    best_loss = float(d_loss_mat[best_i, best_j])
                    cur_total_d = float(p_dmg[rows, pareto_idx_arr].sum())
                    if (
                        best_loss < d_gain_up
                        and (cur_total_d - d_gain_up + best_loss) < cur_total_d
                    ):
                        pareto_idx_arr[split_group] = up_p
                        pareto_idx_arr[best_i] = best_j

    upper_bound = float(p_dmg[rows, pareto_idx_arr].sum())
    chosen_codes = idx.p_choice_code[rows, pareto_idx_arr]
    uid_arr = np.asarray(table._unique_choice_ids, dtype=object)
    choices = dict(zip(gids, uid_arr[chosen_codes].tolist(), strict=True))
    cnts = np.bincount(
        chosen_codes,
        weights=table._member_counts,
        minlength=len(table._unique_choice_ids),
    )
    choice_hist = {
        cid: int(c)
        for cid, c in zip(table._unique_choice_ids, cnts.tolist(), strict=True)
        if c > 0
    }

    chosen_fidx = idx.p_flat_idx[rows, pareto_idx_arr]
    achieved = {}
    for k_col in table.cost_units:
        col_sel = table._flat_costs[k_col][chosen_fidx]
        if k_col in table._safe_int64_cost_keys:
            achieved[k_col] = float(int(np.rint(col_sel).astype(np.int64).sum()))
        elif k_col in table._integral_cost_keys:
            achieved[k_col] = float(sum(round(v) for v in col_sel.tolist()))
        else:
            achieved[k_col] = float(col_sel.sum())

    s_val = (
        float(b_target - int(p_cost[rows, pareto_idx_arr].sum()))
        if use_i64
        else (float(b_val) - achieved[cost_key])
    )
    slack = {cost_key: s_val}
    scale = max(abs(float(b_val)), 1.0)
    binding = (cost_key,) if abs(s_val) <= 1e-3 * scale else ()

    lower_bound = (
        upper_bound
        if split_group is None
        else max(0.0, min(float(lp_damage), upper_bound))
    )
    gap = _optimality_gap(lower_bound, upper_bound)
    status: AllocationStatus = "optimal" if gap == 0.0 else "feasible"
    stop_reason = "lp_vertex_exact" if gap == 0.0 else "lp_hull_rounded"

    return _trusted_allocation_result(
        choices=choices,
        report=AllocationReport(
            status=status,
            stop_reason=stop_reason,
            elapsed_seconds=time.perf_counter() - t0,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            optimality_gap=gap,
            min_achievable_costs=min_costs,
            max_achievable_costs=max_costs,
            target_budgets={cost_key: b_val},
            achieved_budgets=achieved,
            exact_budget_slack=slack,
            binding_budgets=binding,
            pruned_dominated_count=idx.pruned_dominated,
            choice_histogram=choice_hist,
        ),
    )


# ---------------------------------------------------------------------------
# Lazy-SciPy Normalized Multi-Budget MILP Allocator
# ---------------------------------------------------------------------------


def _prune_multi_cost_dominated(
    candidates: Sequence[CandidateScore], budget_keys: tuple[str, ...]
) -> tuple[list[CandidateScore], int]:
    surviving: list[CandidateScore] = []
    pruned = 0
    for b in candidates:
        dominated = False
        for a in candidates:
            if a is b:
                continue
            if a.damage <= b.damage and all(
                a.costs[k] <= b.costs[k] for k in budget_keys
            ):
                strictly_better = a.damage < b.damage or any(
                    a.costs[k] < b.costs[k] for k in budget_keys
                )
                if strictly_better or a.choice_id < b.choice_id:
                    dominated = True
                    break
        if dominated:
            pruned += 1
        else:
            surviving.append(b)
    surviving.sort(
        key=lambda c: (tuple(c.costs[k] for k in budget_keys), c.damage, c.choice_id)
    )
    return surviving, pruned


def _exact_budget_overshoots(
    table: SensitivityTable,
    selected: Sequence[CandidateScore],
    budgets: Mapping[str, float],
) -> dict[str, float]:
    overshoots: dict[str, float] = {}
    int_keys = table._integral_cost_keys
    for k, b_val in budgets.items():
        bf = float(b_val)
        if k in int_keys:
            ach_int = sum(round(c.costs[k]) for c in selected)
            if bf.is_integer():
                diff_int = ach_int - round(bf)
                if diff_int > 0:
                    overshoots[k] = float(diff_int)
            else:
                limit_int = math.floor(bf)
                if ach_int > limit_int:
                    overshoots[k] = float(ach_int - limit_int) - (bf - float(limit_int))
        else:
            ach_flt = sum(c.costs[k] for c in selected)
            diff_flt = ach_flt - bf
            if diff_flt > 0.0:
                overshoots[k] = diff_flt
    return overshoots


def _greedy_downgrade_repair(
    table: SensitivityTable,
    group_cands: Sequence[Sequence[CandidateScore]],
    init_indices: Sequence[int],
    budgets: Mapping[str, float],
) -> list[int] | None:
    cur_idx = list(init_indices)
    n_groups = len(table.groups)
    int_keys = table._integral_cost_keys
    while True:
        cur_sel = [group_cands[i][cur_idx[i]] for i in range(n_groups)]
        overs = _exact_budget_overshoots(table, cur_sel, budgets)
        if not overs:
            return cur_idx

        multi_overs = len(overs) > 1
        cur_totals_int = {
            k: sum(round(c.costs[k]) for c in cur_sel) for k in budgets if k in int_keys
        }
        cur_totals_flt = {
            k: sum(c.costs[k] for c in cur_sel) for k in budgets if k not in int_keys
        }

        best_move: tuple[float, str, str, int, int] | None = None
        for i, g in enumerate(table.groups):
            c_cur = cur_sel[i]
            for j, c_alt in enumerate(group_cands[i]):
                if j == cur_idx[i]:
                    continue
                saved_total = 0.0
                worsens_any = False
                for k, b_val in budgets.items():
                    bf = float(b_val)
                    if k in int_keys:
                        delta_int = round(c_alt.costs[k]) - round(c_cur.costs[k])
                        delta_k = float(delta_int)
                        limit_int = round(bf) if bf.is_integer() else math.floor(bf)
                        new_tot_ok = (cur_totals_int[k] + delta_int) <= limit_int
                    else:
                        delta_k = c_alt.costs[k] - c_cur.costs[k]
                        new_tot_ok = (cur_totals_flt[k] + delta_k) <= bf

                    if k in overs:
                        if delta_k > 0.0:
                            worsens_any = True
                            break
                        if delta_k < 0.0:
                            saved_k = min(-delta_k, overs[k])
                            saved_total += (
                                saved_k / max(overs[k], 1e-12)
                                if multi_overs
                                else saved_k
                            )
                    elif not new_tot_ok:
                        worsens_any = True
                        break

                if worsens_any or saved_total <= 0.0:
                    continue
                delta_damage = max(0.0, c_alt.damage - c_cur.damage)
                ratio = delta_damage / max(saved_total, 1e-12)
                key = (ratio, g.group_id, c_alt.choice_id, i, j)
                if best_move is None or key < best_move:
                    best_move = key

        if best_move is None:
            return None
        cur_idx[best_move[3]] = best_move[4]


def allocate_milp(
    table: SensitivityTable,
    *,
    budgets: Mapping[str, float],
    time_limit: float = 60.0,
    mip_rel_gap: float = 1e-4,
) -> AllocationResult:
    """Normalized multi-budget exact MILP allocator via lazy ``scipy.optimize.milp`` (``lignax[milp]``)."""
    t0 = time.perf_counter()
    try:
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import csc_matrix
    except ImportError as exc:
        msg = (
            "allocate_milp requires SciPy. Install the optional extra via "
            "`pip install 'lignax[milp]'` or use `lignax.allocate.allocate_lp_hull` "
            "for zero-SciPy single-budget allocation."
        )
        raise ImportError(msg) from exc

    if not isinstance(table, SensitivityTable):
        msg = f"table must be a SensitivityTable, got {type(table).__name__}"
        raise TypeError(msg)
    if not isinstance(budgets, Mapping) or len(budgets) == 0:
        msg = "budgets must be a non-empty Mapping[str, float]"
        raise ValueError(msg)
    clean_budgets: dict[str, float] = {}
    for k, v in budgets.items():
        if type(k) is not str or k not in table.cost_units:
            msg = f"Unknown budget key {k!r}; available: {sorted(table.cost_units)}"
            raise ValueError(msg)
        clean_budgets[k] = _require_finite_float(v, f"budgets[{k!r}]")
    _require_positive_finite_float(time_limit, "time_limit")
    _require_nonneg_finite_float(mip_rel_gap, "mip_rel_gap")

    min_costs, max_costs = _table_cost_bounds(table)
    budget_keys = tuple(sorted(clean_budgets.keys()))

    for k in budget_keys:
        b_val = clean_budgets[k]
        if k in table._integral_cost_keys:
            limit_int = round(b_val) if float(b_val).is_integer() else math.floor(b_val)
            below = limit_int < table._min_int_costs[k]
        else:
            below = b_val < min_costs[k]
        if below:
            pruned_tmp = sum(
                _prune_multi_cost_dominated(g.candidates, budget_keys)[1]
                for g in table.groups
            )
            return _infeasible_result(
                "budget_below_minimum",
                t0=t0,
                min_costs=min_costs,
                max_costs=max_costs,
                target_budgets=clean_budgets,
                pruned_dominated=pruned_tmp,
            )

    group_cands: list[list[CandidateScore]] = []
    group_slices: list[slice] = []
    pruned_dominated = 0
    offset = 0
    for g in table.groups:
        surviving, pr = _prune_multi_cost_dominated(g.candidates, budget_keys)
        group_cands.append(surviving)
        group_slices.append(slice(offset, offset + len(surviving)))
        offset += len(surviving)
        pruned_dominated += pr

    n_vars = offset
    n_groups = len(table.groups)
    n_budgets = len(budget_keys)

    c_raw = np.array(
        [cand.damage for cands in group_cands for cand in cands], dtype=np.float64
    )
    c_max = float(np.max(np.abs(c_raw)))
    c_scale = c_max if c_max > 0.0 else 1.0
    c_norm = c_raw / c_scale

    # Sparse constraint matrix: rows 0..n_groups-1 are sum_j x_{g,j} == 1; rows n_groups.. are normalized budgets.
    rows_idx: list[int] = []
    cols_idx: list[int] = []
    vals_data: list[float] = []

    for g_idx, sl in enumerate(group_slices):
        for col in range(sl.start, sl.stop):
            rows_idx.append(g_idx)
            cols_idx.append(col)
            vals_data.append(1.0)

    row_scales: dict[str, float] = {}
    for b_idx, k in enumerate(budget_keys):
        row_vec = np.array(
            [cand.costs[k] for cands in group_cands for cand in cands],
            dtype=np.float64,
        )
        row_max = float(np.max(np.abs(row_vec)))
        scale_k = max(abs(clean_budgets[k]), row_max)
        if scale_k == 0.0:
            scale_k = 1.0
        row_scales[k] = scale_k
        norm_vec = row_vec / scale_k
        r_num = n_groups + b_idx
        nz_cols = np.nonzero(norm_vec)[0]
        for col in nz_cols:
            rows_idx.append(r_num)
            cols_idx.append(int(col))
            vals_data.append(float(norm_vec[col]))

    a_mat = csc_matrix(
        (vals_data, (rows_idx, cols_idx)),
        shape=(n_groups + n_budgets, n_vars),
        dtype=np.float64,
    )
    integrality = np.ones((n_vars,), dtype=np.uint8)
    bounds = Bounds(
        np.zeros((n_vars,), dtype=np.float64), np.ones((n_vars,), dtype=np.float64)
    )

    def _run_highs(rhs_budgets: Mapping[str, float], limit_sec: float) -> Any:
        lb = np.concatenate(
            [
                np.ones((n_groups,), dtype=np.float64),
                np.full((n_budgets,), -np.inf, dtype=np.float64),
            ]
        )
        ub = np.concatenate(
            [
                np.ones((n_groups,), dtype=np.float64),
                np.array(
                    [rhs_budgets[k] / row_scales[k] for k in budget_keys],
                    dtype=np.float64,
                ),
            ]
        )
        constraint = LinearConstraint(a_mat, lb, ub)
        opts_tight: dict[str, Any] = {
            "disp": False,
            "time_limit": max(0.05, float(limit_sec)),
            "mip_rel_gap": float(mip_rel_gap),
            "mip_abs_gap": 0.0,
            "primal_feasibility_tolerance": 1e-9,
            "mip_feasibility_tolerance": 1e-9,
        }
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="Unrecognized options detected:",
                    category=RuntimeWarning,
                )
                return milp(
                    c=c_norm,
                    integrality=integrality,
                    bounds=bounds,
                    constraints=constraint,
                    options=opts_tight,
                )
        except Exception:  # noqa: BLE001
            opts_basic: dict[str, Any] = {
                "disp": False,
                "time_limit": max(0.05, float(limit_sec)),
                "mip_rel_gap": float(mip_rel_gap),
            }
            return milp(
                c=c_norm,
                integrality=integrality,
                bounds=bounds,
                constraints=constraint,
                options=opts_basic,
            )

    res1 = _run_highs(clean_budgets, float(time_limit))
    if res1.x is None or len(res1.x) != n_vars:
        stop_r = "time_limit_no_solution" if res1.status == 1 else "milp_infeasible"
        return _infeasible_result(
            stop_r,
            t0=t0,
            min_costs=min_costs,
            max_costs=max_costs,
            target_budgets=clean_budgets,
            pruned_dominated=pruned_dominated,
        )

    dual_raw = getattr(res1, "mip_dual_bound", None)
    lp_dual_bound: float | None = (
        max(0.0, float(dual_raw) * c_scale)
        if (dual_raw is not None and math.isfinite(float(dual_raw)))
        else 0.0
    )

    sel_indices = [int(np.argmax(res1.x[sl])) for sl in group_slices]
    selected = [group_cands[i][sel_indices[i]] for i in range(n_groups)]
    overs = _exact_budget_overshoots(table, selected, clean_budgets)
    active_res = res1
    repaired = False

    if overs:
        # Pass-2 tightened re-solve within remaining time_limit.
        rem_time = max(0.05, float(time_limit) - (time.perf_counter() - t0))
        tight_budgets = dict(clean_budgets)
        for k, delta_k in overs.items():
            margin_k = max(abs(clean_budgets[k]) * 1e-9, 1.0)
            floor_k = (
                _f64_at_least_int(table._min_int_costs[k])
                if k in table._integral_cost_keys
                else min_costs[k]
            )
            tight_budgets[k] = max(floor_k, clean_budgets[k] - max(delta_k, margin_k))
        res2 = _run_highs(tight_budgets, rem_time)
        if res2.x is not None and len(res2.x) == n_vars:
            idx2 = [int(np.argmax(res2.x[sl])) for sl in group_slices]
            sel2 = [group_cands[i][idx2[i]] for i in range(n_groups)]
            overs2 = _exact_budget_overshoots(table, sel2, clean_budgets)
            if not overs2:
                sel_indices = idx2
                selected = sel2
                active_res = res2
                overs = {}
            else:
                rel1 = sum(
                    v / max(abs(clean_budgets[k]), 1.0) for k, v in overs.items()
                )
                rel2 = sum(
                    v / max(abs(clean_budgets[k]), 1.0) for k, v in overs2.items()
                )
                if rel2 <= rel1:
                    sel_indices = idx2
                    selected = sel2
                    overs = overs2

    if overs:
        repaired_idx = _greedy_downgrade_repair(
            table, group_cands, sel_indices, clean_budgets
        )
        if repaired_idx is None:
            return _infeasible_result(
                "tolerance_overshoot_unrepairable",
                t0=t0,
                min_costs=min_costs,
                max_costs=max_costs,
                target_budgets=clean_budgets,
                pruned_dominated=pruned_dominated,
            )
        sel_indices = repaired_idx
        selected = [group_cands[i][sel_indices[i]] for i in range(n_groups)]
        repaired = True

    choices, upper_bound, achieved, slack, binding, choice_hist = _summarize_assignment(
        table, selected, clean_budgets
    )
    assert lp_dual_bound is not None
    lower_bound = min(lp_dual_bound, upper_bound)
    gap = _optimality_gap(lower_bound, upper_bound)

    if active_res.status == 1:
        status: AllocationStatus = "feasible_time_limit"
        stop_reason = "highs_time_limit"
    elif not repaired and (
        active_res.status == 0 and gap <= max(float(mip_rel_gap), 1e-9)
    ):
        status = "optimal"
        stop_reason = "highs_optimal"
    else:
        status = "optimal" if gap == 0.0 else "feasible"
        stop_reason = "greedy_overshoot_repaired" if repaired else "highs_feasible"

    return AllocationResult(
        choices=choices,
        report=AllocationReport(
            status=status,
            stop_reason=stop_reason,
            elapsed_seconds=time.perf_counter() - t0,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            optimality_gap=gap,
            min_achievable_costs=min_costs,
            max_achievable_costs=max_costs,
            target_budgets=clean_budgets,
            achieved_budgets=achieved,
            exact_budget_slack=slack,
            binding_budgets=binding,
            pruned_dominated_count=pruned_dominated,
            choice_histogram=choice_hist,
        ),
    )


# ---------------------------------------------------------------------------
# External Pareto Budget Bisection
# ---------------------------------------------------------------------------


def bisect_budget(
    table: SensitivityTable,
    eval_fn: Callable[[AllocationResult], bool],
    *,
    cost_key: str = "storage_bits",
    allocator: Literal["lp_hull", "milp"] = "lp_hull",
    max_evals: int = 12,
    rel_tol: float = 1e-3,
    min_budget: float | None = None,
    max_budget: float | None = None,
    secondary_budgets: Mapping[str, float] | None = None,
    **allocator_kwargs: Any,
) -> AllocationResult:
    """Binary search over ``[min_budget, max_budget]`` finding the smallest budget passing ``eval_fn``."""
    t0 = time.perf_counter()
    if not isinstance(table, SensitivityTable):
        msg = f"table must be a SensitivityTable, got {type(table).__name__}"
        raise TypeError(msg)
    if not callable(eval_fn):
        msg = "eval_fn must be callable"
        raise TypeError(msg)
    if type(cost_key) is not str or cost_key not in table.cost_units:
        msg = f"Unknown cost_key {cost_key!r}; available: {sorted(table.cost_units)}"
        raise ValueError(msg)
    if allocator not in ("lp_hull", "milp"):
        msg = f"allocator must be 'lp_hull' or 'milp', got {allocator!r}"
        raise ValueError(msg)
    if secondary_budgets is not None:
        if not isinstance(secondary_budgets, Mapping):
            msg = f"secondary_budgets must be a Mapping[str, float] or None, got {type(secondary_budgets).__name__}"
            raise TypeError(msg)
        if allocator == "lp_hull" and len(secondary_budgets) > 0:
            msg = "secondary_budgets requires allocator='milp'"
            raise ValueError(msg)
        sec_budgets: dict[str, float] = {}
        for k, v in secondary_budgets.items():
            if type(k) is not str or k not in table.cost_units:
                msg = f"Unknown secondary_budgets key {k!r}; available: {sorted(table.cost_units)}"
                raise ValueError(msg)
            if k == cost_key:
                msg = f"secondary_budgets cannot contain the primary bisected cost_key {cost_key!r}"
                raise ValueError(msg)
            sec_budgets[k] = _require_finite_float(v, f"secondary_budgets[{k!r}]")
    else:
        sec_budgets = {}

    if type(max_evals) is not int or max_evals < 1:
        msg = f"max_evals must be a positive int, got {max_evals!r}"
        raise ValueError(msg)
    if (
        isinstance(rel_tol, bool)
        or not isinstance(rel_tol, (int, float))
        or not math.isfinite(rel_tol)
        or not (0.0 < float(rel_tol) < 1.0)
    ):
        msg = f"rel_tol must satisfy 0.0 < rel_tol < 1.0, got {rel_tol!r}"
        raise ValueError(msg)

    min_costs, max_costs = _table_cost_bounds(table)
    is_int_col = cost_key in table._integral_cost_keys
    default_lo = (
        _f64_at_least_int(table._min_int_costs[cost_key])
        if is_int_col
        else min_costs[cost_key]
    )
    default_hi = (
        _f64_at_least_int(table._max_int_costs[cost_key])
        if is_int_col
        else max_costs[cost_key]
    )
    lo = (
        default_lo
        if min_budget is None
        else _require_finite_float(min_budget, "min_budget")
    )
    hi = (
        default_hi
        if max_budget is None
        else _require_finite_float(max_budget, "max_budget")
    )
    if lo > hi:
        msg = f"min_budget ({lo}) must be <= max_budget ({hi})"
        raise ValueError(msg)

    eval_cache: dict[tuple[tuple[str, str], ...], bool] = {}
    eval_count = 0
    history: list[dict[str, Any]] = []

    def _solve_at(b: float) -> AllocationResult:
        if allocator == "lp_hull":
            return allocate_lp_hull(
                table, budget=b, cost_key=cost_key, **allocator_kwargs
            )
        return allocate_milp(
            table,
            budgets={cost_key: b, **sec_budgets},
            **allocator_kwargs,
        )

    def _evaluate(b: float, res: AllocationResult) -> bool:
        nonlocal eval_count
        if res.report.status == "infeasible":
            history.append(
                {
                    "budget": float(b),
                    "passed": False,
                    "cached": False,
                    "status": "infeasible",
                }
            )
            return False
        sig = tuple(sorted(res.choices.items()))
        ach_map = res.report.achieved_budgets
        ach_cost = ach_map[cost_key] if ach_map is not None else None
        if sig in eval_cache:
            passed = eval_cache[sig]
            history.append(
                {
                    "budget": float(b),
                    "passed": passed,
                    "cached": True,
                    "achieved_cost": ach_cost,
                    "upper_bound": res.report.upper_bound,
                }
            )
            return passed
        eval_count += 1
        passed = bool(eval_fn(res))
        eval_cache[sig] = passed
        history.append(
            {
                "budget": float(b),
                "passed": passed,
                "cached": False,
                "achieved_cost": ach_cost,
                "upper_bound": res.report.upper_bound,
            }
        )
        return passed

    res_hi = _solve_at(hi)
    if not _evaluate(hi, res_hi):
        stop_r = (
            res_hi.report.stop_reason
            if res_hi.report.status == "infeasible"
            else "max_budget_failed_eval"
        )
        return _infeasible_result(
            stop_r,
            t0=t0,
            min_costs=min_costs,
            max_costs=max_costs,
            target_budgets={cost_key: hi, **sec_budgets},
            pruned_dominated=res_hi.report.pruned_dominated_count,
            eval_count=eval_count,
            eval_history=tuple(history),
        )

    best_res = res_hi
    if eval_count < max_evals and hi > lo:
        res_lo = _solve_at(lo)
        if _evaluate(lo, res_lo):
            return AllocationResult(
                choices=res_lo.choices,
                report=replace(
                    res_lo.report,
                    elapsed_seconds=time.perf_counter() - t0,
                    eval_count=eval_count,
                    eval_history=tuple(history),
                ),
            )

    while (hi - lo) / max(abs(hi), 1.0) > float(rel_tol) and eval_count < max_evals:
        mid = 0.5 * (lo + hi)
        res_mid = _solve_at(mid)
        if _evaluate(mid, res_mid):
            best_res = res_mid
            hi = mid
        else:
            lo = mid

    tol_hit = (hi - lo) / max(abs(hi), 1.0) <= float(rel_tol)
    stop_reason = "rel_tol_reached" if tol_hit else "max_evals_reached"
    return AllocationResult(
        choices=best_res.choices,
        report=replace(
            best_res.report,
            status="tolerance_reached",
            stop_reason=stop_reason,
            elapsed_seconds=time.perf_counter() - t0,
            eval_count=eval_count,
            eval_history=tuple(history),
        ),
    )


__all__ = [
    "AllocationReport",
    "AllocationResult",
    "AllocationStatus",
    "CandidateScore",
    "GroupSensitivity",
    "SensitivityTable",
    "allocate_lp_hull",
    "allocate_milp",
    "bisect_budget",
    "budget_from_avg_bits",
    "budget_from_bytes",
    "candidate_storage_bits",
    "score_fisher_diagonal",
    "score_hessian_trace",
    "score_sse",
]
