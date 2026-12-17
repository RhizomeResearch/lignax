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
from lignax.qarray import QArray
from lignax.quantizer import FakeQuantized
from lignax.rounding import _check_real_floating
from lignax.spec import (
    Encoding,
    QSpec,
    _require_exact_keys,
    _strict_json_dumps,
    _strict_json_loads,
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


def _cost(value: Any, name: str, *, signed: bool = False) -> float:
    """Keep integral budgets and costs exact even beyond binary64's integer range."""
    if type(value) is int and abs(value) >= 1 << 53:
        if (not signed and value < 0) or abs(value) > float(np.finfo(np.float64).max):
            raise ValueError(f"{name} must be a finite cost in range")
        return value
    checked = _require_finite_float if signed else _require_nonneg_finite_float
    return checked(value, name)


def _cost_total(values: Sequence[float], *, integral: bool) -> float:
    if integral:
        return sum(map(round, values))
    return math.fsum(values)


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
            clean_costs[k] = _cost(v, f"CandidateScore.costs[{k!r}]")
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
    _integral_cost_keys: frozenset[str] = field(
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

        min_costs = {
            k: _cost_total(min_lists[k], integral=is_int_key[k]) for k in cost_keys
        }
        max_costs = {
            k: _cost_total(max_lists[k], integral=is_int_key[k]) for k in cost_keys
        }
        # The fast path has a bounded *sum*, so cumulative upgrade costs
        # also fit. Larger integral costs use Python integers throughout.
        columns = {}
        for k, values in flat_cost_lists.items():
            if not is_int_key[k]:
                columns[k] = np.asarray(values, dtype=np.float64)
            elif max_costs[k] <= np.iinfo(np.int64).max:
                columns[k] = np.asarray(values, dtype=np.int64)
            else:
                columns[k] = np.asarray(list(map(round, values)), dtype=object)

        object.__setattr__(self, "groups", groups_t)
        object.__setattr__(self, "_min_costs", min_costs)
        object.__setattr__(self, "_max_costs", max_costs)
        object.__setattr__(
            self,
            "_integral_cost_keys",
            frozenset(k for k, ok in is_int_key.items() if ok),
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
        object.__setattr__(self, "_flat_costs", columns)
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
    # Form the weighted residual first. Squaring a tiny or large error
    # directly can underflow or overflow before the diagonal rescales it.
    return jnp.sum((f_f32 * delta) * delta, dtype=jnp.float32)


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
    bits = _require_positive_finite_float(avg_bits, "avg_bits")
    return total_params * (round(bits) if bits.is_integer() else bits)


def budget_from_bytes(nbytes: float) -> float:
    """Convert a byte budget into bits."""
    size = _cost(nbytes, "nbytes")
    return (round(size) if size.is_integer() else size) * 8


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
        out[k] = _cost(v, f"{label}[{k!r}]", signed=allow_neg)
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


def _budget_slack(budget: float, cost: float) -> float:
    if budget.is_integer() and type(cost) is int:
        return round(budget) - cost
    return budget - cost


def _binding(slack: float, budget: float) -> bool:
    return abs(slack) <= 1e-3 * abs(budget)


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
    total_damage = math.fsum(c.damage for c in selected)
    for g, cand in zip(table.groups, selected, strict=True):
        cid = cand.choice_id
        choices[g.group_id] = cid
        choice_hist[cid] = choice_hist.get(cid, 0) + len(g.members)
    achieved = {
        k: _cost_total(
            [c.costs[k] for c in selected], integral=k in table._integral_cost_keys
        )
        for k in table.cost_units
    }
    slack = {k: _budget_slack(v, achieved[k]) for k, v in target_budgets.items()}
    binding = tuple(
        sorted(k for k, v in slack.items() if _binding(v, target_budgets[k]))
    )
    return (
        choices,
        total_damage,
        achieved,
        slack,
        binding,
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
    # Pareto points in group and increasing cost order. The flat layout
    # bounds space by the candidate count, even for very uneven groups.
    source: np.ndarray
    group: np.ndarray
    cost: np.ndarray
    damage: np.ndarray
    first: np.ndarray
    group_ids: tuple[str, ...]
    # Endpoints of the lower hull's upgrades in decreasing benefit/cost order.
    upgrades: np.ndarray
    cumulative: np.ndarray
    pruned_dominated: int


def _pareto_sources(
    table: SensitivityTable, costs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Sort by cost, damage and choice ID, keeping strict record lows per group."""
    groups = np.repeat(np.arange(len(table.groups)), table._cand_lens)
    damage = table._flat_damage
    order = np.arange(len(costs))
    same = groups[1:] == groups[:-1]
    if np.any(same & (costs[1:] <= costs[:-1])):
        ids = np.asarray(table._unique_choice_ids, dtype=object)
        rank = np.argsort(np.argsort(ids))
        order = np.lexsort((rank[table._flat_choice_codes], damage, costs, groups))

    # Prefix minima with a reset at each group boundary. Most sensitivity
    # tables are already Pareto ordered and need no scan.
    d = damage[order]
    if np.any(same & (d[1:] >= d[:-1])):
        best = d.copy()
        span = 1
        while span < int(table._cand_lens.max()):
            np.minimum(
                best[span:],
                best[:-span],
                out=best[span:],
                where=groups[span:] == groups[:-span],
            )
            span *= 2
        keep = np.r_[True, ~same | (d[1:] < best[:-1])]
        return order[keep], groups[keep]
    return order, groups


def _hull_edges(groups, cost, damage, group_ids):
    """Prune vertices on or above the chord between their two neighbours."""
    hull = np.arange(len(groups))
    while True:
        left, right = hull[:-1], hull[1:]
        same = groups[left] == groups[right]
        delta = cost[right] - cost[left]
        # Never divide across a boundary between groups.
        slope = (damage[right] - damage[left]) / np.where(same, delta, 1).astype(
            np.longdouble
        )
        remove = same[:-1] & same[1:] & (slope[:-1] >= slope[1:])
        if not remove.any():
            break
        hull = hull[np.r_[True, ~remove, True]]

    left, right, slope = left[same], right[same], slope[same]
    # Stable ties preserve the prerequisite upgrades in a group.
    order = np.argsort(slope, kind="stable")
    if np.any(slope[order[:-1]] == slope[order[1:]]):
        ids = np.asarray(group_ids, dtype=object)[groups[right]]
        order = np.lexsort((ids, slope))
    return left[order], right[order]


def _prefix_costs(cost, first, start, end):
    """Match the final cost summation at every searchable budget boundary."""
    if not np.issubdtype(cost.dtype, np.floating):
        return cost[first].sum() + np.cumsum(cost[end] - cost[start])

    # Binary floats share a power-of-two denominator. Accumulate their
    # integer numerators so e.g. 10,000 latency increments round just once.
    ratios = [float(value).as_integer_ratio() for value in cost]
    unit = max(d for _, d in ratios)
    ticks = np.asarray([n * (unit // d) for n, d in ratios], dtype=object)
    totals = ticks[first].sum() + np.cumsum(ticks[end] - ticks[start])
    return np.fromiter((total / unit for total in totals), dtype=np.float64)


def _get_hull_index(table: SensitivityTable, cost_key: str) -> _CompiledHullIndex:
    cached = table._hull_cache.get(cost_key)
    if cached is not None:
        return cached

    column = table._flat_costs[cost_key]
    source, group = _pareto_sources(table, column)
    first = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    cost = column[source]
    damage = table._flat_damage[source]
    start, end = _hull_edges(group, cost, damage, table._group_ids)
    cumulative = _prefix_costs(cost, first, start, end)
    compiled = _CompiledHullIndex(
        source=source,
        group=group,
        cost=cost,
        damage=damage,
        first=first,
        group_ids=table._group_ids,
        upgrades=end,
        cumulative=cumulative,
        pruned_dominated=len(column) - len(source),
    )
    table._hull_cache[cost_key] = compiled
    return compiled


def _fill_pareto_slack(
    idx: _CompiledHullIndex, chosen: np.ndarray, slack: float
) -> float:
    """Greedily spend remaining budget, including affordable non-hull choices."""
    cost, damage = idx.cost, idx.damage
    options = np.flatnonzero(np.arange(len(cost)) > chosen[idx.group])
    while len(options) and slack > 0:
        groups = idx.group[options]
        current = chosen[groups]
        extra = cost[options] - cost[current]
        fits = (extra > 0) & (extra <= slack)
        if not fits.any():
            break
        options, current, extra = options[fits], current[fits], extra[fits]
        rates = (damage[current] - damage[options]) / extra.astype(np.longdouble)
        best = np.flatnonzero(rates == rates.max())
        pick = best[0]
        if len(best) > 1:
            pick = min(best, key=lambda i: idx.group_ids[idx.group[options[i]]])
        target = options[pick]
        chosen[idx.group[target]] = target
        slack -= extra.item(pick)
    return slack


def _round_split(
    idx: _CompiledHullIndex, chosen: np.ndarray, target: int, slack: float
) -> None:
    """Try rounding the fractional group up in exchange for one downgrade."""
    slack = _fill_pareto_slack(idx, chosen, slack)
    cost, damage = idx.cost, idx.damage
    row = idx.group[target]
    current = chosen[row]
    if target <= current:
        return
    need = cost.item(target) - cost.item(current) - slack
    if need <= 0:
        chosen[row] = target
        return
    previous = chosen[idx.group]
    options = np.flatnonzero((idx.group != row) & (cost[previous] - cost >= need))
    if len(options):
        loss = damage[options] - damage[previous[options]]
        best = int(loss.argmin())
        if loss[best] < damage[current] - damage[target]:
            chosen[row] = target
            chosen[idx.group[options[best]]] = options[best]


def _sum_column(values: np.ndarray) -> float:
    if np.issubdtype(values.dtype, np.floating):
        return math.fsum(values)
    return int(values.sum())


def _sweep_hull(idx: _CompiledHullIndex, budget: float) -> tuple[np.ndarray, float]:
    taken = int(np.searchsorted(idx.cumulative, budget, side="right"))
    chosen = idx.first.copy()
    edges = idx.upgrades[:taken]
    np.maximum.at(chosen, idx.group[edges], edges)
    cost = idx.cost
    if np.issubdtype(cost.dtype, np.floating):
        slack = math.fsum([budget, *(-cost[chosen])])
    else:
        slack = _budget_slack(budget, int(cost[chosen].sum()))
    if taken == len(idx.upgrades) or slack <= 0:
        return chosen, math.fsum(idx.damage[chosen])

    # Sum direct vertex damages. Starting at the all-cheap solution and
    # subtracting upgrades loses tiny remaining errors on mixed scales.
    target = int(idx.upgrades[taken])
    row = idx.group[target]
    delta = cost.item(target) - cost.item(chosen[row])
    losses = idx.damage[chosen]
    losses[row] = (delta - slack) / delta * losses[row] + slack / delta * idx.damage[
        target
    ]
    lower = math.fsum(losses)
    rounded = chosen.copy()
    _round_split(idx, rounded, target, slack)
    # An exchange at the last representable bit of a fractional budget
    # can round upward. The preceding whole-edge prefix is always feasible.
    if np.issubdtype(cost.dtype, np.floating) and math.fsum(cost[rounded]) > budget:
        return chosen, lower
    return rounded, lower


def allocate_lp_hull(
    table: SensitivityTable,
    *,
    budget: float,
    cost_key: str = "storage_bits",
) -> AllocationResult:
    """Sinha-Zoltners single-budget LP relaxation and feasible discrete rounding."""
    t0 = time.perf_counter()
    if not isinstance(table, SensitivityTable):
        msg = f"table must be a SensitivityTable, got {type(table).__name__}"
        raise TypeError(msg)
    if type(cost_key) is not str or cost_key not in table.cost_units:
        msg = f"Unknown cost_key {cost_key!r}; available: {sorted(table.cost_units)}"
        raise ValueError(msg)
    budget = _cost(budget, "budget", signed=True)
    if cost_key in table._integral_cost_keys and budget.is_integer():
        budget = round(budget)
    min_costs, max_costs = _table_cost_bounds(table)
    idx = _get_hull_index(table, cost_key)
    if budget < min_costs[cost_key]:
        return _infeasible_result(
            "budget_below_minimum",
            t0=t0,
            min_costs=min_costs,
            max_costs=max_costs,
            target_budgets={cost_key: budget},
            pruned_dominated=idx.pruned_dominated,
        )

    chosen, lp_damage = _sweep_hull(idx, budget)
    upper_bound = math.fsum(idx.damage[chosen])
    selected = idx.source[chosen]
    chosen_codes = table._flat_choice_codes[selected]
    names = np.asarray(table._unique_choice_ids, dtype=object)[chosen_codes]
    choices = dict(zip(table._group_ids, names.tolist(), strict=True))
    counts = np.bincount(
        chosen_codes,
        weights=table._member_counts,
        minlength=len(table._unique_choice_ids),
    )
    choice_hist = {
        cid: int(c)
        for cid, c in zip(table._unique_choice_ids, counts.tolist(), strict=True)
        if c > 0
    }
    achieved = {
        k: _sum_column(column[selected]) for k, column in table._flat_costs.items()
    }
    slack = _budget_slack(budget, achieved[cost_key])
    assert slack >= 0
    lower_bound = max(0.0, min(lp_damage, upper_bound))
    gap = _optimality_gap(lower_bound, upper_bound)
    status: AllocationStatus = "optimal" if gap == 0.0 else "feasible"
    return _trusted_allocation_result(
        choices=choices,
        report=AllocationReport(
            status=status,
            stop_reason="lp_vertex_exact" if gap == 0.0 else "lp_hull_rounded",
            elapsed_seconds=time.perf_counter() - t0,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            optimality_gap=gap,
            min_achievable_costs=min_costs,
            max_achievable_costs=max_costs,
            target_budgets={cost_key: budget},
            achieved_budgets=achieved,
            exact_budget_slack={cost_key: slack},
            binding_budgets=(cost_key,) if _binding(slack, budget) else (),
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
    overshoots = {}
    for k, budget in budgets.items():
        total = _cost_total(
            [c.costs[k] for c in selected], integral=k in table._integral_cost_keys
        )
        slack = _budget_slack(budget, total)
        if slack < 0:
            overshoots[k] = -slack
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
            k: math.fsum(c.costs[k] for c in cur_sel)
            for k in budgets
            if k not in int_keys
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
                    if k in int_keys:
                        delta_int = round(c_alt.costs[k]) - round(c_cur.costs[k])
                        delta_k = float(delta_int)
                        limit_int = math.floor(b_val)
                        new_tot_ok = (cur_totals_int[k] + delta_int) <= limit_int
                    else:
                        delta_k = c_alt.costs[k] - c_cur.costs[k]
                        new_tot_ok = (cur_totals_flt[k] + delta_k) <= b_val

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


def _milp_objective(
    residual: np.ndarray, limit: float
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Scale live choices and relax differences below the solver's resolution."""
    allowed = residual <= limit
    costs, index = np.unique(np.where(allowed, residual, 0.0), return_inverse=True)
    scale = float(costs[-1]) or 1.0
    differences = np.diff(costs)
    refine = bool(np.any(differences <= scale * 1e-8))
    if refine:
        # Move small differences above the 1e-9 tolerances when possible.
        # A binary scale keeps the largest coefficient below 2**20
        # and avoids rounding a tied cost up when restoring the bound.
        scale = math.ldexp(1.0, math.frexp(scale)[1] - 20)
        # HiGHS may treat near-ties as equal yet include the higher cost in
        # its dual bound. Round each unresolved run down to its first value.
        costs[np.flatnonzero(differences <= scale * 1e-8) + 1] = 0.0
        np.maximum.accumulate(costs, out=costs)
    return (costs / scale)[index], allowed, scale, refine


def allocate_milp(
    table: SensitivityTable,
    *,
    budgets: Mapping[str, float],
    time_limit: float = 60.0,
    mip_rel_gap: float = 1e-4,
) -> AllocationResult:
    """Solve the multi-budget allocation with SciPy's MILP solver (``lignax[milp]``).

    Check ``result.report.status`` and the gap in original loss units. The
    solver can stop within ``mip_rel_gap`` without certifying optimality.
    A timed-out solve without a feasible incumbent raises ``TimeoutError``.
    """
    t0 = time.perf_counter()
    try:
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import csc_matrix, vstack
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
        clean_budgets[k] = _cost(v, f"budgets[{k!r}]", signed=True)
    _require_positive_finite_float(time_limit, "time_limit")
    _require_nonneg_finite_float(mip_rel_gap, "mip_rel_gap")

    min_costs, max_costs = _table_cost_bounds(table)
    budget_keys = tuple(sorted(clean_budgets.keys()))

    group_cands: list[list[CandidateScore]] = []
    pruned_dominated = 0
    for g in table.groups:
        surviving, pr = _prune_multi_cost_dominated(g.candidates, budget_keys)
        # An unaffordable choice can otherwise set the objective or cost
        # scale. Reserve every other group's unavoidable integer cost exactly.
        for key in budget_keys:
            cap = clean_budgets[key]
            if key in table._integral_cost_keys:
                floor = min(c.costs[key] for c in g.candidates)
                cap = math.floor(cap) - min_costs[key] + round(floor)
            surviving = [c for c in surviving if c.costs[key] <= cap]
        group_cands.append(surviving)
        pruned_dominated += pr

    def infeasible(reason: str) -> AllocationResult:
        return _infeasible_result(
            reason,
            t0=t0,
            min_costs=min_costs,
            max_costs=max_costs,
            target_budgets=clean_budgets,
            pruned_dominated=pruned_dominated,
        )

    if any(clean_budgets[k] < min_costs[k] for k in budget_keys):
        return infeasible("budget_below_minimum")
    if not all(group_cands):
        return infeasible("milp_infeasible")

    sizes = [len(candidates) for candidates in group_cands]
    n_vars = sum(sizes)
    n_groups = len(table.groups)
    n_budgets = len(budget_keys)

    # Each group contributes exactly one alternative. Remove its common
    # damage and cost before scaling. This keeps small upgrades visible even
    # when the unavoidable part of a budget exceeds binary64 precision.
    starts = np.cumsum([0, *sizes[:-1]])
    row_ids = np.repeat(np.arange(n_groups), sizes)
    damage = np.array([c.damage for group in group_cands for c in group])
    minima = np.minimum.reduceat(damage, starts)
    base_damage = math.fsum(minima)
    residual = damage - minima[row_ids]
    objective, allowed, scale, refine = _milp_objective(residual, math.inf)

    group_matrix = csc_matrix(
        (np.ones(n_vars), (row_ids, np.arange(n_vars))), shape=(n_groups, n_vars)
    )
    cost_rows, limits, row_scales = [], [], []
    for key in budget_keys:
        integral = key in table._integral_cost_keys
        increments = []
        floors = []
        for group in group_cands:
            costs = [c.costs[key] for c in group]
            if integral:
                costs = list(map(round, costs))
            floor = min(costs)
            floors.append(floor)
            increments.extend(cost - floor for cost in costs)
        row = np.asarray(increments, dtype=np.float64)
        remaining = _budget_slack(
            clean_budgets[key], _cost_total(floors, integral=integral)
        )
        if remaining < 0:
            return infeasible("milp_infeasible")
        row_scale = max(float(row.max()), float(remaining)) or 1.0
        cost_rows.append(row / row_scale)
        row_scales.append(row_scale)
        limits.append(remaining / row_scale)
    matrix = vstack((group_matrix, csc_matrix(np.stack(cost_rows))), format="csc")
    lower = np.concatenate((np.ones(n_groups), np.full(n_budgets, -np.inf)))
    integrality = np.ones(n_vars, dtype=np.uint8)

    def solve(rhs: list[float], seconds: float):
        upper = np.concatenate((np.ones(n_groups), rhs))
        options = {
            "time_limit": seconds,
            "mip_rel_gap": float(mip_rel_gap),
            "mip_abs_gap": 0.0,
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
            "mip_feasibility_tolerance": 1e-9,
        }
        with warnings.catch_warnings():
            # SciPy forwards the HiGHS-specific tolerances verbatim.
            warnings.filterwarnings(
                "ignore",
                message="Unrecognized options detected:",
                category=RuntimeWarning,
            )
            result = milp(
                c=objective,
                integrality=integrality,
                bounds=Bounds(0.0, allowed),
                constraints=LinearConstraint(matrix, lower, upper),
                options=options,
            )
        if result.status == 2 or (result.status == 1 and result.x is None):
            return result, None
        if result.status not in (0, 1) or result.x is None:
            raise RuntimeError(
                f"HiGHS failed to solve the allocation: {result.message}"
            )
        bits = np.rint(result.x)
        if (
            bits.shape != (n_vars,)
            or not np.allclose(bits, result.x, atol=1e-7, rtol=0)
            or not np.all((bits == 0) | ((bits == 1) & allowed))
            or not np.all(np.add.reduceat(bits, starts) == 1)
        ):
            raise RuntimeError("HiGHS returned an invalid assignment")
        return result, (np.flatnonzero(bits) - starts).tolist()

    def assignment(indices):
        return [group[i] for group, i in zip(group_cands, indices, strict=True)]

    def bound(result, scale):
        dual = result.mip_dual_bound
        if dual is None or not math.isfinite(dual):
            return base_damage
        return base_damage + max(0.0, float(dual) * scale)

    start_solve = time.perf_counter()
    result, indices = solve(limits, float(time_limit))
    if indices is None:
        if result.status == 1:
            raise TimeoutError(
                "HiGHS reached time_limit before finding a feasible allocation"
            )
        return infeasible("milp_infeasible")

    # A tightened retry's dual bound does not apply to the original budgets.
    lower_bound = bound(result, scale)
    timed_out = result.status == 1
    selected = assignment(indices)
    overs = _exact_budget_overshoots(table, selected, clean_budgets)
    remaining_time = float(time_limit) - (time.perf_counter() - start_solve)
    if overs and remaining_time > 0:
        tightened = limits.copy()
        for i, key in enumerate(budget_keys):
            if key in overs:
                # A one-unit margin may exceed the *entire* allowed latency.
                margin = 1.0 if key in table._integral_cost_keys else 0.0
                decrement = max(2e-9, max(overs[key], margin) / row_scales[i])
                tightened[i] = max(0.0, limits[i] - decrement)
        retry, alternative = solve(tightened, remaining_time)
        timed_out |= retry.status == 1
        if alternative is not None:
            candidates = assignment(alternative)
            if not _exact_budget_overshoots(table, candidates, clean_budgets):
                selected, overs = candidates, {}

    repaired = bool(overs)
    if repaired:
        repaired_idx = _greedy_downgrade_repair(
            table, group_cands, indices, clean_budgets
        )
        if repaired_idx is None:
            return infeasible("tolerance_overshoot_unrepairable")
        selected = assignment(repaired_idx)

    # No better assignment can contain a single residual larger than the
    # incumbent's total. Removing those choices restores resolution even
    # when the initial normalization underflowed. Keep the feasible incumbent
    # if refinement runs out of time or violates an unscaled budget.
    while refine and not timed_out:
        limit = math.fsum(c.damage - m for c, m in zip(selected, minima, strict=True))
        if limit == 0 or not np.any(allowed & (residual > limit)):
            break
        remaining_time = float(time_limit) - (time.perf_counter() - start_solve)
        if remaining_time <= 0:
            timed_out = True
            break
        objective, allowed, scale, refine = _milp_objective(residual, limit)
        refined, alternative = solve(limits, remaining_time)
        timed_out = refined.status == 1
        if alternative is None:
            break
        lower_bound = max(lower_bound, bound(refined, scale))
        candidates = assignment(alternative)
        if _exact_budget_overshoots(table, candidates, clean_budgets):
            break
        if math.fsum(residual[starts + alternative]) < limit:
            selected, repaired = candidates, False

    choices, upper_bound, achieved, slack, binding, choice_hist = _summarize_assignment(
        table, selected, clean_budgets
    )
    lower_bound = min(lower_bound, upper_bound)
    gap = _optimality_gap(lower_bound, upper_bound)

    if timed_out:
        status: AllocationStatus = "feasible_time_limit"
        stop_reason = "highs_time_limit"
    else:
        # mip_rel_gap controls when HiGHS may stop. A positive gap still
        # leaves the returned assignment uncertified in original units.
        status = "optimal" if gap == 0.0 else "feasible"
        stop_reason = "greedy_overshoot_repaired" if repaired else f"highs_{status}"

    return AllocationResult(
        choices=choices,
        report=AllocationReport(
            status=status,
            stop_reason=stop_reason,
            elapsed_seconds=time.perf_counter() - t0,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            # A finite incumbent over a zero bound can overflow the ratio.
            optimality_gap=gap if math.isfinite(gap) else None,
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
            sec_budgets[k] = _cost(v, f"secondary_budgets[{k!r}]", signed=True)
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
    lo = (
        min_costs[cost_key]
        if min_budget is None
        else _cost(min_budget, "min_budget", signed=True)
    )
    hi = (
        max_costs[cost_key]
        if max_budget is None
        else _cost(max_budget, "max_budget", signed=True)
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
                    "budget": b,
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
                    "budget": b,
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
                "budget": b,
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

    while hi - lo > abs(hi) * rel_tol and eval_count < max_evals:
        if (
            cost_key in table._integral_cost_keys
            and lo.is_integer()
            and hi.is_integer()
        ):
            mid = (round(lo) + round(hi)) // 2
        else:
            mid = lo * 0.5 + hi * 0.5
        # A cached assignment doesn't consume an evaluation. Stop when no
        # candidate budget lies strictly between the endpoints.
        if not lo < mid < hi:
            stop_reason = "budget_resolution_reached"
            break
        res_mid = _solve_at(mid)
        if _evaluate(mid, res_mid):
            best_res = res_mid
            hi = mid
        else:
            lo = mid

    else:
        stop_reason = (
            "rel_tol_reached" if hi - lo <= abs(hi) * rel_tol else "max_evals_reached"
        )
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
