"""Authoring QuantPlan selectors, declarative predicates, PlanManifest JSON, and audit reports."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import hashlib
import importlib.metadata
import json
import math
from typing import TYPE_CHECKING, Any

import jax
import jax.core
import jax.numpy as jnp
import numpy as np

from lignax.errors import PlanCompatibilityError
from lignax.paths import iter_tree_leaves, map_tree_leaves, match_glob
from lignax.qarray import QArray
from lignax.quantizer import (
    DynamicQuantizer,
    FakeQuantized,
    LearnedQuantizer,
    StaticQuantizer,
)
from lignax.spec import (
    Encoding,
    QSpec,
    normalize_float_dtype_name,
    storage_bits,
)

if TYPE_CHECKING:
    from jax.typing import DTypeLike

_MAX_MANIFEST_ENTRIES = 100_000
_MAX_PLAN_RULES = 1_000
_MAX_PREDICATE_DEPTH = 32


def _default_lignax_version() -> str:
    return importlib.metadata.version("lignax")


def _cls_qualname(cls: type[Any]) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _require_exact_keys(d: Any, expected: set[str], label: str) -> dict[str, Any]:
    if not isinstance(d, dict) or set(d.keys()) != expected:
        got = sorted(d.keys()) if isinstance(d, dict) else type(d).__name__
        msg = f"Invalid {label} keys: expected {sorted(expected)}, got {got}"
        raise ValueError(msg)
    return d


def _require_nonneg_int(val: Any, name: str) -> int:
    if type(val) is not int or val < 0:
        msg = f"{name} must be a non-negative int, got {val!r}"
        raise ValueError(msg)
    return val


def _require_nonempty_str(val: Any, name: str) -> str:
    if type(val) is not str or not val:
        msg = f"{name} must be a non-empty str, got {val!r}"
        raise ValueError(msg)
    return val


def _ancestors_match_qualname(ancestors: tuple[Any, ...], qualname: str) -> bool:
    for anc in ancestors:
        for base in type(anc).__mro__:
            if _cls_qualname(base) == qualname:
                return True
    return False


# ---------------------------------------------------------------------------
# Declarative leaf predicates and combinators
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Pattern:
    """Segment-aware glob predicate over canonical leaf paths."""

    glob: str

    def __post_init__(self) -> None:
        if type(self.glob) is not str:
            msg = f"Pattern.glob must be a str, got {type(self.glob).__name__}"
            raise ValueError(msg)

    def matches(
        self, path: str, shape: tuple[int, ...], ancestors: tuple[Any, ...]
    ) -> bool:
        del shape, ancestors
        return match_glob(path, self.glob)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "pattern", "glob": self.glob}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Pattern:
        pred = _predicate_from_dict(d, _depth=0)
        if not isinstance(pred, cls):
            msg = f"Expected Pattern descriptor (kind='pattern'), got {type(pred).__name__}"
            raise ValueError(msg)  # noqa: TRY004
        return pred


@dataclass(frozen=True)
class TypeQualname:
    """MRO qualname predicate over enclosing PyTree ancestors (no dynamic imports)."""

    qualname: str

    def __post_init__(self) -> None:
        _require_nonempty_str(self.qualname, "TypeQualname.qualname")

    def matches(
        self, path: str, shape: tuple[int, ...], ancestors: tuple[Any, ...]
    ) -> bool:
        del path, shape
        return _ancestors_match_qualname(ancestors, self.qualname)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "type_qualname", "qualname": self.qualname}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TypeQualname:
        pred = _predicate_from_dict(d, _depth=0)
        if not isinstance(pred, cls):
            msg = f"Expected TypeQualname descriptor (kind='type_qualname'), got {type(pred).__name__}"
            raise ValueError(msg)  # noqa: TRY004
        return pred


@dataclass(frozen=True)
class MinNdim:
    """Minimum tensor rank predicate."""

    value: int

    def __post_init__(self) -> None:
        _require_nonneg_int(self.value, "MinNdim.value")

    def matches(
        self, path: str, shape: tuple[int, ...], ancestors: tuple[Any, ...]
    ) -> bool:
        del path, ancestors
        return len(shape) >= self.value

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "min_ndim", "value": self.value}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MinNdim:
        pred = _predicate_from_dict(d, _depth=0)
        if not isinstance(pred, cls):
            msg = f"Expected MinNdim descriptor (kind='min_ndim'), got {type(pred).__name__}"
            raise ValueError(msg)  # noqa: TRY004
        return pred


@dataclass(frozen=True)
class MaxNdim:
    """Maximum tensor rank predicate."""

    value: int

    def __post_init__(self) -> None:
        _require_nonneg_int(self.value, "MaxNdim.value")

    def matches(
        self, path: str, shape: tuple[int, ...], ancestors: tuple[Any, ...]
    ) -> bool:
        del path, ancestors
        return len(shape) <= self.value

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "max_ndim", "value": self.value}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MaxNdim:
        pred = _predicate_from_dict(d, _depth=0)
        if not isinstance(pred, cls):
            msg = f"Expected MaxNdim descriptor (kind='max_ndim'), got {type(pred).__name__}"
            raise ValueError(msg)  # noqa: TRY004
        return pred


@dataclass(frozen=True)
class MinSize:
    """Minimum tensor element count predicate."""

    value: int

    def __post_init__(self) -> None:
        _require_nonneg_int(self.value, "MinSize.value")

    def matches(
        self, path: str, shape: tuple[int, ...], ancestors: tuple[Any, ...]
    ) -> bool:
        del path, ancestors
        return math.prod(shape) >= self.value

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "min_size", "value": self.value}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MinSize:
        pred = _predicate_from_dict(d, _depth=0)
        if not isinstance(pred, cls):
            msg = f"Expected MinSize descriptor (kind='min_size'), got {type(pred).__name__}"
            raise ValueError(msg)  # noqa: TRY004
        return pred


def _validate_predicates_seq(predicates: Any, label: str) -> tuple[LeafPredicate, ...]:
    if not isinstance(predicates, Sequence) or isinstance(predicates, (str, bytes)):
        msg = f"{label}.predicates must be a sequence of predicates"
        raise ValueError(msg)  # noqa: TRY004
    preds = tuple(predicates)
    for p in preds:
        if not isinstance(p, _PREDICATE_TYPES):
            msg = f"Invalid predicate in {label}: {type(p).__name__}"
            raise ValueError(msg)  # noqa: TRY004
    return preds


@dataclass(frozen=True)
class And:
    """Logical conjunction over declarative leaf predicates."""

    predicates: tuple[LeafPredicate, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "predicates", _validate_predicates_seq(self.predicates, "And")
        )

    def matches(
        self, path: str, shape: tuple[int, ...], ancestors: tuple[Any, ...]
    ) -> bool:
        return all(p.matches(path, shape, ancestors) for p in self.predicates)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "and", "predicates": [p.to_dict() for p in self.predicates]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> And:
        pred = _predicate_from_dict(d, _depth=0)
        if not isinstance(pred, cls):
            msg = f"Expected And descriptor (kind='and'), got {type(pred).__name__}"
            raise ValueError(msg)  # noqa: TRY004
        return pred


@dataclass(frozen=True)
class Or:
    """Logical disjunction over declarative leaf predicates."""

    predicates: tuple[LeafPredicate, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "predicates", _validate_predicates_seq(self.predicates, "Or")
        )

    def matches(
        self, path: str, shape: tuple[int, ...], ancestors: tuple[Any, ...]
    ) -> bool:
        return any(p.matches(path, shape, ancestors) for p in self.predicates)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "or", "predicates": [p.to_dict() for p in self.predicates]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Or:
        pred = _predicate_from_dict(d, _depth=0)
        if not isinstance(pred, cls):
            msg = f"Expected Or descriptor (kind='or'), got {type(pred).__name__}"
            raise ValueError(msg)  # noqa: TRY004
        return pred


@dataclass(frozen=True)
class Not:
    """Logical negation over a declarative leaf predicate."""

    predicate: LeafPredicate

    def __post_init__(self) -> None:
        if not isinstance(self.predicate, _PREDICATE_TYPES):
            msg = f"Invalid predicate in Not: {type(self.predicate).__name__}"
            raise ValueError(msg)  # noqa: TRY004

    def matches(
        self, path: str, shape: tuple[int, ...], ancestors: tuple[Any, ...]
    ) -> bool:
        return not self.predicate.matches(path, shape, ancestors)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "not", "predicate": self.predicate.to_dict()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Not:
        pred = _predicate_from_dict(d, _depth=0)
        if not isinstance(pred, cls):
            msg = f"Expected Not descriptor (kind='not'), got {type(pred).__name__}"
            raise ValueError(msg)  # noqa: TRY004
        return pred


LeafPredicate = Pattern | TypeQualname | MinNdim | MaxNdim | MinSize | And | Or | Not
_PREDICATE_TYPES: tuple[type[Any], ...] = (
    Pattern,
    TypeQualname,
    MinNdim,
    MaxNdim,
    MinSize,
    And,
    Or,
    Not,
)


def _predicate_from_dict(d: dict[str, Any], *, _depth: int = 0) -> LeafPredicate:
    if _depth > _MAX_PREDICATE_DEPTH:
        msg = (
            f"Predicate nesting depth exceeds maximum allowed ({_MAX_PREDICATE_DEPTH})"
        )
        raise ValueError(msg)
    if not isinstance(d, dict):
        msg = f"Predicate descriptor must be a dict, got {type(d).__name__}"
        raise ValueError(msg)  # noqa: TRY004
    kind = d.get("kind")
    if kind == "pattern":
        _require_exact_keys(d, {"kind", "glob"}, "Pattern")
        return Pattern(glob=d["glob"])
    if kind == "type_qualname":
        _require_exact_keys(d, {"kind", "qualname"}, "TypeQualname")
        return TypeQualname(qualname=d["qualname"])
    if kind in ("min_ndim", "max_ndim", "min_size"):
        _require_exact_keys(d, {"kind", "value"}, kind)
        cls_map: dict[str, type[MinNdim | MaxNdim | MinSize]] = {
            "min_ndim": MinNdim,
            "max_ndim": MaxNdim,
            "min_size": MinSize,
        }
        return cls_map[kind](value=d["value"])
    if kind in ("and", "or"):
        _require_exact_keys(d, {"kind", "predicates"}, kind)
        raw_preds = d["predicates"]
        if not isinstance(raw_preds, list):
            msg = f"{kind}.predicates must be a list"
            raise ValueError(msg)
        preds = tuple(_predicate_from_dict(p, _depth=_depth + 1) for p in raw_preds)
        return And(preds) if kind == "and" else Or(preds)
    if kind == "not":
        _require_exact_keys(d, {"kind", "predicate"}, "Not")
        return Not(_predicate_from_dict(d["predicate"], _depth=_depth + 1))
    msg = f"Unknown predicate kind {kind!r}"
    raise ValueError(msg)


# ---------------------------------------------------------------------------
# Rule and QuantPlan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    """Declarative leaf selection rule (fields combine by logical AND)."""

    pattern: str | None = None
    type_qualname: str | None = None
    type_cls: type[Any] | None = None
    min_ndim: int | None = None
    max_ndim: int | None = None
    min_size: int | None = None
    predicate: LeafPredicate | None = None
    where: Callable[[str, Any], bool] | None = None
    spec: QSpec | None = None
    skip: bool = False
    allow_empty: bool = False

    def __post_init__(self) -> None:
        if type(self.skip) is not bool or type(self.allow_empty) is not bool:
            msg = "Rule.skip and Rule.allow_empty must be bool"
            raise ValueError(msg)
        if (self.spec is not None) == self.skip:
            msg = "Rule must set exactly one of spec=... or skip=True"
            raise ValueError(msg)
        if self.spec is not None and not isinstance(self.spec, QSpec):
            msg = f"Rule.spec must be a QSpec, got {type(self.spec).__name__}"
            raise ValueError(msg)
        if self.pattern is not None and type(self.pattern) is not str:
            msg = f"Rule.pattern must be a str, got {type(self.pattern).__name__}"
            raise ValueError(msg)
        if self.type_qualname is not None:
            _require_nonempty_str(self.type_qualname, "Rule.type_qualname")
        if self.type_cls is not None:
            if not isinstance(self.type_cls, type):
                msg = f"Rule.type_cls must be a class/type, got {type(self.type_cls).__name__}"
                raise ValueError(msg)
            cls_qn = _cls_qualname(self.type_cls)
            if self.type_qualname is not None and self.type_qualname != cls_qn:
                msg = f"Rule.type_cls ({cls_qn!r}) disagrees with Rule.type_qualname ({self.type_qualname!r})"
                raise ValueError(msg)
        for name in ("min_ndim", "max_ndim", "min_size"):
            val = getattr(self, name)
            if val is not None:
                _require_nonneg_int(val, f"Rule.{name}")
        if self.predicate is not None and not isinstance(
            self.predicate, _PREDICATE_TYPES
        ):
            msg = f"Rule.predicate must be a declarative LeafPredicate, got {type(self.predicate).__name__}"
            raise ValueError(msg)
        if self.where is not None and not callable(self.where):
            msg = "Rule.where must be callable"
            raise ValueError(msg)

    def matches(
        self, path: str, leaf: Any, shape: tuple[int, ...], ancestors: tuple[Any, ...]
    ) -> bool:
        if self.pattern is not None and not match_glob(path, self.pattern):
            return False
        if self.type_cls is not None:
            if not any(isinstance(anc, self.type_cls) for anc in ancestors):
                return False
        elif self.type_qualname is not None and not _ancestors_match_qualname(
            ancestors, self.type_qualname
        ):
            return False
        if self.min_ndim is not None and len(shape) < self.min_ndim:
            return False
        if self.max_ndim is not None and len(shape) > self.max_ndim:
            return False
        if self.min_size is not None and math.prod(shape) < self.min_size:
            return False
        if self.predicate is not None and not self.predicate.matches(
            path, shape, ancestors
        ):
            return False
        return not (self.where is not None and not bool(self.where(path, leaf)))

    def to_dict(self, *, rule_index: int | None = None) -> dict[str, Any]:
        label = f"Rule[{rule_index}]" if rule_index is not None else "Rule"
        if self.where is not None:
            msg = f"{label} cannot be serialized to JSON because it contains a Python where= callable"
            raise TypeError(msg)
        type_qn = (
            _cls_qualname(self.type_cls)
            if self.type_cls is not None
            else self.type_qualname
        )
        try:
            spec_dict = None if self.spec is None else self.spec.to_dict()
        except TypeError as exc:
            msg = f"{label}: {exc}"
            raise TypeError(msg) from exc
        return {
            "pattern": self.pattern,
            "type_qualname": type_qn,
            "min_ndim": self.min_ndim,
            "max_ndim": self.max_ndim,
            "min_size": self.min_size,
            "predicate": None if self.predicate is None else self.predicate.to_dict(),
            "spec": spec_dict,
            "skip": self.skip,
            "allow_empty": self.allow_empty,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Rule:
        _require_exact_keys(
            d,
            {
                "pattern",
                "type_qualname",
                "min_ndim",
                "max_ndim",
                "min_size",
                "predicate",
                "spec",
                "skip",
                "allow_empty",
            },
            "Rule descriptor",
        )
        pred = (
            None
            if d["predicate"] is None
            else _predicate_from_dict(d["predicate"], _depth=0)
        )
        sp = None if d["spec"] is None else QSpec.from_dict(d["spec"])
        return cls(
            pattern=d["pattern"],
            type_qualname=d["type_qualname"],
            min_ndim=d["min_ndim"],
            max_ndim=d["max_ndim"],
            min_size=d["min_size"],
            predicate=pred,
            spec=sp,
            skip=d["skip"],
            allow_empty=d["allow_empty"],
        )


@dataclass(frozen=True)
class QuantPlan:
    """Ordered first-match-wins collection of quantization rules with optional default QSpec."""

    rules: tuple[Rule, ...] = ()
    default: QSpec | None = None

    def __init__(
        self, rules: Sequence[Rule] = (), *, default: QSpec | None = None
    ) -> None:
        if not isinstance(rules, Sequence) or isinstance(rules, (str, bytes)):
            msg = "QuantPlan.rules must be a sequence of Rule objects"
            raise ValueError(msg)  # noqa: TRY004
        rules_tuple = tuple(rules)
        if len(rules_tuple) > _MAX_PLAN_RULES:
            msg = f"QuantPlan exceeds maximum allowed rules ({_MAX_PLAN_RULES}), got {len(rules_tuple)}"
            raise ValueError(msg)
        for r in rules_tuple:
            if not isinstance(r, Rule):
                msg = f"QuantPlan.rules elements must be Rule, got {type(r).__name__}"
                raise ValueError(msg)  # noqa: TRY004
        if default is not None and not isinstance(default, QSpec):
            msg = f"QuantPlan.default must be a QSpec or None, got {type(default).__name__}"
            raise ValueError(msg)
        object.__setattr__(self, "rules", rules_tuple)
        object.__setattr__(self, "default", default)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "rules": [rule.to_dict(rule_index=i) for i, rule in enumerate(self.rules)],
            "default": None if self.default is None else self.default.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> QuantPlan:
        _require_exact_keys(
            d, {"schema_version", "rules", "default"}, "QuantPlan descriptor"
        )
        if type(d["schema_version"]) is not int or d["schema_version"] != 1:
            msg = f"Unsupported QuantPlan schema_version {d['schema_version']!r}"
            raise ValueError(msg)
        raw_rules = d["rules"]
        if not isinstance(raw_rules, list):
            msg = "QuantPlan.rules must be a list"
            raise ValueError(msg)  # noqa: TRY004
        if len(raw_rules) > _MAX_PLAN_RULES:
            msg = f"QuantPlan exceeds maximum allowed rules ({_MAX_PLAN_RULES}), got {len(raw_rules)}"
            raise ValueError(msg)
        rules = tuple(Rule.from_dict(r) for r in raw_rules)
        default = None if d["default"] is None else QSpec.from_dict(d["default"])
        return cls(rules, default=default)


# ---------------------------------------------------------------------------
# ManifestEntry, PlanManifest, and PlanReport
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ManifestEntry:
    """Compiled per-leaf quantization storage entry."""

    encoding: Encoding
    logical_shape: tuple[int, ...]
    compute_dtype: str

    def __post_init__(self) -> None:
        if not isinstance(self.encoding, Encoding):
            msg = f"ManifestEntry.encoding must be an Encoding, got {type(self.encoding).__name__}"
            raise ValueError(msg)  # noqa: TRY004
        if not isinstance(self.logical_shape, (tuple, list)):
            msg = f"ManifestEntry.logical_shape must be a tuple of ints, got {type(self.logical_shape).__name__}"
            raise ValueError(msg)  # noqa: TRY004
        shape_t = tuple(
            _require_nonneg_int(dim, "ManifestEntry.logical_shape dim")
            for dim in self.logical_shape
        )
        object.__setattr__(self, "logical_shape", shape_t)
        object.__setattr__(
            self, "compute_dtype", normalize_float_dtype_name(self.compute_dtype)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "encoding": self.encoding.to_dict(),
            "logical_shape": list(self.logical_shape),
            "compute_dtype": self.compute_dtype,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ManifestEntry:
        _require_exact_keys(
            d, {"encoding", "logical_shape", "compute_dtype"}, "ManifestEntry"
        )
        raw_shape = d["logical_shape"]
        if not isinstance(raw_shape, (list, tuple)):
            msg = f"ManifestEntry.logical_shape must be a list or tuple, got {type(raw_shape).__name__}"
            raise ValueError(msg)  # noqa: TRY004
        raw_cd = d["compute_dtype"]
        if type(raw_cd) is not str:
            msg = f"ManifestEntry.compute_dtype must be a str, got {raw_cd!r}"
            raise ValueError(msg)
        return cls(
            encoding=Encoding.from_dict(d["encoding"]),
            logical_shape=tuple(raw_shape),
            compute_dtype=raw_cd,
        )


@dataclass(frozen=True)
class PlanManifest:
    """Schema-versioned compiled quantization manifest with canonical sha256 fingerprinting."""

    entries: dict[str, ManifestEntry]
    schema_version: int = 1
    lignax_version: str = field(default_factory=_default_lignax_version)

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            msg = f"Unsupported PlanManifest schema_version {self.schema_version!r}"
            raise ValueError(msg)
        if type(self.lignax_version) is not str or not self.lignax_version:
            msg = f"PlanManifest.lignax_version must be a non-empty str, got {self.lignax_version!r}"
            raise ValueError(msg)
        if not isinstance(self.entries, dict):
            msg = f"PlanManifest.entries must be a dict, got {type(self.entries).__name__}"
            raise ValueError(msg)  # noqa: TRY004
        if len(self.entries) > _MAX_MANIFEST_ENTRIES:
            msg = f"PlanManifest exceeds maximum allowed entries ({_MAX_MANIFEST_ENTRIES}), got {len(self.entries)}"
            raise ValueError(msg)
        for k, v in self.entries.items():
            if type(k) is not str:
                msg = f"PlanManifest entry keys must be str, got {type(k).__name__}"
                raise ValueError(msg)
            if not isinstance(v, ManifestEntry):
                msg = f"PlanManifest entry values must be ManifestEntry, got {type(v).__name__}"
                raise ValueError(msg)  # noqa: TRY004

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "lignax_version": self.lignax_version,
            "entries": {k: self.entries[k].to_dict() for k in sorted(self.entries)},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PlanManifest:
        _require_exact_keys(
            d, {"schema_version", "lignax_version", "entries"}, "PlanManifest"
        )
        if type(d["schema_version"]) is not int or d["schema_version"] != 1:
            msg = f"Unsupported PlanManifest schema_version {d['schema_version']!r}"
            raise ValueError(msg)
        raw_entries = d["entries"]
        if not isinstance(raw_entries, dict):
            msg = "PlanManifest.entries must be a dict"
            raise ValueError(msg)  # noqa: TRY004
        if len(raw_entries) > _MAX_MANIFEST_ENTRIES:
            msg = f"PlanManifest exceeds maximum allowed entries ({_MAX_MANIFEST_ENTRIES}), got {len(raw_entries)}"
            raise ValueError(msg)
        entries = {k: ManifestEntry.from_dict(v) for k, v in raw_entries.items()}
        return cls(
            entries=entries,
            schema_version=d["schema_version"],
            lignax_version=d["lignax_version"],
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, payload: str) -> PlanManifest:
        return cls.from_dict(json.loads(payload))

    def fingerprint(self) -> str:
        """Compute canonical sha256 fingerprint over (schema_version, entries) excluding lignax_version."""
        canonical = json.dumps(
            {
                "schema_version": self.schema_version,
                "entries": {k: self.entries[k].to_dict() for k in sorted(self.entries)},
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return f"sha256:{hashlib.sha256(canonical).hexdigest()}"


@dataclass(frozen=True)
class PlanReport:
    """Zero-allocation dry-run audit report produced by ``explain()``."""

    matched: dict[str, tuple[int | None, Encoding, int, int]]
    dead_rules: tuple[int, ...]
    shadowed_rules: tuple[tuple[int, int], ...]
    skipped_non_float: tuple[str, ...]
    shape_errors: dict[str, str]
    zero_leaf_warnings: tuple[str, ...]
    baseline_bits: int
    quantized_bits: int
    savings_ratio: float

    def __str__(self) -> str:
        header = (
            f"PlanReport: matched={len(self.matched)}, savings={self.savings_ratio * 100:.1f}% "
            f"({self.quantized_bits} / {self.baseline_bits} bits)"
        )
        lines = [header]
        if self.dead_rules:
            lines.append(f"  dead_rules: {list(self.dead_rules)}")
        if self.shadowed_rules:
            lines.append(f"  shadowed_rules: {list(self.shadowed_rules)}")
        if self.shape_errors:
            lines.append(f"  shape_errors ({len(self.shape_errors)}):")
            for path, err in self.shape_errors.items():
                lines.append(f"    - {path}: {err}")
        if self.zero_leaf_warnings:
            lines.append(f"  zero_leaf_warnings: {list(self.zero_leaf_warnings)}")
        if self.skipped_non_float:
            lines.append(f"  skipped_non_float: {len(self.skipped_non_float)} leaf(s)")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Eligibility helpers and plan evaluation
# ---------------------------------------------------------------------------


def _is_plain_real_float_leaf(leaf: Any) -> bool:
    if not isinstance(leaf, (jax.Array, jax.ShapeDtypeStruct, np.ndarray)):
        return False
    dt = jnp.dtype(leaf.dtype)
    return bool(jnp.issubdtype(dt, jnp.floating)) and dt != jnp.dtype("float8_e8m0fnu")


def _existing_atomic_entry(leaf: FakeQuantized | QArray, *, path: str) -> ManifestEntry:
    leaf._check_integrity(path=path)
    if isinstance(leaf, QArray):
        return ManifestEntry(leaf.encoding, leaf.logical_shape, leaf.compute_dtype)
    return ManifestEntry(
        leaf.quantizer.spec.encoding, tuple(leaf.weight.shape), leaf.compute_dtype
    )


def _classify_leaf_for_plan(leaf: Any, *, path: str) -> tuple[str, tuple[int, ...]]:
    """Return ``(kind, shape)`` where kind is ``'float' | 'qarray' | 'fake_quantized' | 'non_float'``."""
    if isinstance(leaf, QArray):
        leaf._check_integrity(path=path)
        return "qarray", leaf.logical_shape
    if isinstance(leaf, FakeQuantized):
        leaf._check_integrity(path=path)
        return "fake_quantized", tuple(leaf.weight.shape)
    if isinstance(leaf, (StaticQuantizer, LearnedQuantizer)):
        leaf._check_integrity(path=path)
        return "non_float", ()
    if isinstance(leaf, DynamicQuantizer):
        return "non_float", ()
    if _is_plain_real_float_leaf(leaf):
        return "float", tuple(leaf.shape)
    return "non_float", ()


def _match_first_rule(
    plan: QuantPlan,
    path: str,
    leaf: Any,
    shape: tuple[int, ...],
    ancestors: tuple[Any, ...],
) -> tuple[int | None, Rule | None]:
    for idx, rule in enumerate(plan.rules):
        if rule.matches(path, leaf, shape, ancestors):
            return idx, rule
    return None, None


def explain(model: Any, plan: QuantPlan, *, check_values: bool = False) -> PlanReport:
    """Zero-allocation single-pass dry run reporting rule coverage, memory savings, and all errors."""
    if not isinstance(plan, QuantPlan):
        msg = f"plan must be a QuantPlan, got {type(plan).__name__}"
        raise TypeError(msg)

    matched: dict[str, tuple[int | None, Encoding, int, int]] = {}
    skipped_non_float: list[str] = []
    shape_errors: dict[str, str] = {}
    zero_leaf_warnings: list[str] = []

    n_rules = len(plan.rules)
    win_counts = [0] * n_rules
    isolated_match_counts = [0] * n_rules
    lowest_shadowing: list[int | None] = [None] * n_rules

    baseline_bits = 0
    quantized_bits = 0

    for _kp, path, leaf, ancestors in iter_tree_leaves(model):
        kind, shape = _classify_leaf_for_plan(leaf, path=path)
        if kind == "non_float":
            skipped_non_float.append(path)
            continue

        # Track first-match-wins plus isolated matches for shadowed-rule diagnostics
        winner_idx: int | None = None
        winner_rule: Rule | None = None
        for idx, rule in enumerate(plan.rules):
            if rule.matches(path, leaf, shape, ancestors):
                isolated_match_counts[idx] += 1
                if winner_idx is None:
                    winner_idx = idx
                    winner_rule = rule
                else:
                    prev = lowest_shadowing[idx]
                    if prev is None or winner_idx < prev:
                        lowest_shadowing[idx] = winner_idx

        if winner_idx is not None:
            win_counts[winner_idx] += 1

        if kind in ("qarray", "fake_quantized"):
            try:
                entry = _existing_atomic_entry(leaf, path=path)
                existing_bits = storage_bits(
                    entry.encoding, entry.logical_shape, packed=True
                )
                baseline_bits += existing_bits
                quantized_bits += existing_bits
            except ValueError as exc:
                shape_errors[path] = str(exc)
            has_quant_target = (winner_rule is not None and not winner_rule.skip) or (
                winner_rule is None and plan.default is not None
            )
            if has_quant_target:
                shape_errors[path] = (
                    f"Cannot quantize existing {type(leaf).__name__} node at {path!r} "
                    "(match with Rule(..., skip=True) or leave unmatched)"
                )
            continue

        # Eligible plain real float leaf
        float_bits = math.prod(shape) * np.dtype(leaf.dtype).itemsize * 8
        baseline_bits += float_bits

        chosen_spec: QSpec | None
        chosen_rule_idx: int | None
        if winner_rule is not None:
            if winner_rule.skip:
                quantized_bits += float_bits
                continue
            chosen_spec = winner_rule.spec
            chosen_rule_idx = winner_idx
        elif plan.default is not None:
            chosen_spec = plan.default
            chosen_rule_idx = None
        else:
            quantized_bits += float_bits
            continue

        assert chosen_spec is not None
        enc = chosen_spec.encoding
        try:
            phys_bits = storage_bits(enc, shape, packed=True)
        except ValueError as exc:
            shape_errors[path] = str(exc)
            quantized_bits += float_bits
            continue

        nom_bits = math.prod(shape) * enc.format.bits
        matched[path] = (chosen_rule_idx, enc, nom_bits, phys_bits)
        quantized_bits += phys_bits

        if (
            check_values
            and isinstance(leaf, (jax.Array, np.ndarray))
            and not isinstance(leaf, jax.core.Tracer)
            and leaf.size > 0
            and bool(jnp.all(leaf == 0))
        ):
            zero_leaf_warnings.append(path)

    dead_rules = tuple(i for i in range(n_rules) if win_counts[i] == 0)
    shadowed_pairs: list[tuple[int, int]] = []
    for i in range(n_rules):
        shadower = lowest_shadowing[i]
        if win_counts[i] == 0 and isolated_match_counts[i] > 0 and shadower is not None:
            shadowed_pairs.append((i, shadower))
    shadowed_rules = tuple(shadowed_pairs)
    savings_ratio = 1.0 - (quantized_bits / baseline_bits) if baseline_bits > 0 else 0.0

    return PlanReport(
        matched=matched,
        dead_rules=dead_rules,
        shadowed_rules=shadowed_rules,
        skipped_non_float=tuple(skipped_non_float),
        shape_errors=shape_errors,
        zero_leaf_warnings=tuple(zero_leaf_warnings),
        baseline_bits=baseline_bits,
        quantized_bits=quantized_bits,
        savings_ratio=savings_ratio,
    )


def compile_plan(
    model: Any,
    plan: QuantPlan,
    *,
    compute_dtype: DTypeLike | None = None,
) -> PlanManifest:
    """Compile a ``QuantPlan`` against a concrete or abstract model into a ``PlanManifest``."""
    if not isinstance(plan, QuantPlan):
        msg = f"plan must be a QuantPlan, got {type(plan).__name__}"
        raise TypeError(msg)
    override_cd = (
        None if compute_dtype is None else normalize_float_dtype_name(compute_dtype)
    )

    win_counts = [0] * len(plan.rules)
    entries: dict[str, ManifestEntry] = {}

    for _kp, path, leaf, ancestors in iter_tree_leaves(model):
        kind, shape = _classify_leaf_for_plan(leaf, path=path)
        if kind == "non_float":
            continue

        winner_idx, winner_rule = _match_first_rule(plan, path, leaf, shape, ancestors)
        if winner_idx is not None:
            win_counts[winner_idx] += 1

        if kind in ("qarray", "fake_quantized"):
            has_quant_target = (winner_rule is not None and not winner_rule.skip) or (
                winner_rule is None and plan.default is not None
            )
            if has_quant_target:
                msg = f"Cannot double-quantize existing {type(leaf).__name__} at path {path!r}"
                raise ValueError(msg)
            entries[path] = _existing_atomic_entry(leaf, path=path)
            continue

        chosen_spec: QSpec | None
        if winner_rule is not None:
            if winner_rule.skip:
                continue
            chosen_spec = winner_rule.spec
        else:
            chosen_spec = plan.default

        if chosen_spec is None:
            continue

        eff_cd = (
            normalize_float_dtype_name(leaf.dtype)
            if override_cd is None
            else override_cd
        )
        chosen_spec.encoding.layout(shape, eff_cd, path=path)
        entries[path] = ManifestEntry(
            encoding=chosen_spec.encoding, logical_shape=shape, compute_dtype=eff_cd
        )

    dead_required = [
        i for i, r in enumerate(plan.rules) if not r.allow_empty and win_counts[i] == 0
    ]
    if dead_required:
        msg = f"QuantPlan rules matched zero leaves (set allow_empty=True if intentional): {dead_required}"
        raise ValueError(msg)

    return PlanManifest(entries=entries)


def extract_manifest(q_model: Any) -> PlanManifest:
    """Extract a ``PlanManifest`` directly from a converted model holding ``QArray`` leaves."""
    entries: dict[str, ManifestEntry] = {}
    for _kp, path, leaf, _ancestors in iter_tree_leaves(q_model):
        if isinstance(leaf, FakeQuantized):
            leaf._check_integrity(path=path)
            msg = f"extract_manifest encountered unconverted FakeQuantized at path {path!r}; call convert() first"
            raise ValueError(msg)  # noqa: TRY004
        if isinstance(leaf, QArray):
            leaf._check_integrity(path=path)
            entries[path] = ManifestEntry(
                encoding=leaf.encoding,
                logical_shape=leaf.logical_shape,
                compute_dtype=leaf.compute_dtype,
            )
        elif isinstance(leaf, (StaticQuantizer, LearnedQuantizer)):
            leaf._check_integrity(path=path)
    return PlanManifest(entries=entries)


def verify_plan_compatibility(
    abstract_model: Any,
    expected_manifest: PlanManifest,
    *,
    checkpoint_manifest: PlanManifest | None = None,
) -> None:
    """Verify that ``abstract_model`` (and optional ``checkpoint_manifest``) match ``expected_manifest``."""
    if not isinstance(expected_manifest, PlanManifest):
        msg = f"expected_manifest must be a PlanManifest, got {type(expected_manifest).__name__}"
        raise TypeError(msg)
    if checkpoint_manifest is not None and not isinstance(
        checkpoint_manifest, PlanManifest
    ):
        msg = f"checkpoint_manifest must be a PlanManifest or None, got {type(checkpoint_manifest).__name__}"
        raise TypeError(msg)

    fingerprint_mismatch: tuple[str, str] | None = None
    if checkpoint_manifest is not None:
        exp_fp = expected_manifest.fingerprint()
        chk_fp = checkpoint_manifest.fingerprint()
        if exp_fp != chk_fp:
            fingerprint_mismatch = (exp_fp, chk_fp)

    model_leaves: dict[str, Any] = {
        path: leaf for _kp, path, leaf, _anc in iter_tree_leaves(abstract_model)
    }

    missing_paths: list[str] = []
    invalid_dtype_paths: dict[str, str] = {}
    shape_errors: dict[str, str] = {}

    for path, entry in expected_manifest.entries.items():
        if path not in model_leaves:
            missing_paths.append(path)
            continue
        leaf = model_leaves[path]
        if not _is_plain_real_float_leaf(leaf):
            actual = str(getattr(leaf, "dtype", type(leaf).__name__))
            invalid_dtype_paths[path] = actual
            continue
        actual_shape = tuple(leaf.shape)
        if actual_shape != entry.logical_shape:
            shape_errors[path] = (
                f"shape mismatch: model has {actual_shape}, manifest expects {entry.logical_shape}"
            )
            continue
        try:
            entry.encoding.layout(entry.logical_shape, entry.compute_dtype, path=path)
        except ValueError as exc:
            shape_errors[path] = str(exc)

    if (
        missing_paths
        or invalid_dtype_paths
        or shape_errors
        or fingerprint_mismatch is not None
    ):
        raise PlanCompatibilityError(
            missing_paths=tuple(missing_paths),
            invalid_dtype_paths=invalid_dtype_paths,
            shape_errors=shape_errors,
            fingerprint_mismatch=fingerprint_mismatch,
        )


def apply_plan(
    model: Any,
    plan_or_manifest: QuantPlan | PlanManifest,
    leaf_fn: Callable[[str, Any, Any], Any],
) -> Any:
    """Apply ``leaf_fn(canonical_path, leaf, spec_or_entry)`` to every matched float leaf."""
    if isinstance(plan_or_manifest, PlanManifest):
        verify_plan_compatibility(model, plan_or_manifest)
        entries = plan_or_manifest.entries

        def _apply_manifest(
            _kp: tuple[Any, ...], path: str, leaf: Any, _anc: tuple[Any, ...]
        ) -> Any:
            if path in entries:
                return leaf_fn(path, leaf, entries[path])
            return leaf

        return map_tree_leaves(model, _apply_manifest)

    if isinstance(plan_or_manifest, QuantPlan):
        win_counts = [0] * len(plan_or_manifest.rules)
        matched_specs: dict[str, QSpec] = {}

        for _kp, path, leaf, ancestors in iter_tree_leaves(model):
            kind, shape = _classify_leaf_for_plan(leaf, path=path)
            if kind == "non_float":
                continue

            winner_idx, winner_rule = _match_first_rule(
                plan_or_manifest, path, leaf, shape, ancestors
            )
            if winner_idx is not None:
                win_counts[winner_idx] += 1

            if kind in ("qarray", "fake_quantized"):
                has_quant_target = (
                    winner_rule is not None and not winner_rule.skip
                ) or (winner_rule is None and plan_or_manifest.default is not None)
                if has_quant_target:
                    msg = f"Cannot double-quantize existing {type(leaf).__name__} at path {path!r}"
                    raise ValueError(msg)
                continue

            if winner_rule is not None:
                if winner_rule.skip:
                    continue
                assert winner_rule.spec is not None
                matched_specs[path] = winner_rule.spec
            elif plan_or_manifest.default is not None:
                matched_specs[path] = plan_or_manifest.default

        dead_required = [
            i
            for i, r in enumerate(plan_or_manifest.rules)
            if not r.allow_empty and win_counts[i] == 0
        ]
        if dead_required:
            msg = f"QuantPlan rules matched zero leaves (set allow_empty=True if intentional): {dead_required}"
            raise ValueError(msg)

        def _apply_qplan(
            _kp: tuple[Any, ...], path: str, leaf: Any, _anc: tuple[Any, ...]
        ) -> Any:
            if path in matched_specs:
                return leaf_fn(path, leaf, matched_specs[path])
            return leaf

        return map_tree_leaves(model, _apply_qplan)

    msg = f"plan_or_manifest must be QuantPlan or PlanManifest, got {type(plan_or_manifest).__name__}"
    raise TypeError(msg)


__all__ = [
    "And",
    "LeafPredicate",
    "ManifestEntry",
    "MaxNdim",
    "MinNdim",
    "MinSize",
    "Not",
    "Or",
    "Pattern",
    "PlanManifest",
    "PlanReport",
    "QuantPlan",
    "Rule",
    "TypeQualname",
    "apply_plan",
    "compile_plan",
    "explain",
    "extract_manifest",
    "verify_plan_compatibility",
]
