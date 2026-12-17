"""Core exception types and pure-stdlib/JAX KeyPath formatting for Lignax."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, ClassVar

import jax.tree_util as jtu

_ASCII_INT_RE = re.compile(r"-?[0-9]+")


def _escape_segment(raw: str) -> str:
    return raw.replace("\\", "\\\\").replace(".", "\\.")


def _encode_key_entry(entry: Any) -> str:
    if isinstance(entry, jtu.GetAttrKey):
        return _escape_segment(entry.name)
    if isinstance(entry, jtu.SequenceKey):
        return str(entry.idx)
    if isinstance(entry, jtu.DictKey):
        key = entry.key
        if isinstance(key, bool):
            msg = f"DictKey(bool) is not supported in canonical paths: {key!r}"
            raise TypeError(msg)
        if isinstance(key, int):
            return f"\\i{key}"
        if isinstance(key, str):
            needs_prefix = (
                key == ""
                or _ASCII_INT_RE.fullmatch(key) is not None
                or key.startswith(("#", "\\s", "\\i"))
            )
            escaped = _escape_segment(key)
            return f"\\s{escaped}" if needs_prefix else escaped
        msg = f"Unsupported DictKey type {type(key).__name__!r}; only str and non-bool int are allowed"
        raise TypeError(msg)
    if isinstance(entry, jtu.FlattenedIndexKey):
        return f"#{entry.key}"
    msg = f"Unsupported JAX KeyPath entry type {type(entry).__name__!r}"
    raise TypeError(msg)


def format_key_path(key_path: Sequence[Any]) -> str:
    """Encode a JAX ``KeyPath`` into a Meristax-aligned escaped dot-path string."""
    if not key_path:
        return ""
    return ".".join(_encode_key_entry(entry) for entry in key_path)


class LignaxError(Exception):
    """Base exception for Lignax errors."""


class PartitionedNodeError(LignaxError, TypeError):
    """Raised when a Lignax PyTree node is missing an expected dynamic child.

    This typically happens when a partitioned trainable slice (with frozen buffers
    replaced by ``None``) is passed into an operation that requires the combined model.
    """

    path: str
    node_type: str
    missing_fields: tuple[str, ...]

    def __init__(
        self, path: str, node_type: str, missing_fields: tuple[str, ...]
    ) -> None:
        self.path = path
        self.node_type = node_type
        self.missing_fields = tuple(missing_fields)
        location = f" at path {path!r}" if path else ""
        fields_str = ", ".join(self.missing_fields)
        super().__init__(
            f"{node_type}{location} has None for expected dynamic child(ren): {fields_str}. "
            "Pass the combined model (with frozen/static buffers present) instead of a partitioned slice."
        )


class PlanCompatibilityError(LignaxError, ValueError):
    """Raised when a model and a PlanManifest (or checkpoint manifest) are incompatible."""

    missing_paths: tuple[str, ...]
    invalid_dtype_paths: dict[str, str]
    shape_errors: dict[str, str]
    fingerprint_mismatch: tuple[str, str] | None

    def __init__(
        self,
        *,
        missing_paths: tuple[str, ...] = (),
        invalid_dtype_paths: dict[str, str] | None = None,
        shape_errors: dict[str, str] | None = None,
        fingerprint_mismatch: tuple[str, str] | None = None,
    ) -> None:
        self.missing_paths = tuple(missing_paths)
        self.invalid_dtype_paths = (
            {} if invalid_dtype_paths is None else dict(invalid_dtype_paths)
        )
        self.shape_errors = {} if shape_errors is None else dict(shape_errors)
        if fingerprint_mismatch is not None:
            expected_fp, checkpoint_fp = fingerprint_mismatch
            self.fingerprint_mismatch = (str(expected_fp), str(checkpoint_fp))
        else:
            self.fingerprint_mismatch = None

        parts: list[str] = ["Plan manifest is incompatible with model"]
        if self.fingerprint_mismatch is not None:
            expected_fp, checkpoint_fp = self.fingerprint_mismatch
            parts.append(
                f"fingerprint mismatch (expected={expected_fp!r}, checkpoint={checkpoint_fp!r})"
            )
        if self.missing_paths:
            parts.append(f"missing paths: {list(self.missing_paths)}")
        if self.invalid_dtype_paths:
            parts.append(f"invalid dtype paths: {self.invalid_dtype_paths}")
        if self.shape_errors:
            parts.append(f"shape errors: {self.shape_errors}")
        super().__init__("; ".join(parts))


class ComputeCompatibilityError(LignaxError, ValueError):
    """Raised when a low-precision compute policy or operand is incompatible with the backend/hardware."""

    backend: str
    gemm: str
    reason: str

    def __init__(self, backend: str, gemm: str, reason: str) -> None:
        self.backend = backend
        self.gemm = gemm
        self.reason = reason
        super().__init__(
            f"Incompatible low-precision compute configuration "
            f"(backend={backend!r}, gemm={gemm!r}): {reason}"
        )


def _safe_getattr(obj: Any, attr: str, default: Any = "?") -> Any:
    try:
        return getattr(obj, attr, default)
    except Exception:  # noqa: BLE001
        return default


class _NoDirectOpsMixin:
    """Reject implicit NumPy conversion and direct arithmetic on wrapper PyTree nodes."""

    _op_error_hint: ClassVar[str]

    def _direct_op_error(self, op: str) -> TypeError:
        return TypeError(
            f"Direct {op} on {type(self).__name__} is not supported. {self._op_error_hint}"
        )

    def __array__(self, dtype: Any = None, copy: Any = None) -> Any:
        del dtype, copy
        raise self._direct_op_error("array conversion")

    def __add__(self, other: Any) -> Any:
        del other
        raise self._direct_op_error("addition")

    def __radd__(self, other: Any) -> Any:
        del other
        raise self._direct_op_error("addition")

    def __sub__(self, other: Any) -> Any:
        del other
        raise self._direct_op_error("subtraction")

    def __rsub__(self, other: Any) -> Any:
        del other
        raise self._direct_op_error("subtraction")

    def __mul__(self, other: Any) -> Any:
        del other
        raise self._direct_op_error("multiplication")

    def __rmul__(self, other: Any) -> Any:
        del other
        raise self._direct_op_error("multiplication")

    def __matmul__(self, other: Any) -> Any:
        del other
        raise self._direct_op_error("matrix multiplication")

    def __rmatmul__(self, other: Any) -> Any:
        del other
        raise self._direct_op_error("matrix multiplication")

    def __truediv__(self, other: Any) -> Any:
        del other
        raise self._direct_op_error("division")

    def __rtruediv__(self, other: Any) -> Any:
        del other
        raise self._direct_op_error("division")

    def __neg__(self) -> Any:
        raise self._direct_op_error("negation")


__all__ = [
    "ComputeCompatibilityError",
    "LignaxError",
    "PartitionedNodeError",
    "PlanCompatibilityError",
    "format_key_path",
]
