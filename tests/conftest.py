"""Shared test fixtures and pure-JAX/NumPy verification helpers."""

from __future__ import annotations

import enum
import io
import math
import struct
import types
from dataclasses import dataclass, fields, is_dataclass
from typing import Any

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np


@jtu.register_dataclass
@dataclass(frozen=True, eq=False)
class MockLinear:
    weight: Any
    bias: Any = None


@jtu.register_dataclass
@dataclass(frozen=True, eq=False)
class MockConv2d:
    weight: Any
    bias: Any = None


@jtu.register_dataclass
@dataclass(frozen=True, eq=False)
class MockNorm:
    weight: Any
    bias: Any


@jtu.register_dataclass
@dataclass(frozen=True, eq=False)
class MockLoRALinear:
    base: Any
    lora_a: Any
    lora_b: Any


@jtu.register_dataclass
@dataclass(frozen=True, eq=False)
class MockBlock:
    norm: Any
    qkv: Any
    proj: Any
    fc1: Any
    fc2: Any


@jtu.register_dataclass
@dataclass(frozen=True, eq=False)
class MockViT:
    patch_embed: Any
    blocks: Any
    norm: Any
    head: Any


@dataclass(frozen=True, eq=False)
class FlattenedContainer:
    """Custom PyTree registered without keys so JAX produces FlattenedIndexKey."""

    items: tuple[Any, ...]


def _flatten_container(node: FlattenedContainer) -> tuple[tuple[Any, ...], None]:
    return node.items, None


def _unflatten_container(_aux: None, children: Any) -> FlattenedContainer:
    return FlattenedContainer(tuple(children))


jtu.register_pytree_node(FlattenedContainer, _flatten_container, _unflatten_container)


def make_mock_vit(dtype: Any = jnp.float32, *, abstract: bool = False) -> MockViT:
    """Construct a small multi-block ViT-like PyTree (concrete or ShapeDtypeStruct)."""
    key = jax.random.key(0)

    def _arr(shape: tuple[int, ...], subkey_idx: int) -> Any:
        if abstract:
            return jax.ShapeDtypeStruct(shape, dtype)
        return jax.random.normal(
            jax.random.fold_in(key, subkey_idx), shape, dtype=dtype
        ) * jnp.asarray(0.25, dtype=dtype)

    blocks = [
        MockBlock(
            norm=MockNorm(weight=_arr((32,), 10 * i + 1), bias=_arr((32,), 10 * i + 2)),
            qkv=MockLinear(
                weight=_arr((96, 32), 10 * i + 3), bias=_arr((96,), 10 * i + 4)
            ),
            proj=MockLinear(
                weight=_arr((32, 32), 10 * i + 5), bias=_arr((32,), 10 * i + 6)
            ),
            fc1=MockLinear(
                weight=_arr((64, 32), 10 * i + 7), bias=_arr((64,), 10 * i + 8)
            ),
            fc2=MockLinear(
                weight=_arr((32, 64), 10 * i + 9), bias=_arr((32,), 10 * i + 10)
            ),
        )
        for i in range(2)
    ]
    return MockViT(
        patch_embed=MockConv2d(weight=_arr((32, 3, 4, 4), 100), bias=_arr((32,), 101)),
        blocks=blocks,
        norm=MockNorm(weight=_arr((32,), 102), bias=_arr((32,), 103)),
        head=MockLinear(weight=_arr((10, 32), 104), bias=_arr((10,), 105)),
    )


def make_stacked_model(
    n_layers: int = 3, dtype: Any = jnp.float32, *, abstract: bool = False
) -> MockBlock:
    """Construct a stacked (L, out, in) scan-compatible PyTree."""
    key = jax.random.key(42)

    def _arr(shape: tuple[int, ...], subkey_idx: int) -> Any:
        if abstract:
            return jax.ShapeDtypeStruct(shape, dtype)
        return jax.random.normal(
            jax.random.fold_in(key, subkey_idx), shape, dtype=dtype
        ) * jnp.asarray(0.25, dtype=dtype)

    return MockBlock(
        norm=MockNorm(weight=_arr((n_layers, 32), 1), bias=_arr((n_layers, 32), 2)),
        qkv=MockLinear(
            weight=_arr((n_layers, 64, 32), 3), bias=_arr((n_layers, 64), 4)
        ),
        proj=MockLinear(
            weight=_arr((n_layers, 32, 32), 5), bias=_arr((n_layers, 32), 6)
        ),
        fc1=MockLinear(
            weight=_arr((n_layers, 64, 32), 7), bias=_arr((n_layers, 64), 8)
        ),
        fc2=MockLinear(
            weight=_arr((n_layers, 32, 64), 9), bias=_arr((n_layers, 32), 10)
        ),
    )


def assert_aux_data_allowed(obj: Any, *, path: str = "aux_data") -> None:
    """Assert an object satisfies Section 2.1 invariant 3 via exact-type checks."""
    cls = type(obj)
    if obj is None:
        return
    if isinstance(obj, enum.Enum):
        msg = f"{path}: Enum subclass {cls!r} is forbidden in aux_data"
        raise TypeError(msg)
    if cls in (bool, int, str):
        return
    if cls is float:
        if not math.isfinite(obj):
            msg = f"{path}: non-finite float {obj!r} is forbidden in aux_data"
            raise ValueError(msg)
        return
    if isinstance(obj, np.dtype):
        return
    if cls is tuple:
        for i, item in enumerate(obj):
            assert_aux_data_allowed(item, path=f"{path}[{i}]")
        return
    if cls is frozenset:
        for item in obj:
            assert_aux_data_allowed(item, path=f"{path}{{{item!r}}}")
        return
    if cls is types.FunctionType:
        if (
            obj.__name__ == "<lambda>"
            or "<locals>" in obj.__qualname__
            or obj.__closure__ is not None
        ):
            msg = f"{path}: lambda or closure {obj!r} is forbidden in aux_data"
            raise TypeError(msg)
        return
    if is_dataclass(obj) and not isinstance(obj, type):
        params = getattr(cls, "__dataclass_params__", None)
        if params is None or not params.frozen or not params.eq:
            msg = f"{path}: dataclass {cls!r} must be frozen with eq=True"
            raise TypeError(msg)
        field_names = {f.name for f in fields(obj)}
        for f in fields(obj):
            assert_aux_data_allowed(getattr(obj, f.name), path=f"{path}.{f.name}")
        if hasattr(obj, "__dict__"):
            for k, v in vars(obj).items():
                if k not in field_names:
                    assert_aux_data_allowed(v, path=f"{path}.{k}")
        return
    msg = f"{path}: disallowed aux_data type {cls!r} ({obj!r})"
    raise TypeError(msg)


def ref_onnx_quantize_linear(
    x: np.ndarray,
    scale: np.ndarray,
    zero_point: np.ndarray | None,
    qmin: float,
    qmax: float,
) -> np.ndarray:
    """NumPy float32 reference matching ONNX QuantizeLinear (round-half-to-even before + zp)."""
    x_f32 = np.asarray(x, dtype=np.float32)
    s_f32 = np.asarray(scale, dtype=np.float32)
    q = np.rint(x_f32 / s_f32)
    if zero_point is not None:
        zp_f32 = np.asarray(zero_point, dtype=np.float32)
        q = q + zp_f32
    q = np.clip(q, np.float32(qmin), np.float32(qmax))
    return np.where(q == np.float32(0.0), np.float32(0.0), q).astype(np.float32)


def ref_onnx_dequantize_linear(
    q: np.ndarray,
    scale: np.ndarray,
    zero_point: np.ndarray | None,
    out_dtype: Any = np.float32,
) -> np.ndarray:
    """NumPy float32 reference matching ONNX DequantizeLinear: (q - zp) * scale."""
    q_f32 = np.asarray(q, dtype=np.float32)
    s_f32 = np.asarray(scale, dtype=np.float32)
    if zero_point is not None:
        zp_f32 = np.asarray(zero_point, dtype=np.float32)
        delta = q_f32 - zp_f32
    else:
        delta = q_f32
    return (delta * s_f32).astype(out_dtype)


def assert_int4_scan_gradient(
    actual: jax.Array, x: jax.Array, weights: jax.Array, *, signed: bool
) -> None:
    """Differentiate the cropped BF16 chain in NumPy, without scan or saved codes."""
    w = np.asarray(weights, np.float32)[:, : x.shape[-1]]
    if signed:
        scale = np.max(np.abs(w), axis=-1, keepdims=True) / 7
        zp = None
        codes = ref_onnx_quantize_linear(w, scale, zp, -7, 7)
    else:
        low = np.minimum(w.min(axis=-1, keepdims=True), 0)
        high = np.maximum(w.max(axis=-1, keepdims=True), 0)
        scale = high / 15 - low / 15
        zp = np.rint(-low / scale)
        codes = ref_onnx_quantize_linear(w, scale, zp, 0, 15)
    kernels = ref_onnx_dequantize_linear(codes, scale, zp, x.dtype).astype(np.float32)

    # Each forward carry and each cotangent rounds after the FP32 product.
    y = np.asarray(x, np.float32)
    for kernel in kernels:
        y = (y @ kernel.T).astype(x.dtype).astype(np.float32)
    dy = 2 * y
    for kernel in reversed(kernels):
        dy = (dy @ kernel).astype(x.dtype).astype(np.float32)

    assert actual.shape == x.shape and actual.dtype == x.dtype
    # Allow BF16 rounding across the six contractions, including small residuals.
    error = np.linalg.norm(np.asarray(actual, np.float32) - dy) / np.linalg.norm(dy)
    assert error <= 1e-2, (signed, weights.shape, error)


def build_raw_npy_bytes(
    *,
    descr: str,
    shape: tuple[int, ...],
    raw_payload: bytes,
    fortran_order: bool = False,
    version: tuple[int, int] = (1, 0),
    extra_header_padding: int = 0,
) -> bytes:
    """Construct a raw .npy byte block with explicit version, descr, and payload."""
    major, minor = version
    header_dict = f"{{'descr': {descr!r}, 'fortran_order': {fortran_order!r}, 'shape': {shape!r}, }}"
    header_bytes = header_dict.encode("latin1")
    magic = b"\x93NUMPY" + bytes([major, minor])
    prefix_len = len(magic) + (2 if major == 1 else 4)
    total_header = len(header_bytes) + extra_header_padding + 1
    align_pad = (-((prefix_len + total_header) % 64)) % 64
    padded = header_bytes + b" " * (extra_header_padding + align_pad) + b"\n"
    if major == 1:
        len_bytes = struct.pack("<H", len(padded))
    else:
        len_bytes = struct.pack("<I", len(padded))
    return magic + len_bytes + padded + raw_payload


def build_npy_stream(arrays: list[Any], *, fortran_order: bool = False) -> io.BytesIO:
    """Serialize a sequence of arrays (including custom 1-byte ml_dtypes) as concatenated .npy streams."""
    buf = io.BytesIO()
    for arr in arrays:
        np_arr = np.asarray(arr)
        if fortran_order and np_arr.ndim >= 2:
            np_arr = np.asfortranarray(np_arr)
        np.save(buf, np_arr, allow_pickle=False)
    buf.seek(0)
    return buf


def partition_tree_with_none(tree: Any, filter_spec: Any) -> tuple[Any, Any]:
    """Pure-JAX eqx.partition simulator replacing non-matching leaves with None."""
    if callable(filter_spec):
        mask = jtu.tree_map(filter_spec, tree)
    else:
        mask = filter_spec
    left = jtu.tree_map(lambda leaf, keep: leaf if keep else None, tree, mask)
    right = jtu.tree_map(lambda leaf, keep: None if keep else leaf, tree, mask)
    return left, right


def combine_tree_with_none(left: Any, right: Any) -> Any:
    """Pure-JAX eqx.combine simulator merging two complementary None-masked trees."""
    return jtu.tree_map(
        lambda a, b: a if a is not None else b, left, right, is_leaf=lambda x: x is None
    )


def assert_bitwise_equal(
    actual: Any, expected: Any, *, check_dtype: bool = True
) -> None:
    """Assert arrays match bitwise (including NaN positions and -0.0 vs +0.0 on float32)."""
    if check_dtype:
        a = np.asarray(actual)
        b = np.asarray(expected)
        assert a.dtype == b.dtype
        assert a.shape == b.shape
        a_f32 = a.astype(np.float32) if a.dtype != np.float32 else a
        b_f32 = b.astype(np.float32) if b.dtype != np.float32 else b
        np.testing.assert_array_equal(np.isnan(a_f32), np.isnan(b_f32))
        mask = ~np.isnan(a_f32)
        if a.dtype == np.float32:
            np.testing.assert_array_equal(
                a[mask].view(np.uint32), b[mask].view(np.uint32)
            )
        else:
            np.testing.assert_array_equal(a[mask], b[mask])
        return

    a = np.asarray(actual, dtype=np.float32)
    b = np.asarray(expected, dtype=np.float32)
    assert a.shape == b.shape
    a_nan = np.isnan(a)
    b_nan = np.isnan(b)
    np.testing.assert_array_equal(a_nan, b_nan)
    mask = ~a_nan
    np.testing.assert_array_equal(a[mask].view(np.uint32), b[mask].view(np.uint32))
