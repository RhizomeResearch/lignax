"""Sub-byte checkpoint packing codec and 1-byte ml_dtypes deserialization helper."""

from __future__ import annotations

import ast
from collections.abc import Callable
import math
import struct
from typing import TYPE_CHECKING, Any, BinaryIO

import jax
import jax.numpy as jnp
import numpy as np

from lignax.formats import Format, IntFormat, compute_pad_last, lanes_per_byte

if TYPE_CHECKING:
    from jax import Array

_MAX_NPY_HEADER_LEN = 65536

_CUSTOM_1BYTE_ML_DTYPES: dict[str, str] = {
    "int2": "V1",
    "uint2": "V1",
    "int4": "V1",
    "uint4": "V1",
    "float4_e2m1fn": "V1",
    "float8_e4m3fn": "V1",
    "float8_e8m0fnu": "V1",
    "float8_e5m2": "f1",
}


def pack_values(values: Array, fmt: Format) -> tuple[Array, bool, int]:
    """Pack sub-byte native ml_dtypes codes into last-axis LSB-first uint8 lanes.

    Formats with ``bits >= 5`` and 0D scalars are no-ops returning ``(values, False, 0)``.
    """
    if fmt.bits >= 5 or values.ndim == 0:
        return values, False, 0

    expected_dt = jnp.dtype(fmt.native_dtype)
    if values.dtype != expected_dt:
        msg = f"pack_values expected values.dtype={expected_dt} for format {fmt.name!r}, got {values.dtype}"
        raise ValueError(msg)

    lanes = lanes_per_byte(fmt.bits)
    w = 8 // lanes
    lane_mask = (1 << w) - 1
    pad_last = compute_pad_last(values.shape[-1], fmt.bits)

    if fmt.native_dtype == "float4_e2m1fn":
        u = jax.lax.bitcast_convert_type(values, jnp.uint4).astype(jnp.uint8)
    else:
        u = (values.astype(jnp.int32) & jnp.int32(lane_mask)).astype(jnp.uint8)

    if pad_last > 0:
        pad_width = (*(((0, 0),) * (u.ndim - 1)), (0, pad_last))
        u = jnp.pad(u, pad_width, mode="constant", constant_values=jnp.uint8(0))

    grouped = u.reshape(*u.shape[:-1], u.shape[-1] // lanes, lanes)
    if lanes == 2:
        packed = grouped[..., 0] | (grouped[..., 1] << jnp.uint8(4))
    else:
        packed = (
            grouped[..., 0]
            | (grouped[..., 1] << jnp.uint8(2))
            | (grouped[..., 2] << jnp.uint8(4))
            | (grouped[..., 3] << jnp.uint8(6))
        )
    return packed, True, pad_last


def unpack_values(packed_values: Array, fmt: Format, pad_last: int) -> Array:
    """Unpack last-axis LSB-first uint8 lanes back to native ml_dtypes codes."""
    if fmt.bits >= 5:
        msg = f"Cannot unpack format {fmt.name!r} with bits={fmt.bits} >= 5"
        raise ValueError(msg)
    if packed_values.dtype != jnp.uint8:
        msg = f"unpack_values requires uint8 packed_values, got {packed_values.dtype}"
        raise ValueError(msg)
    lanes = lanes_per_byte(fmt.bits)
    if type(pad_last) is not int or not (0 <= pad_last < lanes):
        msg = f"pad_last must satisfy 0 <= pad_last < {lanes}, got {pad_last!r}"
        raise ValueError(msg)
    if packed_values.ndim == 0:
        msg = "Cannot unpack a 0D array"
        raise ValueError(msg)

    w = 8 // lanes
    lane_mask = jnp.uint8((1 << w) - 1)
    if lanes == 2:
        lanes_u8 = jnp.stack(
            [packed_values & lane_mask, (packed_values >> jnp.uint8(4)) & lane_mask],
            axis=-1,
        )
    else:
        lanes_u8 = jnp.stack(
            [(packed_values >> jnp.uint8(2 * k)) & lane_mask for k in range(4)],
            axis=-1,
        )

    flat_last = packed_values.shape[-1] * lanes
    if pad_last > flat_last:
        msg = f"pad_last ({pad_last}) exceeds unpacked lane count ({flat_last})"
        raise ValueError(msg)
    unpacked_u8 = lanes_u8.reshape(*packed_values.shape[:-1], flat_last)
    if pad_last > 0:
        unpacked_u8 = unpacked_u8[..., : flat_last - pad_last]

    if fmt.native_dtype == "float4_e2m1fn":
        return jax.lax.bitcast_convert_type(
            unpacked_u8.astype(jnp.uint4), jnp.float4_e2m1fn
        )
    if isinstance(fmt, IntFormat) and fmt.signed:
        sign_bit = jnp.int32(1 << (w - 1))
        signed_i32 = (unpacked_u8.astype(jnp.int32) ^ sign_bit) - sign_bit
        return signed_i32.astype(jnp.dtype(fmt.native_dtype))
    return unpacked_u8.astype(jnp.dtype(fmt.native_dtype))


def _read_exact(f: BinaryIO, n: int) -> bytes:
    if n == 0:
        return b""
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = f.read(remaining)
        if not chunk:
            msg = f"Truncated .npy stream: expected {n} bytes, got {n - remaining}"
            raise ValueError(msg)
        chunks.append(chunk)
        remaining -= len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _read_into_u8(f: BinaryIO, nbytes: int) -> np.ndarray:
    u8 = np.empty(nbytes, dtype=np.uint8)
    if nbytes == 0:
        return u8
    readinto = getattr(f, "readinto", None)
    if callable(readinto):
        mv = memoryview(u8)
        offset = 0
        while offset < nbytes:
            n = readinto(mv[offset:])
            if not isinstance(n, int) or n <= 0:
                msg = f"Truncated .npy payload: expected {nbytes} bytes, got {offset}"
                raise ValueError(msg)
            offset += n
        return u8
    raw = _read_exact(f, nbytes)
    u8[:] = np.frombuffer(raw, dtype=np.uint8)
    return u8


def _load_1byte_ml_dtype(
    f: BinaryIO,
    expected_shape: tuple[int, ...],
    target_dtype: np.dtype[Any],
) -> np.ndarray:
    major, _minor = np.lib.format.read_magic(f)
    if major == 1:
        header_len = struct.unpack("<H", _read_exact(f, 2))[0]
    elif major in (2, 3):
        header_len = struct.unpack("<I", _read_exact(f, 4))[0]
    else:
        msg = f"Unsupported .npy format major version: {major}"
        raise ValueError(msg)

    if header_len > _MAX_NPY_HEADER_LEN:
        msg = f".npy header length {header_len} exceeds maximum allowed {_MAX_NPY_HEADER_LEN} bytes"
        raise ValueError(msg)

    header_bytes = _read_exact(f, header_len)
    encoding = "utf-8" if major == 3 else "latin1"
    try:
        hdr = ast.literal_eval(header_bytes.decode(encoding))
    except (
        SyntaxError,
        ValueError,
        TypeError,
        UnicodeDecodeError,
        RecursionError,
    ) as exc:
        msg = f"Malformed .npy header: {exc}"
        raise ValueError(msg) from exc

    if not isinstance(hdr, dict) or set(hdr.keys()) != {
        "descr",
        "fortran_order",
        "shape",
    }:
        msg = "Malformed .npy header dictionary"
        raise ValueError(msg)

    descr = hdr["descr"]
    expected_suffix = _CUSTOM_1BYTE_ML_DTYPES[target_dtype.name]
    if (
        not isinstance(descr, str)
        or len(descr) != 3
        or descr[0] not in "<|>"
        or descr[1:] != expected_suffix
    ):
        msg = f"Invalid .npy descr {descr!r} for dtype {target_dtype.name!r} (expected suffix {expected_suffix!r})"
        raise ValueError(msg)

    fortran_order = hdr["fortran_order"]
    if type(fortran_order) is not bool:
        msg = f"Invalid .npy fortran_order {fortran_order!r}"
        raise ValueError(msg)

    raw_shape = hdr["shape"]
    if (
        not isinstance(raw_shape, tuple)
        or not all(type(d) is int and d >= 0 for d in raw_shape)
        or raw_shape != expected_shape
    ):
        msg = (
            f".npy shape mismatch: file has {raw_shape!r}, expected {expected_shape!r}"
        )
        raise ValueError(msg)

    nbytes = math.prod(expected_shape)
    u8 = _read_into_u8(f, nbytes)
    order = "F" if fortran_order else "C"
    return u8.view(target_dtype).reshape(expected_shape, order=order)


def deserialise_filter_spec(
    f: BinaryIO,
    x: Any,
    *,
    fallback: Callable[[BinaryIO, Any], Any] | None = None,
) -> Any:
    """Pure-JAX drop-in replacement for eqx.default_deserialise_filter_spec supporting 1-byte ml_dtypes."""
    if isinstance(x, (jax.Array, jax.ShapeDtypeStruct, np.ndarray, np.generic)):
        if jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
            if fallback is not None:
                return fallback(f, x)
            return x
        dt = np.dtype(x.dtype)
        if dt.name in _CUSTOM_1BYTE_ML_DTYPES:
            shape = () if isinstance(x, np.generic) else tuple(x.shape)
            arr = _load_1byte_ml_dtype(f, shape, dt)
            if isinstance(x, np.generic):
                return arr[()]
            if isinstance(x, np.ndarray):
                return arr
            return jnp.asarray(arr)

        if isinstance(x, (jax.Array, jax.ShapeDtypeStruct)):
            loaded = jnp.load(f, allow_pickle=False)
            if loaded.shape != x.shape or loaded.dtype != x.dtype:
                msg = (
                    f"Loaded array mismatch: got shape={loaded.shape}, dtype={loaded.dtype}; "
                    f"expected shape={x.shape}, dtype={x.dtype}"
                )
                raise ValueError(msg)
            return loaded

        if isinstance(x, np.ndarray):
            loaded_np = np.load(f, allow_pickle=False)
            if dt == np.dtype(jnp.bfloat16) and loaded_np.dtype == np.dtype("V2"):
                loaded_np = loaded_np.view(dt)
            if loaded_np.shape != x.shape or loaded_np.dtype != dt:
                msg = (
                    f"Loaded ndarray mismatch: got shape={loaded_np.shape}, dtype={loaded_np.dtype}; "
                    f"expected shape={x.shape}, dtype={dt}"
                )
                raise ValueError(msg)
            return loaded_np

        # Non-1-byte np.generic scalar
        out_scalar = np.load(f, allow_pickle=False)
        if dt == np.dtype(jnp.bfloat16) and out_scalar.dtype == np.dtype("V2"):
            out_scalar = out_scalar.view(dt)
        if out_scalar.shape != () or out_scalar.dtype != dt:
            msg = (
                f"Expected scalar .npy payload for {type(x).__name__} ({dt}), "
                f"got shape={out_scalar.shape}, dtype={out_scalar.dtype}"
            )
            raise ValueError(msg)
        val = out_scalar[()]
        if type(val) is type(x):
            return val
        return type(x)(out_scalar.item())

    if isinstance(x, (bool, int, float, complex)):
        out = np.load(f, allow_pickle=False)
        if out.shape != () or out.dtype.kind == "V":
            msg = f"Expected scalar .npy payload for {type(x).__name__}, got shape={out.shape}, dtype={out.dtype}"
            raise ValueError(msg)
        return type(x)(out.item())

    if fallback is not None:
        return fallback(f, x)
    return x


__all__ = [
    "deserialise_filter_spec",
    "pack_values",
    "unpack_values",
]
