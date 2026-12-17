"""Sub-byte checkpoint packing codec and 1-byte ml_dtypes deserialization helper."""

from __future__ import annotations

import ast
import math
import struct
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, BinaryIO

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np

from lignax.formats import (
    CodebookFormat,
    Format,
    IntFormat,
    _widen_codes,
    compute_pad_last,
    lanes_per_byte,
)

if TYPE_CHECKING:
    from jax import Array

    from lignax.spec import EncodingLayout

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

_SUBBYTE_HOST_DTYPES: dict[str, np.dtype[Any]] = {
    "int2": np.dtype(ml_dtypes.int2),
    "uint2": np.dtype(ml_dtypes.uint2),
    "int4": np.dtype(ml_dtypes.int4),
    "uint4": np.dtype(ml_dtypes.uint4),
    "float4_e2m1fn": np.dtype(ml_dtypes.float4_e2m1fn),
}


def _native_host_dtype(fmt: Format) -> np.dtype[Any]:
    sub = _SUBBYTE_HOST_DTYPES.get(fmt.native_dtype)
    if sub is not None:
        return sub
    return np.dtype(fmt.native_dtype)


def _empty_aligned_u8(shape: tuple[int, ...], align_bytes: int) -> np.ndarray:
    nbytes = math.prod(shape)
    if align_bytes == 1:
        return np.empty(shape, dtype=np.uint8)
    if nbytes == 0:
        raw = np.empty(align_bytes, dtype=np.uint8)
        offset = (-raw.ctypes.data) % align_bytes
        # Slice a 1-byte aligned window first; NumPy's empty raw[offset:offset] skips adding offset.
        return raw[offset : offset + 1][:0].reshape(shape)
    raw = np.empty(nbytes + align_bytes - 1, dtype=np.uint8)
    offset = (-raw.ctypes.data) % align_bytes
    return raw[offset : offset + nbytes].reshape(shape)


_VALIDATE_CHUNK_SIZE = 65536


def _has_uint8_in_open_interval(u8: np.ndarray, lo_excl: int, hi_excl: int) -> bool:
    """Return True if any element of ``u8`` satisfies ``lo_excl < x < hi_excl`` using O(1) extra memory."""
    if u8.ndim == 0:
        v = int(u8)
        return lo_excl < v < hi_excl
    lo_u8 = np.uint8(lo_excl)
    hi_u8 = np.uint8(hi_excl)
    with np.nditer(
        u8,
        flags=["external_loop", "buffered"],
        op_flags=[["readonly"]],
        buffersize=_VALIDATE_CHUNK_SIZE,
    ) as it:
        while not it.finished:
            chunk = it[0]
            if bool(np.any((chunk > lo_u8) & (chunk < hi_u8))):
                return True
            it.iternext()
    return False


def validate_codes_host(codes: np.ndarray, fmt: Format) -> None:
    """Validate untrusted host code values against ``fmt`` bounds in pure NumPy."""
    if not isinstance(codes, np.ndarray):
        msg = (
            f"validate_codes_host requires a numpy.ndarray, got {type(codes).__name__}"
        )
        raise TypeError(msg)
    expected_dt = _native_host_dtype(fmt)
    if codes.dtype != expected_dt:
        msg = f"validate_codes_host expected codes.dtype={expected_dt} for format {fmt.name!r}, got {codes.dtype}"
        raise ValueError(msg)
    if codes.size == 0:
        return

    if isinstance(fmt, IntFormat):
        qmin_i = int(fmt.qmin)
        qmax_i = int(fmt.qmax)
        if fmt.native_dtype in ("int2", "uint2", "int4", "uint4"):
            container_bits = 2 if fmt.native_dtype in ("int2", "uint2") else 4
            container_mask = (1 << container_bits) - 1
            if fmt.signed:
                full_min = -(1 << (container_bits - 1))
                full_max = (1 << (container_bits - 1)) - 1
                if qmin_i == full_min and qmax_i == full_max:
                    return
                u8 = codes.view(np.uint8)
                neg_min = (1 << container_bits) + qmin_i
                out_of_range = int(
                    u8.max()
                ) > container_mask or _has_uint8_in_open_interval(u8, qmax_i, neg_min)
            else:
                if qmin_i == 0 and qmax_i == container_mask:
                    return
                u8 = codes.view(np.uint8)
                out_of_range = int(u8.max()) > qmax_i
            if out_of_range:
                msg = (
                    f"Code values out of range for format {fmt.name!r} "
                    f"(expected [{qmin_i}, {qmax_i}])"
                )
                raise ValueError(msg)
            return

        info = np.iinfo(expected_dt)
        if qmin_i == info.min and qmax_i == info.max:
            return
        if int(codes.min()) < qmin_i or int(codes.max()) > qmax_i:
            msg = (
                f"Code values out of range for format {fmt.name!r} "
                f"(expected [{qmin_i}, {qmax_i}])"
            )
            raise ValueError(msg)
        return

    if isinstance(fmt, CodebookFormat):
        n_levels = len(fmt.levels)
        if fmt.native_dtype == "uint8" and n_levels == 256:
            return
        u8 = codes.view(np.uint8)
        if int(u8.max()) >= n_levels:
            msg = (
                f"Codebook indices out of range for format {fmt.name!r} "
                f"(expected [0, {n_levels - 1}])"
            )
            raise ValueError(msg)
        return


_BYTE_DTYPES: dict[str, str] = {
    "int2": "int8",
    "uint2": "uint8",
    "int4": "int8",
    "uint4": "uint8",
    "float4_e2m1fn": "float8_e4m3fn",
}


def _whole_byte_dtype(dtype: np.dtype[Any]) -> np.dtype[Any]:
    return jnp.dtype(_BYTE_DTYPES.get(dtype.name, dtype.name))


def _to_whole_bytes(codes: Array) -> Array:
    """CUDA scans require byte-aligned slices for GPTQ and saved GEMM operands."""
    return _widen_codes(codes).astype(_whole_byte_dtype(codes.dtype))


def _unpacked_shape(
    shape: tuple[int, ...],
    fmt: Format,
    pad_last: int,
    tail: tuple[int, ...],
    *,
    row_ndim: int,
) -> tuple[int, ...]:
    lanes = lanes_per_byte(fmt.bits)
    if not shape:
        raise ValueError("packed=True is not valid for 0D scalar QArray")
    if type(pad_last) is not int or not (0 <= pad_last < lanes):
        raise ValueError(
            f"pad_last must satisfy 0 <= pad_last < {lanes}, got {pad_last}"
        )
    width = shape[-1] * lanes - pad_last
    if width < 0:
        raise ValueError(f"Invalid packed shape {shape} with pad_last={pad_last}")
    if row_ndim == 1 and tail == ():
        return (*shape[:-1], width)
    if (
        type(tail) is not tuple
        or row_ndim == 1
        or len(tail) != row_ndim
        or any(type(d) is not int or d <= 0 for d in tail)
        or math.prod(tail) != width
    ):
        raise ValueError(
            f"Invalid unpacked_tail_shape={tail!r} for packed width {width}"
        )
    return (*shape[:-1], *tail)


def _host_logical_shape(layout: EncodingLayout, fmt: Format) -> tuple[int, ...]:
    if not layout.packed:
        return layout.values.shape
    if fmt.bits > 4:
        raise ValueError("Invalid packed layout")
    tail = layout.unpacked_tail_shape
    return _unpacked_shape(
        layout.values.shape, fmt, layout.pad_last, tail, row_ndim=len(tail) or 1
    )


def pack_values_host(
    values: np.ndarray, fmt: Format, *, layout: EncodingLayout | None = None
) -> tuple[np.ndarray, bool, int]:
    """Pack sub-byte native ml_dtypes codes into last-axis LSB-first uint8 lanes in pure NumPy.

    Pass the target packed ``layout`` to flatten a multi-axis row before encoding.
    Formats with ``bits >= 5`` and 0D scalars are no-ops returning ``(values, False, 0)``.
    """
    if not isinstance(values, np.ndarray):
        msg = f"pack_values_host requires a numpy.ndarray, got {type(values).__name__}"
        raise TypeError(msg)
    expected_dt = _native_host_dtype(fmt)
    if values.dtype != expected_dt:
        msg = f"pack_values_host expected values.dtype={expected_dt} for format {fmt.name!r}, got {values.dtype}"
        raise ValueError(msg)
    if layout is not None:
        if layout.packed != (
            fmt.bits <= 4 and values.ndim > 0
        ) or values.shape != _host_logical_shape(layout, fmt):
            raise ValueError("Values shape or packing does not match target layout")
        tail = layout.unpacked_tail_shape
        if tail:
            values = values.reshape((*layout.values.shape[:-1], math.prod(tail)))
    if fmt.bits >= 5 or values.ndim == 0:
        return values, False, 0
    if fmt.native_dtype not in _SUBBYTE_HOST_DTYPES:
        msg = (
            f"pack_values_host does not support sub-byte format {fmt.name!r} "
            f"with native_dtype={fmt.native_dtype!r}"
        )
        raise ValueError(msg)

    lanes = lanes_per_byte(fmt.bits)
    w = 8 // lanes
    lane_mask = np.uint8((1 << w) - 1)
    logical_last = values.shape[-1]
    pad_last = compute_pad_last(logical_last, fmt.bits)
    packed_last = (logical_last + pad_last) // lanes
    packed_shape = (*values.shape[:-1], packed_last)

    if values.size == 0:
        return np.empty(packed_shape, dtype=np.uint8), True, pad_last

    u = values.view(np.uint8)
    packed = np.empty(packed_shape, dtype=np.uint8)
    np.bitwise_and(u[..., 0::lanes], lane_mask, out=packed)
    tmp: np.ndarray | None = None
    for k in range(1, lanes):
        src_k = u[..., k::lanes]
        n_k = src_k.shape[-1]
        if n_k > 0:
            if tmp is None:
                tmp = np.empty(src_k.shape, dtype=np.uint8)
            tmp_k = tmp[..., :n_k]
            np.bitwise_and(src_k, lane_mask, out=tmp_k)
            np.left_shift(tmp_k, np.uint8(k * w), out=tmp_k)
            packed[..., :n_k] |= tmp_k
    return packed, True, pad_last


def _check_packed_host(
    packed_values: np.ndarray,
    fmt: Format,
    pad_last: int,
    layout: EncodingLayout | None,
) -> None:
    if not isinstance(packed_values, np.ndarray):
        msg = f"unpack_values_host requires a numpy.ndarray, got {type(packed_values).__name__}"
        raise TypeError(msg)
    if fmt.bits >= 5:
        msg = f"Cannot unpack format {fmt.name!r} with bits={fmt.bits} >= 5"
        raise ValueError(msg)
    if fmt.native_dtype not in _SUBBYTE_HOST_DTYPES:
        msg = (
            f"unpack_values_host does not support sub-byte format {fmt.name!r} "
            f"with native_dtype={fmt.native_dtype!r}"
        )
        raise ValueError(msg)
    if packed_values.dtype != np.uint8:
        msg = f"unpack_values_host requires uint8 packed_values, got {packed_values.dtype}"
        raise ValueError(msg)
    lanes = lanes_per_byte(fmt.bits)
    if type(pad_last) is not int or not (0 <= pad_last < lanes):
        msg = f"pad_last must satisfy 0 <= pad_last < {lanes}, got {pad_last!r}"
        raise ValueError(msg)
    if packed_values.ndim == 0:
        msg = "Cannot unpack a 0D array"
        raise ValueError(msg)
    flat_last = packed_values.shape[-1] * lanes
    if pad_last > flat_last:
        msg = f"pad_last ({pad_last}) exceeds unpacked lane count ({flat_last})"
        raise ValueError(msg)

    if layout is not None:
        if (
            not layout.packed
            or layout.pad_last != pad_last
            or packed_values.shape != layout.values.shape
        ):
            raise ValueError("Packed values shape or padding does not match layout")
        _host_logical_shape(layout, fmt)
    if pad_last > 0 and packed_values.size > 0:
        pad_mask = np.uint8(0xFF & (0xFF << ((lanes - pad_last) * (8 // lanes))))
        with np.nditer(
            packed_values[..., -1],
            flags=["external_loop", "buffered"],
            buffersize=_VALIDATE_CHUNK_SIZE,
        ) as chunks:
            while not chunks.finished:
                if np.any(chunks[0] & pad_mask):
                    raise ValueError(
                        f"Non-zero trailing padding bits detected in packed_values for format {fmt.name!r} (pad_last={pad_last})"
                    )
                chunks.iternext()


def validate_packed_values_host(
    packed_values: np.ndarray,
    fmt: Format,
    pad_last: int,
    *,
    layout: EncodingLayout | None = None,
) -> None:
    """Validate packed rows without materializing the unpacked tensor.

    Pass the expected packed layout to reject truncated or mis-shaped buffers.
    Padding is checked per row independently of the 64 KiB validation chunks.
    """
    _check_packed_host(packed_values, fmt, pad_last, layout)
    lanes = lanes_per_byte(fmt.bits)
    width = 8 // lanes
    if packed_values.size == 0:
        return
    if isinstance(fmt, IntFormat):
        if fmt.bits == width and not fmt.narrow:
            return
    elif not isinstance(fmt, CodebookFormat) or len(fmt.levels) == 1 << width:
        return
    mask = np.uint8((1 << width) - 1)
    dtype = _SUBBYTE_HOST_DTYPES[fmt.native_dtype]
    with np.nditer(
        packed_values,
        flags=["external_loop", "buffered"],
        buffersize=_VALIDATE_CHUNK_SIZE,
    ) as chunks:
        while not chunks.finished:
            for k in range(lanes):
                codes = (chunks[0] >> np.uint8(k * width)) & mask
                validate_codes_host(codes.view(dtype), fmt)
            chunks.iternext()


def unpack_values_host(
    packed_values: np.ndarray,
    fmt: Format,
    pad_last: int,
    *,
    align_bytes: int = 64,
    layout: EncodingLayout | None = None,
) -> np.ndarray:
    """Unpack LSB-first lanes, restoring the logical tail from the supplied packed layout."""
    _check_packed_host(packed_values, fmt, pad_last, layout)
    if (
        type(align_bytes) is not int
        or align_bytes < 1
        or (align_bytes & (align_bytes - 1)) != 0
    ):
        msg = f"align_bytes must be a positive power-of-two int, got {align_bytes!r}"
        raise ValueError(msg)

    lanes = lanes_per_byte(fmt.bits)
    flat_last = packed_values.shape[-1] * lanes
    w = 8 // lanes
    lane_mask = np.uint8((1 << w) - 1)
    valid_lanes = lanes - pad_last
    out_shape = (*packed_values.shape[:-1], flat_last - pad_last)
    out_u8 = _empty_aligned_u8(out_shape, align_bytes)
    if packed_values.size > 0:
        np.bitwise_and(packed_values, lane_mask, out=out_u8[..., 0::lanes])
        for k in range(1, lanes):
            src = packed_values if k < valid_lanes else packed_values[..., :-1]
            if src.shape[-1] > 0:
                dst = out_u8[..., k::lanes]
                np.right_shift(src, np.uint8(k * w), out=dst)
                if k < lanes - 1:
                    dst &= lane_mask

    out = out_u8.view(_SUBBYTE_HOST_DTYPES[fmt.native_dtype])
    validate_codes_host(out, fmt)
    return out if layout is None else out.reshape(_host_logical_shape(layout, fmt))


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
    pad_last = compute_pad_last(values.shape[-1], fmt.bits)
    return _pack_lanes(values, lanes, pad_last), True, pad_last


@jax.jit(static_argnames=("lanes", "pad_last"), inline=True)
def _pack_lanes(values: Array, lanes: int, pad_last: int) -> Array:
    lane_mask = (1 << (8 // lanes)) - 1
    if values.dtype == jnp.float4_e2m1fn:
        u = jax.lax.bitcast_convert_type(values, jnp.uint4).astype(jnp.uint8)
    else:
        u = _widen_codes(values).astype(jnp.uint8) & jnp.uint8(lane_mask)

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
    return packed


@jax.jit(static_argnames=("fmt", "pad_last"), inline=True)
def unpack_values(packed_values: Array, fmt: Format, pad_last: int) -> Array:
    """Unpack last-axis LSB-first uint8 lanes back to native ml_dtypes codes."""
    return _unpack_for_decode(packed_values, fmt, pad_last).astype(
        jnp.dtype(fmt.native_dtype)
    )


@jax.jit(static_argnames=("fmt", "pad_last"), inline=True)
def _unpack_for_decode(packed_values: Array, fmt: Format, pad_last: int) -> Array:
    """Keep two-bit integer lanes in bytes to avoid materializing a widened buffer on CUDA."""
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
    # Extract all lanes together. Stacking separate slices lets GPU XLA
    # propagate sub-byte layouts through a uint8 reshape during autodiff.
    shifts = jnp.arange(lanes, dtype=jnp.uint8) * jnp.uint8(w)
    lanes_u8 = (packed_values[..., None] >> shifts) & lane_mask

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
    codes = unpacked_u8
    if isinstance(fmt, IntFormat):
        if fmt.signed:
            sign_bit = jnp.int8(1 << (w - 1))
            codes = (codes.astype(jnp.int8) ^ sign_bit) - sign_bit
        if fmt.bits == 2:
            return codes
    return codes.astype(jnp.dtype(fmt.native_dtype))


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
    "pack_values_host",
    "unpack_values",
    "unpack_values_host",
    "validate_codes_host",
    "validate_packed_values_host",
]
