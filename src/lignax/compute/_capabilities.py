"""Lazy hardware capability probes and pure-Python static Policy explainer."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax
import jax.core
import jax.numpy as jnp
import ml_dtypes

from lignax.compute._policy import (
    _VALID_BACKENDS,
    GemmRole,
    GemmSpec,
    HighPrecisionPass,
    LoweringKind,
    OperandSpec,
    PassSpec,
    Policy,
    ScaledMatmulFormat,
    _block2d_free_and_contract_sizes,
    _canonicalize_qarray_encoding,
    _is_transposition_invariant_canonical,
    _is_valid_dim,
    _normalize_dot_dims,
    _operand_contract_multiple,
    classify_gemm_operands,
)
from lignax.errors import ComputeCompatibilityError
from lignax.qarray import QArray
from lignax.spec import Block2D, Encoding

if TYPE_CHECKING:
    from jax import Device

_PROBE_CACHE: dict[tuple[Any, ...], bool] = {}


@dataclass(frozen=True)
class Capabilities:
    """Host-only diagnostic report describing active device metadata and native GEMM support."""

    platform: str
    device_kind: str
    compute_capability: tuple[int, int] | None
    jax_version: str
    ml_dtypes_version: str
    native_fp8: bool
    native_scaled_matmul_mxfp8: bool
    native_scaled_matmul_nvfp4: bool
    native_scaled_matmul_mxfp4: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "platform": self.platform,
            "device_kind": self.device_kind,
            "compute_capability": (
                list(self.compute_capability)
                if self.compute_capability is not None
                else None
            ),
            "jax_version": self.jax_version,
            "ml_dtypes_version": self.ml_dtypes_version,
            "native_fp8": self.native_fp8,
            "native_scaled_matmul_mxfp8": self.native_scaled_matmul_mxfp8,
            "native_scaled_matmul_nvfp4": self.native_scaled_matmul_nvfp4,
            "native_scaled_matmul_mxfp4": self.native_scaled_matmul_mxfp4,
        }


@dataclass(frozen=True)
class GemmExplanation:
    """Pure-Python static analysis of one canonical GEMM pass."""

    gemm: str
    canonical_lhs_shape: tuple[Any, ...]
    canonical_rhs_shape: tuple[Any, ...]
    contracting_pad: int
    free_axis_aligned: bool
    lowering: LoweringKind
    hardware_native: bool | None
    error: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "gemm": self.gemm,
            "canonical_lhs_shape": [
                d if type(d) is int else str(d) for d in self.canonical_lhs_shape
            ],
            "canonical_rhs_shape": [
                d if type(d) is int else str(d) for d in self.canonical_rhs_shape
            ],
            "contracting_pad": self.contracting_pad,
            "free_axis_aligned": self.free_axis_aligned,
            "lowering": self.lowering,
            "hardware_native": self.hardware_native,
            "error": self.error,
        }


@dataclass(frozen=True)
class PolicyExplanation:
    """Pure-Python static analysis of a 3-GEMM Policy for given operand shapes and backend."""

    backend: str
    fprop: GemmExplanation
    grad_lhs: GemmExplanation
    grad_rhs: GemmExplanation
    compatible: bool
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "fprop": self.fprop.to_dict(),
            "grad_lhs": self.grad_lhs.to_dict(),
            "grad_rhs": self.grad_rhs.to_dict(),
            "compatible": self.compatible,
            "errors": list(self.errors),
        }

    def __str__(self) -> str:
        status = "compatible" if self.compatible else "incompatible"
        lines = [f"PolicyExplanation: backend={self.backend!r}, status={status}"]
        for pass_exp in (self.fprop, self.grad_lhs, self.grad_rhs):
            hw_str = (
                "unprobed"
                if pass_exp.hardware_native is None
                else ("native" if pass_exp.hardware_native else "non-native")
            )
            line = (
                f"  {pass_exp.gemm}: {pass_exp.canonical_lhs_shape} x "
                f"{pass_exp.canonical_rhs_shape} -> {pass_exp.lowering} "
                f"(pad_k={pass_exp.contracting_pad}, free_aligned={pass_exp.free_axis_aligned}, "
                f"hw={hw_str})"
            )
            if pass_exp.error is not None:
                line = f"{line} [ERROR: {pass_exp.error}]"
            lines.append(line)
        if self.errors:
            lines.append(f"  errors ({len(self.errors)}):")
            for err in self.errors:
                lines.append(f"    - {err}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Lazy Hardware Probing & Target Device Resolution
# ---------------------------------------------------------------------------


def _parse_compute_capability(device: Any) -> tuple[int, int] | None:
    if getattr(device, "platform", "") != "gpu":
        return None
    raw = getattr(device, "compute_capability", None)
    if raw is None:
        return None
    if isinstance(raw, tuple) and len(raw) == 2:
        return (int(raw[0]), int(raw[1]))
    if isinstance(raw, str) and "." in raw:
        parts = raw.split(".", 1)
        try:
            return (int(parts[0]), int(parts[1]))
        except ValueError:
            return None
    return None


def _device_cache_key(device: Any) -> tuple[Any, ...]:
    return (
        str(getattr(device, "platform", "unknown")),
        str(getattr(device, "device_kind", "unknown")),
        _parse_compute_capability(device),
        str(jax.__version__),
        os.environ.get("XLA_FLAGS", ""),
    )


def _resolve_target_device(*operands: Any, gemm: str = "all") -> Device:
    """Resolve concrete target device: operand sharding/devices -> default_device -> devices()[0]."""
    for op in operands:
        arr = op.values if isinstance(op, QArray) else op
        if arr is None:
            continue
        sharding = None
        if isinstance(arr, (jax.Array, jax.core.Tracer)):
            try:
                sharding = jax.typeof(arr).sharding
            except Exception:  # noqa: BLE001
                sharding = getattr(arr, "sharding", None)
        else:
            sharding = getattr(arr, "sharding", None)
        if isinstance(sharding, jax.sharding.NamedSharding):
            mesh = sharding.mesh
            if isinstance(mesh, jax.sharding.Mesh) and mesh.devices.size > 0:
                return mesh.devices.flat[0]
        if isinstance(arr, jax.Array) and not isinstance(arr, jax.core.Tracer):
            try:
                devs = arr.devices()
            except Exception:  # noqa: BLE001
                devs = set()
            if devs:
                return next(iter(devs))

    default_dev = jax.config.jax_default_device
    if (
        default_dev is not None
        and hasattr(default_dev, "platform")
        and hasattr(default_dev, "device_kind")
    ):
        return default_dev

    try:
        devices = jax.devices()
    except Exception:  # noqa: BLE001
        devices = []
    if devices:
        return devices[0]

    raise ComputeCompatibilityError(
        "native",
        gemm,
        "No concrete JAX device runtime is available for require_hardware=True",
    )


def _probe_fn(kind: str, device: Any) -> bool:
    """Compile a minimal HLO probe on CUDA to detect native FP8 / block-scaled GEMM support."""
    if getattr(device, "platform", "") != "gpu":
        return False

    try:
        with jax.ensure_compile_time_eval():
            if hasattr(jax.sharding, "make_single_device_sharding"):
                sharding = jax.sharding.make_single_device_sharding(device)
            else:
                sharding = jax.sharding.SingleDeviceSharding(device)
            if kind == "xla_fp8":
                a = jax.ShapeDtypeStruct((64, 64), jnp.float8_e4m3fn, sharding=sharding)
                b = jax.ShapeDtypeStruct((64, 64), jnp.float8_e4m3fn, sharding=sharding)

                def _fp8_probe(x: jax.Array, y: jax.Array) -> jax.Array:
                    return jax.lax.dot_general(
                        x,
                        y,
                        (((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )

                compiled = (
                    jax.jit(_fp8_probe)
                    .lower(a, b)
                    .compile(compiler_options={"xla_gpu_enable_triton_gemm": False})
                )
                text = compiled.as_text() or ""
                return "__cublas$lt$matmul$f8" in text

            if kind == "mxfp8":
                v_dt, s_dt, s_k = jnp.float8_e4m3fn, jnp.float8_e8m0fnu, 4
            elif kind == "nvfp4":
                v_dt, s_dt, s_k = jnp.float4_e2m1fn, jnp.float8_e4m3fn, 8
            elif kind == "mxfp4":
                v_dt, s_dt, s_k = jnp.float4_e2m1fn, jnp.float8_e8m0fnu, 4
            else:
                return False

            lhs = jax.ShapeDtypeStruct((1, 128, 128), v_dt, sharding=sharding)
            rhs = jax.ShapeDtypeStruct((1, 128, 128), v_dt, sharding=sharding)
            lhs_s = jax.ShapeDtypeStruct((1, 128, s_k), s_dt, sharding=sharding)
            rhs_s = jax.ShapeDtypeStruct((1, 128, s_k), s_dt, sharding=sharding)

            def _scaled_probe(
                x: jax.Array, y: jax.Array, sx: jax.Array, sy: jax.Array
            ) -> jax.Array:
                return jax.nn.scaled_matmul(
                    x, y, sx, sy, preferred_element_type=jnp.float32
                )

            compiled = jax.jit(_scaled_probe).lower(lhs, rhs, lhs_s, rhs_s).compile()
            text = compiled.as_text() or ""
            return "__cudnn$blockScaledDot" in text
    except (RuntimeError, ValueError, TypeError, jax.errors.JaxRuntimeError):
        return False


def _probe_lowering(kind: str, device: Any) -> bool:
    key = (*_device_cache_key(device), kind)
    cached = _PROBE_CACHE.get(key)
    if cached is not None:
        return cached
    result = bool(_probe_fn(kind, device))
    _PROBE_CACHE[key] = result
    return result


def _clear_capabilities_cache() -> None:
    """Clear memoized hardware probe results (test seam)."""
    _PROBE_CACHE.clear()


def _check_hardware_lowering(
    lowering: LoweringKind,
    scaled_fmt: ScaledMatmulFormat | None,
    device: Any,
    *,
    gemm: str,
) -> None:
    """Fail closed with ComputeCompatibilityError if target device lacks active native lowering."""
    if lowering == "xla_fp8":
        if not _probe_lowering("xla_fp8", device):
            raise ComputeCompatibilityError(
                "native",
                gemm,
                f"Device {device.device_kind!r} (platform={device.platform!r}) does not "
                "support native FP8 cuBLASLt GEMMs (__cublas$lt$matmul$f8)",
            )
    elif lowering == "scaled_matmul":
        assert scaled_fmt is not None
        if not _probe_lowering(scaled_fmt, device):
            raise ComputeCompatibilityError(
                "native",
                gemm,
                f"Device {device.device_kind!r} (platform={device.platform!r}) does not "
                f"support native {scaled_fmt} block-scaled GEMMs (__cudnn$blockScaledDot)",
            )


def capabilities(device: Any = None) -> Capabilities:
    """Return memoized host metadata and lazy per-lowering native hardware GEMM support."""
    dev = _resolve_target_device() if device is None else device
    return Capabilities(
        platform=str(getattr(dev, "platform", "unknown")),
        device_kind=str(getattr(dev, "device_kind", "unknown")),
        compute_capability=_parse_compute_capability(dev),
        jax_version=str(jax.__version__),
        ml_dtypes_version=str(ml_dtypes.__version__),
        native_fp8=_probe_lowering("xla_fp8", dev),
        native_scaled_matmul_mxfp8=_probe_lowering("mxfp8", dev),
        native_scaled_matmul_nvfp4=_probe_lowering("nvfp4", dev),
        native_scaled_matmul_mxfp4=_probe_lowering("mxfp4", dev),
    )


# ---------------------------------------------------------------------------
# Pure-Python Static Policy Explainer
# ---------------------------------------------------------------------------


def _extract_explain_operand(
    operand: Any, *, name: str
) -> tuple[tuple[Any, ...], QArray | None]:
    if isinstance(operand, QArray):
        operand._check_integrity()
        return operand.logical_shape, operand
    if isinstance(operand, tuple):
        if not all(_is_valid_dim(d) for d in operand):
            msg = f"{name} shape tuple must contain non-negative ints or symbolic dims, got {operand!r}"
            raise ValueError(msg)
        return operand, None
    if hasattr(operand, "shape"):
        shape = tuple(operand.shape)
        if not all(_is_valid_dim(d) for d in shape):
            msg = f"{name}.shape must contain non-negative ints or symbolic dims, got {shape!r}"
            raise ValueError(msg)
        return shape, None
    msg = (
        f"{name} must be a shape tuple, Array, ShapeDtypeStruct, or unpacked QArray, "
        f"got {type(operand).__name__}"
    )
    raise TypeError(msg)


def _check_free_axis_alignment(
    desc: HighPrecisionPass | OperandSpec | Encoding,
    free_dim: Any,
) -> tuple[bool, str | None]:
    if isinstance(desc, HighPrecisionPass):
        return True, None
    enc = desc if isinstance(desc, Encoding) else desc.encoding
    gran = enc.scales[0].granularity
    if not isinstance(gran, Block2D):
        return True, None
    free_blk, _ = _block2d_free_and_contract_sizes(gran)
    if type(free_dim) is not int:
        return (
            False,
            f"Block2D requires concrete int free axis divisible by {free_blk}, got {free_dim!r}",
        )
    if free_dim == 0 or free_dim % free_blk != 0:
        return (
            False,
            f"Block2D free axis {free_dim} is not divisible by block size {free_blk}",
        )
    return True, None


def _capabilities_support(
    caps: Capabilities,
    lowering: LoweringKind,
    scaled_fmt: ScaledMatmulFormat | None,
) -> bool | None:
    if lowering == "skipped":
        return None
    if lowering == "high_precision":
        return True
    if lowering == "xla_fp8":
        return caps.native_fp8
    if lowering == "scaled_matmul":
        if scaled_fmt == "mxfp8":
            return caps.native_scaled_matmul_mxfp8
        if scaled_fmt == "nvfp4":
            return caps.native_scaled_matmul_nvfp4
        if scaled_fmt == "mxfp4":
            return caps.native_scaled_matmul_mxfp4
    return False


def _resolve_explain_qarray_desc(
    pass_slot: OperandSpec,
    qa: QArray | None,
    q_canon: Encoding | None,
    q_err: str | None,
    *,
    backend: str,
    side: str,
) -> tuple[HighPrecisionPass | OperandSpec | Encoding | None, str | None]:
    if qa is None or isinstance(pass_slot, HighPrecisionPass):
        return pass_slot, None
    if backend == "native":
        if q_err is not None or q_canon is None:
            return None, q_err or f"incompatible {side} QArray orientation"
        return q_canon, None
    return qa.encoding, None


def _explain_single_pass(
    *,
    gemm: GemmRole,
    pass_spec: PassSpec,
    lhs_shape_3d: tuple[Any, ...],
    rhs_shape_3d: tuple[Any, ...],
    lhs_qarray: QArray | None,
    rhs_qarray: QArray | None,
    lhs_q_canon: Encoding | None,
    lhs_q_err: str | None,
    rhs_q_canon: Encoding | None,
    rhs_q_err: str | None,
    is_peer_bwd_qarray: bool,
    peer_qarray_transposition_ok: bool,
    policy: Policy,
    backend: str,
    caps: Capabilities | None,
) -> GemmExplanation:
    _, m_dim, k_dim = lhs_shape_3d
    _, n_dim, _ = rhs_shape_3d

    def _make_exp(
        lowering: LoweringKind,
        *,
        pad_k: int = 0,
        free_aligned: bool = True,
        hw_native: bool | None = None,
        error: str | None = None,
    ) -> GemmExplanation:
        return GemmExplanation(
            gemm=gemm,
            canonical_lhs_shape=lhs_shape_3d,
            canonical_rhs_shape=rhs_shape_3d,
            contracting_pad=pad_k,
            free_axis_aligned=free_aligned,
            lowering=lowering,
            hardware_native=hw_native,
            error=error,
        )

    def _unsupported(error: str | None) -> GemmExplanation:
        return _make_exp(
            "unsupported",
            hw_native=False if caps is not None else None,
            error=error,
        )

    # Packed QArray always fails closed.
    for side, qa in (("lhs", lhs_qarray), ("rhs", rhs_qarray)):
        if qa is not None and qa.packed:
            return _unsupported(
                f"{side} QArray must be unpacked (packed=False); call unpack_tree() first"
            )

    # Backward pass where peer operand is a frozen QArray: handle qarray_bwd rules.
    pass_uses_peer_qarray = isinstance(pass_spec, GemmSpec) and not isinstance(
        pass_spec.rhs, HighPrecisionPass
    )
    if (
        is_peer_bwd_qarray
        and pass_uses_peer_qarray
        and not peer_qarray_transposition_ok
    ):
        if policy.qarray_bwd == "error":
            return _unsupported(
                f"frozen QArray operand in {gemm} is not transposition-invariant; "
                "use Tensor()/square Block2D encoding or Policy(..., qarray_bwd='dequantize_hp')"
            )
        return _make_exp("high_precision", hw_native=None if caps is None else True)

    # Online RHT cannot pair with a frozen QArray.
    if (
        isinstance(pass_spec, GemmSpec)
        and pass_spec.rht is not None
        and (lhs_qarray is not None or rhs_qarray is not None)
    ):
        return _unsupported(
            "online RHT cannot be used on a pass consuming a frozen QArray"
        )

    if isinstance(pass_spec, HighPrecisionPass):
        return _make_exp("high_precision", hw_native=None if caps is None else True)

    # Resolve effective descriptors (frozen QArray supplies its own encoding unless slot is HIGH_PRECISION).
    lhs_desc, lhs_err = _resolve_explain_qarray_desc(
        pass_spec.lhs, lhs_qarray, lhs_q_canon, lhs_q_err, backend=backend, side="lhs"
    )
    if lhs_desc is None:
        return _unsupported(lhs_err)
    rhs_desc, rhs_err = _resolve_explain_qarray_desc(
        pass_spec.rhs, rhs_qarray, rhs_q_canon, rhs_q_err, backend=backend, side="rhs"
    )
    if rhs_desc is None:
        return _unsupported(rhs_err)

    cls = classify_gemm_operands(lhs_desc, rhs_desc, backend)
    if cls.lowering == "unsupported":
        return _unsupported(cls.reason)

    # Contracting alignment & padding check.
    rht_d = 1 if pass_spec.rht is None else pass_spec.rht.block_size
    req_div = math.lcm(
        _operand_contract_multiple(lhs_desc),
        _operand_contract_multiple(rhs_desc),
        rht_d,
        cls.hw_contract_align,
    )

    errors: list[str] = []
    pad_k = 0
    if type(k_dim) is not int:
        errors.append(
            f"contracting dimension must be a concrete integer, got {k_dim!r}"
        )
    elif k_dim > 0 and k_dim % req_div != 0:
        if policy.pad_contracting:
            pad_k = (-k_dim) % req_div
        else:
            errors.append(
                f"contracting dim {k_dim} is not divisible by {req_div} "
                "(set pad_contracting=True to auto-pad)"
            )

    # Free-axis Block2D alignment checks.
    free_l_ok, free_l_err = _check_free_axis_alignment(lhs_desc, m_dim)
    free_r_ok, free_r_err = _check_free_axis_alignment(rhs_desc, n_dim)
    free_aligned = free_l_ok and free_r_ok
    if free_l_err is not None:
        errors.append(f"lhs: {free_l_err}")
    if free_r_err is not None:
        errors.append(f"rhs: {free_r_err}")

    hw_native: bool | None = (
        None
        if caps is None
        else _capabilities_support(caps, cls.lowering, cls.scaled_matmul_format)
    )
    if backend == "native" and hw_native is False:
        fmt_suffix = (
            f" ({cls.scaled_matmul_format})"
            if cls.scaled_matmul_format is not None
            else ""
        )
        errors.append(
            f"device {caps.device_kind!r} does not natively support {cls.lowering}{fmt_suffix}"
            if caps is not None
            else f"hardware does not support {cls.lowering}"
        )

    return _make_exp(
        cls.lowering,
        pad_k=pad_k,
        free_aligned=free_aligned,
        hw_native=hw_native,
        error="; ".join(errors) if errors else None,
    )


def explain_policy(
    policy: Policy,
    lhs: Any,
    rhs: Any,
    dimension_numbers: Any = (((-1,), (-1,)), ((), ())),
    *,
    backend: str = "native",
    capabilities: Capabilities | None = None,
) -> PolicyExplanation:
    """Statically analyze a 3-GEMM Policy in pure Python without device allocation or probes."""
    if not isinstance(policy, Policy):
        msg = f"policy must be a Policy, got {type(policy).__name__}"
        raise TypeError(msg)
    if type(backend) is not str or backend not in _VALID_BACKENDS:
        msg = f"Invalid backend {backend!r}; expected one of {sorted(_VALID_BACKENDS)}"
        raise ValueError(msg)
    if capabilities is not None and not isinstance(capabilities, Capabilities):
        msg = (
            f"capabilities must be a Capabilities instance or None, "
            f"got {type(capabilities).__name__}"
        )
        raise TypeError(msg)

    lhs_shape, lhs_q = _extract_explain_operand(lhs, name="lhs")
    rhs_shape, rhs_q = _extract_explain_operand(rhs, name="rhs")
    dims = _normalize_dot_dims(lhs_shape, rhs_shape, dimension_numbers)

    b_dim, m_dim, n_dim, k_dim = dims.b_flat, dims.m_flat, dims.n_flat, dims.k_flat

    lhs_q_canon, lhs_q_err = (
        _canonicalize_qarray_encoding(
            lhs_q.encoding,
            len(lhs_shape),
            dims.lhs_batch,
            dims.lhs_free,
            dims.lhs_contract,
        )
        if lhs_q is not None
        else (None, None)
    )
    rhs_q_canon, rhs_q_err = (
        _canonicalize_qarray_encoding(
            rhs_q.encoding,
            len(rhs_shape),
            dims.rhs_batch,
            dims.rhs_free,
            dims.rhs_contract,
        )
        if rhs_q is not None
        else (None, None)
    )

    fprop_exp = _explain_single_pass(
        gemm="fprop",
        pass_spec=policy.fprop,
        lhs_shape_3d=(b_dim, m_dim, k_dim),
        rhs_shape_3d=(b_dim, n_dim, k_dim),
        lhs_qarray=lhs_q,
        rhs_qarray=rhs_q,
        lhs_q_canon=lhs_q_canon,
        lhs_q_err=lhs_q_err,
        rhs_q_canon=rhs_q_canon,
        rhs_q_err=rhs_q_err,
        is_peer_bwd_qarray=False,
        peer_qarray_transposition_ok=True,
        policy=policy,
        backend=backend,
        caps=capabilities,
    )

    # grad_lhs (dgrad): skipped when lhs is a frozen QArray.
    if lhs_q is not None:
        grad_lhs_exp = GemmExplanation(
            gemm="grad_lhs",
            canonical_lhs_shape=(b_dim, m_dim, n_dim),
            canonical_rhs_shape=(b_dim, k_dim, n_dim),
            contracting_pad=0,
            free_axis_aligned=True,
            lowering="skipped",
            hardware_native=None,
            error=None,
        )
    else:
        rhs_t_ok = (
            True
            if rhs_q is None
            else (
                rhs_q_canon is not None
                and _is_transposition_invariant_canonical(
                    rhs_q_canon,
                    num_free_axes=len(dims.rhs_free),
                    num_contract_axes=len(dims.rhs_contract),
                )
            )
        )
        grad_lhs_exp = _explain_single_pass(
            gemm="grad_lhs",
            pass_spec=policy.grad_lhs,
            lhs_shape_3d=(b_dim, m_dim, n_dim),
            rhs_shape_3d=(b_dim, k_dim, n_dim),
            lhs_qarray=None,
            rhs_qarray=rhs_q,
            lhs_q_canon=None,
            lhs_q_err=None,
            rhs_q_canon=rhs_q_canon,
            rhs_q_err=rhs_q_err,
            is_peer_bwd_qarray=(rhs_q is not None),
            peer_qarray_transposition_ok=rhs_t_ok,
            policy=policy,
            backend=backend,
            caps=capabilities,
        )

    # grad_rhs (wgrad): skipped when rhs is a frozen QArray.
    if rhs_q is not None:
        grad_rhs_exp = GemmExplanation(
            gemm="grad_rhs",
            canonical_lhs_shape=(b_dim, n_dim, m_dim),
            canonical_rhs_shape=(b_dim, k_dim, m_dim),
            contracting_pad=0,
            free_axis_aligned=True,
            lowering="skipped",
            hardware_native=None,
            error=None,
        )
    else:
        lhs_t_ok = (
            True
            if lhs_q is None
            else (
                lhs_q_canon is not None
                and _is_transposition_invariant_canonical(
                    lhs_q_canon,
                    num_free_axes=len(dims.lhs_free),
                    num_contract_axes=len(dims.lhs_contract),
                )
            )
        )
        grad_rhs_exp = _explain_single_pass(
            gemm="grad_rhs",
            pass_spec=policy.grad_rhs,
            lhs_shape_3d=(b_dim, n_dim, m_dim),
            rhs_shape_3d=(b_dim, k_dim, m_dim),
            lhs_qarray=None,
            rhs_qarray=lhs_q,
            lhs_q_canon=None,
            lhs_q_err=None,
            rhs_q_canon=lhs_q_canon,
            rhs_q_err=lhs_q_err,
            is_peer_bwd_qarray=(lhs_q is not None),
            peer_qarray_transposition_ok=lhs_t_ok,
            policy=policy,
            backend=backend,
            caps=capabilities,
        )

    all_errors = tuple(
        f"{p.gemm}: {p.error}"
        for p in (fprop_exp, grad_lhs_exp, grad_rhs_exp)
        if p.error is not None
    )
    return PolicyExplanation(
        backend=backend,
        fprop=fprop_exp,
        grad_lhs=grad_lhs_exp,
        grad_rhs=grad_rhs_exp,
        compatible=(len(all_errors) == 0),
        errors=all_errors,
    )
