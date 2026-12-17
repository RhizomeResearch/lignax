"""Non-nullable QAT quantizers and FakeQuantized weight wrapper."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar

import jax
import jax.core
import jax.numpy as jnp
import jax.tree_util as jtu

from lignax import export_ops, numerics
from lignax.errors import PartitionedNodeError, _NoDirectOpsMixin, _safe_getattr
from lignax.formats import IntFormat
from lignax.rounding import (
    _check_real_floating,
    _grad_scale,
    _ste_box_bound,
    _ste_decoupled,
    _ste_lower_bound,
)
from lignax.spec import (
    AbsMax,
    Block,
    Block2D,
    Channel,
    Encoding,
    Fixed,
    Learned,
    QSpec,
    Tensor,
    compute_blocked_view,
    fixed,
    normalize_float_dtype_name,
    scale_to_blocked_view_shape,
)

if TYPE_CHECKING:
    from jax import Array
    from jax.typing import DTypeLike


def _validate_concrete_range_bounds(r_min: Array, r_max: Array) -> None:
    if isinstance(r_min, jax.core.Tracer) or isinstance(r_max, jax.core.Tracer):
        return
    if not bool(jnp.all(jnp.isfinite(r_min))) or not bool(jnp.all(jnp.isfinite(r_max))):
        msg = "r_min and r_max must contain only finite values"
        raise ValueError(msg)
    if not bool(jnp.all(r_min <= r_max)):
        msg = "r_min must be <= r_max elementwise"
        raise ValueError(msg)


def _validate_static_scale_structure(
    encoding: Encoding,
    scale_shape: tuple[int, ...],
    zero_point: Array | None = None,
    global_scale: Array | None = None,
) -> None:
    if not isinstance(encoding, Encoding):
        msg = f"encoding must be an Encoding, got {type(encoding).__name__}"
        raise ValueError(msg)
    if not isinstance(scale_shape, tuple) or any(
        type(d) is not int or d < 0 for d in scale_shape
    ):
        msg = f"scale_shape must be a tuple of non-negative ints, got {scale_shape!r}"
        raise ValueError(msg)
    for name, arr in (("zero_point", zero_point), ("global_scale", global_scale)):
        if arr is not None and not hasattr(arr, "shape"):
            msg = (
                f"StaticQuantizer.{name} must be an array-like object with .shape, "
                f"got {type(arr).__name__}"
            )
            raise TypeError(msg)
    if zero_point is not None:
        if encoding.scales[0].symmetric or not encoding.format.supports_zero_point:
            msg = "zero_point must be None for symmetric encoding"
            raise ValueError(msg)
        if tuple(zero_point.shape) != scale_shape:
            msg = f"StaticQuantizer.zero_point shape {tuple(zero_point.shape)} must match scale shape {scale_shape}"
            raise ValueError(msg)
    if global_scale is not None:
        if len(encoding.scales) < 2:
            msg = "global_scale must be None for single-level encoding (only valid for two-level encodings)"
            raise ValueError(msg)
        if not all(d == 1 for d in global_scale.shape):
            msg = f"StaticQuantizer.global_scale shape {tuple(global_scale.shape)} must have singleton dimensions"
            raise ValueError(msg)
        if len(global_scale.shape) > len(scale_shape):
            msg = (
                f"StaticQuantizer.global_scale rank {len(global_scale.shape)} "
                f"must not exceed scale rank {len(scale_shape)}"
            )
            raise ValueError(msg)

    gran = encoding.scales[0].granularity
    scale_to_blocked_view_shape(gran, scale_shape)
    s_ndim = len(scale_shape)

    if isinstance(gran, Tensor) and gran.reduce_axes is None:
        if not all(d == 1 for d in scale_shape):
            msg = f"StaticQuantizer.scale shape {scale_shape} must have singleton dimensions for Tensor()"
            raise ValueError(msg)
    elif isinstance(gran, Block2D):
        p0 = s_ndim + gran.axes[0]
        p1 = s_ndim + gran.axes[1]
        if scale_shape[p0] == 0 or scale_shape[p1] == 0:
            msg = f"StaticQuantizer.scale shape {scale_shape} must have >= 1 block along Block2D axes {gran.axes}"
            raise ValueError(msg)
    elif isinstance(gran, (Tensor, Channel, Block)) and gran.reduce_axes is not None:
        if isinstance(gran, Block) and scale_shape[s_ndim + gran.axis] == 0:
            msg = f"StaticQuantizer.scale shape {scale_shape} must have >= 1 block along Block axis {gran.axis}"
            raise ValueError(msg)
        for ax in gran.reduce_axes:
            pos = s_ndim + ax
            if pos < 0 or scale_shape[pos] != 1:
                msg = f"StaticQuantizer.scale shape {scale_shape} incompatible with {gran}"
                raise ValueError(msg)


@dataclass(frozen=True, eq=False)
class DynamicQuantizer:
    """Stateless quantizer computing scales dynamically at each forward pass."""

    spec: QSpec

    def _check_integrity(self, *, path: str = "") -> None:
        if self.spec is None:
            raise PartitionedNodeError(path, "DynamicQuantizer", ("spec",))
        if not isinstance(self.spec, QSpec):
            msg = (
                f"DynamicQuantizer.spec must be a QSpec, got {type(self.spec).__name__}"
            )
            raise TypeError(msg)

    def __call__(
        self,
        x: Array,
        *,
        key: Array | None = None,
        out_dtype: DTypeLike | None = None,
    ) -> Array:
        if export_ops._get_lowering_state().mode == "qdq":
            msg = (
                "DynamicQuantizer cannot be lowered under lowering_context(mode='qdq'); "
                "use lowering_context(mode='plain_onnx') or calibrate to a StaticQuantizer"
            )
            raise ValueError(msg)
        return numerics.fake_quant(x, self.spec, key=key, out_dtype=out_dtype)

    def __repr__(self) -> str:
        sp = _safe_getattr(self, "spec", None)
        enc = _safe_getattr(sp, "encoding", None) if sp is not None else None
        fmt = _safe_getattr(enc, "format", None) if enc is not None else None
        fmt_name = _safe_getattr(fmt, "name") if fmt is not None else "?"
        rnd = _safe_getattr(sp, "rounding") if sp is not None else "?"
        return f"DynamicQuantizer(format={fmt_name!r}, rounding={rnd!r})"


def _dyn_flatten_with_keys(
    node: DynamicQuantizer,
) -> tuple[list[tuple[jtu.GetAttrKey, Any]], tuple[QSpec]]:
    return [], (node.spec,)


def _dyn_flatten(node: DynamicQuantizer) -> tuple[list[Any], tuple[QSpec]]:
    return [], (node.spec,)


def _dyn_unflatten(aux: tuple[QSpec], _children: Any) -> DynamicQuantizer:
    (spec,) = aux
    return DynamicQuantizer(spec=spec)


jtu.register_pytree_with_keys(
    DynamicQuantizer, _dyn_flatten_with_keys, _dyn_unflatten, _dyn_flatten
)


@dataclass(frozen=True, eq=False)
class StaticQuantizer:
    """Frozen calibrated quantizer storing fixed scale/zero_point/global_scale leaves."""

    scale: Any
    zero_point: Any
    global_scale: Any
    spec: QSpec

    def _check_integrity(self, *, path: str = "") -> None:
        missing: list[str] = []
        if self.scale is None:
            missing.append("scale")
        if self.spec is None:
            missing.append("spec")
            raise PartitionedNodeError(path, "StaticQuantizer", tuple(missing))
        if not isinstance(self.spec, QSpec):
            msg = (
                f"StaticQuantizer.spec must be a QSpec, got {type(self.spec).__name__}"
            )
            raise TypeError(msg)
        if not self.spec.encoding.scales[0].symmetric and self.zero_point is None:
            missing.append("zero_point")
        if len(self.spec.encoding.scales) == 2 and self.global_scale is None:
            missing.append("global_scale")
        if missing:
            raise PartitionedNodeError(path, "StaticQuantizer", tuple(missing))

    @classmethod
    def validate_scale_structure(
        cls,
        encoding: Encoding,
        scale_shape: tuple[int, ...],
        zero_point: Array | None = None,
        global_scale: Array | None = None,
    ) -> None:
        """Validate ``StaticQuantizer`` scale, zero_point, and global_scale shapes against ``encoding``."""
        _validate_static_scale_structure(
            encoding, scale_shape, zero_point, global_scale
        )

    @classmethod
    def from_parts(
        cls,
        scale: Array,
        spec: QSpec,
        *,
        zero_point: Array | None = None,
        global_scale: Array | None = None,
        target_shape: tuple[int, ...] | None = None,
    ) -> StaticQuantizer:
        """Validating constructor checking child presence, dtypes, and optional target_shape layout."""
        if not isinstance(spec, QSpec):
            msg = f"spec must be a QSpec, got {type(spec).__name__}"
            raise ValueError(msg)
        if scale is None:
            msg = "scale must not be None"
            raise ValueError(msg)
        for name, arr in (
            ("scale", scale),
            ("zero_point", zero_point),
            ("global_scale", global_scale),
        ):
            if arr is not None and (
                not hasattr(arr, "shape") or not hasattr(arr, "dtype")
            ):
                msg = (
                    f"StaticQuantizer.{name} must be an array-like object with .shape and .dtype, "
                    f"got {type(arr).__name__}"
                )
                raise TypeError(msg)

        enc = spec.encoding
        numerics._validate_external_scales(enc, zero_point, global_scale)

        expected_s_dt = jnp.dtype(enc.scales[0].scale_dtype)
        if scale.dtype != expected_s_dt:
            msg = f"StaticQuantizer.scale dtype mismatch: got {scale.dtype}, expected {expected_s_dt}"
            raise ValueError(msg)
        if zero_point is not None:
            expected_zp_dt = jnp.dtype(enc.format.native_dtype)
            if zero_point.dtype != expected_zp_dt:
                msg = (
                    f"StaticQuantizer.zero_point dtype mismatch: got {zero_point.dtype}, "
                    f"expected {expected_zp_dt}"
                )
                raise ValueError(msg)
        if global_scale is not None:
            expected_gs_dt = jnp.dtype(enc.scales[1].scale_dtype)
            if global_scale.dtype != expected_gs_dt:
                msg = (
                    f"StaticQuantizer.global_scale dtype mismatch: got {global_scale.dtype}, "
                    f"expected {expected_gs_dt}"
                )
                raise ValueError(msg)

        if target_shape is not None:
            layout = enc.layout(target_shape, "float32", packed=False)
            if tuple(scale.shape) != tuple(layout.scale.shape):
                msg = f"StaticQuantizer.scale shape mismatch: got {tuple(scale.shape)}, expected {layout.scale.shape}"
                raise ValueError(msg)
            if (
                zero_point is not None
                and layout.zero_point is not None
                and tuple(zero_point.shape) != tuple(layout.zero_point.shape)
            ):
                msg = (
                    f"StaticQuantizer.zero_point shape mismatch: got {tuple(zero_point.shape)}, "
                    f"expected {layout.zero_point.shape}"
                )
                raise ValueError(msg)
            if (
                global_scale is not None
                and layout.global_scale is not None
                and tuple(global_scale.shape) != tuple(layout.global_scale.shape)
            ):
                msg = (
                    f"StaticQuantizer.global_scale shape mismatch: got {tuple(global_scale.shape)}, "
                    f"expected {layout.global_scale.shape}"
                )
                raise ValueError(msg)
        else:
            cls.validate_scale_structure(
                enc, tuple(scale.shape), zero_point, global_scale
            )

        return cls(
            scale=scale, zero_point=zero_point, global_scale=global_scale, spec=spec
        )

    @classmethod
    def from_range(cls, r_min: Array, r_max: Array, spec: QSpec) -> StaticQuantizer:
        """Build a calibrated ``StaticQuantizer`` from observed ``(r_min, r_max)`` bounds."""
        if not isinstance(spec, QSpec):
            msg = f"spec must be a QSpec, got {type(spec).__name__}"
            raise ValueError(msg)
        enc = spec.encoding
        if len(enc.scales) != 1:
            msg = "StaticQuantizer.from_range supports single-level encodings only"
            raise ValueError(msg)
        _check_real_floating(r_min, name="r_min")
        _check_real_floating(r_max, name="r_max")
        if tuple(r_min.shape) != tuple(r_max.shape):
            msg = f"r_min shape {tuple(r_min.shape)} must match r_max shape {tuple(r_max.shape)}"
            raise ValueError(msg)

        r_min_f32 = jnp.asarray(r_min, dtype=jnp.float32)
        r_max_f32 = jnp.asarray(r_max, dtype=jnp.float32)
        _validate_concrete_range_bounds(r_min_f32, r_max_f32)
        lvl = enc.scales[0]
        gran = lvl.granularity
        if isinstance(gran, Tensor) and gran.reduce_axes is None:
            if r_min_f32.size != 1:
                msg = f"Tensor() StaticQuantizer.from_range requires size-1 range arrays, got shape {tuple(r_min_f32.shape)}"
                raise ValueError(msg)
            r_min_f32 = jnp.reshape(r_min_f32, ())
            r_max_f32 = jnp.reshape(r_max_f32, ())

        fmt = enc.format
        zero_fb: float | None = None
        if isinstance(spec.range, Learned):
            denom = fmt.qmax if lvl.symmetric else (fmt.qmax - fmt.qmin)
            zero_fb = spec.range.zero_init_scale / denom

        e8m0_rounding = (
            spec.range.e8m0_rounding if isinstance(spec.range, AbsMax) else "floor"
        )
        scale, zp_raw, _gs, _eps_c, _sc_c = numerics.scales_from_range(
            r_min_f32,
            r_max_f32,
            enc,
            eps=spec.eps,
            zero_fallback_scale=zero_fb,
            centered_zero_point=False,
            e8m0_rounding=e8m0_rounding,
        )
        zp = None if zp_raw is None else jax.lax.stop_gradient(zp_raw)

        eff_spec = spec if isinstance(spec.range, Fixed) else replace(spec, range=fixed)
        return cls.from_parts(
            jax.lax.stop_gradient(scale),
            eff_spec,
            zero_point=zp,
        )

    def __call__(
        self,
        x: Array,
        *,
        key: Array | None = None,
        out_dtype: DTypeLike | None = None,
    ) -> Array:
        self._check_integrity()
        _check_real_floating(x, name="x")
        out_dtype_name = normalize_float_dtype_name(
            x.dtype if out_dtype is None else out_dtype
        )

        compute_blocked_view(self.spec.encoding.scales[0].granularity, x.shape)
        mode = export_ops._get_lowering_state().mode
        prepared = export_ops._prepare_onnx_lowering(
            self.spec.encoding,
            tuple(x.shape),
            self.scale,
            self.zero_point,
            rounding=self.spec.rounding,
            is_activation=True,
        )
        if mode == "qdq" and prepared is None:
            msg = (
                f"StaticQuantizer with encoding={self.spec.encoding}, rounding={self.spec.rounding!r}, "
                f"scale.shape={tuple(self.scale.shape)}, input.shape={tuple(x.shape)} "
                "is not eligible for ONNX Q/DQ lowering under mode='qdq'"
            )
            raise ValueError(msg)
        if prepared is not None:
            s_onnx, zp_onnx, axis, block_size = prepared
            return export_ops.quantize_dequantize_linear(
                x,
                s_onnx,
                zp_onnx,
                qmin=self.spec.encoding.format.qmin,
                qmax=self.spec.encoding.format.qmax,
                code_dtype=self.spec.encoding.format.native_dtype,
                axis=axis,
                block_size=block_size,
                out_dtype=out_dtype_name,
                estimator=self.spec.estimator,
            )

        return numerics.fake_quant(
            x,
            self.spec,
            scale=self.scale,
            zero_point=self.zero_point,
            global_scale=self.global_scale,
            key=key,
            out_dtype=out_dtype_name,
        )

    def __repr__(self) -> str:
        s_info = (
            "None"
            if self.scale is None
            else f"shape={_safe_getattr(self.scale, 'shape')}"
        )
        sp = _safe_getattr(self, "spec", None)
        enc = _safe_getattr(sp, "encoding", None) if sp is not None else None
        fmt = _safe_getattr(enc, "format", None) if enc is not None else None
        fmt_name = _safe_getattr(fmt, "name") if fmt is not None else "?"
        return f"StaticQuantizer(format={fmt_name!r}, scale={s_info})"


def _static_flatten_with_keys(
    node: StaticQuantizer,
) -> tuple[list[tuple[jtu.GetAttrKey, Any]], tuple[QSpec]]:
    children: list[tuple[jtu.GetAttrKey, Any]] = [(jtu.GetAttrKey("scale"), node.scale)]
    if not node.spec.encoding.scales[0].symmetric:
        children.append((jtu.GetAttrKey("zero_point"), node.zero_point))
    if len(node.spec.encoding.scales) == 2:
        children.append((jtu.GetAttrKey("global_scale"), node.global_scale))
    return children, (node.spec,)


def _static_flatten(node: StaticQuantizer) -> tuple[list[Any], tuple[QSpec]]:
    children = [node.scale]
    if not node.spec.encoding.scales[0].symmetric:
        children.append(node.zero_point)
    if len(node.spec.encoding.scales) == 2:
        children.append(node.global_scale)
    return children, (node.spec,)


def _static_unflatten(aux: tuple[QSpec], children: Any) -> StaticQuantizer:
    (spec,) = aux
    it = iter(children)
    scale = next(it)
    zero_point = None if spec.encoding.scales[0].symmetric else next(it)
    global_scale = None if len(spec.encoding.scales) < 2 else next(it)
    return StaticQuantizer(
        scale=scale, zero_point=zero_point, global_scale=global_scale, spec=spec
    )


jtu.register_pytree_with_keys(
    StaticQuantizer, _static_flatten_with_keys, _static_unflatten, _static_flatten
)


@dataclass(frozen=True, eq=False)
class LearnedQuantizer:
    """Trainable LSQ/LSQ+ quantizer with normalized scale s = base_scale * u and optional [0, 1] raw_zero_point."""

    base_scale: Any
    raw_scale: Any
    raw_zero_point: Any
    spec: QSpec

    def _check_integrity(self, *, path: str = "") -> None:
        missing: list[str] = []
        if self.base_scale is None:
            missing.append("base_scale")
        if self.raw_scale is None:
            missing.append("raw_scale")
        if self.spec is None:
            missing.append("spec")
            raise PartitionedNodeError(path, "LearnedQuantizer", tuple(missing))
        if not isinstance(self.spec, QSpec):
            msg = (
                f"LearnedQuantizer.spec must be a QSpec, got {type(self.spec).__name__}"
            )
            raise TypeError(msg)
        if not self.spec.encoding.scales[0].symmetric and self.raw_zero_point is None:
            missing.append("raw_zero_point")
        if missing:
            raise PartitionedNodeError(path, "LearnedQuantizer", tuple(missing))

    @classmethod
    def init(cls, spec: QSpec, example: Array) -> LearnedQuantizer:
        """Initialize base_scale s_0, unit raw_scale, and optional normalized raw_zero_point from ``example``."""
        if not isinstance(spec, QSpec) or not isinstance(spec.range, Learned):
            msg = "LearnedQuantizer.init requires a QSpec with range=Learned(...)"
            raise ValueError(msg)
        _check_real_floating(example, name="example")

        enc = spec.encoding
        fmt = enc.format
        sym = enc.scales[0].symmetric
        init_mode = (
            spec.range.init
            if spec.range.init is not None
            else ("absmax" if sym else "minmax")
        )

        x_f32 = example.astype(jnp.float32)
        view = compute_blocked_view(enc.scales[0].granularity, x_f32.shape)

        if init_mode == "absmax":
            amax = numerics._reduce_blocked_absmax(x_f32, view)
            raw_s = amax / jnp.float32(fmt.qmax)
            zero_s0 = jnp.float32(spec.range.zero_init_scale / fmt.qmax)
            s_0 = jnp.where(
                raw_s == jnp.float32(0.0),
                zero_s0,
                jnp.maximum(raw_s, jnp.float32(spec.eps)),
            )
            base_scale = jax.lax.stop_gradient(s_0)
            return cls(
                base_scale=base_scale,
                raw_scale=jnp.ones_like(base_scale),
                raw_zero_point=None,
                spec=spec,
            )

        # Asymmetric minmax init
        r_min, r_max = numerics._reduce_blocked_minmax(x_f32, view)

        qmin = jnp.float32(fmt.qmin)
        qmax = jnp.float32(fmt.qmax)
        span = jnp.float32(fmt.qmax - fmt.qmin)
        raw_s = r_max / span - r_min / span
        is_zero = raw_s == jnp.float32(0.0)
        zero_s0 = jnp.float32(spec.range.zero_init_scale / (fmt.qmax - fmt.qmin))
        s_0 = jnp.where(is_zero, zero_s0, jnp.maximum(raw_s, jnp.float32(spec.eps)))

        is_signed = isinstance(fmt, IntFormat) and fmt.signed
        centered_zp = 0.0 if is_signed else float(round((fmt.qmin + fmt.qmax) / 2.0))
        zp_normal = jnp.clip(jnp.rint(qmin - r_min / s_0), qmin, qmax)
        zp_init = jnp.where(is_zero, jnp.float32(centered_zp), zp_normal)
        raw_zp = jnp.clip(
            (zp_init.astype(jnp.float32) - qmin) / span,
            jnp.float32(0.0),
            jnp.float32(1.0),
        )

        base_scale = jax.lax.stop_gradient(s_0)
        return cls(
            base_scale=base_scale,
            raw_scale=jnp.ones_like(base_scale),
            raw_zero_point=jax.lax.stop_gradient(raw_zp),
            spec=spec,
        )

    @classmethod
    def from_range(cls, r_min: Array, r_max: Array, spec: QSpec) -> LearnedQuantizer:
        """Warm-start a ``LearnedQuantizer`` from observed ``(r_min, r_max)`` bounds."""
        if not isinstance(spec, QSpec) or not isinstance(spec.range, Learned):
            msg = "LearnedQuantizer.from_range requires a QSpec with range=Learned(...)"
            raise ValueError(msg)
        _check_real_floating(r_min, name="r_min")
        _check_real_floating(r_max, name="r_max")
        if tuple(r_min.shape) != tuple(r_max.shape):
            msg = f"r_min shape {tuple(r_min.shape)} must match r_max shape {tuple(r_max.shape)}"
            raise ValueError(msg)

        r_min_f32 = jnp.asarray(r_min, dtype=jnp.float32)
        r_max_f32 = jnp.asarray(r_max, dtype=jnp.float32)
        _validate_concrete_range_bounds(r_min_f32, r_max_f32)
        enc = spec.encoding
        fmt = enc.format
        lvl = enc.scales[0]
        gran = lvl.granularity
        if isinstance(gran, Tensor) and gran.reduce_axes is None:
            if r_min_f32.size != 1:
                msg = f"Tensor() LearnedQuantizer.from_range requires size-1 range arrays, got shape {tuple(r_min_f32.shape)}"
                raise ValueError(msg)
            r_min_f32 = jnp.reshape(r_min_f32, ())
            r_max_f32 = jnp.reshape(r_max_f32, ())

        _validate_static_scale_structure(enc, tuple(r_min_f32.shape), None, None)

        denom = fmt.qmax if lvl.symmetric else (fmt.qmax - fmt.qmin)
        zero_fb = spec.range.zero_init_scale / denom
        s_0, zp_native, _gs, _eps_c, _sc_c = numerics.scales_from_range(
            r_min_f32,
            r_max_f32,
            enc,
            eps=spec.eps,
            zero_fallback_scale=zero_fb,
            centered_zero_point=True,
        )
        base_scale = jax.lax.stop_gradient(s_0)
        if lvl.symmetric:
            return cls(
                base_scale=base_scale,
                raw_scale=jnp.ones_like(base_scale),
                raw_zero_point=None,
                spec=spec,
            )

        assert zp_native is not None
        qmin = jnp.float32(fmt.qmin)
        span = jnp.float32(fmt.qmax - fmt.qmin)
        zp_f32 = fmt.decode(zp_native)
        raw_zp = jnp.clip(
            (zp_f32 - qmin) / span,
            jnp.float32(0.0),
            jnp.float32(1.0),
        )
        return cls(
            base_scale=base_scale,
            raw_scale=jnp.ones_like(base_scale),
            raw_zero_point=jax.lax.stop_gradient(raw_zp),
            spec=spec,
        )

    def _grad_scale_factor(self, n_group: int | None) -> float | None:
        if not isinstance(self.spec.range, Learned):
            msg = "LearnedQuantizer requires QSpec.range to be Learned(...)"
            raise ValueError(msg)
        if n_group is not None and (type(n_group) is not int or n_group <= 0):
            msg = f"n_group must be a positive int or None, got {n_group!r}"
            raise ValueError(msg)
        gs = self.spec.range.grad_scale
        if gs is None:
            return None
        if gs == "lsq":
            if n_group is None:
                return None
            return 1.0 / math.sqrt(n_group * self.spec.encoding.format.qmax)
        return float(gs)

    def scale(self, *, n_group: int | None = None) -> Array:
        """Compute effective positive float32 scale s = base_scale * max(raw_scale, eps)."""
        self._check_integrity()
        u = _ste_lower_bound(self.raw_scale.astype(jnp.float32), self.spec.eps)
        factor = self._grad_scale_factor(n_group)
        if factor is not None:
            u = _grad_scale(u, factor)
        return jax.lax.stop_gradient(self.base_scale.astype(jnp.float32)) * u

    def zero_point(self, *, n_group: int | None = None) -> Array | None:
        """Compute effective float32 rounded zero point (or None for symmetric encodings)."""
        self._check_integrity()
        if self.spec.encoding.scales[0].symmetric:
            return None
        u_zp = _ste_box_bound(self.raw_zero_point.astype(jnp.float32), 0.0, 1.0)
        factor = self._grad_scale_factor(n_group)
        if factor is not None:
            u_zp = _grad_scale(u_zp, factor)
        fmt = self.spec.encoding.format
        z_c = jnp.float32(fmt.qmin) + u_zp * jnp.float32(fmt.qmax - fmt.qmin)
        return _ste_decoupled(z_c, jnp.rint(z_c))

    def __call__(
        self,
        x: Array,
        *,
        key: Array | None = None,
        out_dtype: DTypeLike | None = None,
        n_group: int | None = None,
    ) -> Array:
        if export_ops._get_lowering_state().mode == "qdq":
            msg = (
                "LearnedQuantizer cannot be lowered under lowering_context(mode='qdq'); "
                "call lignax.convert(model) first to freeze it into a StaticQuantizer"
            )
            raise ValueError(msg)
        self._check_integrity()
        _check_real_floating(x, name="x")
        if n_group is not None and (type(n_group) is not int or n_group <= 0):
            msg = f"n_group must be a positive int or None, got {n_group!r}"
            raise ValueError(msg)
        gran = self.spec.encoding.scales[0].granularity
        view = compute_blocked_view(gran, x.shape)
        # Validate broadcast compatibility into x_view_shape before computing n_group
        params: list[tuple[str, Any]] = [
            ("base_scale", self.base_scale),
            ("raw_scale", self.raw_scale),
        ]
        if not self.spec.encoding.scales[0].symmetric:
            params.append(("raw_zero_point", self.raw_zero_point))
        for name, param in params:
            p_view_shape = scale_to_blocked_view_shape(gran, tuple(param.shape))
            if (
                jnp.broadcast_shapes(view.x_view_shape, p_view_shape)
                != view.x_view_shape
            ):
                msg = f"LearnedQuantizer.{name} shape {tuple(param.shape)} is not broadcast-compatible into {x.shape}"
                raise ValueError(msg)

        if n_group is not None:
            eff_n_group: int | None = n_group
        elif all(type(d) is int for d in x.shape):
            x_size = math.prod(x.shape)
            eff_n_group = (x_size // self.raw_scale.size) if x_size > 0 else None
        else:
            if (
                isinstance(self.spec.range, Learned)
                and self.spec.range.grad_scale == "lsq"
            ):
                msg = (
                    "LearnedQuantizer with grad_scale='lsq' requires an explicit positive "
                    f"integer n_group when input shape contains symbolic dimensions, got {x.shape}"
                )
                raise ValueError(msg)
            eff_n_group = None
        s = self.scale(n_group=eff_n_group)
        zp = self.zero_point(n_group=eff_n_group)
        return numerics.fake_quant(
            x, self.spec, scale=s, zero_point=zp, key=key, out_dtype=out_dtype
        )

    def __repr__(self) -> str:
        s_info = (
            "None"
            if self.raw_scale is None
            else f"shape={_safe_getattr(self.raw_scale, 'shape')}"
        )
        sp = _safe_getattr(self, "spec", None)
        enc = _safe_getattr(sp, "encoding", None) if sp is not None else None
        fmt = _safe_getattr(enc, "format", None) if enc is not None else None
        fmt_name = _safe_getattr(fmt, "name") if fmt is not None else "?"
        return f"LearnedQuantizer(format={fmt_name!r}, raw_scale={s_info})"


def _learned_flatten_with_keys(
    node: LearnedQuantizer,
) -> tuple[list[tuple[jtu.GetAttrKey, Any]], tuple[QSpec]]:
    children: list[tuple[jtu.GetAttrKey, Any]] = [
        (jtu.GetAttrKey("base_scale"), node.base_scale),
        (jtu.GetAttrKey("raw_scale"), node.raw_scale),
    ]
    if not node.spec.encoding.scales[0].symmetric:
        children.append((jtu.GetAttrKey("raw_zero_point"), node.raw_zero_point))
    return children, (node.spec,)


def _learned_flatten(node: LearnedQuantizer) -> tuple[list[Any], tuple[QSpec]]:
    children = [node.base_scale, node.raw_scale]
    if not node.spec.encoding.scales[0].symmetric:
        children.append(node.raw_zero_point)
    return children, (node.spec,)


def _learned_unflatten(aux: tuple[QSpec], children: Any) -> LearnedQuantizer:
    (spec,) = aux
    it = iter(children)
    base_scale = next(it)
    raw_scale = next(it)
    raw_zero_point = None if spec.encoding.scales[0].symmetric else next(it)
    return LearnedQuantizer(
        base_scale=base_scale,
        raw_scale=raw_scale,
        raw_zero_point=raw_zero_point,
        spec=spec,
    )


jtu.register_pytree_with_keys(
    LearnedQuantizer, _learned_flatten_with_keys, _learned_unflatten, _learned_flatten
)


Quantizer = DynamicQuantizer | StaticQuantizer | LearnedQuantizer


_UNSET_COMPUTE_DTYPE: Any = object()


@dataclass(frozen=True, eq=False)
class FakeQuantized(_NoDirectOpsMixin):
    """QAT PyTree node pairing a latent master weight with a quantizer and compute_dtype."""

    _op_error_hint: ClassVar[str] = (
        "Call lignax.resolve(model) first to materialize fake-quantized floating weights."
    )

    weight: Any
    quantizer: Any
    compute_dtype: str = _UNSET_COMPUTE_DTYPE

    def __post_init__(self) -> None:
        # Default compute_dtype from weight.dtype when omitted while performing zero validation.
        if self.compute_dtype is _UNSET_COMPUTE_DTYPE:
            dt = _safe_getattr(self.weight, "dtype", None)
            try:
                name = jnp.dtype(dt).name if dt is not None else "float32"
            except Exception:  # noqa: BLE001
                name = "float32"
            object.__setattr__(self, "compute_dtype", name)

    def _check_integrity(self, *, path: str = "") -> None:
        missing: list[str] = []
        if self.weight is None:
            missing.append("weight")
        if self.quantizer is None:
            missing.append("quantizer")
        if missing:
            raise PartitionedNodeError(path, "FakeQuantized", tuple(missing))
        if not isinstance(
            self.quantizer, (DynamicQuantizer, StaticQuantizer, LearnedQuantizer)
        ):
            msg = (
                "FakeQuantized.quantizer must be a DynamicQuantizer, StaticQuantizer, "
                f"or LearnedQuantizer, got {type(self.quantizer).__name__}"
            )
            raise TypeError(msg)
        q_path = f"{path}.quantizer" if path else "quantizer"
        self.quantizer._check_integrity(path=q_path)

    def __repr__(self) -> str:
        w_info = (
            "None"
            if self.weight is None
            else f"shape={_safe_getattr(self.weight, 'shape')}, dtype={_safe_getattr(self.weight, 'dtype')}"
        )
        q_name = "None" if self.quantizer is None else type(self.quantizer).__name__
        return f"FakeQuantized(weight=({w_info}), quantizer={q_name}, compute_dtype={self.compute_dtype!r})"


def _fq_flatten_with_keys(
    node: FakeQuantized,
) -> tuple[list[tuple[jtu.GetAttrKey, Any]], tuple[str]]:
    return [
        (jtu.GetAttrKey("weight"), node.weight),
        (jtu.GetAttrKey("quantizer"), node.quantizer),
    ], (node.compute_dtype,)


def _fq_flatten(node: FakeQuantized) -> tuple[list[Any], tuple[str]]:
    return [node.weight, node.quantizer], (node.compute_dtype,)


def _fq_unflatten(aux: tuple[str], children: Any) -> FakeQuantized:
    (compute_dtype,) = aux
    weight, quantizer = children
    return FakeQuantized(
        weight=weight, quantizer=quantizer, compute_dtype=compute_dtype
    )


jtu.register_pytree_with_keys(
    FakeQuantized, _fq_flatten_with_keys, _fq_unflatten, _fq_flatten
)


__all__ = [
    "DynamicQuantizer",
    "FakeQuantized",
    "LearnedQuantizer",
    "Quantizer",
    "StaticQuantizer",
]
