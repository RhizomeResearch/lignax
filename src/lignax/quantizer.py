"""Non-nullable QAT quantizers and FakeQuantized weight wrapper."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import jax.tree_util as jtu

from lignax import export_ops, numerics
from lignax.errors import PartitionedNodeError
from lignax.formats import IntFormat
from lignax.rounding import (
    _grad_scale,
    _ste_box_bound,
    _ste_decoupled,
    _ste_lower_bound,
)
from lignax.spec import (
    Block,
    Channel,
    Encoding,
    Learned,
    QSpec,
    Tensor,
    compute_blocked_view,
    normalize_float_dtype_name,
    scale_to_blocked_view_shape,
)

if TYPE_CHECKING:
    from jax import Array
    from jax.typing import DTypeLike


def _safe_getattr(obj: Any, attr: str, default: Any = "?") -> Any:
    try:
        return getattr(obj, attr, default)
    except Exception:  # noqa: BLE001
        return default


def _fake_quantized_op_error(op: str) -> TypeError:
    return TypeError(
        f"Direct {op} on FakeQuantized is not supported. "
        "Call lignax.resolve(model) first to materialize fake-quantized floating weights."
    )


def _onnx_shapes_match(
    encoding: Encoding,
    x_shape: tuple[int, ...],
    scale: Array,
    zero_point: Array | None,
) -> bool:
    gran = encoding.scales[0].granularity
    if isinstance(gran, Tensor) and gran.reduce_axes is None:
        return scale.size == 1 and (zero_point is None or zero_point.size == 1)
    view = compute_blocked_view(gran, x_shape)
    if tuple(scale.shape) != view.scale_shape:
        return False
    return zero_point is None or tuple(zero_point.shape) == view.scale_shape


def _validate_static_scale_structure(
    encoding: Encoding,
    scale_shape: tuple[int, ...],
    zero_point: Array | None,
    global_scale: Array | None,
) -> None:
    if zero_point is not None and tuple(zero_point.shape) != scale_shape:
        msg = f"StaticQuantizer.zero_point shape {tuple(zero_point.shape)} must match scale shape {scale_shape}"
        raise ValueError(msg)
    if global_scale is not None and not all(d == 1 for d in global_scale.shape):
        msg = f"StaticQuantizer.global_scale shape {tuple(global_scale.shape)} must have singleton dimensions"
        raise ValueError(msg)

    gran = encoding.scales[0].granularity
    scale_to_blocked_view_shape(gran, scale_shape)
    s_ndim = len(scale_shape)

    if isinstance(gran, Tensor) and gran.reduce_axes is None:
        if not all(d == 1 for d in scale_shape):
            msg = f"StaticQuantizer.scale shape {scale_shape} must have singleton dimensions for Tensor()"
            raise ValueError(msg)
    elif isinstance(gran, (Tensor, Channel, Block)) and gran.reduce_axes is not None:
        for ax in gran.reduce_axes:
            pos = s_ndim + ax
            if pos < 0 or scale_shape[pos] != 1:
                msg = f"StaticQuantizer.scale shape {scale_shape} incompatible with {gran}"
                raise ValueError(msg)


@dataclass(frozen=True, eq=False)
class DynamicQuantizer:
    """Stateless quantizer computing scales dynamically at each forward pass."""

    spec: QSpec

    def __call__(
        self,
        x: Array,
        *,
        key: Array | None = None,
        out_dtype: DTypeLike | None = None,
    ) -> Array:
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
        if not self.spec.encoding.scales[0].symmetric and self.zero_point is None:
            missing.append("zero_point")
        if len(self.spec.encoding.scales) == 2 and self.global_scale is None:
            missing.append("global_scale")
        if missing:
            raise PartitionedNodeError(path, "StaticQuantizer", tuple(missing))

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
            raise ValueError(msg)  # noqa: TRY004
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
        sym = enc.scales[0].symmetric
        if sym and zero_point is not None:
            msg = "zero_point must be None for symmetric encoding"
            raise ValueError(msg)
        if not sym and zero_point is None:
            msg = "zero_point is required for asymmetric encoding"
            raise ValueError(msg)
        if len(enc.scales) == 2:
            if global_scale is None:
                msg = "global_scale is required for two-level encoding"
                raise ValueError(msg)
        elif global_scale is not None:
            msg = "global_scale must be None for single-level encoding"
            raise ValueError(msg)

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
            _validate_static_scale_structure(
                enc, tuple(scale.shape), zero_point, global_scale
            )

        return cls(
            scale=scale, zero_point=zero_point, global_scale=global_scale, spec=spec
        )

    def __call__(
        self,
        x: Array,
        *,
        key: Array | None = None,
        out_dtype: DTypeLike | None = None,
    ) -> Array:
        self._check_integrity()
        if not jnp.issubdtype(x.dtype, jnp.floating) or x.dtype == jnp.dtype(
            "float8_e8m0fnu"
        ):
            msg = f"x must have a real floating dtype, got {x.dtype}"
            raise TypeError(msg)
        out_dtype_name = normalize_float_dtype_name(
            x.dtype if out_dtype is None else out_dtype
        )

        compute_blocked_view(self.spec.encoding.scales[0].granularity, x.shape)
        eligible, axis, block_size, squeeze_axes = export_ops.onnx_lowering_params(
            self.spec.encoding,
            x.ndim,
            rounding=self.spec.rounding,
        )
        if eligible and not _onnx_shapes_match(
            self.spec.encoding, tuple(x.shape), self.scale, self.zero_point
        ):
            eligible = False

        if eligible:
            s_onnx = export_ops.to_onnx_canonical_param(
                self.scale, self.spec.encoding, squeeze_axes
            )
            zp_onnx = (
                None
                if self.zero_point is None
                else export_ops.to_onnx_canonical_param(
                    self.zero_point, self.spec.encoding, squeeze_axes
                )
            )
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
        if not self.spec.encoding.scales[0].symmetric and self.raw_zero_point is None:
            missing.append("raw_zero_point")
        if missing:
            raise PartitionedNodeError(path, "LearnedQuantizer", tuple(missing))

    @classmethod
    def init(cls, spec: QSpec, example: Array) -> LearnedQuantizer:
        """Initialize base_scale s_0, unit raw_scale, and optional normalized raw_zero_point from ``example``."""
        if not isinstance(spec, QSpec) or not isinstance(spec.range, Learned):
            msg = "LearnedQuantizer.init requires a QSpec with range=Learned(...)"
            raise ValueError(msg)  # noqa: TRY004
        if not jnp.issubdtype(
            example.dtype, jnp.floating
        ) or example.dtype == jnp.dtype("float8_e8m0fnu"):
            msg = f"example must have a real floating dtype, got {example.dtype}"
            raise TypeError(msg)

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
        x_view = x_f32.reshape(view.x_view_shape)

        if init_mode == "absmax":
            amax = (
                jnp.max(jnp.abs(x_view), axis=view.view_reduce_axes, keepdims=True)
                if view.view_reduce_axes
                else jnp.abs(x_view)
            )
            amax = amax.reshape(view.scale_shape)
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
        if view.view_reduce_axes:
            r_min = jnp.minimum(
                jnp.min(x_view, axis=view.view_reduce_axes, keepdims=True),
                jnp.float32(0.0),
            )
            r_max = jnp.maximum(
                jnp.max(x_view, axis=view.view_reduce_axes, keepdims=True),
                jnp.float32(0.0),
            )
        else:
            r_min = jnp.minimum(x_view, jnp.float32(0.0))
            r_max = jnp.maximum(x_view, jnp.float32(0.0))
        r_min = r_min.reshape(view.scale_shape)
        r_max = r_max.reshape(view.scale_shape)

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

    def _grad_scale_factor(self, n_group: int | None) -> float | None:
        if not isinstance(self.spec.range, Learned):
            msg = "LearnedQuantizer requires QSpec.range to be Learned(...)"
            raise ValueError(msg)  # noqa: TRY004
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
    ) -> Array:
        self._check_integrity()
        if not jnp.issubdtype(x.dtype, jnp.floating) or x.dtype == jnp.dtype(
            "float8_e8m0fnu"
        ):
            msg = f"x must have a real floating dtype, got {x.dtype}"
            raise TypeError(msg)
        gran = self.spec.encoding.scales[0].granularity
        view = compute_blocked_view(gran, x.shape)
        # Validate broadcast compatibility into x_view_shape before computing n_group
        for name, param in (
            ("base_scale", self.base_scale),
            ("raw_scale", self.raw_scale),
        ):
            p_view_shape = scale_to_blocked_view_shape(gran, tuple(param.shape))
            if (
                jnp.broadcast_shapes(view.x_view_shape, p_view_shape)
                != view.x_view_shape
            ):
                msg = f"LearnedQuantizer.{name} shape {tuple(param.shape)} is not broadcast-compatible into {x.shape}"
                raise ValueError(msg)
        if not self.spec.encoding.scales[0].symmetric:
            zp_view_shape = scale_to_blocked_view_shape(
                gran, tuple(self.raw_zero_point.shape)
            )
            if (
                jnp.broadcast_shapes(view.x_view_shape, zp_view_shape)
                != view.x_view_shape
            ):
                msg = (
                    f"LearnedQuantizer.raw_zero_point shape {tuple(self.raw_zero_point.shape)} "
                    f"is not broadcast-compatible into {x.shape}"
                )
                raise ValueError(msg)

        n_group = (x.size // self.raw_scale.size) if x.size > 0 else None
        s = self.scale(n_group=n_group)
        zp = self.zero_point(n_group=n_group)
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
class FakeQuantized:
    """QAT PyTree node pairing a latent master weight with a quantizer and compute_dtype."""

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
        if isinstance(self.quantizer, (StaticQuantizer, LearnedQuantizer)):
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

    def __array__(self, dtype: Any = None, copy: Any = None) -> Any:
        del dtype, copy
        raise _fake_quantized_op_error("array conversion")

    def __add__(self, other: Any) -> Any:
        del other
        raise _fake_quantized_op_error("addition")

    def __radd__(self, other: Any) -> Any:
        del other
        raise _fake_quantized_op_error("addition")

    def __sub__(self, other: Any) -> Any:
        del other
        raise _fake_quantized_op_error("subtraction")

    def __rsub__(self, other: Any) -> Any:
        del other
        raise _fake_quantized_op_error("subtraction")

    def __mul__(self, other: Any) -> Any:
        del other
        raise _fake_quantized_op_error("multiplication")

    def __rmul__(self, other: Any) -> Any:
        del other
        raise _fake_quantized_op_error("multiplication")

    def __matmul__(self, other: Any) -> Any:
        del other
        raise _fake_quantized_op_error("matrix multiplication")

    def __rmatmul__(self, other: Any) -> Any:
        del other
        raise _fake_quantized_op_error("matrix multiplication")

    def __truediv__(self, other: Any) -> Any:
        del other
        raise _fake_quantized_op_error("division")

    def __rtruediv__(self, other: Any) -> Any:
        del other
        raise _fake_quantized_op_error("division")

    def __neg__(self) -> Any:
        raise _fake_quantized_op_error("negation")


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
