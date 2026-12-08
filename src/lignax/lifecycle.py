"""Model lifecycle transforms (prepare, resolve, convert, strip) and zero-allocation templates."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp

from lignax.paths import (
    derive_leaf_key,
    iter_tree_leaves,
    map_tree_leaves,
    validate_partition_axes_arg,
)
from lignax.plan import ManifestEntry, PlanManifest, QuantPlan, apply_plan
from lignax.qarray import QArray, quantize
from lignax.quantizer import (
    DynamicQuantizer,
    FakeQuantized,
    LearnedQuantizer,
    StaticQuantizer,
)
from lignax.spec import (
    Fixed,
    Learned,
    QSpec,
    normalize_float_dtype_name,
)

if TYPE_CHECKING:
    from jax import Array
    from jax.typing import DTypeLike


def prepare(
    model: Any,
    plan: QuantPlan,
    *,
    compute_dtype: DTypeLike | None = None,
) -> Any:
    """Wrap matched floating leaves in ``FakeQuantized`` nodes according to ``plan``."""
    if not isinstance(plan, QuantPlan):
        msg = f"plan must be a QuantPlan, got {type(plan).__name__}"
        raise TypeError(msg)
    override_cd = (
        None if compute_dtype is None else normalize_float_dtype_name(compute_dtype)
    )

    def _wrap_leaf(path: str, leaf: Any, qspec: QSpec) -> FakeQuantized:
        if isinstance(qspec.range, Fixed):
            msg = (
                f"Cannot prepare leaf {path!r} with range=fixed; "
                "range=fixed is reserved for calibrated StaticQuantizer / PTQ"
            )
            raise ValueError(msg)  # noqa: TRY004
        eff_cd = (
            normalize_float_dtype_name(leaf.dtype)
            if override_cd is None
            else override_cd
        )
        qspec.encoding.layout(tuple(leaf.shape), eff_cd, path=path)
        quantizer: DynamicQuantizer | LearnedQuantizer
        if isinstance(qspec.range, Learned):
            quantizer = LearnedQuantizer.init(qspec, leaf)
        else:
            quantizer = DynamicQuantizer(qspec)
        return FakeQuantized(weight=leaf, quantizer=quantizer, compute_dtype=eff_cd)

    return apply_plan(model, plan, _wrap_leaf)


def resolve(
    subtree: Any,
    *,
    key: Array | None = None,
    layer_index: int | Array | None = None,
    partition_axes: tuple[str, ...]
    | Callable[[str, Any], tuple[str, ...]]
    | None = None,
) -> Any:
    """Materialize floating weights for ``FakeQuantized`` and ``QArray`` leaves in ``subtree``."""
    validate_partition_axes_arg(partition_axes)

    stochastic_paths: list[str] = []
    for _kp, path, leaf, _anc in iter_tree_leaves(subtree):
        if isinstance(leaf, (QArray, StaticQuantizer, LearnedQuantizer)):
            leaf._check_integrity(path=path)
        elif isinstance(leaf, FakeQuantized):
            leaf._check_integrity(path=path)
            if leaf.quantizer.spec.rounding == "stochastic":
                stochastic_paths.append(path)

    if stochastic_paths and key is None:
        msg = f"resolve() requires key=... for stochastic FakeQuantized leaf(s): {stochastic_paths}"
        raise ValueError(msg)

    def _resolve_leaf(
        _kp: tuple[Any, ...], path: str, leaf: Any, _anc: tuple[Any, ...]
    ) -> Any:
        if isinstance(leaf, QArray):
            return leaf.dequantize()
        if isinstance(leaf, FakeQuantized):
            out_cd = normalize_float_dtype_name(leaf.compute_dtype)
            leaf_key: Array | None = None
            if leaf.quantizer.spec.rounding == "stochastic":
                assert key is not None
                leaf_key = derive_leaf_key(
                    key,
                    path,
                    weight=leaf.weight,
                    layer_index=layer_index,
                    partition_axes=partition_axes,
                )
            return leaf.quantizer(leaf.weight, key=leaf_key, out_dtype=out_cd)
        return leaf

    return map_tree_leaves(subtree, _resolve_leaf)


def convert(
    model: Any,
    *,
    key: Array | None = None,
    layer_index: int | Array | None = None,
    partition_axes: tuple[str, ...]
    | Callable[[str, Any], tuple[str, ...]]
    | None = None,
) -> Any:
    """Freeze every ``FakeQuantized`` node into a live unpacked ``QArray`` preserving ``compute_dtype``."""
    validate_partition_axes_arg(partition_axes)

    for _kp, path, leaf, _anc in iter_tree_leaves(model):
        if isinstance(leaf, (QArray, FakeQuantized, StaticQuantizer, LearnedQuantizer)):
            leaf._check_integrity(path=path)

    def _convert_leaf(
        _kp: tuple[Any, ...], path: str, leaf: Any, _anc: tuple[Any, ...]
    ) -> Any:
        if not isinstance(leaf, FakeQuantized):
            return leaf
        q = leaf.quantizer
        qspec = q.spec

        if qspec.rounding == "stochastic" and key is None:
            eff_spec = QSpec(
                encoding=qspec.encoding,
                range=qspec.range,
                rounding="nearest",
                estimator=qspec.estimator,
                eps=qspec.eps,
            )
            leaf_key: Array | None = None
        elif qspec.rounding == "stochastic":
            assert key is not None
            eff_spec = qspec
            leaf_key = derive_leaf_key(
                key,
                path,
                weight=leaf.weight,
                layer_index=layer_index,
                partition_axes=partition_axes,
            )
        else:
            eff_spec = qspec
            leaf_key = None

        if isinstance(q, DynamicQuantizer):
            return quantize(
                leaf.weight, eff_spec, key=leaf_key, compute_dtype=leaf.compute_dtype
            )
        if isinstance(q, StaticQuantizer):
            return quantize(
                leaf.weight,
                eff_spec,
                scale=q.scale,
                zero_point=q.zero_point,
                global_scale=q.global_scale,
                key=leaf_key,
                compute_dtype=leaf.compute_dtype,
            )
        assert isinstance(q, LearnedQuantizer)
        s = q.base_scale.astype(jnp.float32) * jnp.maximum(
            q.raw_scale.astype(jnp.float32), jnp.float32(qspec.eps)
        )
        zp: Array | None = None
        if not qspec.encoding.scales[0].symmetric:
            fmt = qspec.encoding.format
            u_zp = jnp.clip(
                q.raw_zero_point.astype(jnp.float32), jnp.float32(0.0), jnp.float32(1.0)
            )
            zp_f32 = jnp.rint(
                jnp.float32(fmt.qmin) + u_zp * jnp.float32(fmt.qmax - fmt.qmin)
            )
            zp = fmt.encode(zp_f32)
        return quantize(
            leaf.weight,
            eff_spec,
            scale=s,
            zero_point=zp,
            key=leaf_key,
            compute_dtype=leaf.compute_dtype,
        )

    return map_tree_leaves(model, _convert_leaf)


def strip(model: Any) -> Any:
    """Unwrap ``FakeQuantized`` nodes to their exact latent master weights; reject ``QArray`` with ``TypeError``."""
    for _kp, path, leaf, _anc in iter_tree_leaves(model):
        if isinstance(leaf, QArray):
            leaf._check_integrity(path=path)
            msg = f"Cannot strip QArray at path {path!r}; use lignax.resolve(model) or qarray.dequantize() instead"
            raise TypeError(msg)
        if isinstance(leaf, (FakeQuantized, StaticQuantizer, LearnedQuantizer)):
            leaf._check_integrity(path=path)

    def _strip_leaf(
        _kp: tuple[Any, ...], _path: str, leaf: Any, _anc: tuple[Any, ...]
    ) -> Any:
        if isinstance(leaf, FakeQuantized):
            return leaf.weight
        return leaf

    return map_tree_leaves(model, _strip_leaf)


def _reject_quantized_template_inputs(abstract_model: Any, *, fn_name: str) -> None:
    for _kp, path, leaf, _anc in iter_tree_leaves(abstract_model):
        if isinstance(leaf, (FakeQuantized, QArray)):
            msg = (
                f"{fn_name}() expects a float abstract model without existing {type(leaf).__name__} "
                f"nodes (found at path {path!r})"
            )
            raise ValueError(msg)  # noqa: TRY004


def converted_template(
    abstract_model: Any,
    manifest: PlanManifest,
    *,
    packed: bool = False,
) -> Any:
    """Construct a zero-allocation abstract ``QArray`` template directly via pure-Python ``encoding.layout``."""
    if not isinstance(manifest, PlanManifest):
        msg = f"manifest must be a PlanManifest, got {type(manifest).__name__}"
        raise TypeError(msg)
    _reject_quantized_template_inputs(abstract_model, fn_name="converted_template")

    def _make_qarray(path: str, _leaf: Any, entry: ManifestEntry) -> QArray:
        layout = entry.encoding.layout(
            entry.logical_shape, entry.compute_dtype, packed=packed, path=path
        )
        return QArray(
            values=layout.values,
            scale=layout.scale,
            zero_point=layout.zero_point,
            global_scale=layout.global_scale,
            encoding=entry.encoding,
            compute_dtype=layout.compute_dtype,
            packed=layout.packed,
            pad_last=layout.pad_last,
        )

    return apply_plan(abstract_model, manifest, _make_qarray)


def prepared_template(
    abstract_model: Any,
    plan: QuantPlan,
    *,
    compute_dtype: DTypeLike | None = None,
) -> Any:
    """Construct a zero-allocation abstract ``FakeQuantized`` template via per-call memoized ``jax.eval_shape``."""
    if not isinstance(plan, QuantPlan):
        msg = f"plan must be a QuantPlan, got {type(plan).__name__}"
        raise TypeError(msg)
    override_cd = (
        None if compute_dtype is None else normalize_float_dtype_name(compute_dtype)
    )
    _reject_quantized_template_inputs(abstract_model, fn_name="prepared_template")

    memo: dict[tuple[QSpec, tuple[int, ...], str, str], FakeQuantized] = {}

    def _make_fq(path: str, leaf: Any, qspec: QSpec) -> FakeQuantized:
        if isinstance(qspec.range, Fixed):
            msg = (
                f"Cannot build prepared_template for leaf {path!r} with range=fixed; "
                "range=fixed is reserved for calibrated StaticQuantizer / PTQ"
            )
            raise ValueError(msg)  # noqa: TRY004
        w_shape = tuple(leaf.shape)
        w_dtype_name = jnp.dtype(leaf.dtype).name
        eff_cd = (
            normalize_float_dtype_name(leaf.dtype)
            if override_cd is None
            else override_cd
        )
        qspec.encoding.layout(w_shape, eff_cd, path=path)

        sig = (qspec, w_shape, w_dtype_name, eff_cd)
        cached = memo.get(sig)
        if cached is not None:
            return cached

        sds = jax.ShapeDtypeStruct(w_shape, jnp.dtype(w_dtype_name))

        def _build_one(w: Array) -> FakeQuantized:
            quantizer: DynamicQuantizer | LearnedQuantizer
            if isinstance(qspec.range, Learned):
                quantizer = LearnedQuantizer.init(qspec, w)
            else:
                quantizer = DynamicQuantizer(qspec)
            return FakeQuantized(weight=w, quantizer=quantizer, compute_dtype=eff_cd)

        result = jax.eval_shape(_build_one, sds)
        memo[sig] = result
        return result

    return apply_plan(abstract_model, plan, _make_fq)


__all__ = [
    "convert",
    "converted_template",
    "prepare",
    "prepared_template",
    "resolve",
    "strip",
]
