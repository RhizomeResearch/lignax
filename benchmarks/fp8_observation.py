"""Experimental, trace-time observation of Lignax's differentiated tensorwise GEMMs.

A site label lives in the named scope of a product. The JAX program returns
arrays for all statistics, including incoming derivatives available only after
autodiff. No model leaf, gradient or imperative callback carries statistics.
This benchmark depends on JAX's internal control-flow representation.
"""

from __future__ import annotations

import re
from functools import partial

import jax
import jax.numpy as jnp
from jax.extend import core

from lignax import compute, formats
from lignax.compute._backends import (
    _exec_emulated,
    _exec_xla_fp8,
    _get_quantize_context,
    _pad_float_operand,
    _rescale_product,
)
from lignax.compute._policy import _F32_TINY, _FP8_CONTRACTING_ALIGNMENT
from lignax.compute._prim import compute_fprop_p
from lignax.numerics import _abs_for_amax, _peak_scale
from lignax.rounding import _scale_input

_LABEL = re.compile(r"\blignax_(site|layer)_(\d+)\b")
_ROLES = {"fprop": (0, 1), "grad_lhs": (2, 1), "grad_rhs": (2, 0)}
_FORMATS = tuple(formats.get(fmt) for fmt in ("fp8_e4m3fn", "fp8_e4m3fn", "fp8_e5m2"))
_LIMITS = tuple(float(fmt.qmax) for fmt in _FORMATS)


def site(index: int, *, scanned: bool = False):
    """Tag a product. Scanned sites reserve consecutive slots in logical layer order."""
    if type(index) is not int or index < 0:
        raise ValueError("A site index must be a nonnegative integer")
    return jax.named_scope(f"lignax_{'layer' if scanned else 'site'}_{index}")


def _site_label(eq, inherited):
    for marker in _LABEL.findall(str(eq.source_info.name_stack)):
        if inherited is not None and marker != inherited:
            raise ValueError("A product cannot belong to conflicting nested FP8 sites")
        inherited = marker
    if inherited is not None and eq.primitive.name == "dot_general":
        raise ValueError("A tagged product lost its primitive during batching")
    return inherited


def _has_product(program, tag):
    for eq in program.eqns:
        if eq.primitive is compute_fprop_p:
            return True
        # A tagged dot may be all that remains of an independently
        # batched product inside a nested jit. Never replay it unobserved.
        label = _site_label(eq, tag)
        if any(_has_product(jp, label) for jp in core.jaxprs_in_params(eq.params)):
            return True
    return False


def _peak(x):
    return jnp.max(_abs_for_amax(x.astype(jnp.float32)))


def _scaled_dot(lhs, rhs, scale, role, backend):
    # The canonical RHS is already transposed for each backward product.
    i, j = _ROLES[role]
    ctx = _get_quantize_context(backend)

    def encode(x, k):
        fmt = _FORMATS[k]
        scaled = _scale_input(x.astype(jnp.float32), scale[k], fmt)
        return ctx.quantize(scaled, fmt)

    a, b = encode(lhs, i), encode(rhs, j)
    if not ctx.is_native:
        # Match the emulated control's FP32 decoded operands. Rescaling
        # only after the dot has different rounding and overflow behavior.
        return _exec_emulated(
            ctx.decode(a, _FORMATS[i]) * scale[i],
            ctx.decode(b, _FORMATS[j]) * scale[j],
        )
    # Unaligned short contractions can multiply the codes in FP16 on CUDA.
    pad = -a.shape[-1] % _FP8_CONTRACTING_ALIGNMENT
    acc = _exec_xla_fp8(_pad_float_operand(a, pad), _pad_float_operand(b, pad))
    return _rescale_product(acc, scale[i], scale[j])


def _record(eq, args, index, state, scales, loss_scale, shared_amax):
    params = eq.params
    role = params["gemm"]
    if params["pass_spec"] != getattr(compute.presets.fp8_tensorwise, role):
        raise ValueError("Only tensorwise FP8 policies are supported")
    if params["lhs_spec"].is_qarray or params["rhs_spec"].is_qarray:
        raise ValueError(
            "Frozen or cached operands need a separate FP8 observation rule"
        )
    lhs, rhs = args[:2]
    old = state[index]
    absent = jnp.float32(-1)
    if role == "fprop":
        maxima = (_peak(lhs), _peak(rhs), absent)
    else:
        maxima = (absent, absent, _peak(lhs) / loss_scale)
    state = state.at[index].set(jnp.maximum(old, jnp.stack(maxima)))
    if scales is None and not (shared_amax and params["coalesced_batch_dims"]):
        return eq.primitive.bind(*args, **params), state
    if (
        params["return_lhs_xq"]
        or (scales is not None and params["require_hardware"])
        or params["shard_axes"] is not None
    ):
        raise ValueError(
            "Delayed prototype requires uncached products without manual GEMM collectives"
        )
    # Standard vmap uses a separate tensor scale per example. Collapse
    # mapped rows before casting for one X or dY scale in both timing arms.
    batch_axis = lhs.ndim - 3
    rows = jnp.moveaxis(lhs, batch_axis, 0)
    flat = rows.reshape(rows.shape[0], -1, rows.shape[-1])
    if scales is None:
        (out,) = eq.primitive.bind(
            flat, *args[1:], **(params | {"coalesced_batch_dims": ()})
        )
    else:
        out = _scaled_dot(flat, rhs, scales[index], role, params["backend"])
        out = out.astype(params["preferred_element_type"])
    result = jnp.moveaxis(out.reshape(*rows.shape[:-1], rhs.shape[1]), 0, batch_axis)
    return (result,), state


def _scan(params, args, state, run, layer, count):
    length = params["length"]
    nconst, ncarry, _ = map(len, params["ft_in"].unpack())
    fixed = args[:nconst]
    init = args[nconst : nconst + ncarry]
    xs = args[nconst + ncarry :]

    def body(carry, item):
        values, peaks = carry
        i, x = item
        result, peaks = run(
            params["jaxpr"],
            (*fixed, *values, *x),
            peaks,
            layer=layer * length + i,
            count=count * length,
        )
        return (result[:ncarry], peaks), result[ncarry:]

    (final, state), ys = jax.lax.scan(
        body,
        (init, state),
        (jnp.arange(length), xs),
        reverse=params["reverse"],
        unroll=params["unroll"],
    )
    return (*final, *ys), state


def _nested(eq, args, state, run, layer, count):
    p = eq.params
    name = eq.primitive.name
    if name == "scan":
        return _scan(p, args, state, run, layer, count)
    if name == "cond":
        branches = tuple(partial(run, jp) for jp in p["branches"])
        return jax.lax.switch(args[0], branches, args[1:], state)
    if name == "remat2":
        return jax.checkpoint(
            partial(run, p["jaxpr"]), prevent_cse=p["prevent_cse"], policy=p["policy"]
        )(args, state)
    if name in ("jit", "pjit"):
        if any(p["donated_invars"]) or any(
            x is not None for x in (*p["in_layouts"], *p["out_layouts"])
        ):
            raise ValueError("Nested donation or device-local layouts are unsupported")
        # Re-trace with the extra result, leaving observation placement unspecified.
        return jax.jit(
            partial(run, p["jaxpr"]),
            in_shardings=(p["in_shardings"], None),
            out_shardings=(p["out_shardings"], None),
        )(args, state)
    raise ValueError(f"Unsupported nested product under {name}")


def _evaluate(
    program,
    inputs,
    state,
    *,
    scales,
    loss_scale,
    shared_amax,
    covered,
    tag=None,
    layer=0,
    count=1,
):
    """Interpret a differentiated graph while carrying one bounded max buffer."""
    env = dict(zip(program.all_invars, (*program.consts, *inputs), strict=True))

    def read(v):
        return v.val if isinstance(v, core.Literal) else env[v]

    for eq in program.eqns:
        args = tuple(map(read, eq.invars))
        label = _site_label(eq, tag)
        with eq.ctx.manager:
            if eq.primitive is compute_fprop_p:
                if label is None:
                    raise ValueError("Every Lignax product must be tagged with site()")
                scanned = label[0] == "layer"
                base = int(label[1])
                end = base + (count if scanned else 1)
                if end > state.shape[0]:
                    raise ValueError("A site exceeds the available observation slots")
                if eq.params["gemm"] == "fprop":
                    declaration = (label, end)
                    for slot in range(base, end):
                        if covered.setdefault(slot, declaration) != declaration:
                            raise ValueError(
                                f"FP8 site declarations overlap at slot {slot}"
                            )
                index = base + layer if scanned else base
                values, state = _record(
                    eq, args, index, state, scales, loss_scale, shared_amax
                )
            elif any(
                _has_product(jp, label) for jp in core.jaxprs_in_params(eq.params)
            ):
                run = partial(
                    _evaluate,
                    scales=scales,
                    loss_scale=loss_scale,
                    shared_amax=shared_amax,
                    covered=covered,
                    tag=label,
                    layer=layer,
                    count=count,
                )
                values, state = _nested(eq, args, state, run, layer, count)
            else:
                params = eq.primitive.get_bind_params(eq.params)
                result = eq.primitive.bind(*args, **params)
                values = result if eq.primitive.multiple_results else (result,)
        env.update(zip(eq.outvars, values, strict=True))
    return tuple(map(read, program.outvars)), state


def observed_value_and_grad(
    fn,
    num_sites: int,
    *,
    margin: int = 1,
    has_aux: bool = False,
    shared_amax: bool = False,
):
    """Observe tensorwise FP8 products in a differentiated function.

    Leave reference unset to run current scaling. Set shared_amax to
    pool coalesced vmap lanes before each cast, matching delayed scaling.
    Supply unscaled X, W and dY maxima for delayed scaling with headroom
    in powers of two. Each result pairs the ordinary value_and_grad output
    with peaks, seen masks and flags for finite observations beyond the
    available range.
    """
    if type(num_sites) is not int or num_sites < 1:
        raise ValueError("num_sites must be positive")
    if type(margin) is not int or not 0 <= margin < 127:
        raise ValueError("margin must be a nonnegative FP32 exponent")
    differentiate = jax.value_and_grad(fn, has_aux=has_aux)

    def observed(*args, reference=None, loss_scale=1.0):
        loss_scale = jnp.asarray(loss_scale, jnp.float32)
        if loss_scale.shape:
            raise ValueError("Expected a scalar loss scale")
        invalid = ~jnp.isfinite(loss_scale) | (loss_scale <= 0)
        scales = None
        shape = (num_sites, 3)
        if reference is not None:
            reference = jnp.asarray(reference, jnp.float32)
            if reference.shape != shape:
                raise ValueError("Expected (sites, 3) reference maxima")
            floor = _F32_TINY * jnp.array(_LIMITS, jnp.float32)
            capacity = jnp.maximum(reference, floor) * (2.0**margin)
            scales = jnp.stack(
                [_peak_scale(capacity[:, k], limit) for k, limit in enumerate(_LIMITS)],
                axis=1,
            )
            scales = scales.at[:, 2].set(
                jnp.maximum(scales[:, 2] * loss_scale, _F32_TINY)
            )
            invalid |= ~jnp.isfinite(capacity) | (reference < 0) | ~jnp.isfinite(scales)
        program, output_shape = jax.make_jaxpr(differentiate, return_shape=True)(*args)
        # -1 is outside the domain of |x|, including a real observed zero.
        covered = {}
        result, peaks = _evaluate(
            program,
            jax.tree.leaves(args),
            jnp.full(shape, -1.0, jnp.float32),
            scales=scales,
            loss_scale=loss_scale,
            shared_amax=shared_amax,
            covered=covered,
        )
        if len(covered) != num_sites:
            raise ValueError("Missing live forward products for declared sites")
        seen = peaks != -1
        failed = jnp.zeros_like(seen)
        if reference is not None:
            failed = seen & ~invalid & jnp.isfinite(peaks) & (peaks > capacity)
        peaks = jnp.where(invalid, jnp.nan, peaks)
        output = jax.tree.unflatten(jax.tree.structure(output_shape), result)
        return output, (jnp.where(seen, peaks, 0), seen, failed)

    return observed


def seed_amax(fn, num_sites: int, *args):
    """Require a representative positive observation before starting delayed history."""
    measure = observed_value_and_grad(fn, num_sites, shared_amax=True)

    @jax.jit
    def initial(*inputs):
        _, (peaks, seen, _) = measure(*inputs)
        return peaks, jnp.all(seen & jnp.isfinite(peaks) & (peaks > 0))

    peaks, valid = initial(*args)
    if not bool(valid):
        raise ValueError(
            "Each operand needs a finite positive initial maximum. "
            "Use representative calibration inputs or supply a known positive history."
        )
    return peaks


def observation_transform(num_sites: int, *, delayed: bool = True, margin: int = 1):
    """Use one grid per microbatch in both arms of the Auxinax experiment."""

    def transform(scaled_loss):
        measure = observed_value_and_grad(
            scaled_loss, num_sites, margin=margin, has_aux=True, shared_amax=True
        )

        def observed(*args):
            return measure(
                *args, loss_scale=args[5], reference=args[7] if delayed else None
            )

        return observed

    return transform
