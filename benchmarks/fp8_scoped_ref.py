"""Exercise scoped Ref observation on emulated tensorwise FP8 products.

Run python benchmarks/fp8_scoped_ref.py on CPU. To include a two-way data
partition set XLA_FLAGS=--xla_force_host_platform_device_count=2. This
standalone experiment registers private JAX rules for its own primitive.
Tested with JAX 0.11.2 and 0.12.1. Both can reject a data-dependent branch.
It observes current scaling and never changes the training API.
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import core
from jax._src.interpreters import ad, batching
from jax._src.state import discharge
from jax._src.state.types import AbstractRef, ReadEffect, WriteEffect

from lignax import compute
from lignax.numerics import _abs_for_amax

_record = core.Primitive("lignax_benchmark_record_max")
_record.is_effectful = lambda _: True
_record.ref_primitive = True
_record.multiple_results = True
_record.def_effectful_abstract_eval(
    lambda ref, value: ([], {ReadEffect(0), WriteEffect(0)})
)


@_record.def_impl
def _write(ref, value):
    ref[...] = jnp.maximum(ref[...], value)
    return ()


@discharge.register_discharge_rule(_record)
def _discharge(ctx, ref, value):
    return (jnp.maximum(ref, value), None), ()


def _record_batch(axis_data, args, dims):
    ref, values = args
    if dims[0] is not None:
        raise ValueError("The reference must be shared across lanes")
    if dims[1] is not None:
        values = jnp.max(values, axis=dims[1])
    _record.bind(ref, values)
    return (), ()


ad.primitive_jvps[_record] = lambda primals, tangents: (_record.bind(*primals), ())
batching.fancy_primitive_batchers[_record] = _record_batch


def _observe(ref, slot, role, x):
    # A MAX over -1 sentinels also computes OR of the presence bits.
    peak = jnp.max(_abs_for_amax(x.astype(jnp.float32)))
    _record.bind(ref, jnp.full(ref.shape, -1, jnp.float32).at[slot, role].set(peak))


@jax.custom_vjp
def _tap(y, ref, slot):
    return y


def _forward(y, ref, slot):
    return y, (ref, slot)


def _backward(residual, dy):
    ref, slot = residual
    _observe(ref, slot, 2, dy)
    return dy, None, None


_tap.defvjp(_forward, _backward)


def _run(weights, x, skipped, *, mode, conditional):
    ref = jax.new_ref(jnp.full((4, 3), -1, jnp.float32))

    def product(x, w, slot):
        _observe(ref, slot, 0, x)
        _observe(ref, slot, 1, w)
        y = compute.linear(
            x,
            w,
            policy=compute.presets.fp8_tensorwise,
            backend="emulated",
            vmap_axes=mode,
        )
        return _tap(y, ref, slot)

    call = jax.vmap(jax.jit(jax.checkpoint(product)), in_axes=(0, None, None))

    def layer(x, item):
        w, slot = item

        # Both invocations share a slot. Their largest X and dY come from opposite calls.
        def apply(z):
            return call(z, w, slot) / 2 + call(z / 2, w, slot)

        if conditional:
            return jax.lax.cond(slot == skipped, lambda z: z, apply, x), None
        return apply(x), None

    def loss(w):
        def block(x, items):
            return jax.lax.scan(layer, x, items)

        items = (w.reshape(2, 2, 4, 4), jnp.arange(4).reshape(2, 2))
        y, _ = jax.lax.scan(block, x, items)
        return jnp.sum(y.astype(jnp.float32) ** 2)

    value, dw = jax.value_and_grad(loss)(weights)
    return value, dw, jax.freeze(ref)


def main():
    factors = np.array([0.25, 2, 0.5, 4], np.float32)
    weights = jnp.asarray(factors, jnp.bfloat16)[:, None, None] * jnp.eye(
        4, dtype=jnp.bfloat16
    )
    x = jnp.full((2, 4), jnp.array([[1], [2]], jnp.bfloat16))
    if jax.device_count() >= 2:
        mesh = jax.make_mesh((2,), ("data",), axis_types=(jax.sharding.AxisType.Auto,))
        x = jax.device_put(
            x, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data"))
        )
    print(jax.__version__, x.sharding)
    for mode in ("coalesce", "independent"):
        for conditional in (False, True):
            try:
                start = time.perf_counter()
                fn = jax.jit(_run, static_argnames=("mode", "conditional"))
                compiled = fn.lower(
                    weights, x, jnp.int32(1), mode=mode, conditional=conditional
                ).compile()
                elapsed = time.perf_counter() - start
                value, dw, maxima = compiled(weights, x, jnp.int32(1))
            except (NotImplementedError, KeyError) as error:
                if not conditional or not (
                    error.args == (AbstractRef,)
                    or "State effect not supported in cond" in str(error)
                ):
                    raise
                print(mode, "conditional unsupported", repr(error))
                continue

            # Four scalar multiples of I give a closed-form pullback. Both
            # input rows are constant, so each dW entry gets 2*(1² + 2²).
            total = 0.5 if conditional else 1.0
            expected = []
            gradient = []
            before = 1.0
            for i, f in enumerate(factors):
                if conditional and i == 1:
                    expected.append([-1, -1, -1])
                    gradient.append(0)
                    continue
                after = before * f
                expected.append([2 * before, f, 4 * total**2 / after])
                gradient.append(10 * total**2 / f)
                before = after
            np.testing.assert_array_equal(value, 20 * total**2)
            np.testing.assert_array_equal(maxima, expected)
            np.testing.assert_array_equal(
                dw, np.broadcast_to(np.array(gradient)[:, None, None], dw.shape)
            )
            memory = compiled.memory_analysis()
            scratch = (
                "unavailable" if memory is None else f"{memory.temp_size_in_bytes} B"
            )
            print(
                mode,
                "conditional" if conditional else "unconditional",
                "passed",
                f"compile {elapsed:.3f}s, scratch {scratch}",
            )


if __name__ == "__main__":
    main()
