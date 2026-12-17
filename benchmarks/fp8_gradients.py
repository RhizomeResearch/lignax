"""Compare MXFP8 backward formats with FP32 products on matched derivatives."""

import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

from lignax import compute
from lignax.compute._backends import _get_quantize_context


def _examples(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(256, 768)).astype(np.float32)
    w = rng.normal(size=(768, 768)).astype(np.float32)
    g = rng.normal(size=(256, 768)).astype(np.float32)
    yield "normal", x, w, g
    yield "student_t3", x, w, rng.standard_t(3, size=g.shape).astype(np.float32)
    yield "laplace", x, w, rng.laplace(size=g.shape).astype(np.float32)
    yield "tiny", x, w, g * np.float32(2.0**-80)
    # One large value per block. Cancel it in dX so that losing the
    # smaller derivatives still changes the product substantially.
    spikes, balanced = g.copy(), w.copy()
    spikes[:, ::32] *= 2.0**17
    balanced[::32] *= 2.0**-17
    yield "cancelled_spikes", x, balanced, spikes


def _errors(x, w, dy, *, policy, backend):
    def project(x, w):
        return compute.linear(
            x, w, policy=policy, backend=backend, require_hardware=backend == "native"
        )

    _, vjp = jax.vjp(project, x, w)
    dx, dw = vjp(dy)
    ctx = _get_quantize_context(backend)
    quantized = policy.grad_lhs.lhs.quantize_operand(dy[None], key=None, ctx=ctx)
    lost = jnp.mean(
        (ctx.decode(quantized.values[0], quantized.encoding.format) == 0) & (dy != 0)
    )

    def relative(actual, reference):
        # Normalize before squaring to avoid underflow for tiny derivatives.
        scale = jnp.max(jnp.abs(reference))
        return jnp.linalg.norm((actual - reference) / scale) / jnp.linalg.norm(
            reference / scale
        )

    return jnp.stack(
        [
            relative(dx, jnp.matmul(dy, w, precision="highest")),
            relative(dw, jnp.matmul(dy.T, x, precision="highest")),
            lost,
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("native", "emulated"), default="emulated")
    backend = parser.parse_args().backend
    evaluate = jax.jit(_errors, static_argnames=("policy", "backend"))
    print(
        json.dumps(
            {
                "jax": jax.__version__,
                "device": jax.devices()[0].device_kind,
                "backend": backend,
            }
        )
    )
    for preset in ("mxfp8", "mxfp8_hybrid"):
        policy = getattr(compute.presets, preset)
        samples = {}
        for seed in range(8):
            for name, x, w, dy in _examples(seed):
                result = evaluate(x, w, dy, policy=policy, backend=backend)
                samples.setdefault(name, []).append(np.asarray(result))
        for name, values in samples.items():
            if not np.all(np.isfinite(values)):
                raise AssertionError(f"Nonfinite {preset} errors for {name}")
            dx, dw, lost = np.mean(values, axis=0).tolist()
            print(
                json.dumps(
                    {
                        "policy": preset,
                        "derivative": name,
                        "dx": dx,
                        "dw": dw,
                        "lost": lost,
                    }
                )
            )


if __name__ == "__main__":
    main()
