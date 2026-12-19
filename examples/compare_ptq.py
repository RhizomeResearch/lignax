"""Compare projection error on unseen inputs under a fixed INT4 encoding."""

import jax
import jax.numpy as jnp

import lignax
from lignax import ptq


def main():
    wk, xk = jax.random.split(jax.random.key(12))
    w = jax.random.normal(wk, (8, 32))
    x = jax.random.normal(xk, (160, 32))
    x = x + 0.5 * x[:, :1]
    calibration, test = x[:128], x[128:]
    spec = lignax.QSpec(lignax.presets.w4_per_channel.encoding, lignax.absmax)
    factor = ptq.factor_hessian(
        ptq.InputStats.observe(calibration), percdamp=0.01, actorder=True
    )
    assert bool(factor.status.converged)
    for name, q in [
        ("round", lignax.quantize(w, spec)),
        ("gptq", ptq.gptq(w, factor, spec)),
    ]:
        error = jnp.mean((test @ w.T - test @ q.dequantize().T) ** 2)
        assert jnp.isfinite(error) and q.pack().nbytes == 8 * (16 + 4)
        print(f"{name} MSE {float(error):.6g}, packed bytes {q.pack().nbytes}")


if __name__ == "__main__":
    main()
