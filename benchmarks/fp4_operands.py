"""Compare Quartet II and Mosaic operand choices on one batched projection."""

import json
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from lignax import ComputeCompatibilityError, compute, rounding
from lignax.compute._backends import _EMULATED_CTX


def _mosaic(base):
    # dX = dY W uses weights. dW = dY.T X uses activations.
    policy = replace(
        base,
        grad_lhs=replace(base.grad_lhs, rhs=base.fprop.rhs),
        grad_rhs=replace(base.grad_rhs, rhs=base.fprop.lhs),
    )
    assert policy.grad_lhs.rhs == base.fprop.rhs
    assert policy.grad_rhs.rhs == base.fprop.lhs
    return policy


def _rotation(key, width):
    # Sylvester entries follow the parity of the row and column intersection.
    h = np.array(
        [[(-1) ** (i & j).bit_count() for j in range(width)] for i in range(width)],
        dtype=np.float32,
    )
    bits = rounding._stochastic_bits_u32(key, (width,))
    signs = 1 - 2 * (bits & 1).astype(jnp.float32)
    return signs[:, None] * (h / np.float32(np.sqrt(width)))


def _quantize(rule, x, key=None):
    q = rule.quantize_operand(x[None], key=key, ctx=_EMULATED_CTX)
    return q.dequantize(jnp.float32)[0]


def _rotate(x, h):
    rows = x.reshape(-1, h.shape[0]).astype(jnp.float32)
    return jnp.matmul(rows, h, precision=jax.lax.Precision.HIGHEST).reshape(x.shape)


def _product(a, b, spec, key, role):
    """Reconstruct a single GEMM from component quantizers outside the AD rules."""
    root = jax.random.fold_in(key, role)
    if spec.rht is not None:
        width = spec.rht.block_size
        h = _rotation(jax.random.fold_in(root, 2), width)
        a, b = _rotate(a, h), _rotate(b, h)
    left = _quantize(spec.lhs, a, jax.random.fold_in(root, 0))
    right = _quantize(spec.rhs, b, jax.random.fold_in(root, 1))
    return jnp.matmul(left, right.T, precision=jax.lax.Precision.HIGHEST).astype(
        jnp.bfloat16
    )


def _reference(x, w, dy, policy, key):
    x2 = x.reshape(-1, x.shape[-1])
    dy2 = dy.reshape(-1, dy.shape[-1])
    y = _product(x2, w, policy.fprop, key, 0).reshape(dy.shape)
    if policy.backward_from_forward:
        x2 = _quantize(policy.fprop.lhs, x2)
        w = _quantize(policy.fprop.rhs, w)
    return (
        y,
        _product(dy2, w.T, policy.grad_lhs, key, 1).reshape(x.shape),
        _product(dy2.T, x2.T, policy.grad_rhs, key, 2),
    )


def _pullback(fn, x, w, dy):
    y, vjp = jax.vjp(fn, x, w)
    return y, *vjp(dy)


def _relative(actual, expected):
    a, b = (np.asarray(v, dtype=np.float32) for v in (actual, expected))
    if not np.all(np.isfinite(a)) or not np.any(a):
        raise AssertionError("Expected a finite nonzero product")
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _check(x, w, dy, policy, key):
    restored = compute.Policy.from_json(policy.to_json())
    assert restored == policy

    def project(x, w):
        return compute.linear(x, w, policy=restored, key=key, backend="emulated")

    def frozen(x, w, dy):
        y, vjp = jax.vjp(lambda z: project(z, jax.lax.stop_gradient(w)), x)
        return y, *vjp(dy)

    trace = jax.make_jaxpr(frozen)(x, w, dy)
    passes = [
        eqn.params["gemm"]
        for eqn in trace.jaxpr.eqns
        if eqn.primitive.name == "lignax_compute_fprop"
    ]
    assert passes == ["fprop", "grad_lhs"], passes
    actual = jax.jit(lambda x, w, dy: _pullback(project, x, w, dy))(x, w, dy)
    # Use the same compilation boundary for both products. Eager CUDA
    # dispatch can change GEMM reduction order at a bfloat16 midpoint.
    expected = jax.jit(lambda x, w, dy: _reference(x, w, dy, policy, key))(x, w, dy)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(
            np.asarray(a, np.float32), np.asarray(b, np.float32), atol=1e-5, rtol=1e-5
        )
    for a, b in zip(actual[:2], jax.jit(frozen)(x, w, dy), strict=True):
        np.testing.assert_array_equal(a, b)
    remat = jax.jit(lambda x, w, dy: _pullback(jax.checkpoint(project), x, w, dy))(
        x, w, dy
    )
    for a, b in zip(actual, remat, strict=True):
        np.testing.assert_array_equal(a, b)
    return actual


def _shape_guard(x, w, policy, key):
    # On a host lacking FP4 hardware the device guard may fire before alignment.
    strict = replace(policy, pad_contracting=False)
    for backend in ("emulated", "native"):
        try:
            compute.linear(
                x[..., :-1],
                w[:, :-1],
                key=key,
                policy=strict,
                backend=backend,
                require_hardware=backend == "native",
            )
        except ComputeCompatibilityError as error:
            assert error.gemm == "fprop"
            if backend == "emulated":
                assert "63" in error.reason
            print(json.dumps({"backend": backend, "rejected": error.reason}))
        else:
            raise AssertionError("Expected unpadded width 63 to be rejected")


def _padding(policy, key):
    """Compare explicit and automatic padding for the weight gradient."""
    x, dy = [
        jax.random.normal(jax.random.key(seed), (16768, 16), dtype=jnp.bfloat16)
        for seed in (3, 4)
    ]
    w = jnp.ones((16, 16), dtype=jnp.bfloat16)

    def weight_gradient(x, dy):
        _, pullback = jax.vjp(
            lambda w: compute.linear(x, w, policy=policy, key=key, backend="emulated"),
            w,
        )
        return pullback(dy)[0]

    grad = jax.jit(weight_gradient)
    root = jax.random.fold_in(key, 2)
    for rows in (16704, 16768):
        actual = grad(x[:rows], dy[:rows])
        x_fwd = jax.jit(lambda v: _quantize(policy.fprop.lhs, v))(x[:rows])
        a, b = [jnp.pad(v.T, ((0, 0), (0, 16768 - rows))) for v in (dy[:rows], x_fwd)]
        expected = jax.jit(lambda a, b: _product(a, b, policy.grad_rhs, key, 2))(a, b)
        np.testing.assert_allclose(
            np.asarray(actual, np.float32),
            np.asarray(expected, np.float32),
            rtol=1e-5,
            atol=1e-5,
        )
        rotated = _rotate(a, _rotation(jax.random.fold_in(root, 2), 128))
        q = policy.grad_rhs.lhs.quantize_operand(
            rotated[None],
            key=jax.random.fold_in(root, 0),
            ctx=_EMULATED_CTX,
        )
        tail = np.asarray(q.values[0, :, -128:], np.float32)
        print(
            json.dumps(
                {
                    "rows": rows,
                    "padding": 16768 - rows,
                    "dy_tail_mean_square": float(jnp.mean(rotated[:, -128:] ** 2)),
                    "dy_tail_max_code_fraction": float(np.mean(np.abs(tail) == 6)),
                    "dw_relative_error": _relative(actual, dy[:rows].T @ x[:rows]),
                }
            )
        )


def main():
    x, w, dy = [
        jax.random.normal(jax.random.key(seed), shape, dtype=jnp.bfloat16)
        for seed, shape in enumerate(((2, 64, 64), (128, 64), (2, 64, 128)))
    ]
    key = jax.random.key(42)
    baseline = _pullback(lambda x, w: x @ w.T, x, w, dy)
    quartet = compute.presets.nvfp4_quartet_ii
    fos = compute.presets.nvfp4_four_over_six
    assert isinstance(fos.fprop, compute.GemmSpec)
    assert isinstance(quartet.fprop, compute.GemmSpec)
    asymmetric = replace(quartet, fprop=replace(quartet.fprop, rhs=fos.fprop.rhs))
    assert quartet.fprop.lhs != fos.fprop.rhs

    def compare(name, policy):
        actual = _check(x, w, dy, policy, key)
        errors = {
            label: _relative(a, b)
            for label, a, b in zip(("y", "dx", "dw"), actual, baseline, strict=True)
        }
        print(json.dumps({"policy": name, "relative_error": errors}), flush=True)
        return actual[0]

    compare("nvfp4", compute.presets.nvfp4)
    compare("independent_cast", replace(quartet, backward_from_forward=False))
    for suffix, base in (("", quartet), ("_2d", asymmetric)):
        y = compare("quartet" + suffix, base)
        hybrid = compare("mosaic" + suffix, _mosaic(base))
        np.testing.assert_array_equal(y, hybrid)
        # Compare orientations only in the same, unrotated basis.
        assert isinstance(base.fprop, compute.GemmSpec)
        weight = base.fprop.rhs
        mismatch = _relative(_quantize(weight, w.T).T, _quantize(weight, w))
        print(
            json.dumps(
                {
                    "weight_geometry": "2d" if suffix else "1d",
                    "transpose_error": mismatch,
                }
            )
        )
        if suffix:
            assert mismatch == 0
    policy = _mosaic(quartet)
    _shape_guard(x, w, policy, key)
    _padding(policy, key)


if __name__ == "__main__":
    main()
