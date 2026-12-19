# Train an INT4 projection

This example takes one quantization-aware training step on a small JAX PyTree. The plan quantizes only the encoder
weight. Skipping the head and biases keeps them in floating point, and they still train. Use
[`lignax.partition`](../concepts/plans-and-qat.md#semantic-roles-and-optimizer-masks) to keep frozen buffers such as the
initial scale out of the optimizer and weight decay.

```python
import jax
import jax.numpy as jnp
import lignax

model = {
    "encoder": {
        "weight": jax.random.normal(jax.random.key(0), (16, 32), dtype=jnp.float32),
        "bias": jnp.zeros(16, dtype=jnp.float32),
    },
    "head": {
        "weight": jax.random.normal(jax.random.key(1), (8, 16), dtype=jnp.float32),
        "bias": jnp.zeros(8, dtype=jnp.float32),
    },
}

# 1. Author a declarative first-match-wins QuantPlan
plan = lignax.QuantPlan(
    rules=[
        lignax.Rule(pattern="head.*", skip=True),
        lignax.Rule(pattern="**.bias", skip=True),
        lignax.Rule(min_ndim=2, spec=lignax.presets.w4_per_channel),
    ]
)

# 2. Audit coverage, shape compatibility, and bit savings (zero device allocation)
report = lignax.explain(model, plan)
assert not report.shape_errors
assert not report.dead_rules
assert set(report.matched) == {"encoder.weight"}

# 3. Keep the FP32 latent weight and resolve it to BF16 for the encoder product.
qat_model = lignax.prepare(model, plan, compute_dtype="bfloat16")
params, frozen = lignax.partition(qat_model)


# 4. Differentiate only the trainable partition.
def loss_fn(params, frozen, x, targets):
    resolved = lignax.resolve(lignax.combine(params, frozen))
    h = jax.nn.relu(x @ resolved["encoder"]["weight"].T + resolved["encoder"]["bias"])
    y = h @ resolved["head"]["weight"].T + resolved["head"]["bias"]
    return jnp.mean(jnp.square(y - targets))


# 5. Apply SGD and clip the latent weights after the update.
@jax.jit
def train_step(params, frozen, x, targets):
    loss, grads = jax.value_and_grad(loss_fn)(params, frozen, x, targets)
    updated = jax.tree.map(lambda p, g: p - 1e-4 * g, params, grads)
    return lignax.clip_latent(updated, frozen=frozen), loss


x = jax.random.normal(jax.random.key(2), (4, 32), dtype=jnp.bfloat16)
targets = jax.random.normal(jax.random.key(3), (4, 8), dtype=jnp.float32)
params, loss = train_step(params, frozen, x, targets)
assert jnp.isfinite(loss)
qat_model = lignax.combine(params, frozen)
health = lignax.quantizer_health(qat_model)

# 6. Measure quantization error relative to the updated latent weights.
raw_weights = lignax.strip(qat_model)
q_model = lignax.convert(qat_model)
snr = lignax.quantization_snr(raw_weights, q_model)
```

Use the converted `q_model` for inference. To resume training, save both `params` and `frozen` together with the
matching plan, compute dtype and any optimizer state. A fresh call to `prepare` can change the initial scale that the
learned multiplier depends on.

[Inspect storage after conversion](../how-to/storage-and-export.md).
