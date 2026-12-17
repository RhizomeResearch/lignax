# Getting Started

Lignax is a pure-JAX quantization and low-precision compute library (`jax>=0.11.2`, `ml-dtypes>=0.5.0`) with zero
runtime dependencies on Equinox, Flax, Optax, ONNX, ONNX Runtime, or TensorRT. It provides the core numerical
primitives, PyTree containers, declarative plans, lifecycle transforms, calibration/PTQ/allocation tools, and native
FP8/MXFP8/NVFP4 compute primitives (`lignax.compute`) needed across QAT, PTQ, quantized storage, and low-precision
training.

## Installation

Lignax 0.3 requires Python 3.12 or newer. To use this version from source before publication, run these commands from
the Lignax checkout.

```sh
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e .
.venv/bin/python -c "import lignax"
```

For the optional multi-budget MILP allocator, use `-e '.[milp]'` in place of `-e .`. To try Lignax alongside Meristax
3.0 and Auxinax 3.0, place matching checkouts in adjacent directories and install the three sources together.

```sh
uv pip install --python .venv/bin/python -e . -e ../meristax -e ../auxinax
.venv/bin/python ../meristax/examples/finetuning/quantized_recovery.py
```

Once published, use `uv add 'lignax>=0.3.0,<0.4.0'` or install from PyPI with pip.

```sh
pip install 'lignax>=0.3.0,<0.4.0'
# Include the optional solver.
pip install 'lignax[milp]>=0.3.0,<0.4.0'
```

## Core Concepts

Lignax separates *what a quantized tensor looks like on disk* from *how it is produced during training*:

1. **`Format`** — Scalar number grid (`int4_narrow`, `int8`, `fp8_e4m3fn`, `fp4_e2m1fn`, `nf4`, and more).
1. **`Encoding`** — Pure, hashable, JSON-serializable storage schema pairing a `Format` with one or two `ScaleLevel`s
   (granularity, scale dtype, symmetric/asymmetric).
1. **`QSpec`** — Runtime quantization policy pairing an `Encoding` with a range estimator (`absmax`, `minmax`, `fixed`,
   or `learned(...)`), rounding mode (`"nearest"`, `"stochastic"`, `"floor"`), gradient estimator (`ste_clipped`,
   `ste_identity`), and numerical floor `eps`.
1. **PyTree nodes** — `QArray` for frozen quantized storage and `FakeQuantized` for QAT latent weights paired with a
   `DynamicQuantizer`, `StaticQuantizer`, or `LearnedQuantizer`.
1. **`QuantPlan` & lifecycle** — Ordered selection rules audited with `explain`, compiled into a `PlanManifest`, and
   applied via `prepare` → `resolve` → `convert` (or `strip`).

## Quickstart: Array Quantization

Quantize any floating-point JAX array into a `QArray` and reconstruct it with `.dequantize()`, or run differentiable
`fake_quant` directly:

```python
import jax.numpy as jnp
import lignax

w = jnp.linspace(-1.0, 1.0, 32, dtype=jnp.float32).reshape(4, 8)

# Quantize with a built-in per-output-channel int8 preset
q = lignax.quantize(w, lignax.presets.w8_per_channel)
w_hat = q.dequantize()  # preserves compute_dtype (float32 here)

# Check that the differentiable path reproduces this INT8 reconstruction.
w_fq = lignax.fake_quant(w, lignax.presets.w8_per_channel)
assert jnp.array_equal(w_hat, w_fq)
```

## Quickstart: Model QAT Lifecycle

This example takes one quantization-aware training step on a small JAX PyTree. The plan quantizes only the encoder
weight. Skipping the head and biases keeps them in floating point, and they still train. Use
[`lignax.partition`](plans-and-qat.md#semantic-roles-and-optimizer-masks) to keep frozen buffers such as the initial
scale out of the optimizer and weight decay.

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

## Built-In Presets

`lignax.presets` ships ready-to-use `QSpec` definitions:

| Preset                   | Format        | Scale Granularity                          | Scale Dtype                 | Range       | Tier        |
| ------------------------ | ------------- | ------------------------------------------ | --------------------------- | ----------- | ----------- |
| `presets.w4_per_channel` | `int4_narrow` | `Channel((-1,))`                           | `float32`                   | `learned()` | Normative   |
| `presets.w8_per_channel` | `int8_narrow` | `Channel((-1,))`                           | `float32`                   | `absmax`    | Normative   |
| `presets.a8_per_tensor`  | `int8`        | `Tensor()`                                 | `float32`                   | `absmax`    | Normative   |
| `presets.mxfp4`          | `fp4_e2m1fn`  | `Block(-1, 32)`                            | `float8_e8m0fnu`            | `absmax`    | Normative   |
| `presets.mxfp8`          | `fp8_e4m3fn`  | `Block(-1, 32)`                            | `float8_e8m0fnu`            | `absmax`    | Normative   |
| `presets.nvfp4`          | `fp4_e2m1fn`  | `Block(-1, 16)` + `Tensor()`               | `float8_e4m3fn` + `float32` | `absmax`    | Normative   |
| `presets.nvfp4_2d`       | `fp4_e2m1fn`  | `Block2D((-2, -1), (16, 16))` + `Tensor()` | `float8_e4m3fn` + `float32` | `absmax`    | Normative   |
| `presets.nf4`            | `nf4`         | `Block(-1, 64)`                            | `float32`                   | `absmax`    | Provisional |

Use `presets.make_nf4(block_size=64, *, two_level_scale=False)` to customize the NF4 block size or enable two-level
`float8_e4m3fn` block scales + `float32` tensor scales. All presets use `rounding="nearest"`, `estimator=ste_clipped`,
`eps=1e-7`, and symmetric scaling.

## Next Steps

- [Low-Precision Compute](./low-precision-compute.md) — Native FP8, MXFP8, and NVFP4 training and frozen-`QArray`
  inference (`lignax.compute`), `vmap` batch coalescing, research FP4 recipes, and multi-GPU GSPMD/`shard_map`.
- [Formats, Encodings, and Specs](./formats-and-specs.md) — Custom formats, granularities, rounding, and numerical
  guarantees.
- [Plans, Lifecycle, and QAT](./plans-and-qat.md) — Rules, manifests, optimizer masks, hygiene, telemetry, and
  `lax.scan` / sharded stochastic rounding.
- [Calibration, PTQ, and Mixed-Precision Allocation](./calibration-and-ptq.md) — Streaming calibration datasets,
  outlier-safe `Histogram` + `mse`/`percentile`, single-Cholesky `GPTQ`, soft-rounding, and knapsack bit allocation.
- [Storage, Checkpoints, and Export](./storage-and-export.md) — `QArray` packing, 1-byte `ml_dtypes` checkpoint reload,
  sharding validation, and `export_ops`.
- [API Reference](./api-reference.md) — Complete reference of public modules, classes, functions, and exceptions.
