# Getting Started

Lignax is a pure-JAX quantization and low-precision compute library (`jax>=0.11.2`, `ml-dtypes>=0.5.0`) with zero
runtime dependencies on Equinox, Flax, Optax, ONNX, ONNX Runtime, or TensorRT. It provides the core numerical
primitives, PyTree containers, declarative plans, lifecycle transforms, calibration/PTQ/allocation tools, and native
FP8/MXFP8/NVFP4 compute primitives (`lignax.compute`) needed across QAT, PTQ, quantized storage, and low-precision
training.

## Installation

Requires Python `>=3.12`.

```sh
pip install lignax
# Optional multi-budget MILP allocator extra:
pip install 'lignax[milp]'
```

Or with [uv](https://docs.astral.sh/uv/):

```sh
uv add lignax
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

# fake_quant matches quantize(...).dequantize() bit-for-bit on finite inputs
w_fq = lignax.fake_quant(w, lignax.presets.w8_per_channel)
assert jnp.array_equal(w_hat, w_fq)
```

## Quickstart: Model QAT Lifecycle

Lignax operates on any standard JAX PyTree (dicts, dataclasses, Equinox modules, Flax modules, etc.):

```python
import jax
import jax.numpy as jnp
import lignax

# Any PyTree holding floating-point parameters
model = {
    "encoder": {"weight": jax.random.normal(jax.random.key(0), (16, 32)), "bias": jnp.zeros((16,))},
    "head": {"weight": jax.random.normal(jax.random.key(1), (8, 16)), "bias": jnp.zeros((8,))},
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

# 3. Wrap matched weights in FakeQuantized nodes (FP32 master weights, BF16 compute)
qat_model = lignax.prepare(model, plan, compute_dtype="bfloat16")

# 4. Resolve inside your jitted forward pass and compute gradients
@jax.jit
def loss_fn(m, x):
    resolved = lignax.resolve(m)
    h = jax.nn.relu(x @ resolved["encoder"]["weight"].T + resolved["encoder"]["bias"])
    return jnp.mean((h @ resolved["head"]["weight"].T + resolved["head"]["bias"]) ** 2)

x = jnp.ones((4, 32), dtype=jnp.bfloat16)
loss, grads = jax.value_and_grad(loss_fn)(qat_model, x)

# 5. Apply post-step hygiene and inspect JIT-safe health telemetry
qat_model = lignax.clip_latent(qat_model)
health = lignax.quantizer_health(qat_model)

# 6. Freeze into live native-dtype QArray leaves for inference / checkpointing
q_model = lignax.convert(qat_model)
snr = lignax.quantization_snr(model, q_model)

# Or unwrap FakeQuantized nodes back to their exact latent master weights
raw_weights = lignax.strip(qat_model)
```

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
