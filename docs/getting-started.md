# Getting Started

Lignax is a pure-JAX quantization and low-precision compute library (`jax>=0.11.2`, `ml-dtypes>=0.5.0`) with zero
runtime dependencies on Equinox, Flax, Optax, ONNX, ONNX Runtime, or TensorRT. It provides the core numerical
primitives, PyTree containers, declarative plans, lifecycle transforms, calibration/PTQ/allocation tools, and native
FP8/MXFP8/NVFP4 compute primitives (`lignax.compute`) needed across QAT, PTQ, quantized storage, and low-precision
training.

## Installation

Lignax 0.3.0 requires Python 3.12 or newer. For an unreleased checkout use `uv sync --locked` in the repository root,
then run `uv run python examples/packed_checkpoint.py`. For a published version install from PyPI.

```sh
pip install 'lignax>=0.3.0,<0.4.0'
# Include the optional solver.
pip install 'lignax[milp]>=0.3.0,<0.4.0'
```

For joint training with Meristax and Auxinax, install all three packages in the same environment.

```sh
pip install 'lignax>=0.3,<0.4' 'meristax>=3,<4' 'auxinax>=3,<4'
```

See the [development guide](dev/index.md) to work from source.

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

[Train and convert a projection](tutorials/train-an-int4-projection.md) to see how the optimizer handles the frozen
partition.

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

- [Low-Precision Compute](how-to/low-precision-compute.md) — Native FP8, MXFP8, and NVFP4 training and frozen-`QArray`
  inference (`lignax.compute`), `vmap` batch coalescing, research FP4 recipes, and multi-GPU GSPMD/`shard_map`.
- [Formats, Encodings, and Specs](concepts/formats-and-specs.md) — Custom formats, granularities, rounding, and
  numerical guarantees.
- [Plans, Lifecycle, and QAT](concepts/plans-and-qat.md) — Rules, manifests, optimizer masks, hygiene, telemetry, and
  `lax.scan` / sharded stochastic rounding.
- [Calibration, PTQ, and Mixed-Precision Allocation](how-to/calibration-and-ptq.md) — Streaming calibration datasets,
  outlier-safe `Histogram` + `mse`/`percentile`, single-Cholesky `GPTQ`, soft-rounding, and knapsack bit allocation.
- [Storage, Checkpoints, and Export](how-to/storage-and-export.md) — `QArray` packing, 1-byte `ml_dtypes` checkpoint
  reload, sharding validation, and `export_ops`.
- [API Reference](reference/api/index.md) — Complete reference of public modules, classes, functions, and exceptions.
