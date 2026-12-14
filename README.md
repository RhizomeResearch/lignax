# Lignax

A pure-JAX quantization library (`jax>=0.11.1`, `ml-dtypes>=0.5.0`) with zero dependencies on Equinox, Flax, Optax,
ONNX, ONNX Runtime, or TensorRT.

The name *Lignax* is a botanical analogy (*lignin* + the `-ax` suffix for JAX): just as lignin hardens soft plant tissue
into a compact, rigid structure, quantization hardens floating-point weights into compact low-precision formats. It
works standalone or in tandem with *Meristax* (*meristem*) and *Auxinax* (*auxin*).

## Installation

Requires Python `>=3.12`.

```sh
pip install lignax

# Optional: exact multi-budget MILP mixed-precision solver (SciPy HiGHS)
pip install 'lignax[milp]'
```

## Quickstart

```python
import jax
import jax.numpy as jnp
import lignax

model = {
    "linear": {
        "weight": jax.random.normal(jax.random.key(0), (16, 32)),
        "bias": jnp.zeros((16,)),
    }
}

plan = lignax.QuantPlan(
    rules=[
        lignax.Rule(pattern="**.bias", skip=True),
        lignax.Rule(min_ndim=2, spec=lignax.presets.w4_per_channel),
    ]
)

qat_model = lignax.prepare(model, plan, compute_dtype="bfloat16")
resolved = lignax.resolve(qat_model)  # fake-quantized bfloat16 weights
q_model = lignax.convert(qat_model)  # frozen native int4 QArray weights
```

## Documentation

- [Getting Started](./docs/getting-started.md) — Installation, core concepts, end-to-end QAT walkthrough, and built-in
  presets.
- [Formats, Encodings, and Specs](./docs/formats-and-specs.md) — Element formats, negative-from-right granularities,
  `Encoding`, `QSpec`, rounding, and numerical guarantees.
- [Plans, Lifecycle, and QAT](./docs/plans-and-qat.md) — `QuantPlan` rules, `explain`, `PlanManifest`, quantizer nodes,
  optimizer masks, `clip_latent`, telemetry, and scanned/sharded stochastic rounding.
- [Calibration, PTQ, and Mixed-Precision Allocation](./docs/calibration-and-ptq.md) — Streaming C4/WikiText-2/ImageNet
  calibration datasets, single-pass 64-bit histograms, bounded-memory `GPTQ`/`GPTAQ`, soft-rounding, and bit allocation.
- [Storage, Checkpoints, and Export](./docs/storage-and-export.md) — `QArray` storage, sub-byte packing, sharding
  validation, 1-byte `ml_dtypes` deserialization, and the provisional `export_ops` ONNX lowering seam.
- [API Reference](./docs/api-reference.md) — Reference of all public modules, classes, functions, and exceptions.
- [Development and Architecture](./docs/development.md) — Local setup, tests, checks, layer architecture, and stability
  tiers.
- [Design Specifications](./docs/designs/SITEMAP.md) — Authoritative architectural specifications.
- [Changelog](./CHANGELOG.md) — Release history and notable changes.

## License

Lignax is licensed under the [MIT License](./LICENSE.md).
