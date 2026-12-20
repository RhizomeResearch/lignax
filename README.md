# Lignax

A pure-JAX quantization and low-precision compute library (`jax>=0.11.2`, `ml-dtypes>=0.5.0`) with zero dependencies on
Equinox, Flax, Optax, ONNX, ONNX Runtime, or TensorRT.

The name *Lignax* is a botanical analogy (*lignin* + the `-ax` suffix for JAX): just as lignin hardens soft plant tissue
into a compact, rigid structure, quantization hardens floating-point weights into compact low-precision formats. It
works standalone or in tandem with *Meristax* (*meristem*) and *Auxinax* (*auxin*).

## Installation

Install [Lignax from PyPI](https://pypi.org/project/lignax/) with Python 3.12 or newer. The
[published guides](https://docs.rhizome-labs.com/libraries/lignax/) cover calibration, training and export.

```sh
pip install "lignax>=0.3,<0.4"

# Optional: exact multi-budget MILP mixed-precision solver (SciPy HiGHS)
pip install 'lignax[milp]>=0.3,<0.4'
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

# CPU reference for low-precision FP8 / MXFP8 / NVFP4 matrix multiplication (lazy subpackage)
x = jax.random.normal(jax.random.key(1), (8, 32), dtype=jnp.bfloat16)
w = jax.random.normal(jax.random.key(2), (16, 32), dtype=jnp.bfloat16)
y = lignax.compute.linear(x, w, policy=lignax.compute.presets.fp8_rowwise, backend="emulated")
```

## Documentation

[Choose a task](docs/index.md) or [run the offline experiments](examples/README.md).

- [Getting Started](docs/getting-started.md) — Installation, core concepts, array quantization and built-in presets.
- [Low-Precision Compute](docs/how-to/low-precision-compute.md) — Native FP8, MXFP8, and NVFP4 (`lignax.compute`)
  training and frozen-`QArray` inference, `vmap` batch coalescing, research FP4 recipes (`FourOverSix`, `Quartet II`
  `MS-EDEN`), and multi-GPU GSPMD/`shard_map`.
- [Formats, Encodings, and Specs](docs/concepts/formats-and-specs.md) — Element formats, negative-from-right
  granularities, `Encoding`, `QSpec`, rounding, and numerical guarantees.
- [Plans, Lifecycle, and QAT](docs/concepts/plans-and-qat.md) — `QuantPlan` rules, `explain`, `PlanManifest`, quantizer
  nodes, optimizer masks, `clip_latent`, telemetry, and scanned/sharded stochastic rounding.
- [Calibration, PTQ, and Mixed-Precision Allocation](docs/how-to/calibration-and-ptq.md) — Streaming
  C4/WikiText-2/ImageNet calibration datasets, single-pass 64-bit histograms, bounded-memory `GPTQ`/`GPTAQ`,
  soft-rounding, and bit allocation.
- [Storage, Checkpoints, and Export](docs/how-to/storage-and-export.md) — `QArray` storage, sub-byte packing, sharding
  validation, 1-byte `ml_dtypes` deserialization, and the provisional `export_ops` ONNX lowering seam.
- [API Reference](docs/reference/api/index.md) — Reference of all public modules, classes, functions, and exceptions.
- [Development and Architecture](docs/dev/index.md) — Local setup, tests, checks, layer architecture, and stability
  tiers.
- [Design Specifications](docs/designs/SITEMAP.md) — Authoritative architectural specifications.
- [Changelog](CHANGELOG.md) — Release history and notable changes.

## Agent skill

Run `npx skills add RhizomeResearch/skills --skill lignax` in your project, or use
`uvx library-skills --skill lignax --no-tool-skill` for the skill bundled with your installed wheel. See
[agent onboarding](https://docs.rhizome-labs.com/agent-skills) for the cross-library workflow.

## License

Lignax is licensed under the [MIT License](LICENSE.md).
