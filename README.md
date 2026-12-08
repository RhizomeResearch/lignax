# Lignax

Lignax is a JAX-only quantization library (`jax>=0.11.1`, `ml-dtypes>=0.5.0`) with zero dependencies on Equinox, Flax,
Optax, ONNX, ONNX Runtime, or TensorRT.

## Architecture

Lignax is organized into four acyclic layers (import order: `Layer 1 <- export_ops <- Layer 2 <- Layer 3`):

- **Layer 1 — Numerics, Formats, and `Encoding` (`Normative`):** Element `Format` protocol and bijective registry
  (`IntFormat`, `FloatFormat`), pure serializable `Encoding` separated from runtime `QSpec`, negative-from-right
  reduced-axis granularities (`Tensor`, `Channel`, `Block`), float32 `round_to` / `fake_quant` / `quantize` /
  `dequantize` with finite-input ONNX `"nearest"` parity, and integer-ALU IEEE-754 bit-manipulation emulation for
  FP8/FP4.
- **Layer 2 — Storage and QAT PyTree Nodes (`Normative`):** Frozen `@dataclass(frozen=True, eq=False)` PyTree nodes
  (`QArray`, `FakeQuantized`, `DynamicQuantizer`, `StaticQuantizer`, `LearnedQuantizer`) registered with `GetAttrKey`,
  live native `ml_dtypes` storage with explicit checkpoint `pack()`/`unpack()`, a pure-JAX 1-byte `ml_dtypes`
  `deserialise_filter_spec` helper, `compute_dtype` preservation, and Whole-Node Integrity guards.
- **Layer 3 — Plans, Lifecycle, Roles, and Telemetry (`Normative`):** Declarative `QuantPlan` rules compiled into
  schema-versioned `PlanManifest` JSON (and `extract_manifest`), single-pass `explain`, lifecycle transforms (`prepare`,
  scoped `resolve`, `convert`, `strip`), pure-Python `Encoding.layout` templates (`converted_template`,
  `prepared_template`, `storage_bits`), semantic `leaf_roles`/`roles` and partition-safe `trainable_mask`/`decay_mask`,
  ULP-safe `clip_latent`, and JIT-safe `quantizer_health`/`quantization_snr`.
- **Layer 4 — Export Seam and Additive Extensions (`Provisional`):** Flat unpacked `lignax.export_ops` lowering
  boundaries (`dequantize_linear`, `quantize_dequantize_linear`, `lowering_context`) and provisional contracts for
  `Block2D`, FP8 scale dtypes (`float8_e8m0fnu`, `float8_e4m3fn`), MXFP4/MXFP8/NVFP4 scaling, `CodebookFormat` (`nf4`),
  and odd integer bit widths (`int3`, `int5`–`int7`).

See [Design 01: Lignax Core Spine](./docs/designs/01-core-spine.md) for the full specification.

## Requirements

- Python `>=3.12`
- `jax>=0.11.1`
- `ml-dtypes>=0.5.0`

## Development

Use Python 3.12 and [uv](https://docs.astral.sh/uv/):

```sh
uv sync --locked
uv run --locked pytest
uv run --locked coverage run -m pytest && uv run --locked coverage report
XLA_FLAGS=--xla_cpu_enable_fast_math=false uv run --locked pytest tests/test_formats_conformance.py tests/test_numerics_and_ste.py
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked ty check .
uv run --locked mdformat --check --wrap 120 ./*.md src
```
