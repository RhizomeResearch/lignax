# Development and Architecture

## Environment Setup

Lignax targets Python `>=3.12` and uses [uv](https://docs.astral.sh/uv/) for dependency management:

```sh
uv sync --locked
uv run pre-commit install
```

## Checks and Tests

Run the full suite of linters, type checks, formatting checks, dependency-isolation assertions, and tests:

```sh
# Lint, format, and type-check
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked mdformat --check --wrap 120 ./*.md docs src tests
uv run --locked ty check src

# Verify pure-JAX runtime boundary (no framework or export-runtime imports)
uv run --locked --no-dev python -c "import sys, lignax; banned = {'equinox', 'flax', 'optax', 'onnx', 'onnxruntime', 'tensorrt'}; assert not (banned & set(sys.modules))"

# Test suite with branch coverage (fail_under = 90%)
uv run --locked coverage run -m pytest && uv run --locked coverage report

# Strict IEEE-754 conformance tests without XLA fast-math
XLA_FLAGS=--xla_cpu_enable_fast_math=false uv run --locked pytest tests/test_formats_conformance.py tests/test_numerics_and_ste.py
```

## Architecture and Stability Tiers

Lignax is structured into four acyclic layers with strict import order `Layer 1 <- export_ops <- Layer 2 <- Layer 3`
(enforced by an AST import-DAG test in `tests/test_export_ops.py`) and two stability tiers:

- **Layer 1 — Numerics, Formats, and `Encoding` (`Normative`):** Element `Format` protocol and bijective registry
  (`IntFormat`, `FloatFormat`), pure serializable `Encoding` separated from runtime `QSpec`, negative-from-right
  reduced-axis granularities (`Tensor`, `Channel`, `Block`), float32 `round_to` / `fake_quant` / `quantize` /
  `dequantize`, and integer-ALU IEEE-754 bit-manipulation emulation for FP8/FP4.
- **Layer 2 — Storage and QAT PyTree Nodes (`Normative`):** Frozen `@dataclass(frozen=True, eq=False)` PyTree nodes
  (`QArray`, `FakeQuantized`, `DynamicQuantizer`, `StaticQuantizer`, `LearnedQuantizer`) registered with `GetAttrKey`,
  live native `ml_dtypes` storage with explicit checkpoint `pack()`/`unpack()`, pure-NumPy host packing and code
  validation (`pack_values_host`, `unpack_values_host`, `validate_codes_host`), pure-JAX 1-byte `ml_dtypes`
  `deserialise_filter_spec`, `compute_dtype` preservation, and Whole-Node Integrity guards.
- **Layer 3 — Plans, Lifecycle, Roles, and Telemetry (`Normative`):** Declarative `QuantPlan` rules (with $O(1)$
  exact-path `Or` indexing) compiled into schema-versioned `PlanManifest` JSON (`compile_plan`, `extract_manifest`),
  single-pass `explain`, lifecycle transforms (`prepare`, scoped `resolve` with `prefix=`, `convert`, `strip`,
  `with_compute_dtype`), pure-Python `Encoding.layout` templates (`converted_template`, `prepared_template`,
  `storage_bits`), semantic `leaf_roles`/`roles` and partition-safe `trainable_mask`/`decay_mask`, ULP-safe
  `clip_latent`, and JIT-safe `quantizer_health`/`quantization_snr` plus `tree_nbytes`.
- **Layer 4 — Export Seam and Additive Extensions (`Provisional`):** Flat unpacked `lignax.export_ops` lowering
  boundaries (`dequantize_linear`, `quantize_dequantize_linear`, `lowering_context`) and provisional extensions for
  `Block2D`, FP8 scale dtypes (`float8_e8m0fnu`, `float8_e4m3fn`), MXFP4/MXFP8/NVFP4 scaling, `CodebookFormat` (`nf4`),
  and odd integer bit widths (`int3`, `int5`–`int7`).

## Further Reading

- [Design Specifications](./designs/SITEMAP.md) — Authoritative architectural specifications, including
  [Design 01: Lignax Core Spine](./designs/01-core-spine.md).
- [`src/lignax/EGM.md`](../src/lignax/EGM.md) — Internal module import DAG, PyTree invariants, export lowering rules,
  and JAX/XLA pitfalls.
