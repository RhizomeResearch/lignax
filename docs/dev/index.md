# Development and Architecture

## Environment Setup

Lignax targets Python `>=3.12` and uses [uv](https://docs.astral.sh/uv/) for dependency management:

```sh
uv sync --locked --extra milp
uv run pre-commit install
```

## Checks and Tests

Run the full suite of linters, type checks, formatting checks, dependency-isolation assertions, and tests:

```sh
# Lint, format, and type-check
uv run --locked ruff check src tests examples
uv run --locked ruff format --check src tests examples
uv run --locked mdformat --check --wrap 120 ./*.md docs src tests examples
uv run --locked ty check src

# Verify pure-JAX base import boundary (zero framework, export-runtime, scipy, or eager Design 02/03 imports)
uv run --locked --no-dev python -c "import sys, lignax; banned = {'equinox', 'flax', 'optax', 'onnx', 'onnxruntime', 'tensorrt', 'scipy', 'lignax.calibrate', 'lignax.ptq', 'lignax.allocate', 'lignax.compute'}; assert not (banned & set(sys.modules))"

# Combined branch coverage across base, optional [milp], and 4-CPU-device IEEE-754 / GSPMD sharding runs (fail_under = 90%)
rm -f .coverage .coverage.*
uv run --locked coverage run --parallel-mode -m pytest
uv run --locked --extra milp coverage run --parallel-mode -m pytest
XLA_FLAGS="--xla_cpu_enable_fast_math=false --xla_force_host_platform_device_count=4" \
  uv run --locked --extra milp coverage run --parallel-mode -m pytest \
    tests/test_formats_conformance.py tests/test_numerics_and_ste.py tests/test_hygiene.py \
    tests/test_calibrate.py tests/test_ptq.py tests/test_allocate.py tests/test_compute.py
uv run --locked coverage combine
uv run --locked coverage report
```

The [guide checks](../../tests/test_docs_snippets.py) run the README and each public guide in a fresh directory. Python
blocks on the same page share variables and run in order. The link checks include design specs and engineering guides.
When moving a page, update inbound links and record the old public path in [the redirect map](../redirects.json).

Keep the examples offline. The compute guide needs a four-device mesh. To check all examples on CPU, run

```sh
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 \
  uv run --locked python -m pytest -q tests/test_docs_snippets.py
```

## Architecture and Stability Tiers

Lignax is structured into a strict 15-tier acyclic runtime import DAG
(`Layer 1 <- export_ops <- Layer 2 <- Layer 3 <- {calibrate <- ptq <- allocate} | {compute/ (7 sub-tiers)} <- __init__`,
enforced by an AST import-DAG test in `tests/test_export_ops.py`) and two stability tiers:

- **Layer 1 — Numerics, Formats, and `Encoding` (`Normative`):** Element `Format` protocol and bijective registry
  (`IntFormat`, `FloatFormat`), pure serializable `Encoding` separated from runtime `QSpec`, negative-from-right
  reduced-axis granularities (`Tensor`, `Channel`, `Block`, `Block2D`), scale dtypes (`float32`, `float8_e8m0fnu`,
  `float8_e4m3fn`, two-level `Encoding.scales`), `AbsMax(e8m0_rounding="floor" | "ceil")`, float32 `round_to` /
  `scales_from_range` / `fake_quant` / `quantize` / `dequantize`, internal Tier-1 Threefry-2x32-12 stochastic bit
  generation, and integer-ALU IEEE-754 bit-manipulation emulation for FP8/FP4.
- **Layer 2 — Storage and QAT PyTree Nodes (`Normative`):** Frozen `@dataclass(frozen=True, eq=False)` PyTree nodes
  (`QArray`, `FakeQuantized`, `DynamicQuantizer`, `StaticQuantizer`, `LearnedQuantizer`) registered with `GetAttrKey`,
  live native `ml_dtypes` storage with explicit checkpoint `pack()`/`unpack()`, pure-NumPy host packing and code
  validation (`pack_values_host`, `unpack_values_host`, `validate_codes_host`, `validate_packed_values_host`), indexed
  `gather` before decoding, pure-JAX 1-byte `ml_dtypes` `deserialise_filter_spec`, `compute_dtype` preservation, and
  Whole-Node Integrity guards.
- **Layer 3 — Plans, Lifecycle, Roles, Telemetry, Lazy PTQ/Allocation, and Low-Precision Compute (`Normative`):**
  Declarative `QuantPlan` rules (with $O(1)$ exact-path `Or` indexing and `escape_glob_path`) compiled into
  schema-versioned `PlanManifest` JSON (`compile_plan`, `extract_manifest`), single-pass `explain`, lifecycle transforms
  (`prepare`, scoped `resolve` with `prefix=`, `convert`, `strip`, `with_compute_dtype`), pure-Python `Encoding.layout`
  templates (`converted_template`, `prepared_template`, `storage_bits`), semantic `leaf_roles`/`roles` and
  `partition`/`combine` masks (with `_lignax_frozen_stat_node` isolation), ULP-safe `clip_latent`, JIT-safe
  `quantizer_health(..., include_qarray=...)` / `quantized_codes` / `grid_flip_fraction` / `quantization_snr` /
  `tree_nbytes`, PEP 562 lazy submodules `lignax.calibrate`, `lignax.ptq` (`Normative` except `Provisional` `magr`),
  `lignax.allocate`, and PEP 562 lazy subpackage `lignax.compute` (`Normative` core surface and presets
  `fp8_tensorwise`, `fp8_rowwise`, `mxfp8`, `nvfp4`).
- **Layer 4 — Export Seam and Additive Extensions (`Provisional`):** Flat unpacked `lignax.export_ops` lowering
  boundaries (`dequantize_linear`, `quantize_dequantize_linear`, `lowering_context`), `CodebookFormat` (`nf4`), odd
  integer bit widths (`int3`, `int5`–`int7`), `ptq.magr`, and research FP4 compute recipes (`FourOverSixQuantizer`,
  `MsEdenQuantizer`, `compute.presets.{mxfp4, nvfp4_four_over_six, nvfp4_quartet_ii}`).

## Further Reading

- [Design Specifications](../designs/SITEMAP.md) — Authoritative architectural specifications, including
  [Design 01: Lignax Core Spine](../designs/01-core-spine.md),
  [Design 02: Calibration, PTQ, and Mixed-Precision Allocation](../designs/02-calibration-and-ptq.md), and
  [Design 03: Low-Precision Compute](../designs/03-low-precision-compute.md).
- [`src/lignax/EGM.md`](../../src/lignax/EGM.md) and [`src/lignax/compute/EGM.md`](../../src/lignax/compute/EGM.md) —
  Internal module import DAG, PyTree invariants, export lowering rules, `lignax.compute` primitive/coalescing
  invariants, and JAX/XLA pitfalls.
