# Design 01: Lignax Core Spine

- **Author:** clementpoiret
- **Status:** Implemented (source version `0.3.0`)
- **Date:** 2026-12-14

______________________________________________________________________

## Overview

Lignax provides the JAX quantization operations shared by Meristax, Auxinax and standalone models. It requires
`jax>=0.11.2` and `ml-dtypes>=0.5.0` and imports none of Equinox, Flax, Optax, ONNX, ONNX Runtime or TensorRT. Meristax
owns layer topology, activation sites, model checkpoints and target-specific export profiles. Auxinax owns optimizers,
mixed-precision training steps and optimizer-state storage. The
[consumer contracts](#consumer-integration-contracts-boundaries-only) identify the integration points.

Start with [the QAT walkthrough](../tutorials/train-an-int4-projection.md) or
[storage and export](../how-to/storage-and-export.md). [Design 02](02-calibration-and-ptq.md) covers offline range
estimation, PTQ and allocation. [Design 03](03-low-precision-compute.md) covers matrix products and gradients.

The four layers separate format and storage decisions from runtime policy and export tracing. The
[engineering guide](../../src/lignax/EGM.md) gives the runtime import order.

1. **Numerics and formats.** `Format` defines the element grid. `Encoding` specifies how to store a tensor. `QSpec` adds
   range estimation, rounding and a gradient estimator. The core exposes `round_to`, `fake_quant`, `quantize_raw` and
   `dequantize`.
1. **Storage and QAT nodes.** `QArray`, `FakeQuantized` and the three quantizer variants are immutable PyTree nodes.
   Their dynamic children carry arrays. Static metadata describes the storage contract and compute dtype. Packing, row
   lookup and host validation operate on this representation.
1. **Plans, lifecycle and telemetry.** `QuantPlan` selectors compile into a schema-versioned `PlanManifest`. The same
   paths drive preparation, stochastic resolution, conversion, checkpoint templates, masks, projection, health reports
   and byte accounting.
1. **Export and format extensions.** `export_ops` sits between layers 1 and 2. Q/DQ lowering, codebooks and the integer
   width extensions remain provisional. The MX and two-level scaling schema is normative alongside the core of layers
   1–3.

## The Problem

Meristax and Auxinax need the same element grids, scaling layouts, rounding modes and rules for training quantizer
parameters. Duplicating these rules makes drift between training, conversion and inference hard to detect. Their
different model and optimizer abstractions impose specific constraints.

- **Dependencies.** [Qwix's QArray](https://github.com/google/qwix/blob/main/qwix/_src/core/qarray.py#L17-L52) uses
  `flax.struct.dataclass`. A shared implementation for standalone JAX and Equinox must be usable without Flax.
- **Checkpoint interpretation.** Seven one-byte dtypes share the NumPy `V1` descriptor and E5M2 uses `f1`. A reader
  needs the expected dtype and a validated manifest to distinguish them.
- **Training state.** A generic inexact-array filter can select FP8 codes and frozen scale buffers for optimizer
  updates. Stopping gradients alone still permits AdamW decay. Multi-axis scales can also pass a rank-based decay
  filter. Explicit roles distinguish latents, learned grid parameters and frozen data.
- **PyTree metadata.** Optimizer fingerprints and array checkpointers rely on predictable dataclass fields, stable
  primitive values and key paths. Closures and nonfinite metadata can break this contract.
- **Scans and sharding.** Leading dimensions can appear or disappear under `vmap` and `lax.scan`. Reducing a layer
  dimension may unintentionally share scales. Resolving all weights before a scan can keep the decoded model in memory,
  and repeated relative paths can reuse stochastic keys.
- **Compiler and export behavior.** XLA can elide narrowing followed by widening. The training oracle uses bit
  operations that arithmetic ONNX profiles may lack. A cached JIT trace can also bypass a new lowering context. Test
  numerical behavior and the traced graph independently.

## Goals

- **Pure JAX dependency boundary:** Enforce the `jax>=0.11.2` and `ml-dtypes>=0.5.0` runtime boundary with zero
  third-party framework or export-runtime imports.
- **Numerical conformance.** For finite inputs on full-range integer grids, match the reference FP32 ONNX
  [QuantizeLinear](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html) and
  [DequantizeLinear](https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html) with nearest-even rounding under
  `--xla_cpu_enable_fast_math=false`. Test `fake_quant(x, spec) == quantize(x, spec).dequantize(x.dtype)` across eager
  and `jax.jit` execution. Preserve the integer-ALU FP8/FP4 oracle for training. Check FP8 ties separately because the
  rounded reciprocal in the forward pass can differ from ONNX division (§4.1).
- **Strict separation of storage schema from training policy:** Separate pure, immutable, hashable, JSON-serializable
  `Encoding` from runtime `QSpec`, storing calibrated or fixed scales strictly as PyTree array leaves rather than in
  `QSpec` JSON or PyTree `aux_data`.
- **Consumer-safe descriptors, PyTree nodes, and checkpoint persistence:**
  - Make every static descriptor (`Format`, `ScaleLevel`, `Encoding`, `QSpec`, granularities, estimators) a frozen,
    hashable `@dataclass` (`eq=True`) holding plain primitives only (zero `Enum` subclasses, closures, or `inf`/`nan`).
  - Make every Layer 2 PyTree node (`QArray`, `FakeQuantized`, `DynamicQuantizer`, `StaticQuantizer`,
    `LearnedQuantizer`) a frozen `@dataclass(frozen=True, eq=False)` registered via `GetAttrKey`, with plain-primitive
    `aux_data`, zero-validation `tree_unflatten`, no `__jax_array__`, and Whole-Node Integrity guards on numerical and
    lifecycle operations.
  - Keep live `QArray.values` in native `ml_dtypes` with static `compute_dtype` and `stop_gradient` inside `dequantize`;
    provide explicit checkpoint `pack()`/`unpack()` (leading-axis invariant via `pad_last`) and a pure-JAX
    `deserialise_filter_spec` handling all eight 1-byte `ml_dtypes`.
- **Safe QAT optimization, axis invariance, and deterministic randomness:**
  - Model quantizers as non-nullable variants (`DynamicQuantizer`, `StaticQuantizer`, `LearnedQuantizer`) with
    encapsulated normalized linear scale $s = s_0 \cdot u$ using an inward-passing Straight-Through Estimator (STE),
    `FakeQuantized.compute_dtype` supporting FP32 master weights with BF16 compute, and dtype-ULP-floored `clip_latent`
    built on pure `representable_range`.
  - Use negative-from-right reduced axes with `keepdims=True` scales so `vmap` and stacked `lax.scan` layers keep
    per-layer scales independent; raise `ValueError` on non-divisible block shapes and report all errors in one
    `explain()` pass.
  - Derive per-node stochastic rounding keys deterministically across processes via 64-bit `blake2b` path hashing
    combined with explicit `layer_index` and `partition_axes` keyword arguments on `resolve` and `convert`.
- **Auditable plans, zero-allocation templates, roles, and JIT-safe telemetry:**
  - Provide `QuantPlan` compiling via `compile_plan` into `"schema_version": 1` JSON `PlanManifest` (with mandatory
    per-entry `logical_shape` and `compute_dtype`, a `"sha256:..."` fingerprint over `(schema_version, entries)`
    excluding `lignax_version`, and `extract_manifest` for post-training quantized models).
  - Derive `converted_template`, `storage_bits`, and `explain` from a single pure-Python `encoding.layout` calculator
    (`storage_bits(enc, shape, packed=True) == q_leaf.nbytes * 8` for each `QArray` leaf in
    `converted_template(..., packed=True)`, zero device bytes allocated, conformance-tested against
    `jax.eval_shape(quantize)`), reserving memoized `jax.eval_shape` for `prepared_template`.
  - Expose plain-string `leaf_roles`/`roles`, partition-safe `trainable_mask`/`decay_mask`,
    `verify_plan_compatibility(..., *, checkpoint_manifest=None)` raising `PlanCompatibilityError`, and JIT-safe
    `quantizer_health` metrics without host synchronization.
- **Downstream and export readiness:** Expose external `(scale, zero_point, global_scale)` entry points, `apply_plan`,
  and structured `Format` capability metadata for sibling specifications [Design 02](./02-calibration-and-ptq.md) and
  [Design 03](./03-low-precision-compute.md) (indexed in [SITEMAP.md](./SITEMAP.md)); expose provisional flat unpacked
  `lignax.export_ops` with module-attribute lookup and `ContextVar` trace hooks; specify Layer 4 contracts on
  `Encoding.scales` and `Format`.

## Non-Goals

- **Sibling specs (indexed in [SITEMAP.md](./SITEMAP.md)):**
  - **[Design 02](./02-calibration-and-ptq.md) (Calibration, PTQ, and Mixed-Precision Search):** Mergeable range
    calibrators (min-max, histogram), offline `mse`/`percentile` finalization, GPTQ, soft rounding and asymmetric
    targets, sensitivity score tables and discrete allocation solvers.
  - **[Design 03](./03-low-precision-compute.md) (Low-Precision Compute):** Split forward/backward compute `Policy`,
    native `dot_general`/`linear`/`einsum` kernels (`xla_fp8`, `jax.nn.scaled_matmul`), random Hadamard transforms,
    `vmap` batch coalescing, and hardware `capabilities()` / `explain_policy()`.
- **Outside this contract:**
  - **Grid-bound parameter updates.** Optimizer policies for parameter rounding belong in Auxinax. `round_to` and
    `numerics.representable_range` expose the underlying grid operations.
  - **ONNX Opset 21 masked partial edge blocks:** Relaxing strict `Block`/`Block2D` divisibility via static trace-time
    validity masks is deferred as an additive future enhancement (see `## Future Improvements`).
- **Permanently out of Lignax:**
  - Neural network layer classes, activation site plans (`acts=`), and activation capture hooks (owned by Meristax).
  - Running-statistics or EMA observer leaves (`Stat`, `observe`, `reap`, `reduce`, `apply_observations`).
  - Inference engine profiles (`targets=`), `export_onnx`, `verify_onnx`, and ONNX/ONNX Runtime/TensorRT dependencies
    (owned by Meristax; Q/DQ plugins live in `jax2onnx`).
  - PEFT/QLoRA adapter wrappers, cross-layer PTQ (equalization, SmoothQuant, AWQ folding, Conv-BN folding), and KV-cache
    sites (owned by Meristax).
  - `Split` and `Companded` optimizer-state storage codecs (owned by Auxinax).
  - Rule string DSL syntax (`"int4/channel"`), hidden `backend="auto"` dispatch, global registries for range
    estimators/gradient estimators/PTQ algorithms, multi-stage `ptq.quantize(algorithms=[...])` pipelines, mixed
    precision inside one tensor, learned bit widths, LiteRT/On-Device Machine Learning (ODML) export, and Qwix
    checkpoint converters.

## Critical User Journeys (CUJs)

### CUJ 1: Learned-Scale Weight QAT on an Equinox Vision Transformer (Meristax + Auxinax)

- **Given** a float32 Equinox Vision Transformer, use `QuantPlan` rules for `int4_narrow` per-channel learned
  quantization of MLP and attention projection weights. Exclude patch embeddings, norms, biases and the head. Set a
  dedicated learning rate and zero weight decay for `quant.scale`.
- **When** `explain(model, plan)` shows the intended coverage and byte budget, call
  `prepared = prepare(model, plan, compute_dtype="bfloat16")`. Split trainable parameters from frozen values with
  `partition` or the framework's matching role masks. Resolve inside the jitted loss, project after updates with
  `project_params_fn=lignax.clip_latent` and `project_params_takes_frozen=True` and monitor
  `quantizer_health(trainable, frozen)`. Combine the two trees before calling `convert`.
- **Then** unused strict rules and incompatible block shapes are visible before training. Check that the optimizer
  receives FP32 master weights and learned factors and leaves the base scales unchanged. Compare gradients at clipped
  values with [the closed-form derivatives](#13-grid-arithmetic-rounding-and-gradients). `convert` freezes the effective
  scales and preserves `compute_dtype="bfloat16"`. Before any updates, `strip(prepared)` recovers the original FP32
  values.

### CUJ 2: Deterministic Quantized Checkpoint Save and Shape-Only Reload

- **Given:** A converted model containing `int4` and `float8_e4m3fn` (or `float8_e5m2`) `QArray` leaves with
  `compute_dtype="bfloat16"`, and its `PlanManifest` (`"schema_version": 1`, `"sha256:..."` fingerprint,
  `logical_shape`, and `compute_dtype`, produced by `compile_plan` or `extract_manifest`).
- **When:** Meristax persists `safetensors` checkpoints with `config.json["quantization"]` (recording the `PlanManifest`
  JSON and `manifest.fingerprint()`), streaming sub-byte packing/unpacking and code validation on host via the NumPy
  codecs and validators in `lignax.packing` into an abstract model template; standalone Equinox callers using
  `eqx.tree_serialise_leaves` similarly call `pack_tree` on sub-byte `QArray`s before saving, and reload into a
  default-float32 abstract model (`jax.eval_shape` / `ShapeDtypeStruct`) by running
  `verify_plan_compatibility(abstract_model, expected_manifest, checkpoint_manifest=checkpoint_manifest)`, building
  `converted_template(abstract_model, expected_manifest, packed=True)`, deserializing via
  `lignax.deserialise_filter_spec`, and calling `unpack_tree`.
- **Then:**
  - Full 4-bit lanes use two codes per byte and 2-bit lanes use four. Count row padding and scales separately. One-byte
    FP8 `QArray` leaves (`<V1` for `float8_e4m3fn` and `<f1` for `float8_e5m2`) deserialize without `RuntimeError` or
    `ValueError`.
  - Template construction allocates zero device bytes, `storage_bits(..., packed=True)` matches
    `encoding.layout(..., packed=True).nbytes * 8`, `converted_template` preserves `compute_dtype="bfloat16"` from the
    manifest, incompatible model/manifest schemas raise `PlanCompatibilityError`, manifest fingerprint verification
    catches `<V1` format swaps (`float8_e4m3fn` vs. `float8_e8m0fnu`, `int4` vs. `uint4`) before loading, and
    `resolve(loaded_q_model)` matches pre-save outputs bit-for-bit in `bfloat16`.

### CUJ 3: Standalone Equinox/Optax QLoRA Fine-Tuning Over Frozen `QArray` Weights

- **Given:** A converted model with frozen `int4` or `float8_e4m3fn` `QArray` base weights wrapped with trainable BF16
  LoRA adapters, trained directly with Equinox and Optax without Meristax's fine-tuning framework.
- **When:** The user partitions parameters via `params, static = eqx.partition(model, lignax.trainable_mask(model))`,
  constructs `optax.adamw(..., mask=lignax.decay_mask(params))` (or `mask=lignax.decay_mask`), recombines the two trees
  in the loss and calls `resolve(block)` inside each `jax.checkpoint`-rematerialized block.
- **Then** only the trainable tree receives optimizer slots. Frozen `QArray` weights decode deterministically without a
  key. `stop_gradient` in the decoder blocks gradients through stored arrays. The parameter partition keeps the
  optimizer from allocating moments or applying decay to them. `decay_mask(params)` selects 2D and higher-rank LoRA
  weights and skips scalar and vector biases and norm gains. The
  [memory control](../../tests/test_plans_and_lifecycle.py) compares temporary bytes for scoped and whole-model decode
  under `value_and_grad`.

### CUJ 4: Stacked `lax.scan` Layers and Sharded Stochastic Rounding

- **Given:** A model whose $L$ transformer blocks are stacked along leading axis `0` (weight shape `(L, out, in)`) and
  sharded across FSDP/tensor-parallel devices via `shard_map`, using negative-from-right reduced-axis quantization
  (`reduce_axes=(-1,)`) and stochastic rounding.
- **When** the user runs `prepare` on the stacked model and calls
  `resolve(layer, key=step_key, layer_index=idx, partition_axes=...)` inside `lax.scan`, passing only the sharded axis
  names (or a per-leaf `(path, leaf) -> tuple[str, ...]` selector when FSDP-sharded and TP-replicated leaves coexist).
- **Then:**
  - Scales remain independent per layer and output channel (`scale.shape == (L, out, 1)` when stacked, `(out, 1)` inside
    the scan). Path, layer and sharding folds give distinct noise to stochastic quantizers and identical noise to
    replicas.
  - After conversion check that `pack()` and `unpack()` preserve leading axes and per-row padding. A CUDA `lax.scan`
    over pre-stacked native sub-byte leaves needs whole bytes per slice. See the
    [CUDA constraints](../../src/lignax/compute/EGM.md#distributed-sharding-prng-splitting--xlacuda-pitfalls).

### CUJ 5: ONNX Export via `jax2onnx` (Plain Arithmetic and Q/DQ Lowering)

- **Given** a converted model with unpacked weights and static or dynamic activation quantizers.
- **When** exporting through Meristax, choose `profile="plain_onnx"` for arithmetic inference. For Q/DQ, calibrate
  activations to static ranges, verify the encoding and opset in §4.1, and use a converter with both Lignax plugins. For
  direct `jax2onnx` integration, wrap the whole conversion in the matching
  [lowering context](../how-to/storage-and-export.md#choose-how-to-trace-the-model).
- **Then** run structural checks and execute representative batches on the intended provider.
  - Plain inference should preserve activation grids and match the JAX forward pass. Check multiple ranges for dynamic
    activations. Weight storage is the exporter's decision. A plain file can be larger than the checkpoint.
  - Q/DQ should emit a `DequantizeLinear` for each used weight and a `QuantizeLinear` / `DequantizeLinear` pair for each
    used static activation. Lift nonempty `QArray.values` with `StateInput(..., overridable=False)` so the converter
    sees traced codes. Check kernel execution independently of graph structure.
  - Exercise symbolic batch sizes, a loop body and shared codes with independent scales. Compare unoptimized execution
    against JAX first, then compare optimized execution against the unoptimized graph.

## Technical Plan (Architecture)

### System Layering and Boundaries

Higher layers may import lower layers. The export module sits between layers 1 and 2, so the numerical reference and
offline solvers never have to trace an export context. The
[engineering guide](../../src/lignax/EGM.md#runtime-import-dag-and-stability-tiers) lists the full import order. The
[package initializer](../../src/lignax/__init__.py) exposes the [public API](../reference/api/index.md) and keeps
`calibrate`, `ptq`, `allocate` and `compute` lazy.

```text
Meristax · Auxinax · standalone JAX · external converters
                   ↓
plans, roles, lifecycle and telemetry
                   ↓
storage and QAT nodes → export lowering
                   ↓          ↓
numerics, rounding, formats, encoding and errors
```

| Contract                             | Implementation                                                                                                                                        | Conformance checks                                                                              |
| ------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| Element grids                        | [formats](../../src/lignax/formats.py), [rounding](../../src/lignax/rounding.py)                                                                      | [Registry, codebook levels, FP4 and FP8 codes](../../tests/test_formats_conformance.py)         |
| Parameters, rounding and derivatives | [spec](../../src/lignax/spec.py), [presets](../../src/lignax/presets.py), [numerics](../../src/lignax/numerics.py)                                    | [Independent grid and gradient references](../../tests/test_numerics_and_ste.py)                |
| Q/DQ tracing                         | [export operations](../../src/lignax/export_ops.py)                                                                                                   | [Lowering, batch rules and import boundaries](../../tests/test_export_ops.py)                   |
| Storage and lookup                   | [packing](../../src/lignax/packing.py), [QArray](../../src/lignax/qarray.py)                                                                          | [Golden bytes, sharding, indexing and deserialization](../../tests/test_qarray_and_packing.py)  |
| Quantizer state                      | [quantizers](../../src/lignax/quantizer.py)                                                                                                           | [Constructor and call contracts](../../tests/test_quantizer.py)                                 |
| Selection and conversion             | [paths](../../src/lignax/paths.py), [plans](../../src/lignax/plan.py), [lifecycle](../../src/lignax/lifecycle.py), [roles](../../src/lignax/roles.py) | [Manifests, templates, PRNG folding, masks and memory](../../tests/test_plans_and_lifecycle.py) |
| Projection and diagnostics           | [hygiene](../../src/lignax/hygiene.py), [errors](../../src/lignax/errors.py)                                                                          | [Projection, health, changes of code, SQNR and integrity](../../tests/test_hygiene.py)          |

The [shared test fixtures](../../tests/conftest.py) include PyTrees, arithmetic references and native byte builders. Use
those fixtures across layers. Any new extension must exercise the relevant numerical reference and its intended
execution path.

______________________________________________________________________

### Layer 1: Numerics, Formats, `Encoding`, and `QSpec`

Status: **Normative** — public descriptors, format semantics, and float32 arithmetic contracts in Layer 1 freeze with
Design 01.

#### 1.1 `Format` Protocol and Bijective Registry

A `Format` describes strictly a scalar element grid: what finite values exist, its storage dtype, whether it supports an
additive zero point, its outermost grid interval, and element-level encode/decode/quantization rules. Every `Format`
implementation is a frozen `@dataclass` (`eq=True`, immutable, value-hashable, no JAX arrays, no `Enum`s) so it is valid
as PyTree `aux_data` and JSON-serializable.

Required `Format` interface:

```python
class Format(Protocol):
    name: str                    # canonical name or parameterized id
    bits: int                    # nominal bits per element
    native_dtype: str            # canonical numpy/ml_dtypes name (e.g. "int4", "float8_e4m3fn")
    is_floating: bool            # True for FloatFormat; False for IntFormat/CodebookFormat
    supports_zero_point: bool    # True for IntFormat (except "int2_narrow"/"ternary"); False for FloatFormat/CodebookFormat
    qmin: float                  # minimum representable element value in grid space
    qmax: float                  # maximum representable element value in grid space
    outer_step_width: float      # outermost bin width: 1.0 for IntFormat; qmax - prev_grid_point for FloatFormat/Codebook

    def quantize_elements(
        self,
        x_scaled: Array,         # float32 array in unshifted grid space (x_f32 / scale; never pre-shifted by zero_point)
        rounding: str,           # "nearest" | "stochastic" | "floor"
        key: Array | None,
    ) -> Array: ...              # float32 values snapped to the grid (exact emulation)

    def encode(self, q_float32: Array) -> Array: ...   # pre-clamped cast/encode to native_dtype
    def decode(self, codes: Array) -> Array: ...       # exact cast/decode to float32
    def to_descriptor(self) -> dict[str, Any]: ...     # JSON-serializable bijective descriptor
```

- **`quantize_elements` zero-point boundary:** `Format.quantize_elements` operates strictly on unshifted
  `x_scaled = x_f32 / scale` with no `zero_point` parameter (keeping `Format` independent of `ScaleLevel` affine
  offsets). Affine `+ zero_point` ordering lives exclusively in Layer 1 [`numerics.py`](../../src/lignax/numerics.py)
  (Section 1.3), which restricts non-`None` zero points to `format.supports_zero_point == True` integer grids and always
  rounds `x_f32 / scale` **before** adding `zero_point`.
- **`encode` overflow and non-finite handling:** Before casting to `ml_dtypes`, `FloatFormat.encode` clamps all
  non-`NaN` values (`±Inf` included, via `_hard_clip`) to `[-qmax, qmax]` when `not has_inf` (so `float8_e4m3fn` never
  converts overflows `> 448.0` or `±Inf` into `NaN`), clamps finite overflows `> qmax` to `±qmax` while preserving
  `±Inf` when `has_inf` (`float8_e5m2` saturates finite overflows to `±57344.0`), and sanitizes `NaN -> +0.0` when
  `not has_nan` (`fp4_e2m1fn`). Strict comparisons preserve the input derivative at both endpoints.

**Built-in formats (Layer 1 normative):**

| Built-in Name                               | Class & Parameters                                                          | `[qmin, qmax]`                        | `outer_step_width` | `native_dtype`        | `supports_zero_point` | Notes                                                             |
| ------------------------------------------- | --------------------------------------------------------------------------- | ------------------------------------- | ------------------ | --------------------- | --------------------- | ----------------------------------------------------------------- |
| `"int2"`                                    | `IntFormat(2, signed=True, narrow=False)`                                   | `[-2, 1]`                             | `1.0`              | `"int2"`              | `True`                | Full two's complement                                             |
| `"ternary"` / `"int2_narrow"`               | `IntFormat(2, signed=True, narrow=True)`                                    | `[-1, 1]`                             | `1.0`              | `"int2"`              | `False`               | Symmetric ternary `{-1, 0, 1}`                                    |
| `"int4"`                                    | `IntFormat(4, signed=True, narrow=False)`                                   | `[-8, 7]`                             | `1.0`              | `"int4"`              | `True`                | Full two's complement                                             |
| `"int4_narrow"`                             | `IntFormat(4, signed=True, narrow=True)`                                    | `[-7, 7]`                             | `1.0`              | `"int4"`              | `True`                | Balanced symmetric QAT weight range                               |
| `"int8"`                                    | `IntFormat(8, signed=True, narrow=False)`                                   | `[-128, 127]`                         | `1.0`              | `"int8"`              | `True`                | Bare ONNX `QuantizeLinear` range                                  |
| `"int8_narrow"`                             | `IntFormat(8, signed=True, narrow=True)`                                    | `[-127, 127]`                         | `1.0`              | `"int8"`              | `True`                | TensorRT/QAT symmetric weight range                               |
| `"int16"` / `"int16_narrow"`                | `IntFormat(16, signed=True, narrow=...)`                                    | `[-32768, 32767]` / `[-32767, 32767]` | `1.0`              | `"int16"`             | `True`                | 16-bit integer                                                    |
| `"uint2"`, `"uint4"`, `"uint8"`, `"uint16"` | `IntFormat(b, signed=False, narrow=False)`                                  | `[0, 2^b - 1]`                        | `1.0`              | `"uint2"`..`"uint16"` | `True`                | `narrow=True` raises `ValueError`                                 |
| `"fp8_e4m3fn"`                              | `FloatFormat("fp8_e4m3fn", e=4, m=3, bias=7, has_inf=False, has_nan=True)`  | `[-448.0, 448.0]`                     | `32.0`             | `"float8_e4m3fn"`     | `False`               | OCP E4M3FN; NaN at `0x7F`/`0xFF`; no Inf                          |
| `"fp8_e5m2"`                                | `FloatFormat("fp8_e5m2", e=5, m=2, bias=15, has_inf=True, has_nan=True)`    | `[-57344.0, 57344.0]`                 | `8192.0`           | `"float8_e5m2"`       | `False`               | IEEE/OCP E5M2; finite overflow saturates to `±57344.0`            |
| `"fp4_e2m1fn"`                              | `FloatFormat("fp4_e2m1fn", e=2, m=1, bias=1, has_inf=False, has_nan=False)` | `[-6.0, 6.0]`                         | `2.0`              | `"float4_e2m1fn"`     | `False`               | OCP MX E2M1FN: `{±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`; no Inf/NaN |

- **Explicit `narrow` ownership and built-in `FloatFormat` scope:** `IntFormat(bits, signed, narrow)` always defines one
  fixed `[qmin, qmax]` interval regardless of `ScaleLevel.symmetric`. Presets in
  [`presets.py`](../../src/lignax/presets.py) pick narrow formats for symmetric weights (`presets.w4_per_channel` uses
  `"int4_narrow"` with `learned()`; `presets.w8_per_channel` uses `"int8_narrow"` with `absmax`) and full formats for
  fusion-safe ONNX activations (`presets.a8_per_tensor`, `presets.a8_dynamic_per_token`, `presets.a8_static_per_tensor`,
  and `presets.a8_learned_per_tensor` all use full-range `"int8"`). `FloatFormat` validates
  `(name, e, m, bias, has_inf, has_nan)` against the three built-in `ml_dtypes`-backed mini-float formats
  (`"fp8_e4m3fn"`, `"fp8_e5m2"`, `"fp4_e2m1fn"`) and serializes via `{"kind": "float", "name": self.name}`; custom
  floating grids implement the `Format` protocol directly and register via `formats.register(...)`.
- **Fused integer reads.** CUDA programs can decode an isolated signed INT4 tensor correctly but lose the upper nibble
  of each byte in a fused reduction. Two consecutive matrix-vector products exposed this on the RTX 4080 with JAX 0.11.2
  and 0.12.1, the H100 with 0.11.2 and the B200 with 0.12.1. Treat the native signed container (also used for INT3) as
  unsigned lanes, widen to INT8, then apply `(lane ^ 8) - 8` inside the fusion. Apply this to saved operands and affine
  zero points too. In particular, a direct cast to INT8 before the dot reproduced the failure on two seven-wide
  projections. Check the final loss on both paths. The wire encoding stays unchanged. Widen native INT2 and UINT2 to one
  byte **before** an optimization barrier. Even with JAX 0.12.1, reducing `isfinite` over scaled `(16, 64)` values can
  terminate the compiler with SIGFPE on CUDA. A barrier on the two-bit input alone does not prevent the crash. Versions
  before 0.12.1 also need a barrier before narrowing on writes. Compare the fused result against independent NumPy
  arithmetic in [format conformance](../../tests/test_formats_conformance.py). Also check
  [plain ONNX lowering](../../tests/test_export_ops.py) for unsupported bitcasts.
- **Single format registry ([`formats.py`](../../src/lignax/formats.py)):** Lignax maintains one registry mapping
  canonical string aliases and parameterized descriptors (`{"kind": "int", "bits": 4, "signed": true, "narrow": true}`)
  to `Format` instances, exposing `get(name)`, `list_formats()`, `from_descriptor(d)`,
  `from_native_dtype(native_dtype, *, qmin=None, qmax=None)`, `lanes_per_byte(bits)`,
  `compute_pad_last(logical_last, bits)`, `ALLOWED_INT_BITS`, and `NF4_LEVELS`. Built-in names and kinds cannot be
  overwritten (`ValueError`). User formats register via `lignax.formats.register(kind, factory, *, aliases=())`
  (trusted-caller extension point) and must supply bijective `to_descriptor()` / `from_descriptor()`.

#### 1.2 Granularity, `ScaleLevel`, `Encoding`, and `QSpec`

All granularity, scaling, encoding, range-estimator, and gradient-estimator descriptors stored on `Encoding` or `QSpec`
are frozen `@dataclass`es (`eq=True`) using plain primitives (`int`, `str`, `bool`, finite `float`, `tuple`) or
top-level named functions (verified by exact `type()` checks rejecting `StrEnum`/`IntEnum` and `bool`-as-`int`) so they
pass Auxinax's exact-type plan fingerprinter and serialize losslessly where required.

**Granularity (unified negative-from-right reduced axes):**

- `Tensor(reduce_axes: tuple[int, ...] | None = None)`: When `reduce_axes is None`, reduces every axis of the input
  tensor (`scale.shape == (1,) * ndim`, or `()` for 0D scalars). When an explicit negative tuple is passed (e.g.,
  `reduce_axes=(-2, -1)` for stacked `(L, out, in)` weights; empty `reduce_axes == ()`, duplicate axes, or raw `ax >= 0`
  raise `ValueError`), leading axes remain independent (`scale.shape == (L, 1, 1)`).
- `Channel(reduce_axes: tuple[int, ...])`: Reduces the specified negative-from-right axes and keeps all remaining
  axes—including any leading batch or `lax.scan` layer axes—independent (`keepdims=True`). Empty `reduce_axes == ()`,
  duplicate axes, or raw `ax >= 0` raise `ValueError`. Convenience constructors:
  - `per_channel_linear()` -> `Channel(reduce_axes=(-1,))` (Linear `(..., out, in)` -> `scale.shape == (..., out, 1)`).
  - `per_channel_conv2d()` -> `Channel(reduce_axes=(-3, -2, -1))` (Conv2d `(..., out, in, kh, kw)` ->
    `scale.shape == (..., out, 1, 1, 1)`).
  - `per_token()` -> `Channel(reduce_axes=(-1,))` (Tokens `(..., T, D)` -> `scale.shape == (..., T, 1)`).
- `Block(axis: int, size: int, reduce_axes: tuple[int, ...] = ())`: Tiles negative `axis` into groups of `size`
  (`size >= 2`), optionally reduces additional negative axes `reduce_axes` (disjoint from `axis`, allowing 4D Conv
  `(..., out, in, kh, kw)` to reduce `(-2, -1)` while blocking `in` along `-3` without a 9x scale expansion), and keeps
  all remaining axes independent. Stored `scale.shape` equals
  `(*shape_with_reduced_ones_before_axis, shape[axis] // size, *shape_with_reduced_ones_after_axis)`. When
  `reduce_axes == ()`, the parameter layout matches ONNX opset 21 blocked weight dequantization. Extra reductions
  require arithmetic lowering for exported weights.
- **Strict divisibility and edge shapes:** If `shape[axis] % size != 0`, `size <= 1`, `axis` overlaps `reduce_axes`,
  `ndim` is too small for any referenced negative axis, or any reduced axis has length `0`, operations raise
  `ValueError` carrying leaf path (when called through tree ops), tensor shape, axis, `size`, and remainder. 0D scalars
  (`shape == ()`) are valid for `Tensor()` only.

**`Encoding` (pure serializable storage contract) vs. `QSpec` (runtime training contract):**

```python
@dataclass(frozen=True)
class ScaleLevel:
    granularity: Tensor | Channel | Block | Block2D
    scale_dtype: str = "float32"     # "float32" | "float8_e8m0fnu" | "float8_e4m3fn"
    symmetric: bool = True

@dataclass(frozen=True)
class Encoding:
    format: Format
    scales: tuple[ScaleLevel, ...]   # one or two levels in fine-to-coarse order
    row_ndim: int = 1

@dataclass(frozen=True)
class QSpec:
    encoding: Encoding
    range: RangeEstimator            # AbsMax(e8m0_rounding="floor"|"ceil") (absmax) | MinMax (minmax) | Fixed (fixed) | Learned (learned(...)) | CustomRangeEstimator
    rounding: str = "nearest"        # "nearest" | "stochastic" | "floor"
    estimator: GradientEstimator = ste_clipped
    eps: float = 1e-7
```

- **Range descriptors and serialization ([`spec.py`](../../src/lignax/spec.py)):** Built-in range descriptors are frozen
  dataclasses `AbsMax(e8m0_rounding: Literal["floor", "ceil"] = "floor")` (`absmax = AbsMax()`), `MinMax` (`minmax`),
  `Fixed` (`fixed`), and `Learned(init=None, grad_scale=None, zero_init_scale=1e-2)` (`learned`).
  `AbsMax.e8m0_rounding == "ceil"` is rejected by `QSpec.__post_init__` on non-`"float8_e8m0fnu"` encodings, and
  `QSpec.to_dict()` omits `"e8m0_rounding"` when `"floor"` (keeping all existing `v0.1.x` wire JSON byte-identical).
  User-defined dynamic range estimators conform to the `CustomRangeEstimator` protocol
  (`estimate(self, x_f32: Array, encoding: Encoding, eps: float) -> tuple[Array, Array | None, Array | None]`).
  `Encoding`, `ScaleLevel`, and granularities provide fail-closed `.to_dict()` / `.from_dict()`
  (`granularity_from_dict`) JSON descriptors; `QSpec.to_dict()` / `QSpec.from_dict()` likewise serialize declarative
  built-in `QSpec`s for `QuantPlan` JSON persistence and raise `TypeError` if a custom `RangeEstimator` or
  `GradientEstimator` is present. Tier-3 `spec.py` also houses shared strict JSON helpers
  (`_reject_nonfinite_json_constant`, `_strict_json_dumps`, `_strict_json_loads`) reused by `ptq.py`, `allocate.py`, and
  `compute/_policy.py`.

**`Encoding` validation matrix (enforced eagerly at construction with `ValueError`):**

- `row_ndim` must be a positive integer. Values above one restrict the format and the reduced axes as described in
  [checkpoint packing](#22-qarray-checkpoint-packing-and-1-byte-ml_dtypes-deserialization). The rank must support the
  requested tail.
- `ScaleLevel.scale_dtype` outside `{"float32", "float8_e8m0fnu", "float8_e4m3fn"}` -> `ValueError`.
- `ScaleLevel.symmetric == False` when `not format.supports_zero_point` (`FloatFormat`, `"int2_narrow"`/`"ternary"`,
  `CodebookFormat`) or when `ScaleLevel.scale_dtype != "float32"` -> `ValueError`.
- `ScaleLevel.symmetric == True` when `isinstance(format, IntFormat) and not format.signed` (`uint*`) -> `ValueError`.
- `len(scales) == 0`, `len(scales) > 2`, or invalid fine-to-coarse ordering (when `len(scales) == 2`: requiring
  `scales[0].granularity` in `{Block, Block2D}` with `scales[0].symmetric == True` and
  `scales[0].scale_dtype == "float8_e4m3fn"` for NVFP4—avoiding `"float8_e8m0fnu"` `max_fmt * 2**127` float32
  overflow—and `scales[1] == ScaleLevel(Tensor(), "float32", True)`) -> `ValueError`.
- Microscaling schema slots (`Block2D`, `"float8_e8m0fnu"`, `"float8_e4m3fn"`, and two-level `Encoding.scales`) were
  promoted from Layer 4.2 `Provisional` to `Normative` in `v0.3.0`; `CodebookFormat` and 3-, 5-, 6- and 7-bit integers
  remain `Provisional`.

**`QSpec` validation rules (enforced eagerly at construction with `ValueError`):**

- Rejects `rounding` outside `{"nearest", "stochastic", "floor"}`.
- Rejects `range=absmax` with `symmetric=False`, `range=minmax` with `symmetric=True`, `Learned.init` outside
  `{None, "absmax", "minmax"}`, `Learned(init="absmax")` with `symmetric=False`, and `Learned(init="minmax")` with
  `symmetric=True`.
- Rejects `estimator=ste_identity` on `Learned` scales (outer STE zeroes `d/d(scale)`).
- Rejects `Learned` scales when `len(encoding.scales) > 1` or `encoding.scales[0].scale_dtype != "float32"` (learned QAT
  in Design 01 requires single-level float32 scales).
- Requires `eps`, `zero_init_scale` and numeric `grad_scale` to lie within the positive normal FP32 range.
  `grad_scale=None` applies no multiplier. `grad_scale="lsq"` requires `IntFormat`.
- Requires every custom `RangeEstimator` and `GradientEstimator` to satisfy the plain-primitive `@dataclass` / top-level
  named function `aux_data` invariant (see [`src/lignax/EGM.md`](../../src/lignax/EGM.md#pytree-node-invariants)).

#### 1.3 Grid arithmetic, rounding and gradients

The same [array numerics](../../src/lignax/numerics.py) drive fake quantization and storage. Validate real floating
inputs and cast them to FP32 before quantization. Integer, Boolean, complex, typed PRNG and `float8_e8m0fnu` inputs are
ineligible. A wider output dtype cannot restore precision lost in this cast. The algorithms below assume finite FP32
inputs, valid scales and representable reconstructions.

**Rounding.** `round_to(x, mode, *, key=None)` preserves the input dtype. `"nearest"` uses nearest-even, `"floor"`
rounds toward negative infinity and `"stochastic"` requires a key. Other modes raise `ValueError`. A key is ignored for
deterministic modes. For stochastic integer rounding, select the upper neighbor when a uniform variate in `[0, 1)` falls
below the fractional part. The uniform uses 23 bits. For FP64 inputs subtract the floor before narrowing the fraction.
Mask nonfinite values before this subtraction and restore them afterward.

The [random-bit generator](../../src/lignax/rounding.py) uses a local 12-round Threefry-2×32 implementation with a Weyl
premix. See [Salmon et al.](https://www.thesalmons.org/john/random123/papers/random123sc11.pdf) for the counter-based
construction. Each floating lane shares one draw between the normal and subnormal branches. This avoids common compiler
buffers across layers. Fixed-seed draws differ from older implementations based on `jax.random.bits`. Test replay,
different seeds and empirical probabilities on the intended mesh. For four-word keys with identical halves, keep one
half so split RBG keys retain their distinct seeds. A finite random grid and saturation limit claims of unbiasedness.

**Dynamic ranges.** Use a blocked view and reduce over the selected axes while retaining singleton dimensions. For one
FP32 scale level the built-in rules are as follows.

| Rule     | Effective scale                                                                                                              | Zero point                                   |
| -------- | ---------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------- |
| `absmax` | For peak `a=max(abs(x))` use `max(a / qmax, eps)`, or one for an all-zero group.                                             | Absent                                       |
| `minmax` | Include zero in `[low, high]`, set `span=qmax-qmin`, and use `max(high/span - low/span, eps)`, or one for an all-zero group. | `clip(rint(qmin - low / scale), qmin, qmax)` |

Dividing the two affine endpoints before subtraction avoids overflowing a finite span. `_peak_scale` widens only reduced
peaks when dividing by a constant and rounds the result to FP32. Convert an isolated NaN into a positive infinity before
reduction. A nonfinite peak produces a NaN scale. On two-level grids a nonfinite observation invalidates the tensor
scale. [Microscaling](#42-additive-extensions-on-encodingscales-and-format) specifies the narrow-scale conventions and
zero-group behavior.

When `scale=None`, `fake_quant` stops gradients through estimated scale, zero point and global scale. `Fixed` and
`Learned` require explicit parameters in this low-level API. A supplied scale bypasses estimation. Supply `zero_point`
exactly for affine grids and `global_scale` exactly for two-level grids. The caller must provide positive finite scales
and integer-valued zero points in the code range. An external floating zero point can carry a gradient. `fake_quant`
uses its supplied forward value directly. The learned wrapper rounds it before calling the estimator.

**Grid coordinates.** Define `s` as the block or channel scale, `g` as the optional tensor scale (otherwise one) and
`S=s*g`. Keep parameters compact and broadcast over block lanes. Avoid per-element scale expansion.

- Integer, codebook and FP4 grids use `rounding._grid_divide`. A split-product residual corrects the approximate
  quotient when a backend substitutes reciprocal multiplication. Adjust the operands by a common power of two for
  extreme scales. Preserve signed floating zero. A backend may flush a subnormal FP32 quotient to zero even with normal
  inputs. For example, `x=-2**-63` and `S=2**64` give `-2**-127`. If this becomes negative zero, `floor` yields 0
  instead of −1. Nearest rounding yields 0 in either case.
- For ordinary FP8 scaling, multiply by a reciprocal rounded once to FP32 at scale shape. When `S > 2**126`, reduce both
  numerator and denominator by four to keep the reciprocal normal. Direct division can select another code at a
  midpoint.
- For E8M0, use the [split factors](#42-additive-extensions-on-encodingscales-and-format) for the minimum scale. The
  scaling path distinguishes an overflow of a finite input from an actual infinity.
- Let `v` denote the resulting grid coordinate. For an integer zero point `z`, store
  `clip(round_to(v) + z, qmin, qmax)`. Adding `z` before rounding changes nearest-even ties at odd offsets. This order
  follows [ONNX QuantizeLinear](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html). Subtract the zero point in
  FP32 before multiplying by the scale. On a two-level grid, reconstruct `(q * s) * g` in that order. Cast the result to
  `out_dtype` at the end.
- For codebooks, assign an index once during conversion. Nearest ties select the even index using the distances to
  adjacent FP32 levels. Computing a rounded midpoint first can change the winning code. Floor picks the greatest
  representable level at or below the clamped input. Stochastic rounding interpolates between the same two neighbors.

**Floating-point oracle and exceptional values.** `FloatFormat.quantize_elements` emulates narrow rounding without an
intervening narrow cast. XLA can remove such a cast when it immediately widens the result. For normal magnitudes, retain
the sign and round the FP32 significand with integer operations. For values below the target minimum normal, scale by
`2**(bias + m - 1)`, round, undo the power of two and restore the sign of zero. `FloatFormat.encode` writes the snapped
value to native storage. The optional native nearest path for [compute products](03-low-precision-compute.md) is a
separate optimization.

- On a fixed grid, a NaN remains visible in fake quantization. Integer and E2M1 storage encode a NaN as code zero. A
  codebook stores the nearest level to zero. FP8 supports NaN.
- E5M2 preserves an infinite source value on a fixed grid. Finite values beyond its range saturate to signed 57344,
  including when a preliminary multiplication or division overflowed FP32. The internal finite sentinel lies outside the
  grid so that the clipped input derivative stays zero. Other bounded formats saturate an infinite input to the
  corresponding endpoint.
- An invalid dynamic scale is a separate condition. Do not infer input validity from the private codes. Check the
  reconstruction too. Even finite codes and scales can overflow the result dtype.

**Straight-through gradients.** The `GradientEstimator` receives the blocked FP32 input and broadcastable parameters,
format, rounding mode, key, output dtype and optional global scale. `_ste_decoupled(surrogate, primal)` returns the
exact primal in its forward pass and the surrogate tangent in its JVP. This avoids cancellation from adding a
stop-gradient correction to a large input.

For `ste_clipped`, let `q` be the snapped value after subtracting any zero point. For an affine integer grid this can be
computed as `round_to(clip(v, qmin - z, qmax - z))`. The decoder uses `(q * s) * g`. Treat the snapped value, grid
coordinate and interval mask as constants in the scale surrogate. The following local derivatives use the **closed**
interval with endpoints `qmin - z` and `qmax - z` (`z=0` for symmetric grids).

| Input position                   | Input derivative | Derivative with respect to `S` | Affine zero-point derivative |
| -------------------------------- | ---------------: | ------------------------------ | ---------------------------- |
| Inside, including both endpoints |                1 | `q - v`                        | 0                            |
| Strictly outside                 |                0 | `q`                            | `-S`                         |

For symmetric integers, [LSQ equation 3](https://arxiv.org/pdf/1902.08153#page=3) assigns equality to the two outer
branches. Lignax puts equality in the inner branch, which lets a weight exactly at the observed maximum receive an input
gradient. For example, at `x=7`, `S=1` and `qmax=7`, the paper gives a scale derivative of 7. Lignax gives 0 and passes
an input derivative of 1. Away from the endpoints the nearest-integer scale slopes agree. Compare slopes before applying
any parameterization or group multiplier.

The implementation uses the slope directly. Differentiating a quotient can form `1/S²` and lose an otherwise
representable derivative. Chain through `S=s*g` for differentiable external parameters. The learned multiplier and
zero-point constraints are described in [section 2.3](#23-non-nullable-quantizer-variants-and-fakequantized).

`ste_identity` returns the same reconstruction and passes the input tangent everywhere. Its parameter derivatives
vanish, so `QSpec` rejects pairing it with `Learned`. For both estimators test eager and JIT reconstruction, clipping
endpoints, midpoint neighbors, scale and zero-point gradients, tiny and large positive scales, and fixed-scale special
values. Use the independent [format tests](../../tests/test_formats_conformance.py) and
[grid and gradient tests](../../tests/test_numerics_and_ste.py). Compare floating codes to `ml_dtypes`, including all
FP8 and E2M1 codes and signed zeros.

______________________________________________________________________

### Layer 2: Storage and QAT PyTree Nodes

Status: **Normative** — Layer 2 `GetAttrKey` field names, `Encoding`-determined child presence, and wire packing layouts
are versioned contracts frozen with Design 01.

#### 2.1 Universal PyTree Registration Invariants

Every Layer 2 node (`QArray`, `FakeQuantized`, `DynamicQuantizer`, `StaticQuantizer`, `LearnedQuantizer`) enforces the
six Meristax/Auxinax PyTree contracts—`@dataclass(frozen=True, eq=False)`, `GetAttrKey` registration, plain-primitive
`aux_data`, zero-validation construction/unflatten, no `__jax_array__` with explicit arithmetic/`__array__` `TypeError`s
on `QArray`/`FakeQuantized`, and Whole-Node Integrity raising `PartitionedNodeError` (with read-only mask helpers
exempt). See [`src/lignax/EGM.md`](../../src/lignax/EGM.md#pytree-node-invariants) for the normative implementation
checklist.

#### 2.2 `QArray`, Checkpoint Packing, and 1-Byte `ml_dtypes` Deserialization

```python
@dataclass(frozen=True, eq=False)
class QArray:
    # Dynamic PyTree children (GetAttrKey names are public API):
    values: Array                    # native ml_dtypes (packed=False) or uint8 (packed=True)
    scale: Array                     # float32 | float8_e8m0fnu | float8_e4m3fn
    zero_point: Array | None         # encoding.format.native_dtype (omitted iff encoding.scales[0].symmetric)
    global_scale: Array | None       # float32 (omitted iff len(encoding.scales) < 2)

    # Static PyTree aux_data:
    encoding: Encoding
    compute_dtype: str               # canonical dtype name (e.g. "bfloat16", "float32")
    packed: bool = False
    pad_last: int = 0                # 0 <= pad_last < lanes_per_byte (leading-axis invariant)
    unpacked_tail_shape: tuple[int, ...] = ()
```

- **Data-independent tree structure and `QArray.from_parts`:** Whether `zero_point` and `global_scale` appear in
  `tree_flatten_with_keys` depends strictly on `encoding`, never on weight values. While `QArray(...)` performs zero
  validation in `__post_init__` (Section 2.1),
  `QArray.from_parts(values, scale, encoding, *, zero_point=None, global_scale=None, compute_dtype="float32", packed=False, pad_last=0, unpacked_tail_shape=())`
  validates real-float `compute_dtype` (normalized via `jnp.dtype(compute_dtype).name`), expected child presence,
  `pad_last` bounds, and child `(shape, dtype)` against `encoding.layout(logical_shape, compute_dtype, packed=packed)`.

- **Native storage.** `values` uses the format's native dtype when `packed=False`. `logical_shape` is then
  `values.shape`. `QArray.nbytes` counts array elements times their dtype sizes across all present dynamic children.
  Native sub-byte dtypes count as one byte per element here even when a backend packs them on the device. Packed bytes
  include row padding, scales, zero points and the outer scale if present. Measure actual device allocation separately.

- **Checkpoint rows.** `.pack()` and `.unpack()`, or `pack_tree` and `unpack_tree` over a model, are idempotent on
  intact nodes. Codes up to two bits use four lanes per byte. Three- and four-bit codes use two lanes. Wider formats and
  scalars remain unpacked. With `w = 8 // lanes`, lane `k` starts at bit `k * w`. Signed codes use two's complement with
  sign extension on unpack. FP4 uses raw E2M1 nibbles. Always zero the `pad_last = (-row_width) % lanes` trailing lanes
  **in each row**. [ONNX packs four-bit codes](https://github.com/onnx/onnx/blob/main/onnx/numpy_helper.py#L93-L103) in
  this lane order across a flat tensor. Row padding can therefore change the byte stream. Pass unpacked codes across the
  [export boundary](#layer-4-provisional-export-seam-and-additive-extensions).

- **Ordinary rows.** `row_ndim=1` is the default and is omitted from JSON. When packed, the logical last dimension is
  `values.shape[-1] * lanes - pad_last`. The prefix comes from `values.shape[:-1]` so leading dimensions can change
  under `vmap` and `lax.scan`.

- **Multi-axis rows.** `row_ndim>1` flattens that many trailing axes in C order before packing. It requires at most
  four-bit codes and tensor or channel scales reducing the whole tail. Scales and zero points keep their logical shapes.
  The packed layout and PyTree retain `unpacked_tail_shape`. Its product must equal
  `values.shape[-1] * lanes - pad_last`. This distinguishes e.g. `(O, 9, 1, 1)` and `(O, 1, 3, 3)` even when their bytes
  coincide. Ordinary rows and all unpacked arrays have an empty `unpacked_tail_shape`.

- **Sharding.** Before `shard_map`, call `validate_sharding(tree, shardings, *, mesh=None)` with `NamedSharding`,
  `PartitionSpec` or `None` at each `QArray`, or supply matching per-child specs.

  - Keep a packed multi-axis row whole. Reject all non-`None` constraints on its flattened axis, including
    `PartitionSpec.UNCONSTRAINED`. With per-child specs, apply the same restriction to the logical tail axes of scale
    and zero-point arrays. Check divisibility of constrained prefix dimensions when a mesh is available.
  - For ordinary rows the packing check concerns the last axis. A split over more than one shard requires `pad_last=0`.
    If a `Block` or `Block2D` also tiles the last axis, require `NamedSharding` or `mesh=` and check both
    `packed_width % n_shards == 0` and `((packed_width // n_shards) * lanes) % block_size == 0`. Multiply mesh sizes for
    compound axis tuples. Reject an unconstrained last axis with padding or blocks unless the entire mesh has size one.
    General array divisibility and local scale alignment on other axes remain the caller's responsibility.

- **Indexed lookup.** `gather(table, token_ids, *, mode="fill", out_sharding=None)` accepts a nonempty native or packed
  `(vocab, features)` table with `row_ndim=1` and integer IDs. The result has `token_ids.shape + (features,)` and
  `table.compute_dtype`. This must represent NaN for invalid rows. Reject `float4_e2m1fn` output even when IDs are
  empty. FP4 storage with BF16 or FP32 output remains supported. Scalar, repeated and empty ID arrays are supported.
  Convert host NumPy payloads to JAX arrays before indexing so a traced ID never indexes a NumPy table. Keep the table
  resident on the device across repeated lookups. Gather codes before unpacking. For blocks covering multiple vocabulary
  rows, gather the original scale and zero-point group `id // rows_per_group`. Shared parameters broadcast. All table
  gradients are stopped.

  - On explicit meshes, keep ID-axis placement and preserve feature sharding only when the mesh axes do not overlap.
    `out_sharding` requests final placement. Use `with_sharding_constraint` for an automatic mesh.
  - Invalid IDs, including negatives, produce NaN rows. With `mode="checked"` they also raise a
    [checkify](https://docs.jax.dev/en/latest/_autosummary/jax.experimental.checkify.checkify.html) error. Apply
    `checkify.checkify` before JIT. Check wide host IDs before JIT or enable x64. Once a JIT boundary narrows an ID it
    may already be indistinguishable from a genuine in-range value. Widen sub-byte IDs through the same safe conversion
    as native weight codes before comparing and reducing. A direct two-bit cast to INT32 can also crash the CUDA
    compiler in checked mode. Export contexts reject lookup.
  - Test against a full decode followed by indexing and against independent code arithmetic. Compare the lookup order
    with [four-bit embeddings](https://arxiv.org/abs/1911.02079) and
    [FBGEMM embedding inference](https://docs.pytorch.org/FBGEMM/fbgemm_gpu/python-api/tbe_ops_inference.html).

  [The lookup benchmark](../../benchmarks/lookup.py) uses 256 random IDs. Run
  `python benchmarks/lookup.py --case packed` and repeat with `unpacked` and `bf16`. On an RTX 4080 with JAX 0.12.1, a
  `262144 × 512` table used 65 MiB of packed INT4 payload with FP32 row scales, 129 MiB of native host payload or 256
  MiB in BF16. Compiler argument bytes excluding IDs were 65, 65 and 256 MiB respectively. XLA already packed native
  INT4. Allocator deltas were 66, 66 and 256 MiB with zero compiler scratch. Single cold compilations took 83.8, 78.5
  and 70.2 ms. Synchronized medians across 50 warm calls were 16.4, 16.4 and 17.6 µs. A 4096-row packed control took
  16.3 µs. These are single-device observations only.

  For conversion from floating weights, compile each shape and grid separately across leaves. Keep the FP32 reductions
  and encoding in the same compiled calculation. Likewise fuse lane operations in `pack_values` and `unpack_values`.
  Preserve `pad_last` as a Python integer. Compare the host codec bit for bit and measure peak allocation during
  conversion separately from steady lookup memory.

- **Host checkpoint validation.** The [NumPy codecs](../../src/lignax/packing.py) use `ml_dtypes` without staging a
  table to a device. For grouped rows, pass the target packed `EncodingLayout` to each operation that accepts `layout=`.
  Derive this layout from the expected logical shape.

  - `pack_values_host(values, fmt, *, layout=None)` checks the native dtype and packs trusted values in row order. It
    returns `(values, packed, pad_last)`. Validate untrusted native codes first with `validate_codes_host`.
  - `validate_packed_values_host(packed_values, fmt, pad_last, *, layout=None)` checks dtype, per-row padding and
    restricted integer or codebook lanes in bounded chunks. A trusted layout lets it check shape and padding too.
    Validation needs no second full table.
  - `unpack_values_host(packed_values, fmt, pad_last, *, align_bytes=64, layout=None)` checks metadata and padding,
    writes strided lanes into an aligned native array and checks decoded bounds. Alignment must be a positive power of
    two. Whether placement can reuse this buffer depends on the backend.
  - `validate_codes_host(codes, fmt)` checks the native dtype, bounds for restricted integer formats and indices for
    codebooks. It rejects dirty upper bits on restricted sub-byte codes. Full-container integer ranges, all 256 entries
    of a byte codebook and floats need no value scan. This check is independent of scale finiteness.

- **Decoding.** `QArray.dequantize(dtype=None)` checks integrity, defaults to `compute_dtype` and unpacks first. A
  statically empty array returns immediately. In `default` and `plain_onnx` modes stop all gradients into the frozen
  arrays. Eligible single-level weights call `export_ops.dequantize_linear` via module lookup. Others use
  `numerics.dequantize`. In `qdq` mode a nonempty weight requires traced unpacked codes and eligible operand shapes.
  Elide `stop_gradient` on that inference path to preserve the dequantizer.

  For packed INT2 and UINT2, ordinary decode and indexed lookup can use the byte lanes immediately. A round trip through
  the native two-bit dtype would force a full-size temporary at the read barrier. Keep the same signed values, scale,
  zero point and grouping. Use the original native dtype for `unpack()` and both ONNX lowering modes. Exercise this with
  the [packing vectors](../../tests/test_qarray_and_packing.py) and the
  [affine export check](../../tests/test_export_ops.py).

- **1-byte `ml_dtypes` deserialization helper (`lignax.deserialise_filter_spec(f, x, *, fallback=None)`):** A pure-JAX
  replacement for `eqx.default_deserialise_filter_spec` (with zero Equinox import):

  - When `x` is a `jax.Array`, `jax.ShapeDtypeStruct`, `np.ndarray`, or `np.generic` whose dtype belongs to the eight
    custom 1-byte `ml_dtypes` (`int2`, `uint2`, `int4`, `uint4`, `float4_e2m1fn`, `float8_e4m3fn`, `float8_e5m2`,
    `float8_e8m0fnu`), reads `(major, minor)` via `numpy.lib.format.read_magic(f)`, unpacks `header_len` (`2`-byte
    little-endian `<H` for `major == 1`, `4`-byte `<I` for `major in (2, 3)`, `ValueError` otherwise), enforces
    `header_len <= 65536` *before* reading `f.read(header_len)` (`ValueError` on short read) and parsing via
    `ast.literal_eval` (zero `pickle`), validates the `descr` suffix (`'f1'` for `float8_e5m2`, `'V1'` for the other
    seven) and `tuple(hdr["shape"]) == tuple(x.shape)`, allocates a single flat
    `u8 = np.empty(math.prod(x.shape), dtype=np.uint8)` buffer filled via a `readinto` loop (or exact `f.read` fallback
    if `f` lacks `readinto`, raising `ValueError` on truncation so `f` stays aligned at the next concatenated leaf's
    `\x93NUMPY` header), constructs
    `arr = u8.view(x.dtype).reshape(x.shape, order="F" if hdr["fortran_order"] else "C")`, and returns `arr[()]` for
    `np.generic`, writable `arr` directly for `np.ndarray` (1x host RAM, zero `.copy()`), or `jnp.asarray(arr)` for
    `jax.Array` or `jax.ShapeDtypeStruct`.
  - For typed JAX PRNG key leaves (`jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key)`, which `.npy` cannot serialize
    directly), delegates to `fallback(f, x)` if supplied, else returns `x` unchanged.
  - For all other `jax.Array` / `jax.ShapeDtypeStruct` leaves, loads via `jnp.load(f, allow_pickle=False)` (preserving
    `|V2 -> bfloat16`) and verifies `loaded.shape == x.shape` and `loaded.dtype == x.dtype`.
  - For all other `np.ndarray` leaves, loads via `loaded = np.load(f, allow_pickle=False)` (applying
    `loaded = loaded.view(jnp.bfloat16)` when `x.dtype == jnp.bfloat16` and `loaded.dtype == np.dtype("V2")`) and
    verifies `(shape, dtype)`.
  - For other `np.generic` scalars require a scalar payload and a matching dtype, restoring BF16 from `V2` when needed.
    For Python scalars (`bool`, `int`, `float`, `complex`), require a non-void scalar payload before converting to the
    requested type. Both paths use `np.load(f, allow_pickle=False)`.
  - For all remaining leaves, delegates to `fallback(f, x)` if supplied, else returns `x` unchanged.
  - Because seven 1-byte `ml_dtypes` share `.npy` descriptor `<V1`, format integrity against `<V1` swaps requires
    comparing the checkpoint's persisted `PlanManifest` / `.fingerprint()` against expected metadata prior to
    deserialization.

#### 2.3 Non-Nullable `Quantizer` Variants and `FakeQuantized`

The [quantizer nodes](../../src/lignax/quantizer.py) have a static `QSpec` and the following array children.

| Node               | Array children                                                           | Purpose                                                                |
| ------------------ | ------------------------------------------------------------------------ | ---------------------------------------------------------------------- |
| `DynamicQuantizer` | None                                                                     | Estimate scales on every invocation.                                   |
| `StaticQuantizer`  | `scale` and optional `zero_point` and `global_scale`                     | Reuse calibrated parameters.                                           |
| `LearnedQuantizer` | Frozen `base_scale`, trainable `raw_scale` and optional `raw_zero_point` | Learn a single-level FP32 grid.                                        |
| `FakeQuantized`    | Latent `weight` and a quantizer subtree                                  | Associate training state with one weight and a static `compute_dtype`. |

**Construction and calls.** Each quantizer accepts `(x, *, key=None, out_dtype=None)`. `LearnedQuantizer` also accepts
`n_group=None`. The output defaults to the input dtype. For a weight wrapper `resolve` supplies its `compute_dtype`,
`strip` returns the latent weight unchanged and `convert` records the compute dtype on the resulting `QArray`. The
master and compute dtypes can differ.

`StaticQuantizer.from_parts` checks expected parameter dtypes and presence. With `target_shape` it checks the exact
orientations returned by `Encoding.layout`. Without that argument, `validate_scale_structure` checks the stored
dimensions and singleton axes without needing the full target shape. It cannot verify the ultimate broadcast against an
unseen input.

`StaticQuantizer.from_range` accepts a one-level encoding and returns a quantizer with `range=fixed`.
`LearnedQuantizer.from_range` requires `range=learned(...)`. Both expect equally shaped bounds and check concrete range
validity. For `Tensor()` both turn a size-one range into a scalar for use with input ranks that can vary. In contrast,
`LearnedQuantizer.init` derives bounds from the input's blocked view on device and retains the reduced axes as singleton
dimensions. Preserve this distinction in templates.

**Learned scale and zero point.** The algorithm shares the step-size gradient idea with
[Esser et al.](https://arxiv.org/abs/1902.08153). [LSQ+](https://arxiv.org/abs/2004.09576) learns a real-valued offset
and proposes a different initialization. Lignax learns a normalized parameter for an integer zero point. See also
[PyTorch's learnable affine fake quantizer](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/quantized/FakeQuantPerTensorAffine.cpp#L135-L210)
for a related implementation. Use the formulas below and [independent tests](../../tests/test_quantizer.py) for the
precise Lignax convention.

1. For a symmetric encoding use the absolute maximum. For an affine encoding include zero in the observed minimum and
   maximum. An explicit `learned(init="absmax")` or `learned(init="minmax")` must agree with the symmetry. Compute the
   initial `base_scale` from these bounds, apply `stop_gradient` and start `raw_scale` at one.
1. In an all-zero group set `base_scale=max(zero_init_scale / denominator, eps)`, with denominator `qmax` for symmetric
   grids and `qmax - qmin` for affine grids. The default `zero_init_scale` is `0.01`. For an all-zero learned affine
   group choose signed zero or the nearest-even unsigned midpoint. `StaticQuantizer.from_range` uses the ordinary affine
   zero-point convention even if the supplied specification originally used a learned range.
1. The effective scale is `stop_gradient(base_scale) * inward_clip(raw_scale, eps)`. When `eps < 2**-63` apply a second
   inward lower bound of `2**-126` to the product. This prevents a subnormal product from flushing to zero. `eps`,
   `zero_init_scale` and explicit gradient multipliers must be positive finite Python numbers in the normal FP32 range.
1. For an affine grid initialize `raw_zero_point=(zp_init - qmin) / (qmax - qmin)`, clamped to `[0, 1]`. At use time
   take `u=inward_clip(raw_zero_point, 0, 1)` and `z=qmin + u * (qmax - qmin)`. Round the product to FP32 before adding
   a signed offset. Contracting the multiply and add can change the integer selected at a half step. Pass `rint(z)`
   forward and the derivative of `z` backward. Store the integer value in the format's native dtype on conversion. The
   symmetric case has no zero-point leaf.
1. `inward_clip(x, lower, upper=None)` has a custom VJP. At or below the lower bound pass only negative incoming
   gradients. At or above an upper bound pass only positive gradients. Under gradient descent these directions move the
   parameter into the feasible region. Pass all gradients in the interior. This rule depends on the cotangent and
   requires reverse mode for parameters. Input-only JVPs can still use the fixed quantizer values.
1. `grad_scale=None` is the default. A positive constant multiplies the gradients of both raw parameters.
   `grad_scale="lsq"` requires an integer format and uses `1 / sqrt(n_group * qmax)`. For nonempty concrete inputs, the
   quantizer call infers `n_group=x.size // raw_scale.size` unless explicitly supplied. This is local to the mapped
   function under `vmap`. To scale a parameter shared across a batch by the global element count, pass that count per
   scale explicitly. For symbolic dimensions, specify a positive integer `n_group` when using LSQ scaling. Calling
   `scale()` or `zero_point()` directly with `n_group=None` skips the group-dependent multiplier. Forward values are
   independent of gradient scaling.

An in-range integer zero point makes the affine fake and frozen grids agree. Test exact and neighboring ties, recovery
from both bounds, all-zero channels, calibration warm starts, JIT/scan behavior and the
[standalone conversion rules](#32-lifecycle-operations-state-matrix-prng-folding-and-encodinglayout-templates). Check
the [executable QAT example](../concepts/plans-and-qat.md#learnable-scales-and-asymmetric-zero-points) before changing
defaults.

______________________________________________________________________

### Layer 3: Plans, Lifecycle, Roles, and Telemetry

Status: **Normative** — Layer 3 canonical path encoding, `PlanManifest` `"schema_version": 1` JSON schema, lifecycle
state transitions, and semantic role strings freeze with Design 01.

#### 3.1 Canonical Path Codec, `QuantPlan`, and `PlanManifest`

- **Canonical Path Codec:** Adopts Meristax's escaped dot-path grammar, injective within any fixed PyTree topology (not
  globally across distinct key types such as `GetAttrKey("a")` vs. `DictKey("a")`):

  - `GetAttrKey(name)`: escapes `\` -> `\\` and `.` -> `\.`.
  - `SequenceKey(idx)`: decimal integer `str(idx)`.
  - `DictKey(key)`: accepts `str` and non-`bool` `int` only (`bool` via `isinstance(key, bool)` and other key types
    raise `TypeError`). For `str`, first inspects the **raw** string to check whether it is empty (`""`), consists
    solely of ASCII base-10 digits (with optional leading `-`), or starts with `#`, `\s`, or `\i`; then escapes `\` ->
    `\\` and `.` -> `\.`, and prepends `\s` if the raw-string check matched. For `int`, encodes as `\i<n>`.
  - `FlattenedIndexKey(idx)`: `#<idx>`.
  - Empty root `KeyPath ()` maps to `""` (one-way encoder; no string-to-`KeyPath` decoder).

- **`QuantPlan` and Declarative Predicates:**

  - `Rule(pattern=None, type_qualname=None, type_cls=None, min_ndim=None, max_ndim=None, min_size=None, predicate=None, where=None, spec=None, skip=False, allow_empty=False)`
    (`where: Callable[[str, Any], bool] | None = None` receiving `(canonical_path, leaf)`) plus declarative leaf
    predicates (`Pattern`, `TypeQualname`, `MinNdim`, `MaxNdim`, `MinSize`) and combinators `And`, `Or`, `Not` attached
    via `predicate=`. Multiple fields within one `Rule` combine by logical AND. `Or` pre-indexes exact literal `Pattern`
    children (globs containing none of `*`, `?`, `[`) into an internal `frozenset[str]` for $O(1)$ per-leaf path lookup
    without altering `Or` equality, hashing, or `QuantPlan.to_dict()` JSON. `Rule` validates eagerly that
    `(spec is not None) != skip` (`ValueError` otherwise).
    `QuantPlan(rules: Sequence[Rule] = (), *, default: QSpec | None = None)` normalizes `rules` to an immutable
    `tuple[Rule, ...]`. The default plan makes no selections. Each rule, including a skip, must win at least once during
    compilation or application unless `allow_empty=True`.
  - **Single-level recursive PyTree walk:** `QuantPlan` traverses the model recursively one PyTree level at a time
    (`jtu.tree_flatten_with_path` with `is_leaf` stopping at children), treating `FakeQuantized`, `QArray`,
    `DynamicQuantizer`, `StaticQuantizer`, and `LearnedQuantizer` as atomic nodes (never descending into their internal
    children; standalone quantizers are classified as non-float leaves so wildcard or rank-matched plans never wrap
    activation quantizer scales) and recording the full tuple of enclosing ancestor objects/types for each leaf. This
    works uniformly across `FlattenedIndexKey` containers and nested wrappers (`LoRALinear(base=Linear)`).
  - **Eligibility and precedence:** Real floating-point array/`ShapeDtypeStruct` leaves (excluding the scale-only
    `float8_e8m0fnu`) and existing atomic `FakeQuantized` (`weight.shape`, enforcing Whole-Node Integrity) and `QArray`
    (`logical_shape`, enforcing Whole-Node Integrity) nodes participate in `QuantPlan` rule matching; non-float leaves
    (`bool`, `int`, `complex`, PRNG keys, `None`, Python scalars, standalone quantizers) and descendants of frozen
    statistical containers are skipped and listed in `explain()`. Rules evaluate **first-match-wins**; if no rule
    matches, `default` applies (if given). When an existing `FakeQuantized` or `QArray` node is matched by
    `Rule(..., skip=True)` or unmatched (`default=None`), it remains unchanged (`skip=True` credits the rule match
    toward `allow_empty=False`); when matched by a non-skip rule or `default`, `compile_plan`, `apply_plan` (`QuantPlan`
    mode), and `prepare` raise `ValueError` and `explain` records the conflict in `PlanReport.shape_errors` without
    stopping early. Segment-aware glob matching splits only on unescaped `.`, treating `**` as zero or more
    dot-separated segments, `*` as a single segment, and intra-segment wildcards via `fnmatch.fnmatchcase`.
  - **Serialization and safe type matching ([`plan.py`](../../src/lignax/plan.py)):** `QuantPlan.to_dict()` /
    `from_dict()` serializes declarative plans under a `"schema_version": 1` envelope
    (`{"schema_version": 1, "rules": [...], "default": ...}`), with matching fail-closed `.to_dict()` / `.from_dict()`
    on `Rule` (`Rule.to_dict(*, rule_index=None)` accepting an optional index for error context), `ManifestEntry`, and
    all declarative `LeafPredicate` nodes (`Pattern`, `TypeQualname`, `MinNdim`, `MaxNdim`, `MinSize`, `And`, `Or`,
    `Not`), raising `TypeError` naming the offending rule if a Python `where=` callable or custom `RangeEstimator` /
    `GradientEstimator` is present. `type_cls` matches via `isinstance(ancestor, type_cls)` in memory, serializes in
    `to_dict()` as `type_qualname`, and `from_dict()` matches `type_qualname` against each ancestor's MRO
    (`f"{cls.__module__}.{cls.__qualname__}"`) with zero dynamic `importlib` imports.

- **`compile_plan(model, plan, *, compute_dtype: DTypeLike | None = None) -> PlanManifest` and
  `extract_manifest(q_model) -> PlanManifest`:**

  - `compile_plan` evaluates `plan` against `model` (concrete or abstract `ShapeDtypeStruct`, including QLoRA models
    with skipped/unmatched `QArray` or `FakeQuantized` leaves whose existing `ManifestEntry` is carried forward),
    validates `allow_empty=False` rules (raising `ValueError` listing zero-match rules), validates block divisibility
    for all matched leaves, populates `logical_shape` and canonical `compute_dtype` (validating real-float `DTypeLike`
    and normalizing via `jnp.dtype(leaf.dtype if compute_dtype is None else compute_dtype).name` for new selections
    only), and returns `PlanManifest`:

    ```json
    {
      "schema_version": 1,
      "lignax_version": "0.3.0",
      "entries": {
        "blocks.0.attn.qkv.weight": {
          "encoding": {
            "format": {"kind": "int", "bits": 4, "signed": true, "narrow": true},
            "scales": [
              {
                "granularity": {"kind": "channel", "reduce_axes": [-1]},
                "scale_dtype": "float32",
                "symmetric": true
              }
            ]
          },
          "logical_shape": [1152, 384],
          "compute_dtype": "bfloat16"
        }
      }
    }
    ```

  - Each `ManifestEntry(encoding: Encoding, logical_shape: tuple[int, ...], compute_dtype: str)` requires
    `logical_shape` and real-float canonical `compute_dtype` (normalized via `jnp.dtype(compute_dtype).name`, always
    populated by `compile_plan`, `extract_manifest`, and direct `PlanManifest` construction, preventing silent
    `bfloat16 -> float32` reload drift on default-float32 abstract models).

  - `extract_manifest(q_model) -> PlanManifest` walks a converted model with the canonical path codec, enforces
    Whole-Node Integrity on every `QArray`, records `encoding`, `logical_shape`, and `compute_dtype` per `QArray` leaf
    (for PTQ or `apply_plan`-built models), and raises `ValueError` if any `FakeQuantized` node is present. Across both
    float and QLoRA models, when `compile_plan` and `prepare` receive the same `compute_dtype`,
    `compile_plan(model, plan, compute_dtype=...)` and
    `extract_manifest(convert(prepare(model, plan, compute_dtype=...)))` produce identical manifests and fingerprints.

  - `PlanManifest` provides fail-closed `.to_dict()` / `.from_dict()` and canonical JSON helpers `.to_json()` /
    `.from_json(payload)` (`sort_keys=True`, compact separators). `PlanManifest.fingerprint() -> str` returns
    `"sha256:<hex>"` over compact, sorted UTF-8 JSON with `schema_version` and `entries`. The hash excludes
    `lignax_version`. Unknown schemas, keys and unregistered formats fail validation. Meristax uses this fingerprint
    directly only for a weights-only checkpoint without resident packed paths. Otherwise its checkpoint fingerprint
    combines the relevant weights, activations, compute and resident packing information. The model lineage identifier
    has a separate contract and normally excludes the compute dtype.

- **`explain(model, plan, *, check_values=False)`** evaluates all rules for each eligible leaf in one tree walk.
  `PlanReport.matched` maps valid selected paths to `(rule_index, encoding, nominal_bits, packed_bits)`. The index is
  `None` for a default selection. `dead_rules` lists rules with zero wins. `shadowed_rules` pairs a dead but matching
  rule with its earliest shadowing winner. `shape_errors` collects invalid layouts and double-quantization errors. A dry
  run reports these without rewriting the model.

  - `baseline_bits` counts real floating leaves at their original dtype sizes. `quantized_bits` substitutes the packed
    layout including parameters and padding for each valid selection. Existing skipped or unmatched `FakeQuantized` and
    `QArray` entries count at the packed size on both sides. Skipped non-floating leaves and frozen statistics
    contribute to neither total. `savings_ratio` is `1 - quantized_bits / baseline_bits`, or zero with an empty
    baseline. These figures project converted payloads. Use `tree_nbytes` for the full tree.
  - Declarative rules need no device reads by default. `check_values=True` inspects nonempty concrete selected arrays
    for all-zero weights. This may synchronize with the device. It skips tracers and abstract arrays. Arbitrary `where`
    callbacks are responsible for their own device accesses.

- **`apply_plan(model, plan_or_manifest, leaf_fn)`:** Shared PyTree-rewriting primitive mapping
  `leaf_fn(canonical_path, leaf, spec_or_entry)` over matched float leaves while leaving skipped/unmatched
  `FakeQuantized`/`QArray` nodes unchanged and raising `ValueError` on non-skip matches against existing
  `FakeQuantized`/`QArray` nodes (enforcing `allow_empty=False` dead-rule checks and passing `QSpec` for `QuantPlan`, or
  validating via `verify_plan_compatibility` first and passing `ManifestEntry` for `PlanManifest`). Reused by `prepare`,
  `converted_template`, `prepared_template`, and sibling spec [Design 02](./02-calibration-and-ptq.md) PTQ.
  `allow_empty=False` dead-rule validation runs uniformly across `compile_plan`, `apply_plan` (`QuantPlan` mode),
  `prepare`, and `prepared_template`.

#### 3.2 Lifecycle Operations, State Matrix, PRNG Folding, and `encoding.layout` Templates

**State transitions.** Existing quantized weights can be skipped or left unmatched under `default=None`. Any attempt to
quantize them a second time raises `ValueError`. The
[QAT guide](../concepts/plans-and-qat.md#lifecycle-transforms-and-zero-allocation-templates) uses these operations in
order.

| Operation                                                        | Selected float weight               | `FakeQuantized`                  | `QArray`                  | Standalone quantizers                                                                                |
| ---------------------------------------------------------------- | ----------------------------------- | -------------------------------- | ------------------------- | ---------------------------------------------------------------------------------------------------- |
| `prepare(model, plan, *, compute_dtype=None)`                    | Wrap with a learned or dynamic grid | Keep unless retargeted           | Keep unless retargeted    | Keep                                                                                                 |
| `resolve(subtree, ...)`                                          | Keep                                | Fake quantize to `compute_dtype` | Decode to `compute_dtype` | Keep                                                                                                 |
| `convert(model, ...)`                                            | Keep                                | Freeze to native `QArray`        | Keep                      | Freeze a deterministic learned grid, reject a stochastic learned grid, keep static and dynamic grids |
| `strip(model)`                                                   | Keep                                | Return the exact latent weight   | Raise `TypeError`         | Keep                                                                                                 |
| `with_compute_dtype(tree, compute_dtype)`                        | Keep                                | Replace metadata only            | Replace metadata only     | Keep                                                                                                 |
| `converted_template(abstract_model, manifest, *, packed=False)`  | Build an abstract `QArray`          | Reject                           | Reject                    | Keep                                                                                                 |
| `prepared_template(abstract_model, plan, *, compute_dtype=None)` | Build an abstract `FakeQuantized`   | Reject                           | Reject                    | Keep                                                                                                 |

- Unmatched float weights keep their values and dtypes. A selected `range=fixed` weight requires explicit calibrated
  parameters. Use `StaticQuantizer` or [PTQ](02-calibration-and-ptq.md). Both `prepare` and `prepared_template` reject
  this selection.
- `resolve(subtree, *, key=None, layer_index=None, partition_axes=None, prefix="")` can operate on one block. Resolve
  inside the body of `lax.scan` or the function passed to `jax.checkpoint` to shorten the lifetime of decoded weights.
  With an unstacked subtree, use the same key and its full canonical `prefix` to reproduce the paths used by whole-model
  resolution. This also supplies full paths to selectors and error messages. A non-string prefix raises `TypeError`.
- `with_compute_dtype` changes the floating output dtype on both packed and native weights. It preserves the latent
  dtype and every code and grid parameter. The override must be a real floating dtype.
- **Stochastic keys.** `resolve` requires a key when any selected fake-quantized weight is stochastic. Without it a
  `ValueError` lists the affected paths.
  - [`derive_leaf_key`](../../src/lignax/paths.py) hashes the canonical UTF-8 path with BLAKE2b (`digest_size=8`),
    unpacks two little-endian `uint32` words and applies `jax.random.fold_in` to each in order. Explicit `uint32`
    conversion avoids signed overflow with 64-bit support disabled.
  - If supplied, `layer_index` is folded in next. For scanned layers sharing one path, pass the scan index or distinct
    split keys. For sibling blocks, distinct canonical prefixes also separate the streams. Static node metadata stays
    independent of path so siblings share a PyTree structure.
  - For global arrays under `jax.jit` use `partition_axes=None`. Random counters are indexed over the global array
    shape. Inside `shard_map`, pass a tuple of axis names or a `(canonical_path, weight) -> tuple[str, ...]` selector.
    Fold the local `axis_index` on each axis that partitions this weight. Exclude replica axes. A bare string raises
    `TypeError`.
- `convert(model, *, key=None, layer_index=None, partition_axes=None)` stores the effective scale and native zero point,
  preserving `compute_dtype`. A stochastic **weight** freezes with nearest rounding when `key=None`. With a key, apply
  the same leaf, layer and shard folding as in `resolve`. A standalone `LearnedQuantizer` becomes a `StaticQuantizer`
  with `range=fixed` and its original deterministic rounding. A stochastic standalone learned grid raises even if a key
  is supplied.
- **`encoding.layout` templates, `storage_bits`, and `verify_plan_compatibility`:**
  - `Encoding.layout(shape, compute_dtype, *, packed: bool = False, path: str = "") -> EncodingLayout` (built on
    `compute_blocked_view(granularity, shape, *, path: str = "")`) is a pure-Python shape/dtype calculator in Layer 1
    [`spec.py`](../../src/lignax/spec.py) shared by `quantize` validation, `converted_template`, `storage_bits`, and
    `explain`. It returns a frozen
    `EncodingLayout(values, scale, zero_point, global_scale, compute_dtype, packed, pad_last, unpacked_tail_shape)`
    holding `QArray` child `ShapeDtypeStruct`s (instantiating `zero_point` iff `not encoding.scales[0].symmetric` and
    `global_scale` iff `len(encoding.scales) == 2`) in $O(\text{leaves})$ with zero JAX tracing, zero device allocation,
    and zero process-global cache state; conformance tests must assert
    `converted_template(...) == jax.eval_shape(quantize, ...)` across all formats and granularities to prevent drift.
  - `converted_template(abstract_model, manifest, *, packed=False)` rejects any `FakeQuantized` or `QArray` leaf in
    `abstract_model` with `ValueError` and constructs abstract `QArray` leaves directly from each `ManifestEntry` via
    `entry.encoding.layout(entry.logical_shape, entry.compute_dtype, packed=packed)`, preserving `entry.compute_dtype`
    so BF16 checkpoints reload as BF16 even on default-float32 abstract models.
  - `prepared_template(abstract_model, plan, *, compute_dtype=None)` runs per-call memoized `jax.eval_shape`
    (deduplicated locally by `(QSpec, shape, weight_dtype, compute_dtype)`) over `prepare` for shape-only QAT checkpoint
    resume (requiring `QuantPlan` because `PlanManifest` omits runtime `QSpec.range`).
  - `storage_bits(encoding, shape, *, packed: bool = True) -> int` (defined in Layer 1
    [`spec.py`](../../src/lignax/spec.py) over `encoding.layout(shape, "float32", packed=packed).nbytes * 8`) defaults
    to `packed=True` to return physical packed payload + scale/zp bits
    (`storage_bits(enc, shape, packed=True) == q_leaf.nbytes * 8` for each `QArray` leaf in
    `converted_template(..., packed=True)`); `packed=False` returns host unpacked buffer bits (`q_leaf.nbytes * 8` when
    `packed=False`).
  - `verify_plan_compatibility(abstract_model, expected_manifest, *, checkpoint_manifest=None)` verifies that every path
    in `expected_manifest.entries` exists in `abstract_model` (allowing unquantized extra leaves in `abstract_model`),
    is a real floating leaf, matches `entry.logical_shape`, and satisfies axis/block divisibility; when
    `checkpoint_manifest` is supplied, it also verifies
    `checkpoint_manifest.fingerprint() == expected_manifest.fingerprint()` in the same call to catch `<V1` format swaps
    (`float8_e4m3fn` vs. `float8_e8m0fnu`, `int4` vs. `uint4`) before calling `deserialise_filter_spec`. Violations
    raise `PlanCompatibilityError(LignaxError, ValueError)` carrying structured diff fields (`missing_paths`,
    `invalid_dtype_paths`, `shape_errors`, plus `fingerprint_mismatch`).

#### 3.3 Semantic Roles, Masks, `clip_latent`, and JIT-Safe Telemetry

- **`leaf_roles(node)` and `roles(model)`:** Return plain string constants (never `Enum`s) from a closed vocabulary
  (`roles(model)` returns a PyTree matching `model`'s structure with `str | None` leaves):
  - `"latent_weight"`: `FakeQuantized.weight`
  - `"quant.scale"`: `LearnedQuantizer.raw_scale`
  - `"quant.zero_point"`: `LearnedQuantizer.raw_zero_point`
  - `"quant.frozen"`: all `QArray` children (`values`, `scale`, `zero_point`, `global_scale`), all `StaticQuantizer`
    children (`scale`, `zero_point`, `global_scale`), `LearnedQuantizer.base_scale`, and frozen statistical buffers
  - `None`: all non-Lignax leaves (and preserved `None` children)
- **`trainable_mask(model)`, `decay_mask(model, *, min_ndim: int = 2, decay_latent: bool = True)`,
  `partition(model, mask=None)`, and `combine(trainable, frozen, *rest)`:** Exempt from Whole-Node Integrity (preserving
  `None` children as `None` so both `decay_mask(params)` and the 1-arg callable `mask=lignax.decay_mask` match
  partitioned `params` treedefs for `optax.adamw`):
  - `trainable_mask`: `True` for real floating arrays whose role is not `"quant.frozen"`, `False` for all other
    non-`None` leaves. Safe drop-in filter for standalone `eqx.filter` / `eqx.partition` / Optax.
  - `decay_mask`: `False` unconditionally for `"quant.frozen"`, `"quant.scale"`, `"quant.zero_point"`, and non-floating
    non-`None` leaves regardless of tensor rank (eliminating the rank `>= 2` `keepdims=True` scale weight-decay trap
    without inverting Optax's `mask=True -> apply decay` polarity); `False` for `"latent_weight"` when
    `decay_latent=False` (ParetoQ), and `leaf.ndim >= min_ndim` (default `min_ndim=2`) for `"latent_weight"` (when
    `decay_latent=True`) and non-Lignax real floating leaves (`role is None`), decaying 2D+ weights/LoRA adapters while
    skipping 0D/1D biases and norm gains by default.
  - `partition(model, mask=None)` and `combine(trainable, frozen, *rest)`: pure-JAX PyTree partition/recombine helpers
    (reusing `paths._combine_pair`) defaulting to `trainable_mask(model)` so standalone JAX/Optax QAT loops need no
    Equinox dependency to separate trainable and frozen leaves. A custom mask may be a matching PyTree or a leaf
    predicate. `combine` takes the first non-`None` value at each position.
- **`representable_range(encoding, scale, zero_point=None, *, global_scale=None)` and
  `clip_latent(model, frozen=None, *, learned_margin_steps=0.5, return_metrics=False)`:**
  - `representable_range` returns `(lo, hi)` in float32 where `eff_scale = scale.astype(jnp.float32)` (or
    `scale.astype(jnp.float32) * global_scale.astype(jnp.float32)` for two-level encodings; `global_scale` raises
    `ValueError` unless `len(encoding.scales) == 2`), `lo = (qmin - zp) * eff_scale`, and `hi = (qmax - zp) * eff_scale`
    (omitting `zp` when `symmetric=True`). For E8M0 use the
    [two normal factors](#42-additive-extensions-on-encodingscales-and-format) when computing either endpoint.
  - `clip_latent` operates on either a combined model (`frozen=None`) or a partitioned `(trainable, frozen)` pair
    (splicing frozen quantizer fields such as `LearnedQuantizer.base_scale` or `StaticQuantizer` scales without mutating
    or returning frozen leaves), projects standalone `LearnedQuantizer` `raw_scale`/`raw_zero_point` leaves alongside
    `FakeQuantized` weights, enforces Whole-Node Integrity on the combined view, reshapes `weight` and `(lo, hi)` /
    `eff_scale` into Section 1.3's zero-copy blocked view `(..., n_blocks, block_size, ...)` for `Block` and `Block2D`
    granularities (reshaping clipped `weight` back to `weight.shape`), and clips in `weight.dtype` master precision:
    - `DynamicQuantizer`: no-op (scale derives from the weight itself).
    - `StaticQuantizer`: clips `weight` strictly to `[lo, hi]` (clamped to `[-eff_max, +eff_max]` where
      `eff_max = min(jnp.finfo(weight.dtype).max, jnp.finfo(jnp.float32).max)`). Check the rounded endpoints both in the
      decoded interval and on the quantizer's grid. Move an endpoint one representable value toward zero only if casting
      or rescaling puts it outside. For example, BF16 rounds `7 × 0.13` to `0.91015625`, which disables the clipped STE
      at a positive INT4 endpoint. `0.90625` is the adjacent interior value. Preserve exact endpoints.
    - `LearnedQuantizer`: clips `weight` to `[lo - delta_lo, hi + delta_hi]` using a dtype-ULP-floored margin beyond
      `[lo, hi]` preserving non-zero LSQ outer-tail gradients. First clamps `(lo, hi)` to `[-eff_max, +eff_max]` in
      float32 before casting to `ulp_dtype` (`jnp.float32` when `weight.dtype` is wider than 32 bits, else
      `weight.dtype`, so `jnp.nextafter` never receives `±inf` or produces `NaN` in `float16` and `float64` master
      weights retain outer-tail gradients after float32 quantization casts). Stop gradients through the discrete ULP
      distance, preserving derivatives through the continuous bounds and scale margin. Compute
      `ulp_lo = jnp.abs(lo_u - jnp.nextafter(lo_u, jnp.array(-eff_max, ulp_dtype))).astype(jnp.float32)` and
      `ulp_hi = jnp.abs(jnp.nextafter(hi_u, jnp.array(eff_max, ulp_dtype)) - hi_u).astype(jnp.float32)` (zeroing the ULP
      margin where `lo <= -eff_max` or `hi >= eff_max`), with
      `delta = jnp.maximum(learned_margin_steps * format.outer_step_width * eff_scale, 2.0 * ulp)` uniformly across
      `IntFormat`, `FloatFormat`, and `CodebookFormat`, and clamps the final `[lo - delta_lo, hi + delta_hi]` bounds to
      `[-eff_max, +eff_max]` before casting to `weight.dtype`. Also projects `raw_scale = jnp.maximum(raw_scale, eps)`
      and `raw_zero_point = jnp.clip(raw_zero_point, 0.0, 1.0)` so parameters never drift below floor or out of range.
    - When `return_metrics=True`, returns `(clipped_model, metrics)` scoped to `StaticQuantizer` and `LearnedQuantizer`
      `FakeQuantized` leaves (`global_clipped_fraction` returning `jnp.zeros((), jnp.float32)` at trace time when total
      eligible element count is `0`, while retaining `0.0` `per_leaf` entries for any 0-size eligible leaves).

**Health and grid changes.** `quantizer_health(model, frozen=None, *, partition_axes=None, include_qarray=False)` and
`quantizer_health_host(model, frozen=None, *, include_qarray=False)` share the measurements in
[`hygiene.py`](../../src/lignax/hygiene.py). Inspect standalone and wrapped static and learned quantizers. Skip dynamic
quantizers. Include frozen packed and native weights only on request.

- Report global and per-path extrema of the effective scales and a nonfinite count. For a two-level grid multiply the
  block and tensor scales before measuring. A NaN makes both extrema NaN. Infinities remain ordered extrema and count as
  nonfinite. For E8M0 reduce in unsigned byte order and propagate the invalid `0xff` to both extrema. Use integer
  ordering for device aggregation across leaves containing E8M0 so that `2**-127` survives CPU denormal handling.
- `scale_at_eps_fraction` measures `raw_scale <= eps` across learned scale elements. `saturation_fraction` measures
  latent weights at or outside the active bounds of static and learned grids. For a frozen weight count endpoint codes.
  For built-in packed tables inspect lanes directly and exclude padding. The denominator is the logical number of
  weights. A standalone quantizer has no weight denominator.
- Aggregate counts and eligible sizes before division. Empty fractions and absent extrema return zero. The device
  variant supports JIT and named-axis reductions. Select axes that actually partition the measured data. Reducing over
  replicas can duplicate counts. The host variant accepts global arrays outside JAX transforms. Group by PyTree
  structure, shape, dtype and sharding, compile groups of at most 16 without stacking weights, transfer report columns
  and return Python scalars.
- `quantized_codes(model, frozen=None)` returns unpacked codes by path for `QArray` and `FakeQuantized`. Use nearest
  rounding for stochastic fake quantizers. `grid_flip_fraction(before, after, frozen=None, *, partition_axes=None)`
  accepts models or code dictionaries with identical keys, shapes and dtypes. It reports `global_flip_fraction` and each
  path's fraction, summing counts across named axes if requested. A change in scale with unchanged codes is invisible to
  this metric.

**Signal-to-quantization-noise ratio.** `quantization_snr(float_model, q_model)` requires complete trees. Every
quantized weight needs a real floating reference at the same path and logical shape. Reconstruct in FP32, using nearest
rounding for stochastic fake quantizers and the actual stored codes for `QArray`. Use `lignax.strip(trained)` as the
reference to isolate the error of quantizing the current latent weights.

Let `signal=sum(x²)` and `noise=sum((x - reconstructed)²)`. For a nonzero reference, return
`rel_l2_error=sqrt(noise / signal)` and `sqnr_db=-20 * log10(rel_l2_error)`. Exact reconstruction gives zero relative
error and positive infinite SQNR. Zero signal and zero noise yield zero for both. Zero signal with nonzero noise yields
positive infinite error and negative infinite SQNR.

On CPU widen to FP64 before subtraction and squaring. Other backends use three FP32 sum-of-squares ranges inspired by
[Blue's method and its LAPACK implementation](https://github.com/Reference-LAPACK/lapack/blob/v3.12.1/BLAS/SRC/snrm2.f90).
Scale both operands **before** subtracting to protect opposite signs near the FP32 maximum and small normal residuals.
Combine the reduced powers and compute the ratio and decibels in FP64, then cast each result to FP32. An unrepresentable
FP32 relative error can therefore coexist with a finite SQNR. [Regression checks](../../tests/test_hygiene.py) cover
extreme values, all-zero references, host and device extrema, element-weighted statistics, padding, sharding and
partitioned updates.

- **Physical tree byte accounting (`tree_nbytes(tree, *, packed: bool | None = False) -> int` in
  [`hygiene.py`](../../src/lignax/hygiene.py)):** Accepts `None` to count each array as stored, or exact `bool` for a
  projected state. Enforces Whole-Node Integrity on Layer 2 nodes (`QArray`, `FakeQuantized`, `StaticQuantizer`,
  `LearnedQuantizer`), counts each `QArray`'s `values` bytes for the requested `packed` state (so `packed=False`
  consistently reports unpacked host bytes and `packed=True` reports packed wire bytes regardless of whether the
  `QArray` is already packed) plus the actual stored `scale`, optional `zero_point`, and optional `global_scale` buffers
  (matching `QArray.nbytes` including `vmap`/`lax.scan`-stacked layers and 0-length batch/scan axes), plus
  `math.prod(shape) * np.dtype(dtype).itemsize` across `FakeQuantized`/quantizer children and plain `jax.Array` /
  `jax.ShapeDtypeStruct` / `np.ndarray` / `np.generic` leaves (counting typed JAX PRNG keys by their backing key-data
  bytes via `leaf.nbytes` or `jax.eval_shape(jax.random.key_data, leaf)` and ignoring non-array Python leaves).

______________________________________________________________________

### Layer 4: Provisional Export Seam and Additive Extensions

#### 4.1 Provisional `jax2onnx` Lowering Seam ([`lignax.export_ops`](../../src/lignax/export_ops.py))

Status: **Provisional** — sits between Layer 1 and Layer 2 in the import DAG
(`Layer 1 <- export_ops <- Layer 2 <- Layer 3`) so imports stay strictly acyclic; signatures remain adjustable during
initial Meristax QAT/PTQ integration and freeze only after upstream `jax2onnx` PR alignment.

```python
def dequantize_linear(
    codes: Array,                    # unpacked native ml_dtypes array
    scale: Array,                    # ONNX-canonical shape: () scalar, 1D (C,), or Opset-21 block tensor
    zero_point: Array | None,        # matching codes.dtype and scale.shape, or None
    *,
    axis: int | None,                # None for tensor; single axis for 1D channel/block
    block_size: int | None,          # None for tensor/channel; int >= 2 for 1D block
    out_dtype: str,                  # canonical target floating dtype name
) -> Array: ...

def quantize_dequantize_linear(
    x: Array,                        # floating activation tensor
    scale: Array,                    # ONNX-canonical constant scale array
    zero_point: Array | None,        # constant zero_point matching code_dtype and scale.shape, or None
    *,
    qmin: float,
    qmax: float,
    code_dtype: str,                 # target ONNX code dtype (e.g. "int8", "uint8", "float8_e4m3fn")
    axis: int | None,
    block_size: int | None,
    out_dtype: str | None = None,    # canonical output float dtype (defaults to jnp.dtype(x.dtype).name)
    estimator: GradientEstimator = ste_clipped,  # training backward only; ignored by forward ONNX plugins
) -> Array: ...
```

- **Trace-time lowering modes and JAX primitives (`lowering_context`, `dequantize_linear_p`,
  `quantize_dequantize_linear_p`):** Configures lowering via a thread-safe `contextvars.ContextVar`
  `export_ops.lowering_context(mode: Literal["default", "plain_onnx", "qdq"] = "default")` (with zero runtime overhead
  under `jit`, and still supporting module-attribute lookup `export_ops.<fn>`):
  - `mode="default"`: delegates unhooked calls to Layer 1 arithmetic (`uint32` FP8/FP4 oracle and DAZ/FTZ-safe
    `float8_e8m0fnu` exponent-split decode active during JAX training/inference).
  - `mode="plain_onnx"` targets inference. Widen fixed low-precision parameters before emitting shape operations.
    `DynamicQuantizer` and static sites outside the Q/DQ subset use `_plain_fake_quant`. Reuse the unencoded
    `numerics._absmax_grid` and `numerics._minmax_grid` for dynamic activations, including affine sub-byte zero points.
    - For built-in nearest-rounded FP4 and FP8, `_plain_scaled_grid` uses powers of two and
      [ties-to-even rounding](https://onnx.ai/onnx/operators/onnx__Round.html) without tracing `BitCast` or casting the
      activation to a narrow float. Saturate out-of-range finite values, propagate NaNs and retain infinities only on
      E5M2. Compare the midpoint and both adjacent FP32 values at every code transition against native `ml_dtypes`.
    - For FP4 and NVFP4, use the same corrected FP32 division and scale association as the forward pass. FP8 with
      ordinary scales uses the rounded reciprocal. For `x=700` and scale `448` this selects E4M3FN code `1.625`. Q/DQ
      divides by the true scale and selects `1.5`. Verify each against its own rounding rule.
    - For MX, select the scale power by exact comparisons using the configured floor or ceiling rule. Preserve `0x00` as
      two normal FP32 factors (§4.2) and `0xFF` as NaN. A nonfinite peak invalidates the block under
      [OCP MX 1.1 §6.3](https://www.opencompute.org/wp-content/uploads/2026/10/OCP_MicroXcaling_Spec_v1.1.0.pdf#page=16).
      A backend that flushes subnormal inputs can still lose those inputs.
  - `mode="qdq"`: binds custom JAX primitives `dequantize_linear_p` (`"lignax.dequantize_linear"`, operands
    `(codes, scale[, zero_point])`, static params `has_zero_point`, `axis`, `block_size`, `out_dtype`) and
    `quantize_dequantize_linear_p` (`"lignax.quantize_dequantize_linear"`, operands `(x, scale[, zero_point])`, static
    params `has_zero_point`, `qmin`, `qmax`, `code_dtype`, `axis`, `block_size`, `out_dtype`) with `def_impl`,
    `def_abstract_eval`, MLIR lowering, and `batching.primitive_batchers` (shifting `axis` on unbatched
    `scale`/`zero_point` as `axis + 1 if x_bdim <= axis else axis` and raising `ValueError` on mapped
    `scale`/`zero_point`). Fails closed (`ValueError`) on ineligible encodings, untraced nonempty unpacked weight codes,
    `DynamicQuantizer`, and `LearnedQuantizer`. These inference primitives have no differentiation rules.
  - Unknown `mode` values raise `ValueError`.
- **ONNX-exportable subset and lowering rules (`onnx_lowering_params`, `to_onnx_canonical_param`, `MIN_ONNX_OPSET`):**
  - **Eligibility.** `onnx_lowering_params(encoding, ndim, *, rounding="nearest", is_activation=False, scale_ndim=None)`
    requires one FP32 or E8M0 scale level, nearest rounding, and a 2-, 4-, 8- or 16-bit integer, E2M1, E4M3FN or E5M2
    format. Both weights and static activations support a scalar `Tensor()` scale or a `Channel` scale with one retained
    axis. Only weights support `Block(axis, size, reduce_axes=())` or signed narrow integer codes. Stored narrow codes
    are already clamped. ONNX quantization would saturate activations to the full storage range.
  - **Canonical shapes.** `_prepare_onnx_lowering` also checks actual scale and zero-point shapes. A channel parameter
    of rank `s_ndim <= ndim` reduces `s_ndim - 1` axes. Squeeze only these axes, retaining a vector even when `C=1`.
    Resolve the remaining negative axis relative to the input rank. The channel dimension and grouped block axis must be
    concrete. Broadcast dimensions may be symbolic. Preserve the input rank for blocked scales. A zero point must match
    the scale shape and code dtype. The flat functions also accept a vector input with `axis=0`.
  - **Converter contract.** Emit an explicit zero of the code dtype and canonical scale shape when a symmetric grid
    omits the zero point. Perform Q/DQ arithmetic in FP32, using `precision` on `QuantizeLinear` and `output_dtype` on
    `DequantizeLinear` for E8M0 scales. Cast activations to FP32 before quantization and cast the result to the
    requested floating type after dequantization when needed.
  - **Rejected by Q/DQ.** Multi-axis channel scales, blocked scales with extra reductions, `Block2D`, multiple levels,
    E4M3FN scales, codebooks, other integer widths and non-nearest rounding fail eligibility. Plain export remains a
    separate choice. Custom inference arithmetic must be traceable by the converter.
  - **Inner `@jax.jit` trace-cache limit:** JAX's JIT cache does not key on `ContextVar` state or module globals;
    submodules compiled under `@jax.jit` or `@eqx.filter_jit` prior to entering `lowering_context(...)` reuse cached
    plain-arithmetic jaxprs unless traced inside `lowering_context(...)`.
- **Minimum ONNX opsets (`MIN_ONNX_OPSET`):** Opset 18 (`int8`/`uint8` tensor/channel), Opset 19
  (`float8_e4m3fn`/`float8_e5m2`, BF16/FP16 output), Opset 21 (`int4`/`uint4`/`int16`/`uint16` and `block_size`), Opset
  23 (`float4_e2m1fn`), Opset 24 (`float8_e8m0fnu`), Opset 25 (`int2`/`uint2`).
- **Storage and runtime checks.** Unpack checkpoint weights with `lignax.unpack_tree` before Meristax export. Meristax
  plain export widens FP32-scaled sub-byte integer codes and zero points to 8 bits on the same grid, keeps wider
  FP32-scaled integers and freezes other weights at compute precision. Direct callers can resolve weights before tracing
  for a floating deployment. Runtime support for sub-byte inputs, FP4 and E8M0 kernels varies. Validate on the actual
  provider and check the model's declared
  [ONNX IR version](https://github.com/onnx/onnx/blob/v1.22.0/onnx/onnx.proto#L101-L114) separately from the operator
  set.

#### 4.2 Additive Extensions (on `Encoding.scales` and `Format`)

**Microscaling.** The `Block2D`, E8M0, E4M3 and two-level schema slots are normative. Codebooks and 3-, 5-, 6- and 7-bit
integer formats remain provisional. `Block2D(axes=(-2, -1), sizes=(16, 16))` divides both selected dimensions by their
respective tile sizes to form the scale shape. Both dimensions must divide exactly. The
[storage presets](../../src/lignax/presets.py) are `QSpec` objects.

| Preset     | Codes               | Scale layout                                        |
| ---------- | ------------------- | --------------------------------------------------- |
| `mxfp4`    | FP4 E2M1            | E8M0 over `Block(-1, 32)`                           |
| `mxfp8`    | FP8 E4M3FN          | E8M0 over `Block(-1, 32)`                           |
| `nvfp4`    | FP4 E2M1            | E4M3FN over `Block(-1, 16)` and a tensor FP32 scale |
| `nvfp4_2d` | FP4 E2M1            | E4M3FN over `Block2D()` and a tensor FP32 scale     |
| `nf4`      | 16 codebook indices | FP32 over `Block(-1, 64)`                           |

**MX block exponents.** For a finite nonzero block peak $a$ and positive element limit $Q$, let $e$ be the shared
exponent before clipping.

- `AbsMax()` uses `"floor"`. Compute $e=\lfloor\log_2 a\rfloor-\lfloor\log_2 Q\rfloor$. The two floors are independent.
  For $a=1.875$ and $Q=448$ this selects $2^{-8}$ and can saturate the peak.
- `AbsMax(e8m0_rounding="ceil")` uses $e=\lceil\log_2(a/Q)\rceil$. This selects $2^{-7}$ for the same example. It avoids
  saturation from that exponent choice at the expense of a coarser grid. This setting controls scales. `QSpec.rounding`
  controls elements.
- Store `clip(e, -127, 127) + 127`. An all-zero **dynamic** block gets `0x00` ($2^{-127}$). There is no zero E8M0 scale.
  An all-zero **range** passed to `scales_from_range` instead uses `max(zero_fallback_scale, eps)` with a default
  fallback of one. Round that scale down or up to a power of two and clamp its exponent.
- [OCP MX v1.1, section 6.3](https://www.opencompute.org/wp-content/uploads/2026/10/OCP_MicroXcaling_Spec_v1.1.0.pdf)
  specifies a NaN scale for a block containing any NaN or infinity, including with saturating element formats.
  `_abs_for_amax` preserves this information across vectorized maxima and exponent extraction emits `0xFF`. Invalid
  input does not set the numeric scale-clamping flag.

[`_quantize_e8m0_scale_with_clamp`](../../src/lignax/numerics.py) uses binary32 exponent and significand bits. The
leading-zero count handles a subnormal peak down to $2^{-149}$ if it reaches extraction. Earlier arithmetic or
reductions may already have flushed it. For `0x00`, `_decode_e8m0_scale_parts` uses `s_hi=2**-63`, `pre_mul=2**64` and
`post_mul=2**-64`. Other codes use the widened scale and unit multipliers. Scale into grid coordinates as
`(x * pre_mul) / s_hi` and decode as `(q * s_hi) * post_mul`. This avoids dividing by a flushed subnormal scale. The
final FP32 output is still subject to the backend's subnormal arithmetic.

In `fake_quant`, `_ste_decoupled` gives the pre- and post-multiplications unit tangents around the estimator.
`quantize_raw` and plain export pass `pre_mul` into `_scale_input`. For E5M2 with a positive finite scale,
`_finite_grid_overflow` handles finite inputs that overflow either the initial multiplication or the quotient in FP32. A
signed $2^{16}$ sentinel lies outside the grid, so rounding saturates to signed 57344 and `ste_clipped` gives zero input
derivative. Substituting 57344 before the estimator would pass a derivative at the boundary. Genuine infinities keep
their signs and infinite E5M2 values when the supplied grid is valid.

**E4M3 scales.** Round positive scale values to nearest even in $[2^{-9},448]$. For a single level use $a/Q$. For the
[NVFP4 scheme](https://arxiv.org/abs/2509.25149), the inner level must be symmetric `Block` or `Block2D` E4M3FN, the
outer `ScaleLevel(Tensor(), "float32", True)`. For finite nonzero block and tensor peaks $a$ and $A$, Lignax fixes the
order of the
[two-level scaling operations](https://nvidia.github.io/TransformerEngine/features/low_precision_training/nvfp4/nvfp4.html).

1. Compute `global_scale = max(fp32(A / (Q * 448)), eps)`. Widen only the reduced peak for this quotient.
1. Compute `scale = nearest_e4m3(clip(a / fp32(Q * global_scale), 2**-9, 448))`. The denominator rounds to FP32
   **before** division. Dynamic and calibrated scales share `_two_level_grid` and `_grid_divide` to avoid moving a peak
   across a midpoint on reciprocal-multiply backends.
1. Scale each element by division through `fp32(scale * global_scale)`. Decode as `(q * scale) * global_scale`, with
   both multiplications in FP32 before casting to the output dtype.

A dynamically scaled zero tensor uses `global_scale=1`. A dynamically scaled zero block uses the minimum positive E4M3
scale. `scales_from_range` uses its floored fallback for zero tensor and block ranges. A nonfinite observation
invalidates a dynamic tensor scale, affecting every block that shares it. See [calibration](02-calibration-and-ptq.md)
for range diagnostics and [the numerical tests](../../tests/test_numerics_and_ste.py) for halfway values, adjacent FP32
values, invalids and clipped gradients.

[Compute presets](03-low-precision-compute.md) are policies for three products. They can select different defaults. The
compute MX presets use ceiling exponents, the storage presets use floor. The compute NVFP4 scale floor is
`float32.tiny / 2**-9` to keep products normal, while the storage preset uses `eps=1e-7`. Four Over Six reserves
additional headroom with a denominator of `6 * 256`.

**Codebook formats.** `CodebookFormat(name, levels)` stores a hashable tuple of 2–256 levels, finite and strictly
ascending in FP32, with a negative minimum and a positive maximum. An exact zero is optional. `outer_step_width` is the
last interval. Codes are unsigned indices, `uint4` through 16 entries and `uint8` thereafter. Nearest ties select the
even index using adjacent distances in FP32. Stochastic rounding selects the upper bracket with probability proportional
to the distance from the lower one. `encode` uses nearest, including the closest representation of zero for NaN.
`decode` indexes the FP32 table. Verify the levels and all transitions against
[the format suite](../../tests/test_formats_conformance.py).

The `nf4` table follows [QLoRA](https://arxiv.org/abs/2305.14314) and the
[bitsandbytes implementation](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.49.2/bitsandbytes/functional.py#L716-L750).
`presets.make_nf4(block_size=64, *, two_level_scale=False)` allows other block sizes. The optional two-level encoding
uses Lignax's E4M3 block scales and one FP32 outer scale. Its scale encoding and packed bytes differ from bitsandbytes
double quantization.

**Non-power-of-two integer widths.** Three-bit codes live in four-bit native containers and use two four-bit lanes per
packed byte. Five- to seven-bit codes live in eight-bit containers. Each format retains its own signed, unsigned or
narrow numerical limits.

______________________________________________________________________

### Consumer Integration Contracts (Boundaries Only)

- **Meristax** maps `leaf_roles` in `meristax.core.parameters._declared_tags`. Latents get `quant.latent`, frozen values
  get `buffer` and `quant.frozen`, and `quant.scale` and `quant.zero_point` are separate no-decay tags. Meristax owns
  activation sites and calibration orchestration (`ActQuantized`, `AttentionActQuant`), site-specific compute policies
  and adapter placement. The quantization object in `config.json` contains at least one of `weights`, `activations` or
  `compute`. Its safetensors loader uses `lignax.packing` for host codecs, `validate_codes_host` for native codes and
  `validate_packed_values_host` for packed buffers. Standalone Equinox callers can use `deserialise_filter_spec` for
  `.eqx` files.
- **Auxinax** selects the quantization RNG stream with `pass_quantization_key=True` in the fine-tuning step. Its
  `OptimizerBundle` accepts `project_params_fn=lignax.clip_latent` and `project_params_takes_frozen=True`. Pass the
  current frozen tree to the step so grid changes are visible without capturing it in a closure.
  `group_forces_fp32_moments` protects optimizer groups matching `quant.scale` or `quant.zero_point`. The optional
  `auxinax.integrations.lignax.LignaxQSpecCodec` adapts dynamic grids to optimizer state. Lignax imports neither
  training framework.
- **`jax2onnx`** registers `PrimitiveLeafPlugin` lowerings for `lignax.dequantize_linear` and
  `lignax.quantize_dequantize_linear`. The 0.20.0 development checkout uses `plugins/lignax/export_ops.py` and
  `plugins/_qdq_utils.py`. The PyPI wheels for 0.19.0 and [0.20.0](https://pypi.org/project/jax2onnx/0.20.0/) lack both
  plugins. Meristax can opt in to a W4 layout change for compatible linear weights with
  `profile="ort_cpu", optimize_w4=True`. That path also needs `StateInput(allow_layout_change=...)`. Keep the default
  layout unless requested and check actual operator placement with ONNX Runtime. The tested converter needs
  `onnx-ir>=1.2.0` to preserve loop-body metadata. Check both the operator set and the
  [ONNX IR version](https://github.com/onnx/onnx/blob/v1.22.0/onnx/onnx.proto#L101-L114). The candidate emits IR 10,
  while FP4, E8M0 and INT2/UINT2 first appear in IR 11, 12 and 13 respectively. Verify the graph with `expect_graph` and
  test execution and provider placement with `meristax.onnx.verify_onnx`. The
  [export guide](../how-to/storage-and-export.md#choose-how-to-trace-the-model) explains how to lift frozen weights.

## Alternatives Considered

### Alternative 1: Wrapping Qwix Instead of Writing a JAX-Only Core

- **Pros:** Reuses an existing JAX quantization implementation covering integers, FP8, MX formats, and NVFP4.
- **Cons:** Qwix registers `QArray` through Flax, pulling Flax into both Auxinax's and Meristax's dependency chains, and
  hooks into Flax module interception rather than pure PyTree rewrites.
- **Reason for Rejection:** Keeping Flax out of Auxinax and Meristax is a strict dependency boundary, and Equinox models
  are PyTrees requiring explicit plan-based transforms rather than module interception.

### Alternative 2: Placing Neural Layers, Activation Sites, and Inference Engine Profiles in Lignax

- **Pros:** Centralizes layer classes (`lignax.nn`), `acts=` activation plan rules, and ONNX/TensorRT/Qualcomm Neural
  Network (QNN) engine profiles (`export_onnx`, `verify_onnx`) inside one package.
- **Cons:** Activations are not PyTree leaves, so Lignax cannot validate activation site names or catch dead `acts=`
  rules; engine profiles pull ONNX Runtime and TensorRT dependencies that Auxinax does not use.
- **Reason for Rejection:** Violates the two-consumer ownership rule; capabilities tied to layer topology or export
  runtimes remain in Meristax.

### Alternative 3: Placing EMA Observer Leaves (`reap`) and Optimizer-State Codecs (`Split`/`Companded`) in Lignax

- **Pros:** Provides built-in running-statistics observers and compressed optimizer-state storage inside the core
  library.
- **Cons:** Stateful `reap` hooks lack a pure-JAX mechanism under `vmap` and `lax.scan` (whereas Auxinax carries
  non-optimized model state and Meristax owns `StatePolicy`), and `Split`/`Companded` are Auxinax-only optimizer codecs
  with shard-aware codebook IDs.
- **Reason for Rejection:** Violates the two-consumer ownership rule; running-statistics state management stays in
  Meristax/Auxinax and optimizer codecs remain in Auxinax.

### Alternative 4: Global Registries for Training-Time Protocols and String DSL Rules (`"int4/channel"`)

- **Pros:** Allows string-name registration for range estimators, gradient estimators, and PTQ algorithms, and makes
  plan specifications terser (`"int4/channel"`).
- **Cons:** Training-time protocols are reconstructed from Python code and need no checkpoint lookup registry, while
  string rule syntax introduces a separate parser and grammar to maintain.
- **Reason for Rejection:** Only `Format` requires a serialization registry; plans accept typed `QSpec` and preset
  objects directly.

### Alternative 5: Hidden `backend="auto"` Fallback Dispatch

- **Pros:** Automatically degrades to software emulation when native hardware quantization kernels are unavailable.
- **Cons:** Global warn-once mutable state obscures which execution path ran and masks silent performance or numerical
  regressions in CI.
- **Reason for Rejection:** Backend selection must remain explicit so execution semantics are deterministic and
  auditable.

### Alternative 6: Single Flat `QSpec` Holding Storage Layout and Training Protocols

- **Pros:** Eliminates one descriptor class between `Format` and `QSpec`.
- **Cons:** Prevents JSON serialization without registries for range/gradient estimators, breaks PyTree hashability if
  scale arrays live in `range=fixed(...)`, and invalidates checkpoint fingerprints and `jax.jit` caches when only
  training hyperparameters change.
- **Reason for Rejection:** Separating pure JSON-serializable `Encoding` from runtime `QSpec` prevents serialization
  failure, JIT cache churn, and fingerprint drift.

### Alternative 7: Kept-Axes `Channel(axes)` Convention

- **Pros:** Mirrors unbatched PyTorch/ONNX conventions such as `Channel(0)`.
- **Cons:** Inverted relative to `Block(axis, size)`, silently pools scales across stacked `lax.scan` leading axes, and
  causes 9x scale expansion on 4D Conv blocks.
- **Reason for Rejection:** Reduction-oriented negative-from-right axes keep leading batch and scan dimensions
  independent by construction.

### Alternative 8: ONNX Opset 21 Masked Partial Edge Blocks in Initial Scope

- **Pros:** Supports arbitrary non-divisible dimensions (e.g., ViT input channels `3`, head `1000`) with ONNX Opset 21
  block parity.
- **Cons:** Requires validity-mask plumbing across every Design 01 range estimator and
  [Design 02](./02-calibration-and-ptq.md) calibrator/GPTQ block loop for layers typically skipped in quantization
  plans.
- **Reason for Rejection:** Strict block divisibility keeps initial Design 01 and Design 02 math minimal while leaving
  masked partial blocks as an additive future enhancement.

### Alternative 9: Context-Dependent Signed `narrow` Bounds and Symmetric Unsigned `uint*` Formats

- **Pros:** Context-dependent `narrow` gives balanced weights automatically under `symmetric=True`, and centered `uint*`
  maps directly to QNN `zp=128`.
- **Cons:** Coupling `narrow` to `ScaleLevel.symmetric` risks ONNX activation fusion regressions on bare `INT8` ranges;
  centered `uint*` breaks the `symmetric=True <=> zero_point is None` invariant while zero-anchored `uint*` silently
  clips negative values.
- **Reason for Rejection:** Explicit `narrow` ownership on `Format` and rejecting `uint*` with `symmetric=True` keep
  format bounds and zero-point presence invariant.

### Alternative 10: All-Integer `lax.bitcast_convert_type` Containers on `QArray`

- **Pros:** Storing FP8 codes (`uint8`) and float scales (`uint32`/`uint16`) as integer bit patterns makes
  `eqx.is_inexact_array` structurally `False` on every `QArray` leaf and avoids 1-byte `ml_dtypes` `.npy` load crashes
  without a helper.
- **Cons:** `jax2onnx` lowers `lax.bitcast_convert_type` to ONNX `BitCast`, which requires opset 26 and raises
  `NotImplementedError` across ONNX opsets 18–25.
- **Reason for Rejection:** Incompatible with ONNX opsets 18–25; replaced by live native `ml_dtypes`, `stop_gradient`,
  `trainable_mask`, checkpoint `pack()`/`unpack()`, and `deserialise_filter_spec`.

### Alternative 11: Always In-Memory `uint8` Sub-Byte Lane Packing and Static `logical_shape` Metadata

- **Pros:** Packs two 4-bit or four 2-bit codes into each full byte without a separate packing call.
- **Cons:** Turns plugin-less ONNX export for `int4` into bitwise shift/mask unpack graphs instead of `INT4`
  initializers, breaks `to_onnx(..., state=...)` unless callers unpack manually, forces `jax2onnx` plugins to duplicate
  bit-packing logic, and static `logical_shape` in `aux_data` fails under `jax.vmap` and `lax.scan`.
- **Reason for Rejection:** Live `QArray` stores native `ml_dtypes` (delegating sub-byte HBM layout to XLA backends that
  support it and keeping ONNX initializers typed), while `uint8` packing lives at the explicit `pack()`/`unpack()`
  checkpoint boundary via leading-axis-invariant `pad_last: int`.

### Alternative 12: Relying on Documentation Instead of Structural Safeguards and Plain-Primitive `aux_data`

- **Pros:** Avoids shipping `leaf_roles`/`trainable_mask`/`decay_mask` helpers and permits Python `Enum`/`StrEnum`
  fields inside descriptors.
- **Cons:** Under naive `eqx.is_inexact_array`, AdamW decays frozen `QArray.scale` at zero gradient, allocates 2x FP32
  moments, breaks Meristax regularization/merging, and triggers `TypePromotionError` in Auxinax when FP8 enters
  trainable leaves; separately, while Auxinax Spec `01` subsequently added `enum.Enum` encoding to `encode_static`,
  earlier Auxinax fingerprinters rejected any `Enum` or non-`@dataclass` in PyTree `aux_data` and Lignax continues
  avoiding `Enum` in PyTree `aux_data` for simplicity and cross-version stability.
- **Reason for Rejection:** Silent model corruption and Auxinax runtime failures require structural guards
  (`stop_gradient`, `trainable_mask`/`decay_mask`, and frozen `@dataclass` nodes with plain-primitive `aux_data`).

### Alternative 13: `log_scale`, `softplus + eps`, or Direct Unnormalized Linear `scale` on `LearnedQuantizer`

- **Pros:** `exp(log_scale)` guarantees positivity without clamping; unnormalized linear `scale` avoids storing a frozen
  `base_scale` leaf.
- **Cons:** `max(exp(log_scale), eps)` locks at zero gradient below `eps`, overflows above `88.7`, and distorts LSQ
  gradients by a factor of `scale`; `softplus` attenuates gradients at small scales (`1e-4`); and unnormalized linear
  `scale` forces one learning rate across orders-of-magnitude per-layer scale differences under SGD.
- **Reason for Rejection:** Normalized linear $s = s_0 \cdot u$ behind `.scale()` with an inward-passing lower-bound STE
  keeps scales positive, layer-uniform, and aligned with linear LSQ dynamics.

### Alternative 14: Frozen/Disallowed Learned `zero_point` and Uniform `eps` Zero-Tensor Fallback

- **Pros:** Freezing or banning learned `zero_point` avoids a second trainable parameter group; continuous
  `max(raw_scale, eps)` avoids a zero discontinuity.
- **Cons:** A fixed zero point limits adaptation on asymmetric or unsigned grids. Clamping all-zero tensors to
  `eps = 1e-7` traps zero-initialized weights under `ste_clipped`/`clip_latent`, whereas a fixed `1.0` scale on
  `LearnedQuantizer` creates a `[-0.5, +0.5]` deadzone.
- **Reason for Rejection:** Asymmetric `LearnedQuantizer` supports inward-STE-bounded `raw_zero_point`. Ordinary dynamic
  FP32 scales use one for all-zero tensors. `LearnedQuantizer.init` uses `zero_init_scale` (`1e-2` default) with
  centered asymmetric `zp_init`.

### Alternative 15: Silent No-Op `clip_latent(include_learned=False)` and Unfloored `learned_margin=0.5`

- **Pros:** Avoids touching LSQ outer-tail gradients by skipping learned ranges unless opted in.
- **Cons:** Because `DynamicQuantizer` is a no-op for clipping, skipping learned ranges turns `clip_latent(model)` into
  a silent no-op for both primary QAT modes; without a `>= 2 * ULP` floor, a `0.5`-step margin collapses onto `s * qmax`
  under BF16 rounding for `int8` (`qmax=127`), zeroing LSQ scale growth.
- **Reason for Rejection:** `clip_latent` operates on both static and learned ranges using a dtype-ULP-floored,
  finite-clamped margin built on `format.outer_step_width`.

### Alternative 16: Flat-Map-Only Plans and Post-Hoc `KeyPath` Replay

- **Pros:** Eliminates the recursive PyTree walker (~150 lines) and reuses JAX's flat leaf iterator via
  `getattr`/`__getitem__`.
- **Cons:** Flat-map-only plans degrade standalone JAX usability, and post-hoc `KeyPath` replay fails on
  `FlattenedIndexKey` containers and nested wrappers (`LoRALinear(base=Linear)`).
- **Reason for Rejection:** Recursive single-level PyTree walking with declarative predicates supports standalone JAX,
  `FlattenedIndexKey` containers, and nested wrappers uniformly.

### Alternative 17: Python `hash(path)` PRNG Derivation and Duplicated Template Formulas

- **Pros:** Avoids `hashlib.blake2b` calls and avoids sharing layout math with `quantize()`.
- **Cons:** Python `hash()` varies across processes (`PYTHONHASHSEED`) and 32-bit hashes suffer birthday collisions near
  ~65K leaves; separate hand-written template/bit formulas drift from `quantize()` and `pack()`, whereas uncached
  per-leaf `jax.eval_shape(quantize)` adds seconds of CPU trace overhead on large unstacked PyTrees.
- **Reason for Rejection:** 64-bit `blake2b` path hashing with explicit `layer_index`/`partition_axes` folding
  guarantees cross-process determinism, and a single shared pure-Python `encoding.layout(...)` (conformance-tested
  against `jax.eval_shape(quantize)`) eliminates both drift and JAX trace overhead.

### Alternative 18: Shipping `grids()`/`grid_bound` in Design 01

- **Pros:** Locks Auxinax grid-rounding contracts immediately.
- **Cons:** No consumer exists before Auxinax implements grid-aware parameter storage, and combined-model data flow
  remains unsettled.
- **Reason for Rejection:** Deferred until Auxinax's grid-aware storage work; Design 01 exposes `round_to` and
  `representable_range` only.

### Alternative 19: Bind Custom Primitives in Every Lowering Mode

- **Pros.** A primitive makes the boundary visible in a JAX trace.
- **Cons.** Unconditional binding would require differentiation rules on the training path and a plugin for every
  exporter. The JIT cache can still reuse a trace prepared in a different mode.
- **Decision.** Bind the two primitives only during `"qdq"` tracing. Keep module-attribute lookup and a thread-local
  lowering context so ordinary JAX training and plugin-free inference retain their own arithmetic.

### Alternative 20: Freezing `jax2onnx` Signatures Around Packed `QArray`s

- **Pros:** Locks `jax2onnx` plugin signatures immediately around Lignax's storage container.
- **Cons:** Couples upstream converter code to Lignax's bit-packing and PyTree internals before QAT/PTQ integration
  completes.
- **Reason for Rejection:** `lignax.export_ops` exposes flat unpacked array-level functions kept provisional until
  export integration aligns upstream.

### Alternative 21: Splitting Design 01 into `01a`/`01b` or Cutting to an Integer-Only Spec

- **Pros:** Separating plan APIs from numerics isolates churn; cutting to integers reduces initial code volume.
- **Cons:** Splitting expands the three-design [SITEMAP.md](./SITEMAP.md) and separates node definitions from the
  lifecycle transforms that construct them; an integer-only spec forces a schema rewrite when FP8/FP4 and multi-level
  `Encoding.scales` arrive.
- **Reason for Rejection:** One `01-core-spine.md` document with four acyclic internal layers keeps the unified
  `Encoding` schema intact while marking Layer 4 provisional until validated.

______________________________________________________________________

## Risks & Mitigations

- **Checkpoint and metadata deserialization security:**

  - *Risk:* Loading untrusted `.npy` checkpoints via `numpy.load` risks arbitrary code execution via `pickle`; loading
    untrusted `PlanManifest` or `QuantPlan` JSON could trigger arbitrary module imports via `type_qualname` or memory
    exhaustion via huge codebooks; seven 1-byte `ml_dtypes` share `.npy` descriptor `<V1`, allowing silent dtype
    reinterpretation if a checkpoint and manifest mismatch.
  - *Mitigation:* `deserialise_filter_spec` parses custom 1-byte `ml_dtypes` via a direct `.npy` header reader
    (`numpy.lib.format.read_magic` + v1 `<H` / v2–v3 `<I` `header_len <= 65536` check prior to `f.read(header_len)` +
    `ast.literal_eval` + single-buffer `uint8` `readinto` + `.view(x.dtype)`, zero `pickle`) and passes
    `allow_pickle=False` to all `jnp.load`/`np.load` fallback calls. `QuantPlan.from_dict()` matches `type_qualname`
    strictly against ancestor MRO strings with zero dynamic `importlib` calls; `PlanManifest.from_dict()` and
    `QuantPlan.from_dict()` enforce explicit payload bounds (max `100_000` manifest entries, `1_000` plan rules,
    predicate nesting depth `32`, `256` codebook levels). `lignax.formats.register` is explicitly a trusted-caller API.
    Loaders pass `checkpoint_manifest=` to `verify_plan_compatibility` to verify fingerprint agreement prior to calling
    `deserialise_filter_spec`.

- **Large unstacked PyTrees.** Per-leaf tracing during checkpoint inspection can dominate CPU time. Use
  `Encoding.layout` for converted templates and byte estimates and memoize `jax.eval_shape` by signature within each
  `prepared_template` call. Check shapes against abstract execution and measure host latency on representative model
  trees. Cost depends on both leaf count and selector complexity.

- **Rounding differences.** An optimizer that substitutes a reciprocal can move an input across a half-integer boundary.
  Compare the midpoint and its two neighboring FP32 values with
  [the grid rules](#13-grid-arithmetic-rounding-and-gradients). Check eager, JIT and target runtime behavior. Record
  intentional FP8 differences between arithmetic inference and direct ONNX Q/DQ division.

- **`export_ops` inner-`@jax.jit` trace-cache bypass and upstream `jax2onnx` drift:**

  - *Risk:* JAX's JIT cache does not key on `ContextVar` state or module globals, so any submodule already compiled
    under `@jax.jit` or `@eqx.filter_jit` before entering `lowering_context(...)` silently replays its cached
    plain-arithmetic jaxpr; additionally, upstream `jax2onnx` plugin conventions may evolve.
  - *Mitigation:* Keep `lignax.export_ops` free of import-time `@jax.jit`, require export tracing to wrap the outermost
    jitted entry point inside `lowering_context(...)`, validate exported graphs with `expect_graph` assertions for zero
    unlowered eligible quantizers, and keep the Q/DQ boundary provisional until upstream `jax2onnx` alignment.

- **Distributed `shard_map` replicated-axis divergence and packed `axis=-1` sharding:**

  - *Risk:* Passing a replicated mesh axis (e.g., tensor-parallel axis on a replicated weight) in `partition_axes` folds
    distinct `axis_index` values per rank, causing silent cross-rank divergence; separately, sharding a `packed=True`
    `QArray` with `pad_last > 0` along `axis == -1` cannot be detected from local shard shapes inside `shard_map`.
  - *Mitigation:* Reject bare `str` `partition_axes` with `TypeError`, document that GSPMD (`jax.jit` + `NamedSharding`)
    keeps `partition_axes=None`, accept a per-leaf `(canonical_path, weight) -> tuple[str, ...]` selector for hybrid
    FSDP+TP subtrees, and provide host-side `validate_sharding(tree, shardings, *, mesh=None)` to reject `packed=True` +
    `pad_last > 0` (or non-divisible packed shard width) on sharded `axis == -1` prior to `shard_map`.

______________________________________________________________________

## Open Questions

- **Upstream plugin adoption.** Which published `jax2onnx` release supports both primitive names and the state contract?
  Keep the lowering API provisional until the release passes §4.1. The JAX training and storage contracts are
  independent of this integration.

______________________________________________________________________

## Non-Functional Requirements

- **Memory and performance.**

  - Keep the integer-ALU FP8/FP4 reference for host and device parity. Qualify any direct narrow cast separately against
    that reference under JIT, including immediate widening and signed zero.
  - `quantizer_health` and `clip_latent(..., return_metrics=True)` must work under JIT without host synchronization. For
    whole-model inspection outside transforms, check `quantizer_health_host` on repeated layouts and measure
    compilation, warm execution, transfer size and peak memory.
  - `converted_template`, `storage_bits` and `explain` with declarative rules and `check_values=False` require neither
    device data nor per-leaf JAX traces. `prepared_template` traces once per unique signature within a call.
  - In [the memory test](../../tests/test_plans_and_lifecycle.py), compare
    `compiled.memory_analysis().temp_size_in_bytes` for the same eight 512-wide linear layers with frozen INT4 weights
    and rank-eight adapters. Scoped `resolve` under `jax.checkpoint` should reduce compiler temporaries in
    `value_and_grad`. Verify actual allocator peaks separately on each target device.

- **Determinism and numerical reproducibility.**

  - Test stochastic replay with a fixed key, algorithm, shape, canonical path, layer index and partitioning. Include
    distinct-layer and replicated-axis controls.
  - Compare nearest rounding on supported full-range integer grids against the FP32 ONNX reference with
    `--xla_cpu_enable_fast_math=false`. For valid finite grids, compare fake and stored reconstruction using identical
    parameters and keys in eager and JIT execution. Exercise the exceptional-value rules separately.

- **Persistence, Compatibility, and Rollout Safety:**

  - `GetAttrKey` field names on Layer 2 nodes, `Encoding`-determined child presence, and the LSB-first
    `pack()`/`unpack()` byte layout are versioned wire contracts that must be covered by golden byte-vector regression
    tests.
  - `PlanManifest` JSON must maintain `"schema_version": 1`, deterministic canonical `"sha256:..."` fingerprinting (over
    `(schema_version, entries)` excluding `lignax_version`), and fail-closed deserialization on unknown versions, keys,
    or unregistered formats.
  - Layer 4.1 `lignax.export_ops` signatures, codebooks and 3-, 5-, 6- and 7-bit integer formats remain provisional.
    Validate converter and runtime support independently of wire compatibility.

______________________________________________________________________

## Additional Resources

- [A White Paper on Neural Network Quantization](https://arxiv.org/abs/2106.08295) gives the affine grid and
  range-selection background. Match the signed range and zero-point convention before comparing codes.
- [Bengio et al.](https://arxiv.org/abs/1308.3432) describe the straight-through estimator. The clipped tangent and the
  treatment of saturation boundaries are explicit Lignax choices.
- Compare [LSQ](https://arxiv.org/abs/1902.08153), [LSQ+](https://arxiv.org/abs/2004.09576) and this
  [PyTorch implementation](https://github.com/DeadAt0m/LSQFakeQuantize-PyTorch) at the level of the step and offset
  gradients. Account for the parameterization of the stored scale.
- [TorchAO QAT](https://docs.pytorch.org/ao/stable/workflows/qat.html) provides a prepare, train and convert workflow
  for comparison. Check fixed codes and converted outputs separately.
- [FBGEMM](https://github.com/pytorch/FBGEMM) is an embedding lookup comparator. Use Lignax's byte vectors for row
  padding, lane order and scale storage.

______________________________________________________________________

## Future Improvements

- **Weight reversals during QAT.** `grid_flip_fraction` compares two snapshots. It cannot distinguish an isolated jump
  from repeated reversals. [Nagel et al.](https://arxiv.org/abs/2203.11086) studied dampening and iterative freezing
  ([code](https://github.com/Qualcomm-AI-research/oscillations-qat)).
  [TetraJet-v2](https://proceedings.mlr.press/v306/chen26cl.html) proposed
  [OsciReset](https://github.com/thu-ml/TetraJet-v2-NVFP4Training), while
  [Wenshøj et al.](https://arxiv.org/abs/2502.00490) found benefits from oscillations
  ([code](https://github.com/saintslab/osc_reg)). First sample post-cast codes after accepted updates without changing
  model or optimizer state. Replay repeated reversals, a single jump and a constant sequence. Consider an Auxinax
  intervention only where reversals predict degradation and converted quality improves at equal training time. Measure
  history bytes and verify that optimizer resets and checkpoint recovery respect the storage codec.
- **Binary and ternary kernels and tighter packing.** [Binary weights](https://arxiv.org/abs/1609.07061)
  ([BinaryNet](https://github.com/itayhubara/BinaryNet)) use two signs. [BitNet b1.58](https://arxiv.org/abs/2402.17764)
  ([kernels](https://github.com/microsoft/BitNet)) also permits zero. Lignax already represents ternary codes in INT2
  lanes and packs three-bit codes in nibbles. Require a model and target kernel before adding scalar formats or dense
  odd-width packing. Exhaustively check codes across byte boundaries and padding rules. Compare physical bytes, unpack
  bandwidth and throughput including tail conversion against INT2 and INT4.
- **ONNX Opset 21 masked partial edge blocks:** Relax strict `Block`/`Block2D` divisibility additively via static
  trace-time validity masks (`where=valid`, zero overhead on divisible dimensions) if non-skipped ViT layers require
  partial edge blocks.
- **Auxinax grid-bound parameter rounding contract:** Add static `grid_specs(model)` and trace-time
  `grids(model) -> BoundGrid(spec, scale)` (rejecting only LSQ's genuine $\text{round}(w/s) - w/s \equiv 0$ degeneracy)
  when Auxinax implements grid-aware parameter storage.
- **Deferred minor utilities:** `Log2Format`, additional `presets` catalog entries, `export_class(encoding, opset)`,
  `QArray` signed-to-unsigned re-encoding (for Meristax QNN profiles), `absmean` and `rms` range estimators, and
  `"noise"` rounding mode.

______________________________________________________________________

*Drafted with EGM*
