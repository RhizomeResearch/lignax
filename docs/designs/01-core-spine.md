# Design 01: Lignax Core Spine

*   **Author:** clementpoiret
*   **Status:** Approved
*   **Date:** 2026-12-05

---

## Overview

Design 01 specifies the core spine of Lignax (indexed in [SITEMAP.md](./SITEMAP.md)), a JAX-only (`jax>=0.11.1`, `ml-dtypes>=0.5.0`) quantization library with no imports of Equinox, Flax, Optax, ONNX, ONNX Runtime, or TensorRT. Lignax serves three audiences:

*   **Equimo**, which owns Equinox model definitions, activation sites, PEFT/QLoRA wrappers, checkpoint serialization, and ONNX export profiles.
*   **Rollfast**, which owns optimizers, mixed-precision training steps, stochastic rounding streams, and optimizer-state codecs.
*   **Standalone JAX and Equinox users**, plus an export lowering boundary for **`jax2onnx`** to emit ONNX `QuantizeLinear` and `DequantizeLinear` (Q/DQ) nodes.

Ownership follows one rule: Lignax keeps a capability only if both Equimo and Rollfast require it or if its numerical result must be bit-identical between them. Capabilities requiring layer topology, activation site names, inference engine profiles, or optimizer-specific state codecs remain in the consuming library.

This specification is organized into four acyclic internal layers (with import order `Layer 1 <- export_ops <- Layer 2 <- Layer 3` and two stability tiers, `Normative` for Layers 1–3 and `Provisional` for Layer 4) so shared storage schemas remain stable while external export hooks and microscaling extensions stabilize independently:

1.  **Layer 1 — Numerics, Formats, and `Encoding` (`Normative`):** Element `Format` protocol and bijective registry, pure serializable `Encoding` separated from runtime `QSpec`, negative-from-right reduced-axis granularities, float32 `round_to` / `fake_quant` / `quantize` / `dequantize` (with finite-input ONNX `"nearest"` parity), and integer-ALU FP8/FP4 emulation.
2.  **Layer 2 — Storage and QAT Nodes (`Normative`):** Frozen `@dataclass` PyTree nodes (`QArray`, `FakeQuantized`, `DynamicQuantizer`, `StaticQuantizer`, `LearnedQuantizer`), native `ml_dtypes` live storage with explicit checkpoint `pack()`/`unpack()`, a pure-JAX 1-byte `ml_dtypes` deserialization helper, `compute_dtype` preservation, and Whole-Node Integrity guards.
3.  **Layer 3 — Plans, Lifecycle, Roles, and Telemetry (`Normative`):** Authoring `QuantPlan` selectors compiled into schema-versioned `PlanManifest` JSON (and extracted via `extract_manifest`), single-pass `explain`, lifecycle transforms (`prepare`, scoped `resolve`, `convert`, `strip`), pure-Python `encoding.layout` templates and bit accounting, semantic roles/masks, ULP-safe `clip_latent`, and JIT-safe quantization telemetry.
4.  **Layer 4 — Export Seam and Additive Extensions (`Provisional`):** Flat unpacked `lignax.export_ops` lowering functions (sitting between Layer 1 and Layer 2 in the import DAG) and additive contracts on `Encoding.scales` and `Format` for `Block2D`, FP8 scale dtypes (`"float8_e8m0fnu"`, `"float8_e4m3fn"`), single-level MXFP4/MXFP8 and two-level NVFP4 scaling, `CodebookFormat`, and odd bit widths (`int3`, `int5`–`int7`).

## The Problem

Equimo and Rollfast both need low-precision quantization primitives—number grids, scaling layouts, rounding modes, fake quantization, quantized weight containers, plan application, and latent-weight clipping—with bit-exact agreement across training, post-training quantization, optimizer steps, and ONNX export. Today, no shared JAX-only core satisfies both libraries:

*   **Dependency contamination:** Existing JAX quantization libraries such as Qwix register `QArray` through Flax, pulling Flax into both Rollfast's and Equimo's dependency chains. Reimplementing grids and rounding independently in Equimo and Rollfast invites silent numerical drift.
*   **Known ecosystem failure modes when quantization is added ad hoc:**
    *   *Checkpoint deserialization crashes on 1-byte `ml_dtypes`:* `eqx.tree_serialise_leaves` writes custom 1-byte `ml_dtypes` via `.npy` headers using `descr='<V1'` (`float8_e4m3fn`, `float8_e8m0fnu`, `int4`, `uint4`, `int2`, `uint2`, `float4_e2m1fn`) and `descr='<f1'` (`float8_e5m2`). Because `jax.numpy.load` special-cases only `V2` (`bfloat16`), `<V1` returns a raw NumPy void array that fails Equinox deserialization with `RuntimeError`, while `<f1` fails directly inside `numpy.load` with `ValueError: descr is not a valid dtype descriptor: '<f1'`.
    *   *Silent training and weight decay of frozen or multi-axis scales:* JAX marks `float8_*` as inexact, so `eqx.filter(..., eqx.is_inexact_array)` treats `QArray.scale` and FP8 `QArray.values` as trainable; under AdamW, decoupled weight decay modifies frozen scales even at zero gradient and allocates 2x FP32 optimizer moments. In Equimo, leaves ending in `"scale"` with rank `>= 2` (block or keepdims per-channel scales) miss the `"vector"` exemption and decay silently. In Rollfast, leaking an FP8 leaf into trainable parameters triggers `TypePromotionError` because JAX forbids implicit `float8 -> float32` promotion.
    *   *Rollfast PyTree metadata rejection:* Rollfast's plan fingerprinter inspects static PyTree `aux_data` by exact `type()` equality (`cls in (bool, int, str)`), rejecting any `Enum`/`StrEnum`/`IntEnum`, non-`@dataclass` object, closure, or `inf`/`nan`, while its array checkpointer requires `@dataclass` PyTrees or `.tree_flatten()`.
    *   *Silent corruption under `vmap`, `lax.scan`, and `shard_map`:* Static `logical_shape` metadata breaks when leading axes are stacked or sliced; kept-axis per-channel rules pool scales silently across stacked `lax.scan` layers; calling `resolve()` at the top of a forward pass materializes 4x–8x full float HBM on scanned inference and QLoRA backward passes; and path-only PRNG keys correlate stochastic rounding noise across FSDP/TP shards and scan iterations.
    *   *Compiler and export traps:* XLA's `simplify-fp-conversions` pass can elide FP8/FP4 narrowing casts inside `jit` (diverging from reference emulation); `jax2onnx` lowers `lax.bitcast_convert_type` to ONNX `BitCast`, which requires opset 26 and raises `NotImplementedError` on opsets 18–25; and monkey-patching module attributes for `jax2onnx` is bypassed whenever callers import hook functions by value.

## Goals

*   **Pure JAX dependency boundary:** Enforce the `jax>=0.11.1` and `ml-dtypes>=0.5.0` runtime boundary with zero third-party framework or export-runtime imports.
*   **Bit-exact float32 numerics and conformance:** Compute all quantization arithmetic in float32 using `x / scale` and explicit `.astype(jnp.float32)` casts, matching ONNX `QuantizeLinear`/`DequantizeLinear` bit-for-bit on finite inputs under `"nearest"` (`jnp.rint`) rounding when `--xla_cpu_enable_fast_math=false`. Guarantee `fake_quant(x, spec) == quantize(x, spec).dequantize(x.dtype)` bit-for-bit on finite inputs across eager execution and `jax.jit`, and emulate FP8/FP4 via integer-ALU `uint32` bit manipulation so XLA cast elision cannot corrupt QAT.
*   **Strict separation of storage schema from training policy:** Separate pure, immutable, hashable, JSON-serializable `Encoding` from runtime `QSpec`, storing calibrated or fixed scales strictly as PyTree array leaves rather than in `QSpec` JSON or PyTree `aux_data`.
*   **Consumer-safe descriptors, PyTree nodes, and checkpoint persistence:**
    *   Make every static descriptor (`Format`, `ScaleLevel`, `Encoding`, `QSpec`, granularities, estimators) a frozen, hashable `@dataclass` (`eq=True`) holding plain primitives only (zero `Enum` subclasses, closures, or `inf`/`nan`).
    *   Make every Layer 2 PyTree node (`QArray`, `FakeQuantized`, `DynamicQuantizer`, `StaticQuantizer`, `LearnedQuantizer`) a frozen `@dataclass(frozen=True, eq=False)` registered via `GetAttrKey`, with plain-primitive `aux_data`, zero-validation `tree_unflatten`, no `__jax_array__`, and Whole-Node Integrity guards on numerical and lifecycle operations.
    *   Keep live `QArray.values` in native `ml_dtypes` with static `compute_dtype` and `stop_gradient` inside `dequantize`; provide explicit checkpoint `pack()`/`unpack()` (leading-axis invariant via `pad_last`) and a pure-JAX `deserialise_filter_spec` handling all eight 1-byte `ml_dtypes`.
*   **Safe QAT optimization, axis invariance, and deterministic randomness:**
    *   Model quantizers as non-nullable variants (`DynamicQuantizer`, `StaticQuantizer`, `LearnedQuantizer`) with encapsulated normalized linear scale $s = s_0 \cdot u$ using an inward-passing Straight-Through Estimator (STE), `FakeQuantized.compute_dtype` supporting FP32 master weights with BF16 compute, and dtype-ULP-floored `clip_latent` built on pure `representable_range`.
    *   Use negative-from-right reduced axes with `keepdims=True` scales so `vmap` and stacked `lax.scan` layers keep per-layer scales independent; raise `ValueError` on non-divisible block shapes and report all errors in one `explain()` pass.
    *   Derive per-node stochastic rounding keys deterministically across processes via 64-bit `blake2b` path hashing combined with explicit `layer_index` and `partition_axes` keyword arguments on `resolve` and `convert`.
*   **Auditable plans, zero-allocation templates, roles, and JIT-safe telemetry:**
    *   Provide `QuantPlan` compiling via `compile_plan` into `"schema_version": 1` JSON `PlanManifest` (with mandatory per-entry `logical_shape` and `compute_dtype`, a `"sha256:..."` fingerprint over `(schema_version, entries)` excluding `lignax_version`, and `extract_manifest` for post-training quantized models).
    *   Derive `converted_template`, `storage_bits`, and `explain` from a single pure-Python `encoding.layout` calculator (`storage_bits(enc, shape, packed=True) == q_leaf.nbytes * 8` for each `QArray` leaf in `converted_template(..., packed=True)`, zero device bytes allocated, conformance-tested against `jax.eval_shape(quantize)`), reserving memoized `jax.eval_shape` for `prepared_template`.
    *   Expose plain-string `leaf_roles`/`roles`, partition-safe `trainable_mask`/`decay_mask`, `verify_plan_compatibility(..., *, checkpoint_manifest=None)` raising `PlanCompatibilityError`, and JIT-safe `quantizer_health` metrics without host synchronization.
*   **Downstream and export readiness:** Expose external `(scale, zero_point, global_scale)` entry points, `apply_plan`, and structured `Format` capability metadata for planned sibling specifications `Design 02` and `Design 03` (to be indexed in [SITEMAP.md](./SITEMAP.md)); expose provisional flat unpacked `lignax.export_ops` with module-attribute lookup and `ContextVar` trace hooks; specify provisional Layer 4 contracts on `Encoding.scales` and `Format`.

## Non-Goals

*   **Planned sibling specs (to be indexed in [SITEMAP.md](./SITEMAP.md)):**
    *   **Design 02 (Calibration, PTQ, and Mixed-Precision Search):** Mergeable range calibrators (min-max, histogram), offline `mse`/`percentile` finalization, GPTQ/AdaRound/AWQ/bias-correction algorithms, sensitivity score tables, and knapsack allocation solvers.
    *   **Design 03 (Low-Precision Compute):** Split forward/backward compute `Policy`, native `dot_general`/`einsum` kernels (`xla_fp8`, `jax.nn.scaled_dot_general`), random Hadamard transforms, delayed-scaling amax windows, and hardware `capabilities()`.
*   **Deferred additive features (not in initial Design 01 scope):**
    *   **Rollfast grid-bound parameter rounding (`grids()`):** `grids()`, `grid_specs()`, `BoundGrid`, and `grid_bound` parameter rounding contracts are deferred until Rollfast implements grid-aware parameter storage; Design 01 provides `round_to` and `representable_range` only.
    *   **ONNX Opset 21 masked partial edge blocks:** Relaxing strict `Block`/`Block2D` divisibility via static trace-time validity masks is deferred as an additive future enhancement (see `## Future Improvements`).
*   **Permanently out of Lignax:**
    *   Neural network layer classes, activation site plans (`acts=`), and activation capture hooks (owned by Equimo).
    *   Running-statistics or EMA observer leaves (`Stat`, `observe`, `reap`, `reduce`, `apply_observations`).
    *   Inference engine profiles (`targets=`), `export_onnx`, `verify_onnx`, and ONNX/ONNX Runtime/TensorRT dependencies (owned by Equimo; Q/DQ plugins live in `jax2onnx`).
    *   PEFT/QLoRA adapter wrappers, cross-layer PTQ (equalization, SmoothQuant, AWQ folding, Conv-BN folding), and KV-cache sites (owned by Equimo).
    *   `Split` and `Companded` optimizer-state storage codecs (owned by Rollfast).
    *   Rule string DSL syntax (`"int4/channel"`), hidden `backend="auto"` dispatch, global registries for range estimators/gradient estimators/PTQ algorithms, multi-stage `ptq.quantize(algorithms=[...])` pipelines, mixed precision inside one tensor, learned bit widths, LiteRT/On-Device Machine Learning (ODML) export, and Qwix checkpoint converters.

## Critical User Journeys (CUJs)

### CUJ 1: Learned-Scale Weight QAT on an Equinox Vision Transformer (Equimo + Rollfast)

*   **Given:** A float32 Equinox Vision Transformer model, a `QuantPlan` assigning `int4_narrow` per-channel learned-scale quantization to MLP/attention linear weights (with `compute_dtype="bfloat16"` for Tensor Core matmuls over FP32 master weights) and skipping patch embeddings, norms, biases, and classification head, and a Rollfast AdamW optimizer configured with a separate no-decay learning rate group for `"quant.scale"`.
*   **When:** The user runs `explain(model, plan)` to audit rule coverage and bit budgets, calls `qat_model = prepare(model, plan, compute_dtype="bfloat16")`, partitions trainable vs. non-trainable leaves via `trainable_mask(qat_model)`, computes `decay_mask(params)` on the partitioned trainable slice (or uses Equimo's foreign-node hook over `leaf_roles`), calls `resolve(model, key=step_key)` inside the jitted `loss_fn`, applies `clip_latent(combined_model)` in Rollfast's post-update hook, logs `quantizer_health(combined_model)` inside `jit`, and finishes with `q_model = convert(combined_model)`.
*   **Then:**
    *   `explain` catches dead rules and all non-divisible block shapes in one pass before training starts.
    *   Rollfast's plan fingerprinter accepts every `FakeQuantized` and `Quantizer` node with zero `TypeError`s; rank `>= 2` scale leaves receive zero weight decay; learned scales stay strictly positive with exact linear LSQ dynamics; and `clip_latent` bounds FP32 latent drift while preserving LSQ's outer-tail scale-growth gradient.
    *   `convert` folds normalized scale factors $s_0 \cdot u$ into positive `QArray.scale` leaves preserving `compute_dtype="bfloat16"`, and `strip(prepare(model, plan, compute_dtype="bfloat16"))` reproduces the original FP32 weights identically.

### CUJ 2: Deterministic Quantized Checkpoint Save and Shape-Only Reload

*   **Given:** A converted model containing `int4` and `float8_e4m3fn` (or `float8_e5m2`) `QArray` leaves with `compute_dtype="bfloat16"`, and its `PlanManifest` (`"schema_version": 1`, `"sha256:..."` fingerprint, `logical_shape`, and `compute_dtype`, produced by `compile_plan` or `extract_manifest`).
*   **When:** Equimo calls `pack_tree` on sub-byte `QArray`s before `eqx.tree_serialise_leaves`, writes the `PlanManifest` JSON and fingerprint into `metadata.json`, and later reloads the checkpoint into a freshly constructed default-float32 abstract model (`jax.eval_shape` / `ShapeDtypeStruct`) by running `verify_plan_compatibility(abstract_model, expected_manifest, checkpoint_manifest=checkpoint_manifest)`, building `converted_template(abstract_model, expected_manifest, packed=True)`, deserializing via `lignax.deserialise_filter_spec`, and calling `unpack_tree`.
*   **Then:**
    *   Sub-byte weights persist at packed 2x–4x reduced raw byte size without `<V1` load failures; 1-byte FP8 `QArray` leaves (`<V1` for `float8_e4m3fn` and `<f1` for `float8_e5m2`) deserialize without `RuntimeError` or `ValueError`.
    *   Template construction allocates zero device bytes, `storage_bits(..., packed=True)` matches `template.nbytes * 8`, `converted_template` preserves `compute_dtype="bfloat16"` from the manifest, incompatible model/manifest schemas raise `PlanCompatibilityError`, manifest fingerprint verification catches `<V1` format swaps (`float8_e4m3fn` vs. `float8_e8m0fnu`, `int4` vs. `uint4`) before loading, and `resolve(loaded_q_model)` matches pre-save outputs bit-for-bit in `bfloat16`.

### CUJ 3: Standalone Equinox/Optax QLoRA Fine-Tuning Over Frozen `QArray` Weights

*   **Given:** A converted model with frozen `int4` or `float8_e4m3fn` `QArray` base weights wrapped with trainable BF16 LoRA adapters, trained directly with Equinox and Optax without Equimo's fine-tuning framework.
*   **When:** The user partitions parameters via `params, static = eqx.partition(model, lignax.trainable_mask(model))`, constructs `optax.adamw(..., mask=lignax.decay_mask(params))` (or `mask=lignax.decay_mask`), runs scoped `resolve(block, key=step_key, layer_index=i)` inside each `jax.checkpoint`-rematerialized block forward pass, and steps AdamW.
*   **Then:**
    *   Zero `QArray` leaves (`values`, `scale`, `zero_point`, `global_scale`) enter optimizer state or receive gradients or weight decay (even if a caller omits `trainable_mask`, `stop_gradient` in `dequantize` blocks gradients into `QArray`); `decay_mask(params)` applies weight decay to 2D+ LoRA weights while skipping 0D/1D biases/norms and aligning with `params`'s PyTree structure without `PartitionedNodeError`.
    *   Unstacked rematerialized blocks receive independent stochastic keys via `layer_index=i`, and `compiled.memory_analysis()` confirms base weights are rematerialized per block rather than held uncompressed across all layers simultaneously during `value_and_grad`.

### CUJ 4: Stacked `lax.scan` Layers and Sharded Stochastic Rounding

*   **Given:** A model whose $L$ transformer blocks are stacked along leading axis `0` (weight shape `(L, out, in)`) and sharded across FSDP/tensor-parallel devices via `shard_map`, using negative-from-right reduced-axis quantization (`reduce_axes=(-1,)`) and stochastic rounding.
*   **When:** The user runs `prepare` / `converted_template` on the stacked model and calls `resolve(layer, key=step_key, layer_index=idx, partition_axes=...)` inside `lax.scan`, passing only the sharded axis names (or a per-leaf `(path, leaf) -> tuple[str, ...]` selector when FSDP-sharded and TP-replicated leaves coexist).
*   **Then:**
    *   Scales remain independent per layer $L$ and per output channel `out` (`scale.shape == (L, out, 1)` stacked, `(out, 1)` inside the scan body); `pack()`/`unpack()` preserves leading axes via `pad_last: int` without failing under `vmap` or `lax.scan`.
    *   Each layer and each sharded parameter slice receives independent, cross-process deterministic stochastic rounding noise derived via 64-bit `blake2b` path hashing, while replicated devices stay bit-identical.

### CUJ 5: ONNX Export via `jax2onnx` (Plain Arithmetic and Hooked Q/DQ Lowering)

*   **Given:** A converted model holding live native `ml_dtypes` `QArray` leaves (`int8`, `int4`, or `float8_e4m3fn`) and static-range activation quantization sites calling `lignax.export_ops.quantize_dequantize_linear` (including via `from lignax.export_ops import ...`).
*   **When:** The user exports via `jax2onnx.to_onnx` at the format's minimum opset (18/19/21/23), first without a `jax2onnx` plugin (wrapping static FP8 sites in `lignax.export_ops.lowering_context(mode="plain_onnx")`) and later with the Q/DQ plugin active via `lignax.export_ops.lowering_context(...)` or `MonkeyPatchSpec` (including dynamic weight inputs via `to_onnx(..., state=...)`).
*   **Then:**
    *   Without plugins, `to_onnx` exports typed ONNX initializers (`INT8`, `INT4`, `FLOAT8E4M3FN`) and float32 arithmetic with zero bitwise unpack chains and zero opset-26 `BitCast` ops, matching JAX numerically on ONNX Runtime CPU.
    *   With the lowering hook active, every export-eligible weight dequantizer and static activation site emits `DequantizeLinear` / `QuantizeLinear` nodes regardless of how callers imported the function, and post-export graph checks confirm no eligible quantizers fell back to unfused float arithmetic.

## Technical Plan (Architecture)

### System Layering and Boundaries

Lignax separates its **import DAG** (`Layer 1 <- export_ops <- Layer 2 <- Layer 3`) from its **stability tier** (`Normative` Layers 1–3 vs. `Provisional` Layer 4). Higher modules import lower modules only, keeping Python imports strictly acyclic and preserving the pure-JAX runtime boundary declared in Overview:

```text
+-----------------------------------------------------------------------------+
| External Consumers                                                          |
|  Equimo (models, activation sites, PEFT, checkpoints, ONNX profiles)        |
|  Rollfast (optimizers, mixed-precision steps, post-update hook, telemetry)  |
|  jax2onnx (Q/DQ plugins) | Design 02 (PTQ/MPQ) | Design 03 (Low-Prec Comp.) |
+-----------------------------------------------------------------------------+
          |                              |                           |
          v                              v                           v
+-----------------------------------------------------------------------------+
| Layer 3 (Normative): Plans, Lifecycle, Roles & Telemetry                    |
|  Canonical path codec, QuantPlan -> compile_plan -> PlanManifest JSON       |
|  extract_manifest, explain, apply_plan, prepare, scoped resolve, convert    |
|  strict strip, converted_template & prepared_template, compatibility        |
|  leaf_roles, roles, trainable_mask, decay_mask, clip_latent, health         |
+-----------------------------------------------------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------------+
| Layer 2 (Normative): Storage & QAT PyTree Nodes                             |
|  QArray (native ml_dtypes, compute_dtype, nbytes, stop_gradient), quantize  |
|  pack / unpack (uint8 last-axis lanes, pad_last), validate_sharding         |
|  1-byte ml_dtypes deserialise_filter_spec                                   |
|  FakeQuantized (weight, quantizer, compute_dtype)                           |
|  DynamicQuantizer | StaticQuantizer | LearnedQuantizer                      |
|  Frozen @dataclass + GetAttrKey + plain aux_data + Whole-Node Integrity     |
+-----------------------------------------------------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------------+
| Layer 4.1 (Provisional, Import Slot 1.5): Export Lowering Seam              |
|  lignax.export_ops (dequantize_linear, quantize_dequantize_linear,          |
|  ContextVar lowering_context with mode="default" | "plain_onnx")            |
+-----------------------------------------------------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------------+
| Layer 1 (Normative): Numerics, Formats & Encoding                           |
|  Format protocol & bijective registry (IntFormat, FloatFormat)              |
|  Encoding(format, scales), Encoding.layout, storage_bits vs. runtime QSpec  |
|  Negative-from-right reduced axes (Tensor, Channel, Block 1D), presets      |
|  round_to, STE, representable_range, fake_quant, quantize_raw, dequantize   |
|  Integer-ALU IEEE-754 bit-manipulation oracle for FP8/FP4 emulation         |
|                                                                             |
|  + Layer 4.2 Additive Extensions (Provisional, on Layer 1/2 schema slots):  |
|    Block2D, float8_e8m0fnu/float8_e4m3fn scales, MX/NVFP4,                  |
|    CodebookFormat, odd integer bit widths                                   |
+-----------------------------------------------------------------------------+
```

---

### Layer 1: Numerics, Formats, `Encoding`, and `QSpec`

Status: **Normative** — public descriptors, format semantics, and float32 arithmetic contracts in Layer 1 freeze with Design 01.

#### 1.1 `Format` Protocol and Bijective Registry

A `Format` describes strictly a scalar element grid: what finite values exist, its storage dtype, whether it supports an additive zero point, its outermost grid interval, and element-level encode/decode/quantization rules. Every `Format` implementation is a frozen `@dataclass` (`eq=True`, immutable, value-hashable, no JAX arrays, no `Enum`s) so it is valid as PyTree `aux_data` and JSON-serializable.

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

*   **`quantize_elements` zero-point boundary:** `Format.quantize_elements` operates strictly on unshifted `x_scaled = x_f32 / scale` with no `zero_point` parameter (keeping `Format` independent of `ScaleLevel` affine offsets). Affine `+ zero_point` ordering lives exclusively in Layer 1 `numerics.py` (Section 1.3), which restricts non-`None` zero points to `format.supports_zero_point == True` integer grids and always rounds `x_f32 / scale` **before** adding `zero_point`.
*   **`encode` overflow and non-finite handling:** Before casting to `ml_dtypes`, `FloatFormat.encode` clamps all non-`NaN` values (`±Inf` included, via `jnp.where(v > qmax, qmax, jnp.where(v < -qmax, -qmax, v))`) to `[-qmax, qmax]` when `not has_inf` (so `float8_e4m3fn` never converts overflows `> 448.0` or `±Inf` into `NaN`), clamps finite overflows `> qmax` to `±qmax` while preserving `±Inf` when `has_inf` (`float8_e5m2` saturates finite overflows to `±57344.0`), and sanitizes `NaN -> +0.0` when `not has_nan` (`fp4_e2m1fn`).

**Built-in formats (Layer 1 normative):**

| Built-in Name | Class & Parameters | `[qmin, qmax]` | `outer_step_width` | `native_dtype` | `supports_zero_point` | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `"int2"` | `IntFormat(2, signed=True, narrow=False)` | `[-2, 1]` | `1.0` | `"int2"` | `True` | Full two's complement |
| `"ternary"` / `"int2_narrow"` | `IntFormat(2, signed=True, narrow=True)` | `[-1, 1]` | `1.0` | `"int2"` | `False` | Symmetric ternary `{-1, 0, 1}` |
| `"int4"` | `IntFormat(4, signed=True, narrow=False)` | `[-8, 7]` | `1.0` | `"int4"` | `True` | Full two's complement |
| `"int4_narrow"` | `IntFormat(4, signed=True, narrow=True)` | `[-7, 7]` | `1.0` | `"int4"` | `True` | Balanced symmetric QAT weight range |
| `"int8"` | `IntFormat(8, signed=True, narrow=False)` | `[-128, 127]` | `1.0` | `"int8"` | `True` | Bare ONNX `QuantizeLinear` range |
| `"int8_narrow"` | `IntFormat(8, signed=True, narrow=True)` | `[-127, 127]` | `1.0` | `"int8"` | `True` | TensorRT/QAT symmetric weight range |
| `"int16"` / `"int16_narrow"` | `IntFormat(16, signed=True, narrow=...)` | `[-32768, 32767]` / `[-32767, 32767]` | `1.0` | `"int16"` | `True` | 16-bit integer |
| `"uint2"`, `"uint4"`, `"uint8"`, `"uint16"` | `IntFormat(b, signed=False, narrow=False)` | `[0, 2^b - 1]` | `1.0` | `"uint2"`..`"uint16"` | `True` | `narrow=True` raises `ValueError` |
| `"fp8_e4m3fn"` | `FloatFormat("fp8_e4m3fn", e=4, m=3, bias=7, has_inf=False, has_nan=True)` | `[-448.0, 448.0]` | `32.0` | `"float8_e4m3fn"` | `False` | OCP E4M3FN; NaN at `0x7F`/`0xFF`; no Inf |
| `"fp8_e5m2"` | `FloatFormat("fp8_e5m2", e=5, m=2, bias=15, has_inf=True, has_nan=True)` | `[-57344.0, 57344.0]` | `8192.0` | `"float8_e5m2"` | `False` | IEEE/OCP E5M2; finite overflow saturates to `±57344.0` |
| `"fp4_e2m1fn"` | `FloatFormat("fp4_e2m1fn", e=2, m=1, bias=1, has_inf=False, has_nan=False)` | `[-6.0, 6.0]` | `2.0` | `"float4_e2m1fn"` | `False` | OCP MX E2M1FN: `{±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`; no Inf/NaN |

*   **Explicit `narrow` ownership:** `IntFormat(bits, signed, narrow)` always defines one fixed `[qmin, qmax]` interval regardless of `ScaleLevel.symmetric`. Presets pick narrow formats for symmetric weights (e.g., `presets.w4_per_channel` uses `"int4_narrow"`) and full formats for fusion-safe ONNX activations (`"int8"`).
*   **Single format registry:** Lignax maintains one registry mapping canonical string aliases and parameterized descriptors (`{"kind": "int", "bits": 4, "signed": true, "narrow": true}`) to `Format` instances. Built-in names and kinds cannot be overwritten (`ValueError`). User formats register via `lignax.formats.register(kind, factory, *, aliases=())` (trusted-caller extension point) and must supply bijective `to_descriptor()` / `from_descriptor()`.

#### 1.2 Granularity, `ScaleLevel`, `Encoding`, and `QSpec`

All granularity, scaling, encoding, range-estimator, and gradient-estimator descriptors stored on `Encoding` or `QSpec` are frozen `@dataclass`es (`eq=True`) using plain primitives (`int`, `str`, `bool`, finite `float`, `tuple`) or top-level named functions (verified by exact `type()` checks rejecting `StrEnum`/`IntEnum` and `bool`-as-`int`) so they pass Rollfast's exact-type plan fingerprinter and serialize losslessly where required.

**Granularity (unified negative-from-right reduced axes):**

*   `Tensor(reduce_axes: tuple[int, ...] | None = None)`: When `reduce_axes is None`, reduces every axis of the input tensor (`scale.shape == (1,) * ndim`, or `()` for 0D scalars). When an explicit negative tuple is passed (e.g., `reduce_axes=(-2, -1)` for stacked `(L, out, in)` weights; empty `reduce_axes == ()`, duplicate axes, or raw `ax >= 0` raise `ValueError`), leading axes remain independent (`scale.shape == (L, 1, 1)`).
*   `Channel(reduce_axes: tuple[int, ...])`: Reduces the specified negative-from-right axes and keeps all remaining axes—including any leading batch or `lax.scan` layer axes—independent (`keepdims=True`). Empty `reduce_axes == ()`, duplicate axes, or raw `ax >= 0` raise `ValueError`. Convenience constructors:
    *   `per_channel_linear()` -> `Channel(reduce_axes=(-1,))` (Linear `(..., out, in)` -> `scale.shape == (..., out, 1)`).
    *   `per_channel_conv2d()` -> `Channel(reduce_axes=(-3, -2, -1))` (Conv2d `(..., out, in, kh, kw)` -> `scale.shape == (..., out, 1, 1, 1)`).
    *   `per_token()` -> `Channel(reduce_axes=(-1,))` (Tokens `(..., T, D)` -> `scale.shape == (..., T, 1)`).
*   `Block(axis: int, size: int, reduce_axes: tuple[int, ...] = ())`: Tiles negative `axis` into groups of `size` (`size >= 2`), optionally reduces additional negative axes `reduce_axes` (disjoint from `axis`, allowing 4D Conv `(..., out, in, kh, kw)` to reduce `(-2, -1)` while blocking `in` along `-3` without a 9x scale expansion), and keeps all remaining axes independent. Stored `scale.shape` equals `(*shape_with_reduced_ones_before_axis, shape[axis] // size, *shape_with_reduced_ones_after_axis)`. When `reduce_axes == ()`, this layout matches ONNX Opset 21 `block_size` directly; when `reduce_axes != ()`, export bypasses `export_ops` to float32 arithmetic.
*   **Strict divisibility and edge shapes:** If `shape[axis] % size != 0`, `size <= 1`, `axis` overlaps `reduce_axes`, `ndim` is too small for any referenced negative axis, or any reduced axis has length `0`, operations raise `ValueError` carrying leaf path (when called through tree ops), tensor shape, axis, `size`, and remainder. 0D scalars (`shape == ()`) are valid for `Tensor()` only.

**`Encoding` (pure serializable storage contract) vs. `QSpec` (runtime training contract):**

```python
@dataclass(frozen=True)
class ScaleLevel:
    granularity: Tensor | Channel | Block | Block2D
    scale_dtype: str = "float32"     # Layers 1-3: "float32"; Layer 4: "float8_e8m0fnu" | "float8_e4m3fn"
    symmetric: bool = True

@dataclass(frozen=True)
class Encoding:
    format: Format
    scales: tuple[ScaleLevel, ...]   # fine-to-coarse; Layers 1-3 enforce len == 1

@dataclass(frozen=True)
class QSpec:
    encoding: Encoding
    range: RangeEstimator            # absmax | minmax | fixed | learned(init=..., grad_scale=None, zero_init_scale=1e-2)
    rounding: str = "nearest"        # "nearest" | "stochastic" | "floor"
    estimator: GradientEstimator = ste_clipped
    eps: float = 1e-7
```

**`Encoding` validation matrix (enforced eagerly at construction with `ValueError`):**

*   `ScaleLevel.scale_dtype` outside `{"float32", "float8_e8m0fnu", "float8_e4m3fn"}` -> `ValueError`.
*   `ScaleLevel.symmetric == False` when `not format.supports_zero_point` (`FloatFormat`, `"int2_narrow"`/`"ternary"`, `CodebookFormat`) or when `ScaleLevel.scale_dtype != "float32"` -> `ValueError`.
*   `ScaleLevel.symmetric == True` when `isinstance(format, IntFormat) and not format.signed` (`uint*`) -> `ValueError`.
*   `len(scales) == 0`, `len(scales) > 2`, or invalid fine-to-coarse ordering (when `len(scales) == 2`: requiring `scales[0].granularity` in `{Block, Block2D}` with `scales[0].symmetric == True` and `scales[0].scale_dtype == "float8_e4m3fn"` for NVFP4—avoiding `"float8_e8m0fnu"` `max_fmt * 2**127` float32 overflow—and `scales[1] == ScaleLevel(Tensor(), "float32", True)`) -> `ValueError`.
*   In Layers 1–3, `len(scales) > 1` or `scale_dtype != "float32"` routes to Layer 4 provisional validation.

**`QSpec` validation rules (enforced eagerly at construction with `ValueError`):**

*   Rejects `rounding` outside `{"nearest", "stochastic", "floor"}`.
*   Rejects `range=absmax` with `symmetric=False`, `range=minmax` with `symmetric=True`, `Learned.init` outside `{None, "absmax", "minmax"}`, `Learned(init="absmax")` with `symmetric=False`, and `Learned(init="minmax")` with `symmetric=True`.
*   Rejects `estimator=ste_identity` on `Learned` scales (outer STE zeroes `d/d(scale)`).
*   Rejects `Learned` scales when `len(encoding.scales) > 1` or `encoding.scales[0].scale_dtype != "float32"` (learned QAT in Design 01 requires single-level float32 scales).
*   Rejects non-positive or non-finite `eps`, non-positive or non-finite `zero_init_scale`, `grad_scale` outside `{None, "lsq"}` or positive finite `float`, and `grad_scale="lsq"` paired with a non-`IntFormat` (explicit positive `float` multipliers remain valid for all formats).
*   Requires every custom `RangeEstimator` and `GradientEstimator` to satisfy Section 2.1's plain-primitive `@dataclass` / top-level named function `aux_data` invariant.

#### 1.3 Exact Float32 Arithmetic, Rounding, FP8/FP4 Oracle, and Gradients

All quantization arithmetic casts operands explicitly via `.astype(jnp.float32)` (no implicit promotion, since `int2`/`int4`/`float4`/`float8` forbid implicit promotion in JAX), computes in float32, and casts dequantized outputs back to the target floating dtype. Inputs must be real floating arrays (`jnp.issubdtype(x.dtype, jnp.floating)`); integer, boolean, and complex inputs raise `TypeError`.

1.  **`round_to(x: Array, mode: str, *, key: Array | None = None) -> Array`:**
    *   Raises `ValueError` if `mode` is outside `{"nearest", "stochastic", "floor"}`.
    *   `"nearest"`: `jnp.rint(x)` (IEEE-754 round-half-to-even, matching ONNX `QuantizeLinear`).
    *   `"floor"`: `jnp.floor(x)` (toward $-\infty$).
    *   `"stochastic"`: Requires `key` (`ValueError` if `key is None`). Draws uniform `u` in $[0, 1)$ without float64 promotion via `bits = jax.random.bits(key, x.shape, dtype=jnp.uint32)` and `u = (bits >> 9).astype(jnp.float32) * jnp.float32(2.0**-23)`. Computes `lo = jnp.floor(x)`, `res = lo + (u < (x.astype(jnp.float32) - lo.astype(jnp.float32))).astype(x.dtype)`, and guards non-finite inputs with `jnp.where(jnp.isfinite(x), res, x)` so `NaN`/`±Inf` never corrupt into `NaN` and output dtype matches `x.dtype` across all three modes. Passing a non-`None` `key` with `"nearest"` or `"floor"` is ignored (no error) so generic callers can thread `key` uniformly.

2.  **Dynamic Range Estimation (`absmax` and `minmax`):**
    *   `absmax` (`symmetric=True`): `amax = jnp.max(jnp.abs(x_f32), axis=r_axes, keepdims=True)`, `raw_scale = amax / jnp.float32(format.qmax)`, `scale = jnp.where(raw_scale == 0.0, jnp.float32(1.0), jnp.maximum(raw_scale, jnp.float32(eps)))`. `zero_point = None`.
    *   `minmax` (`symmetric=False`, integer formats): Zero-inclusive ONNX/TFLite bounds `r_min = jnp.minimum(jnp.min(x_f32, axis=r_axes, keepdims=True), jnp.float32(0.0))` and `r_max = jnp.maximum(jnp.max(x_f32, axis=r_axes, keepdims=True), jnp.float32(0.0))`. Compute `span = jnp.float32(qmax - qmin)` and `raw_scale = r_max / span - r_min / span` (avoiding `r_max - r_min` float32 overflow on large finite inputs), `scale = jnp.where(raw_scale == 0.0, jnp.float32(1.0), jnp.maximum(raw_scale, jnp.float32(eps)))`, `zp = jnp.clip(jnp.rint(jnp.float32(qmin) - r_min / scale), qmin, qmax)`.
    *   Inside `fake_quant`, `jax.lax.stop_gradient` wraps `scale` and `zero_point` **only** when dynamically estimated (`scale is None`) so gradients do not spike onto `argmax(|x|)`; caller-supplied `scale` and `zero_point` (such as `LearnedQuantizer`'s differentiable parameters) are never wrapped in `stop_gradient`, and caller-supplied `zero_point` is cast via `.astype(jnp.float32)` without `jnp.rint`. Calling `fake_quant`, `quantize_raw`, or `quantize` with `scale=None` when `spec.range` is `Fixed()` or `Learned(...)` raises `ValueError`.

3.  **Integer Quantize / Dequantize (ONNX `QuantizeLinear` / `DequantizeLinear` Parity):**
    *   Division strictly uses `x_f32 / scale` (never `x_f32 * (1.0 / scale)`, which differs by 1 ULP at half-integer ties).
    *   In `quantize` (`quantize_raw`), symmetric/float/codebook encodings delegate to `q_f32 = format.quantize_elements(x_f32 / scale, mode, key)`, while affine integer encodings (`zero_point is not None`) compute `q_f32 = jnp.clip(round_to(x_f32 / scale, mode, key=key) + zp_f32, qmin, qmax)` directly (rounding **before** adding `zp_f32` to match ONNX `QuantizeLinear` tie-breaking on odd zero points). For `IntFormat` and `CodebookFormat` only (never `FloatFormat`, which preserves IEEE-754 `-0.0`), canonicalize `-0.0` to `+0.0` via `jnp.where(q_f32 == 0.0, jnp.float32(0.0), q_f32)` so integer `0` and float32 `0.0` match bitwise.
    *   `dequantize`: decode `q_f32 = encoding.format.decode(codes)` in float32, compute the exact offset `delta = q_f32 - zp_f32` prior to multiplying by `scale` (with explicit `zero_point.astype(jnp.float32)` when `zero_point is not None`), and return `((delta * scale) if global_scale is None else (delta * scale) * global_scale).astype(out_dtype)`.
    *   **Finite-input contract and non-finite safety:** For all finite inputs, `fake_quant(x, spec) == quantize(x, spec).dequantize(x.dtype)` must hold bit-for-bit across eager execution and `jax.jit`, and `"nearest"` integer arithmetic must match reference ONNX `QuantizeLinear`/`DequantizeLinear` bit-for-bit when `--xla_cpu_enable_fast_math=false` (default XLA CPU fast-math flags may reassociate reciprocals or FMAs). On non-finite inputs, `fake_quant` propagates `NaN` (and `±Inf` on `fp8_e5m2`, clamping `±Inf` to `±qmax` on bounded formats), whereas integer `encode` replaces `NaN -> 0` and `-Inf -> qmin, +Inf -> qmax` prior to integer cast to eliminate XLA backend-dependent float-to-int undefined behavior.

4.  **Integer-ALU IEEE-754 Bit-Manipulation Oracle for FP8/FP4 Emulation:**
    *   To prevent XLA `simplify-fp-conversions` from eliding `f32 -> f8/f4 -> f32` casts under `jit` without inserting fusion-breaking `optimization_barrier`s, `FloatFormat.quantize_elements` uses zero narrow-float casts inside Layer 1 `fake_quant` (never exported to ONNX Q/DQ):
        *   Propagates `NaN` in float32 across all `FloatFormat`s (`fp8_e4m3fn`, `fp8_e5m2`, and `fp4_e2m1fn`); clamps `±Inf` to `±qmax` when `not has_inf`; and preserves `±Inf` while saturating finite overflows `> 57344.0` to `±57344.0` on `fp8_e5m2`.
        *   For subnormal magnitudes (`|x_scaled| < 2**(1 - bias)`), evaluates exact power-of-two float32 scaling `r = round_to(x_scaled * jnp.float32(2.0**(bias + m - 1)), rounding, key=key) * jnp.float32(2.0**(1 - bias - m))` (preserving `-0.0` sign via `jnp.where(r == 0.0, jnp.copysign(jnp.float32(0.0), x_scaled), r)`), remaining unbiased for `"stochastic"` down to `2^-23 * min_subnormal` without variable bit-shift clamping.
        *   For normal magnitudes (`|x_scaled| >= 2**(1 - bias)`), extracts sign, exponent, and mantissa on `u = jax.lax.bitcast_convert_type(x_scaled, jnp.uint32)` and applies constant-shift (`23 - m`) `uint32` rounding (round-to-nearest-even guard + sticky bits, `"floor"` toward $-\infty$, or stochastic mantissa bit addition), saturating finite overflows above `qmax` to `±qmax` before bitcasting back to `float32`.
    *   Conformance tests must verify all 256 `fp8_e4m3fn` / `fp8_e5m2` codes, all 16 `fp4_e2m1fn` codes, every subnormal/normal boundary tie, and `-0.0` against `ml_dtypes`.
    *   Inside `quantize()`, already-snapped exact float32 values are encoded to native `ml_dtypes` storage; conformance tests must verify `quantize(x).dequantize(x.dtype) == fake_quant(x)` under eager and `jax.jit` (validating `encode`/`decode` parity with the oracle). Detecting XLA `simplify-fp-conversions` cast elision requires a separate diagnostic comparing unsnapped `jax.jit(lambda x: x.astype(fp_dtype).astype(jnp.float32))(x)` against `FloatFormat.quantize_elements(x, "nearest", None)`.

5.  **Straight-Through Estimators (Inner Decoupled STE) and External Scales:**
    *   `GradientEstimator.__call__(self, x_f32, scale, zp_f32, format, rounding, key, out_dtype, *, global_scale=None) -> Array` requires `scale`, `zp_f32`, and `global_scale` to be `float32` arrays **broadcast-compatible with `x_f32`** (never expanded via `jnp.repeat`): `Tensor` and `Channel` broadcast directly, while `Block` and `Block2D` callers reshape `x_f32` into its zero-copy blocked view `(..., n_blocks, block_size, ...)` with singleton block-lane axes on `scale`/`zp_f32`/`global_scale`, invoke `estimator(...)` in that blocked view, and reshape `x_hat` back to `x.shape`.
    *   Define strict-outside `_hard_clip(v, lo, hi) = jnp.where(v < lo, lo, jnp.where(v > hi, hi, v))` (avoiding JAX `jnp.clip`'s `0.5` derivative tie-splitting at exact boundary points `v == lo` or `v == hi`) and `@jax.custom_jvp` `_ste_decoupled(surrogate, primal)` returning `primal` directly in forward (`0` forward FLOPs, allowing XLA to dead-code-eliminate `_hard_clip` during forward-only `jit` and preserving `-0.0`, finite outliers, stochastic jumps, and `±Inf`/`NaN` bit-for-bit without `u + (primal - u)` float32 cancellation) and `(primal, d_surrogate)` in JVP (`0` bytes saved on the VJP residual tape).
    *   `ste_clipped` (default) sets `eff_scale = scale if global_scale is None else scale * global_scale` (at compact scale/block shape) and `v = x_f32 / eff_scale`:
        *   *Symmetric, `FloatFormat`, and `CodebookFormat` (`zero_point is None`):* decouples the exact primal grid snap `q_exact = format.quantize_elements(v, mode, key)` on unclipped `v` (preserving `fp8_e5m2` `±Inf` and `FloatFormat` `-0.0`, and canonicalizing `-0.0` to `+0.0` on non-floating formats) from the strict-outside surrogate `u = _hard_clip(v, qmin, qmax)`: `q_f32 = _ste_decoupled(u, q_exact)` and `x_hat = ((q_f32 * scale) if global_scale is None else (q_f32 * scale) * global_scale).astype(out_dtype)`.
        *   *Affine integer formats (`zero_point is not None`, `global_scale is None`):* computes `u = _hard_clip(v, qmin - zp_f32, qmax - zp_f32)` (where `qmin - zp_f32` and `qmax - zp_f32` stay at compact channel/block/tensor shape), `r = round_to(u, mode, key=key)` (canonicalizing `-0.0` to `+0.0`), `q_shifted = _ste_decoupled(u, r)`, and `x_hat = (q_shifted * scale).astype(out_dtype)`—avoiding two redundant full-tensor `+ zp_f32` / `- zp_f32` additions while remaining bit-for-bit identical to ONNX `(clip(rint(x/s) + zp, qmin, qmax) - zp) * s` across all finite float32 inputs.
        *   In both branches: (a) across the entire closed interval `[lo_g, hi_g]`, `dx_hat / dx = 1.0`, `dx_hat / ds = (q_exact - zp_f32) - x/s` (`0.0` at exact endpoints), and `dx_hat / dzp = 0.0`; (b) strictly outside `[lo_g, hi_g]`—including `FloatFormat` outliers saturated inside the oracle and `clip_latent`'s `>= 2 * ULP` margin—`dx_hat / dx = 0.0`, `dx_hat / ds = hi_g` (or `lo_g`), and `dx_hat / dzp = -scale` when `scale` and `zero_point` are not wrapped in `stop_gradient`.
    *   `ste_identity`: computes `x_hat_f32` with the same `(q_f32 * scale)` / `(q_f32 * scale) * global_scale` association and returns `_ste_decoupled(x_f32, x_hat_f32).astype(out_dtype)` (passing `dx_hat / dx = 1` everywhere with zero saved residual memory and zero finite-outlier cancellation or `±Inf -> NaN` corruption; compatible only with non-learned scales because outer STE zeroes `d/d(scale)`, enforced by `QSpec` validation in Section 1.2).
    *   Both `fake_quant(x, spec, *, scale=None, zero_point=None, global_scale=None, key=None, out_dtype=None)` and `quantize(x, spec, *, scale=None, zero_point=None, global_scale=None, key=None, compute_dtype=None)` (constructed in Layer 2 `qarray.py` over Layer 1 `quantize_raw` and re-exported at top level) accept caller-supplied external scale arrays (bypassing `spec.range`) as the external-scale seam for planned sibling specs `Design 02` and `Design 03` (see [SITEMAP.md](./SITEMAP.md)). `global_scale` is rejected with `ValueError` unless `len(spec.encoding.scales) == 2`. `out_dtype` defaults to `x.dtype`, letting callers cast `float32 -> compute_dtype` in one step. Layer 1 `fake_quant` never imports `lignax.export_ops`, keeping the FP8/FP4 oracle active unconditionally during training.

---

### Layer 2: Storage and QAT PyTree Nodes

Status: **Normative** — Layer 2 `GetAttrKey` field names, `Encoding`-determined child presence, and wire packing layouts are versioned contracts frozen with Design 01.

#### 2.1 Universal PyTree Registration Invariants

Every node in Layer 2 (`QArray`, `FakeQuantized`, `DynamicQuantizer`, `StaticQuantizer`, `LearnedQuantizer`) satisfies six invariants required by Equimo and Rollfast:

1.  Declared as `@dataclass(frozen=True, eq=False)` (satisfies Rollfast's dataclass checkpointer and prevents `TracerBoolConversionError` inside `jit`).
2.  Registered via `jax.tree_util.register_pytree_with_keys` emitting `jax.tree_util.GetAttrKey(field_name)` for every dynamic child (required by `equimo.core.parameters.module_tags`).
3.  `aux_data` contains exclusively `None`, `bool`, `int`, `str`, finite `float`, `tuple`, `frozenset`, `np.dtype`, frozen `@dataclass`es, or top-level named functions—zero `Enum`/`StrEnum`/`IntEnum`, zero closures/lambdas, and zero `inf`/`nan` (required by Rollfast's exact-type plan fingerprinter).
4.  `__post_init__` and `tree_unflatten` perform **zero** shape, dtype, or `None`-leaf validation so `jax.tree.map`, `jax.vmap`, `jax.eval_shape`, `eqx.partition`, and template construction operate on `ShapeDtypeStruct`, `None`, or axis-spec leaves without error. Validation runs in explicit constructors/factories and in Whole-Node Integrity guards at operation entry.
5.  `QArray` and `FakeQuantized` **never** implement `__jax_array__`; they implement a descriptive `__repr__` (never raising) and override Python arithmetic dunders (binary forward and reverse: `__add__`, `__radd__`, `__sub__`, `__rsub__`, `__mul__`, `__rmul__`, `__matmul__`, `__rmatmul__`, `__truediv__`, `__rtruediv__`; unary `__neg__`) and `__array__` to raise `TypeError` naming the node type and instructing the caller to invoke `lignax.resolve(model)` or `.dequantize()`.
6.  **Whole-Node Integrity Invariant:** Every numerical and lifecycle operation—both Layer 2 node methods (`QArray.dequantize`/`.pack`/`.unpack`, `StaticQuantizer.__call__`, `LearnedQuantizer.__call__`) and Layer 3 tree operations (`resolve`, `convert`, `strip`, `clip_latent`, `quantizer_health`, `quantization_snr`, `extract_manifest`, plus `QuantPlan` matching on `FakeQuantized`/`QArray`)—verifies that no `FakeQuantized`, `StaticQuantizer`, `LearnedQuantizer`, or `QArray` has a `None` expected dynamic child (as occurs inside an `eqx.partition` trainable slice when frozen buffers are stripped). On violation, it raises `PartitionedNodeError(TypeError)` stating the node path (or `""` on direct node calls) and directing the caller to pass the combined model. Read-only metadata and mask helpers (`roles`, `trainable_mask`, `decay_mask`) are explicitly exempt and preserve `None` children as `None` so `decay_mask(params)` matches `params`'s PyTree treedef for `optax.adamw`.

#### 2.2 `QArray`, Checkpoint Packing, and 1-Byte `ml_dtypes` Deserialization

```python
@dataclass(frozen=True, eq=False)
class QArray:
    # Dynamic PyTree children (GetAttrKey names are public API):
    values: Array                    # native ml_dtypes (packed=False) or uint8 (packed=True)
    scale: Array                     # float32 (or Layer 4 float8_e8m0fnu / float8_e4m3fn)
    zero_point: Array | None         # encoding.format.native_dtype (omitted iff encoding.scales[0].symmetric)
    global_scale: Array | None       # float32 (omitted iff len(encoding.scales) < 2)

    # Static PyTree aux_data:
    encoding: Encoding
    compute_dtype: str               # canonical dtype name (e.g. "bfloat16", "float32")
    packed: bool = False
    pad_last: int = 0                # 0 <= pad_last < lanes_per_byte (leading-axis invariant)
```

*   **Data-independent tree structure and `QArray.from_parts`:** Whether `zero_point` and `global_scale` appear in `tree_flatten_with_keys` depends strictly on `encoding`, never on weight values. While `QArray(...)` performs zero validation in `__post_init__` (Invariant 4), `QArray.from_parts(values, scale, encoding, *, zero_point=None, global_scale=None, compute_dtype="float32", packed=False, pad_last=0)` validates real-float `compute_dtype` (normalized via `jnp.dtype(compute_dtype).name`), expected child presence, `pad_last` bounds, and child `(shape, dtype)` against `encoding.layout(logical_shape, compute_dtype, packed=packed)`.
*   **Live representation (`packed=False`):** `values` stores native `ml_dtypes` (`int2`, `uint2`, `int4`, `uint4`, `int8`, `uint8`, `int16`, `uint16`, `float8_e4m3fn`, `float8_e5m2`, `float4_e2m1fn`). `logical_shape` equals `values.shape`. `QArray.nbytes` returns the host array buffer byte count `sum(leaf.size * leaf.dtype.itemsize)` across all present dynamic children: when `packed=False`, sub-byte `ml_dtypes` report `itemsize == 1` byte/element on host (even when device XLA backends pack HBM storage); when `packed=True`, `QArray.nbytes` returns exact packed wire bytes (2x–4x smaller for 4-bit/2-bit formats).
*   **Explicit checkpoint packing (`qarray.pack()` / `qarray.unpack()`, plus `pack_tree(model)` / `unpack_tree(model)` and `validate_sharding(tree, shardings, *, mesh=None)`):**
    *   Formats with `bits <= 2` pack 4 lanes per `uint8` (`lanes = 4`); formats with `3 <= bits <= 4` (including `fp4_e2m1fn`) pack 2 lanes per `uint8` (`lanes = 2`); formats with `bits >= 5` and 0D scalar `QArray`s (`values.ndim == 0`) are no-ops (`packed=False`, `pad_last=0`). Calling `.pack()` on an already-packed `QArray` or `.unpack()` on an already-unpacked `QArray` enforces Whole-Node Integrity and returns `self` idempotently.
    *   **Wire layout (frozen):** Last-axis (`axis=-1`) packing, **LSB-first** (lane `k` occupies bits `[k*w : (k+1)*w]`, matching ONNX/OCP MXFP4/GGUF), two's complement `code & ((1 << w) - 1)` for signed integers (with sign extension on unpack), raw 4-bit OCP E2M1 nibbles extracted traceably via `jax.lax.bitcast_convert_type(..., jnp.uint4)` for `fp4_e2m1fn`, and deterministic `0` fill bits in the `pad_last = (-logical_last) % lanes` trailing lanes.
    *   Because `pad_last` is independent of leading axes, `logical_shape` derives dynamically as `(*values.shape[:-1], values.shape[-1] * lanes - pad_last)`, staying valid under `jax.vmap` and `lax.scan`. Sharding a `packed=True` `QArray` along any `axis != -1` is unrestricted (even when `pad_last > 0`, supporting packed 70B checkpoint streaming onto multi-GPU meshes and packed HBM storage); sharding along `axis == -1` requires `pad_last == 0` and, when `encoding.scales[0].granularity` blocks `axis == -1`, `values.shape[-1] % n_shards == 0` and `((values.shape[-1] // n_shards) * lanes) % block_size == 0` (exact logical elements per shard divisible by `block_size`, avoiding `block_size // lanes` truncation when `block_size % lanes != 0`). Because local `shard_map` bodies cannot inspect sharding-axis metadata, Lignax provides host-side `validate_sharding(tree, shardings, *, mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None = None)` (accepting either a leaf-aligned sharding tree or a `QArray`-prefix tree of `NamedSharding | PartitionSpec | None`, resolving the last-axis spec as `pspec[values.ndim - 1] if values.ndim >= 1 and len(pspec) >= values.ndim else None`, multiplying sizes on compound axis tuples, ignoring `n_shards == 1`, and requiring `NamedSharding` or explicit `mesh=` when validating `axis == -1` block shard widths) to raise `ValueError` before execution whenever a `packed=True` `QArray` sharded along `axis == -1` has `pad_last > 0` or a non-divisible packed shard width.
*   **`dequantize(dtype: DTypeLike | None = None) -> Array`:** Enforces Whole-Node Integrity, validates and normalizes `out_dtype_name = self.compute_dtype if dtype is None else jnp.dtype(dtype).name`, and applies `jax.lax.stop_gradient` to `values`, `scale`, `zero_point`, and `global_scale` (blocking gradients into frozen weights during QLoRA while preserving activation gradients `dL/dx`). Unpacks first if `self.packed` is `True`. For ONNX-exportable single-level encodings (Section 4.1), converts `scale` (and `zero_point`) to ONNX-canonical shapes via explicit-axis operations (`jnp.reshape(s, ())` for `Tensor(None)`, `jnp.squeeze(s, axis=normalized_reduce_axes)` for `Channel`—preserving `(1,)` on 1-channel `(1, K)` weights—and unchanged shape for `Block(..., reduce_axes=())`), normalizes `axis` to `0 <= axis < values.ndim` (or `None` for per-tensor), and calls `lignax.export_ops.dequantize_linear(..., out_dtype=out_dtype_name)` via module-attribute lookup; non-exportable or two-level encodings dispatch to Layer 1 float32 decode.
*   **1-byte `ml_dtypes` deserialization helper (`lignax.deserialise_filter_spec(f, x, *, fallback=None)`):** A pure-JAX replacement for `eqx.default_deserialise_filter_spec` (with zero Equinox import):
    *   When `x` is a `jax.Array`, `jax.ShapeDtypeStruct`, `np.ndarray`, or `np.generic` whose dtype belongs to the eight custom 1-byte `ml_dtypes` (`int2`, `uint2`, `int4`, `uint4`, `float4_e2m1fn`, `float8_e4m3fn`, `float8_e5m2`, `float8_e8m0fnu`), reads `(major, minor)` via `numpy.lib.format.read_magic(f)`, unpacks `header_len` (`2`-byte little-endian `<H` for `major == 1`, `4`-byte `<I` for `major in (2, 3)`, `ValueError` otherwise), enforces `header_len <= 65536` *before* reading `f.read(header_len)` (`ValueError` on short read) and parsing via `ast.literal_eval` (zero `pickle`), validates the `descr` suffix (`'f1'` for `float8_e5m2`, `'V1'` for the other seven) and `tuple(hdr["shape"]) == tuple(x.shape)`, allocates a single flat `u8 = np.empty(math.prod(x.shape), dtype=np.uint8)` buffer filled via a `readinto` loop (or exact `f.read` fallback if `f` lacks `readinto`, raising `ValueError` on truncation so `f` stays aligned at the next concatenated leaf's `\x93NUMPY` header), constructs `arr = u8.view(x.dtype).reshape(x.shape, order="F" if hdr["fortran_order"] else "C")`, and returns `arr[()]` for `np.generic`, writable `arr` directly for `np.ndarray` (1x host RAM, zero `.copy()`), or `jnp.asarray(arr)` for `jax.Array` or `jax.ShapeDtypeStruct`.
    *   For all other `jax.Array` / `jax.ShapeDtypeStruct` leaves, loads via `jnp.load(f, allow_pickle=False)` (preserving `|V2 -> bfloat16`) and verifies `loaded.shape == x.shape` and `loaded.dtype == x.dtype`.
    *   For all other `np.ndarray` leaves, loads via `loaded = np.load(f, allow_pickle=False)` (applying `loaded = loaded.view(jnp.bfloat16)` when `x.dtype == jnp.bfloat16` and `loaded.dtype == np.dtype("V2")`) and verifies `(shape, dtype)`.
    *   For Python and `np.generic` scalars (`bool`, `int`, `float`, `complex`, `np.generic`), loads via `np.load(f, allow_pickle=False)` (applying `.view(jnp.bfloat16)` when `isinstance(x, jnp.bfloat16)`) and returns `type(x)(out.item())`.
    *   For all remaining leaves, delegates to `fallback(f, x)` if supplied, else returns `x` unchanged.
    *   Because seven 1-byte `ml_dtypes` share `.npy` descriptor `<V1`, format integrity against `<V1` swaps requires comparing the checkpoint's persisted `PlanManifest` / `.fingerprint()` against expected metadata prior to deserialization.

#### 2.3 Non-Nullable `Quantizer` Variants and `FakeQuantized`

Three explicit, non-nullable `Quantizer` dataclasses eliminate `(None, not None)` runtime states, and `FakeQuantized` pairs a latent weight with its quantizer and target `compute_dtype`:

```python
@dataclass(frozen=True, eq=False)
class DynamicQuantizer:
    # Dynamic children: none
    # Static aux_data:
    spec: QSpec

@dataclass(frozen=True, eq=False)
class StaticQuantizer:
    # Dynamic children (GetAttrKey):
    scale: Array                     # float32 (or Layer 4 FP8 scale), role "quant.frozen"
    zero_point: Array | None         # encoding.format.native_dtype (omitted iff symmetric), role "quant.frozen"
    global_scale: Array | None       # float32 (omitted iff len(spec.encoding.scales) < 2), role "quant.frozen"
    # Static aux_data:
    spec: QSpec

@dataclass(frozen=True, eq=False)
class LearnedQuantizer:
    # Dynamic children (GetAttrKey):
    base_scale: Array                # float32 s_0, role "quant.frozen" (never trained)
    raw_scale: Array                 # float32 u initialized to ones_like(s_0), role "quant.scale"
    raw_zero_point: Array | None     # float32 normalized in [0.0, 1.0] (omitted iff symmetric), role "quant.zero_point"
    # Static aux_data:
    spec: QSpec

@dataclass(frozen=True, eq=False)
class FakeQuantized:
    # Dynamic children (GetAttrKey):
    weight: Array                    # latent weight (e.g. float32 master weight), role "latent_weight"
    quantizer: DynamicQuantizer | StaticQuantizer | LearnedQuantizer
    # Static aux_data:
    compute_dtype: str               # canonical output dtype name for resolve() and convert() (default: jnp.dtype(weight.dtype).name)
```

*   **`__call__(self, x, *, key=None, out_dtype=None) -> Array` and `StaticQuantizer.from_parts`:** Evaluates fake quantization in float32 and casts the output to `out_dtype` (defaulting to `x.dtype`) in one step without intermediate double-rounding, enforcing Whole-Node Integrity on `StaticQuantizer` and `LearnedQuantizer` (so standalone Equimo activation quantizers raise `PartitionedNodeError` on partitioned slices). `StaticQuantizer.from_parts(scale, spec, *, zero_point=None, global_scale=None, target_shape=None)` validates child presence, dtypes, and optional `target_shape` layout. For ONNX-exportable single-level specs (`rounding == "nearest"`, Section 4.1), `StaticQuantizer.__call__` converts `scale`/`zero_point` to ONNX-canonical shapes via explicit-axis operations, normalizes `axis` to `0 <= axis < x.ndim` (or `None`) and `out_dtype` via `jnp.dtype(...).name`, and routes through `lignax.export_ops.quantize_dequantize_linear(..., out_dtype=..., estimator=self.spec.estimator)` via module-attribute lookup. `LearnedQuantizer.__call__` validates non-empty reduced axes and broadcast compatibility against `x.shape`, computes `n_group = (x.size // self.raw_scale.size) if x.size > 0 else None` (avoiding `0 / 0` when an unreduced batch axis has length `0`), and delegates to Layer 1 `numerics.fake_quant` with `scale=self.scale(n_group=n_group)` and `zero_point=self.zero_point(n_group=n_group)`.
*   **`LearnedQuantizer.init(spec, example)`:** Computes initial `(s_0, zp_init)` from `example` using `spec.range.init` (default `absmax` for symmetric, `minmax` for asymmetric). When an initial slice or tensor has `raw_scale == 0.0` (e.g., zero-initialized residual or `AdaLN-Zero` modulation layers), sets `s_0 = jnp.float32(spec.range.zero_init_scale / (format.qmax if symmetric else (format.qmax - format.qmin)))` (default `zero_init_scale = 1e-2`, keeping exact `0.0` step-0 output while shrinking the rounding deadzone to $\sim 10^{-3}$ instead of `[-0.5, +0.5]`) and centers asymmetric `zp_init` (`0` for signed formats, `round((qmin + qmax) / 2)` for unsigned formats) rather than pinning `0.0` at `qmin`. Sets `base_scale = s_0` (`stop_gradient`), `raw_scale = jnp.ones_like(s_0)`, and (when `not symmetric`) `raw_zero_point = ((zp_init.astype(jnp.float32) - jnp.float32(qmin)) / jnp.float32(qmax - qmin))` in $[0.0, 1.0]$.
*   **Positivity and LSQ+ forward/backward:**
    *   Effective scale `.scale(self, *, n_group: int | None = None) -> Array` computes `u = _ste_lower_bound(self.raw_scale, self.spec.eps)`, where `_ste_lower_bound(u, eps)` (`@jax.custom_vjp`) outputs `jnp.maximum(u, eps)` in forward and passes gradients when `(u > eps) | (g < 0)` (updates pushing `u` upward out of the floor), preventing both permanent zero-gradient lockup and negative-trench drift when `clip_latent` is omitted.
    *   Optional gradient scaling via `spec.range.grad_scale` (`None` by default; `"lsq"` applies $g_{\text{scale}} = 1 / \sqrt{n_{\text{group}} \cdot q_{\max}}$ on `IntFormat` when `n_group is not None` and is rejected by `QSpec` on non-`IntFormat`, or an explicit positive finite `float` multiplier for any format) scales **both** `raw_scale` and `raw_zero_point` via `@jax.custom_jvp` `_grad_scale` so per-layer scale and zero-point step sizes remain equally conditioned regardless of tensor size under SGD as well as AdamW. Calling `.scale()` or `.zero_point()` with `n_group=None` returns the forward value without data-dependent `"lsq"` scaling (for inspection, `clip_latent`, `quantizer_health`, and `convert`).
    *   When `raw_zero_point is not None`, `raw_zero_point` is normalized in $[0.0, 1.0]$ (matching `raw_scale`'s dimensionless $O(1)$ AdamW parameter scale and $O(s \cdot (q_{\max} - q_{\min}))$ SGD gradient scale across `int2` through `int16`). `.zero_point(self, *, n_group: int | None = None) -> Array | None` applies a two-sided inward-passing STE `u_zp = _ste_box_bound(self.raw_zero_point, 0.0, 1.0)` (`@jax.custom_vjp`: forward `jnp.clip(u, 0.0, 1.0)`; backward predicate `((u > 0.0) & (u < 1.0)) | ((u <= 0.0) & (g < 0)) | ((u >= 1.0) & (g > 0))` avoiding `jnp.clip`'s `0.5` boundary attenuation and lockup at `zp_init == qmin`), applies optional `_grad_scale`, maps to code space `z_c = jnp.float32(qmin) + u_zp * jnp.float32(qmax - qmin)`, and returns `_ste_decoupled(z_c, jnp.rint(z_c))` in float32 during forward (LSQ+ style), folding `jnp.rint(qmin + jnp.clip(self.raw_zero_point, 0.0, 1.0) * (qmax - qmin)).astype(native_dtype)` on `convert()`.
    *   On `convert()`, `base_scale * jnp.maximum(raw_scale, eps)` folds into a single positive float32 `QArray.scale`.
*   **`FakeQuantized` precision decoupling:** `FakeQuantized.compute_dtype` decouples master weight storage (`weight.dtype`, e.g., `"float32"`) from matmul precision (`compute_dtype`, e.g., `"bfloat16"`). `resolve()` casts fake-quantized outputs to `self.compute_dtype`, `clip_latent()` clips in `self.weight.dtype`, `strip()` returns exact `self.weight`, and `convert()` copies `self.compute_dtype` onto `QArray.compute_dtype`.

---

### Layer 3: Plans, Lifecycle, Roles, and Telemetry

Status: **Normative** — Layer 3 canonical path encoding, `PlanManifest` `"schema_version": 1` JSON schema, lifecycle state transitions, and semantic role strings freeze with Design 01.

#### 3.1 Canonical Path Codec, `QuantPlan`, and `PlanManifest`

*   **Canonical Path Codec:** Adopts Equimo's escaped dot-path grammar, injective within any fixed PyTree topology (not globally across distinct key types such as `GetAttrKey("a")` vs. `DictKey("a")`):
    *   `GetAttrKey(name)`: escapes `\` -> `\\` and `.` -> `\.`.
    *   `SequenceKey(idx)`: decimal integer `str(idx)`.
    *   `DictKey(key)`: accepts `str` and non-`bool` `int` only (`bool` via `isinstance(key, bool)` and other key types raise `TypeError`). For `str`, first inspects the **raw** string to check whether it is empty (`""`), consists solely of ASCII base-10 digits (with optional leading `-`), or starts with `#`, `\s`, or `\i`; then escapes `\` -> `\\` and `.` -> `\.`, and prepends `\s` if the raw-string check matched. For `int`, encodes as `\i<n>`.
    *   `FlattenedIndexKey(idx)`: `#<idx>`.
    *   Empty root `KeyPath ()` maps to `""` (one-way encoder; no string-to-`KeyPath` decoder).
*   **`QuantPlan` and Declarative Predicates:**
    *   `Rule(pattern=None, type_qualname=None, type_cls=None, min_ndim=None, max_ndim=None, min_size=None, predicate=None, where=None, spec=None, skip=False, allow_empty=False)` (`where: Callable[[str, Any], bool] | None = None` receiving `(canonical_path, leaf)`) plus declarative leaf predicates (`Pattern`, `TypeQualname`, `MinNdim`, `MaxNdim`, `MinSize`) and combinators `And`, `Or`, `Not` attached via `predicate=`. Multiple fields within one `Rule` combine by logical AND. `Rule` validates eagerly that `(spec is not None) != skip` (`ValueError` otherwise). `QuantPlan(rules: Sequence[Rule] = (), *, default: QSpec | None = None)` normalizes `rules` to an immutable `tuple[Rule, ...]`.
    *   **Single-level recursive PyTree walk:** `QuantPlan` traverses the model recursively one PyTree level at a time (`jtu.tree_flatten_with_path` with `is_leaf` stopping at children), treating `FakeQuantized`, `QArray`, `DynamicQuantizer`, `StaticQuantizer`, and `LearnedQuantizer` as atomic nodes (never descending into their internal children; standalone quantizers are classified as non-float leaves so wildcard or rank-matched plans never wrap activation quantizer scales) and recording the full tuple of enclosing ancestor objects/types for each leaf. This works uniformly across `FlattenedIndexKey` containers and nested wrappers (`LoRALinear(base=Linear)`).
    *   **Eligibility and precedence:** Real floating-point array/`ShapeDtypeStruct` leaves (`jnp.issubdtype(leaf.dtype, jnp.floating)`) and existing atomic `FakeQuantized` (`weight.shape`, enforcing Whole-Node Integrity) and `QArray` (`logical_shape`, enforcing Whole-Node Integrity) nodes participate in `QuantPlan` rule matching; non-float leaves (`bool`, `int`, `complex`, PRNG keys, `None`, Python scalars, standalone quantizers) are skipped and listed in `explain()`. Rules evaluate **first-match-wins**; if no rule matches, `default` applies (if given). When an existing `FakeQuantized` or `QArray` node is matched by `Rule(..., skip=True)` or unmatched (`default=None`), it remains unchanged (`skip=True` credits the rule match toward `allow_empty=False`); when matched by a non-skip rule or `default`, `compile_plan`, `apply_plan` (`QuantPlan` mode), and `prepare` raise `ValueError` and `explain` records the conflict in `PlanReport.shape_errors` without stopping early. Segment-aware glob matching splits only on unescaped `.`, treating `**` as zero or more dot-separated segments, `*` as a single segment, and intra-segment wildcards via `fnmatch.fnmatchcase`.
    *   **Serialization and safe type matching:** `QuantPlan.to_dict()` / `from_dict()` serializes all declarative plans to JSON (raising `TypeError` naming the specific `where=` rule if a Python callable is present). `type_cls` matches via `isinstance(ancestor, type_cls)` in memory, serializes in `to_dict()` as `type_qualname`, and `from_dict()` matches `type_qualname` against each ancestor's MRO (`f"{cls.__module__}.{cls.__qualname__}"`) with zero dynamic `importlib` imports.
*   **`compile_plan(model, plan, *, compute_dtype: DTypeLike | None = None) -> PlanManifest` and `extract_manifest(q_model) -> PlanManifest`:**
    *   `compile_plan` evaluates `plan` against `model` (concrete or abstract `ShapeDtypeStruct`, including QLoRA models with skipped/unmatched `QArray` or `FakeQuantized` leaves whose existing `ManifestEntry` is carried forward), validates `allow_empty=False` rules (raising `ValueError` listing zero-match rules), validates block divisibility for all matched leaves, populates `logical_shape` and canonical `compute_dtype` (validating real-float `DTypeLike` and normalizing via `jnp.dtype(leaf.dtype if compute_dtype is None else compute_dtype).name`), and returns `PlanManifest`:

        ```json
        {
          "schema_version": 1,
          "lignax_version": "0.1.0",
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

    *   Each `ManifestEntry(encoding: Encoding, logical_shape: tuple[int, ...], compute_dtype: str)` requires `logical_shape` and real-float canonical `compute_dtype` (normalized via `jnp.dtype(compute_dtype).name`, always populated by `compile_plan`, `extract_manifest`, and direct `PlanManifest` construction, preventing silent `bfloat16 -> float32` reload drift on default-float32 abstract models).
    *   `extract_manifest(q_model) -> PlanManifest` walks a converted model with the canonical path codec, enforces Whole-Node Integrity on every `QArray`, records `encoding`, `logical_shape`, and `compute_dtype` per `QArray` leaf (for PTQ or `apply_plan`-built models), and raises `ValueError` if any `FakeQuantized` node is present. Across both float and QLoRA models, when `compile_plan` and `prepare` receive the same `compute_dtype`, `compile_plan(model, plan, compute_dtype=...)` and `extract_manifest(convert(prepare(model, plan, compute_dtype=...)))` produce identical manifests and fingerprints.
    *   `PlanManifest.fingerprint() -> str` returns `"sha256:<hex>"` computed over canonical UTF-8 JSON (`sort_keys=True`, compact separators) of `{"schema_version": ..., "entries": ...}` **excluding** `lignax_version` (so library patch upgrades do not invalidate identical checkpoints), plugging directly into Equimo's `ModelLineage.quantization_fingerprint`. Deserialization is fail-closed: unknown `schema_version`, unknown top-level/entry keys, or unregistered formats raise `ValueError`. Equimo's `TargetSpec` can instantiate `PlanManifest` directly without using `QuantPlan`.
*   **`explain(model, plan, *, check_values: bool = False) -> PlanReport`:** Zero-allocation dry run returning a structured report (with human-readable `__str__`) listing per-leaf matched rule, encoding, nominal bits, physical `storage_bits(..., packed=True)`, dead rules, shadowed rules (such as a skip rule placed after a broader matching rule), skipped non-float leaves, **all** shape-divisibility and double-quantization errors in one pass (never stopping at the first error), and total physical memory savings vs. baseline (adding existing packed bits of skipped/unmatched `QArray`/`FakeQuantized` nodes equally to `baseline_bits` and `quantized_bits`). Default `check_values=False` performs zero device computation and zero host synchronization; setting `check_values=True` additionally warns in `PlanReport` whenever a concrete matched float leaf is all-zero (skipping `ShapeDtypeStruct` and traced arrays).
*   **`apply_plan(model, plan_or_manifest, leaf_fn)`:** Shared PyTree-rewriting primitive mapping `leaf_fn(canonical_path, leaf, spec_or_entry)` over matched float leaves while leaving skipped/unmatched `FakeQuantized`/`QArray` nodes unchanged and raising `ValueError` on non-skip matches against existing `FakeQuantized`/`QArray` nodes (enforcing `allow_empty=False` dead-rule checks and passing `QSpec` for `QuantPlan`, or validating via `verify_plan_compatibility` first and passing `ManifestEntry` for `PlanManifest`). Reused by `prepare`, `converted_template`, `prepared_template`, and planned sibling spec `Design 02` PTQ (see [SITEMAP.md](./SITEMAP.md)). `allow_empty=False` dead-rule validation runs uniformly across `compile_plan`, `apply_plan` (`QuantPlan` mode), `prepare`, and `prepared_template`.

#### 3.2 Lifecycle Operations, State Matrix, PRNG Folding, and `encoding.layout` Templates

**State-transition matrix:**

| Operation | Plain `Array` (matched) | Plain `Array` (unmatched) | `FakeQuantized` | `QArray` |
| --- | --- | --- | --- | --- |
| `prepare(m, plan, *, compute_dtype=None)` | Wrap in `FakeQuantized` (`ValueError` on `range=fixed`) | Unchanged | `ValueError` if matched; unchanged if unmatched | `ValueError` if matched; unchanged if unmatched (QLoRA) |
| `resolve(m, ...)` | Unchanged | Unchanged | Fake-quantize to `compute_dtype` | `dequantize(compute_dtype)` |
| `convert(m, ...)` | Unchanged | Unchanged | Freeze to live `QArray` (`packed=False`, copies `compute_dtype`) | Unchanged |
| `strip(m)` | Unchanged | Unchanged | Unwrap to exact float `weight` | `TypeError` (use `resolve` / `.dequantize()`) |
| `converted_template(abs_m, manifest, packed=...)` | Abstract `QArray` (`ShapeDtypeStruct`) | Unchanged | `ValueError` (pass float abstract model) | `ValueError` (pass float abstract model) |
| `prepared_template(abs_m, plan, *, compute_dtype=None)` | Abstract `FakeQuantized` (`ValueError` on `range=fixed`) | Unchanged | `ValueError` (pass float abstract model) | `ValueError` (pass float abstract model) |

*   **`range=fixed` lifecycle rule:** `range=fixed` marks an externally calibrated `StaticQuantizer` contract (for explicit `StaticQuantizer` construction or planned `Design 02` PTQ). Calling `prepare` or `prepared_template` on a plan containing a matched `range=fixed` rule raises `ValueError`.
*   **Scoped `resolve` and QLoRA / `lax.scan` memory contract:** `resolve(subtree, *, key=None, layer_index=None, partition_axes=None)` operates on any PyTree or sub-module (not only top-level models). To avoid 4x–8x peak HBM materialization of unpacked base weights during scanned inference or QLoRA `value_and_grad`, callers invoke `resolve(block, ...)` inside each `lax.scan` body or `jax.checkpoint` rematerialized block scope.
*   **Deterministic 64-bit PRNG derivation:** When any targeted `FakeQuantized` leaf uses `rounding="stochastic"`:
    *   `key=None` raises `ValueError` listing every offending canonical leaf path.
    *   For each leaf, compute `digest = hashlib.blake2b(canonical_path.encode("utf-8"), digest_size=8).digest()`, unpack two little-endian `uint32` words `(w0, w1)`, cast to `jnp.uint32(w0)` and `jnp.uint32(w1)` (avoiding `int32` overflow for values `>= 2**31` under `jax_enable_x64=False`), and derive `k = jax.random.fold_in(jax.random.fold_in(key, jnp.uint32(w0)), jnp.uint32(w1))` (supporting both typed `jax.random.key` and legacy `PRNGKey`).
    *   `layer_index`: if `layer_index is not None`, fold via `jax.random.fold_in(k, layer_index)`. Callers must pass a distinct `layer_index` (or a per-block `jax.random.split` key) both inside `lax.scan` bodies and when calling scoped `resolve(block)` independently on unstacked sibling blocks (e.g., `jax.checkpoint` blocks whose relative canonical paths like `"attn.qkv.weight"` repeat). Per-block path hashes are intentionally excluded from `FakeQuantized` `aux_data` so sibling blocks share identical PyTree `treedef`s for single-trace compilation and `lax.scan` stacking.
    *   `partition_axes: tuple[str, ...] | Callable[[str, Array], tuple[str, ...]] | None = None`: passing a bare `str` (directly or returned by the callable) raises `TypeError`. Under GSPMD (`jax.jit` + `NamedSharding`), callers keep `partition_axes=None` because `jax.random.bits` partitions across global tensor shapes natively (and `jax.lax.axis_index` requires `shard_map`). Under `shard_map`, callers fold `jax.lax.axis_index(ax)` only for axes along which a given stochastic leaf is sharded—passing a tuple when all stochastic leaves in `subtree` share sharded axes, or a `(canonical_path, weight) -> tuple[str, ...]` selector when FSDP-sharded and TP-replicated leaves coexist in one subtree—so replicated axes stay bit-identical.
*   **`convert(model, *, key=None, layer_index=None, partition_axes=None)`:** Converts every `FakeQuantized` node to a live (`packed=False`) `QArray`, copying `FakeQuantized.compute_dtype` onto `QArray.compute_dtype`. On `LearnedQuantizer`, folds `s_0 * jnp.maximum(u, eps)` into `QArray.scale` and `jnp.rint(qmin + jnp.clip(raw_zero_point, 0.0, 1.0) * (qmax - qmin)).astype(native_dtype)` into `QArray.zero_point`. If a node has `rounding="stochastic"` and `key is None`, `convert` uses deterministic `"nearest"` rounding (preventing accidental non-deterministic inference checkpoints unless `key` is explicitly supplied, in which case `layer_index` and `partition_axes` apply identically to `resolve`).
*   **`encoding.layout` templates, `storage_bits`, and `verify_plan_compatibility`:**
    *   `Encoding.layout(shape, compute_dtype, *, packed: bool = False) -> EncodingLayout` is a pure-Python shape/dtype calculator in Layer 1 `spec.py` shared by `quantize` validation, `converted_template`, `storage_bits`, and `explain`. It returns a frozen `EncodingLayout(values, scale, zero_point, global_scale, compute_dtype, packed, pad_last)` holding `QArray` child `ShapeDtypeStruct`s (instantiating `zero_point` iff `not encoding.scales[0].symmetric` and `global_scale` iff `len(encoding.scales) == 2`) in $O(\text{leaves})$ with zero JAX tracing, zero device allocation, and zero process-global cache state; conformance tests must assert `converted_template(...) == jax.eval_shape(quantize, ...)` across all formats and granularities to prevent drift.
    *   `converted_template(abstract_model, manifest, *, packed=False)` rejects any `FakeQuantized` or `QArray` leaf in `abstract_model` with `ValueError` and constructs abstract `QArray` leaves directly from each `ManifestEntry` via `entry.encoding.layout(entry.logical_shape, entry.compute_dtype, packed=packed)`, preserving `entry.compute_dtype` so BF16 checkpoints reload as BF16 even on default-float32 abstract models.
    *   `prepared_template(abstract_model, plan, *, compute_dtype=None)` runs per-call memoized `jax.eval_shape` (deduplicated locally by `(QSpec, shape, weight_dtype, compute_dtype)`) over `prepare` for shape-only QAT checkpoint resume (requiring `QuantPlan` because `PlanManifest` omits runtime `QSpec.range`).
    *   `storage_bits(encoding, shape, *, packed: bool = True) -> int` (defined in Layer 1 `spec.py` over `encoding.layout(shape, "float32", packed=packed).nbytes * 8`) defaults to `packed=True` to return physical packed payload + scale/zp bits (`storage_bits(enc, shape, packed=True) == q_leaf.nbytes * 8` for each `QArray` leaf in `converted_template(..., packed=True)`); `packed=False` returns host unpacked buffer bits (`q_leaf.nbytes * 8` when `packed=False`).
    *   `verify_plan_compatibility(abstract_model, expected_manifest, *, checkpoint_manifest=None)` verifies that every path in `expected_manifest.entries` exists in `abstract_model` (allowing unquantized extra leaves in `abstract_model`), is a real floating leaf, matches `entry.logical_shape`, and satisfies axis/block divisibility; when `checkpoint_manifest` is supplied, it also verifies `checkpoint_manifest.fingerprint() == expected_manifest.fingerprint()` in the same call to catch `<V1` format swaps (`float8_e4m3fn` vs. `float8_e8m0fnu`, `int4` vs. `uint4`) before calling `deserialise_filter_spec`. Violations raise `PlanCompatibilityError(ValueError)` carrying structured diff fields (`missing_paths`, `invalid_dtype_paths`, `shape_errors`, plus `fingerprint_mismatch`).

#### 3.3 Semantic Roles, Masks, `clip_latent`, and JIT-Safe Telemetry

*   **`leaf_roles(node)` and `roles(model)`:** Return plain string constants (never `Enum`s) from a closed vocabulary (`roles(model)` returns a PyTree matching `model`'s structure with `str | None` leaves):
    *   `"latent_weight"`: `FakeQuantized.weight`
    *   `"quant.scale"`: `LearnedQuantizer.raw_scale`
    *   `"quant.zero_point"`: `LearnedQuantizer.raw_zero_point`
    *   `"quant.frozen"`: all `QArray` children (`values`, `scale`, `zero_point`, `global_scale`), all `StaticQuantizer` children (`scale`, `zero_point`, `global_scale`), and `LearnedQuantizer.base_scale`
    *   `None`: all non-Lignax leaves (and preserved `None` children)
*   **`trainable_mask(model)` and `decay_mask(model, *, min_ndim: int = 2)`:** Exempt from Whole-Node Integrity (preserving `None` children as `None` so both `decay_mask(params)` and the 1-arg callable `mask=lignax.decay_mask` match partitioned `params` treedefs for `optax.adamw`):
    *   `trainable_mask`: `True` for real floating arrays whose role is not `"quant.frozen"`, `False` for all other non-`None` leaves. Safe drop-in filter for standalone `eqx.filter` / `eqx.partition` / Optax.
    *   `decay_mask`: `False` unconditionally for `"quant.frozen"`, `"quant.scale"`, `"quant.zero_point"`, and non-floating non-`None` leaves regardless of tensor rank (eliminating the rank `>= 2` `keepdims=True` scale weight-decay trap without inverting Optax's `mask=True -> apply decay` polarity), and `leaf.ndim >= min_ndim` (default `min_ndim=2`) for `"latent_weight"` and non-Lignax real floating leaves (`role is None`), decaying 2D+ weights/LoRA adapters while skipping 0D/1D biases and norm gains by default.
*   **`representable_range(encoding, scale, zero_point=None, *, global_scale=None)` and `clip_latent(model, *, learned_margin_steps=0.5, return_metrics=False)`:**
    *   `representable_range` returns `(lo, hi)` in float32 where `eff_scale = scale.astype(jnp.float32)` (or `scale.astype(jnp.float32) * global_scale.astype(jnp.float32)` for two-level encodings; `global_scale` raises `ValueError` unless `len(encoding.scales) == 2`), `lo = (qmin - zp) * eff_scale`, and `hi = (qmax - zp) * eff_scale` (omitting `zp` when `symmetric=True`).
    *   `clip_latent` requires the combined model (enforces Whole-Node Integrity), reshapes `weight` and `(lo, hi)` / `eff_scale` into Section 1.3's zero-copy blocked view `(..., n_blocks, block_size, ...)` for `Block` and `Block2D` granularities (reshaping clipped `weight` back to `weight.shape`), and clips in `weight.dtype` master precision:
        *   `DynamicQuantizer`: no-op (scale derives from the weight itself).
        *   `StaticQuantizer`: clips `weight` strictly to `[lo, hi]` (clamped to `[-fmax, +fmax]` where `fmax = jnp.finfo(weight.dtype).max`) and casts back to `weight.dtype`.
        *   `LearnedQuantizer`: clips `weight` to `[lo - delta_lo, hi + delta_hi]` using a dtype-ULP-floored margin beyond `[lo, hi]` preserving non-zero LSQ outer-tail gradients. First clamps `(lo, hi)` to `[-fmax, +fmax]` in float32 before casting to `weight.dtype` (`lo_w`, `hi_w`) so `jnp.nextafter` never receives `±inf` or produces `NaN` in `float16`. Computes `ulp_lo = jnp.abs(lo_w - jnp.nextafter(lo_w, jnp.array(-fmax, weight.dtype)))` and `ulp_hi = jnp.abs(jnp.nextafter(hi_w, jnp.array(fmax, weight.dtype)) - hi_w)` (zeroing the ULP margin where `lo <= -fmax` or `hi >= fmax`), with `delta = jnp.maximum(learned_margin_steps * format.outer_step_width * eff_scale, 2.0 * ulp)` uniformly across `IntFormat`, `FloatFormat`, and `CodebookFormat`, and clamps the final `[lo - delta_lo, hi + delta_hi]` bounds to `[-fmax, +fmax]`. Also projects `raw_scale = jnp.maximum(raw_scale, eps)` and `raw_zero_point = jnp.clip(raw_zero_point, 0.0, 1.0)` so parameters never drift below floor or out of range.
        *   When `return_metrics=True`, returns `(clipped_model, metrics)` scoped to `StaticQuantizer` and `LearnedQuantizer` `FakeQuantized` leaves (`global_clipped_fraction` returning `jnp.zeros((), jnp.float32)` at trace time when total eligible element count is `0`).
*   **`quantizer_health(model)` and `quantization_snr(float_model, q_model)`:** Pure-JAX, JIT-compatible diagnostics with zero host synchronization (both enforcing Whole-Node Integrity). `quantizer_health` inspects both `FakeQuantized.quantizer` and standalone `StaticQuantizer` / `LearnedQuantizer` nodes (ignoring `DynamicQuantizer` and `QArray`; returning zero-initialized summary fields and an empty per-leaf dict if none are present), applying Section 1.3's zero-copy blocked-view reshape on `Block`/`Block2D` for `saturation_fraction`, evaluating `scale_min`, `scale_max`, and `nonfinite_scale_count` on effective float32 scale (`base_scale * jnp.maximum(raw_scale, eps)` for `LearnedQuantizer`; `scale.astype(f32)` or `scale.astype(f32) * global_scale.astype(f32)` for `StaticQuantizer`), evaluating global `scale_at_eps_fraction` strictly over `LearnedQuantizer.raw_scale` elements (`0.0` on `StaticQuantizer` with `0` global denominator elements), and returning `jnp.zeros((), jnp.float32)` at trace time whenever any global fraction's static denominator is `0` (including standalone quantizers, which contribute `0.0` per-leaf and `0` global denominator elements to `saturation_fraction`). `quantization_snr` reconstructs `QArray` and `FakeQuantized` leaves at `out_dtype=jnp.float32` (isolating quantization grid error from `compute_dtype` matmul casting, skipping unchanged plain float leaves, evaluating `rounding="stochastic"` `FakeQuantized` leaves deterministically with `"nearest"`, and raising `ValueError` on missing, non-floating, or shape-mismatched paths in `float_model`) to compute per-leaf SQNR (dB) and relative L2 error.

---

### Layer 4: Provisional Export Seam and Additive Extensions

#### 4.1 Provisional `jax2onnx` Lowering Seam (`lignax.export_ops`)

Status: **Provisional** — sits between Layer 1 and Layer 2 in the import DAG (`Layer 1 <- export_ops <- Layer 2 <- Layer 3`) so imports stay strictly acyclic; signatures remain adjustable during initial Equimo QAT/PTQ integration and freeze only after upstream `jax2onnx` PR alignment.

```python
# lignax/export_ops.py — NEVER decorate with @jax.jit at import time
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

*   **Dual interception contract:**
    1.  Internal Layer 2 callers (`QArray.dequantize`, `StaticQuantizer.__call__`) invoke `export_ops.dequantize_linear(...)` and `export_ops.quantize_dequantize_linear(...)` via module-attribute lookup (must be enforced by a unit test), preserving compatibility with `jax2onnx`'s `MonkeyPatchSpec(target="lignax.export_ops", attr=...)`.
    2.  Each function body checks a thread-safe `contextvars.ContextVar` hook configured by `export_ops.lowering_context(*, dequantize=None, qdq=None, mode: str = "default")` at trace time (zero runtime overhead under `jit`), making lowering immune to `from lignax.export_ops import ...` or `functools.partial` aliases whenever an exporter activates the context:
        *   `mode="default"`: delegates unhooked calls to Layer 1 arithmetic (`uint32` FP8/FP4 oracle active during QAT).
        *   `mode="plain_onnx"`: for floating element formats (`float8_e4m3fn`, `float8_e5m2`, `float4_e2m1fn`) in `quantize_dequantize_linear`, casts `scale_f32 = scale.astype(jnp.float32)`, clamps non-`NaN` values (`±Inf` included) of `x_f32 / scale_f32` to `[qmin, qmax]` when `not has_inf` (clamping finite overflows `> qmax` while preserving `±Inf` on `float8_e5m2`), and uses native `ml_dtypes` casts (`.astype(code_dtype).astype(jnp.float32)`) so plugin-less ONNX export emits ONNX `Cast` ops without opset-26 `BitCast`.
        *   Unknown `mode` values or combining `mode="plain_onnx"` with a custom `qdq` hook raise `ValueError`.
*   **ONNX-exportable subset and lowering rules:**
    *   **Eligibility:** Single-level encodings with power-of-two integer or floating element format, `rounding == "nearest"`, and granularity in `{Tensor(reduce_axes=None), Channel with len(reduce_axes) == ndim - 1, Block(axis, size, reduce_axes=())}`. `QArray.dequantize` and `StaticQuantizer.__call__` convert `scale` and `zero_point` to ONNX-canonical shapes via explicit-axis operations (`jnp.reshape(s, ())` for `Tensor(None)`, `jnp.squeeze(s, axis=normalized_reduce_axes)` for `Channel`, unchanged for `Block(..., reduce_axes=())`) and normalize `axis` to `0 <= axis < ndim` (or `None` for per-tensor) and `out_dtype` via `jnp.dtype(...).name` before calling `export_ops`.
    *   **Float dtype casts:** ONNX `QuantizeLinear` requires matching float types between `x` and `scale`, and `DequantizeLinear` outputs `scale`'s dtype; lowering plugins insert explicit ONNX `Cast` nodes whenever `x.dtype != scale.dtype` or `out_dtype != scale.dtype`.
    *   **Narrow integer formats:** ONNX `QuantizeLinear` always clips to the full storage range (`[-128, 127]`, `[-8, 7]`). Lowering `quantize_dequantize_linear` on narrow formats (`int8_narrow`, `int4_narrow`) requires inserting a pre-`Clip(lo, hi)` node before `QuantizeLinear` (or bypassing Q/DQ lowering to float32 arithmetic); `dequantize_linear` on stored `QArray` weights requires no extra clip because stored codes already lie in `[qmin, qmax]`.
    *   **Bypass list:** Multi-axis `Channel` (e.g., 3D `per_token`), `Block` with `reduce_axes != ()`, `Block2D`, two-level scales, `CodebookFormat`, odd integer widths (`int3`, `int5`–`int7`, `uint3`, `uint5`–`uint7`), and `"floor"`/`"stochastic"` rounding bypass `export_ops` and trace to plain float32 arithmetic.
    *   **Inner `@jax.jit` trace-cache limit:** JAX's JIT cache does not key on `ContextVar` state or module globals; submodules compiled under `@jax.jit` or `@eqx.filter_jit` prior to entering `lowering_context(...)` reuse cached plain-arithmetic jaxprs unless traced inside `lowering_context(...)`.
*   **Minimum ONNX opsets:** Opset 18 (`int8`/`uint8` tensor/channel), Opset 19 (`float8_e4m3fn`/`float8_e5m2`, BF16/FP16 output), Opset 21 (`int4`/`uint4`/`int16`/`uint16` and `block_size`), Opset 23 (`float4_e2m1fn`, `float8_e8m0fnu`), Opset 25 (`int2`/`uint2`).
*   **Export notes:** Live `QArray`s (`packed=False`) pass straight through both plugin-less `to_onnx` and `to_onnx(..., state=...)` with zero bitwise unpack ops and zero opset-26 `BitCast` ops. Packed `QArray`s (`packed=True`) unpack before calling `export_ops.dequantize_linear`, and Equimo export helpers must call `unpack_tree` before `to_onnx(..., state=...)`.

#### 4.2 Provisional Additive Extensions (on `Encoding.scales` and `Format`)

Status: **Provisional** — interfaces sit on existing Layer 1–2 schema slots (`Encoding.scales`, `QArray.global_scale`, `StaticQuantizer.global_scale`, `Format`) and stabilize after CPU/GPU conformance verification following initial W4A8 QAT and W8A8 PTQ runs:

*   **`Block2D(axes: tuple[int, int] = (-2, -1), sizes: tuple[int, int] = (16, 16))`:** Tiles two negative axes independently (strict divisibility on both axes), producing `scale.shape` with `D_a // size_a` and `D_b // size_b` along those axes.
*   **FP8 scale dtypes (`scale_dtype` in `{"float8_e8m0fnu", "float8_e4m3fn"}`):**
    *   `"float8_e8m0fnu"` (OCP MX E8M0, bias=127, no zero, `0xFF`=NaN): uses OCP MX v1.0 floor-exponent rounding by extracting the unbiased IEEE-754 float32 exponent `((jax.lax.bitcast_convert_type(amax, jnp.uint32) >> 23) & 0xFF) - 127` minus `floor(log2(format.qmax))` (avoiding `jnp.log2` float32 rounding up near powers of two), clamping all-zero blocks to minimum finite $2^{-127}$ (`0x00`, required because E8M0 has no zero codepoint and avoids `0xFF` NaN, unlike Layer 1 float32's `1.0` fallback) and clamping overflows to $2^{127}$ (`0xFE`).
    *   `"float8_e4m3fn"`: scale rounds to nearest-even and clamps into $[2^{-9}, 448.0]$ (clamping all-zero blocks to minimum positive $2^{-9}$ by format constraint rather than `0.0` or `NaN`).
*   **Two-level scaling (`Encoding.scales = (inner_block_level, outer_tensor_level)` for NVFP4, `inner_block_level.scale_dtype == "float8_e4m3fn"`):**
    *   Encode order (exact float32 association): `s_global = jnp.where(amax_g == 0.0, jnp.float32(1.0), jnp.maximum(amax_g / (max_fmt * max_scale_fmt), jnp.float32(eps)))`, `s_block = quant_scale(amax_b / (max_fmt * s_global))`, `x_scaled = x_f32 / (s_block.astype(jnp.float32) * s_global)`.
    *   Decode order: `(q_f32 * s_block.astype(jnp.float32)) * s_global`. Stored in `scale` (inner block scales) and `global_scale` (outer float32 tensor scale) on `QArray` and `StaticQuantizer`, and supported by `DynamicQuantizer`, `fake_quant`, `quantize`, and `representable_range` (`LearnedQuantizer` supports single-level scales only in Design 01).
    *   Presets: `presets.mxfp4` (`fp4_e2m1fn`, `Block(-1, 32)` with `"float8_e8m0fnu"`), `presets.mxfp8` (`fp8_e4m3fn`, `Block(-1, 32)` with `"float8_e8m0fnu"`), `presets.nvfp4` (`fp4_e2m1fn`, `(Block(-1, 16) with "float8_e4m3fn", Tensor() with "float32")`), `presets.nvfp4_2d` (same with `Block2D((-2, -1), (16, 16))`).
*   **`CodebookFormat(name: str, levels: tuple[float, ...])`:** `levels` stored as a static `tuple[float, ...]` (`2 <= len(levels) <= 256`, validated so `f32_levels = np.asarray(levels, dtype=np.float32)` is all-finite, strictly ascending in `float32`, and spans zero `f32_levels[0] < 0.0 < f32_levels[-1]`; hashable for PyTree `aux_data`, e.g., 16-entry `"nf4"`; `outer_step_width = levels[-1] - levels[-2]`), `encode` maps `[qmin, qmax]` values to `uint4` (`<= 16` entries) or `uint8` (`<= 256` entries) indices (breaking ties toward even index; stochastic rounding picks between bracketing bins proportional to distance), `decode` indexes `jnp.asarray(levels, jnp.float32)[codes.astype(jnp.int32)]`.
*   **Odd integer widths (`int3`, `int5`–`int7`, `uint3`, `uint5`–`uint7`):** Stored live in the next wider native container (`int3`/`uint3` -> `int4`/`uint4`; `5..7`-bit -> `int8`/`uint8`), clipped strictly to $[-2^{b-1}, 2^{b-1}-1]$ (or narrow/unsigned equivalent). Checkpoint packing for `int3`/`uint3` uses `lanes = 2` with lane mask width `w = 8 // lanes` (4 bits/lane, identical to `int4`/`uint4`).

---

### Consumer Integration Contracts (Boundaries Only)

*   **Equimo:** Register Lignax node types (`QArray`, `FakeQuantized`, `DynamicQuantizer`, `StaticQuantizer`, `LearnedQuantizer`) in `equimo.core.parameters.module_tags` via `lignax.leaf_roles` (`"quant.frozen"` -> `"buffer"`, `"quant.scale"` / `"quant.zero_point"` -> `"quant.scale"` in `DEFAULT_NO_DECAY_TAGS`); adopt `lignax.deserialise_filter_spec` in checkpoint loaders; bind `PlanManifest.fingerprint()` (from `compile_plan` or `extract_manifest`) into `ModelLineage.quantization_fingerprint` and include integer `QArray.values` + `Encoding` in quantized model signatures; update `count_params` to read `QArray.logical_shape`; bump ONNX export opset from 18 to 21/23 when exporting INT4/FP8/blockwise models; wrap plugin-less static FP8 export in `lignax.export_ops.lowering_context(mode="plain_onnx")`; keep PEFT merging/construction on float or stripped models.
*   **Rollfast:** Wire `RNGStreams.quantization` into training-step `loss_fn` calls when stochastic quantization is used; pass the combined model into the post-update hook when invoking `lignax.clip_latent`; add `"quant.scale"` and `"quant.zero_point"` to `keep_fp32_tags` defaults; declare `lignax` as an optional extra (`jax>=0.11.1`).
*   **`jax2onnx`:** Bind Q/DQ lowering primitives to `lignax.export_ops.dequantize_linear` and `lignax.export_ops.quantize_dequantize_linear` once signatures freeze; verify no unlowered eligible quantizers remain in exported graphs via `expect_graph`.

## Alternatives Considered

### Alternative 1: Wrapping Qwix Instead of Writing a JAX-Only Core

*   **Pros:** Reuses an existing JAX quantization implementation covering integers, FP8, MX formats, and NVFP4.
*   **Cons:** Qwix registers `QArray` through Flax, pulling Flax into both Rollfast's and Equimo's dependency chains, and hooks into Flax module interception rather than pure PyTree rewrites.
*   **Reason for Rejection:** Keeping Flax out of Rollfast and Equimo is a strict dependency boundary, and Equinox models are PyTrees requiring explicit plan-based transforms rather than module interception.

### Alternative 2: Placing Neural Layers, Activation Sites, and Inference Engine Profiles in Lignax

*   **Pros:** Centralizes layer classes (`lignax.nn`), `acts=` activation plan rules, and ONNX/TensorRT/Qualcomm Neural Network (QNN) engine profiles (`export_onnx`, `verify_onnx`) inside one package.
*   **Cons:** Activations are not PyTree leaves, so Lignax cannot validate activation site names or catch dead `acts=` rules; engine profiles pull ONNX Runtime and TensorRT dependencies that Rollfast does not use.
*   **Reason for Rejection:** Violates the two-consumer ownership rule; capabilities tied to layer topology or export runtimes remain in Equimo.

### Alternative 3: Placing EMA Observer Leaves (`reap`) and Optimizer-State Codecs (`Split`/`Companded`) in Lignax

*   **Pros:** Provides built-in running-statistics observers and compressed optimizer-state storage inside the core library.
*   **Cons:** Stateful `reap` hooks lack a pure-JAX mechanism under `vmap` and `lax.scan` (whereas Rollfast carries non-optimized model state and Equimo owns `StatePolicy`), and `Split`/`Companded` are Rollfast-only optimizer codecs with shard-aware codebook IDs.
*   **Reason for Rejection:** Violates the two-consumer ownership rule; running-statistics state management stays in Equimo/Rollfast and optimizer codecs remain in Rollfast.

### Alternative 4: Global Registries for Training-Time Protocols and String DSL Rules (`"int4/channel"`)

*   **Pros:** Allows string-name registration for range estimators, gradient estimators, and PTQ algorithms, and makes plan specifications terser (`"int4/channel"`).
*   **Cons:** Training-time protocols are reconstructed from Python code and need no checkpoint lookup registry, while string rule syntax introduces a separate parser and grammar to maintain.
*   **Reason for Rejection:** Only `Format` requires a serialization registry; plans accept typed `QSpec` and preset objects directly.

### Alternative 5: Hidden `backend="auto"` Fallback Dispatch

*   **Pros:** Automatically degrades to software emulation when native hardware quantization kernels are unavailable.
*   **Cons:** Global warn-once mutable state obscures which execution path ran and masks silent performance or numerical regressions in CI.
*   **Reason for Rejection:** Backend selection must remain explicit so execution semantics are deterministic and auditable.

### Alternative 6: Single Flat `QSpec` Holding Storage Layout and Training Protocols

*   **Pros:** Eliminates one descriptor class between `Format` and `QSpec`.
*   **Cons:** Prevents JSON serialization without registries for range/gradient estimators, breaks PyTree hashability if scale arrays live in `range=fixed(...)`, and invalidates checkpoint fingerprints and `jax.jit` caches when only training hyperparameters change.
*   **Reason for Rejection:** Separating pure JSON-serializable `Encoding` from runtime `QSpec` prevents serialization failure, JIT cache churn, and fingerprint drift.

### Alternative 7: Kept-Axes `Channel(axes)` Convention

*   **Pros:** Mirrors unbatched PyTorch/ONNX conventions such as `Channel(0)`.
*   **Cons:** Inverted relative to `Block(axis, size)`, silently pools scales across stacked `lax.scan` leading axes, and causes 9x scale expansion on 4D Conv blocks.
*   **Reason for Rejection:** Reduction-oriented negative-from-right axes keep leading batch and scan dimensions independent by construction.

### Alternative 8: ONNX Opset 21 Masked Partial Edge Blocks in Initial Scope

*   **Pros:** Supports arbitrary non-divisible dimensions (e.g., ViT input channels `3`, head `1000`) with ONNX Opset 21 block parity.
*   **Cons:** Requires validity-mask plumbing across every Design 01 range estimator and planned sibling spec `Design 02` calibrator/GPTQ block loop (see [SITEMAP.md](./SITEMAP.md)) for layers typically skipped in quantization plans.
*   **Reason for Rejection:** Strict block divisibility keeps initial Design 01 and Design 02 math minimal while leaving masked partial blocks as an additive future enhancement.

### Alternative 9: Context-Dependent Signed `narrow` Bounds and Symmetric Unsigned `uint*` Formats

*   **Pros:** Context-dependent `narrow` gives balanced weights automatically under `symmetric=True`, and centered `uint*` maps directly to QNN `zp=128`.
*   **Cons:** Coupling `narrow` to `ScaleLevel.symmetric` risks ONNX activation fusion regressions on bare `INT8` ranges; centered `uint*` breaks the `symmetric=True <=> zero_point is None` invariant while zero-anchored `uint*` silently clips negative values.
*   **Reason for Rejection:** Explicit `narrow` ownership on `Format` and rejecting `uint*` with `symmetric=True` keep format bounds and zero-point presence invariant.

### Alternative 10: All-Integer `lax.bitcast_convert_type` Containers on `QArray`

*   **Pros:** Storing FP8 codes (`uint8`) and float scales (`uint32`/`uint16`) as integer bit patterns makes `eqx.is_inexact_array` structurally `False` on every `QArray` leaf and avoids 1-byte `ml_dtypes` `.npy` load crashes without a helper.
*   **Cons:** `jax2onnx` lowers `lax.bitcast_convert_type` to ONNX `BitCast`, which requires opset 26 and raises `NotImplementedError` across ONNX opsets 18–25.
*   **Reason for Rejection:** Incompatible with ONNX opsets 18–25; replaced by live native `ml_dtypes`, `stop_gradient`, `trainable_mask`, checkpoint `pack()`/`unpack()`, and `deserialise_filter_spec`.

### Alternative 11: Always In-Memory `uint8` Sub-Byte Lane Packing and Static `logical_shape` Metadata

*   **Pros:** Guarantees 2x (4-bit) to 4x (2-bit) host RAM and disk reduction without an explicit packing call.
*   **Cons:** Turns plugin-less ONNX export for `int4` into bitwise shift/mask unpack graphs instead of `INT4` initializers, breaks `to_onnx(..., state=...)` unless callers unpack manually, forces `jax2onnx` plugins to duplicate bit-packing logic, and static `logical_shape` in `aux_data` fails under `jax.vmap` and `lax.scan`.
*   **Reason for Rejection:** Live `QArray` stores native `ml_dtypes` (delegating sub-byte HBM layout to XLA backends that support it and keeping ONNX initializers typed), while `uint8` packing lives at the explicit `pack()`/`unpack()` checkpoint boundary via leading-axis-invariant `pad_last: int`.

### Alternative 12: Relying on Documentation Instead of Structural Safeguards and Plain-Primitive `aux_data`

*   **Pros:** Avoids shipping `leaf_roles`/`trainable_mask`/`decay_mask` helpers and permits Python `Enum`/`StrEnum` fields inside descriptors.
*   **Cons:** Under naive `eqx.is_inexact_array`, AdamW decays frozen `QArray.scale` at zero gradient, allocates 2x FP32 moments, breaks Equimo regularization/merging, and triggers `TypePromotionError` in Rollfast when FP8 enters trainable leaves; separately, Rollfast's exact-type plan fingerprinter rejects any `Enum` or non-`@dataclass` in PyTree `aux_data`.
*   **Reason for Rejection:** Silent model corruption and Rollfast runtime failures require structural guards (`stop_gradient`, `trainable_mask`/`decay_mask`, and frozen `@dataclass` nodes with plain-primitive `aux_data`).

### Alternative 13: `log_scale`, `softplus + eps`, or Direct Unnormalized Linear `scale` on `LearnedQuantizer`

*   **Pros:** `exp(log_scale)` guarantees positivity without clamping; unnormalized linear `scale` avoids storing a frozen `base_scale` leaf.
*   **Cons:** `max(exp(log_scale), eps)` locks at zero gradient below `eps`, overflows above `88.7`, and distorts LSQ gradients by a factor of `scale`; `softplus` attenuates gradients at small scales (`1e-4`); and unnormalized linear `scale` forces one learning rate across orders-of-magnitude per-layer scale differences under SGD.
*   **Reason for Rejection:** Normalized linear $s = s_0 \cdot u$ behind `.scale()` with an inward-passing lower-bound STE keeps scales positive, layer-uniform, and aligned with linear LSQ dynamics.

### Alternative 14: Frozen/Disallowed Learned `zero_point` and Uniform `eps` Zero-Tensor Fallback

*   **Pros:** Freezing or banning learned `zero_point` avoids a second trainable parameter group; continuous `max(raw_scale, eps)` avoids a zero discontinuity.
*   **Cons:** Disallowing learned `zero_point` blocks asymmetric/unsigned LSQ+ QAT; clamping all-zero tensors to `eps = 1e-7` traps zero-initialized weights under `ste_clipped`/`clip_latent`, whereas a fixed `1.0` scale on `LearnedQuantizer` creates a `[-0.5, +0.5]` deadzone.
*   **Reason for Rejection:** Asymmetric `LearnedQuantizer` supports inward-STE-bounded `raw_zero_point`, dynamic/PTQ zero tensors use `scale = 1.0`, and `LearnedQuantizer.init` uses `zero_init_scale` (`1e-2` default) with centered asymmetric `zp_init`.

### Alternative 15: Silent No-Op `clip_latent(include_learned=False)` and Unfloored `learned_margin=0.5`

*   **Pros:** Avoids touching LSQ outer-tail gradients by skipping learned ranges unless opted in.
*   **Cons:** Because `DynamicQuantizer` is a no-op for clipping, skipping learned ranges turns `clip_latent(model)` into a silent no-op for both primary QAT modes; without a `>= 2 * ULP` floor, a `0.5`-step margin collapses onto `s * qmax` under BF16 rounding for `int8` (`qmax=127`), zeroing LSQ scale growth.
*   **Reason for Rejection:** `clip_latent` operates on both static and learned ranges using a dtype-ULP-floored, finite-clamped margin built on `format.outer_step_width`.

### Alternative 16: Flat-Map-Only Plans and Post-Hoc `KeyPath` Replay

*   **Pros:** Eliminates the recursive PyTree walker (~150 lines) and reuses JAX's flat leaf iterator via `getattr`/`__getitem__`.
*   **Cons:** Flat-map-only plans degrade standalone JAX usability, and post-hoc `KeyPath` replay fails on `FlattenedIndexKey` containers and nested wrappers (`LoRALinear(base=Linear)`).
*   **Reason for Rejection:** Recursive single-level PyTree walking with declarative predicates supports standalone JAX, `FlattenedIndexKey` containers, and nested wrappers uniformly.

### Alternative 17: Python `hash(path)` PRNG Derivation and Duplicated Template Formulas

*   **Pros:** Avoids `hashlib.blake2b` calls and avoids sharing layout math with `quantize()`.
*   **Cons:** Python `hash()` varies across processes (`PYTHONHASHSEED`) and 32-bit hashes suffer birthday collisions near ~65K leaves; separate hand-written template/bit formulas drift from `quantize()` and `pack()`, whereas uncached per-leaf `jax.eval_shape(quantize)` adds seconds of CPU trace overhead on large unstacked PyTrees.
*   **Reason for Rejection:** 64-bit `blake2b` path hashing with explicit `layer_index`/`partition_axes` folding guarantees cross-process determinism, and a single shared pure-Python `encoding.layout(...)` (conformance-tested against `jax.eval_shape(quantize)`) eliminates both drift and JAX trace overhead.

### Alternative 18: Shipping `grids()`/`grid_bound` in Design 01

*   **Pros:** Locks Rollfast grid-rounding contracts immediately.
*   **Cons:** No consumer exists before Rollfast implements grid-aware parameter storage, and combined-model data flow remains unsettled.
*   **Reason for Rejection:** Deferred until Rollfast's grid-aware storage work; Design 01 exposes `round_to` and `representable_range` only.

### Alternative 19: Custom `jax.extend.core.Primitive` for `export_ops` Lowering

*   **Pros:** Survives both import-by-value aliasing and inner `@jax.jit` trace caching without `ContextVar` state or monkey-patching.
*   **Cons:** Requires maintaining MLIR lowering, `vmap` batching, JVP/transpose AD, and DCE rules against semi-private `jax.extend.core` APIs across JAX releases, and breaks zero-plugin `jax2onnx.to_onnx` fallback unless every exporter recognizes the custom primitive.
*   **Reason for Rejection:** Module-attribute lookup plus `ContextVar` `lowering_context` preserves pure-JAX AD/vmap/DCE and plugin-less `to_onnx` fallback while remaining provisional for future reassessment if upstream `jax2onnx` requests a primitive.

### Alternative 20: Freezing `jax2onnx` Signatures Around Packed `QArray`s

*   **Pros:** Locks `jax2onnx` plugin signatures immediately around Lignax's storage container.
*   **Cons:** Couples upstream converter code to Lignax's bit-packing and PyTree internals before QAT/PTQ integration completes.
*   **Reason for Rejection:** `lignax.export_ops` exposes flat unpacked array-level functions kept provisional until export integration aligns upstream.

### Alternative 21: Splitting Design 01 into `01a`/`01b` or Cutting to an Integer-Only Spec

*   **Pros:** Separating plan APIs from numerics isolates churn; cutting to integers reduces initial code volume.
*   **Cons:** Splitting expands the three-design [SITEMAP.md](./SITEMAP.md) and separates node definitions from the lifecycle transforms that construct them; an integer-only spec forces a schema rewrite when FP8/FP4 and multi-level `Encoding.scales` arrive.
*   **Reason for Rejection:** One `01-core-spine.md` document with four acyclic internal layers keeps the unified `Encoding` schema intact while marking Layer 4 provisional until validated.

---

## Risks & Mitigations

*   **Checkpoint and metadata deserialization security:**
    *   *Risk:* Loading untrusted `.npy` checkpoints via `numpy.load` risks arbitrary code execution via `pickle`; loading untrusted `PlanManifest` or `QuantPlan` JSON could trigger arbitrary module imports via `type_qualname` or memory exhaustion via huge codebooks; seven 1-byte `ml_dtypes` share `.npy` descriptor `<V1`, allowing silent dtype reinterpretation if a checkpoint and manifest mismatch.
    *   *Mitigation:* `deserialise_filter_spec` parses custom 1-byte `ml_dtypes` via a direct `.npy` header reader (`numpy.lib.format.read_magic` + v1 `<H` / v2–v3 `<I` `header_len <= 65536` check prior to `f.read(header_len)` + `ast.literal_eval` + single-buffer `uint8` `readinto` + `.view(x.dtype)`, zero `pickle`) and passes `allow_pickle=False` to all `jnp.load`/`np.load` fallback calls. `QuantPlan.from_dict()` matches `type_qualname` strictly against ancestor MRO strings with zero dynamic `importlib` calls; `PlanManifest.from_dict()` and `QuantPlan.from_dict()` enforce explicit payload bounds (max `100_000` manifest entries, `1_000` plan rules, predicate nesting depth `32`, `256` codebook levels). `lignax.formats.register` is explicitly a trusted-caller API. Loaders pass `checkpoint_manifest=` to `verify_plan_compatibility` to verify fingerprint agreement prior to calling `deserialise_filter_spec`.
*   **CPU trace-time latency on large unstacked PyTrees:**
    *   *Risk:* Uncached per-leaf `jax.eval_shape` calls on 20k–50k-leaf unstacked models (e.g., Mixture-of-Experts PyTrees) incur $O(\text{leaves})$ JAX tracing overhead (tens of seconds on CPU), even with zero device allocation.
    *   *Mitigation:* Share one pure-Python `encoding.layout(shape, compute_dtype, *, packed=False)` shape/dtype calculator across `quantize` validation, `converted_template`, `storage_bits`, and `explain` (`< 1 ms` for 50k-leaf trees, zero JAX tracing, zero process-global cache state, verified against `jax.eval_shape(quantize)` in conformance tests). Reserve per-call locally memoized `jax.eval_shape` (keyed by `(QSpec, shape, weight_dtype, compute_dtype)`) strictly for `prepared_template`.
*   **XLA fast-math and FMA contraction divergence:**
    *   *Risk:* Default XLA CPU/GPU compiler flags may hoist reciprocals (`x * (1/scale)`) or fuse `q * scale - zp * scale`, flipping 1-ULP half-integer ties relative to reference ONNX `QuantizeLinear`/`DequantizeLinear`.
    *   *Mitigation:* Compute explicit `x_f32 / scale` and compute exact integer `delta = q_f32 - zp_f32` prior to `* scale`; verify ONNX bit-parity under `XLA_FLAGS=--xla_cpu_enable_fast_math=false` and verify eager-vs-`jit` `fake_quant`/`quantize().dequantize()` parity under default flags.
*   **`export_ops` inner-`@jax.jit` trace-cache bypass and upstream `jax2onnx` drift:**
    *   *Risk:* JAX's JIT cache does not key on `ContextVar` state or module globals, so any submodule already compiled under `@jax.jit` or `@eqx.filter_jit` before entering `lowering_context(...)` silently replays its cached plain-arithmetic jaxpr; additionally, upstream `jax2onnx` plugin conventions may evolve.
    *   *Mitigation:* Keep `lignax.export_ops` free of import-time `@jax.jit`, require export tracing to wrap the outermost jitted entry point inside `lowering_context(...)`, validate exported graphs with `expect_graph` assertions for zero unlowered eligible quantizers, and keep Layer 4 explicitly **Provisional** until upstream `jax2onnx` alignment.
*   **Distributed `shard_map` replicated-axis divergence and packed `axis=-1` sharding:**
    *   *Risk:* Passing a replicated mesh axis (e.g., tensor-parallel axis on a replicated weight) in `partition_axes` folds distinct `axis_index` values per rank, causing silent cross-rank divergence; separately, sharding a `packed=True` `QArray` with `pad_last > 0` along `axis == -1` cannot be detected from local shard shapes inside `shard_map`.
    *   *Mitigation:* Reject bare `str` `partition_axes` with `TypeError`, document that GSPMD (`jax.jit` + `NamedSharding`) keeps `partition_axes=None`, accept a per-leaf `(canonical_path, weight) -> tuple[str, ...]` selector for hybrid FSDP+TP subtrees, and provide host-side `validate_sharding(tree, shardings, *, mesh=None)` to reject `packed=True` + `pad_last > 0` (or non-divisible packed shard width) on sharded `axis == -1` prior to `shard_map`.

---

## Open Questions

*   **Question 1 — Upstream `jax2onnx` hook adoption (external dependency, Layer 4 freeze gate):** Whether the `jax2onnx` maintainer prefers in-tree plugins under `jax2onnx/plugins/lignax/` or external plugin registration, and whether the lowering binds via `lignax.export_ops.lowering_context(...)` or `MonkeyPatchSpec`. This gates freezing Layer 4 `export_ops` signatures, not Layers 1–3.

---

## Non-Functional Requirements

*   **Memory and Performance:**
    *   FP8/FP4 emulation uses integer-ALU `uint32` bit manipulation, avoiding `optimization_barrier` round-trips and float-narrowing casts so XLA can fuse elementwise arithmetic without `simplify-fp-conversions` elision.
    *   `quantizer_health` and `clip_latent(..., return_metrics=True)` must execute as pure JAX operations with zero host-device synchronization inside `jit`.
    *   `converted_template`, `storage_bits`, and default `explain(..., check_values=False)` must allocate zero device memory and execute in $O(\text{leaves})$ pure-Python `encoding.layout` traversal without JAX tracing; `prepared_template` must allocate zero device memory in $O(\text{unique signatures})$ per-call memoized `jax.eval_shape` traces.
    *   Scoped `resolve` inside `lax.scan` and `jax.checkpoint` must prevent 4x–8x peak HBM expansion during scanned inference and QLoRA `value_and_grad`, to be verified via `compiled.memory_analysis()`.
*   **Determinism and Numerical Reproducibility:**
    *   Cross-process stochastic rounding determinism must hold via 64-bit `hashlib.blake2b` canonical path hashing combined with caller-supplied `layer_index` and `partition_axes` folding.
    *   Integer `"nearest"` arithmetic must match reference ONNX `QuantizeLinear`/`DequantizeLinear` bit-for-bit in float32 when `--xla_cpu_enable_fast_math=false`, and `fake_quant(x, spec) == quantize(x, spec).dequantize(x.dtype)` must hold bit-for-bit for all finite inputs under both eager execution and `jax.jit` with default XLA flags.
*   **Persistence, Compatibility, and Rollout Safety:**
    *   `GetAttrKey` field names on Layer 2 nodes, `Encoding`-determined child presence, and the LSB-first `pack()`/`unpack()` byte layout are versioned wire contracts that must be covered by golden byte-vector regression tests.
    *   `PlanManifest` JSON must maintain `"schema_version": 1`, deterministic canonical `"sha256:..."` fingerprinting (over `(schema_version, entries)` excluding `lignax_version`), and fail-closed deserialization on unknown versions, keys, or unregistered formats.
    *   Layer 4 `lignax.export_ops` signatures and microscaling/codebook/odd-width extensions remain provisional until validated by Equimo QAT/PTQ, CPU/GPU conformance runs, and upstream `jax2onnx` alignment.

---

## Future Improvements

*   **ONNX Opset 21 masked partial edge blocks:** Relax strict `Block`/`Block2D` divisibility additively via static trace-time validity masks (`where=valid`, zero overhead on divisible dimensions) if non-skipped ViT layers require partial edge blocks.
*   **Rollfast grid-bound parameter rounding contract:** Add static `grid_specs(model)` and trace-time `grids(model) -> BoundGrid(spec, scale)` (rejecting only LSQ's genuine $\text{round}(w/s) - w/s \equiv 0$ degeneracy) when Rollfast implements grid-aware parameter storage.
*   **Self-service hardware cast-elision canary:** Once planned sibling spec `Design 03` (see [SITEMAP.md](./SITEMAP.md)) introduces `capabilities()`, probe `f32 -> fp8/fp4 -> f32` against the integer-ALU oracle so callers can opt into `emulation="native_cast"` once XLA fixes `simplify-fp-conversions`.
*   **Deferred minor utilities:** `Log2Format`, additional `presets` catalog entries, `export_class(encoding, opset)`, `QArray` signed-to-unsigned re-encoding (for Equimo QNN profiles), `absmean` and `rms` range estimators, and `"noise"` rounding mode.

---

## Detailed Implementation Plan

### Phasing & Checkpoints

Implementation is partitioned into six incremental, DAG-aligned phases (`Layer 1 <- export_ops <- Layer 2 <- Layer 3`). Every phase leaves the repository buildable and testable using only modules created in that phase or earlier:

1.  **Phase 1 — Packaging, Errors, and Test Scaffold:** Items 1 (`pyproject.toml`), 2 (`uv.lock`), 6 (`src/lignax/errors.py`), and 22 (`tests/conftest.py`).
    *   *Checkpoint:* `uv sync --locked && uv run --locked ruff check . && uv run --locked ty check .`
2.  **Phase 2 — Layer 1 Rounding, Formats, Spec, Presets, and Numerics:** Items 7 (`src/lignax/rounding.py`), 8 (`src/lignax/formats.py`), 9 (`src/lignax/spec.py`), 10 (`src/lignax/presets.py`), 11 (`src/lignax/numerics.py`), 23 (`tests/test_formats_conformance.py`), and 24 (`tests/test_numerics_and_ste.py`).
    *   *Checkpoint:* `uv run --locked pytest tests/test_formats_conformance.py tests/test_numerics_and_ste.py && XLA_FLAGS=--xla_cpu_enable_fast_math=false uv run --locked pytest tests/test_formats_conformance.py tests/test_numerics_and_ste.py && uv run --locked ruff check . && uv run --locked ty check .`
3.  **Phase 3 — Layer 4.1 Provisional Export Lowering Seam:** Items 12 (`src/lignax/export_ops.py`) and 29 (`tests/test_export_ops.py` Layer 1/4.1 hook, `mode="plain_onnx"`, and AST import-graph checks).
    *   *Checkpoint:* `uv run --locked pytest tests/test_export_ops.py && uv run --locked ruff check . && uv run --locked ty check .`
4.  **Phase 4 — Layer 2 Storage and QAT PyTree Nodes:** Items 13 (`src/lignax/packing.py`), 14 (`src/lignax/qarray.py`), 15 (`src/lignax/quantizer.py`), 25 (`tests/test_qarray_and_packing.py`), 26 (`tests/test_quantizer.py`), and Layer 2 routing assertions in `tests/test_export_ops.py`.
    *   *Checkpoint:* `uv run --locked pytest tests/test_qarray_and_packing.py tests/test_quantizer.py tests/test_export_ops.py && uv run --locked ruff check . && uv run --locked ty check .`
5.  **Phase 5 — Layer 3 Plans, Lifecycle, Roles, Hygiene, and Public Entry Point:** Items 16 (`src/lignax/paths.py`), 17 (`src/lignax/plan.py`), 18 (`src/lignax/lifecycle.py`), 19 (`src/lignax/roles.py`), 20 (`src/lignax/hygiene.py`), 21 (`src/lignax/__init__.py`), 27 (`tests/test_hygiene.py`), and 28 (`tests/test_plans_and_lifecycle.py`).
    *   *Checkpoint:* `uv run --locked coverage run -m pytest && uv run --locked coverage report && uv run --locked --no-dev python -c "import sys, lignax; banned = {'equinox', 'flax', 'optax', 'onnx', 'onnxruntime', 'tensorrt'}; assert not (banned & set(sys.modules))"`
6.  **Phase 6 — CI, Documentation, and Release Build:** Items 3 (`.gitlab-ci.yml`), 4 (`README.md`), and 5 (`src/lignax/EGM.md`).
    *   *Checkpoint:* Run every command in `### Verification Plan` end-to-end.

### Target Files to Create/Modify

`devenv.nix` is intentionally left unmodified (`enterTest` remains the lightweight `import lignax` smoke check, while full `pytest` and branch-coverage runs execute via local `uv run --locked` and `.gitlab-ci.yml`).

#### 1. `pyproject.toml` (Modify)
*   **Type / Scope:** Package configuration and dependency manifest.
*   **Proposed Changes:**
    *   Add `jax>=0.11.1` and `ml-dtypes>=0.5.0` to `[project].dependencies` (excluding `equinox`, `flax`, `optax`, `onnx`, `onnxruntime`, and `tensorrt`).
    *   Add `pytest>=9.0.0` and `coverage[toml]>=7.6.0` to `[dependency-groups].dev`.
    *   Configure `[tool.pytest.ini_options]` (`testpaths = ["tests"]`), `[tool.coverage.run]` (`branch = true`, `source = ["src/lignax"]`), and `[tool.coverage.report]` (`fail_under = 90`). Omit `[tool.ty.src]` so `uv run --locked ty check .` type-checks both `src/lignax/` and `tests/` consistently.

#### 2. `uv.lock` (Modify)
*   **Type / Scope:** Dependency lockfile.
*   **Proposed Changes:** Regenerate via `uv lock` after updating `pyproject.toml` so CI and local environments resolve identical `jax`, `ml-dtypes`, `pytest`, and `coverage` versions under `--locked`.

#### 3. `.gitlab-ci.yml` (Modify)
*   **Type / Scope:** CI pipeline configuration.
*   **Proposed Changes:**
    *   Update the `test` stage to run:
        1.  `uv run --locked --no-dev python -c "import sys, lignax; banned = {'equinox', 'flax', 'optax', 'onnx', 'onnxruntime', 'tensorrt'}; assert not (banned & set(sys.modules))"`
        2.  `uv run --locked coverage run -m pytest && uv run --locked coverage report`
        3.  `XLA_FLAGS=--xla_cpu_enable_fast_math=false uv run --locked pytest tests/test_formats_conformance.py tests/test_numerics_and_ste.py`

#### 4. `README.md` (Modify)
*   **Type / Scope:** Repository root documentation.
*   **Proposed Changes:** Replace the scaffold notice with an overview of Lignax's four-layer API, minimum `jax>=0.11.1` and `ml-dtypes>=0.5.0` requirements, the `uv run --locked pytest` and `coverage` development commands, and a link to `./docs/designs/01-core-spine.md`. Use CommonMark syntax only (no GFM pipe tables) because `.gitlab-ci.yml` runs `uv run --locked mdformat --check --wrap 120 ./*.md src` and `pyproject.toml` installs plain `mdformat` without `mdformat-gfm`.

#### 5. `src/lignax/EGM.md` (Create)
*   **Type / Scope:** Per-directory engineering documentation (per repository `AGENTS.md`).
*   **Proposed Changes:** Document module boundaries, the 12-tier runtime import DAG (`errors <- rounding <- formats <- spec <- {presets, numerics} <- export_ops (Layer 4.1) <- packing <- {qarray, quantizer} <- paths <- {plan, roles, hygiene} <- lifecycle <- __init__`, separating import order from `Normative`/`Provisional` stability tiers), the `@dataclass(frozen=True, eq=False)` `GetAttrKey` / `aux_data` invariants, and the rule prohibiting import-time `@jax.jit` decoration on `export_ops`. Use CommonMark syntax only (no GFM pipe tables) to pass `mdformat --check --wrap 120 ./*.md src`.

#### 6. `src/lignax/errors.py` (Create)
*   **Type / Scope:** Core exception module (Layer 1 — zero `lignax` imports).
*   **Proposed Changes:**
    *   Define `LignaxError(Exception)`.
    *   Define `PartitionedNodeError(LignaxError, TypeError)` with constructor `(self, path: str, node_type: str, missing_fields: tuple[str, ...])` and attributes `.path`, `.node_type`, `.missing_fields`, raised when Whole-Node Integrity checks detect `None` on any expected dynamic child of `FakeQuantized`, `StaticQuantizer`, `LearnedQuantizer`, or `QArray`, with a message directing the caller to pass the combined model.
    *   Define `PlanCompatibilityError(LignaxError, ValueError)` with constructor `(self, *, missing_paths: tuple[str, ...] = (), invalid_dtype_paths: dict[str, str] | None = None, shape_errors: dict[str, str] | None = None, fingerprint_mismatch: tuple[str, str] | None = None)` normalizing `None` dicts to `{}` on `.invalid_dtype_paths` (mapping path to actual dtype/type string) and `.shape_errors` (mapping path to shape/divisibility error message), storing `.missing_paths: tuple[str, ...]`, and storing `.fingerprint_mismatch: tuple[str, str] | None` ordered as `(expected_fingerprint, checkpoint_fingerprint)`.

#### 7. `src/lignax/rounding.py` (Create)
*   **Type / Scope:** Shared rounding and Straight-Through Estimator primitives (Layer 1 — imports `jax` only, using `TYPE_CHECKING` for `Format`).
*   **Proposed Changes:**
    *   Implement `round_to(x: Array, mode: str, *, key: Array | None = None) -> Array` (raising `ValueError` if `mode` is outside `{"nearest", "stochastic", "floor"}`): `"nearest"` (`jnp.rint`), `"floor"` (`jnp.floor`), and `"stochastic"` (`jax.random.bits(key, x.shape, dtype=jnp.uint32)`, `(bits >> 9).astype(jnp.float32) * jnp.float32(2.0**-23)`, binary increment cast via `.astype(x.dtype)` so output dtype matches `x.dtype` across all modes, `jnp.isfinite` guard, `ValueError` when `key is None`; non-`None` `key` ignored for `"nearest"`/`"floor"`).
    *   Implement `_hard_clip(v: Array, lo: Array | float, hi: Array | float) -> Array` using strict inequalities `jnp.where(v < lo, lo, jnp.where(v > hi, hi, v))` and `@jax.custom_jvp` `_ste_decoupled(surrogate: Array, primal: Array) -> Array` returning `primal` directly in forward (`0` forward FLOPs, enabling forward-only `jit` DCE of `_hard_clip` and preserving `-0.0`, finite outliers, stochastic jumps, and `±Inf`/`NaN` bit-for-bit) and `(primal, d_surrogate)` in `_ste_decoupled.defjvp` (`0` bytes saved on the VJP residual tape).
    *   Implement `@jax.custom_vjp` `_ste_lower_bound(u: Array, eps: float) -> Array` (forward `jnp.maximum(u, eps)`, backward passes `g` when `(u > eps) | (g < 0)`) and `@jax.custom_vjp` `_ste_box_bound(u: Array, lo: float, hi: float) -> Array` (forward `jnp.clip(u, lo, hi)`, backward passes `g` when `((u > lo) & (u < hi)) | ((u <= lo) & (g < 0)) | ((u >= hi) & (g > 0))`).
    *   Implement `@functools.partial(jax.custom_jvp, nondiff_argnums=(1,))` `_grad_scale(x: Array, factor: float) -> Array` (identity primal; forward JVP multiplies tangent `dx` by `jnp.asarray(factor, dtype=dx.dtype)`, automatically supporting `jvp`, `vjp`, `grad`, and `vmap` for `LearnedQuantizer` `"lsq"` or explicit positive finite `float` multipliers).
    *   Define `GradientEstimator` protocol (`__call__(self, x_f32: Array, scale: Array, zp_f32: Array | None, format: Format, rounding: str, key: Array | None, out_dtype: DTypeLike, *, global_scale: Array | None = None) -> Array`, requiring `float32` `scale`, `zp_f32`, and `global_scale` broadcast-compatible with `x_f32`) and implement top-level named functions `ste_clipped` and `ste_identity` via `_ste_decoupled` matching Section 1.3's Inner Decoupled STE (`eff_scale = scale if global_scale is None else scale * global_scale`, encode `x_f32 / eff_scale`, decode `(q_f32 * scale)` or `(q_f32 * scale) * global_scale`, canonicalizing `-0.0 -> +0.0` only when `not format.is_floating`, and preserving `"fp8_e5m2"` `±Inf` and `FloatFormat` `-0.0`).

#### 8. `src/lignax/formats.py` (Create)
*   **Type / Scope:** Element grids, lane-width helpers, and single format registry (Layer 1, plus Layer 4.2 provisional extensions — imports `rounding.py` only).
*   **Proposed Changes:**
    *   Implement pure-Python packing layout helpers `lanes_per_byte(bits: int) -> int` (`4` for `bits <= 2`, `2` for `3 <= bits <= 4`, `1` for `bits >= 5`) and `compute_pad_last(logical_last: int, bits: int) -> int` (`(-logical_last) % lanes_per_byte(bits)`), shared by `spec.py` and Layer 2 `packing.py`.
    *   Define the `Format` protocol with members `name: str`, `bits: int`, `native_dtype: str`, `is_floating: bool`, `supports_zero_point: bool`, `qmin: float`, `qmax: float`, `outer_step_width: float`, 3-argument `quantize_elements(self, x_scaled: Array, rounding: str, key: Array | None) -> Array` (unshifted grid space; no `zero_point` parameter), `encode(self, q_float32: Array) -> Array`, `decode(self, codes: Array) -> Array`, and `to_descriptor(self) -> dict[str, Any]`.
    *   Implement `@dataclass(frozen=True)` `IntFormat(bits: int, signed: bool, narrow: bool)` (`bits` in `{2, 3, 4, 5, 6, 7, 8, 16}`, else `ValueError`; `outer_step_width = 1.0`):
        *   Built-in registry names (looked up via `formats.get(name)`; not exported as separate module-level attributes): `"int2"`, `"int2_narrow"` (canonical `.name = "int2_narrow"`, `"ternary"` registered as an alias pointing to the same instance, `supports_zero_point = False`), `"int4"`, `"int4_narrow"`, `"int8"`, `"int8_narrow"`, `"int16"`, `"int16_narrow"`, `"uint2"`, `"uint4"`, `"uint8"`, `"uint16"` (`narrow=True` on unsigned raises `ValueError`).
        *   Layer 4.2 provisional odd widths: `"int3"`, `"int3_narrow"`, `"int5"`/`"int5_narrow"`–`"int7"`/`"int7_narrow"`, `"uint3"`, `"uint5"`–`"uint7"` mapped to the next wider native container (`"int4"`/`"uint4"` or `"int8"`/`"uint8"`).
        *   `IntFormat.encode` sanitizes `NaN -> 0` and `-Inf -> qmin, +Inf -> qmax` prior to integer cast; `to_descriptor()` returns `{"kind": "int", "bits": self.bits, "signed": self.signed, "narrow": self.narrow}`.
    *   Implement `@dataclass(frozen=True)` `FloatFormat(name: str, e: int, m: int, bias: int, has_inf: bool, has_nan: bool = True)` for `"fp8_e4m3fn"` (`has_inf=False, has_nan=True`, `outer_step_width = 32.0`), `"fp8_e5m2"` (`has_inf=True, has_nan=True`, `outer_step_width = 8192.0`), and `"fp4_e2m1fn"` (`has_inf=False, has_nan=False`, `outer_step_width = 2.0`):
        *   `quantize_elements` propagates `NaN` in float32 across all `FloatFormat`s, evaluates subnormal magnitudes (`|x_scaled| < 2**(1 - bias)`) via exact power-of-two float32 scaling `round_to(x_scaled * 2**(bias + m - 1), rounding, key=key) * 2**(1 - bias - m)` preserving `-0.0` sign (unbiased for `"stochastic"`), and evaluates normal magnitudes (`|x_scaled| >= 2**(1 - bias)`) via constant-shift (`23 - m`) `uint32` bit manipulation (`lax.bitcast_convert_type`), clamping `±Inf` to `±qmax` when `not has_inf` and preserving `±Inf` while saturating finite overflows at `±57344.0` on `"fp8_e5m2"`.
        *   `FloatFormat.encode` clamps all non-`NaN` values (`±Inf` included) to `[-qmax, qmax]` when `not has_inf`, clamps finite overflows `> qmax` while preserving `±Inf` when `has_inf`, and sanitizes `NaN -> +0.0` when `not has_nan` prior to `.astype(ml_dtypes)`; `to_descriptor()` returns `{"kind": "float", "name": self.name}`.
    *   Implement Layer 4.2 provisional `@dataclass(frozen=True)` `CodebookFormat(name: str, levels: tuple[float, ...])` enforcing `2 <= len(levels) <= 256` where `f32_levels = np.asarray(levels, dtype=np.float32)` is all-finite, strictly ascending in `float32`, and spans zero (`f32_levels[0] < 0.0 < f32_levels[-1]`), `bits = math.ceil(math.log2(len(levels)))`, `native_dtype = "uint4"` if `len(levels) <= 16` else `"uint8"`, `qmin = levels[0]`, `qmax = levels[-1]`, `outer_step_width = levels[-1] - levels[-2]`, `decode` indexing `jnp.asarray(levels, jnp.float32)[codes.astype(jnp.int32)]`, `to_descriptor() -> {"kind": "codebook", "name": self.name, "levels": list(self.levels)}`, and built-in `"nf4"` with exact QLoRA 16-value tuple `NF4_LEVELS = (-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0)`.
    *   Implement the single format registry: `register(kind: str, factory: Callable[[dict[str, Any]], Format], *, aliases: Sequence[tuple[str, Format]] = ())`, `get(name: str) -> Format`, `from_native_dtype(native_dtype: str, *, qmin: float | None = None, qmax: float | None = None) -> Format` (returning the canonical full-width element format when `qmin` and `qmax` are both `None`, resolving the exact matching built-in `IntFormat`—including narrow and odd widths—or verifying `(qmin, qmax) == (fmt.qmin, fmt.qmax)` on `FloatFormat` when both are supplied, and raising `ValueError` on `"float8_e8m0fnu"`, single-sided bounds, or unknown/mismatched pairs), `from_descriptor(d: dict[str, Any]) -> Format`, and `list_formats() -> tuple[str, ...]`, rejecting overwrites of built-in names or kinds with `ValueError`.

#### 9. `src/lignax/spec.py` (Create)
*   **Type / Scope:** Declarative granularities, `Encoding`, `EncodingLayout`, `storage_bits`, and `QSpec` (Layer 1, plus Layer 4.2 provisional extensions — imports `errors`, `rounding`, `formats`; executes zero JAX array ops).
*   **Proposed Changes:**
    *   Implement `@dataclass(frozen=True)` granularities with negative-from-right reduced axes (rejecting empty `reduce_axes == ()`, duplicate axes, or raw `ax >= 0` with `ValueError`), strict divisibility/disjointness/0D/zero-length validation, pure-Python blocked-view shape helpers shared by `numerics`, `export_ops`, and `hygiene`, and JSON round-trip schemas:
        *   `Tensor(reduce_axes: tuple[int, ...] | None = None)` -> `{"kind": "tensor", "reduce_axes": list(reduce_axes) if reduce_axes is not None else None}`
        *   `Channel(reduce_axes: tuple[int, ...])` -> `{"kind": "channel", "reduce_axes": list(reduce_axes)}` (plus convenience constructors `per_channel_linear`, `per_channel_conv2d`, `per_token`)
        *   `Block(axis: int, size: int, reduce_axes: tuple[int, ...] = ())` -> `{"kind": "block", "axis": axis, "size": size, "reduce_axes": list(reduce_axes)}`
        *   Layer 4.2 provisional `Block2D(axes: tuple[int, int] = (-2, -1), sizes: tuple[int, int] = (16, 16))` -> `{"kind": "block2d", "axes": list(axes), "sizes": list(sizes)}`
    *   Implement `@dataclass(frozen=True) class EncodingLayout(values: jax.ShapeDtypeStruct, scale: jax.ShapeDtypeStruct, zero_point: jax.ShapeDtypeStruct | None, global_scale: jax.ShapeDtypeStruct | None, compute_dtype: str, packed: bool, pad_last: int)` with `.nbytes -> int` summing `math.prod(s.shape) * np.dtype(s.dtype).itemsize` across non-`None` `ShapeDtypeStruct` fields.
    *   Implement `@dataclass(frozen=True)` `ScaleLevel` and `Encoding` with eager validation (`scale_dtype in {"float32", "float8_e8m0fnu", "float8_e4m3fn"}`; `1 <= len(scales) <= 2`; rejecting `symmetric=False` when `not format.supports_zero_point` or `scale_dtype != "float32"`; rejecting `uint*` + `symmetric=True`; when `len(scales) == 2`, requiring `scales[0].granularity` in `{Block, Block2D}` with `scales[0].symmetric == True` and `scales[0].scale_dtype == "float8_e4m3fn"`, and `scales[1] == ScaleLevel(Tensor(), "float32", True)`), lossless `to_dict()` / `from_dict()`, pure-Python `Encoding.layout(shape: tuple[int, ...], compute_dtype: DTypeLike, *, packed: bool = False) -> EncodingLayout` (normalizing `compute_dtype` via `jnp.dtype(compute_dtype).name` and `effective_packed = bool(packed and len(shape) > 0 and self.format.bits <= 4)` so 0D and `bits >= 5` no-ops match `QArray.pack()`), and `storage_bits(encoding: Encoding, shape: tuple[int, ...], *, packed: bool = True) -> int` (`encoding.layout(shape, "float32", packed=packed).nbytes * 8`).
    *   Implement pure declarative `@dataclass(frozen=True)` range descriptors `AbsMax()`, `MinMax()`, `Fixed()`, and `Learned(init: str | None = None, grad_scale: str | float | None = None, zero_init_scale: float = 1e-2)` with lowercase module-level aliases (`absmax = AbsMax()`, `minmax = MinMax()`, `fixed = Fixed()`, `learned = Learned`), plus the `CustomRangeEstimator` structural protocol (`estimate(self, x_f32: Array, encoding: Encoding, eps: float) -> tuple[Array, Array | None, Array | None]`, for custom user range estimators) and exported union alias `RangeEstimator = AbsMax | MinMax | Fixed | Learned | CustomRangeEstimator`, and re-export `GradientEstimator`, `ste_clipped`, and `ste_identity` from `rounding.py`.
    *   Implement `@dataclass(frozen=True)` `QSpec` validating `rounding in {"nearest", "stochastic", "floor"}`, positive finite `eps`, rejecting `absmax` with `symmetric=False` and `minmax` with `symmetric=True`, validating `self.range` when `isinstance(self.range, Learned)` (`init in {None, "absmax", "minmax"}` matching symmetry, positive finite `zero_init_scale`, `grad_scale` in `{None, "lsq"}` or positive finite `float`, rejecting `grad_scale="lsq"` on non-`IntFormat`, rejecting `ste_identity`, and rejecting `len(encoding.scales) > 1` or `encoding.scales[0].scale_dtype != "float32"`), validating Section 2.1's exact-`type()` plain-primitive `aux_data` allowlist (rejecting `StrEnum`/`IntEnum` and `bool`-as-`int`) on custom estimators, and implementing `to_dict()` / `from_dict()` (`{"encoding": self.encoding.to_dict(), "range": {"kind": "absmax" | "minmax" | "fixed"} | {"kind": "learned", "init": ..., "grad_scale": ..., "zero_init_scale": ...}, "rounding": self.rounding, "estimator": "ste_clipped" | "ste_identity", "eps": self.eps}`, raising `TypeError` on custom non-built-in `RangeEstimator` or `GradientEstimator`).

#### 10. `src/lignax/presets.py` (Create)
*   **Type / Scope:** Built-in `QSpec` preset submodule (Layer 1 — imports `formats` and `spec` only; re-exported as `lignax.presets`).
*   **Proposed Changes:**
    *   Define concrete `QSpec` constants (`rounding="nearest"`, `estimator=ste_clipped`, `eps=1e-7`, looking up formats via `formats.get(...)`):
        *   `w4_per_channel`: `"int4_narrow"`, `per_channel_linear()`, `"float32"`, `symmetric=True`, `range=learned()`
        *   `w8_per_channel`: `"int8_narrow"`, `per_channel_linear()`, `"float32"`, `symmetric=True`, `range=absmax`
        *   `a8_per_tensor`: `"int8"`, `Tensor()`, `"float32"`, `symmetric=True`, `range=absmax`
        *   Layer 4.2 provisional: `mxfp4` (`"fp4_e2m1fn"`, `Block(-1, 32)` with `"float8_e8m0fnu"`, `absmax`), `mxfp8` (`"fp8_e4m3fn"`, `Block(-1, 32)` with `"float8_e8m0fnu"`, `absmax`), `nvfp4` (`"fp4_e2m1fn"`, `(Block(-1, 16) with "float8_e4m3fn", Tensor() with "float32")`, `absmax`), and `nvfp4_2d` (same with `Block2D((-2, -1), (16, 16))`).

#### 11. `src/lignax/numerics.py` (Create)
*   **Type / Scope:** Pure array-level quantization arithmetic, dynamic range estimation, and external-scale entry points (Layer 1 — imports Layer 1 `errors`, `rounding`, `formats`, `spec` one-way; zero imports from `export_ops` or Layer 2).
*   **Proposed Changes:**
    *   Implement `representable_range(encoding, scale, zero_point=None, *, global_scale=None)` (rejecting `global_scale` unless `len(encoding.scales) == 2`).
    *   Implement dynamic `absmax` (exact-zero `1.0` / non-zero `eps` fallback), overflow-safe zero-inclusive `minmax` (`span = jnp.float32(qmax - qmin)`, `raw_scale = r_max / span - r_min / span`), Layer 4.2 provisional `"float8_e8m0fnu"` (extracting unbiased IEEE-754 float32 exponent `((bitcast_u32(amax) >> 23) & 0xFF) - 127` minus `floor(log2(format.qmax))`, with $2^{-127}$ zero-block minimum clamp) and `"float8_e4m3fn"` ($2^{-9}$ zero-block minimum clamp) scale quantization, two-level NVFP4 scale estimation, and `CustomRangeEstimator.estimate(x_f32, encoding, eps)` dispatch (raising `ValueError` when `scale is None` and `spec.range` is `Fixed()` or `Learned(...)`).
    *   Implement `fake_quant(x, spec, *, scale=None, zero_point=None, global_scale=None, key=None, out_dtype=None) -> Array`, `quantize_raw(x, spec, *, scale=None, zero_point=None, global_scale=None, key=None) -> tuple[Array, Array, Array | None, Array | None]` returning `(codes, scale, zero_point, global_scale)`, and `dequantize(codes, scale, zero_point=None, *, encoding: Encoding, out_dtype: DTypeLike, global_scale=None) -> Array`.
    *   Enforce real-floating input validation (`TypeError` on int/bool/complex), explicit `.astype(jnp.float32)` casting, zero-copy blocked-view reshape `(..., n_blocks, block_size, ...)` for `Block`/`Block2D` (zero `jnp.repeat`), `x_f32 / scale` (or `x_f32 / (scale * global_scale)`) division, rounding before `+ zp_f32` for affine integer `quantize_raw`, `-0.0 -> +0.0` canonicalization scoped strictly to `IntFormat` and `CodebookFormat` (preserving IEEE-754 `-0.0` on `FloatFormat`), `encoding.format.decode(codes)` and exact offset `delta = q_f32 - zp_f32` prior to `* scale`, exact two-level `(q_f32 * s_block_f32) * s_global` decode associativity, `stop_gradient` strictly on dynamically estimated `scale` and `zero_point` (`scale is None`, never on caller-supplied parameters, casting caller-supplied `zero_point` via `.astype(jnp.float32)` without `jnp.rint`), and delegation to `spec.estimator(..., global_scale=global_scale)`.

#### 12. `src/lignax/export_ops.py` (Create)
*   **Type / Scope:** Provisional `jax2onnx` trace-time lowering boundary (Layer 4.1, Import Slot 1.5 — imports Layer 1 `formats`, `rounding`, `spec`, `numerics` only; never imports Layer 2; no import-time `@jax.jit`).
*   **Proposed Changes:**
    *   Implement flat unpacked array-level `dequantize_linear(codes, scale, zero_point, *, axis, block_size, out_dtype)` and `quantize_dequantize_linear(x, scale, zero_point, *, qmin, qmax, code_dtype, axis, block_size, out_dtype=None, estimator=ste_clipped)` matching Section 4.1 signatures verbatim.
    *   Implement thread-safe `contextvars.ContextVar` hook and context manager `lowering_context(*, dequantize=None, qdq=None, mode: str = "default")`:
        *   `mode="default"`: delegates unhooked calls to Layer 1 arithmetic (`uint32` FP8/FP4 oracle active; finite-input `"nearest"` integer parity under `--xla_cpu_enable_fast_math=false`), reshaping ONNX-canonical `scale`/`zero_point` (`()`, 1D `(C,)` on `axis`, or Opset-21 block tensor along `axis` by `block_size` via zero-copy blocked view) and resolving `fmt = formats.from_native_dtype(code_dtype, qmin=qmin, qmax=qmax)`.
        *   `mode="plain_onnx"`: for all `fmt.is_floating` formats (`"float8_e4m3fn"`, `"float8_e5m2"`, `"float4_e2m1fn"`) in `quantize_dequantize_linear`, casts `scale_f32 = scale.astype(jnp.float32)`, clamps non-`NaN` values (`±Inf` included) of `x_f32 / scale_f32` to `[qmin, qmax]` when `not fmt.has_inf` (clamping finite overflows `> qmax` while preserving `±Inf` on `"float8_e5m2"`), and uses native `ml_dtypes` casts (`.astype(code_dtype).astype(jnp.float32)`) so plugin-less ONNX export avoids `bitcast_convert_type` (opset-26 `BitCast`).
        *   Raises `ValueError` on unknown `mode` or when `mode="plain_onnx"` is combined with a custom `qdq` callback.
    *   Export `MIN_ONNX_OPSET: dict[str, int]` mapping ONNX `native_dtype` strings and feature keys (`"int8": 18`, `"uint8": 18`, `"float8_e4m3fn": 19`, `"float8_e5m2": 19`, `"float16_out": 19`, `"bfloat16_out": 19`, `"int4": 21`, `"uint4": 21`, `"int16": 21`, `"uint16": 21`, `"block_size": 21`, `"float4_e2m1fn": 23`, `"float8_e8m0fnu": 23`, `"int2": 25`, `"uint2": 25`).

#### 13. `src/lignax/packing.py` (Create)
*   **Type / Scope:** Sub-byte checkpoint codec and 1-byte `ml_dtypes` deserialization helper (Layer 2 — imports `lanes_per_byte` and `compute_pad_last` from Layer 1 `formats.py`).
*   **Proposed Changes:**
    *   Implement `pack_values` and `unpack_values` for last-axis LSB-first `uint8` lane packing: 4 lanes/byte for `bits <= 2`, 2 lanes/byte for `3 <= bits <= 4` (including `"int3"`/`"uint3"` using lane mask width `w = 8 // lanes = 4`, plus traceable `jax.lax.bitcast_convert_type(..., jnp.uint4)` nibble extraction for `"fp4_e2m1fn"`), signed two's complement sign-extension across all signed sub-byte widths (`bits <= 4`), deterministic zero fill in trailing pad lanes, and no-op handling for `bits >= 5` and 0D scalars (`values.ndim == 0`).
    *   Implement pure-JAX `deserialise_filter_spec(f: BinaryIO, x: Any, *, fallback: Callable[[BinaryIO, Any], Any] | None = None) -> Any` (no Equinox dependency):
        *   For the eight custom 1-byte `ml_dtypes` (`int2`, `uint2`, `int4`, `uint4`, `float4_e2m1fn`, `float8_e4m3fn`, `float8_e5m2`, `float8_e8m0fnu`) on `jax.Array`, `jax.ShapeDtypeStruct`, `np.ndarray`, or `np.generic`: read `(major, minor)` via `numpy.lib.format.read_magic(f)`, unpack `header_len` (`2`-byte little-endian `<H` for `major == 1`, `4`-byte `<I` for `major in (2, 3)`, `ValueError` otherwise), enforce `header_len <= 65536` *before* reading `f.read(header_len)` (`ValueError` on short read) and parsing via `ast.literal_eval` (zero `pickle`), validate `descr` suffix (`'f1'` for `float8_e5m2`, `'V1'` for the other seven) and `tuple(hdr["shape"]) == tuple(x.shape)`, fill a single flat `u8 = np.empty(math.prod(x.shape), dtype=np.uint8)` buffer via a `readinto` loop (or exact `f.read` fallback if `f` lacks `readinto`, raising `ValueError` on truncation), construct `arr = u8.view(x.dtype).reshape(x.shape, order="F" if hdr["fortran_order"] else "C")`, and return `arr[()]` for `np.generic`, writable `arr` directly for `np.ndarray` (1x host RAM, zero `.copy()`), or `jnp.asarray(arr)` for `jax.Array` or `jax.ShapeDtypeStruct`.
        *   For all other `jax.Array`/`ShapeDtypeStruct`: `jnp.load(f, allow_pickle=False)` with `(shape, dtype)` verification (preserving `|V2 -> bfloat16`).
        *   For all other `np.ndarray`: `loaded = np.load(f, allow_pickle=False)` (applying `loaded = loaded.view(jnp.bfloat16)` when `x.dtype == jnp.bfloat16` and `loaded.dtype == np.dtype("V2")`) with `(shape, dtype)` verification.
        *   For remaining scalar leaves (`bool`, `int`, `float`, `complex`, or non-1-byte-`ml_dtypes` `np.generic`): `np.load(f, allow_pickle=False)` (with `.view(jnp.bfloat16)` when `isinstance(x, jnp.bfloat16)`) returning `type(x)(out.item())`.
        *   For remaining leaves: call `fallback(f, x)` if supplied, else return `x`.

#### 14. `src/lignax/qarray.py` (Create)
*   **Type / Scope:** Stored quantized array PyTree node, `quantize` constructor, and sharding validator (Layer 2).
*   **Proposed Changes:**
    *   Implement `@dataclass(frozen=True, eq=False)` `QArray` registered via `register_pytree_with_keys` (`GetAttrKey`: `values`, `scale`, `Encoding`-gated `zero_point` iff `not encoding.scales[0].symmetric`, and `global_scale` iff `len(encoding.scales) == 2`), static `aux_data` (`encoding`, `compute_dtype`, `packed`, `pad_last`), `logical_shape`, `nbytes`, zero-validation `__post_init__` and `tree_unflatten`, validating factory `QArray.from_parts(values: Array, scale: Array, encoding: Encoding, *, zero_point: Array | None = None, global_scale: Array | None = None, compute_dtype: DTypeLike = "float32", packed: bool = False, pad_last: int = 0) -> QArray` (validating real-float `compute_dtype` normalized via `jnp.dtype(compute_dtype).name`, expected child presence, `pad_last` bounds, and child `(shape, dtype)` against `encoding.layout(logical_shape, compute_dtype, packed=packed)`), and Whole-Node Integrity check verifying every expected dynamic child for `self.encoding` is non-`None`.
    *   Implement idempotent `.pack()` / `.unpack()` (enforcing Whole-Node Integrity and returning `self` if already in target state), `pack_tree(model)` / `unpack_tree(model)`, and host-side `validate_sharding(tree, shardings, *, mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh | None = None) -> None` accepting either a leaf-aligned sharding tree or a `QArray`-prefix tree (`NamedSharding | PartitionSpec | None`), resolving the last-axis spec as `pspec[values.ndim - 1] if values.ndim >= 1 and len(pspec) >= values.ndim else None` (multiplying sizes for compound axis tuples and treating `n_shards == 1` as unsharded), and raising `ValueError` when a `packed=True` `QArray` is sharded along `axis == -1` with `pad_last > 0` or, for `Block`/`Block2D` blocking `axis == -1`, when neither `NamedSharding` nor `mesh=` is supplied or when `values.shape[-1] % n_shards != 0` or `((values.shape[-1] // n_shards) * lanes) % block_size != 0` (non-divisible packed shard width).
    *   Implement `quantize(x, spec, *, scale=None, zero_point=None, global_scale=None, key=None, compute_dtype: DTypeLike | None = None) -> QArray` (validating real-float `compute_dtype` and normalizing via `jnp.dtype(x.dtype if compute_dtype is None else compute_dtype).name`) over Layer 1 `numerics.quantize_raw` (re-exported as `lignax.quantize`).
    *   Implement `QArray.dequantize(dtype=None)`: enforces Whole-Node Integrity, normalizes `out_dtype_name = self.compute_dtype if dtype is None else jnp.dtype(dtype).name`, applies `stop_gradient` to all present children, unpacks if `self.packed`, checks Section 4.1 ONNX eligibility, converts `scale`/`zero_point` to ONNX-canonical shapes via explicit-axis operations (`jnp.reshape(s, ())` for `Tensor(None)`, `jnp.squeeze(s, axis=normalized_reduce_axes)` for `Channel`, unchanged for `Block`), normalizes `axis` to `0 <= axis < values.ndim` (or `None`), and invokes `export_ops.dequantize_linear(..., out_dtype=out_dtype_name)` via module-attribute lookup for eligible encodings, dispatching non-exportable or two-level encodings to Layer 1 `numerics.dequantize`.
    *   Omit `__jax_array__`; implement descriptive `__repr__` (never raising), override arithmetic dunders (binary forward/reverse: `__add__`, `__radd__`, `__sub__`, `__rsub__`, `__mul__`, `__rmul__`, `__matmul__`, `__rmatmul__`, `__truediv__`, `__rtruediv__`; unary `__neg__`) and `__array__` to raise `TypeError` naming `QArray` and directing callers to `lignax.resolve(model)` or `.dequantize()`.

#### 15. `src/lignax/quantizer.py` (Create)
*   **Type / Scope:** Non-nullable QAT quantizers and `FakeQuantized` wrapper (Layer 2).
*   **Proposed Changes:**
    *   Implement `@dataclass(frozen=True, eq=False)` `DynamicQuantizer(spec)`, `StaticQuantizer(scale, zero_point, global_scale, spec)` (with validating factory `StaticQuantizer.from_parts(scale: Array, spec: QSpec, *, zero_point: Array | None = None, global_scale: Array | None = None, target_shape: tuple[int, ...] | None = None) -> StaticQuantizer`), `LearnedQuantizer(base_scale, raw_scale, raw_zero_point, spec)`, and `FakeQuantized(weight, quantizer, compute_dtype)` registered with `GetAttrKey` (gating `zero_point`/`raw_zero_point` and `global_scale` strictly on `spec.encoding`), plain-primitive `aux_data`, zero-validation `__post_init__` and `tree_unflatten`, and Whole-Node Integrity verification checking every expected dynamic child is non-`None`.
    *   Implement `__call__(self, x, *, key=None, out_dtype=None) -> Array` on all three quantizer classes: `DynamicQuantizer.__call__` delegates to Layer 1 `numerics.fake_quant`; `StaticQuantizer.__call__` enforces Whole-Node Integrity, checks Section 4.1 ONNX eligibility, converts `scale`/`zero_point` to ONNX-canonical shapes via explicit-axis operations, normalizes `axis` to `0 <= axis < x.ndim` (or `None`) and `out_dtype_name = jnp.dtype(x.dtype if out_dtype is None else out_dtype).name`, and calls `export_ops.quantize_dequantize_linear(..., out_dtype=out_dtype_name, estimator=self.spec.estimator)` via module-attribute lookup (falling back to Layer 1 `numerics.fake_quant` for non-exportable or two-level encodings); `LearnedQuantizer.__call__` enforces Whole-Node Integrity, validates non-empty reduced axes and broadcast compatibility against `x.shape`, computes `n_group = (x.size // self.raw_scale.size) if x.size > 0 else None`, and calls Layer 1 `numerics.fake_quant` with `scale=self.scale(n_group=n_group)` and `zero_point=self.zero_point(n_group=n_group)`.
    *   Implement `LearnedQuantizer.init(spec, example)` initializing `s_0` (applying `zero_init_scale` and centered asymmetric `zp_init` on zero slices/tensors), `raw_scale = ones_like(s_0)`, and normalized `raw_zero_point = (zp_init - qmin) / (qmax - qmin)` in $[0.0, 1.0]$; implement `.scale(self, *, n_group: int | None = None) -> Array` (`_ste_lower_bound` + optional `_grad_scale`) and `.zero_point(self, *, n_group: int | None = None) -> Array | None` (`_ste_box_bound(raw_zero_point, 0.0, 1.0)` + optional `_grad_scale` mapped to `[qmin, qmax]` with `_ste_decoupled(z_c, jnp.rint(z_c))`).
    *   For `FakeQuantized` only (not the three quantizer classes), omit `__jax_array__`, implement descriptive `__repr__` (never raising), and override arithmetic dunders (binary forward/reverse and unary `__neg__`) plus `__array__` raising `TypeError` naming `FakeQuantized` and directing callers to `lignax.resolve(model)`.

#### 16. `src/lignax/paths.py` (Create)
*   **Type / Scope:** Canonical path codec, glob matching, deterministic PRNG keys, and recursive PyTree walker (Layer 3).
*   **Proposed Changes:**
    *   Implement topology-injective Equimo-aligned escaped dot-path encoding `key_path_to_str(key_path)` covering `GetAttrKey`, `SequenceKey`, `DictKey` (rejecting `bool` and non-`str`/`int` with `TypeError`; checking raw `str` for `""`, optional-`-` ASCII base-10 digits, or `#`/`\s`/`\i` prefixes prior to escaping `\` -> `\\` and `.` -> `\.` and prepending `\s`; `\i<n>` for `int`), `FlattenedIndexKey` (`#<idx>`), and empty root `() -> ""` (one-way encoder; no string-to-`KeyPath` decoder).
    *   Implement segment-aware glob matching splitting only on unescaped `.` (`**` across zero or more segments, `*` for one segment, `fnmatch.fnmatchcase` for intra-segment wildcards).
    *   Implement single-level recursive PyTree walker `iter_tree_leaves` treating `FakeQuantized`, `QArray`, `DynamicQuantizer`, `StaticQuantizer`, and `LearnedQuantizer` as atomic leaves and recording full enclosing ancestor tuples (`FlattenedIndexKey` and nested wrappers).
    *   Implement 64-bit `hashlib.blake2b` `derive_leaf_key(key, canonical_path, *, weight=None, layer_index=None, partition_axes=None)` casting unpacked `uint32` words via `jnp.uint32(w0)` / `jnp.uint32(w1)` before `jax.random.fold_in`, supporting both typed `jax.random.key` and legacy `PRNGKey`, rejecting bare `str` `partition_axes` (directly or returned by a selector callable) with `TypeError`, and supporting per-leaf `(canonical_path, weight) -> tuple[str, ...]` selectors.

#### 17. `src/lignax/plan.py` (Create)
*   **Type / Scope:** Authoring plans, declarative predicates, manifests, and audit reports (Layer 3 — imports `storage_bits` from Layer 1 `spec.py`, never `lifecycle.py`).
*   **Proposed Changes:**
    *   Implement declarative leaf predicates and combinators with `to_dict()` / `from_dict()`: `Pattern(glob)` (`{"kind": "pattern", "glob": glob}`), `TypeQualname(qualname)` (`{"kind": "type_qualname", "qualname": qualname}`), `MinNdim(value)` (`{"kind": "min_ndim", "value": value}`), `MaxNdim(value)` (`{"kind": "max_ndim", "value": value}`), `MinSize(value)` (`{"kind": "min_size", "value": value}`), `And(predicates)` (`{"kind": "and", "predicates": [...]}`), `Or(predicates)` (`{"kind": "or", "predicates": [...]}`), and `Not(predicate)` (`{"kind": "not", "predicate": {...}}`).
    *   Implement `Rule(pattern=None, type_qualname=None, type_cls=None, min_ndim=None, max_ndim=None, min_size=None, predicate=None, where=None, spec=None, skip=False, allow_empty=False)` (`where: Callable[[str, Any], bool] | None = None` receiving `(canonical_path, leaf)`; eagerly validating `(spec is not None) != skip` and agreement if both `type_cls` and `type_qualname` are provided; JSON keys `{"pattern", "type_qualname", "min_ndim", "max_ndim", "min_size", "predicate", "spec", "skip", "allow_empty"}`) and frozen `QuantPlan(rules: Sequence[Rule] = (), *, default: QSpec | None = None)` normalizing `rules` to `tuple[Rule, ...]` (`to_dict`/`from_dict` with `{"schema_version": 1, "rules": [...], "default": ...}`, enforcing fail-closed keys, max `1_000` rules, and max predicate nesting depth `32`; raising `TypeError` naming the rule index on `where=` callables or custom estimators; `type_cls` -> `type_qualname` MRO matching with zero `importlib` imports; eligibility covering real-float array/`ShapeDtypeStruct` leaves and atomic `FakeQuantized`/`QArray` nodes via `weight.shape`/`logical_shape` while classifying standalone quantizers and other non-float leaves as `skipped_non_float`; first-match-wins precedence; `allow_empty=False` default).
    *   Implement `@dataclass(frozen=True)` `ManifestEntry(encoding: Encoding, logical_shape: tuple[int, ...], compute_dtype: str)` (validating real-float `compute_dtype` normalized via `jnp.dtype(compute_dtype).name`) and `PlanManifest` (`"schema_version": 1`, `lignax_version` defaulting via `importlib.metadata.version("lignax")` without importing `__init__.py`, fail-closed JSON round-trip enforcing max `100_000` manifest entries, and `.fingerprint() -> "sha256:<hex>"` over canonical UTF-8 JSON of `{"schema_version": ..., "entries": ...}` excluding `lignax_version`).
    *   Implement `@dataclass(frozen=True)` `PlanReport`: `matched: dict[str, tuple[int | None, Encoding, int, int]]` mapping path to `(rule_idx_or_None, encoding, total_nominal_bits, physical_packed_bits)` (`total_nominal_bits = math.prod(shape) * encoding.format.bits`, `physical_packed_bits = storage_bits(encoding, shape, packed=True)`), `dead_rules: tuple[int, ...]` (sorted 0-based indices of 0-match rules, including fully shadowed rules), `shadowed_rules: tuple[tuple[int, int], ...]` (sorted `(shadowed_idx, shadowing_idx)` where `shadowed_idx` matches `>= 1` leaf in isolation, wins `0` leaves under first-match-wins, and `shadowing_idx` is the lowest earlier rule index claiming a leaf matched by `shadowed_idx`), `skipped_non_float: tuple[str, ...]`, `shape_errors: dict[str, str]`, `zero_leaf_warnings: tuple[str, ...]`, `baseline_bits: int` (total bits across eligible real float leaves plus existing packed bits of skipped/unmatched `QArray`/`FakeQuantized` nodes), `quantized_bits: int` (sum of `physical_packed_bits` for matched leaves, original float bits for unmatched/skipped float leaves, and existing packed bits of skipped/unmatched `QArray`/`FakeQuantized` nodes), and `savings_ratio: float` (`1.0 - (quantized_bits / baseline_bits)` when `baseline_bits > 0`, else `0.0`), with a human-readable `__str__` summary.
    *   Implement `compile_plan(model, plan, *, compute_dtype=None) -> PlanManifest` (carrying existing `ManifestEntry` forward for skipped/unmatched `QArray`/`FakeQuantized` leaves and raising `ValueError` on non-skip matches against them), `extract_manifest(q_model) -> PlanManifest` (Whole-Node Integrity on every `QArray`; `ValueError` if any `FakeQuantized` is present), single-pass `explain(model, plan, *, check_values=False) -> PlanReport` (recording non-skip `FakeQuantized`/`QArray` conflicts in `shape_errors`; `check_values=True` warns on concrete all-zero float leaves), `apply_plan(model, plan_or_manifest, leaf_fn)` (enforcing `allow_empty=False`, leaving skipped/unmatched `FakeQuantized`/`QArray` unchanged, raising `ValueError` on non-skip matches against them, and passing `QSpec` in plan mode; validating via `verify_plan_compatibility` and passing `ManifestEntry` in manifest mode), and `verify_plan_compatibility(abstract_model, expected_manifest, *, checkpoint_manifest=None)` (permitting extra unquantized leaves in `abstract_model`).

#### 18. `src/lignax/lifecycle.py` (Create)
*   **Type / Scope:** Tree lifecycle transforms and zero-allocation templates (Layer 3).
*   **Proposed Changes:**
    *   Implement `prepare(model, plan, *, compute_dtype=None)` over `apply_plan`: validates real-float `compute_dtype` (normalizing via `jnp.dtype(leaf.dtype if compute_dtype is None else compute_dtype).name`), enforces `allow_empty=False`, raises `ValueError` on matched `range=fixed` rules or non-skip matches against existing `FakeQuantized`/`QArray` nodes, and leaves skipped or unmatched `FakeQuantized` and `QArray` nodes unchanged (supporting QLoRA).
    *   Implement scoped `resolve(subtree, *, key=None, layer_index=None, partition_axes=None)` with Whole-Node Integrity guards and path-named `ValueError` when stochastic nodes lack `key`.
    *   Implement `convert(model, *, key=None, layer_index=None, partition_axes=None)`: enforces Whole-Node Integrity, converts every `FakeQuantized` node (`DynamicQuantizer`, `StaticQuantizer`, and `LearnedQuantizer`) into a live `QArray` (`packed=False`, copying `FakeQuantized.compute_dtype`), folds `LearnedQuantizer` (`s_0 * jnp.maximum(u, eps)` and normalized `[0.0, 1.0]` `raw_zero_point`), and defaults stochastic nodes to `"nearest"` unless `key` is passed.
    *   Implement strict `strip(model)` (Whole-Node Integrity check; unwraps `FakeQuantized` to exact `weight`; `TypeError` on `QArray`).
    *   Implement `converted_template(abstract_model, manifest, *, packed=False)` directly over pure-Python `encoding.layout(...)` (rejecting any `FakeQuantized` or `QArray` leaf in `abstract_model` with `ValueError`, allocating zero device bytes, performing zero JAX tracing, and preserving `entry.compute_dtype`), plus `prepared_template(abstract_model, plan, *, compute_dtype=None)` using per-call locally memoized `jax.eval_shape` keyed by `(QSpec, shape, weight_dtype, canonical_compute_dtype)` (validating real-float `compute_dtype` via `jnp.dtype(...).name`, enforcing `allow_empty=False`, and rejecting `range=fixed`, `FakeQuantized`, and `QArray` inputs with `ValueError`).

#### 19. `src/lignax/roles.py` (Create)
*   **Type / Scope:** Semantic leaf roles and standalone trainability/decay masks (Layer 3).
*   **Proposed Changes:**
    *   Implement `leaf_roles(node: Any) -> dict[str, str]` mapping each non-`None` direct leaf `GetAttrKey` field name of a Layer 2 node to its plain role string (`FakeQuantized` -> `{"weight": "latent_weight"}`, `QArray`/`StaticQuantizer` -> present fields mapped to `"quant.frozen"`, `LearnedQuantizer` -> `{"base_scale": "quant.frozen", "raw_scale": "quant.scale"}` plus `"raw_zero_point": "quant.zero_point"` when present, `DynamicQuantizer` / non-Lignax -> `{}`).
    *   Implement `roles(model)` (returning a PyTree matching `model`'s structure with `str | None` leaves), `trainable_mask(model)`, and `decay_mask(model, *, min_ndim: int = 2)`, all exempt from Whole-Node Integrity and preserving `None` children as `None` so both `decay_mask(params)` and `mask=lignax.decay_mask` align directly with partitioned `params` treedefs in `optax.adamw` (`decay_mask` returns `False` for `"quant.frozen"`, `"quant.scale"`, `"quant.zero_point"`, and non-float non-`None` leaves regardless of rank, and `leaf.ndim >= min_ndim` for `"latent_weight"` and non-Lignax real floating leaves).

#### 20. `src/lignax/hygiene.py` (Create)
*   **Type / Scope:** Latent-weight clipping and JIT-safe quantization telemetry (Layer 3).
*   **Proposed Changes:**
    *   Implement `clip_latent(model, *, learned_margin_steps=0.5, return_metrics=False)` (enforcing Whole-Node Integrity and reshaping `weight` and `(lo, hi)` / `eff_scale` into Section 1.3's zero-copy blocked view for `Block` and `Block2D` granularities):
        *   `DynamicQuantizer`: no-op.
        *   `StaticQuantizer`: strict `[lo, hi]` clamp bounded by `[-fmax, +fmax]` (`fmax = jnp.finfo(weight.dtype).max`).
        *   `LearnedQuantizer`: dtype-ULP-floored margin beyond `[lo, hi]` via `format.outer_step_width`, clamping `(lo, hi)` to `[-fmax, +fmax]` in float32 prior to casting to `weight.dtype` and calling `jnp.nextafter` (zeroing the ULP margin at `±fmax` and preventing `float16` `NaN`), clamping final bounds to `[-fmax, +fmax]`, and projecting `raw_scale = jnp.maximum(raw_scale, eps)` and `raw_zero_point = jnp.clip(raw_zero_point, 0.0, 1.0)`.
        *   When `return_metrics=True`, returns `(clipped_model, {"global_clipped_fraction": Array, "per_leaf": dict[str, Array]})` scoped to `StaticQuantizer` and `LearnedQuantizer` `FakeQuantized` leaves (returning `jnp.zeros((), jnp.float32)` at trace time and `"per_leaf": {}` when total eligible element count is `0`).
    *   Implement pure-JAX `quantizer_health(model)` (enforcing Whole-Node Integrity across wrapped and standalone quantizers and applying zero-copy blocked-view reshaping on `Block`/`Block2D` for `saturation_fraction`) returning `{"scale_min": Array, "scale_max": Array, "scale_at_eps_fraction": Array, "nonfinite_scale_count": Array, "saturation_fraction": Array, "per_leaf": dict[str, dict[str, Array]]}` where each `per_leaf[path]` holds scalar `Array` keys `{"scale_min", "scale_max", "scale_at_eps_fraction", "nonfinite_scale_count", "saturation_fraction"}` (`scale_min`/`scale_max`/`nonfinite_scale_count` evaluated on effective float32 scale; `scale_at_eps_fraction = 0.0` on `StaticQuantizer` with `0` global denominator elements; `saturation_fraction = 0.0` with `0` global denominator elements on standalone quantizers; returning `jnp.zeros((), jnp.float32)` at trace time whenever any global fraction's static denominator is `0`, and `"per_leaf": {}` when no `StaticQuantizer`/`LearnedQuantizer` nodes exist).
    *   Implement `quantization_snr(float_model, q_model)` (enforcing Whole-Node Integrity, raising `ValueError` on missing, non-floating, or shape-mismatched paths in `float_model`, evaluating only paths where `q_model` holds a `QArray` or `FakeQuantized` leaf, skipping plain float leaves, reconstructing at `out_dtype=jnp.float32`, and evaluating `rounding="stochastic"` `FakeQuantized` leaves deterministically with `"nearest"`) returning `dict[str, dict[str, Array]]` with `{"sqnr_db": Array, "rel_l2_error": Array}` (`+inf` / `0.0` when `noise_power == 0.0 < sig_power`; `-inf` / `+inf` when `sig_power == 0.0 < noise_power`; `0.0` / `0.0` when both are `0.0`).

#### 21. `src/lignax/__init__.py` (Modify)
*   **Type / Scope:** Public package entry point.
*   **Proposed Changes:**
    *   Set `__version__ = importlib.metadata.version("lignax")`.
    *   Re-export the `formats`, `presets`, and `export_ops` submodules rather than importing `export_ops` lowering functions into `lignax`'s top-level namespace.
    *   Define explicit `__all__`: `formats`, `presets`, `export_ops`, `LignaxError`, `PartitionedNodeError`, `PlanCompatibilityError`, `Format`, `IntFormat`, `FloatFormat`, `CodebookFormat`, `Tensor`, `Channel`, `Block`, `Block2D`, `per_channel_linear`, `per_channel_conv2d`, `per_token`, `ScaleLevel`, `EncodingLayout`, `Encoding`, `QSpec`, `CustomRangeEstimator`, `RangeEstimator`, `GradientEstimator`, `AbsMax`, `MinMax`, `Fixed`, `Learned`, `absmax`, `minmax`, `fixed`, `learned`, `ste_clipped`, `ste_identity`, `round_to`, `representable_range`, `fake_quant`, `quantize`, `dequantize`, `QArray`, `pack_tree`, `unpack_tree`, `validate_sharding`, `deserialise_filter_spec`, `DynamicQuantizer`, `StaticQuantizer`, `LearnedQuantizer`, `FakeQuantized`, `Pattern`, `TypeQualname`, `MinNdim`, `MaxNdim`, `MinSize`, `And`, `Or`, `Not`, `Rule`, `QuantPlan`, `ManifestEntry`, `PlanManifest`, `PlanReport`, `compile_plan`, `extract_manifest`, `explain`, `apply_plan`, `verify_plan_compatibility`, `prepare`, `resolve`, `convert`, `strip`, `converted_template`, `prepared_template`, `storage_bits`, `leaf_roles`, `roles`, `trainable_mask`, `decay_mask`, `clip_latent`, `quantizer_health`, `quantization_snr`, `__version__`.

#### 22. `tests/conftest.py` (Create)
*   **Type / Scope:** Shared unit/conformance test fixtures and utilities (imports zero `lignax` submodules at module import time so Phase 1 passes before Layers 1–3 exist).
*   **Proposed Changes:**
    *   Provide pure-JAX test PyTrees (linear/conv-like dataclasses, `FlattenedIndexKey` custom containers, nested wrapper modules mirroring `LoRALinear`, stacked `(L, out, in)` scan trees, and `ShapeDtypeStruct` abstract skeletons).
    *   Provide shared verification helpers: exact-type `aux_data` allowlist validator (matching Section 2.1 invariant 3), NumPy reference ONNX `QuantizeLinear`/`DequantizeLinear`, concatenated `.npy` byte-stream builder (`<V1`, `<f1`, `|V2`, `fortran_order`, truncated, `> 64 KiB` v2 header, pickled), and pure-JAX `None`-child partition simulator (without importing Equinox).

#### 23. `tests/test_formats_conformance.py` (Create)
*   **Type / Scope:** Format and registry conformance test suite (Phase 2).
*   **Proposed Changes:**
    *   Verify bit-exact parity of `jax.jit(fmt.quantize_elements)` and eager `fmt.quantize_elements` against `ml_dtypes` across all in-range values `[-qmax, qmax]` (all 256 `"fp8_e4m3fn"`, 256 `"fp8_e5m2"`, and 16 `"fp4_e2m1fn"` codepoints, subnormals, boundary ties, `-0.0`), `NaN` on `"fp8_e4m3fn"`/`"fp8_e5m2"`, and `±Inf` on `"fp8_e5m2"`; verify Lignax's finite overflow saturation, `!has_inf` `±Inf` clamping, `"fp4_e2m1fn"` `NaN -> +0.0` `encode` sanitization, and unbiased subnormal `"stochastic"` rounding; plus a separate non-failing XLA cast-elision diagnostic helper comparing unsnapped `jit` float casts against `FloatFormat.quantize_elements`.
    *   Verify all `IntFormat` ranges and allowed `bits`, `outer_step_width`, `narrow` ownership, `"int2_narrow"`/`"ternary"` `supports_zero_point=False`, `uint*` + `symmetric=True` rejection, `from_native_dtype(..., qmin=..., qmax=...)` disambiguation and `"float8_e8m0fnu"` rejection, registry JSON descriptor round-trips, built-in overwrite rejection, and provisional `CodebookFormat` (float32 strict monotonicity, zero-spanning check, `uint4` `decode`)/`"nf4"`/odd widths.

#### 24. `tests/test_numerics_and_ste.py` (Create)
*   **Type / Scope:** Layer 1 numerics, ONNX parity, rounding, and autodiff test suite (Phase 2 — zero Layer 2/3 imports).
*   **Proposed Changes:**
    *   Verify integer `"nearest"` arithmetic against the NumPy reference ONNX `QuantizeLinear`/`DequantizeLinear` implementation (including odd zero-point tie-breaking).
    *   Verify bit-exact Layer 1 parity (`codes, s, zp, gs = quantize_raw(x, spec); fake_quant(x, spec) == dequantize(codes, s, zp, encoding=spec.encoding, out_dtype=x.dtype, global_scale=gs)`) across eager and `jax.jit` on **finite inputs** (FP32/BF16/FP16, `ste_clipped` and `ste_identity` including large finite outliers `1e10`, exact-zero `1.0` / non-zero `eps` fallback, overflow-safe zero-inclusive `minmax` on large finite inputs, `-0.0` and negative sub-subnormals), `ValueError` on invalid `rounding` or `scale=None` with `Fixed`/`Learned`, non-finite safety (`NaN`/`±Inf` propagation on both `ste_clipped` and `ste_identity` vs. integer/FP4 `encode` sanitization), and shape checks (0D valid for `Tensor()`, `ValueError` for empty `reduce_axes=()`, 0D `Channel`/`Block`/`Block2D`, and zero-size axes).
    *   Verify `round_to` dtype preservation (`float32`/`bfloat16`/`float16`), stochastic unbiasedness, and `NaN`/`Inf` preservation; verify `_hard_clip`, `@jax.custom_jvp` `_ste_decoupled`, `ste_clipped` (exact boundary `v == hi_g` -> `dx_hat / dx == 1.0`, `dx_hat / ds == 0.0`; `FloatFormat` outlier gradients `dx_hat / dx == 0.0`, `dx_hat / ds == qmax`; two-level `global_scale`), `ste_identity`, and `@jax.custom_jvp` `_grad_scale` across `grad`/`jvp`/`vjp`/`vmap`; and verify `@jax.custom_vjp` `_ste_lower_bound` and `_ste_box_bound` across `grad`/`vjp`/`vmap`.
    *   Verify external `(scale, zero_point, global_scale)` and `out_dtype` entry points, `Block(..., reduce_axes=...)`, `Block2D`, and Layer 4 `"float8_e8m0fnu"` (including `8.0 - 2**-21` IEEE-754 exponent edge case)/`"float8_e4m3fn"` zero-block minimum clamps plus single-level MXFP4/MXFP8 and two-level NVFP4 formulas.

#### 25. `tests/test_qarray_and_packing.py` (Create)
*   **Type / Scope:** `QArray`, Layer 1/2 parity, packing, 1-byte `ml_dtypes` persistence, and PyTree-contract test suite (Phase 4).
*   **Proposed Changes:**
    *   Verify bit-exact `fake_quant(x, spec) == quantize(x, spec).dequantize(x.dtype)` across eager and `jax.jit` on all built-in formats and granularities (including `-0.0`, `ste_identity` finite outliers, and two-level `nvfp4` / `nvfp4_2d`), `QArray.from_parts` validation, Whole-Node Integrity on `QArray.dequantize`/`.pack`/`.unpack`, `GetAttrKey` registration, exact-type `aux_data` allowlist (`StrEnum`/`IntEnum` rejection), `eq=False` under `jit`, zero-validation `__post_init__` and `tree_unflatten`, descriptive `__repr__` (never raising), omitting `__jax_array__` with descriptive arithmetic and `__array__` `TypeError`s, `stop_gradient` isolation, and `compute_dtype` preservation.
    *   Verify LSB-first `pack()`/`unpack()` golden byte vectors (odd last dimensions, 0D/`bits >= 5` no-ops, idempotent double-`pack`/`unpack`, `"int3"` 4-bit lanes, `"fp4_e2m1fn"` nibble round-trip, `pad_last` invariance under `vmap`/`lax.scan`, and host-side `validate_sharding` with `AbstractMesh` and short `PartitionSpec("dp")` accepting `axis != -1` / divisible `pad_last == 0` while rejecting `packed=True` + `pad_last > 0`, bare `PartitionSpec` without `mesh` on `axis == -1` blocks, or non-divisible `((values.shape[-1] // n_shards) * lanes) % block_size != 0` such as `"int2"` + `Block(-1, 6)`).
    *   Verify `deserialise_filter_spec` across `<V1` (7 custom 1-byte `ml_dtypes`), `<f1` (`float8_e5m2`), concatenated multi-leaf streams, Fortran-order arrays, writable `np.ndarray` output, `arr[()]` `np.generic` scalars (`0xFF` NaN and `-0.0`), truncated-stream `ValueError`, `> 64 KiB` v2 header rejection, `allow_pickle=False` rejection, `ShapeDtypeStruct`/`np.ndarray` (`|V2 -> bfloat16`)/Python scalars, and `fallback`.

#### 26. `tests/test_quantizer.py` (Create)
*   **Type / Scope:** Layer 2 QAT quantizer and `FakeQuantized` node test suite (Phase 4 — zero Layer 3 imports).
*   **Proposed Changes:**
    *   Verify `DynamicQuantizer`, `StaticQuantizer` (including `StaticQuantizer.from_parts`, `global_scale`, and `PartitionedNodeError` on direct `__call__`), `FakeQuantized` `GetAttrKey` registration, `aux_data` allowlist, descriptive `__repr__` (never raising), and arithmetic/`__array__` `TypeError`s.
    *   Verify `LearnedQuantizer`: `init` (`zero_init_scale` and centered asymmetric `zp_init` on zero slices/tensors, `Learned` FP8 `scale_dtype` rejection), `PartitionedNodeError` and empty-batch `x.size == 0` handling on direct `__call__`, `_ste_lower_bound` recovery from `u <= eps` without negative-trench drift, normalized `[0.0, 1.0]` `raw_zero_point` with `_ste_box_bound` recovery from `0.0`/`1.0`, equal `grad_scale` application (`"lsq"` and `float`) to both `raw_scale` and `raw_zero_point` (and non-`IntFormat` `"lsq"` rejection), `grad`/`vjp`/`vmap` with respect to `raw_scale`/`raw_zero_point`, and input-only `jax.jvp(lambda x: q(x), ...)` with closed-over `LearnedQuantizer` state.

#### 27. `tests/test_hygiene.py` (Create)
*   **Type / Scope:** Layer 3 `PartitionedNodeError`, `FakeQuantized` lifecycle precision, clipping, and telemetry test suite (Phase 5).
*   **Proposed Changes:**
    *   Verify `PartitionedNodeError` on `None` expected dynamic children across `resolve`, `convert`, `strip`, `clip_latent`, `quantizer_health`, `quantization_snr`, and `extract_manifest` (while confirming symmetric `zero_point=None` and single-level `global_scale=None` are accepted).
    *   Verify `LearnedQuantizer` `convert()` folding (`base_scale * jnp.maximum(raw_scale, eps)` and normalized `raw_zero_point`) and `FakeQuantized.compute_dtype` decoupling across `resolve`, `clip_latent`, `strip`, and `convert`.
    *   Verify `clip_latent` across all three quantizer types and `Tensor`/`Channel`/`Block`/`Block2D` granularities (including BF16 `"int8"` ULP-margin preservation of non-zero LSQ `dx_hat / ds = qmax`, `float16` `fmax` zero-`NaN` overflow guard, parameter projection, and `return_metrics=True` inside `jit` including `DynamicQuantizer`-only `0.0` denominator safety), plus JIT-safe `quantizer_health` (wrapped, standalone, `StaticQuantizer`-only, `Block`/`Block2D`, two-level `eff_scale`, and empty models) and `quantization_snr` (`out_dtype=jnp.float32` reconstruction, deterministic `"nearest"` evaluation on stochastic `FakeQuantized` leaves, zero-signal/zero-noise edge cases, and `ValueError` on mismatched `float_model`).

#### 28. `tests/test_plans_and_lifecycle.py` (Create)
*   **Type / Scope:** Planning, lifecycle, templates, roles, and PRNG test suite (Phase 5).
*   **Proposed Changes:**
    *   Verify topology-injective path escaping (`DictKey(bool)`/non-`str`/`int` `TypeError`, raw-string `\s` check prior to `\`/`.`), segment-aware globs (`fnmatchcase`), single-level recursive ancestor tracking (`FlattenedIndexKey`, nested wrappers, atomic `FakeQuantized`/`QArray` and standalone quantizer preservation), `QuantPlan`, `QSpec`, and declarative predicate JSON round-trips vs. `where=` / custom-estimator `TypeError`, and `type_qualname` MRO matching without `importlib`.
    *   Verify `PlanManifest` `"schema_version": 1` fail-closed loading, payload bounds, `"sha256:..."` determinism (excluding `lignax_version`), `extract_manifest` equivalence across both float and QLoRA models (and `FakeQuantized`/`PartitionedNodeError` failures), single-pass `explain` (`check_values=False` and `check_values=True`, `PlanReport` `matched`/`shadowed_rules`/`savings_ratio` formulas, human-readable `__str__`, and non-skip `QArray`/`FakeQuantized` conflict reporting), and `verify_plan_compatibility(..., checkpoint_manifest=...)` (`PlanCompatibilityError` normalized attributes and `<V1` fingerprint swap detection).
    *   Verify the lifecycle state-transition matrix (`allow_empty=False` across transforms including `Rule(..., skip=True)` on QLoRA `QArray`s, `range=fixed` `ValueError`, `FakeQuantized`/`QArray` rejection in `converted_template` and `prepared_template`, `DTypeLike` `jnp.bfloat16` normalization, and unmatched QLoRA `QArray` preservation in `prepare`), `encoding.layout` conformance (`converted_template(...) == jax.eval_shape(quantize, ...)` including 0D and `packed=True`), and `storage_bits(enc, shape, packed=True) == q_leaf.nbytes * 8` for each `QArray` leaf returned by `converted_template(..., packed=True)` (and matching `packed=False` pair) with zero device allocation and BF16 `compute_dtype` reload on default-float32 abstract models.
    *   Verify 64-bit `blake2b` `uint32` PRNG determinism with `layer_index` and `partition_axes` (bare-`str` `TypeError` directly and from selector callables), `leaf_roles`/`roles`/`trainable_mask`/`decay_mask` (verifying `decay_mask(params)` and `mask=lignax.decay_mask` skip `"quant.scale"`, `"quant.zero_point"`, `"quant.frozen"`, and `ndim < 2` biases/norms while decaying 2D+ weights/LoRA adapters and preserving `None` children), and `compiled.memory_analysis()` asserting `scoped_stats.temp_size_in_bytes < top_level_stats.temp_size_in_bytes` on a multi-layer `jax.checkpoint` model.

#### 29. `tests/test_export_ops.py` (Create)
*   **Type / Scope:** Export lowering seam and import-DAG test suite (Phase 3, extended in Phase 4).
*   **Proposed Changes:**
    *   Verify module-attribute monkey-patching on `lignax.export_ops` and `lowering_context(*, dequantize=..., qdq=..., mode=...)` interception across direct `from lignax.export_ops import ...` and `functools.partial` aliases, including narrow `IntFormat` `[qmin, qmax]` preservation via `formats.from_native_dtype`.
    *   Assert neither `dequantize_linear` nor `quantize_dequantize_linear` is import-time JIT-wrapped; verify `mode="plain_onnx"` emits zero `bitcast_convert_type` primitives in `"float8_e4m3fn"`, `"float8_e5m2"`, and `"float4_e2m1fn"` jaxprs (including FP8 `scale` and `±Inf` clamping on `!has_inf` formats, preventing opset-26 ONNX `BitCast` lowering), and verify `ValueError` on unknown `mode` or `mode="plain_onnx"` + custom `qdq`.
    *   Verify explicit-axis ONNX-canonical squeezing (including 1-channel `(1, K)` weights), non-negative `axis` and canonical `out_dtype` normalization, and bypass-list routing (including odd integer widths) on `QArray.dequantize` and `StaticQuantizer.__call__`, confirm Layer 1 `fake_quant` never calls `export_ops`, and run an `ast.parse` runtime import-graph check (pruning `if TYPE_CHECKING:` blocks) over `src/lignax/*.py` enforcing the strict 12-tier order `errors <- rounding <- formats <- spec <- {presets, numerics} <- export_ops <- packing <- {qarray, quantizer} <- paths <- {plan, roles, hygiene} <- lifecycle <- __init__` (where siblings inside `{...}` do not import one another).

### Verification Plan

*   **Dependency Sync and Runtime Isolation:**
    *   `uv sync --locked`
    *   `uv run --locked --no-dev python -c "import sys, lignax; banned = {'equinox', 'flax', 'optax', 'onnx', 'onnxruntime', 'tensorrt'}; assert not (banned & set(sys.modules))"`
*   **Unit, Conformance, Branch-Coverage, and ONNX-Parity Tests:**
    *   `uv run --locked coverage run -m pytest && uv run --locked coverage report`
    *   `XLA_FLAGS=--xla_cpu_enable_fast_math=false uv run --locked pytest tests/test_formats_conformance.py tests/test_numerics_and_ste.py`
*   **Static Analysis, Linting, and Formatting:**
    *   `uv run --locked ruff check .`
    *   `uv run --locked ruff format --check .`
    *   `uv run --locked ty check .`
    *   `uv run --locked mdformat --check --wrap 120 ./*.md src`
*   **Package Build:**
    *   `uv build --no-cache --no-sources`
*   **Coverage and Quantitative Acceptance Criteria:**
    *   `>= 90%` branch coverage across `src/lignax/` enforced by `coverage report` (`[tool.coverage.report].fail_under = 90`).
    *   Bit-exact verification against `ml_dtypes` of all 256 `"fp8_e4m3fn"`, 256 `"fp8_e5m2"`, and 16 `"fp4_e2m1fn"` codepoints, plus golden byte-vector tests for every packed format.
    *   Zero `Enum`, closure/lambda, `inf`/`nan`, or non-allowlisted object types in `aux_data`, verified by an exact-type allowlist predicate matching Section 2.1 invariant 3 across all PyTree node types.
    *   `jax.jit(...).lower(...).compile().memory_analysis()` asserting `scoped_stats.temp_size_in_bytes < top_level_stats.temp_size_in_bytes` for scoped `resolve` inside `jax.checkpoint` vs. top-level `resolve` on a multi-layer model during `value_and_grad`.

---

*Drafted with EGM*
