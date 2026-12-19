# Design 03: Low-Precision Compute

- **Author:** clementpoiret
- **Status:** Implemented (`v0.3.0`)
- **Date:** 2026-12-17

______________________________________________________________________

## Overview

Design 03 (`docs/designs/03-low-precision-compute.md`, indexed in [SITEMAP.md](./SITEMAP.md)) extends
[Design 01: Lignax Core Spine](./01-core-spine.md) with a pure-JAX low-precision matrix-multiplication subsystem
(`lignax.compute`) for native FP8, MXFP8, and NVFP4 (plus `Provisional` MXFP4) training and frozen-weight inference,
together with targeted shared updates in [Design 01](./01-core-spine.md) (`AbsMax` E8M0 rounding,
`ComputeCompatibilityError`, internal Tier-1 Threefry-2x32-12 stochastic rounding, shared Tier-3 strict JSON helpers,
native RTN fast path in `numerics`, and Layer 4.2 microscaling schema promotion) and
[Design 02: Calibration, PTQ Solvers, and Mixed-Precision Allocation](./02-calibration-and-ptq.md)
(`AbsMax.e8m0_rounding` threading and direct E8M0 code-grid alignment in `calibrate.py`).

The runtime dependency boundary stays minimal: `import lignax` requires only `jax>=0.11.2` (raised from `0.11.1` across
`lignax`, `meristax`, and `auxinax` to resolve `0.11.1`'s `vmap(scaled_matmul)` `AssertionError`) and
`ml-dtypes>=0.5.0`, with zero Equinox, Flax, Optax, ONNX, ONNX Runtime, TensorRT, or SciPy imports. `lignax.compute` is
exposed as a PEP 562 lazy subpackage (`src/lignax/compute/`) placed at Tier 11 of the 15-tier (`0..14`) AST-enforced
import DAG—strictly above `lifecycle` (Tier 10) and strictly disjoint from Design 02 (`calibrate`, `ptq`, `allocate`).

Design 03 uses Lignax's two API stability tiers: `Normative` marks stable public contracts, and `Provisional` marks
experimental APIs that may evolve across `0.x` minor releases while Blackwell and research validation matures. One
canonical-coordinate 3-GEMM (`fprop`, `grad_lhs` / `dgrad`, `grad_rhs` / `wgrad`) `@jax.custom_jvp` + batch-coalescing
primitive engine serves two audiences:

1. **Engineers.** Choose `fp8_rowwise` for native FP8, then compare `mxfp8` or `nvfp4` on Blackwell. Use
   `compute.linear`, `compute.dot_general` or the two-operand `compute.einsum`. A policy describes the three products
   independently of the hardware. `backend="native"` requests an XLA FP8 product or a block-scaled
   [`jax.nn.scaled_matmul`](https://docs.jax.dev/en/latest/_autosummary/jax.nn.scaled_matmul.html). XLA may execute
   either in software. Use `explain_policy` to inspect alignment, `capabilities()` to inspect lowering support and
   `require_hardware=True` to enforce capability on first trace. Use `backend="emulated"` for an FP32 reference product
   over decoded values. See the [compute guide](../how-to/low-precision-compute.md).

1. **Researchers (composable 3-GEMM policies, `OperandQuantizer` + `QuantizeContext`, & `Provisional` recipes):**

   - Compose per-GEMM or per-operand precision rules (`Policy.with_high_precision(...)`, per-operand `HIGH_PRECISION`
     for emulated `W4A16`/`W8A16`, hybrid FP4/FP8 GEMMs, emulated DeepSeek-V3 `1x128 × 128x128` blockwise FP8) and
     contracting-axis Random Hadamard Transforms (`RHTConfig`).
   - Implement custom joint `(codes, decode_scale)` quantizers via `OperandQuantizer` and `QuantizeContext` (backing
     `Provisional` `nvfp4_four_over_six` and `nvfp4_quartet_ii` `MS-EDEN`, alongside `QSpecQuantizer`-backed
     `Provisional` `mxfp4`) while inheriting autodiff, two-domain PRNG splitting (isolating per-shard stochastic
     rounding from contracting-shared RHT signs), reference comparisons and eligible Blackwell lowering without forking
     `lignax.compute`.

### Cross-Library Ownership and Glossary

Two sibling JAX libraries in external repositories consume `lignax`: `meristax` (Equinox model definitions,
batched-token dispatch, layer wrappers, checkpoints, and ONNX export) and `auxinax` (Optax-based optimizers,
quantization-aware routing, low-precision state codecs, and training step builders). Ownership follows the shared
contract: **`lignax` owns framework-free numerical matmul primitives, scaling arithmetic, and hardware capability
probes; `meristax` owns Equinox layer wrappers and model-level placement; `auxinax` owns parameter updates and optimizer
state**. Auxinax recognizes layers by `_auxinax_layer_kind` without importing the model library. Its `bf16+int8` split
master weights expose BF16 arrays to compute. `CompandedCodec` compresses optimizer state independently, and
`RNGStreams.quantization` supplies a stream separate from dropout.

| Term / Symbol                                                                                   | Owner                                                                | Stability     | Definition and Role                                                                                                                                                                                                                                                                       |
| :---------------------------------------------------------------------------------------------- | :------------------------------------------------------------------- | :------------ | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Policy` / `GemmSpec` / `HIGH_PRECISION`                                                        | `lignax.compute`                                                     | `Normative`   | Hardware-agnostic, JSON-serializable frozen 3-GEMM recipe passing `spec.validate_aux_data_object` and specifying `(fprop, grad_lhs, grad_rhs)`, keyword-only `pad_contracting` / `qarray_bwd` / `backward_from_forward`, and read-only `.requires_key`.                                   |
| `dot_general` / `linear` / `einsum`                                                             | `lignax.compute`                                                     | `Normative`   | Pure-JAX `@jax.custom_jvp` + batch-coalescing (`vmap_axes="coalesce" \| "independent"`) low-precision matrix multiplication primitives executing canonical `(B_flat, Free, Contracting)` GEMMs over `(Array, Array)` or unpacked frozen `QArray`s under `backend="native" \| "emulated"`. |
| `OperandQuantizer` / `QuantizeContext`                                                          | `lignax.compute`                                                     | `Normative`   | Extensible per-operand quantization protocol mapping canonical `(x_canon, key, ctx)` to an unpacked `QArray` via `QuantizeContext` (`is_native`, `quantize`, `decode`) with unconditional decode-only cast-elision protection.                                                            |
| `RHTConfig`                                                                                     | `lignax.compute`                                                     | `Normative`   | Local power-of-2 contracting-axis Sylvester Random Hadamard Transform (`block_size in {16, 32, 64, 128}`) applying random `±1` signs before orthogonal $H_d$ matmul identically to both operands of a GEMM.                                                                               |
| `ShardAxes`                                                                                     | `lignax.compute`                                                     | `Normative`   | Canonical 4-role manual `shard_map` axis descriptor (`batch`, `lhs_free`, `rhs_free`, `contract`) with `data_parallel`, `column_parallel`, and `row_parallel` convenience constructors for `compute.linear`.                                                                              |
| `capabilities` / `Capabilities` / `explain_policy` / `PolicyExplanation` / `GemmExplanation`    | `lignax.compute`                                                     | `Normative`   | Lazy, memoized hardware capability probe (pure host metadata plus per-lowering CUDA GEMM HLO probes via `jax.ensure_compile_time_eval`, never called on default `require_hardware=False` traces) and pure-Python static explainer over shapes, arrays, or unpacked `QArray`s.             |
| `ComputeCompatibilityError`                                                                     | `lignax.errors`                                                      | `Normative`   | Structured `(LignaxError, ValueError)` subclass carrying `backend`, `gemm`, and `reason` attributes for fail-closed recipe/hardware incompatibility reporting.                                                                                                                            |
| `presets.{fp8_tensorwise, fp8_rowwise, mxfp8, mxfp8_hybrid, nvfp4}`                             | `lignax.compute.presets`                                             | `Normative`   | Published FP8, MXFP8, and NVIDIA NVFP4 (`arXiv:2509.25149`) training recipes targeting hardware-native kernels (FP8 on Ada/Hopper/Blackwell; MXFP8 and NVFP4 on Blackwell).                                                                                                               |
| `presets.mxfp4`                                                                                 | `lignax.compute.presets`                                             | `Provisional` | Experimental OCP MXFP4 training recipe (`QSpecQuantizer` over `lignax.presets.mxfp4` with E8M0-ceil, `rht=None`); native on Blackwell from `jax>=0.12.1`.                                                                                                                                 |
| `presets.{nvfp4_four_over_six, nvfp4_quartet_ii}`                                               | `lignax.compute.presets`                                             | `Provisional` | Experimental Four-Over-Six (`arXiv:2512.02010`) and Quartet II `MS-EDEN` (`arXiv:2601.22813`) NVFP4 recipes built on `FourOverSixQuantizer`, `MsEdenQuantizer`, and `RHTConfig`.                                                                                                          |
| `AbsMax(e8m0_rounding=...)`                                                                     | `lignax.spec` / `numerics`                                           | `Normative`   | Shared Layer-1 Denormals-Are-Zero / Flush-To-Zero (DAZ/FTZ)-safe bitwise E8M0 `"floor"`/`"ceil"` rounding (storage defaults to OCP MX v1.0 `"floor"`, compute presets select `"ceil"`), paired with internal Tier-1 Threefry-2x32-12 stochastic bit generation.                           |
| `ComputeLinear`, `meristax.quantize` compute planning, `config.json["quantization"]["compute"]` | `meristax` Design `06` (`06-low-precision-compute.md`, sibling repo) | Consumer      | Flat standalone Equinox linear compute layer (`_is_batched_dispatch = True`, `_auxinax_layer_kind = "linear"`), selective high-precision layer placement, checkpoint persistence, and the standalone delayed-scaling GPU benchmark.                                                       |

## The Problem

Compression alone does not determine the arithmetic used for training or inference. Four issues shape the compute API.

1. **Control over operand quantization.** In JAX 0.11.2 and 0.12.1, the high-level
   [`scaled_dot_general` implementation](https://github.com/jax-ml/jax/blob/2fee902bd0f9fb59e281783b61b9c36d6f03e54f/jax/_src/cudnn/scaled_matmul_stablehlo.py)
   handles its own quantization. We need 16×16 transposition-invariant weight tiles, stochastic rounding and paired
   random Hadamard transforms. The lower-level `scaled_matmul` accepts quantized operands and 1D contracting scales in
   `(B, M, K) @ (B, N, K).T` form. A per-tensor multiplier belongs outside this kernel.
1. **Alignment and gradients.** The contracting and free axes rotate between the forward product and each derivative. A
   specification tied to the last axis of a model weight has different implications after transposition. The weight
   gradient contracts over the example and token dimensions. Token counts such as 197, 261 and 1374 need padding for
   many products. Treating every token as a separate call can materialize one output-sized weight gradient per token.
   For frozen compressed weights, preserve compact residuals, exclude codes and scales from differentiation and avoid
   export-specific dequantization.
1. **Scale choice.** The storage convention for MX can clip large values. The compute policy also needs a ceiling rule.
   A Four Over Six candidate using a global denominator of `6 * 448` would require a local scale of 672 on the peak
   block. E4M3 stops at 448. Selecting the scale using stochastic draws changes the estimator, and directly summing
   squared errors can overflow or underflow. Quartet II additionally changes decode scales after assigning FP4 codes,
   requiring a joint quantizer.
1. **Backend and mesh effects.** Compiler optimizations can remove narrow round trips or fuse random draws across layers
   into large temporary buffers. Under `shard_map`, independent stochastic rounding and paired Hadamard signs require
   different key derivations. Hardware acceleration depends on the compiled lowering, even when the operand encoding is
   valid.

## Goals

- **Strict dependency firewall and Tier-11 lazy isolation:** Keep `import lignax` strictly on `jax>=0.11.2` and
  `ml-dtypes>=0.5.0`, expose `lignax.compute` as a PEP 562 lazy subpackage at Tier 11 (bidirectionally disjoint from
  Design 02 and `scipy`) with an AST-enforced 7-sub-tier (`0..6`) internal DAG.

- **Canonical-coordinate 3-GEMM engine with `jax.vmap` batch coalescing for float training and frozen `QArray`s:**
  Provide `compute.linear`, `compute.dot_general`, and strict 2-operand `compute.einsum` over canonical
  `(B_flat, Free, Contracting)` GEMMs with hardware-agnostic `Policy` descriptors, runtime
  `vmap_axes: Literal["coalesce", "independent"] = "coalesce"` honored identically across `"native"` and `"emulated"`,
  coalescing of eligible reduced weight gradients under `grad(vmap(checkpoint(f)))`, per-example `vmap(grad(f))`
  gradients, skipped unperturbed backward GEMMs via `SymbolicZero` tangents, original floating-point weight references,
  compact frozen `QArray` residuals, and direct `numerics.dequantize` isolation.

- **Deterministic 2-backend dispatch with zero silent fallback:** Separate execution `backend="native" | "emulated"` and
  `require_hardware: bool = False` from `Policy`; route `"native"` statically per GEMM to `xla_fp8` or `scaled_matmul`
  with `ComputeCompatibilityError` on incompatible recipes, native RTN fast paths with unconditional decode-only
  `optimization_barrier` widening, zero-probe default tracing (`jax.eval_shape`, cross-platform `jax.export`), and lazy
  per-lowering CUDA HLO probes under `jax.ensure_compile_time_eval()`.

- **Unified shared lower-tier primitives and composable researcher seams:** Update
  [01-core-spine.md](./01-core-spine.md) and [02-calibration-and-ptq.md](./02-calibration-and-ptq.md) in place
  (`ComputeCompatibilityError`, Tier-1 Threefry-2x32-12 stochastic bit generation, shared strict JSON helpers,
  DAZ/FTZ-safe `AbsMax(e8m0_rounding=...)`, direct E8M0 `calibrate.mse` sweeps, and Layer 4.2 microscaling schema
  promotion to `Normative`), and expose `OperandQuantizer` + `QuantizeContext`, `FourOverSixQuantizer`,
  `MsEdenQuantizer`, `RHTConfig`, `out_sharding` (`AxisType.Explicit`), and 4-role `ShardAxes`.

- **Reference checks and hardware qualification.** Test five `Normative` presets (`fp8_tensorwise`, `fp8_rowwise`,
  `mxfp8`, `mxfp8_hybrid`, `nvfp4`) and three `Provisional` presets (`mxfp4`, `nvfp4_four_over_six`,
  `nvfp4_quartet_ii`). Target at least 90% branch coverage on CPU CI. Check hardware support on Ada, Hopper and
  Blackwell by product, shape and JAX stack. See the [measured cases](#measured-lowering-and-hardware-qualification).

- **Tracked specification and guide synchronization:** Keep [01-core-spine.md](./01-core-spine.md),
  [02-calibration-and-ptq.md](./02-calibration-and-ptq.md), [SITEMAP.md](./SITEMAP.md),
  [src/lignax/EGM.md](../../src/lignax/EGM.md), and [src/lignax/compute/EGM.md](../../src/lignax/compute/EGM.md) aligned
  with shipped APIs.

## Non-Goals

- Implementing Equinox layer classes (`ComputeLinear`), model-level selective precision policies, Equinox wrapper
  dispatch, or `config.json` checkpoint I/O inside `lignax` (owned by sibling repository `meristax` Design `06`,
  `06-low-precision-compute.md`).
- Implementing optimizer state codecs, master-weight residual storage, or oscillation-suppression weight resets
  (`OsciReset` / TetraJet-v2) inside `lignax` (owned by sibling repository `auxinax`).
- Shipping delayed-scaling `amax`-history update rules, `ExternalScales` PyTrees, or backward `amax(dY)` cotangent
  carriers in the public API. The [observer](#delayed-fp8-observation-experiment) remains experimental.
- Shipping hardware-unaccelerated `fp8_blockwise` (DeepSeek-V3 `1x128 × 128x128` FP32 scales) or `mxfp4_quartet`
  (`arXiv:2505.14669`, superseded on Blackwell NVFP4 by `nvfp4_quartet_ii`) as built-in presets in
  `lignax.compute.presets` (both compose externally from the public `Policy` / `OperandQuantizer` / `RHTConfig` seams).
- Bundling deferred Design 01 items (`grids()` / latent-free FP8/INT8 training, `absmean` BitNet b1.58, `"noise"`
  rounding, `rms` range estimator, `Log2Format`, `QArray` signed/unsigned re-encoding), general spatial
  `conv_general_dilated` (pointwise convolutions can be explicitly reformulated with `dot_general`), or distributed
  data-parallel gradient-compression codecs into Design 03.
- Supporting forward-mode AD (`jax.jvp` / `jacfwd`), second-order differentiation (`grad(grad(...))`), multi-operand
  `einsum` contraction-path optimization (`opt_einsum`), unary/trace/diagonal/single-operand-sum `einsum` expressions,
  or custom Pallas/Triton CUDA kernels.

## Critical User Journeys (CUJs)

### CUJ 1: Train a ViT on one or several devices

- **Given** BF16 activations of shape `(8, 197, 768)` and a shared `(3072, 768)` weight, select a policy supported by
  the installed JAX stack. Keep the unquantized model as a baseline.
- **When** calling `compute.linear` under `jax.jit` and `jax.value_and_grad`, use a fresh step key for stochastic
  products. Bind the key before a coalesced `jax.vmap`. For manual `shard_map`, supply the operand roles via `ShardAxes`
  and sum partial products on the correct axes.
- **Then** the ordinary reduced weight gradient contracts over `8 * 197 = 1576` rows. The default padding gives 1584 for
  native FP8 and 1600 for native MXFP8 or NVFP4. Per-example outer scales remain independent in the forward pass and
  input gradient. Check the actual HLO, peak memory and step time. Compare single-device, automatic, explicit and manual
  sharding with the same keys and cotangents. Local maxima can alter the grid.

### CUJ 2: Implement and validate a research recipe

- **Given** the reference papers and code in [Additional Resources](#additional-resources), compose an
  `OperandQuantizer`, a high-precision control such as `fp8_rowwise.with_high_precision(grad_rhs=True)` or a mixed
  policy. One-sided quantization and DeepSeek-style 128×128 FP32-scaled weights require emulation.
- **When** evaluating Four Over Six, compare both deterministic candidates against an independent reconstruction. Check
  peak headroom, midpoint ties and numerical extremes. For Quartet II, use the decoded forward values, matched 128-wide
  rotations and Monte Carlo comparisons for MS-EDEN. Keep the original-input control distinct.
- **Then** compare operand codes, decode scales, and each product separately. Report conditional bias and squared error
  against specified inputs as well as end-to-end gradient error. See the
  [FP4 operand study](#fp4-backward-operand-experiment). Saturation and nearly zero groups limit claims about
  unbiasedness. Native lowering rejects incompatible policies.

### CUJ 3: Run frozen weights and train adapters

- **Given** unpacked frozen `QArray` weights, keep adapters trainable and exclude frozen codes and scales. For NVFP4
  weights that must transpose in the input gradient, use `lignax.presets.nvfp4_2d`. For a 1D-block MXFP8 weight, choose
  `qarray_bwd="dequantize_hp"` to allow a high-precision input gradient.
- **When** running native inference with a compatible built-in policy, omit the key. During adapter training pass a key
  for stochastic backward products. Verify frozen-operand orientation before applying any online transform.
- **Then** the native forward product consumes the weight encoding directly. The inactive weight gradient is skipped. A
  frozen weight remains compact in backward residuals, even when the selected backward product must decode it. An active
  low-precision product cannot apply an online rotation to a frozen operand.

### CUJ 4: Move from CPU checks to a GPU deployment

- **Given** a policy descriptor, round-trip it using `to_json` and `from_json`. Preserve the explicit operand formats
  and backward semantics. Backend, hardware enforcement and mesh choices stay outside the descriptor.
- **When** checking a deployment, use `compute.explain_policy(policy, ..., capabilities=target_caps)` for static
  geometry and target support. Keep the default `require_hardware=False` for abstract and export checks. Run deployment
  tests with `backend="native", require_hardware=True`.
- **Then** unsupported kernels raise `ComputeCompatibilityError` on first trace. Validate symbolic free dimensions on
  deterministic forward products and inspect the compiled kernels at representative shapes.

## Technical Plan (Architecture)

Module-level internal mechanics, private helpers, JAX primitive registrations, and verified XLA/CUDA invariants are
documented in [src/lignax/EGM.md](../../src/lignax/EGM.md) and
[src/lignax/compute/EGM.md](../../src/lignax/compute/EGM.md). This section defines the architectural boundaries and
public contracts.

### 1. Architecture and Import-DAG Topology

`lignax.compute` lives in a PEP 562 lazy subpackage (`src/lignax/compute/`) placed at **Tier 11** of the 15-tier
(`0..14`) runtime import DAG—strictly above `lifecycle` (Tier 10) and strictly disjoint from Design 02 (`calibrate` Tier
11, `ptq` Tier 12, `allocate` Tier 13). Importing top-level `lignax` never imports `lignax.compute`, and importing
`lignax.compute` never loads Design 02 or `scipy`.

```mermaid
flowchart TD
    Core["Tiers 0..10: Design 01 Core Spine (errors -> rounding -> formats -> spec -> numerics -> ... -> lifecycle)"]
    subgraph Compute["Tier 11: src/lignax/compute/ (PEP 562 lazy)"]
        P0["Sub-tier 0: _policy.py (descriptors, built-in quantizers, JSON/fingerprint, PRNG split, classifier)"]
        P1["Sub-tier 1: _capabilities.py (Capabilities, lazy HLO probes, explain_policy)"]
        P2["Sub-tier 2: _backends.py (QuantizeContext, Sylvester RHT, padding, backend executors)"]
        P3["Sub-tier 3: _prim.py (quarantined JAX primitives, vmap batchers, transposes)"]
        P4["Sub-tier 4: _ops.py (canonical frame, custom_jvp, QArray isolation, dot_general/linear/einsum)"]
        P5["Sub-tier 5: presets.py (5 Normative + 3 Provisional Policy presets)"]
        P6["Sub-tier 6: __init__.py (public compute exports)"]
        P0 --> P1 --> P2 --> P3 --> P4 --> P5 --> P6
    end
    subgraph Design02["Tiers 11..13: Design 02 (PEP 562 lazy, disjoint from compute)"]
        Cal["Tier 11: calibrate.py"]
        Ptq["Tier 12: ptq.py"]
        Alloc["Tier 13: allocate.py"]
        Cal --> Ptq --> Alloc
    end
    Root["Tier 14: src/lignax/__init__.py (_LAZY_SUBMODULES = allocate, calibrate, compute, ptq)"]
    Core --> P0
    Core --> Cal
    P6 --> Root
    Alloc --> Root
```

Grouping descriptors, built-in quantizers, serialization, and the shared static GEMM compatibility classifier in
`_policy.py` (Sub-tier 0) keeps intra-subpackage imports strictly monotonic (`0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6`) and
prevents drift between `explain_policy` (`_capabilities.py`) and runtime dispatch (`_backends.py`), while quarantining
semi-public JAX primitive batching and transpose registrations inside `_prim.py` (Sub-tier 3). Both the top-level
15-tier DAG and `compute/`'s 7-sub-tier DAG are enforced by AST inspection in
[tests/test_export_ops.py](../../tests/test_export_ops.py) (see
[src/lignax/compute/EGM.md](../../src/lignax/compute/EGM.md#internal-runtime-import-dag-06)).

### 2. Shared Lower-Tier, Error, and Calibration Updates

Four shared updates prevent scaling, RNG, and serialization duplication across Design 01 storage/PTQ, Design 02
calibration, and Design 03 compute (with [01-core-spine.md](./01-core-spine.md) and
[02-calibration-and-ptq.md](./02-calibration-and-ptq.md) updated in place; implementation mechanics live in
[src/lignax/EGM.md](../../src/lignax/EGM.md)):

1. **Structured compatibility exception (`lignax.errors`, Tier 0, `Normative`):**
   `ComputeCompatibilityError(LignaxError, ValueError)` exposes `backend: str`, `gemm: str`, and `reason: str` (matching
   `PlanCompatibilityError`'s structured-attribute pattern).
1. **Tier-1 Threefry-2x32-12 single-draw stochastic rounding (`rounding.py` / `formats.py`, Internal):** All stochastic
   rounding in Lignax routes through a single shape-cached 12-round Weyl-premixed pure-`uint32` Threefry-2x32-12 bit
   generator supporting `AxisType.Explicit` `out_sharding` propagation and `jax.vmap`-safe key broadcasting, failing
   closed on non-integer or symbolic shapes. Halving `FloatFormat` RNG draws per element and avoiding
   `jax.random.bits`'s shared `iota_2x32_shape` prevents $O(L)$ horizontal-fusion GPU HBM spikes while keeping 1-device,
   `AxisType.Auto`, and `AxisType.Explicit` bit-identical.
1. **Shared strict JSON helpers (`spec.py`, Tier 3, Internal):** Non-finite-rejecting strict JSON helpers are hoisted
   from `ptq.py` into Tier-3 `spec.py` and shared across `ptq.py`, `allocate.py`, and `compute/_policy.py`.
1. **Bitwise DAZ/FTZ-immune E8M0 `"ceil"` rounding, native RTN fast path, & Layer 4.2 promotion (`spec.py`,
   `numerics.py`, `quantizer.py`, `calibrate.py`, `Normative`):**
   - `AbsMax(e8m0_rounding: Literal["floor", "ceil"] = "floor")` keeps `lignax.absmax` and
     `lignax.presets.{mxfp8, mxfp4}` on the MX 1.0 exponent-difference `"floor"` convention (omitting `"e8m0_rounding"`
     from JSON when `"floor"` so `v0.1.x`/`v0.2.0` wire JSON stays byte-identical, and rejecting `"ceil"` on non-E8M0
     encodings in `QSpec.__post_init__`).
   - E8M0 `"ceil"` extraction operates purely in `uint32` (immune to XLA CPU DAZ/FTZ subnormal flushing down to
     $2^{-149}$), threaded through `numerics.scales_from_range`, `StaticQuantizer.from_range`, and `calibrate.*`, while
     `calibrate.mse` evaluates E8M0 candidate scale codes directly for both `"floor"` and `"ceil"`.
   - `numerics` exposes an internal native RTN fast path used by `QSpecQuantizer` (clamped `FloatFormat.encode` +
     decode-only `optimization_barrier` on narrow-float scale widening), while the public `numerics.quantize_raw` uses
     software rounding by default and shares the same scale logic.
   - Layer 4.2 microscaling schema slots (`Block2D`, `float8_e8m0fnu`, `float8_e4m3fn`, two-level `Encoding.scales`) are
     promoted from `Provisional` to `Normative` in [01-core-spine.md](./01-core-spine.md).

### 3. Policy, Extensibility Protocols, and Presets

Policy descriptors use frozen dataclasses and pass `spec.validate_aux_data_object`. `GemmSpec` and `RHTConfig`
round-trip via `to_dict()` and `from_dict()`. `Policy` additionally provides `to_json()`, `from_json()` and a canonical
`.fingerprint()` (`sha256:...`). The JSON reader enforces version-specific key sets and rejects `NaN` and `Infinity`.
See [src/lignax/compute/EGM.md](../../src/lignax/compute/EGM.md#policy-quantizer--quantizecontext-invariants) for
internal quantizer and barrier details.

- **`HIGH_PRECISION`:** Frozen singleton (`HighPrecisionPass()`, `.requires_key == False`) denoting an unquantized GEMM
  pass **or** an individual unquantized operand slot inside `GemmSpec(lhs, rhs)` (enabling emulated `W4A16`/`W8A16`
  while failing closed on `backend="native"` when only one operand is quantized).
- **`RHTConfig(block_size: int = 16)`:** Local power-of-2 Sylvester Hadamard transform
  (`block_size in {16, 32, 64, 128}`) along canonical contracting axis `-1` of both GEMM operands. One tile-scoped
  random `±1` sign vector of shape `(block_size,)` is drawn per GEMM from `k_rht`. Contracting shards share the signs
  without a collective. A fresh step key resamples signs as well as stochastic rounding. The NVIDIA baseline used static
  signs in its [ablation](https://arxiv.org/html/2509.25149v1). Within a GEMM the transform acts on both operands with
  the same signs. In exact arithmetic, normalized $H_d$ gives $(A D H_d)(B D H_d)^\top = A B^\top$. On
  `backend="native"` with `bfloat16`/`float16` inputs, signs are folded directly into the small `(d, d)` unnormalized
  `±1` Sylvester matrix (`h_signed = sylvester * signs[:, None]`) to run on BF16/FP16 Tensor Cores with FP32
  accumulation and zero `(B, Free, K)` signed intermediate buffer, scaling by $1/\sqrt{d}$ in the FP32 epilogue;
  `"emulated"` and `float32` inputs use normalized float32 `Precision.HIGHEST`.
- **`QuantizeContext` & `OperandQuantizer` protocol (`Normative`):**
  - `QuantizeContext` encapsulates execution mode (`is_native: bool`) and two methods accepting `fmt: Format | str`:
    `ctx.quantize(x_scaled, fmt, *, rounding="nearest", key=None) -> Array` (clamped native `FloatFormat.encode` on
    native RTN; integer-ALU emulation otherwise) and `ctx.decode(codes, fmt) -> Array` (unconditional
    `optimization_barrier` widening on native `FloatFormat`s so XLA's `simplify-fp-conversions` cannot elide
    `quantize -> decode` round-trips, leaving hot GEMM operand paths unbarriered).
  - `OperandQuantizer` defines `.encoding: Encoding`, `.requires_key: bool`, `.contracting_multiple: int`, and
    `.quantize_operand(x_canon, *, key, ctx) -> QArray` returning an unpacked canonical `QArray` matching
    `spec.compute_blocked_view` and `Encoding.layout` invariants (unifying dynamic operands with frozen `QArray`s).
- **Built-in quantizers:**
  - **`QSpecQuantizer(spec: QSpec)` (`Normative`):** Auto-wraps `QSpec`s passed to `GemmSpec`, rejects `Fixed`/`Learned`
    ranges (`ValueError`), ignores `QSpec.estimator` (autodiff is owned by `lignax.compute`), and delegates directly to
    Tier-4 `numerics`.
  - **`FourOverSixQuantizer(encoding: Encoding, rounding: Literal["nearest", "stochastic"] = "nearest")` (`Provisional`,
    `arXiv:2512.02010` §3.3):** Two-level symmetric NVFP4 quantizer (`Block(-1, 16)` or `Block2D((-2, -1), (16, 16))`)
    with `global_scale = max(amax_g / (6 * 256), float32.tiny / 2**-9)` for a nonzero tensor, or one for an all-zero
    tensor. Both adaptive quantizers use `rounding._grid_divide` for FP32 block peaks in global units. Divide these
    reduced peaks by six via `numerics._peak_scale` to avoid double rounding at E4M3 midpoints. Division by four is
    exact on the normal grid. Use deterministic RTN for both candidates and `rounding._grid_divide` on the combined
    scale to preserve FP4 midpoints under reciprocal-multiply lowering. For global scale $g$ and candidate
    reconstructions $a$ and $b$ in units of $g$, choose four exactly when $\sum(a-b)\,[g(a+b)-2x]<0$. The sign gives the
    difference between the two squared errors. The implementation shifts both terms inside the brackets by the same
    power of two to protect FP32 range. Split the shifted global scale into high and low parts to retain the residual
    when the leading product rounds to twice the input. This single reduction cancels equal contributions before
    summing. Choose six on a tie. Only draw SR after selecting the scale when requested.
  - **`MsEdenQuantizer(block_size: int = 16, rht_group_size: int = 128, global_scale_headroom: float = 256.0, eps: float = 1e-7)`
    (`Provisional`, `Quartet II`, `arXiv:2601.22813`):** 1D NVFP4 quantizer over RHT-rotated chunks (`GemmSpec` enforces
    paired `RHTConfig(rht_group_size)`). The correction $\gamma = \|u\|_2^2 / \langle u, v \rangle$ uses the entire
    rotated group. Scaling both vectors by the same factor cancels in the ratio. Scale the denominator guard by the
    squared group peak and use a unit correction for zero or ill-conditioned groups. Round the corrected decode scales
    stochastically to E4M3, preserving the subnormal tail and saturating at 448 without re-encoding FP4 values. Clipping
    and zero groups limit any unbiasedness claim.
- **`GemmSpec` and `Policy` (`Normative`):**
  - `GemmSpec(lhs, rhs, rht=None)` rejects `rht` with any `HIGH_PRECISION` slot, enforces `MsEdenQuantizer` + matching
    `RHTConfig` pairing, and exposes `.requires_key`.
  - `Policy(fprop, grad_lhs, grad_rhs, *, pad_contracting=True, qarray_bwd="error", backward_from_forward=False)`
    exposes `.requires_key` and `.with_high_precision(*, fprop=False, grad_lhs=False, grad_rhs=False)`. The optional
    `backward_from_forward=True` mode requires deterministic forward casts with no forward RHT. It transposes decoded
    forward operands before applying backward transforms. Whole `HIGH_PRECISION` passes retain their original floating
    inputs.
  - `to_dict()` and `from_dict()` use a static allowlist of `high_precision`, `gemm`, `qspec`, `four_over_six`,
    `ms_eden` and `RHTConfig`. Custom quantizers fail closed on serialization and fingerprinting. Version 1 preserves
    independent casts, prior fingerprints and all explicitly stored formats. Version 2 requires `backward_from_forward`
    as a boolean. Independent policies serialize in version 1. Names of presets do not identify serialized policies. A
    changed policy or static descriptor can require a new JIT compilation. No scale history or optimizer state is added
    by either choice.

#### Built-in Presets (`lignax.compute.presets`, canonical `(Free, Contracting)` coordinates)

The table names the **source operands**. In the canonical frame each product computes `A @ B.T`, with the last axis of
each operand contracting. For `compute.linear(X, W)`, the pairs `(A, B)` are `(X, W)` for the forward product,
`(dY, W.T)` for dX and `(dY.T, X.T)` for dW. The same rule applies after canonicalizing `dot_general`. Backward products
normally cast from the original floating operands. `nvfp4_quartet_ii` transposes the decoded forward operands before
rotation and MS-EDEN quantization. `Channel((-1,))` reduces each product's contracting axis.

The [compute presets](../../src/lignax/compute/presets.py) use a minimum nonzero FP32 scale of `float32.tiny` for
tensorwise and rowwise FP8. Standard NVFP4 uses `max(amax / (6 * 448), float32.tiny / 2**-9)` for nonzero outer scales,
keeping the combined step normal even at the smallest positive E4M3 block scale. These FP8 and NVFP4 outer scales
default to one for an all-zero reduction. MX presets select `AbsMax("ceil")` on top of the core encodings.

| Preset (`lignax.compute.presets`)          | Tier          | `fprop` (`lhs_fwd`, `rhs_fwd`, `rht`)                                                                        | `grad_lhs` / `dgrad` (`dY`, `rhs_fwd`, `rht`)                                                                   | `grad_rhs` / `wgrad` (`dY`, `lhs_fwd`, `rht`)                                                              | Native Lowering                            |
| :----------------------------------------- | :------------ | :----------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------- | :----------------------------------------- |
| `fp8_tensorwise` (`arXiv:2209.05433`)      | `Normative`   | `fp8_e4m3fn` `Tensor()` RTN, `fp8_e4m3fn` `Tensor()` RTN, `None`                                             | `fp8_e5m2` `Tensor()` RTN, `fp8_e4m3fn` `Tensor()` RTN, `None`                                                  | `fp8_e5m2` `Tensor()` RTN, `fp8_e4m3fn` `Tensor()` RTN, `None`                                             | `xla_fp8` (Ada/Hopper/Blackwell)           |
| `fp8_rowwise` (TorchAO)                    | `Normative`   | `fp8_e4m3fn` `Channel((-1,))` RTN, `fp8_e4m3fn` `Channel((-1,))` RTN, `None`                                 | `fp8_e4m3fn` `Channel((-1,))` RTN, `fp8_e4m3fn` `Channel((-1,))` RTN, `None`                                    | `fp8_e4m3fn` `Channel((-1,))` RTN, `fp8_e4m3fn` `Channel((-1,))` RTN, `None`                               | `xla_fp8` (outer-axis FP32 epilogue)       |
| `mxfp8` (all E4M3)                         | `Normative`   | `fp8_e4m3fn` `Block(-1, 32)` E8M0-ceil RTN, `fp8_e4m3fn` `Block(-1, 32)` E8M0-ceil RTN, `None`               | `fp8_e4m3fn` `Block(-1, 32)` E8M0-ceil RTN, `fp8_e4m3fn` `Block(-1, 32)` E8M0-ceil RTN, `None`                  | `fp8_e4m3fn` `Block(-1, 32)` E8M0-ceil RTN, `fp8_e4m3fn` `Block(-1, 32)` E8M0-ceil RTN, `None`             | `scaled_matmul` (Blackwell)                |
| `mxfp8_hybrid` (E5M2 incoming gradients)   | `Normative`   | `fp8_e4m3fn` `Block(-1, 32)` E8M0-ceil RTN, `fp8_e4m3fn` `Block(-1, 32)` E8M0-ceil RTN, `None`               | `fp8_e5m2` `Block(-1, 32)` E8M0-ceil RTN, `fp8_e4m3fn` `Block(-1, 32)` E8M0-ceil RTN, `None`                    | `fp8_e5m2` `Block(-1, 32)` E8M0-ceil RTN, `fp8_e4m3fn` `Block(-1, 32)` E8M0-ceil RTN, `None`               | `scaled_matmul` (Blackwell)                |
| `nvfp4` (NVIDIA `arXiv:2509.25149`)        | `Normative`   | `fp4_e2m1fn` `Block(-1, 16)` E4M3+FP32 RTN, `fp4_e2m1fn` `Block2D((-2, -1), (16, 16))` E4M3+FP32 RTN, `None` | `fp4_e2m1fn` `Block(-1, 16)` E4M3+FP32 **SR**, `fp4_e2m1fn` `Block2D((-2, -1), (16, 16))` E4M3+FP32 RTN, `None` | `fp4_e2m1fn` `Block(-1, 16)` E4M3+FP32 **SR**, `fp4_e2m1fn` `Block(-1, 16)` E4M3+FP32 RTN, `RHTConfig(16)` | `scaled_matmul` (Blackwell)                |
| `mxfp4` (OCP MXFP4)                        | `Provisional` | `fp4_e2m1fn` `Block(-1, 32)` E8M0-ceil RTN, `fp4_e2m1fn` `Block(-1, 32)` E8M0-ceil RTN, `None`               | `fp4_e2m1fn` `Block(-1, 32)` E8M0-ceil **SR**, `fp4_e2m1fn` `Block(-1, 32)` E8M0-ceil RTN, `None`               | `fp4_e2m1fn` `Block(-1, 32)` E8M0-ceil **SR**, `fp4_e2m1fn` `Block(-1, 32)` E8M0-ceil RTN, `None`          | `scaled_matmul` (Blackwell, `jax>=0.12.1`) |
| `nvfp4_four_over_six` (`arXiv:2512.02010`) | `Provisional` | `FourOverSixQuantizer` `Block(-1, 16)` RTN, `FourOverSixQuantizer` `Block2D((-2, -1), (16, 16))` RTN, `None` | `FourOverSixQuantizer` `Block(-1, 16)` **SR**, `FourOverSixQuantizer` `Block2D((-2, -1), (16, 16))` RTN, `None` | `FourOverSixQuantizer` `Block(-1, 16)` **SR**, `FourOverSixQuantizer` `Block(-1, 16)` RTN, `RHTConfig(16)` | `scaled_matmul` (Blackwell)                |
| `nvfp4_quartet_ii` (`arXiv:2601.22813`)    | `Provisional` | `FourOverSixQuantizer` `Block(-1, 16)` RTN, `FourOverSixQuantizer` `Block(-1, 16)` RTN, `None`               | `MsEdenQuantizer(16, 128)`, `MsEdenQuantizer(16, 128)`, `RHTConfig(128)`                                        | `MsEdenQuantizer(16, 128)`, `MsEdenQuantizer(16, 128)`, `RHTConfig(128)`                                   | `scaled_matmul` (Blackwell)                |

### 4. Canonical GEMM Frame, Entry Points, and Contracting-Axis Padding

```text
Caller Input: (lhs, rhs, dimension_numbers)
   |
   v
[1. Canonicalize to (B_flat, Free, Contracting)]
   - Normalize negative axes; run all input/dtype/Policy/hardware checks before 0-length short-circuit.
   |
   v
[2. Contracting-axis alignment]
   - req_div = lcm(lhs.contracting_multiple, rhs.contracting_multiple, rht.block_size or 1, hw_contract_align)
     where hw_contract_align = 16 (native xla_fp8), 32 (native scaled_matmul), or 1 (emulated / high_precision).
   - Symbolic contracting dims fail closed (ValueError). Non-divisible K_flat zero-pads when pad_contracting=True
     and raises ComputeCompatibilityError when False. Ordinary calls require aligned free-axis blocks.
     Coalescing floating inputs can pad rows per mapped lane before folding lanes into one GEMM.
   |
   v
[3. Optional symmetric contracting-axis RHT (shared random +-1 signs -> Sylvester H_d)]
   |
   v
[4. Per-operand quantization (or validation of the frozen QArray encoding)]
   |
   v
[5. Deterministic backend execution (native xla_fp8 / scaled_matmul | emulated | high_precision) -> uncanonicalize]
```

- **`compute.dot_general(lhs, rhs, dimension_numbers, *, policy, backend="native", vmap_axes="coalesce", precision=None, preferred_element_type=None, key=None, shard_axes=None, out_sharding=None, require_hardware=False)`:**
  Canonical low-level entry point accepting `{bfloat16, float16, float32}` arrays or unpacked `QArray`s (rejecting
  `float64`, integers, raw `float8_*`/`float4_*` arrays, `FakeQuantized`, and `precision != None` on quantized policies
  with `TypeError`; rejecting `backend="emulated"` + `require_hardware=True` or invalid `vmap_axes` with `ValueError`).
  `preferred_element_type` defaults to `jnp.result_type(lhs_float_dtype, rhs_float_dtype)`. `vmap_axes` is a runtime
  argument strictly outside `Policy` JSON and honored identically by `"native"` and `"emulated"`. Supports symbolic
  `jax.export` batch/free dims `"B"` on deterministic RTN `fprop` with concrete contracting dims, and mirrors
  `jax.lax.dot_general`'s `out_sharding=` under `AxisType.Explicit` meshes.
- **`compute.linear(x, weight, bias=None, *, policy, backend="native", vmap_axes="coalesce", preferred_element_type=None, key=None, shard_axes=None, out_sharding=None, require_hardware=False)`:**
  Explicit `(activation, weight)` entry point (`weight: (out_features, in_features)`, `x: (..., in_features)`),
  flattening leading dims of `x` into `M_flat` with `B_flat = 1`, validating optional scalar or 1D `(out_features,)`
  real-float `bias`, and adding `y + bias.astype(y.dtype)` without upcasting `y`.
- **`compute.einsum(subscripts, lhs, rhs, *, policy, backend="native", vmap_axes="coalesce", preferred_element_type=None, key=None, shard_axes=None, out_sharding=None, require_hardware=False)`:**
  Strict 2-operand contraction parser supporting explicit `"->"`, implicit outputs, and one- or two-sided `"..."`
  ellipsis (requiring equal ellipsis ranks without size-1 broadcasting, mapping two-sided `"..."` to batch when present
  in output or contracting when omitted from `"->"`, and rejecting unary, `>= 3` operands, repeated indices,
  single-operand sum reductions, and 0-contracting outer products with `ValueError`), lowering 1-to-1 to `dot_general` +
  optional post-transpose.

### 5. Two-Backend Dispatch, `capabilities()`, and `explain_policy()`

Execution `backend` is strictly separated from `Policy` (`"native"` | `"emulated"`). `"native"` **never falls back to
`"emulated"`**; each GEMM maps statically via the shared classifier
([src/lignax/compute/EGM.md](../../src/lignax/compute/EGM.md#backend-dispatch-probing--canonical-gemm-execution)):

| GEMM Operand Pair `(lhs, rhs)`                                                                                                                                                                                                                                                                                                                   | `backend="native"` Lowering                                                                                                                                     | `backend="emulated"` Lowering                                     |
| :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------- |
| Both `HIGH_PRECISION`                                                                                                                                                                                                                                                                                                                            | `lax.dot_general` in `preferred_element_type`                                                                                                                   | `lax.dot_general` in `preferred_element_type`                     |
| **FP8 pair:** both symmetric `fp8_e4m3fn \| fp8_e5m2` (excluding `e5m2 × e5m2`), `rounding != "floor"`, each with 1-level `Tensor \| Channel` `float32` scale reducing canonical `-1`                                                                                                                                                            | **`xla_fp8`:** native FP8 `lax.dot_general` -> outer-axis FP32 scale epilogue -> cast (guarded by `optimization_barrier` only on one-row or symbolic free dims) | Integer-ALU dequantize -> FP32 `lax.dot_general(HIGHEST)` -> cast |
| **MXFP8 pair:** symmetric `fp8_e4m3fn \| fp8_e5m2` (no `e5m2 × e5m2`), `Block(-1, 32)`, `float8_e8m0fnu`, 1-level.<br>**NVFP4 pair:** symmetric `fp4_e2m1fn`, `Block(-1, 16) \| Block2D((-2, -1), (16, 16))`, `float8_e4m3fn` + `Tensor()` FP32, 2-level.<br>**MXFP4 pair:** symmetric `fp4_e2m1fn`, `Block(-1, 32)`, `float8_e8m0fnu`, 1-level. | **`scaled_matmul`:** expand any `Block2D` scales along non-contracting axis -> `jax.nn.scaled_matmul` -> FP32 `global_scale` epilogue -> cast                   | Integer-ALU + DAZ/FTZ-safe E8M0 dequantize -> FP32 GEMM -> cast   |
| Any other pair (cross-family mismatch, `e5m2 × e5m2`, `rounding="floor"`, single-operand `HIGH_PRECISION` `W4A16`, DeepSeek `128x128` FP32 blocks, `int4`/`int8`/`nf4`, asymmetric `zero_point`, `CodebookFormat`)                                                                                                                               | **Raises `ComputeCompatibilityError`** at trace time                                                                                                            | Integer-ALU `numerics` quantize + dequantize -> FP32 GEMM -> cast |

- **`capabilities(device=None) -> Capabilities`:** Frozen host-only diagnostic dataclass with `.to_dict()`, reporting
  host metadata (`platform`, `device_kind`, `compute_capability`, `jax_version`, `ml_dtypes_version`) and four probed
  hardware GEMM flags (`native_fp8`, `native_scaled_matmul_mxfp8`, `native_scaled_matmul_nvfp4`,
  `native_scaled_matmul_mxfp4`). Never invoked at import time or on default `require_hardware=False` traces
  (`jax.eval_shape`, `jax.export`; exporting a `scaled_matmul` pass for CUDA requires
  `disabled_checks=[jax.export.DisabledSafetyCheck.custom_call("__op$block_scaled_dot")]`). On CUDA GPUs, probes are
  memoized per device/JAX/`XLA_FLAGS` and run lazily inside `jax.ensure_compile_time_eval()`, checking
  `"__cublas$lt$matmul$f8"` (with `xla_gpu_enable_triton_gemm=False`) and `"__cudnn$blockScaledDot"` on `(1, 128, 128)`
  tiles (see
  [src/lignax/compute/EGM.md](../../src/lignax/compute/EGM.md#backend-dispatch-probing--canonical-gemm-execution)).
- **`explain_policy(policy, lhs, rhs, dimension_numbers=(((-1,), (-1,)), ((), ())), *, backend="native", capabilities=None) -> PolicyExplanation`:**
  Analyze shapes, `Array`s, `ShapeDtypeStruct`s or unpacked `QArray`s in Python without allocating device buffers or
  probing hardware. Supply `Capabilities` to check a different target. Frozen `PolicyExplanation` and `GemmExplanation`
  support `.to_dict()`. The policy also formats its products and errors via `__str__`. Use each product's
  `misaligned_axes` tuple (JSON list) to diagnose unresolved `contracting`, `batch`, `lhs_free` or `rhs_free` axes.
  Successful contracting-axis padding appears in `contracting_pad`. For `X[M,K] @ W[N,K].T` the ordered
  `(contracting, lhs_free, rhs_free)` dimensions are `(K,M,N)` for forward, `(N,M,K)` for dX and `(M,N,K)` for dW.

#### Measured Lowering and Hardware Qualification

The following capability checks used eight GPUs per host, the matching CUDA 13 JAX plugin, `ml-dtypes==0.7.0` and
`nvidia-cublas==13.11.0.59`. Each flag indicates whether the corresponding native lowering was detected for a
representative product. The [GPU tests](../../tests/test_compute_gpu.py) separately exercise numerical agreement,
batching, memory and sharding.

| Device            | JAX    | FP8 | MXFP8 | NVFP4 | MXFP4 |
| ----------------- | ------ | --- | ----- | ----- | ----- |
| H100 80 GB, SM 90 | 0.11.2 | Yes | No    | No    | No    |
| B200, SM 100      | 0.12.1 | Yes | Yes   | Yes   | Yes   |

Use a patched cuBLAS release.
[NVIDIA's release notes](https://docs.nvidia.com/cuda/archive/13.4.3/cublas-patch-release-notes/index.html) document the
13.2.2 fix for incorrect results when cuBLASLt algorithm 66 overlapped another kernel using Tensor Memory on SM 10.x and
11.x (5807900 and 5943783). A hardware capability flag does not test vendor-library correctness.

Earlier hardware checks on Ada, Hopper and Blackwell established these regression targets.

- **FP8.** Ada RTX 4080 and Hopper supported native FP8 only. On the tested `fp8_rowwise` products, the outer-axis
  epilogue preserved one `__cublas$lt$matmul$f8` call per pass. Relative error against emulation was within `7.4e-4` on
  RTX 4080 and H100 and `1e-7` on B200. Small products can use Triton. The capability probe disables Triton GEMMs to
  isolate cuBLASLt. Before JAX 0.12.1, some single-row products lost FP8 rounding on the other operand, with about 3%
  error. A conditional optimization barrier protects one-row and symbolic free dimensions without the measured 6–10% RTX
  4080 penalty of a barrier on larger products.
- **Blackwell.** Earlier B200 tests with JAX 0.11.2 reported native MXFP8 and NVFP4, but no native MXFP4. At JAX 0.12.1,
  the tests require `__cudnn$blockScaledDot` for supported 128×128 forward products, with relative error at most `1e-3`.
  For the coalesced ViT-B MXFP8 projection and both gradients, the tests require three such calls and compiler temporary
  bytes no greater than 1.5 times the flattened control. Check symbolic export and explicit sharding independently.
- **Alignment.** On the tested CUDA paths, XLA padded FP8 products to multiples of 16 for cuBLASLt and the free axes of
  block-scaled products to multiples of 128 for cuDNN. Quantizers still need complete tiles before lowering. Inspect the
  compiled program for each deployment shape.
- **Scratch and sharding.** Earlier RTX 4080 and H100 experiments isolated stochastic rounding and RHT costs using NVFP4
  with software products. Compiler temporary storage for 16 layers stayed within 1.05× the single-layer figure (49.23 to
  51.65 MB on RTX 4080). The older `jax.random.bits` path reached 12.18×. Four-device checks cover automatic and
  explicit placement and manually summed tensor-parallel products.

The historical ViT-B comparison measured the forward pass and both gradients of one linear layer (`B = 8`, `T = 197`,
`768 -> 3072`, `bfloat16`) inside `jax.vmap(model)`, with contracting axes padded as in section 4. It reports the
fastest run in milliseconds on `jax==0.12.1`. The MXFP8 runs used E5M2 incoming gradients, now available as
`mxfp8_hybrid`. The per-token rows measured independent calls before batch coalescing. In the per-image rows, Meristax
calls `ComputeLinear._call_batched` with all tokens from one image. Its `_is_batched_dispatch` flag selects this path in
`meristax.core.layers._apply`.

| Policy            | Calls to `compute.linear`                 |    `RTX 4080` |     `H100` | `B200` | Temporary memory (`B200`) |
| :---------------- | :---------------------------------------- | ------------: | ---------: | -----: | ------------------------: |
| none (`bfloat16`) | one matrix `(B * T, K)`                   |          0.29 |       0.13 |   0.10 |                    41 MiB |
| `fp8_rowwise`     | one per token, `jax.vmap(layer)`          | out of memory |       11.2 |    7.5 |                  14.0 GiB |
| `fp8_rowwise`     | one per image, `(T, K)` (`_call_batched`) |          0.40 |       0.27 |   0.19 |                   115 MiB |
| `fp8_rowwise`     | one matrix `(B * T, K)`                   |          0.24 |       0.24 |   0.18 |                    51 MiB |
| `mxfp8_hybrid`    | one per token, `jax.vmap(layer)`          |    not native | not native |    9.2 |                  14.1 GiB |
| `mxfp8_hybrid`    | one per image, `(T, K)` (`_call_batched`) |    not native | not native |   0.22 |                   111 MiB |
| `mxfp8_hybrid`    | one matrix `(B * T, K)`                   |    not native | not native |   0.19 |                    52 MiB |

Independent per-token `jax.vmap` turns `wgrad` into `B * T` outer products (14 GiB temporary memory in this experiment).
The `vmap_axes="coalesce"` batcher merges eligible products inside `jax.vmap(model)` as described in section 6.

### 6. Autodiff, `jax.vmap` Batch Coalescing, Frozen `QArray`s, and Multi-GPU Sharding

```text
dot_general(lhs, rhs, ..., vmap_axes="coalesce", key, out_sharding)
   |
   +--> Validate inputs, stop_gradient(QArray/key), wrap in auto_axes if AxisType.Explicit
   |
   +--> Unified @jax.custom_jvp (.defjvp(..., symbolic_zeros=True)) + 3 quarantined primitives (_prim.py):
          - fprop / dgrad / wgrad skip unperturbed adjoint passes via SymbolicZero (zero e8m0/int4 cotangents)
          - vmap_axes="coalesce" merges mapped-lhs / unmapped-rhs / unmapped-key into ONE hardware GEMM
            with per-example (B, 1, 1) outer scales and zero (B, N, K) FP32 wgrad buffer (grad(vmap(checkpoint(f))))
          - vmap(grad(f)) preserves separate per-example (B, N, K) gradients; mapped key under "coalesce" fails closed
          - Fail-closed unsupported AD: jax.jvp / jacfwd -> TypeError; grad(grad(...)) -> NotImplementedError
```

Primitive wiring, `fancy_primitive_batchers`, `ad.primitive_transposes`, activation residual selection, and whole-byte
sub-byte residual widening for CUDA `lax.scan` are documented in
[src/lignax/compute/EGM.md](../../src/lignax/compute/EGM.md#unified-jaxcustom_jvp-_primpy-vmap-coalescing--frozen-qarrays).
Public behavioral contracts:

- **Reverse-mode AD & residual memory policy:** Supports `grad`, `value_and_grad`, and `vjp` across `jax.checkpoint` and
  `lax.scan`; forward-mode `jvp`/`jacfwd` raises `TypeError` and second-order `grad(grad(...))` raises
  `NotImplementedError` uniformly across all backends. Frozen `QArray`s are saved compactly (never dequantized to BF16),
  and backward replay references the original floating weight instead of retaining a second encoded weight. Direct reuse
  of a saved activation requires a matching deterministic, transpose-invariant grid. Coalesced outer scales prevent
  direct reuse. When `backward_from_forward=True`, a compatible activation cache instead holds codes and scales for
  decoding, with one outer scale per lane where appropriate. Padded activations replay the forward cast per lane. The
  backward pass reconstructs the weight cast from the original parameter reference to avoid retaining a separate weight
  buffer. Remove replay padding before transposition and apply rotation padding in the new coordinates.
- **`jax.vmap` batch coalescing (`vmap_axes="coalesce" | "independent"`):** Honored identically across `"native"` and
  `"emulated"`. Coalescing triggers when `lhs` is mapped, `rhs` is unmapped, and `key` is unmapped (mapped `key` under
  `"coalesce"` raises `ValueError`; mapping both operands or passing `"independent"` executes independent batched
  GEMMs). Per-example outer scales (`Tensor()` or NVFP4 `global_scale`) preserve lane-independent quantization
  regardless of batch size `B`. Coalesced blocked activations pad each lane to its free-axis tile size before flattening
  and slice off extra rows afterward. If a mapped frozen activation uses a tensor-wide scale and the incoming gradient
  is quantized, compute the weight gradients independently to preserve their separate scales. This exception can
  materialize a per-lane weight-gradient buffer. Composes with nested `vmap`, `jax.checkpoint`, `spmd_axis_name`, and
  symbolic `"B"` export.
- **Frozen `QArray` rules & zero `export_ops` leakage:**
  - Unpacked `QArray` operands (`packed=False`) supply their own `q_array.encoding` directly in `fprop` (or dequantize
    directly via `numerics.dequantize` when their pass/slot is `HIGH_PRECISION`, on `backend="emulated"`, or when
    asymmetric / non-`FloatFormat`), never calling `QArray.dequantize()` so `export_ops.lowering_context` never leaks.
    `QArray(packed=True)` and `FakeQuantized` fail closed.
  - Resolve the backward precision of a frozen peer before forming the quantizer pair. An active online RHT consuming a
    frozen `QArray` raises `ComputeCompatibilityError` (callers wanting rotated frozen weights apply a fixed sign-free
    $H_d$ externally and run with `rht=None`).
  - Holding a `QArray` constant skips its own backward GEMM via `SymbolicZero`. For the floating peer's backward pass
    (`grad_lhs` when `rhs` is a `QArray`, symmetrically `grad_rhs` when `lhs` is a `QArray`): for native products,
    compatible `Tensor()` or square `Block2D` weights can transpose directly; non-invariant `QArray`s (`Block(-1, b)`,
    `Channel`) raise `ComputeCompatibilityError` under `qarray_bwd="error"` (unless that backward pass/slot is
    `HIGH_PRECISION`) or dequantize via `numerics.dequantize` into a high-precision backward GEMM under
    `qarray_bwd="dequantize_hp"`. This fallback bypasses the whole rotated product on both backends. Direct use of a
    frozen square-tiled weight in an active rotated product still fails. Use `.with_high_precision(grad_lhs=True)` to
    select high precision explicitly.
- **Two-domain PRNG splitting, `AxisType.Explicit`, & 4-role `ShardAxes`:**
  - Nine disjoint domain-tagged subkeys (`{fprop, grad_lhs, grad_rhs} × {lhs_sr, rhs_sr, rht}`) derive via `fold_in`;
    `key=None` fails closed only when an actively traced/executed pass requires randomness (so forward-only `nvfp4`
    inference succeeds with `key=None`).
  - Under **GSPMD** (`shard_axes=None`), `AxisType.Auto` runs across all presets (with block-scaled contracting/free
    sharded dimensions kept divisible by `block_size`: `local_dim % block_size == 0`), and `AxisType.Explicit` wraps
    execution (including `linear` bias and `einsum` post-transpose) in `jax.sharding.auto_axes`, inferring
    `out_sharding` when unambiguous and requiring explicit `out_sharding=` on sharded contracting axes (verified on
    `xla_fp8`, `emulated`, and Blackwell CUDA `scaled_matmul`; CPU host `scaled_matmul` inside `auto_axes` lacks an XLA
    CPU Shardy custom-call rule). Passing both `out_sharding` and `shard_axes` raises `ValueError`.
  - Under manual **`shard_map`**, canonical 4-role `ShardAxes(batch, lhs_free, rhs_free, contract)` (with
    `data_parallel`, `column_parallel`, and `row_parallel` constructors for `compute.linear`) folds SR subkeys over
    every mesh axis sharding that operand in that GEMM while folding `rht` **only** over `shard_axes.batch`—keeping RHT
    signs bit-identical across contracting shards with zero collectives. The quarantined compute primitives propagate
    JAX varying-manual-axis (`manual_axis_type` / `pcast(..., to="varying")`) metadata through their abstract evaluation
    and backward transpose rules so `shard_map(..., check_vma=True)` composes cleanly with `jax.value_and_grad`.
    `lignax.compute` injects zero hidden `lax.pmax` collectives inside `shard_map`: outer scales are applied in the
    local FP32 epilogue so an external `jax.lax.psum` sums the correctly rescaled partial products. Local grids can
    differ from the unsharded computation. Saturation can bias the sum.

## Alternatives Considered

### Alternative 1: Wrapping `jax.nn.scaled_dot_general` Directly Instead of `jax.nn.scaled_matmul`

- **Pros:** Shorter initial implementation because JAX handles 3D reshaping and default backward passes internally.
- **Cons:** As detailed in Problem Gap 1, `jax.nn.scaled_dot_general` hardcodes an internal 1D-block, RTN-only,
  RHT-free, static-`global_scale` quantization routine that cannot express NVIDIA's `arXiv:2509.25149` NVFP4 recipe,
  `FourOverSixQuantizer`, or `Quartet II` (`MS-EDEN`), nor match Lignax's emulated integer-ALU oracle bit-for-bit.
- **Reason for Rejection:** Technical incompatibility with core NVFP4, `FourOverSixQuantizer`, and `MS-EDEN`
  requirements. Owning `@jax.custom_jvp` + minimal primitives (`_prim.py`) around the lower-level `jax.nn.scaled_matmul`
  primitive preserves algorithmic control while targeting the same Blackwell cuDNN block-scaled Tensor Core kernels.

### Alternative 2: Bundling Deferred Design 01 Items (`grids()`, `absmean`, `"noise"`, `rms`, `Log2Format`) Into Design 03

- **Pros:** Closes remaining Design 01 items in a single release cycle.
- **Cons:** Neither `meristax` nor `auxinax` has an active consumer exercising latent-free `grids()` updates (which also
  make LSQ learned scales degenerate via $\text{round}(w/s) - w/s \equiv 0$, while `auxinax` already ships H100-verified
  `bf16+int8` split masters), `"noise"` rounding breaks Design 01's `fake_quant == quantize().dequantize()` invariant at
  `convert()` time, and `Log2Format` / signed-to-unsigned QNN re-encoding have no scheduled export consumer.
- **Reason for Rejection:** Scope discipline and contract stability: keep Design 03 scoped strictly to low-precision
  compute primitives and track deferred items under [Future Improvements](#future-improvements).

### Alternative 3: Add delayed FP8 history to the public API

A training loop could share its scale history with Lignax and consume observations of `amax(dY)`. The
[observer experiment](#delayed-fp8-observation-experiment) shows that collecting these values requires tracking site
identity, control flow, loss scaling and rejected updates. A scoped JAX reference also encountered conditional execution
limits. Keep these experiments separate from current-scaling recipes. A candidate for promotion needs a complete
optimizer step, at least 5% lower step time than current FP8, lower latency than BF16 and comparable quality. See
[Future Improvements](#future-improvements).

### Alternative 4: Shipping `fp8_blockwise` (DeepSeek-V3 `1x128 × 128x128`), `mxfp4_quartet`, and `fp8_rowwise_gw_hp` as Built-In Presets

- **Pros:** Provides built-in single-import presets for DeepSeek-V3, Quartet v1, and TorchAO `rowwise_with_gw_hp`
  recipes.
- **Cons:** DeepSeek-V3 `fp8_blockwise` has no fast native kernel in pure JAX, inviting engineers into software FP32
  dequantization; `mxfp4_quartet` (`arXiv:2505.14669`) is superseded on Blackwell NVFP4 by `nvfp4_quartet_ii`
  (`arXiv:2601.22813`); and `fp8_rowwise_gw_hp` invites combinatorial `*_gw_hp`/`*_dgrad_hp` preset proliferation.
- **Reason for Rejection:** Hardware alignment and preset hygiene: keep built-in presets targeting native hardware
  kernels, provide `Policy.with_high_precision(grad_rhs=True)` for high-precision `wgrad`, and verify DeepSeek-V3
  `1x128 × 128x128` composition as a tested `emulated` documentation recipe.

### Alternative 5: Embedding Three Backend Names (`emulated`, `xla_fp8`, `scaled_matmul`) on `Policy` or Adding Hidden `backend="auto"`

- **Pros:** Surfaces explicit `xla_fp8` vs. `scaled_matmul` strings directly at call sites, or avoids choosing a backend
  with `backend="auto"`.
- **Cons:** Storing `backend` on `Policy` couples hardware-agnostic mathematical recipes to the execution machine;
  separating `"xla_fp8"` and `"scaled_matmul"` creates invalid user pairs and blocks hybrid per-GEMM policies even
  though the two native primitives cover disjoint encodings; and `backend="auto"` violates
  [Design 01 Alternative 5](./01-core-spine.md#alternative-5-hidden-backendauto-fallback-dispatch) by masking silent
  emulation regressions.
- **Reason for Rejection:** Separation of concerns and fail-closed safety: keep execution
  `backend: Literal["native", "emulated"]` and `require_hardware: bool` separate from `Policy`, mapping `"native"`
  statically per GEMM with zero fallback to `"emulated"`.

### Alternative 6: Flipping Layer-1 `lignax.presets.{mxfp8, mxfp4}` Globally to E8M0 `"ceil"` or Placing `FourOverSix` in Core Spine `spec.py` / `numerics.py`

- **Pros:** One uniform default E8M0 rounding mode across every preset, or exposing `FourOverSix` inside `QSpec.range`.
- **Cons:** OCP MX 1.0 §6.3 gives the minimum conversion convention. MX 1.1 permits a one-bit exponent adjustment.
  Changing the storage default would reinterpret existing descriptors that omit this field. Placing `FourOverSix` in
  Tier-3/4 mutates six Core Spine and Design 02 modules for a single `Provisional` online-compute heuristic and forces
  duplicating native vs. emulated quantization.
- **Reason for Rejection:** Backward compatibility and minimal Core Spine footprint: keep
  `AbsMax(e8m0_rounding="floor")` as Layer-1 default while compute presets select `"ceil"`, and implement
  `FourOverSixQuantizer` on `OperandQuantizer` inside `lignax.compute`.

### Alternative 7: Including General Spatial `conv_general_dilated` and Distributed Data-Parallel Gradient Compression

- **Pros:** Covers spatial `3x3`/`7x7` convolutions and inter-rank gradient reduction compression inside one design.
- **Cons:** JAX/cuDNN exposes no block-scaled convolution primitive (pointwise convolutions require an explicit
  reformulation with `dot_general`), and XLA GPU FP8 convolution lowering is layout-fragile; distributed DP gradient
  compression belongs to step-level collective reducers in `auxinax`.
- **Reason for Rejection:** Missing hardware primitives and library boundary separation: defer both under
  [Future Improvements](#future-improvements).

### Alternative 8: Restricting `dot_general` Strictly to Float Operands or Implicitly Unpacking `QArray(packed=True)`

- **Pros:** Omitting `QArray` simplifies autodiff; implicitly unpacking `packed=True` avoids an explicit `unpack_tree`
  call.
- **Cons:** Omitting `QArray` blocks native Ada/Hopper/Blackwell Tensor Core inference on PTQ checkpoints; silently
  unpacking `packed=True` allocates hidden full-weight device buffers on every call and breaks QLoRA HBM budgets.
- **Reason for Rejection:** Memory safety and inference throughput: support unpacked frozen `QArray`s via unified
  `stop_gradient` isolation, skipped `wgrad`, direct `numerics.dequantize`, and explicit `qarray_bwd`, while failing
  closed on `QArray(packed=True)`.

### Alternative 9: Full-Length Butterfly FWHT and Flat `partition_axes` Tuple for RHT + Stochastic Rounding

- **Pros:** Arbitrary power-of-two rotation length via FWHT and a single `tuple[str, ...]` argument matching `resolve`.
- **Cons:** Butterfly loops compile into memory-bound elementwise stages instead of a single BF16/FP16 Tensor Core
  `(d, d)` matmul, and a flat `partition_axes` tuple under 2D `shard_map` cannot keep RHT sign vectors identical across
  `lhs`/`rhs` while keeping SR independent across asymmetrically sharded operands and rotated backward GEMMs.
- **Reason for Rejection:** Performance and distributed correctness: use local `(d, d)` Sylvester matmuls with folded
  `±1` signs and canonical 4-role `ShardAxes(batch, lhs_free, rhs_free, contract)`.

______________________________________________________________________

## Risks & Mitigations

- **Untrusted `Policy` JSON deserialization (`Policy.from_dict()` / `from_json()`):**
  - *Risk:* Python's `json.loads` accepts `NaN`/`Infinity` by default, and dynamic class loading for custom
    `OperandQuantizer`s would create an arbitrary code-execution surface.
  - *Mitigation:* `Policy.from_dict()` reconstructs only a static built-in allowlist with zero dynamic imports, enforces
    the version-specific exact key sets, shares strict JSON helpers rejecting `NaN`/`Infinity`, and fails closed with
    `TypeError` on custom `OperandQuantizer` serialization.
- **Silent XLA/cuDNN software fallback and `simplify-fp-conversions` cast elision:**
  - *Risk:* `jax.nn.scaled_matmul` silently software-emulates on CPU and pre-Blackwell GPUs when
    `require_hardware=False`, and XLA's `simplify-fp-conversions` can elide internal `f32 -> narrow -> f32` round-trips.
  - *Mitigation:* `require_hardware=True` fails closed via lazy per-lowering compiled HLO inspection (`capabilities()`
    inside `jax.ensure_compile_time_eval()`); `QuantizeContext.decode` and narrow-float scale widening unconditionally
    emit `optimization_barrier`, while hot GEMM operands remain unbarriered except one-row/symbolic `xla_fp8` products.
- **Sub-byte codes on CUDA:**
  - *Risk:* XLA cannot compile a CUDA `lax.scan` stacking sub-byte slices ending inside a byte (both pre-stacked scan
    inputs and odd-sized VJP residuals), and before `jaxlib 0.12.1` XLA mispacks `int2` fused with a reduction.
  - *Mitigation:* `_prim.py` widens sub-byte residuals to whole bytes before binding and narrows inside transpose;
    pre-stacked `lax.scan` `QArray` inputs must have byte-aligned per-slice element counts; block-scaled presets always
    fill whole bytes; and `tests/test_compute_gpu.py` qualifies CUDA `lax.scan` and sub-byte parity directly against
    CPU.
- **Scalability, XLA compile time, and HBM growth (`vmap`, FSDP, `Block2D`, multi-layer SR):**
  - *Risk:* Variable sequence lengths recompile per shape; caching `w_q` pins FSDP weights; `Block2D` scale expansion
    allocates a `1/16`-sized transient tensor; uncoalesced per-token `vmap` causes 14 GiB `wgrad` OOMs; and
    `jax.random.bits` across equal-shaped layers can trigger $O(L)$ horizontal-fusion HBM spikes. XLA can also retain
    full-sized intermediates shared between the forward and transposed weight casts.
  - *Mitigation:* Bucket variable sequence lengths; keep a reference to the original `W` in backward residuals; pair
    `meristax` batched `ComputeLinear` with default `vmap_axes="coalesce"`; use internal Tier-1 Threefry-2x32-12 + RHT
    sign folding (verified flat `1.00×–1.05×` across `L=16` layers on `RTX 4080` and `H100`); and surface padding
    statically via `explain_policy`. For a native backward RHS blocked along its free axis, `_transpose_bwd_peer` places
    a [compiler barrier](https://docs.jax.dev/en/latest/_autosummary/jax.lax.optimization_barrier.html) on the original
    floating operand before transposing. This bounds the lifetime of intermediates without storing a second weight.
    Frozen arrays and forward-cast replay have separate paths.
- **JAX semi-public primitive registration drift (`_prim.py`) & GSPMD `scaled_matmul` block divisibility:**
  - *Risk:* `fancy_primitive_batchers` and `ad.primitive_transposes` can shift across JAX releases; sharding a
    block-scaled contracting axis below `block_size` (`local_dim < block_size`) under GSPMD `AxisType.Auto` can corrupt
    `jax.nn.scaled_matmul` outputs.
  - *Mitigation:* All primitive registrations are quarantined in `src/lignax/compute/_prim.py` and qualified across
    `jax==0.11.2` and `0.12.1` (CPU + `B200`) with `vmap_axes="independent"` as an explicit runtime fallback; callers
    maintain `local_dim % block_size == 0` on sharded block-scaled dimensions (documented in
    [src/lignax/compute/EGM.md](../../src/lignax/compute/EGM.md)).
- **Numerical saturation, `float8_e8m0fnu` autodiff, and `Provisional` recipe evolution:**
  - *Risk:* `MsEdenQuantizer` saturates decode-only E4M3 micro-scales at `448.0` if $\gamma > 1.75$ on a peak block;
    NVFP4 E4M3 micro-scales can round down, especially on the subnormal grid; differentiating directly with respect to a
    `float8_e8m0fnu` `QArray` yields `NaN` scale cotangents; and `Provisional` recipes may refine defaults across `0.x`.
  - *Mitigation:* `MsEdenQuantizer` normalizes chunks and enforces matched `RHTConfig` pairing; callers partition frozen
    `QArray`s via `lignax.trainable_mask` / `lignax.partition` (while compute ops isolate `QArray` leaves via
    `stop_gradient` + `symbolic_zeros=True`); and adopters needing locked defaults select `Normative` presets or pin
    serialized `Policy` JSON.

______________________________________________________________________

## Open Questions

- Can delayed FP8 preserve accuracy under accumulation, rejection, distributed peak reduction and restore while
  retaining a useful step-time improvement? The [observer](#delayed-fp8-observation-experiment) remains experimental.
- Do the [FP4 operand choices](#fp4-backward-operand-experiment) improve time to a fixed quality target with identical
  layer exemptions and optimizer budgets?
- When testing explicit sharding, recheck CPU XLA's Shardy support for `scaled_matmul`. B200 CUDA tests passed for MXFP8
  and NVFP4 on JAX 0.11.2 and 0.12.1, and for MXFP4 on 0.12.1. The tested CPU backend lacked the custom-call rule.

______________________________________________________________________

## Non-Functional Requirements

- **Performance, HBM, and Compilation Scaling:**
  - `import lignax` and `import lignax.compute` execute zero JIT compilations, zero device allocations, and zero Design
    02 or `scipy` imports.
  - Native RTN quantization emits clamped native casts (`FloatFormat.encode`) with zero barriers on the encoded GEMM
    operands (except one-row/symbolic `xla_fp8` products) while unconditionally guarding native `FloatFormat` decode
    edges. Default `require_hardware=False` traces invoke zero hardware probes.
  - Preserve compact frozen weights in residuals and retain a reference to each trainable float weight for replay.
    Measure allocations separately, including activation caches and temporary layouts.
  - Multi-layer equal-shape ViT-dimensioned (`1576×768 -> 3072`) NVFP4 SR backward passes keep temporary HBM bounded
    (`temp_size_in_bytes(L=16) <= 2.0 * temp_size_in_bytes(L=1)` isolating RNG/RHT/epilogue HBM on `RTX 4080` and `H100`
    and `B200`). Test both shared inputs and the full gradient graph in `tests/test_compute_gpu.py`.
- **Numerical Fidelity and Determinism:**
  - Check deterministic codes and scales against independent grid oracles, including midpoint ties. With matched
    cotangents, GPU tests bound relative errors for each coalesced product at `2e-3` against emulation. Against an
    independent decoded FP8 product the tested FP32 accumulation error must stay within `2e-4`.
  - Distinguish E5M2 conversion overflow from an infinite source value. For a finite source and positive finite scale,
    even overflow of the FP32 scaled input saturates to signed 57344. A genuine infinity on a fixed E5M2 grid remains
    infinite. The dynamic MX block scale is invalid for any nonfinite observation. Test the reconstructed result as well
    as the codes. A finite code times its scale can overflow the output dtype.
  - Bitwise E8M0 `"ceil"` and `"floor"` scale extraction is immune to XLA CPU DAZ/FTZ subnormal flushing down to
    $2^{-149}$.
  - The Monte Carlo tests use 2,048 seeds to compare SR means and convergence against in-range controls. For Quartet II
    the expected products condition on decoded Four Over Six inputs computed independently in NumPy. The deterministic
    forward quantization error remains. Separate Gaussian and heavy-tailed controls compare MS-EDEN and elementwise
    NVFP4 SR mean square error. These finite experiments do not establish training convergence.
  - Single-device and four-device checks cover automatic and explicit sharding, contracting-shard sign identity and
    manual `shard_map`. Compare reductions at each test's documented tolerance. For example, the two-layer BF16
    matrix-parallel gradient comparison allows `rtol=2e-2, atol=5e-3`.
- **Serialization, Rollout, Compatibility, and Packaging (`v0.2.0` -> `v0.3.0`):**
  - All descriptors pass `spec.validate_aux_data_object`; built-in `Policy` graphs round-trip through fail-closed
    versioned JSON with canonical `.fingerprint()`, while custom `OperandQuantizer`s fail closed with `TypeError`.
  - Check byte identity against `tests/data/v0_1_wire_reference.json` for the descriptors covered by those fixtures.
    Restore compute policies from their explicit JSON. The new defaults and corrected midpoint arithmetic can change
    outputs even with a fixed key. Threefry-2x32-12 also changes stochastic bitstreams relative to `jax.random.bits`.
    Verify reproducibility on the intended mesh. Meristax and Auxinax 3.0.0 require `jax>=0.11.2`. The
    `lignax>=0.3.0,<0.4.0` dependency is required at runtime in Meristax and in the development group in Auxinax.
  - Wheel packaging (`pyproject.toml`) excludes all `EGM.md` files including `src/lignax/compute/EGM.md`.

______________________________________________________________________

## Additional Resources

- **Internal Specifications & Guides:**
  - [Design 01: Lignax Core Spine](./01-core-spine.md)
  - [Design 02: Calibration, PTQ Solvers, and Mixed-Precision Allocation](./02-calibration-and-ptq.md)
  - [Lignax Design Sitemap](./SITEMAP.md)
  - [Core Engineering Guide (`src/lignax/EGM.md`)](../../src/lignax/EGM.md)
  - [Compute Engineering Guide (`src/lignax/compute/EGM.md`)](../../src/lignax/compute/EGM.md)
  - Companion consumer specs in sibling repositories: `meristax` (`docs/designs/06-low-precision-compute.md`) and
    `auxinax` (`docs/designs/03-low-precision-storage-and-codecs.md`).
- **Literature & Reference Implementations:**
  - Perez et al.,
    [Training and inference of large language models using 8-bit floating point](https://arxiv.org/abs/2309.17224).
    Compare the scale granularity and the history used by each operand.
  - [Microsoft MX emulation](https://github.com/microsoft/microxcaling) provides a software comparison for shared
    exponents. Align exponent rounding and saturation first.
  - The [JAX manual parallelism guide](https://docs.jax.dev/en/latest/notebooks/shard_map.html) explains the distinction
    between local blocks and replicated outputs.
  - Micikevicius et al., [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433). See
    [Transformer Engine recipes](https://github.com/NVIDIA/TransformerEngine/blob/faea963501f2be61edac864d095ba15cb75d6b3e/transformer_engine/common/recipe/__init__.py)
    and
    [TorchAO's rowwise and high-precision weight-gradient recipes](https://github.com/pytorch/ao/blob/3e2683f61744f8de603b58414ce5ef837eb593d9/torchao/float8/config.py#L127-L160).
  - Rouhani et al., [Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537),
    [OCP MX 1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1.0-spec-final-pdf/) and
    [OCP MX 1.1](https://www.opencompute.org/wp-content/uploads/2026/10/OCP_MicroXcaling_Spec_v1.1.0.pdf). See
    [JAX scaled matrix multiplication](https://github.com/jax-ml/jax/blob/2fee902bd0f9fb59e281783b61b9c36d6f03e54f/jax/_src/cudnn/scaled_matmul_stablehlo.py#L814-L822).
  - NVIDIA et al., [Pretraining Large Language Models with NVFP4](https://arxiv.org/abs/2509.25149), and the
    [Transformer Engine FP4 primer](https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html).
  - Cook et al., [Four Over Six](https://arxiv.org/abs/2512.02010) and the
    [reference FP4 quantizer](https://github.com/mit-han-lab/fouroversix/blob/dadfad6901d473a734fe71e0b082e70ee993e23a/src/fouroversix/quantize/pytorch/fp4.py).
  - Castro et al., [Quartet](https://arxiv.org/abs/2505.14669) and the
    [reference implementation](https://github.com/IST-DASLab/Quartet).
  - Panferov et al., [Quartet II](https://arxiv.org/abs/2601.22813),
    [native training layer](https://github.com/IST-DASLab/Quartet-II/blob/5f2a47e8f464b17ef4b1cac78db8d14edd1f3f7d/kernels/python/quartet2/linear.py#L180-L230)
    and
    [simulated implementation](https://github.com/IST-DASLab/Quartet-II/blob/5f2a47e8f464b17ef4b1cac78db8d14edd1f3f7d/src/models/quantization/schemes/quartet_2.py#L263-L328).
  - DeepSeek-AI, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) and
    [reference block-scaled FP8 kernel](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/kernel.py).

______________________________________________________________________

## MXFP8 gradient formats

For new configurations, `mxfp8` uses E4M3 for every GEMM, matching
[Transformer Engine's MXFP8 default](https://github.com/NVIDIA/TransformerEngine/blob/faea963501f2be61edac864d095ba15cb75d6b3e/transformer_engine/common/recipe/__init__.py#L316-L351)
and
[JAX's default MXFP8 triplet](https://github.com/jax-ml/jax/blob/2fee902bd0f9fb59e281783b61b9c36d6f03e54f/jax/_src/cudnn/scaled_matmul_stablehlo.py#L814-L822).
`mxfp8_hybrid` preserves E5M2 incoming gradients for exceptional within-block range. The choice leaves the forward grid,
tensorwise FP8 policy and core storage presets unchanged. Earlier serialized MXFP8 descriptors still specify E5M2 on the
affected operands.

For finite, nonzero maxima, compute uses `ceil(log2(amax / qmax))` with exponent bounds. Storage retains the
exponent-difference floor convention. Section 6.3 of
[OCP MX 1.1](https://www.opencompute.org/wp-content/uploads/2026/10/OCP_MicroXcaling_Spec_v1.1.0.pdf) permits a zero- or
one-bit exponent adjustment and names the unsigned scale UE8M0. JAX calls it `float8_e8m0fnu`. The dynamic peak
calculation maps a NaN to infinity before reducing. Vectorized maxima can drop an isolated NaN. Any nonfinite
observation in a block produces the invalid scale code `0xff`, including an infinity as required by section 6.3. The
numerical comparison below covers finite blocks. Reject nonfinite model inputs and updates at the application boundary.

Run [`python benchmarks/fp8_gradients.py`](../../benchmarks/fp8_gradients.py) for paired emulated VJPs or add
`--backend native` on a supported Blackwell target. Eight NumPy seeds generate FP32 X and W at `(M,N,K)=(256,768,768)`.
The following are means of the relative Frobenius errors against FP32 products using identical cotangents, JAX 0.11.2,
RTX 4080, emulated. Native matrix products on B200 with JAX 0.12.1 agreed to all five displayed decimal places. The
final row multiplies every 32nd cotangent column by $2^{17}$ and divides the matching weight rows by the same factor.

| Cotangent                       | E4M3 dX | E4M3 dW | Hybrid dX | Hybrid dW |
| ------------------------------- | ------: | ------: | --------: | --------: |
| Gaussian                        | 0.03761 | 0.03752 |   0.05910 |   0.05910 |
| Student t, 3 degrees of freedom | 0.03740 | 0.03736 |   0.05861 |   0.05856 |
| Laplace                         | 0.03750 | 0.03748 |   0.05902 |   0.05899 |
| Gaussian times $2^{-80}$        | 0.03761 | 0.03752 |   0.05910 |   0.05910 |
| Compensated spikes              | 0.25976 | 0.03775 |   0.11569 |   0.05903 |

With compensated spikes, 23.94% of incoming dX derivatives round to zero under E4M3 versus 0.00146% under E5M2. The dW
product groups a different axis. Check both gradients on representative batches before choosing the hybrid. This
diagnostic measures estimation error, with no inference about optimization quality or hardware speed.

## Delayed FP8 observation experiment

[FP8 formats](https://arxiv.org/abs/2209.05433) and
[Transformer Engine's delayed recipe](https://github.com/NVIDIA/TransformerEngine/blob/faea963501f2be61edac864d095ba15cb75d6b3e/transformer_engine/common/recipe/__init__.py#L165-L242)
motivate this [benchmark](../../benchmarks/fp8_observation.py). The reference uses a per-tensor multiplier
`(limit / amax) / 2**margin`. Its defaults use hybrid FP8, zero margin, maximum over 1024 observations and amax
reduction across participants. The
[JAX scale update](https://github.com/NVIDIA/TransformerEngine/blob/faea963501f2be61edac864d095ba15cb75d6b3e/transformer_engine/jax/quantize/quantizer.py#L48-L66)
retains the previous multiplier for zero or nonfinite maxima. The
[JAX quantizer](https://github.com/NVIDIA/TransformerEngine/blob/faea963501f2be61edac864d095ba15cb75d6b3e/transformer_engine/jax/quantize/quantizer.py#L293-L429)
casts with the previous multiplier and updates its history for the next call. The benchmark stores a dequantization
step, rounds its reciprocal for the FP32 cast and treats nonfinite observations as errors. Expect differences at
rounding boundaries and extreme ranges. It has no public compute API.

- Use `site(i)` around a product, or `site(i, scanned=True)` with a consecutive slot per logical layer. Trace
  `value_and_grad` and read the actual canonical inputs of live forward and backward products. The first operand of
  either backward product is the incoming derivative, possibly transposed. Divide its maximum absolute value by the FP32
  loss scale exactly once. A missing product leaves its observation unseen, distinct from zero.
- Thread a matrix of per-site maxima through nested scans, branches, checkpointed regions and JIT. Merge repeated calls
  by maximum. Return seen masks and finite range failures alongside the ordinary loss and parameter gradients. Meristax
  binds paths to slots. Auxinax supplies previous-window maxima, commits history at the optimizer boundary and handles
  rejected windows.
- The Auxinax adapter `observation_transform` sets `shared_amax=True` for both current and delayed scaling. Calibration
  and the ViT comparison also pool mapped rows before casting. Each projection shares its X, W and dY scales across the
  microbatch. The lower-level `observed_value_and_grad` defaults to `shared_amax=False`. Without a history, that
  preserves ordinary coalesced `vmap` behavior with per-example X scales in the forward product and per-example dY
  scales in dX. The weight gradient already pools examples along its contraction.
- For delayed scaling compute `capacity = max(reference, float32.tiny * limit) * 2**margin`. Use E4M3FN for X and W
  (limit 448) and E5M2 for dY (limit 57344). Divide by the corresponding limit and multiply only the dY step by the loss
  scale in FP32, keeping it at least `float32.tiny`. Report range failures using unscaled maxima before clipping. The
  ViT gate uses margin 1 and 16 observations. The recovery experiment uses margin 3 and four accepted optimizer windows.
  Both choose extra headroom for the experiment.
- Match the selected backend in every product. Emulation decodes the operands to FP32 before multiplication. Native FP8
  requests FP32 accumulation of the codes and applies both scales to the result. A
  [batch control](../../tests/test_compute.py) runs both arms through the adapter and compares unit maxima against a
  half-unit history with margin 1. A second row at $2^{-40}$ underflows in both X and dY on the shared grid. The unit
  row, its gradient and the weight gradient are exact under emulation.
- A cold history requires a positive finite representative maximum for every operand. Seeding a zero with an arbitrary
  unit scale erased a subsequent $2^{-80}$ input and its weight gradient without a range failure. A real observed zero
  remains valid after calibration and differs from an unseen branch. A caller with a known positive history can provide
  it directly. Nonfinite observations remain visible even after reducing a large batch. Exclude these from finite range
  retries and reject the invalid update.
- A site denotes one history slot. Repeated calls at the same site merge maxima. A scanned site reserves consecutive
  slots for the product of its enclosing scan lengths, in logical layer order. Conflicting nested labels and overlapping
  independent declarations are errors. An optimizer's outer device loop carries the previous reference explicitly. In
  [the device-loop control](../../tests/test_compute.py), one doubled batch clips against the prior limit and the next
  uses the new maximum. Real zero batches remain seen. The control checks the observation mechanism. The full window
  rejection and retry policy belongs to Auxinax.
- The [compute suite](../../tests/test_compute.py) also checks explicit pullbacks, rematerialized nested scans, shared
  sites, branches, loss scaling and small derivatives. Independent batching can erase the primitive. Reject a tagged
  ordinary dot even inside a nested JIT where a second live invocation covers the same slot. Reject missing forward
  sites, unsupported control flow and cached or frozen operands. Replacing the product for delayed scaling also excludes
  manual collectives and `require_hardware=True`. The native ViT control checks the device separately. The interpreter
  depends on JAX's internal program representation. Keep it experimental pending independent checks of manual
  collectives, multi-device peak reduction, compilation cost and complete training steps.

A CPU and RTX 4080 check on JAX 0.11.2 and 0.12.1 compared the three products against an independent NumPy
implementation of the JAX scale rule above. Draw standard normal FP32 X, W and dY in order with `default_rng(42)`, using
shapes `(8, 16, 128)`, `(128, 128)` and `(8, 16, 128)`. Scale the last X and dY examples by $2^{-27}$ and $2^{-39}$,
respectively. Use their tensor maxima as the prior history. At margin zero, current and delayed outputs, dX and dW
agreed elementwise within each backend. Both native GPU arms lowered all three products to `__cublas$lt$matmul$f8`.

For margins 0, 1 and 3, clip and cast with `ml_dtypes` then decode to FP32 before multiplying in NumPy. Maximum relative
L2 errors were below `2.6e-7` under emulation and `5.7e-5` on native RTX 4080. Multiplying the same independently
encoded operands directly through FP8 cuBLASLt reproduced the latter gap. Native Lignax differed from that GPU reference
by less than `1.2e-7`. The GPU ran with `nvidia-cublas-cu12==12.9.3.13`. The
[GPU suite](../../tests/test_compute_gpu.py) checks a separate decoded-product tolerance. Do not infer bitwise agreement
with FP32 arithmetic from the choice of accumulator type.

### Scoped reference alternative

[`benchmarks/fp8_scoped_ref.py`](../../benchmarks/fp8_scoped_ref.py) allocates and freezes a
[JAX reference](https://docs.jax.dev/en/latest/array_refs.html) inside one differentiated computation. An effectful
primitive reduces mapped lanes by maximum before a single write. A sentinel of −1 carries presence. A custom VJP reads
the incoming dY and returns it unchanged. No statistic travels in the parameter cotangent. This tests observation only,
using the existing current-scale products.

The control uses four BF16 diagonal projections, each called twice with a shared site and differently scaled branches.
It checks all maxima, weight-only gradients and the loss against a closed-form pullback through nested scans, JIT,
rematerialization and both batching modes. With two virtual CPU devices partitioning the batch, JAX 0.11.2 compiled
coalesced and independent runs in 356 and 421 ms with 2,520 and 3,592 bytes of compiler scratch. JAX 0.12.1 took 353 and
381 ms with the same scratch sizes. These small cold compilations test feasibility only. Reproduce with
`XLA_FLAGS=--xla_force_host_platform_device_count=2 python benchmarks/fp8_scoped_ref.py`.

**Decision.** Reject this implementation for general training. Adding a dynamic `lax.cond` to skip one layer failed in
both batching modes. JAX 0.11.2 raised a key error on `AbstractRef`, and 0.12.1 rejected the state effect during
conditional partial evaluation. The recursive observation experiment above supports the branch, but still has the
independent batching limitation. Keep both out of library imports.

## FP4 backward operand experiment

Run `JAX_PLATFORMS=cpu python benchmarks/fp4_operands.py` from an environment with Lignax installed.
[The probe](../../benchmarks/fp4_operands.py) composes existing quantizers to study the operand choice described in
[What Matters for NVFP4 Training?](https://arxiv.org/html/2610.24343v1). Its controls are the
[NVIDIA recipe](https://arxiv.org/abs/2509.25149), [Quartet II](https://arxiv.org/abs/2601.22813)
([implementation](https://github.com/IST-DASLab/Quartet-II)) and [Four Over Six](https://arxiv.org/abs/2512.02010)
([implementation](https://github.com/mit-han-lab/fouroversix)). The hybrid is local to the benchmark.

For `Y = X @ W.T`, [Quartet II, section 4](https://arxiv.org/html/2601.22813v1) and the
[reference layer](https://github.com/IST-DASLab/Quartet-II/blob/5f2a47e8f464b17ef4b1cac78db8d14edd1f3f7d/kernels/python/quartet2/linear.py#L180-L230)
use decoded forward weights and activations for backward requantization. Both operands of each backward product use
MS-EDEN and share a 128-wide randomized Hadamard transform. We use current maxima, FP32 decoded peers, a fresh
role-specific key and headroom 256. The reference kernels have their own scale overrides, storage and random-bit
generation. The comparison tests the paper's operand flow without claiming bitwise CUDA equivalence.

The independent-cast control uses original floating peers, selectable via
`replace(presets.nvfp4_quartet_ii, backward_from_forward=False)`. The Mosaic variant keeps MS-EDEN on incoming gradients
and applies the forward Four Over Six **weight** rule to the transposed decoded peer of `dX = dY @ W`, and the
**activation** rule to the transposed decoded peer of `dW = dY.T @ X`. Setting only the forward weight rule to 16×16
tiles exposes a swapped pairing. This single-product experiment excludes layer exemptions and the rest of the Mosaic
training recipe.

The probe compares compiled VJPs against explicit products in the appropriate orientation. It constructs the Sylvester
signs from bit parity, derives separate keys for each product and rounding role, rotates both operands with the same
matrix, calls the component quantizers and multiplies decoded operands in FP32 before casting to BF16. This checks
composition and differentiation. The reference shares the Lignax random-bit primitive and quantizers. See
[component tests](../../tests/test_compute.py) for scale selection, rotation and estimator checks.

With JAX 0.11.2 on CPU, inputs `[2,64,64]`, weights `[128,64]` and incoming gradients `[2,64,128]` drawn from standard
normal distributions with seeds 0, 1 and 2, the relative L2 errors against BF16 for key 42 were

| Policy                               | Output | dX     | dW     |
| ------------------------------------ | ------ | ------ | ------ |
| NVFP4                                | 0.1442 | 0.1710 | 0.1683 |
| Independent backward casts           | 0.1227 | 0.1380 | 0.1393 |
| Quartet II                           | 0.1227 | 0.1631 | 0.1646 |
| Mosaic                               | 0.1227 | 0.1558 | 0.1572 |
| Quartet II with tiled forward weight | 0.1406 | 0.1761 | 0.1646 |
| Mosaic with tiled forward weight     | 0.1406 | 0.1847 | 0.1572 |

Within each pair the forward outputs were identical. Policy JSON round trips and rematerialization preserved the
results. Freezing the float weight retained the output and dX exactly and removed the weight-gradient product from the
differentiated trace. The emulated path rejected an unpadded width of 63. The same width also fails native alignment.

### Forward consistency and resource checks

For a BF16 test at `(M,N,K)=(1576,3072,768)`, draw X, W and dY in that order with
`np.random.default_rng(42).standard_normal(shape, dtype=np.float32)`, convert each array to BF16 and use
`jax.random.key(42)`. Compile one function returning Y and its pullback for both Quartet policies. In the B200 JAX
0.12.1 control the two traces each used three `__cudnn$blockScaledDot` calls. The independent cast fused two
weight-error reductions together. The decoded-peer path split those reductions across kernels. Different rounding of the
two sums changed the selected scale in four weight columns, each containing an exact tie. Reducing the factored error
difference restored identical forward outputs. Check both the forward values and individual weight blocks. The
[small independent tests](../../tests/test_compute.py) also cover tie-breaking between scales and signed FP4 grid
midpoints. The two conditions can occur independently.

The decoded peer stays in FP32 through rotation. A separate RTX 4080 experiment (JAX 0.12.1, software `scaled_matmul`)
moved the per-tensor multiplier after the Hadamard transform and rotated the FP4 code times its E4M3 scale in BF16. For
`M=4096` with the same N and K, whole-product scratch grew from 84.9 to 94.0 MB. The relative discrepancy of dX against
emulation grew from 0.00023 to 0.00925. A faster isolated rotation did not justify that tradeoff. This experiment
evaluates a local implementation choice, with no speed claim for native Blackwell FP4.

The [transpose consistency control](https://arxiv.org/abs/2607.24953) compares `Q(W)` with `Q(W.T).T` in the unrotated
basis. Relative mismatch was 0.1194 for one-dimensional Four Over Six scaling and zero for square tiles. For the hybrid
dW product with 16 features per operand, automatic padding from 16,704 to 16,768 rows agreed with explicit zeros. The
final rotated dY block had mean square 0.482 and 10.45% of codes at magnitude six, compared with 1.002 and 10.84% on the
full 16,768 rows. Relative dW errors were 0.1542 and 0.1537 respectively.

This single draw cannot establish estimator bias, convergence or speed. The frozen trace does not measure device
allocations. Before promoting Mosaic, compare it with Quartet II and standard NVFP4 on native hardware. Match the cost
of high-precision layer exemptions, train independent optimizer states to a quality target and test checkpoint restart.
Measure transpose copies, rotation time, overflow rate and throughput. Vary saved-input compression separately.

## Future Improvements

- **FP8 weight all-gather.** [FSDP2](https://pytorch.org/blog/training-using-float8-fsdp2/) and
  [TorchAO](https://github.com/pytorch/ao/blob/main/torchao/float8/fsdp_utils.py) use
  [FP8](https://arxiv.org/abs/2209.05433) for weight communication. Sharding alone does not select a collective dtype.
  Revisit if a trace shows exposed gather stalls. Compare explicit casts and gathers at the Meristax projection boundary
  with BF16 on two and four devices, holding global batch and gradient reduction precision fixed. Check replica
  agreement and partial scale groups. Inspect collective dtypes in partitioned HLO. Count scale synchronization and
  payload bytes and require higher step throughput.

- **Native integer products.** For an INT8 target, compare [integer inference](https://arxiv.org/abs/1712.05877) and
  [Qwix training](https://qwix.readthedocs.io/en/latest/qt.html) ([code](https://github.com/google/qwix)). Check signed
  extremes against INT64 and widen or reject unsafe accumulations. For weight-bandwidth-limited inference, test
  [MARLIN](https://arxiv.org/abs/2408.11743) ([FP16 × INT4 kernel](https://github.com/IST-DASLab/marlin)). Checkpoint
  packing alone gives no native dispatch guarantee. Require the intended kernel and compare physical bytes, bandwidth
  and synchronized p95 latency against BF16 and unpack-then-dot across batch sizes and contraction lengths.

- **Compressed saved inputs.** Revisit if retained inputs for dW dominate measured memory. Compare BF16 retention,
  existing code reuse and [recomputation](https://arxiv.org/abs/1604.06174)
  ([JAX checkpoint](https://docs.jax.dev/en/latest/gradient-checkpointing.html)) with
  [ActNN](https://arxiv.org/abs/2104.14129) ([code](https://github.com/ucbrise/actnn)),
  [GACT](https://arxiv.org/abs/2206.11357) ([code](https://github.com/LiuXiaoxuanPKU/GACT-ICML)) and the activation
  component of [COAT](https://arxiv.org/abs/2410.19313) ([code](https://github.com/NVlabs/COAT)). Hold forward outputs
  fixed. Check saved dtypes, reconstruction, batched VJPs and forward-mode rejection. Compare gradient variance, actual
  peak memory, backward throughput and time to target quality. Include frozen weights that need no dW.

- **Delayed FP8 qualification.** Meristax Design 06 records ViT timings and the limits of each comparison. The
  historical prototype changed the scale sharing across examples. `--gate fp8_amax` fixes scales to one.
  `--gate fp8_delayed` shares scales across examples in both FP8 arms and uses prior observations in the candidate. The
  timing arms share an AdamW trajectory. Check recovery and compare independent training trajectories to a quality
  target before considering a public interface.

- **Custom Pallas/FFI blockwise FP8 kernels:** If Hopper/Blackwell `1x128 × 128x128` FP32-scaled DeepSeek-V3 FP8
  training becomes a priority, add an optional hardware lowering path for `Block(-1, 128)` /
  `Block2D((-2, -1), (128, 128))` FP32 scales behind `backend="native"` without altering `Policy`.

- **Deferred cross-library items (tracked outside this spec):** Latent-free integer/FP8 grid updates (`grids()`),
  `absmean` BitNet b1.58 range estimator, `"noise"` rounding, `rms` range estimator, `Log2Format`, `QArray`
  signed/unsigned re-encoding, spatial `conv_general_dilated`, `OsciReset` oscillation suppression (`auxinax`),
  distributed data-parallel gradient compression codecs (`auxinax`), and autoregressive KV-cache quantization
  (`meristax`).
