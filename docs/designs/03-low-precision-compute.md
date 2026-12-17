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

1. **Engineers (`Normative` surface + hardware-native presets):** Call `compute.linear`, `compute.dot_general`, or
   strict 2-operand `compute.einsum` with a hardware-agnostic preset from `lignax.compute.presets` (`fp8_tensorwise`,
   `fp8_rowwise`, `mxfp8`, `nvfp4`) and an explicit backend (`backend="native"` or `backend="emulated"`). Native
   execution routes deterministically to XLA FP8 (`lax.dot_general` -> cuBLASLt) or Blackwell block-scaled GEMMs
   (`jax.nn.scaled_matmul` -> cuDNN) with zero silent fallback to emulation, automatic contracting-axis padding for
   non-divisible Vision Transformer (ViT) token counts, multi-GPU GSPMD/`shard_map` determinism, and structured
   compatibility diagnostics (`capabilities()`, `explain_policy()`, `ComputeCompatibilityError`).
1. **Researchers (composable 3-GEMM policies, `OperandQuantizer` + `QuantizeContext`, & `Provisional` recipes):**
   - Compose per-GEMM or per-operand precision rules (`Policy.with_high_precision(...)`, per-operand `HIGH_PRECISION`
     for emulated `W4A16`/`W8A16`, hybrid FP4/FP8 GEMMs, emulated DeepSeek-V3 `1x128 × 128x128` blockwise FP8) and
     contracting-axis Random Hadamard Transforms (`RHTConfig`).
   - Implement custom joint `(codes, decode_scale)` quantizers via `OperandQuantizer` and `QuantizeContext` (backing
     `Provisional` `nvfp4_four_over_six` and `nvfp4_quartet_ii` `MS-EDEN`, alongside `QSpecQuantizer`-backed
     `Provisional` `mxfp4`) while inheriting autodiff, two-domain PRNG splitting (isolating per-shard stochastic
     rounding from contracting-shared RHT signs), integer-ALU reference parity, and Blackwell execution without forking
     `lignax.compute`.

### Cross-Library Ownership and Glossary

Two sibling JAX libraries in external repositories consume `lignax`: `meristax` (Equinox model definitions,
batched-token dispatch, layer wrappers, checkpoints, and ONNX export) and `auxinax` (Optax-based optimizers,
quantization-aware routing, low-precision state codecs, and training step builders). Ownership follows the shared
contract: **`lignax` owns framework-free numerical matmul primitives, scaling arithmetic, and hardware capability
probes; `meristax` owns Equinox layer wrappers and model-level placement; `auxinax` owns parameter updates and optimizer
state**. For Design 03 + `meristax` Design `06`, `auxinax` (`3.0.0`) adds only zero-import structural
`_auxinax_layer_kind: Literal["linear", "conv", "conv_transpose"]` recognition in `auxinax.optim` alongside synchronized
`jax>=0.11.2` and `lignax>=0.3.0,<0.4.0` version pins—because `lignax.compute` operates on plain BF16/FP32 float
weights, it composes directly with `auxinax`'s `bf16+int8` split master weights, `CompandedCodec`, and
`RNGStreams.quantization`.

| Term / Symbol                                                                                   | Owner                                                                | Stability     | Definition and Role                                                                                                                                                                                                                                                                       |
| :---------------------------------------------------------------------------------------------- | :------------------------------------------------------------------- | :------------ | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Policy` / `GemmSpec` / `HIGH_PRECISION`                                                        | `lignax.compute`                                                     | `Normative`   | Hardware-agnostic, JSON-serializable frozen 3-GEMM recipe passing `spec.validate_aux_data_object` and specifying `(fprop, grad_lhs, grad_rhs)`, keyword-only `pad_contracting` / `qarray_bwd`, and read-only `.requires_key`.                                                             |
| `dot_general` / `linear` / `einsum`                                                             | `lignax.compute`                                                     | `Normative`   | Pure-JAX `@jax.custom_jvp` + batch-coalescing (`vmap_axes="coalesce" \| "independent"`) low-precision matrix multiplication primitives executing canonical `(B_flat, Free, Contracting)` GEMMs over `(Array, Array)` or unpacked frozen `QArray`s under `backend="native" \| "emulated"`. |
| `OperandQuantizer` / `QuantizeContext`                                                          | `lignax.compute`                                                     | `Normative`   | Extensible per-operand quantization protocol mapping canonical `(x_canon, key, ctx)` to an unpacked `QArray` via `QuantizeContext` (`is_native`, `quantize`, `decode`) with unconditional decode-only cast-elision protection.                                                            |
| `RHTConfig`                                                                                     | `lignax.compute`                                                     | `Normative`   | Local power-of-2 contracting-axis Sylvester Random Hadamard Transform (`block_size in {16, 32, 64, 128}`) applying random `±1` signs before orthogonal $H_d$ matmul identically to both operands of a GEMM.                                                                               |
| `ShardAxes`                                                                                     | `lignax.compute`                                                     | `Normative`   | Canonical 4-role manual `shard_map` axis descriptor (`batch`, `lhs_free`, `rhs_free`, `contract`) with `data_parallel`, `column_parallel`, and `row_parallel` convenience constructors for `compute.linear`.                                                                              |
| `capabilities` / `Capabilities` / `explain_policy` / `PolicyExplanation` / `GemmExplanation`    | `lignax.compute`                                                     | `Normative`   | Lazy, memoized hardware capability probe (pure host metadata plus per-lowering CUDA GEMM HLO probes via `jax.ensure_compile_time_eval`, never called on default `require_hardware=False` traces) and pure-Python static explainer over shapes, arrays, or unpacked `QArray`s.             |
| `ComputeCompatibilityError`                                                                     | `lignax.errors`                                                      | `Normative`   | Structured `(LignaxError, ValueError)` subclass carrying `backend`, `gemm`, and `reason` attributes for fail-closed recipe/hardware incompatibility reporting.                                                                                                                            |
| `presets.{fp8_tensorwise, fp8_rowwise, mxfp8, nvfp4}`                                           | `lignax.compute.presets`                                             | `Normative`   | Published FP8, MXFP8, and NVIDIA NVFP4 (`arXiv:2509.25149`) training recipes targeting hardware-native kernels (FP8 on Ada/Hopper/Blackwell; MXFP8 and NVFP4 on Blackwell).                                                                                                               |
| `presets.mxfp4`                                                                                 | `lignax.compute.presets`                                             | `Provisional` | Experimental OCP MXFP4 training recipe (`QSpecQuantizer` over `lignax.presets.mxfp4` with E8M0-ceil, `rht=None`); native on Blackwell from `jax>=0.12.1`.                                                                                                                                 |
| `presets.{nvfp4_four_over_six, nvfp4_quartet_ii}`                                               | `lignax.compute.presets`                                             | `Provisional` | Experimental Four-Over-Six (`arXiv:2512.02010`) and Quartet II `MS-EDEN` (`arXiv:2601.22813`) NVFP4 recipes built on `FourOverSixQuantizer`, `MsEdenQuantizer`, and `RHTConfig`.                                                                                                          |
| `AbsMax(e8m0_rounding=...)`                                                                     | `lignax.spec` / `numerics`                                           | `Normative`   | Shared Layer-1 Denormals-Are-Zero / Flush-To-Zero (DAZ/FTZ)-safe bitwise E8M0 `"floor"`/`"ceil"` rounding (storage defaults to OCP MX v1.0 `"floor"`, compute presets select `"ceil"`), paired with internal Tier-1 Threefry-2x32-12 stochastic bit generation.                           |
| `ComputeLinear`, `meristax.quantize` compute planning, `config.json["quantization"]["compute"]` | `meristax` Design `06` (`06-low-precision-compute.md`, sibling repo) | Consumer      | Flat standalone Equinox linear compute layer (`_is_batched_dispatch = True`, `_auxinax_layer_kind = "linear"`), selective high-precision layer placement, checkpoint persistence, and the standalone delayed-scaling GPU benchmark.                                                       |

## The Problem

After Design 01 (`v0.1.2`) and Design 02 (`v0.2.0`), Lignax supports fake-quantized QAT, PTQ, calibration, and packed
`QArray` storage, but every matrix multiplication still dequantizes weights and activations back to `bfloat16` or
`float32` before calling standard `lax.dot_general`. Four concrete technical, numerical, and hardware gaps block native
FP8 and block-scaled FP4/MXFP8 training and inference across `lignax` and `meristax`:

1. **JAX's high-level `jax.nn.scaled_dot_general` cannot express NVIDIA's NVFP4 recipe (`arXiv:2509.25149`) or 2025–2026
   research recipes:**
   - In JAX `0.11.1`–`0.12.1`, `jax.nn.scaled_dot_general` hardcodes an internal `quantize()` routine: it supports only
     1D contracting-axis blocks (no `16x16` 2D transposition-invariant NVFP4 weight blocks), deterministic
     round-to-nearest (RTN) only (no unbiased backward stochastic rounding (SR)), zero Random Hadamard Transform hooks,
     ceil-only E8M0 scaling, and static `global_scale` inside `nondiff_argnums` `BlockScaleConfig`.
   - Conversely, JAX's lower-level `jax.nn.scaled_matmul(lhs, rhs, lhs_scales, rhs_scales)` accepts already-quantized
     operands and scales, but requires strict 3D `(B, M, K) @ (B, N, K)` NT layout with 1D contracting scales, no
     `global_scale` argument, and hardware-specific alignment, while silently falling back to software dequantization on
     CPU and pre-Blackwell GPUs (`sm_89`/`sm_90`).
1. **Raw `QSpec` axis conventions, non-divisible ViT sequence lengths, and naive VJP handling break across the 3
   GEMMs:**
   - `dot_general(lhs, rhs, dimension_numbers)` is positionally symmetric (`W @ x`, `x @ W`, `Q @ K^T`), while
     negative-from-right `QSpec` granularities (`Block(-1, 32)`, `Channel((-1,))`) assume axis `-1`—which rotates onto
     non-contracting axes during `grad_lhs` (`dgrad`, $dY W$) and `grad_rhs` (`wgrad`, $dY^\top X$).
   - Standard Vision Transformers (`DINOv2`, `DINOv3`, `SigLIP`, `SAM3`) use prime or odd token counts (`197`, `201`,
     `257`, `577`), so `wgrad`'s contracting axis $M = B \cdot T$ routinely fails `16`/`32`/`128` block, Hadamard, and
     hardware alignment divisibility; meanwhile Equinox's default nested `jax.vmap` collapses linear calls to 1D vectors
     (`M = 1`), so `wgrad` becomes one outer product per token and loses its native FP8 or block-scaled GEMM.
   - Naively differentiating with respect to frozen `QArray`s raises a `TypeError` on integer codes (`int4`/`int8`) and
     silently returns `NaN` cotangents for `float8_e8m0fnu` scales (which have no zero codepoint), materializing a
     dequantized BF16 copy in VJP residuals wastes QLoRA HBM, and calling `QArray.dequantize()` inside compute ops leaks
     Design 01's `export_ops` `ContextVar`.
1. **Shared Layer-1 scaling math has gaps and numerical hazards for low-precision training:**
   - Design 01's E8M0 scale extraction implements only OCP MX v1.0 `"floor"` rounding, which clips top-octave values
     across chained forward/backward GEMMs; meanwhile `calibrate.py`'s `"floor"`-specific `1.0001` scale-to-amax
     inversion returns wrong scale codes under `"ceil"` rounding when `qmax` is a power of two (`int2`, `nf4`).
   - Adaptive Four-Over-Six NVFP4 scaling (`arXiv:2512.02010`) overflows `float8_e4m3fn` (`672 > 448`) on peak blocks
     under current NVFP4 `s_global = amax_g / (6 * 448)`, breaks SR unbiasedness if stochastic draws enter candidate-4
     vs. candidate-6 `argmin`, overflows/underflows float32 MSE if unnormalized, and would duplicate native vs. emulated
     quantization if forced into pure-ALU Layer-1 `numerics.py`.
   - Post-quantization micro-scale correction methods (`Quartet II` `MS-EDEN`, `arXiv:2601.22813`) consume a PRNG key
     and emit decode-only stochastically rounded E4M3 scales without re-encoding FP4 codes—which Design 01's stateless
     `CustomRangeEstimator` cannot represent.
1. **GPU hot-path traps cause silent correctness or performance regressions if left unguarded:**
   - Running Design 01's `uint32` integer-ALU emulation path on native RTN compute paths bypasses hardware
     `cvt.rn.satfinite` casts, whereas bare float casts are vulnerable to XLA's `simplify-fp-conversions` pass eliding
     `f32 -> fp8/fp4 -> f32` round-trips on affected JAX/XLA builds.
   - Repeated `jax.random.bits` draws across equal-shaped layers trigger XLA GPU `iota_2x32_shape` CSE and
     `HorizontalInputFusion` multi-GB temporary HBM spikes (`12×` growth across 16 layers), and calling
     `jax.random.bits` without `out_sharding` breaks `AxisType.Explicit` meshes.
   - Under 2D `shard_map` (e.g., `X: P("dp", "tp")`, `W: P(None, "tp")`), a single flat `partition_axes` tuple either
     correlates SR noise across shards, diverges replicas across rotated backward GEMMs, or gives `lhs` and `rhs`
     mismatched RHT sign vectors
     ($D_{\text{lhs}} \neq D_{\text{rhs}} \implies H_{\text{lhs}} H_{\text{rhs}}^\top \neq I$).

## Goals

- **Strict dependency firewall and Tier-11 lazy isolation:** Keep `import lignax` strictly on `jax>=0.11.2` and
  `ml-dtypes>=0.5.0`, expose `lignax.compute` as a PEP 562 lazy subpackage at Tier 11 (bidirectionally disjoint from
  Design 02 and `scipy`) with an AST-enforced 7-sub-tier (`0..6`) internal DAG.
- **Canonical-coordinate 3-GEMM engine with `jax.vmap` batch coalescing for float training and frozen `QArray`s:**
  Provide `compute.linear`, `compute.dot_general`, and strict 2-operand `compute.einsum` over canonical
  `(B_flat, Free, Contracting)` GEMMs with hardware-agnostic `Policy` descriptors, runtime
  `vmap_axes: Literal["coalesce", "independent"] = "coalesce"` honored identically across `"native"` and `"emulated"`,
  single-GEMM `grad(vmap(checkpoint(f)))` batch coalescing with zero `(B, N, K)` FP32 `wgrad` buffers, exact per-example
  `vmap(grad(f))` gradients, skipped unperturbed backward GEMMs via `SymbolicZero` tangents, FSDP-safe 0-extra-byte
  weight residuals, compact frozen `QArray` residuals, and direct `numerics.dequantize` isolation.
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
- **Reference-verified presets and multi-tier hardware qualification:** Ship 4 `Normative` presets (`fp8_tensorwise`,
  `fp8_rowwise`, `mxfp8`, `nvfp4`) and 3 `Provisional` presets (`mxfp4`, `nvfp4_four_over_six`, `nvfp4_quartet_ii`),
  qualified across CPU CI (`>= 90%` branch coverage on `jax==0.11.2` and `0.12.1`), Ada `RTX 4080` (`sm_89`), Hopper
  `8×H100 SXM` (`sm_90` multi-GPU NVLink + multi-layer SR HBM), and Blackwell `B200` (`sm_100` `jax==0.11.2` and
  `0.12.1`).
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
  carriers in initial Design 03 (gated on the standalone `meristax` + `auxinax` ViT GPU benchmark demonstrating `>= 5%`
  end-to-end step-time speedup at equal accuracy; tracked under [Future Improvements](#future-improvements)).
- Shipping hardware-unaccelerated `fp8_blockwise` (DeepSeek-V3 `1x128 × 128x128` FP32 scales) or `mxfp4_quartet`
  (`arXiv:2505.14669`, superseded on Blackwell NVFP4 by `nvfp4_quartet_ii`) as built-in presets in
  `lignax.compute.presets` (both compose externally from the public `Policy` / `OperandQuantizer` / `RHTConfig` seams).
- Bundling deferred Design 01 items (`grids()` / latent-free FP8/INT8 training, `absmean` BitNet b1.58, `"noise"`
  rounding, `rms` range estimator, `Log2Format`, `QArray` signed/unsigned re-encoding), general spatial
  `conv_general_dilated` (`1x1` convolutions already lower via `linear`/`dot_general`), or distributed data-parallel
  gradient-compression codecs into Design 03.
- Supporting forward-mode AD (`jax.jvp` / `jacfwd`), second-order differentiation (`grad(grad(...))`), multi-operand
  `einsum` contraction-path optimization (`opt_einsum`), unary/trace/diagonal/single-operand-sum `einsum` expressions,
  or custom Pallas/Triton CUDA kernels.

## Critical User Journeys (CUJs)

### CUJ 1: Engineer Runs Native FP8, MXFP8, or NVFP4 Training on a ViT Across Multi-GPU Shards

- **Given:** A Vision Transformer with prime token count (`T = 197`, `B = 8`, `M = 1576`) in `bfloat16` running under
  automatic GSPMD (`AxisType.Auto` or `AxisType.Explicit` with `out_sharding=` on sharded contracting axes) or manual 2D
  `shard_map` (`("dp", "tp")`), paired with `auxinax` (`RNGStreams.quantization` + optional `bf16+int8` split master
  weights) on Ada (`RTX 4080`, `sm_89`) / Hopper (`H100`, `sm_90`) for `fp8_tensorwise` / `fp8_rowwise`, or Blackwell
  (`B200`, `sm_100+`) for `mxfp8` / `nvfp4`.
- **When:** Each linear layer invokes
  `lignax.compute.linear(x, weight, bias, policy=preset, backend="native", vmap_axes="coalesce", key=layer_key, shard_axes=..., out_sharding=...)`
  inside `@jax.jit` + `jax.value_and_grad` (optionally over `jax.vmap(model)`) on a fresh process with no manual
  `capabilities()` warm-up.
- **Then:**
  - All three GEMMs (`fprop`, `grad_lhs` / `dgrad`, `grad_rhs` / `wgrad`) canonicalize to `(B_flat, Free, Contracting)`,
    coalescing unmapped-`rhs` `jax.vmap` batches (`B = 8` images of `T = 197` tokens) into one `(1, 1576, K)` GEMM with
    per-example `(B, 1, 1)` outer scales and zero `(B, N, K)` FP32 `wgrad` temporary buffer, and zero-padding `wgrad`'s
    non-divisible contracting axis `M = 1576` (`1584` for `xla_fp8`, `1600` for `scaled_matmul`), while free axes need
    no padding by the caller (Technical Plan §5).
  - Under `nvfp4`, `wgrad` applies BF16 Tensor Core `16x16` RHT with bit-identical sign vectors across contracting
    shards and applies Threefry-2x32-12 SR to `dY` in `dgrad`/`wgrad` (RTN on `X`/`W` per `arXiv:2509.25149`) with
    bounded per-layer temporary HBM; default `require_hardware=False` traces compile zero hardware probes, while
    `require_hardware=True` lazily probes only the active lowering via `jax.ensure_compile_time_eval()`.
  - Compiled HLO emits native FP8 (`cublasLt`) or Blackwell `scaled_matmul` custom calls on their target architectures
    with zero fallback to `"emulated"`, and backward residuals keep 0-extra-byte `W` references (FSDP-safe).
  - 1-device vs. 4-device GSPMD (`AxisType.Auto` and `AxisType.Explicit`) gradients match within `rtol=1e-3, atol=1e-3`;
    4-device manual `shard_map` matches 1-device on shard-exact deterministic recipes while preserving replica
    bit-identity, cross-rank RHT sign identity, and unbiased Monte Carlo expectation under shard-independent SR.

### CUJ 2: Researcher Implements and Verifies a 2025–2026 Low-Precision Training Recipe

- **Given:** A researcher testing `lignax.compute.presets.nvfp4_four_over_six`, `nvfp4_quartet_ii` (`MS-EDEN`),
  `fp8_rowwise.with_high_precision(grad_rhs=True)`, an emulated `W4A16` or DeepSeek-V3 `1x128 × 128x128` blockwise FP8
  `Policy`, or a custom `OperandQuantizer` dataclass using `QuantizeContext` on CPU or GPU.
- **When:** The researcher executes `compute.dot_general` / `compute.einsum` under `backend="emulated"` (as the
  integer-ALU reference oracle) and compares outputs and gradients against `backend="native"` on Blackwell (`B200`) and
  against paper reference equations.
- **Then:**
  - `FourOverSixQuantizer` reserves global-scale headroom (`amax_g / (6 * 256)`) with zero E4M3 peak-block overflow,
    normalizes per-block MSE against gradient overflow/underflow, and uses deterministic RTN probes via `ctx`.
  - `MsEdenQuantizer` (enforced by `GemmSpec` to pair with matching `RHTConfig(128)`) normalizes 128-element chunks
    before computing $\gamma$ (remaining unbiased down to `|dY| ~ 1e-5`) and stochastically rounds decode-only E4M3
    micro-scales with strictly lower quantization MSE than elementwise NVFP4 SR on Gaussian and heavy-tailed tensors.
  - DeepSeek-V3 `1x128 × 128x128` and `W4A16` execute on `backend="emulated"` and raise `ComputeCompatibilityError` on
    `backend="native"` (zero silent fallback); `"native"` matches `"emulated"` bit-for-bit on RHT-free deterministic
    quantized operands/scales and within `rtol=1e-3, atol=1e-3` on GEMM outputs.

### CUJ 3: Frozen `QArray` Native Inference and QLoRA Backpropagation Without Dequantized Weight Buffers

- **Given:** A model converted to unpacked frozen `QArray` weights (`packed=False`, via `lignax.convert(model)` or
  Design 02 `gptq`) using either transposition-invariant `lignax.presets.nvfp4_2d` / tensorwise FP8 `QSpec`s or 1D-block
  `lignax.presets.mxfp8` / `nvfp4`, wrapped with trainable LoRA adapters in `bfloat16`.
- **When:** Inference runs `compute.linear(x, q_weight, policy=..., backend="native")` (with `key=None`), and QLoRA
  training differentiates through `compute.linear` with respect to `x` (and LoRA adapters) using either native 2D
  `dgrad` or `qarray_bwd="dequantize_hp"` on 1D-block `QArray`s (including stacked layers under `jax.vmap`/`lax.scan`).
- **Then:**
  - `fprop` executes natively on `xla_fp8` or `scaled_matmul` directly from `q_weight` without re-quantizing weights,
    while `QArray(packed=True)` and `FakeQuantized` fail closed with actionable errors.
  - `wgrad` is skipped via `SymbolicZero` tangents with zero `float8_e8m0fnu`/`int4` cotangent errors, and backward
    residuals store the compact `QArray` rather than a dequantized BF16 copy.
  - `qarray_bwd="error"` rejects non-transposition-invariant 1D-block or per-channel `QArray` `dgrad` with exact
    remediation hints, while `qarray_bwd="dequantize_hp"` routes through `numerics.dequantize` (zero `export_ops`
    `ContextVar` leakage) to backpropagate high-precision gradients to upstream LoRA adapters.

### CUJ 4: Portable CPU CI to Production GPU Deployment With Explicit Hardware Enforcement

- **Given:** A team running unit tests, `jax.eval_shape`, and AOT `jax.export` (including symbolic batch/free dims `"B"`
  on deterministic RTN `fprop` with concrete contracting dims) on CPU CI while deploying the same serialized `Policy`
  JSON (`config.json["quantization"]["compute"]`) onto `RTX 4080`, `H100`, and `B200` training clusters.
- **When:** CI calls `compute.explain_policy(policy, ..., capabilities=target_caps)` and runs
  `backend="native", require_hardware=False` (or `backend="emulated"`), while GPU runs pass
  `backend="native", require_hardware=True`.
- **Then:**
  - `import lignax` and `import lignax.compute` trigger zero JIT compilations or GPU allocations; default
    `require_hardware=False` `jax.eval_shape` and cross-platform `jax.export` invoke zero hardware probes; and
    `require_hardware=True` probes lazily via `jax.ensure_compile_time_eval()`.
  - `Policy` passes `validate_aux_data_object` and serializes deterministically (`to_dict()`/`from_dict()`,
    `to_json()`/`from_json()`) with zero hardware fields, while `explain_policy` reports exact per-GEMM lowerings and
    alignment requirements in pure Python.
  - `require_hardware=True` fails closed with `ComputeCompatibilityError` before training starts if an operator launches
    an `nvfp4` or `mxfp8` run on a CPU or pre-Blackwell GPU where XLA would silently software-emulate `scaled_matmul`.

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
        P5["Sub-tier 5: presets.py (4 Normative + 3 Provisional Policy presets)"]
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
     `lignax.presets.{mxfp8, mxfp4}` on OCP MX v1.0 `"floor"` (omitting `"e8m0_rounding"` from JSON when `"floor"` so
     `v0.1.x`/`v0.2.0` wire JSON stays byte-identical, and rejecting `"ceil"` on non-E8M0 encodings in
     `QSpec.__post_init__`).
   - E8M0 `"ceil"` extraction operates purely in `uint32` (immune to XLA CPU DAZ/FTZ subnormal flushing down to
     $2^{-149}$), threaded through `numerics.scales_from_range`, `StaticQuantizer.from_range`, and `calibrate.*`, while
     `calibrate.mse` evaluates E8M0 candidate scale codes directly so MSE calibration is exact under both `"floor"` and
     `"ceil"`.
   - `numerics` exposes an internal native RTN fast path used by `QSpecQuantizer` (clamped `FloatFormat.encode` +
     decode-only `optimization_barrier` on narrow-float scale widening), keeping public `numerics.quantize_raw` 100%
     integer-ALU by default with zero duplicated view/scale logic.
   - Layer 4.2 microscaling schema slots (`Block2D`, `float8_e8m0fnu`, `float8_e4m3fn`, two-level `Encoding.scales`) are
     promoted from `Provisional` to `Normative` in [01-core-spine.md](./01-core-spine.md).

### 3. Policy, Extensibility Protocols, and 7-Preset Specification

All policy descriptors are frozen `@dataclass(frozen=True)` plain-primitive objects passing
`spec.validate_aux_data_object` (zero `Enum`s, dicts, or closures), with fail-closed `to_dict()` / `from_dict()` /
`to_json()` / `from_json()` (`schema_version=1`, rejecting `NaN`/`Infinity`, exact key sets) and canonical
`.fingerprint()` (`sha256:...`). See
[src/lignax/compute/EGM.md](../../src/lignax/compute/EGM.md#policy-quantizer--quantizecontext-invariants) for internal
quantizer and barrier details.

- **`HIGH_PRECISION`:** Frozen singleton (`HighPrecisionPass()`, `.requires_key == False`) denoting an unquantized GEMM
  pass **or** an individual unquantized operand slot inside `GemmSpec(lhs, rhs)` (enabling emulated `W4A16`/`W8A16`
  while failing closed on `backend="native"` when only one operand is quantized).
- **`RHTConfig(block_size: int = 16)`:** Local power-of-2 Sylvester Hadamard transform
  (`block_size in {16, 32, 64, 128}`) along canonical contracting axis `-1` of both GEMM operands. One tile-scoped
  random `±1` sign vector of shape `(block_size,)` is drawn per GEMM from `k_rht` (matching `arXiv:2509.25149` and
  keeping contracting shards bit-identical without collectives) and applied before $H_d$ so constant channels scatter
  while preserving exact orthogonality $(A D H_d)(B D H_d)^\top = A B^\top$. On `backend="native"` with
  `bfloat16`/`float16` inputs, signs are folded directly into the small `(d, d)` unnormalized `±1` Sylvester matrix
  (`h_signed = H_d * signs[:, None]`) to run on BF16/FP16 Tensor Cores with FP32 accumulation and zero `(B, Free, K)`
  signed intermediate buffer, scaling by $1/\sqrt{d}$ in the FP32 epilogue; `"emulated"` and `float32` inputs use
  normalized float32 `Precision.HIGHEST`.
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
    with `global_scale = amax_g / (6 * 256)` headroom (preventing E4M3 peak-block overflow), scale-invariant normalized
    MSE selection between candidate scales `6` and `4` probed with deterministic RTN (even when `rounding="stochastic"`
    so SR noise never biases `argmin`), and single-pass RTN return.
  - **`MsEdenQuantizer(block_size: int = 16, rht_group_size: int = 128, global_scale_headroom: float = 256.0, eps: float = 1e-7)`
    (`Provisional`, `Quartet II`, `arXiv:2601.22813`):** 1D NVFP4 quantizer over RHT-rotated chunks (`GemmSpec` enforces
    paired `RHTConfig(rht_group_size)`), normalizing each chunk to compute a scale-invariant optimal correction factor
    $\gamma = \|u\|_2^2 / \langle u, v \rangle$ (unbiased down to `|dY| ~ 1e-5`) and stochastically rounding decode-only
    E4M3 micro-scales (leaving the lower subnormal tail unclamped for unbiasedness, saturating at `448.0`) without
    re-encoding FP4 codes.
- **`GemmSpec` and `Policy` (`Normative`):**
  - `GemmSpec(lhs, rhs, rht=None)` rejects `rht` with any `HIGH_PRECISION` slot, enforces `MsEdenQuantizer` + matching
    `RHTConfig` pairing, and exposes `.requires_key`.
  - `Policy(fprop, grad_lhs, grad_rhs, *, pad_contracting: bool = True, qarray_bwd: Literal["error", "dequantize_hp"] = "error")`
    exposes `.requires_key` and `.with_high_precision(*, fprop=False, grad_lhs=False, grad_rhs=False) -> Policy`.
  - `to_dict()` / `from_dict()` (`schema_version=1`) reconstruct a static built-in allowlist only (`high_precision`,
    `gemm`, `qspec`, `four_over_six`, `ms_eden`, `RHTConfig`); custom `OperandQuantizer`s fail closed with `TypeError`
    on serialization and `.fingerprint()`.

#### Built-in Presets (`lignax.compute.presets`, canonical `(Free, Contracting)` coordinates)

In `compute.dot_general(lhs, rhs, dimension_numbers)`, `fprop` binds `(lhs_fwd, rhs_fwd)`, `grad_lhs` (`dgrad`) binds
`(dY, rhs_fwd)`, and `grad_rhs` (`wgrad`) binds `(dY, lhs_fwd)`. In `compute.linear(x, w)`, this specializes to `fprop`
`(X, W)`, `grad_lhs` `(dY, W)`, and `grad_rhs` `(dY, X)`. `Channel((-1,))` reduces contracting axis `-1` to yield one
scale per outer row/column. Microscaling presets derive their `QSpec`s from
`lignax.presets.{mxfp8, mxfp4, nvfp4, nvfp4_2d}`.

| Preset (`lignax.compute.presets`)               | Tier          | `fprop` (`lhs_fwd`, `rhs_fwd`, `rht`)                                                                        | `grad_lhs` / `dgrad` (`dY`, `rhs_fwd`, `rht`)                                                                   | `grad_rhs` / `wgrad` (`dY`, `lhs_fwd`, `rht`)                                                              | Native Lowering                            |
| :---------------------------------------------- | :------------ | :----------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------- | :----------------------------------------- |
| `fp8_tensorwise` (`arXiv:2209.05433`)           | `Normative`   | `fp8_e4m3fn` `Tensor()` RTN, `fp8_e4m3fn` `Tensor()` RTN, `None`                                             | `fp8_e5m2` `Tensor()` RTN, `fp8_e4m3fn` `Tensor()` RTN, `None`                                                  | `fp8_e5m2` `Tensor()` RTN, `fp8_e4m3fn` `Tensor()` RTN, `None`                                             | `xla_fp8` (Ada/Hopper/Blackwell)           |
| `fp8_rowwise` (TorchAO)                         | `Normative`   | `fp8_e4m3fn` `Channel((-1,))` RTN, `fp8_e4m3fn` `Channel((-1,))` RTN, `None`                                 | `fp8_e4m3fn` `Channel((-1,))` RTN, `fp8_e4m3fn` `Channel((-1,))` RTN, `None`                                    | `fp8_e4m3fn` `Channel((-1,))` RTN, `fp8_e4m3fn` `Channel((-1,))` RTN, `None`                               | `xla_fp8` (outer-axis FP32 epilogue)       |
| `mxfp8` (OCP MX / Transformer Engine / TorchAO) | `Normative`   | `fp8_e4m3fn` `Block(-1, 32)` E8M0-ceil RTN, `fp8_e4m3fn` `Block(-1, 32)` E8M0-ceil RTN, `None`               | `fp8_e5m2` `Block(-1, 32)` E8M0-ceil RTN, `fp8_e4m3fn` `Block(-1, 32)` E8M0-ceil RTN, `None`                    | `fp8_e5m2` `Block(-1, 32)` E8M0-ceil RTN, `fp8_e4m3fn` `Block(-1, 32)` E8M0-ceil RTN, `None`               | `scaled_matmul` (Blackwell)                |
| `nvfp4` (NVIDIA `arXiv:2509.25149`)             | `Normative`   | `fp4_e2m1fn` `Block(-1, 16)` E4M3+FP32 RTN, `fp4_e2m1fn` `Block2D((-2, -1), (16, 16))` E4M3+FP32 RTN, `None` | `fp4_e2m1fn` `Block(-1, 16)` E4M3+FP32 **SR**, `fp4_e2m1fn` `Block2D((-2, -1), (16, 16))` E4M3+FP32 RTN, `None` | `fp4_e2m1fn` `Block(-1, 16)` E4M3+FP32 **SR**, `fp4_e2m1fn` `Block(-1, 16)` E4M3+FP32 RTN, `RHTConfig(16)` | `scaled_matmul` (Blackwell)                |
| `mxfp4` (OCP MXFP4)                             | `Provisional` | `fp4_e2m1fn` `Block(-1, 32)` E8M0-ceil RTN, `fp4_e2m1fn` `Block(-1, 32)` E8M0-ceil RTN, `None`               | `fp4_e2m1fn` `Block(-1, 32)` E8M0-ceil **SR**, `fp4_e2m1fn` `Block(-1, 32)` E8M0-ceil RTN, `None`               | `fp4_e2m1fn` `Block(-1, 32)` E8M0-ceil **SR**, `fp4_e2m1fn` `Block(-1, 32)` E8M0-ceil RTN, `None`          | `scaled_matmul` (Blackwell, `jax>=0.12.1`) |
| `nvfp4_four_over_six` (`arXiv:2512.02010`)      | `Provisional` | `FourOverSixQuantizer` `Block(-1, 16)` RTN, `FourOverSixQuantizer` `Block2D((-2, -1), (16, 16))` RTN, `None` | `FourOverSixQuantizer` `Block(-1, 16)` **SR**, `FourOverSixQuantizer` `Block2D((-2, -1), (16, 16))` RTN, `None` | `FourOverSixQuantizer` `Block(-1, 16)` **SR**, `FourOverSixQuantizer` `Block(-1, 16)` RTN, `RHTConfig(16)` | `scaled_matmul` (Blackwell)                |
| `nvfp4_quartet_ii` (`arXiv:2601.22813`)         | `Provisional` | `FourOverSixQuantizer` `Block(-1, 16)` RTN, `FourOverSixQuantizer` `Block(-1, 16)` RTN, `None`               | `MsEdenQuantizer(16, 128)`, `MsEdenQuantizer(16, 128)`, `RHTConfig(128)`                                        | `MsEdenQuantizer(16, 128)`, `MsEdenQuantizer(16, 128)`, `RHTConfig(128)`                                   | `scaled_matmul` (Blackwell)                |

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
     and raises ComputeCompatibilityError when False. Free axes are never padded here (Block2D free misalignment fails).
   |
   v
[3. Optional symmetric contracting-axis RHT (shared random +-1 signs -> Sylvester H_d)]
   |
   v
[4. Per-operand quantization (or zero-copy frozen QArray validation)]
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
  Pure-Python zero-allocation, zero-probe static analyzer accepting shapes, `Array`s, `ShapeDtypeStruct`s, or unpacked
  `QArray`s plus an optional `Capabilities` override for AOT cross-target validation. Returns frozen `PolicyExplanation`
  / `GemmExplanation` dataclasses with `.to_dict()` and human-readable `__str__`.

#### Measured Lowering and Hardware Qualification

Compiled HLO, numerical parity, memory footprints, and timings were qualified across Ada `RTX 4080` (`sm_89`), Hopper
`8×H100 SXM` (`sm_90`), and Blackwell `B200` (`sm_100`) on `jax==0.11.2` (`ml-dtypes==0.5.0`) and `jax==0.12.1`
(`ml-dtypes==0.7.0`, `jax[cuda13]` with cuBLAS `13.11`):

- **`fp8_rowwise` lowers natively.** The outer-axis epilogue preserves one `__cublas$lt$matmul$f8` GEMM per pass,
  matching `emulated` within `7.4e-4` relative norm on `RTX 4080` and `H100` (`1e-7` on `B200`).
- **Free axes need no alignment by the caller.** XLA pads `M`, `N`, and `K` to multiples of 16 for `cublasLt` and `M`/
  `N` to multiples of 128 for cuDNN block-scaled GEMMs, slicing outputs back transparently.
- **XLA's autotuner chooses Triton on small FP8 products.** On `H100` and `B200`, probes and HLO tests checking
  `__cublas$lt$matmul$f8` must compile with `xla_gpu_enable_triton_gemm=False`.
- **One-row FP8 cast-elision guard.** Before `jax 0.12.1`, `M = 1` or `N = 1` FP8 products drop FP8 rounding on the peer
  operand (`~3%` error); guarding only one-row or symbolic free dims with `optimization_barrier` restores exact rounding
  without paying the 6–10% `RTX 4080` barrier overhead on larger concrete GEMMs (`M > 1, N > 1`).
- **Blackwell `B200` qualification (`jax[cuda13]`):** Under `jax==0.12.1`, all four `capabilities()` flags return `True`
  and all five block-scaled presets (`mxfp8`, `nvfp4`, `nvfp4_four_over_six`, `nvfp4_quartet_ii`, `mxfp4`) emit
  `__cudnn$blockScaledDot` matching `emulated` within `1e-3`; ViT-B `grad(vmap(checkpoint(linear)))` emits exactly 3
  `__cudnn$blockScaledDot` calls with `vm_temp <= 1.5 * flat_temp`; symbolic `"B"` CUDA `jax.export` succeeds; and
  `AxisType.Explicit` `auto_axes` succeeds on CUDA `scaled_matmul` across `mxfp8`, `nvfp4`, and `mxfp4` (forward and
  `value_and_grad`). Under `jax==0.11.2`, `mxfp8` and `nvfp4` lower natively while `native_scaled_matmul_mxfp4` reports
  `False`. Using `jax[cuda13]` (cuBLAS `>= 13.2`) avoids cuBLAS `12.9`'s concurrent-kernel warning on Blackwell.
- **Hopper `8×H100 SXM` & Ada `RTX 4080` qualification:** `native_fp8=True`, block-scaled flags `False` (rejected
  fail-closed under `require_hardware=True`); multi-layer `L=16` ViT-dimensioned NVFP4 SR temporary HBM stays flat at
  `1.00×–1.05×` of `L=1` (`49.23 MB -> 51.65 MB` on `RTX 4080` with RHT sign folding vs. `12.18×` under
  `jax.random.bits`, and bounded on `H100`); and 4-GPU NVLink `AxisType.Auto`, `AxisType.Explicit` (row-parallel with
  `out_sharding`), and manual `shard_map` pass `value_and_grad` parity within tolerance.

Forward pass and both gradients of one ViT-B linear layer (`B = 8`, `T = 197`, `768 -> 3072`, `bfloat16`) inside
`jax.vmap(model)`, with contracting axes padded as in §4, on `jax==0.12.1` (fastest run in ms):

| Policy            | Calls to `compute.linear`                 |    `RTX 4080` |     `H100` | `B200` | Temporary memory (`B200`) |
| :---------------- | :---------------------------------------- | ------------: | ---------: | -----: | ------------------------: |
| none (`bfloat16`) | one matrix `(B * T, K)`                   |          0.29 |       0.13 |   0.10 |                    41 MiB |
| `fp8_rowwise`     | one per token, `jax.vmap(layer)`          | out of memory |       11.2 |    7.5 |                  14.0 GiB |
| `fp8_rowwise`     | one per image, `(T, K)` (`_call_batched`) |          0.40 |       0.27 |   0.19 |                   115 MiB |
| `fp8_rowwise`     | one matrix `(B * T, K)`                   |          0.24 |       0.24 |   0.18 |                    51 MiB |
| `mxfp8`           | one per token, `jax.vmap(layer)`          |    not native | not native |    9.2 |                  14.1 GiB |
| `mxfp8`           | one per image, `(T, K)` (`_call_batched`) |    not native | not native |   0.22 |                   111 MiB |
| `mxfp8`           | one matrix `(B * T, K)`                   |    not native | not native |   0.19 |                    52 MiB |

Per-token `jax.vmap` turns `wgrad` into `B * T` outer products (14 GiB temporary memory); `lignax.compute`'s
`vmap_axes="coalesce"` batchers close the per-image vs. flat-matrix gap directly inside `jax.vmap(model)` (Technical
Plan §6).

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
          - vmap(grad(f)) preserves exact per-example (B, N, K) gradients; mapped key under "coalesce" fails closed
          - Fail-closed unsupported AD: jax.jvp / jacfwd -> TypeError; grad(grad(...)) -> NotImplementedError
```

Primitive wiring, `fancy_primitive_batchers`, `ad.primitive_transposes`, static `cache_lhs_xq` gating, and whole-byte
sub-byte residual widening for CUDA `lax.scan` are documented in
[src/lignax/compute/EGM.md](../../src/lignax/compute/EGM.md#unified-jaxcustom_jvp-_primpy-vmap-coalescing--frozen-qarrays).
Public behavioral contracts:

- **Reverse-mode AD & residual memory policy:** Supports `grad`, `value_and_grad`, and `vjp` across `jax.checkpoint` and
  `lax.scan`; forward-mode `jvp`/`jacfwd` raises `TypeError` and second-order `grad(grad(...))` raises
  `NotImplementedError` uniformly across all backends. Frozen `QArray`s are saved compactly (never dequantized to BF16),
  and trainable float weights keep 0-extra-byte `W` references (FSDP-safe). Under `vmap_axes="independent"`,
  transposition-invariant deterministic `x_q` caching halves activation residual HBM on `fp8_tensorwise`; under
  `vmap_axes="coalesce"`, outer-scaled `x_q` caching is disabled statically so coalesced `wgrad` quantizes `(B * T, K)`
  once in a single GEMM.
- **`jax.vmap` batch coalescing (`vmap_axes="coalesce" | "independent"`):** Honored identically across `"native"` and
  `"emulated"`. Coalescing triggers when `lhs` is mapped, `rhs` is unmapped, and `key` is unmapped (mapped `key` under
  `"coalesce"` raises `ValueError`; mapping both operands or passing `"independent"` executes independent batched
  GEMMs). Per-example outer scales (`Tensor()` or NVFP4 `global_scale`) preserve lane-independent quantization
  regardless of batch size `B`, and non-divisible `Block2D` `T` pads per example before flattening and slices padded
  rows out afterward. Composes with nested `vmap`, `jax.checkpoint`, `spmd_axis_name`, and symbolic `"B"` export.
- **Frozen `QArray` rules & zero `export_ops` leakage:**
  - Unpacked `QArray` operands (`packed=False`) supply their own `q_array.encoding` directly in `fprop` (or dequantize
    directly via `numerics.dequantize` when their pass/slot is `HIGH_PRECISION`, on `backend="emulated"`, or when
    asymmetric / non-`FloatFormat`), never calling `QArray.dequantize()` so `export_ops.lowering_context` never leaks.
    `QArray(packed=True)` and `FakeQuantized` fail closed.
  - Online RHT on any pass consuming a frozen `QArray` raises `ComputeCompatibilityError` (callers wanting rotated
    frozen weights apply a fixed sign-free $H_d$ externally and run with `rht=None`).
  - Differentiating with respect to a frozen `QArray` skips its own backward GEMM via `SymbolicZero`. For the floating
    peer's backward pass (`grad_lhs` when `rhs` is a `QArray`, symmetrically `grad_rhs` when `lhs` is a `QArray`):
    transposition-invariant `QArray`s (`Tensor()` or square `Block2D`) transpose without dequantizing; non-invariant
    `QArray`s (`Block(-1, b)`, `Channel`) raise `ComputeCompatibilityError` under `qarray_bwd="error"` (unless that
    backward pass/slot is `HIGH_PRECISION`) or dequantize via `numerics.dequantize` into a high-precision backward GEMM
    under `qarray_bwd="dequantize_hp"`.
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
    local FP32 epilogue so an external `jax.lax.psum` remains algebraically valid and unbiased.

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

### Alternative 3: Pre-Building Delayed-Scaling `amax`-History Rules, `ExternalScales`, and Backward `amax(dY)` Carriers in Initial Design 03

- **Pros:** Avoids touching `lignax.compute` signatures if delayed FP8 scaling later proves faster than current scaling.
- **Cons:** Block-scaled and rowwise recipes (`mxfp8`, `nvfp4`, `fp8_rowwise`, `FourOverSixQuantizer`, `Quartet II`)
  rely exclusively on current scaling; only tensorwise FP8 considers delayed scaling. Exposing backward `amax(dY)` out
  of `@jax.custom_jvp` requires either side-effecting callbacks (breaking CUDA graphs and `auxinax` rollback) or a
  differentiable cotangent-carrier leaf for an unverified optimization.
- **Reason for Rejection:** Premature complexity for an unverified speedup: defer delayed-scaling hooks and update rules
  until `meristax` Design `06`'s standalone ViT GPU benchmark demonstrates `>= 5%` end-to-end step-time speedup at equal
  accuracy (tracked under [Future Improvements](#future-improvements)).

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
- **Cons:** OCP MX v1.0 §6.3 specifies `"floor"` for storage and PTQ/ONNX interchange, and flipping `AbsMax()` globally
  breaks `v0.1.x` wire JSON compatibility. Placing `FourOverSix` in Tier-3/4 mutates six Core Spine and Design 02
  modules for a single `Provisional` online-compute heuristic and forces duplicating native vs. emulated quantization.
- **Reason for Rejection:** Backward compatibility and minimal Core Spine footprint: keep
  `AbsMax(e8m0_rounding="floor")` as Layer-1 default while compute presets select `"ceil"`, and implement
  `FourOverSixQuantizer` on `OperandQuantizer` inside `lignax.compute`.

### Alternative 7: Including General Spatial `conv_general_dilated` and Distributed Data-Parallel Gradient Compression

- **Pros:** Covers spatial `3x3`/`7x7` convolutions and inter-rank gradient reduction compression inside one design.
- **Cons:** JAX/cuDNN exposes no block-scaled convolution primitive (`1x1` convolutions already lower via `linear`/
  `dot_general`), and XLA GPU FP8 convolution lowering is layout-fragile; distributed DP gradient compression belongs to
  step-level collective reducers in `auxinax`.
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
    `schema_version == 1` and exact key sets, shares strict JSON helpers rejecting `NaN`/`Infinity`, and fails closed
    with `TypeError` on custom `OperandQuantizer` serialization.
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
    `jax.random.bits` across equal-shaped layers triggers $O(L)$ horizontal-fusion HBM spikes.
  - *Mitigation:* Bucket variable sequence lengths; keep 0-extra-byte `W` references in backward residuals; pair
    `meristax` batched `ComputeLinear` with default `vmap_axes="coalesce"`; use internal Tier-1 Threefry-2x32-12 + RHT
    sign folding (verified flat `1.00×–1.05×` across `L=16` layers on `RTX 4080` and `H100`); and surface padding
    statically via `explain_policy`.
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
    NVFP4 RTN-rounded E4M3 micro-scales can round down by up to `6.25%`; differentiating directly with respect to a
    `float8_e8m0fnu` `QArray` yields `NaN` scale cotangents; and `Provisional` recipes may refine defaults across `0.x`.
  - *Mitigation:* `MsEdenQuantizer` normalizes chunks and enforces matched `RHTConfig` pairing; callers partition frozen
    `QArray`s via `lignax.trainable_mask` / `lignax.partition` (while compute ops isolate `QArray` leaves via
    `stop_gradient` + `symbolic_zeros=True`); and adopters needing locked defaults select `Normative` presets or pin
    serialized `Policy` JSON.

______________________________________________________________________

## Open Questions

None — all architectural, contract, and hardware questions have been resolved. In particular, `AxisType.Explicit`
(`auto_axes`) on Blackwell `B200` (`sm_100`) CUDA `jax.nn.scaled_matmul` was verified passing on both `jax==0.11.2` and
`0.12.1` across `mxfp8` and `nvfp4` (plus `mxfp4` on `0.12.1`, forward and `value_and_grad`), while CPU-host
`scaled_matmul` under `auto_axes` remains an upstream XLA CPU Shardy custom-call limitation.

______________________________________________________________________

## Non-Functional Requirements

- **Performance, HBM, and Compilation Scaling:**
  - `import lignax` and `import lignax.compute` execute zero JIT compilations, zero device allocations, and zero Design
    02 or `scipy` imports.
  - Native RTN quantization emits clamped native casts (`FloatFormat.encode`) with zero barriers on hot GEMM operands
    (except one-row/symbolic `xla_fp8` products) while unconditionally guarding native `FloatFormat` decode edges.
    Default `require_hardware=False` traces invoke zero hardware probes.
  - VJP residuals never hold dequantized BF16/FP32 weight copies alongside frozen `QArray`s and never allocate extra
    quantized weight buffers alongside live trainable float `params.w`.
  - Multi-layer equal-shape ViT-dimensioned (`1576×768 -> 3072`) NVFP4 SR backward passes keep temporary HBM bounded
    (`temp_size_in_bytes(L=16) <= 2.0 * temp_size_in_bytes(L=1)` isolating RNG/RHT/epilogue HBM on `RTX 4080` and
    `H100`).
- **Numerical Fidelity and Determinism:**
  - On RHT-free deterministic (`RTN`) recipes, `"native"` matches `"emulated"` bit-for-bit on quantized operands/scales
    and within `rtol=1e-3, atol=1e-3` on matmul outputs.
  - Bitwise E8M0 `"ceil"` and `"floor"` scale extraction is immune to XLA CPU DAZ/FTZ subnormal flushing down to
    $2^{-149}$.
  - Stochastic estimator unbiasedness & MSE bounds hold across magnitudes down to `1e-5`: $O(1/\sqrt{N})$ convergence
    for single-operand SR (`mxfp4`, in-range `nvfp4` / `FourOverSixQuantizer`) and 3-GEMM backward estimators (`mxfp4`,
    `nvfp4`, `nvfp4_four_over_six`, joint `(k_rht, k_sr)` `nvfp4_quartet_ii`), with `MsEdenQuantizer` achieving strictly
    lower quantization MSE than elementwise NVFP4 SR on Gaussian and heavy-tailed tensors.
  - 1-device vs. 4-device GSPMD (`AxisType.Auto` and `AxisType.Explicit`) and shard-exact manual `shard_map` match
    within `rtol=1e-3, atol=1e-3` (with bit-identical cross-rank RHT signs and shard-independent SR unbiasedness).
- **Serialization, Rollout, Compatibility, and Packaging (`v0.2.0` -> `v0.3.0`):**
  - All descriptors pass `spec.validate_aux_data_object`; built-in `Policy` graphs round-trip through fail-closed
    `schema_version=1` JSON with canonical `.fingerprint()`, while custom `OperandQuantizer`s fail closed with
    `TypeError`.
  - All `tests/data/v0_1_wire_reference.json` fixtures remain byte-identical; `v0.2.0` checkpoints remain forward- and
    backward-loadable in `v0.3.0`. Replacing `jax.random.bits` with internal Tier-1 Threefry-2x32-12 changes fixed-seed
    pseudorandom bitstreams of Design 01 stochastic rounding while preserving unbiasedness, determinism, and
    single-vs-multi-device bit-identity. `meristax` (`3.0.0`) and `auxinax` (`3.0.0`) align their pins to `jax>=0.11.2`
    and `lignax>=0.3.0,<0.4.0`.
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
  - Micikevicius et al., *FP8 Formats for Deep Learning* (`arXiv:2209.05433`).
  - Rouhani et al., *OCP Microscaling Formats (MX) Specification v1.0* (`arXiv:2310.10537`).
  - NVIDIA et al., *Pretraining Large Language Models with NVFP4* (`arXiv:2509.25149`).
  - Cook et al., *Four Over Six: More Accurate NVFP4 Quantization with Adaptive Block Scaling* (`arXiv:2512.02010`,
    `mit-han-lab/fouroversix`).
  - Castro et al., *Quartet: Native FP4 Training Can Be Optimal for Large Language Models* (`arXiv:2505.14669`,
    `IST-DASLab/Quartet`).
  - Panferov et al., *Quartet II: Accurate LLM Pre-Training in NVFP4 by Improved Unbiased Gradient Estimation*
    (`arXiv:2601.22813`, `IST-DASLab/Quartet-II`, `MS-EDEN`).
  - DeepSeek-AI, *DeepSeek-V3 Technical Report* (`arXiv:2412.19437`).
  - PyTorch `torchao.float8` (`Float8LinearConfig` rowwise / `rowwise_with_gw_hp` recipes) and JAX
    `jax.nn.scaled_matmul`.

______________________________________________________________________

## Future Improvements

- **Delayed-scaling FP8 hooks and `amax`-history update rule (promoted from benchmark gate):** Sibling repository
  `meristax` Design `06`'s standalone GPU benchmark (`--gate fp8_amax` and `--gate fp8_delayed`, 3-GEMM coalesced
  delayed scaling with forward+backward `amax` harvesting) passed on Blackwell `B200` (`-19.24%` vs. current FP8 and
  `1.070x` vs. BF16 on `vit_l14` `224px`; `-12.87%` / `1.069x` at `518px`) and high-resolution Hopper `H100` (`-11.29%`
  / `1.045x` on `vit_l14` `518px`, `B = 32`). Mutate this spec in a follow-up to add `ExternalScales`, an opt-in
  differentiable backward `amax(dY)` cotangent carrier (`emit_amax_p` / `harvest_amax`), and a pure `amax`-window update
  rule.
- **Custom Pallas/FFI blockwise FP8 kernels:** If Hopper/Blackwell `1x128 × 128x128` FP32-scaled DeepSeek-V3 FP8
  training becomes a priority, add an optional hardware lowering path for `Block(-1, 128)` /
  `Block2D((-2, -1), (128, 128))` FP32 scales behind `backend="native"` without altering `Policy`.
- **Deferred cross-library items (tracked outside this spec):** Latent-free integer/FP8 grid updates (`grids()`),
  `absmean` BitNet b1.58 range estimator, `"noise"` rounding, `rms` range estimator, `Log2Format`, `QArray`
  signed/unsigned re-encoding, spatial `conv_general_dilated`, `OsciReset` oscillation suppression (`auxinax`),
  distributed data-parallel gradient compression codecs (`auxinax`), and autoregressive KV-cache quantization
  (`meristax`).
