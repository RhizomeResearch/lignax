# Design 03: Low-Precision Compute

- **Author:** clementpoiret
- **Status:** Draft (`v0.3.0`)
- **Date:** 2026-12-17

______________________________________________________________________

## Overview

Design 03 (`docs/designs/03-low-precision-compute.md`, indexed in [SITEMAP.md](./SITEMAP.md)) extends
[Design 01: Lignax Core Spine](./01-core-spine.md) with a pure-JAX low-precision matrix-multiplication subsystem
(`lignax.compute`) for native FP8, MXFP8, and NVFP4 (plus `Provisional` MXFP4) training and frozen-weight inference,
together with targeted shared updates in [Design 01](./01-core-spine.md) (`AbsMax` E8M0 rounding,
`ComputeCompatibilityError`, internal Tier-1 Threefry-2x32-12 stochastic rounding, shared Tier-3 strict JSON helpers,
internal `numerics._quantize_raw` native RTN fast path, and Layer 4.2 microscaling schema promotion) and
[Design 02: Calibration, PTQ Solvers, and Mixed-Precision Allocation](./02-calibration-and-ptq.md)
(`AbsMax.e8m0_rounding` threading and direct E8M0 code-grid alignment in `calibrate.py`).

The runtime dependency boundary stays minimal: `import lignax` requires only `jax>=0.11.2` (raised from `0.11.1` across
`lignax`, `meristax`, and `auxinax` to resolve `0.11.1`'s `vmap(scaled_matmul)` `AssertionError`) and
`ml-dtypes>=0.5.0`, with zero Equinox, Flax, Optax, ONNX, ONNX Runtime, TensorRT, or SciPy imports. `lignax.compute` is
exposed as a PEP 562 lazy subpackage (`src/lignax/compute/`) placed at Tier 11 of the 15-tier (`0..14`) AST-enforced
import DAG—strictly above `lifecycle` (Tier 10) and strictly disjoint from Design 02 (`calibrate`, `ptq`, `allocate`).
Design 01 organizes its capabilities conceptually into "Layers" (Layer 1: formats/specs/numerics; Layer 2: atomic PyTree
containers; Layer 4.2: microscaling schema slots) implemented across Tiers `0..10` of the import DAG.

Design 03 uses Lignax's two API stability tiers: `Normative` marks stable public contracts, and `Provisional` marks
experimental APIs that may evolve across `0.x` minor releases while Blackwell and research validation matures. One
canonical-coordinate 3-GEMM (`fprop`, `grad_lhs` / `dgrad`, `grad_rhs` / `wgrad`) `@jax.custom_jvp` + minimal
batch-coalescing primitive engine serves two audiences:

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
`_auxinax_layer_kind: Literal["linear", "conv", "conv_transpose"]` recognition in `auxinax.optim` (so flat standalone
compute layers interoperate with convolution/dimension-number transforms) alongside synchronized `jax>=0.11.2` and
`lignax>=0.3.0,<0.4.0` version pins—because `lignax.compute` operates on plain BF16/FP32 float weights, it composes
directly with `auxinax`'s `bf16+int8` split master weights, `CompandedCodec` (low-precision optimizer moment codec), and
`RNGStreams.quantization`.

| Term / Symbol                                                                                   | Owner                                                                | Stability     | Definition and Role                                                                                                                                                                                                                                                                                        |
| :---------------------------------------------------------------------------------------------- | :------------------------------------------------------------------- | :------------ | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Policy` / `GemmSpec` / `HIGH_PRECISION`                                                        | `lignax.compute`                                                     | `Normative`   | Hardware-agnostic, JSON-serializable frozen 3-GEMM recipe passing `spec.validate_aux_data_object` (Lignax's static PyTree aux-data validator requiring plain immutable primitives) and specifying `(fprop, grad_lhs, grad_rhs)`, `pad_contracting`, `qarray_bwd`, and read-only `.requires_key`.           |
| `dot_general` / `linear` / `einsum`                                                             | `lignax.compute`                                                     | `Normative`   | Pure-JAX `@jax.custom_jvp` + batch-coalescing (`vmap_axes="coalesce" \| "independent"`) low-precision matrix multiplication primitives executing canonical `(B_flat, Free, Contracting)` GEMMs over `(Array, Array)` or unpacked frozen `QArray` operands under explicit `backend="native" \| "emulated"`. |
| `OperandQuantizer` / `QuantizeContext`                                                          | `lignax.compute`                                                     | `Normative`   | Extensible per-operand quantization protocol mapping canonical `(x_canon, key, ctx)` to an unpacked `QArray` using `QuantizeContext` (`is_native`, `quantize`, `decode`) so one implementation covers native and emulated with unconditional decode-only barrier protection.                               |
| `RHTConfig`                                                                                     | `lignax.compute`                                                     | `Normative`   | Local power-of-2 contracting-axis Sylvester Random Hadamard Transform (`block_size in {16, 32, 64, 128}`) applying random `±1` signs before orthogonal $H_d$ matmul identically to both operands of a GEMM.                                                                                                |
| `ShardAxes`                                                                                     | `lignax.compute`                                                     | `Normative`   | Canonical 4-role manual `shard_map` axis descriptor (`batch`, `lhs_free`, `rhs_free`, `contract`) with `data_parallel`, `column_parallel`, and `row_parallel` convenience constructors for `compute.linear`.                                                                                               |
| `capabilities` / `Capabilities` / `explain_policy` / `PolicyExplanation` / `GemmExplanation`    | `lignax.compute`                                                     | `Normative`   | Lazy, memoized hardware capability probe (pure host metadata plus per-lowering CUDA GEMM HLO probes via `jax.ensure_compile_time_eval`, never called on default `require_hardware=False` traces) and pure-Python static explainer accepting shapes, `Array`s, `ShapeDtypeStruct`s, or unpacked `QArray`s.  |
| `ComputeCompatibilityError`                                                                     | `lignax.errors`                                                      | `Normative`   | Structured `(LignaxError, ValueError)` subclass carrying `backend`, `gemm`, and `reason` attributes for fail-closed recipe/hardware incompatibility reporting.                                                                                                                                             |
| `presets.{fp8_tensorwise, fp8_rowwise, mxfp8, nvfp4}`                                           | `lignax.compute.presets`                                             | `Normative`   | Published FP8, MXFP8, and NVIDIA NVFP4 (`arXiv:2509.25149`) training recipes targeting hardware-native kernels (FP8 on Ada/Hopper/Blackwell; MXFP8 and NVFP4 on Blackwell).                                                                                                                                |
| `presets.mxfp4`                                                                                 | `lignax.compute.presets`                                             | `Provisional` | Experimental OCP MXFP4 training recipe (`QSpecQuantizer` over `lignax.presets.mxfp4` with E8M0-ceil, `rht=None`), `Provisional`; native on Blackwell from `jax 0.12.1` (Technical Plan §5).                                                                                                                |
| `presets.{nvfp4_four_over_six, nvfp4_quartet_ii}`                                               | `lignax.compute.presets`                                             | `Provisional` | Experimental Four-Over-Six (`arXiv:2512.02010`) and Quartet II `MS-EDEN` (`arXiv:2601.22813`) NVFP4 recipes built on `FourOverSixQuantizer`, `MsEdenQuantizer`, and `RHTConfig`.                                                                                                                           |
| `AbsMax(e8m0_rounding=...)`                                                                     | `lignax.spec` / `numerics`                                           | `Normative`   | Shared Layer-1 Denormals-Are-Zero / Flush-To-Zero (DAZ/FTZ)-safe bitwise E8M0 `"floor"`/`"ceil"` rounding (defaulting storage to OCP MX v1.0 `"floor"`, compute presets to `"ceil"`), paired with internal Tier-1 Threefry-2x32-12 stochastic bit generation (`rounding._stochastic_bits_u32`).            |
| `ComputeLinear`, `meristax.quantize` compute planning, `config.json["quantization"]["compute"]` | `meristax` Design `06` (`06-low-precision-compute.md`, sibling repo) | Consumer      | Flat standalone Equinox linear compute layer (`_is_batched_dispatch = True`, `_auxinax_layer_kind = "linear"`), selective high-precision layer placement (embeddings, norms, attention, heads, sensitive blocks), checkpoint persistence, and the standalone delayed-scaling GPU benchmark.                |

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
     silently returns `NaN` cotangents for `float8_e8m0fnu` scales (which have no zero codepoint: `0x00 = 2^-127`,
     `0xFF = NaN`), materializing a dequantized BF16 copy in VJP residuals wastes QLoRA HBM, and calling
     `QArray.dequantize()` inside compute ops leaks Design 01's `export_ops` `ContextVar` (which intercepts
     `QArray.dequantize()` to emit ONNX Q/DQ custom primitives).
1. **Shared Layer-1 scaling math has gaps and numerical hazards for low-precision training:**
   - Design 01's `numerics._quantize_e8m0_scale` implements only OCP MX v1.0 `"floor"` rounding, which clips top-octave
     values in $(q_{\max} \cdot 2^k, 2^{\lfloor \log_2(q_{\max}) \rfloor + 1 + k})$ across chained forward/backward
     GEMMs; meanwhile `calibrate.py`'s `_e8m0_candidate_amaxes` relies on a `"floor"`-specific `1.0001` scale-to-amax
     inversion that returns wrong scale codes under `"ceil"` rounding when `qmax` is a power of two (`int2`, `nf4`).
   - Adaptive Four-Over-Six NVFP4 scaling (`arXiv:2512.02010`) overflows `float8_e4m3fn` (`672 > 448`) on peak blocks
     under current NVFP4 `s_global = amax_g / (6 * 448)`, breaks SR unbiasedness if stochastic draws enter candidate-4
     vs. candidate-6 `argmin`, overflows/underflows float32 MSE if unnormalized, and would duplicate native vs. emulated
     quantization if forced into pure-ALU Layer-1 `numerics.py`.
   - Post-quantization micro-scale correction methods (`Quartet II` `MS-EDEN`, `arXiv:2601.22813`) consume a PRNG key
     and emit decode-only stochastically rounded E4M3 scales without re-encoding FP4 codes—which Design 01's
     `CustomRangeEstimator` (stateless `(x_f32, encoding, eps) -> (scale, zp, gs)` range hook) cannot represent.
1. **GPU hot-path traps cause silent correctness or performance regressions if left unguarded:**
   - Running Design 01's `uint32` integer-ALU emulation path (`FloatFormat.quantize_elements`) on native RTN compute
     paths bypasses hardware `cvt.rn.satfinite` casts, whereas bare float casts are vulnerable to XLA's
     `simplify-fp-conversions` pass eliding `f32 -> fp8/fp4 -> f32` round-trips (including internal scale-widening and
     MSE/$\gamma$ probes) on affected JAX/XLA builds.
   - `formats.py` currently invokes `jax.random.bits(key, x.shape)` twice per `FloatFormat` stochastic draw; repeated
     `jax.random.bits` across equal-shaped layers can trigger XLA GPU `iota_2x32_shape` CSE and `HorizontalInputFusion`
     multi-GB temporary HBM spikes (observed on H100 in `auxinax` Spec 03), and Lignax calls `jax.random.bits` without
     `out_sharding`, so the bits are unsharded at the source under `AxisType.Explicit` meshes.
   - Under 2D `shard_map` (e.g., `X: P("dp", "tp")`, `W: P(None, "tp")`), a single flat `partition_axes` tuple (or a
     3-field `fprop`-only tuple) either correlates SR noise across shards, diverges replicas across rotated backward
     GEMMs, or gives `lhs` and `rhs` mismatched RHT sign vectors
     ($D_{\text{lhs}} \neq D_{\text{rhs}} \implies H_{\text{lhs}} H_{\text{rhs}}^\top \neq I$).

## Goals

- **Strict dependency firewall and Tier-11 lazy isolation:**
  - Keep `import lignax` strictly on `jax>=0.11.2` and `ml-dtypes>=0.5.0` (zero Equinox, Flax, Optax, ONNX, or SciPy
    imports).
  - Expose `lignax.compute` as a PEP 562 lazy subpackage at Tier 11 (sibling of `calibrate`, strictly above `lifecycle`
    Tier 10, zero Design 02 coupling) with a monotonic 7-module internal layout (`0..6`) enforced by
    `tests/test_export_ops.py`'s AST import-DAG validator.
- **Canonical-coordinate 3-GEMM engine with `jax.vmap` batch coalescing for float training and frozen `QArray`s:**
  - Provide `compute.linear`, `compute.dot_general`, and strict 2-operand `compute.einsum` over canonical
    `(B_flat, Free, Contracting)` GEMMs with `Policy` (`validate_aux_data_object`-safe, `to_dict()`/`from_dict()`,
    `.fingerprint()`, `.with_high_precision(...)`, pass or per-operand `HIGH_PRECISION`, default `pad_contracting=True`,
    and explicit `qarray_bwd: Literal["error", "dequantize_hp"] = "error"`), plus a runtime
    `vmap_axes: Literal["coalesce", "independent"] = "coalesce"` parameter strictly outside `Policy` JSON and honored
    identically by `"native"` and `"emulated"`.
  - Unify `(Array | QArray) × (Array | QArray)` differentiation in one module-level `@jax.custom_jvp` registered via
    `.defjvp(..., symbolic_zeros=True)` backed by three minimal internal primitives (`_prim.py`: `compute_fprop_p`,
    `compute_dgrad_adjoint_p`, `compute_wgrad_adjoint_p`), passing `stop_gradient`-wrapped `QArray` leaves positionally,
    coalescing unmapped-`rhs` `grad(vmap(f))` batches into single hardware `fprop`/`dgrad`/`wgrad` GEMMs with
    per-example `(B, 1, 1)` outer scales and zero `(B, N, K)` FP32 `wgrad` temporary buffers (including inside
    `jax.checkpoint` and nested `vmap`), preserving exact per-example `(B, N, K)` gradients under `vmap(grad(f))`,
    skipping unperturbed backward GEMMs (`wgrad`/`dgrad`) via `SymbolicZero` tangents for both frozen `QArray`s and
    frozen float weights, disabling `cache_lhs_xq` statically in `defjvp` on coalesced outer-scaled formats, keeping
    FSDP-safe 0-extra-byte `W` references and compact `QArray` residuals, and calling `numerics.dequantize` directly to
    bypass `export_ops`.
- **Deterministic 2-backend dispatch with zero silent fallback:**
  - Separate execution `backend: Literal["native", "emulated"] = "native"` and `require_hardware: bool = False` from
    `Policy`; route `"native"` statically per GEMM to XLA FP8 (`xla_fp8`) or Blackwell block-scaled (`scaled_matmul`),
    raising `ComputeCompatibilityError` on unacceleratable recipes.
  - Expose clamped native RTN casts (`ctx.quantize`) and unconditional decode-only `optimization_barrier` widening
    (`ctx.decode`) through `QuantizeContext` (leaving hot GEMM operands unbarriered, except one-row `xla_fp8` products),
    keep `capabilities()` strictly off default `require_hardware=False` traces (zero probes under `jax.eval_shape` and
    cross-platform `jax.export`), and run per-lowering HLO probes lazily under `jax.ensure_compile_time_eval()` when
    `require_hardware=True` or `capabilities()` is invoked.
- **Unified shared lower-tier primitives and composable researcher seams:**
  - Update [01-core-spine.md](./01-core-spine.md) and [02-calibration-and-ptq.md](./02-calibration-and-ptq.md) in place
    to add `ComputeCompatibilityError`, internal Tier-1 Threefry-2x32-12 stochastic bit generation
    (`rounding._stochastic_bits_u32` with `AxisType.Explicit` `out_sharding` and `jax.vmap`-safe key broadcasting),
    internal Tier-3 strict JSON helpers, `AbsMax(e8m0_rounding="floor" | "ceil")` (DAZ/FTZ-safe bitwise extraction +
    `StaticQuantizer.from_range` and `calibrate.py` threading + direct E8M0 `calibrate.mse` sweeps), and Layer 4.2
    microscaling schema promotion to `Normative` (reusing existing private `paths._validate_axis_tuple` without Core
    Spine public API expansion).
  - Expose `OperandQuantizer` + `QuantizeContext`, `FourOverSixQuantizer`, `MsEdenQuantizer`, contracting-axis Sylvester
    `RHTConfig` (BF16/FP16 Tensor Core unnormalized $\tilde{H}_d$ on `"native"`), `out_sharding` (`AxisType.Explicit`
    via `jax.sharding.auto_axes`), and 4-role `ShardAxes`.
- **Reference-verified presets and multi-tier hardware qualification:**
  - Ship 4 `Normative` presets (`fp8_tensorwise`, `fp8_rowwise`, `mxfp8`, `nvfp4`) and 3 `Provisional` presets (`mxfp4`,
    `nvfp4_four_over_six`, `nvfp4_quartet_ii`) under `lignax.compute.presets` (deriving microscaling `QSpec`s via
    `dataclasses.replace` on `lignax.presets`), plus tested researcher compositions for
    `fp8_rowwise.with_high_precision(grad_rhs=True)`, emulated `W4A16`, and emulated DeepSeek-V3 `1x128 × 128x128`
    blockwise FP8.
  - Verify RHT-free bit-for-bit deterministic operand/scale parity, FP32 accumulation tolerance
    (`rtol=1e-3, atol=1e-3`), and Monte Carlo unbiasedness/MSE bounds against reference papers and implementations
    across CPU CI (`>= 90%` branch coverage on `jax==0.11.2` and current `jax`), Ada `RTX 4080` (`sm_89`), Hopper `H100`
    (`sm_90` multi-GPU NVLink + multi-layer SR temporary HBM), and Blackwell `B200` (`sm_100+` compiled-HLO
    `scaled_matmul` assertions).
- **Tracked specification and guide synchronization:** Keep [01-core-spine.md](./01-core-spine.md),
  [02-calibration-and-ptq.md](./02-calibration-and-ptq.md), [SITEMAP.md](./SITEMAP.md),
  [src/lignax/EGM.md](../../src/lignax/EGM.md), and `src/lignax/compute/EGM.md` aligned with shipped APIs.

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
  (passing `ShardAxes.column_parallel(...)` / `ShardAxes.row_parallel(...)` under manual `shard_map`) inside `@jax.jit`
  \+ `jax.value_and_grad` (optionally over `jax.vmap(model)`) on a fresh process with no manual `capabilities()` warm-up.
- **Then:**
  - All three GEMMs (`fprop`, `grad_lhs` / `dgrad`, `grad_rhs` / `wgrad`) canonicalize to `(B_flat, Free, Contracting)`,
    coalescing unmapped-`rhs` `jax.vmap` batches (`B = 8` images of `T = 197` tokens) into one `(1, 1576, K)` GEMM with
    per-example `(B, 1, 1)` outer scales and zero `(B, N, K)` FP32 `wgrad` temporary buffer, and zero-padding `wgrad`'s
    non-divisible contracting axis `M = 1576` (`1584` for `xla_fp8`, `1600` for `scaled_matmul`; exact on the
    unquantized inner product), while free axes need no padding by the caller (Technical Plan §5–§6).
  - Under `nvfp4`, `wgrad` applies BF16 Tensor Core `16x16` RHT with bit-identical sign vectors across contracting
    shards and applies Threefry-2x32-12 SR to `dY` in `dgrad`/`wgrad` (RTN on `X`/`W` per `arXiv:2509.25149`) with
    bounded per-layer temporary HBM; default `require_hardware=False` traces compile zero hardware probes, while
    `require_hardware=True` lazily probes only the active lowering via `jax.ensure_compile_time_eval()` without raising
    `RuntimeError` inside `@jax.jit`.
  - Compiled HLO emits native FP8 (`cublasLt`) or Blackwell `scaled_matmul` custom calls on their target architectures
    with zero fallback to `"emulated"`, and backward residuals keep 0-extra-byte `W` references (FSDP-safe, while
    `fp8_tensorwise` halves activation residual HBM via `x_q` under `vmap_axes="independent"`).
  - 1-device vs. 4-device GSPMD gradients match within `rtol=1e-3, atol=1e-3` (with `AxisType.Explicit` wrapped via
    `jax.sharding.auto_axes`); 4-device manual `shard_map` matches 1-device on shard-exact deterministic recipes while
    preserving replica bit-identity, cross-rank RHT sign identity, and unbiased Monte Carlo expectation under
    shard-independent SR.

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
    micro-scales with strictly lower quantization MSE than elementwise NVFP4 SR on Gaussian and heavy-tailed tensors
    (reported as `>2×` lower in `arXiv:2601.22813`).
  - DeepSeek-V3 `1x128 × 128x128` and `W4A16` execute on `backend="emulated"` and raise `ComputeCompatibilityError` on
    `backend="native"` (zero silent fallback); `"native"` matches `"emulated"` bit-for-bit on RHT-free deterministic
    quantized operands/scales and within `rtol=1e-3, atol=1e-3` on GEMM outputs (and tight tolerance when BF16/FP16 RHT
    is active).

### CUJ 3: Frozen `QArray` Native Inference and QLoRA Backpropagation Without Dequantized Weight Buffers

- **Given:** A model converted to unpacked frozen `QArray` weights (`packed=False`, via `lignax.convert(model)` or
  Design 02 `gptq`) using either transposition-invariant `lignax.presets.nvfp4_2d` / tensorwise FP8 `QSpec`s or 1D-block
  `lignax.presets.mxfp8` / `nvfp4`, wrapped with trainable LoRA adapters in `bfloat16`.
- **When:** Inference runs `compute.linear(x, q_weight, policy=..., backend="native")` (with `key=None`), and QLoRA
  training differentiates through `compute.linear` with respect to `x` (and LoRA adapters) using either native 2D
  `dgrad` or `qarray_bwd="dequantize_hp"` on 1D-block `QArray`s (including stacked layers under `jax.vmap`/`lax.scan`).
- **Then:**
  - `fprop` executes natively on `xla_fp8` or `scaled_matmul` directly from `q_weight` without re-quantizing weights,
    while `QArray(packed=True)` and `FakeQuantized` (Design 01's float-latent QAT wrapper) fail closed with actionable
    errors.
  - `wgrad` is skipped via `SymbolicZero` tangents in `.defjvp(..., symbolic_zeros=True)` (omitting
    `compute_wgrad_adjoint_p` binding and activation residual saving) with zero `float8_e8m0fnu`/`int4` cotangent
    errors, and backward residuals store the compact `QArray` rather than a dequantized BF16 copy.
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
    `require_hardware=True` probes lazily via `jax.ensure_compile_time_eval()` without raising `RuntimeError` inside
    cold `@jax.jit`.
  - `Policy` passes `validate_aux_data_object` and serializes deterministically (`to_dict()`/`from_dict()`,
    `to_json()`/`from_json()`) with zero hardware fields, while `explain_policy` reports exact per-GEMM lowerings
    (`xla_fp8`, `scaled_matmul`, `high_precision`, or `unsupported`) and alignment requirements in pure Python.
  - `require_hardware=True` fails closed with `ComputeCompatibilityError` before training starts if an operator launches
    an `nvfp4` or `mxfp8` run on a CPU or pre-Blackwell GPU where XLA would silently software-emulate `scaled_matmul`.

## Technical Plan (Architecture)

### 1. Architecture and Import-DAG Topology

`lignax.compute` lives in a PEP 562 lazy subpackage (`src/lignax/compute/`) placed at **Tier 11** of the 15-tier
(`0..14`) runtime import DAG—strictly above `lifecycle` (Tier 10) and strictly disjoint from Design 02 (`calibrate` Tier
11, `ptq` Tier 12, `allocate` Tier 13). Importing top-level `lignax` never imports `lignax.compute`, and importing
`lignax.compute` never loads Design 02 or `scipy`.

```mermaid
flowchart TD
    Core["Tiers 0..10: Design 01 Core Spine (errors -> rounding -> formats -> spec -> numerics -> ... -> lifecycle)"]
    subgraph Compute["Tier 11: src/lignax/compute/ (PEP 562 lazy)"]
        P0["Sub-tier 0: _policy.py (Policy, GemmSpec, RHTConfig, ShardAxes, HIGH_PRECISION, QuantizeContext, OperandQuantizer, QSpecQuantizer, FourOverSixQuantizer, MsEdenQuantizer, JSON/fingerprint, PRNG split, classify_gemm_operands)"]
        P1["Sub-tier 1: _capabilities.py (Capabilities, GemmExplanation, PolicyExplanation, lazy per-lowering probe, explain_policy)"]
        P2["Sub-tier 2: _backends.py (QuantizeContext impl, Sylvester RHT, contracting padding, xla_fp8 / scaled_matmul / emulated)"]
        P3["Sub-tier 3: _prim.py (compute_fprop_p, compute_dgrad_adjoint_p, compute_wgrad_adjoint_p, vmap fancy_primitive_batchers, ad.primitive_transposes, MLIR lowerings)"]
        P4["Sub-tier 4: _ops.py (canonical frame, unified custom_jvp, QArray isolation, auto_axes, dot_general, linear, einsum)"]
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

Grouping descriptors, built-in quantizers, serialization, and the shared static GEMM compatibility classifier
(`classify_gemm_operands`) in `_policy.py` (Sub-tier 0) keeps every intra-subpackage import strictly monotonic
(`0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6`) and prevents drift between `explain_policy` (`_capabilities.py`) and runtime
dispatch (`_backends.py`), while quarantining semi-public JAX primitive batching and transpose registrations cleanly
inside `_prim.py` (Sub-tier 3). Internal acyclicity is enforced by extending `tests/test_export_ops.py`'s AST import-DAG
validator to walk both top-level `src/lignax/*.py` modules and `src/lignax/compute/*.py`.

### 2. Shared Lower-Tier, Error, and Calibration Updates

To prevent scaling, RNG, and serialization duplication across Design 01 storage/PTQ, Design 02 calibration, and Design
03 compute, four updates land in shared modules (mutating [01-core-spine.md](./01-core-spine.md) and
[02-calibration-and-ptq.md](./02-calibration-and-ptq.md) in place; `ShardAxes` reuses existing private
`paths._validate_axis_tuple` directly with zero `paths.py`/`hygiene.py` changes):

1. **Structured compatibility exception (`src/lignax/errors.py`, Tier 0, `Normative`):**
   - Add `ComputeCompatibilityError(LignaxError, ValueError)` with attributes `backend: str`, `gemm: str`, and
     `reason: str` (mirroring `PlanCompatibilityError`'s structured-attribute convention).
1. **Internal Tier-1 Threefry-2x32-12 single-draw stochastic bit generation (`src/lignax/rounding.py`, Tier 1 &
   `src/lignax/formats.py`, Tier 2, Internal):**
   - Add private `_stochastic_bits_u32(key, shape, *, like=None) -> Array` in Tier-1 `rounding.py` implementing a
     shape-cached 12-round Weyl-premixed pure-`uint32` Threefry-2x32-12 generator with
     `_explicit_iota_sharding(like, shape)` (`out_sharding` propagation under `AxisType.Explicit` meshes, matching the
     pattern verified on H100 in `auxinax` Spec 03) and `jax.lax.broadcast_in_dim` scalar key mixing (`jax.vmap`-safe
     across batched PRNG keys). If `shape` contains any non-integer, negative, or symbolic `jax.export` dimension
     (`type(d) is not int or d < 0`), fail closed with `ValueError`.
   - Route `rounding._uniform_f32_01(key, shape, *, like=None)` (serving both `rounding.round_to` and
     `formats.CodebookFormat._quantize_to_indices`) and `formats.FloatFormat.quantize_elements` (via private
     `_round_stochastic_from_bits`) through a **single** `_stochastic_bits_u32(key, x.shape, like=x)` draw across
     mutually exclusive subnormal/normal branches. This halves RNG work, keeps 1-device, `AxisType.Auto`, and
     `AxisType.Explicit` bit-identical, prevents cross-layer XLA GPU `iota_2x32_shape` CSE / horizontal-fusion HBM
     spikes, and lets `auxinax`'s optional `LignaxQSpecCodec` inherit the generator automatically without altering
     `auxinax`'s `jax`+`optax`-only base dependency boundary.
1. **Shared strict JSON helpers (`src/lignax/spec.py`, Tier 3; `src/lignax/ptq.py`, Tier 12; `src/lignax/allocate.py`,
   Tier 13, Internal):**
   - Hoist `_reject_nonfinite_json_constant`, `_strict_json_dumps`
     (`sort_keys=True, separators=(",", ":"), allow_nan=False`), and `_strict_json_loads` (`parse_constant` rejecting
     `NaN`/`Infinity`) from `ptq.py` into Tier-3 `spec.py` alongside `_require_exact_keys`, updating `ptq.py` and
     `allocate.py` to import them from `spec.py` and reusing them from `compute/_policy.py` (`plan.py` remains
     untouched).
1. **Bitwise DAZ/FTZ-immune E8M0 `"ceil"` rounding, native RTN fast path, & Layer 4.2 promotion (`src/lignax/spec.py`,
   Tier 3; `src/lignax/numerics.py`, Tier 4; `src/lignax/quantizer.py`, Tier 7; `src/lignax/calibrate.py`, Tier 11,
   `Normative`):**
   - Extend `AbsMax` with `e8m0_rounding: Literal["floor", "ceil"] = "floor"` (keeping `lignax.absmax = AbsMax()` and
     `lignax.presets.{mxfp8, mxfp4}` on OCP MX v1.0 §6.3 `"floor"`).
   - In `QSpec.__post_init__`, reject `e8m0_rounding == "ceil"` when
     `encoding.scales[0].scale_dtype != "float8_e8m0fnu"`.
   - In `QSpec.to_dict()` / `from_dict()`: emit `{"kind": "absmax"}` when `e8m0_rounding == "floor"` (preserving
     byte-identical `v0.1.x`/`v0.2.0` JSON on all existing presets) and `{"kind": "absmax", "e8m0_rounding": "ceil"}`
     only when `"ceil"`.
   - Implement exact DAZ/FTZ-immune pure-`uint32` `"ceil"` extraction for
     $s = 2^{\lceil \log_2(\text{amax} / q_{\max}) \rceil}$ in `numerics._quantize_e8m0_scale_with_clamp` (zero float
     division, zero subnormal flushing across all $2^{32}$ IEEE-754 `float32` bit patterns): extract $q_{\max}$'s
     unbiased float32 exponent $e_q$ and 23-bit significand from `np.float32(qmax).view(np.uint32)`, normalize `amax` in
     `uint32` (handling subnormals down to $2^{-149}$ via `clz`), add `1` iff `norm_mant > qmax_mant_u32`, and clamp to
     `[0, 254]` with `0.0 -> 0x00`, `+Inf -> 0xFE`, `NaN -> 0xFF`.
   - Factor internal `numerics._quantize_raw(..., native_float_rtn: bool = False)` (threading `native_float_rtn` through
     `_estimate_dynamic` -> `_estimate_absmax` -> `_quantize_e4m3_scale` using native `_FP8_E4M3_FORMAT.encode`,
     decode-only `jax.lax.optimization_barrier(scale).astype(jnp.float32)` when widening narrow float `scale` in
     `_reshape_params_for_view`, and direct `FloatFormat.encode` on symmetric RTN `FloatFormat`s while leaving `scale`
     and `codes` unbarriered). Public `numerics.quantize_raw` (`native_float_rtn=False`) and `numerics.estimate_absmax`
     keep clean public signatures and default 100% integer-ALU behavior while `compute.QSpecQuantizer` calls
     `numerics._quantize_raw(..., native_float_rtn=ctx.is_native)` with zero code duplication.
   - Thread `e8m0_rounding: Literal["floor", "ceil"] = "floor"` through `numerics.estimate_absmax`,
     `numerics.scales_from_range` (preserving consistent `zero_fallback_scale` handling), `StaticQuantizer.from_range`
     (`quantizer.py`), and `calibrate.{estimate_scales, minmax, percentile}` (automatically reading
     `AbsMax.e8m0_rounding` when a `QSpec` is supplied, defaulting to `"floor"` for raw `Encoding` without adding new
     public kwargs). Replace `calibrate.py`'s `_e8m0_candidate_amaxes` `"floor"`-specific `1.0001` inversion with direct
     E8M0 candidate scale-code evaluation inside `calibrate.mse` (threading `scale_override` into
     `_finalize_hist_calibration` as well) so MSE calibration is exact under both `"floor"` and `"ceil"`.
   - Promote Design 01 Layer 4.2 validated microscaling schema slots (`Block2D`, `float8_e8m0fnu`, `float8_e4m3fn`,
     two-level `Encoding.scales`) from `Provisional` to `Normative` in [01-core-spine.md](./01-core-spine.md) so Design
     03's `Normative` `mxfp8`/`nvfp4` contracts do not rest on `Provisional` schema slots.

### 3. Policy, Extensibility Protocols, and 7-Preset Specification

All policy descriptors are frozen `@dataclass(frozen=True)` plain-primitive objects passing
`spec.validate_aux_data_object` (zero `Enum`s, dicts, or closures), with fail-closed `to_dict()` / `from_dict()` /
`to_json()` / `from_json()` (`schema_version=1`, shared `spec._strict_json_*` rejecting `NaN`/`Infinity`, exact key
sets) and canonical `.fingerprint()` for `meristax` `config.json["quantization"]["compute"]` and `auxinax` plan
fingerprinting (`plan_fingerprint`).

- **`HIGH_PRECISION`:** Frozen singleton sentinel (`HighPrecisionPass()`, `.requires_key == False`) denoting an
  unquantized GEMM pass **or** an individual unquantized operand slot inside `GemmSpec(lhs, rhs)` (supporting emulated
  `W4A16`/`W8A16` weight-only matmuls while failing closed on `backend="native"` when only one operand is quantized).
- **`RHTConfig(block_size: int = 16)`:** Power-of-2 local Sylvester Hadamard transform
  (`block_size in {16, 32, 64, 128}`) applied along canonical contracting axis `-1` of both GEMM operands:
  1. Draw one tile-scoped random `±1` sign vector `s` of shape `(block_size,)` per GEMM from `k_rht` (matching NVIDIA
     `arXiv:2509.25149` and keeping contracting shards bit-identical without cross-rank collectives).
  1. Apply signs **before** Hadamard so constant channels scatter rather than peaking at index 0, preserving exact
     orthogonality $(A D H_d)(B D H_d)^\top = A D (H_d H_d^\top) D B^\top = A B^\top$:
     - On `backend="native"` with `bfloat16` or `float16` inputs, multiply `(x_blk * s)` by the **unnormalized** `±1`
       Sylvester matrix $\tilde{H}_d$ in the input dtype (`±1.0` is exact in `bfloat16`/`float16`) via
       `lax.dot_general(..., preferred_element_type=jnp.float32)` (executing on BF16/FP16 Tensor Cores with FP32
       accumulation) and fold $1/\sqrt{d}$ in the FP32 epilogue before quantization. (For `d in {32, 128}` where
       $1/\sqrt{d}$ is not a power of two, this can differ by 1–2 ULPs from FP32 `Precision.HIGHEST` $H_d$.)
     - On `backend="emulated"` or `float32` inputs, compute `(x_blk.astype(float32) * s) @ H_d` using normalized float32
       $H_d$ with `Precision.HIGHEST`.
- **`QuantizeContext` & `OperandQuantizer` protocol (`Normative`):**
  - `QuantizeContext` is passed by the compute engine to every quantizer and encapsulates the execution mode (`native`
    vs. `emulated`) and unconditional decode-only cast-elision guarding without exposing XLA internals or using mutable
    `ContextVar` state. It exposes `is_native: bool` and two orthogonal primitives (accepting `fmt: Format | str`):
    - `ctx.quantize(x_scaled, fmt, *, rounding="nearest", key=None) -> Array` — returns `encoded_narrow` (clamped native
      `FloatFormat.encode` on `backend="native"` when `rounding == "nearest"` and `isinstance(fmt_obj, FloatFormat)`,
      leaving hot GEMM outputs unbarriered and fusible; Design 01 `Format.quantize_elements` + `_canonicalize_zero_f32`
      for non-floating formats + `fmt.encode` for `rounding == "stochastic"`, non-`FloatFormat`s, or
      `backend="emulated"`).
    - `ctx.decode(codes, fmt) -> Array` — returns `jnp.float32` grid values (mirroring `Format.decode`). On
      `backend="native"` for `FloatFormat`s, unconditionally applies
      `jax.lax.optimization_barrier(codes).astype(jnp.float32)` so XLA's `simplify-fp-conversions` pass never elides
      `quantize -> decode` round-trips (`nvfp4` `s_block` widening, `FourOverSixQuantizer` RTN probes, `MsEdenQuantizer`
      step 2->3); on `backend="emulated"` or non-`FloatFormat`s, calls `fmt_obj.decode(codes)`. Hot GEMM operands
      (`fp8_*`, `mxfp8`, `mxfp4`, and `nvfp4` FP4 `values`) never call `ctx.decode`. Only the `xla_fp8` executor puts a
      barrier on them, for one-row or symbolic products (Technical Plan §5).
  - Any built-in or custom researcher quantizer implements the structural `OperandQuantizer` `Protocol`:
    - `encoding: Encoding`
    - `requires_key: bool`
    - `contracting_multiple: int` (minimum contracting-axis divisibility required by the quantizer, e.g., `1` for
      `Tensor`/`Channel`, `block_size` for `Block`/`Block2D`, `rht_group_size` for `MsEdenQuantizer`)
    - `quantize_operand(x_canon: Array, *, key: Array | None, ctx: QuantizeContext) -> QArray`
    - Must pass `spec.validate_aux_data_object`.
  - **Canonical returned `QArray` contract:** `quantize_operand` returns an unpacked `QArray` matching Design 01's
    `spec.compute_blocked_view` and `Encoding.layout` invariants:
    - `values`: unpacked `ml_dtypes` array matching `x_canon.shape` `(B_flat, Free, K_flat)`.
    - `scale`: canonical keepdims shape from `spec.compute_blocked_view`—`(1, 1, 1)` for `Tensor(reduce_axes=None)`,
      `(B_flat, Free, 1)` for `Channel((-1,))` / `Tensor((-1,))`, `(B_flat, Free, K_flat // b)` for `Block(-1, b)`, and
      `(B_flat, Free // b, K_flat // b)` for `Block2D((-2, -1), (b, b))`.
    - `zero_point`: `None` when symmetric else matching `scale`; `global_scale`: keepdims `(1, 1, 1)` FP32 for 2-level
      encodings else `None`; `compute_dtype`: `spec.normalize_float_dtype_name(x_canon.dtype)`; `packed=False`,
      `pad_last=0`.
    - Matching `Encoding.layout` and `QArray.from_parts` directly unifies dynamically quantized operands with frozen
      `QArray` inputs and supports asymmetric `zero_point` encodings on `backend="emulated"` (backend epilogues
      squeeze/broadcast `(1, 1, 1)` scales as needed).
  - **`QSpecQuantizer(spec: QSpec)` (`Normative`):** Auto-wraps `QSpec` objects passed to `GemmSpec(lhs=..., rhs=...)`
    so engineers write zero wrapper boilerplate. Rejects `Fixed` and `Learned` `RangeEstimator`s at construction time
    with `ValueError` (dynamic per-call estimation only), supports `rounding="floor"` on `backend="emulated"` (failing
    closed with `ComputeCompatibilityError` on `backend="native"`), ignores `QSpec.estimator` (Design 01's STE
    surrogate) because `lignax.compute` owns the 3-GEMM custom autodiff directly, and delegates directly to
    `numerics._quantize_raw(x_canon, self.spec, key=key, native_float_rtn=ctx.is_native)` so zero scale/view logic is
    duplicated between Tier 4 and Tier 11.
  - **`FourOverSixQuantizer(encoding: Encoding, rounding: Literal["nearest", "stochastic"] = "nearest")` (`Provisional`,
    `arXiv:2512.02010` §3.3):** Validates NVFP4 two-level symmetric `fp4_e2m1fn` encoding (`Block(-1, 16)` or
    `Block2D((-2, -1) | (-1, -2), (16, 16))` via `spec.compute_blocked_view`) and shares `_nvfp4_global_scale_and_view`
    and `_quantize_positive_e4m3_scale` (`[2^-9, 448.0]` clamp + `ctx.quantize` + `ctx.decode`) with `MsEdenQuantizer`:
    1. Reduces `amax_b` per block and `amax_g = jnp.max(amax_b, keepdims=True)` (keepdims `(1, 1, 1)`, avoiding a second
       full-tensor HBM reduction), sets `s_global = where(amax_g == 0.0, 1.0, maximum(amax_g / (6.0 * 256.0), tiny))`
       (`tiny = jnp.finfo(jnp.float32).tiny`) so $s_6 \le 256.0$ and $s_4 = 1.5 \cdot s_6 \le 384.0 \le 448.0$ never
       overflow `float8_e4m3fn`, and scales once upfront to $z = x_{\text{view}} / s_{\text{global}} \in [-1536, 1536]$
       ($a_b = \text{amax}_b / s_{\text{global}}$).
    1. Computes E4M3-quantized candidate scales `(s6_code, s6_f32)` from `ab / 6.0` and `(s4_code, s4_f32)` from
       `ab / 4.0`.
    1. Probes both candidates with **deterministic RTN** via `ctx.quantize(z / sk_view, "fp4_e2m1fn")` and `ctx.decode`
       (even when `rounding == "stochastic"` so stochastic noise cannot correlate with `argmin` and bias gradients),
       normalizes $z$ and candidate reconstructions $s_k \cdot q_k$ per block by
       `inv_ab = where(ab > tiny, 1.0 / ab, 0.0)` before float32 MSE (scale-invariant across `1e-34..1e38`), and chooses
       `use_four = mse_4 < mse_6` (strict `<` favors standard `6` on exact ties).
    1. Single-pass return: when `rounding == "nearest"`, returns the winning RTN `(values, scale)` directly without a
       third quantization pass; when `rounding == "stochastic"`, encodes once via
       `ctx.quantize(z / s_best_view, "fp4_e2m1fn", rounding="stochastic", key=key)` using the deterministically
       selected `(s_best, s_global)`.
  - **`MsEdenQuantizer(block_size: int = 16, rht_group_size: int = 128, global_scale_headroom: float = 256.0, eps: float = 1e-7)`
    (`Provisional`, `Quartet II`, `arXiv:2601.22813`):** Targets 1D `Block(-1, block_size)` NVFP4
    (`contracting_multiple = rht_group_size`, requiring `block_size >= 2`, `rht_group_size in {16, 32, 64, 128}`,
    `rht_group_size >= block_size`, `rht_group_size % block_size == 0`, `0 < global_scale_headroom <= 448.0`, `eps > 0`)
    over RHT-rotated chunks:
    1. Uses shared `_nvfp4_global_scale_and_view` with `global_scale_headroom` (default `256.0`, floored at
       `float32.tiny` rather than `eps`) to obtain `s_global` (`(1, 1, 1)`),
       $z = \tilde{x}_{\text{view}} / s_{\text{global}}$, and $a_b = \text{amax}_b / s_{\text{global}}$.
    1. Computes initial E4M3 micro-scales `(s_j_code, s_j_f32)` from `ab / 6.0` via `_quantize_positive_e4m3_scale`,
       encodes deterministic RTN FP4 codes `q_codes = ctx.quantize(z / s_j_view, "fp4_e2m1fn")`, and decodes
       `q_f32 = ctx.decode(q_codes, "fp4_e2m1fn")`.
    1. Reshapes $z$ and $\hat{z} = s_{j,\text{view}} \cdot q_{\text{f32}}$ into `rht_group_size`-element chunks,
       normalizes both per chunk by `chunk_ab = max(|z_chunk|)` (`inv_c = where(chunk_ab > tiny, 1.0 / chunk_ab, 0.0)`)
       into dimensionless vectors $u, v \in [-1, 1]^{\text{rht\_group\_size}}$, and computes double-where-safe
       $\gamma = \text{where}(\langle u, v \rangle > \varepsilon_{\text{norm}}, \|u\|_2^2 / \langle u, v \rangle, 1.0)$
       with dimensionless $\varepsilon_{\text{norm}} = \text{eps}$ (scale-invariant across `1e-30..1e30`, unbiased down
       to `|dY| ~ 1e-5`).
    1. Stochastically rounds **decode-only E4M3 micro-scales** via
       `ctx.quantize(s_j_f32 * gamma, "fp8_e4m3fn", rounding="stochastic", key=key)` **without re-encoding `q_codes`**.
       This decode-only step leaves the subnormal lower tail `(0, 2^-9)` unclamped (may emit `0.0` so
       $\mathbb{E}[\bar{s}_j] = s_j \gamma$ stays unbiased) and saturates at `448.0` whenever $s_j \gamma > 448.0$
       ($\gamma > 448 / \text{global\_scale\_headroom} = 1.75$ on a peak block). Returns an unpacked `QArray`.
- **`GemmSpec(lhs, rhs, rht: RHTConfig | None = None)` and `Policy`:**
  - `GemmSpec.__post_init__` rejects `rht is not None` whenever `lhs is HIGH_PRECISION or rhs is HIGH_PRECISION`
    (`ValueError`), enforces that any `MsEdenQuantizer` operand requires `rht is not None` with
    `rht.block_size == operand.rht_group_size` (`ValueError`), and validates custom `OperandQuantizer`s at construction
    time. `GemmSpec.requires_key` (`bool`) is `True` iff either operand has `requires_key=True` or `rht is not None`.
  - `Policy(fprop, grad_lhs, grad_rhs, *, pad_contracting: bool = True, qarray_bwd: Literal["error", "dequantize_hp"] = "error")`
    exposes read-only `.requires_key: bool` (`fprop.requires_key or grad_lhs.requires_key or grad_rhs.requires_key`,
    enabling 1-line `meristax` `_needs_key` integration) and
    `.with_high_precision(*, fprop=False, grad_lhs=False, grad_rhs=False) -> Policy` (for example,
    `fp8_rowwise.with_high_precision(grad_rhs=True)` replaces a separate `fp8_rowwise_gw_hp` preset).
  - **Serialization & fingerprint contract:** `Policy.to_dict()` / `from_dict()` (`schema_version=1`) serialize a static
    built-in allowlist only: `Policy`
    (`{"schema_version", "fprop", "grad_lhs", "grad_rhs", "pad_contracting", "qarray_bwd"}`), `GemmSpec`
    (`{"kind": "gemm", "lhs", "rhs", "rht"}`), `HIGH_PRECISION` (`{"kind": "high_precision"}`), `QSpecQuantizer`
    (`{"kind": "qspec", "spec"}`), `FourOverSixQuantizer` (`{"kind": "four_over_six", "encoding", "rounding"}`),
    `MsEdenQuantizer` (`{"kind": "ms_eden", "block_size", "rht_group_size", "global_scale_headroom", "eps"}`), and
    `RHTConfig` (`{"block_size"}`). `Policy.fingerprint()` returns
    `f"sha256:{hashlib.sha256(self.to_json().encode('utf-8')).hexdigest()}"` (matching `PlanManifest.fingerprint()`).
    Custom `OperandQuantizer` implementations fail closed with `TypeError` on `to_dict()` and `.fingerprint()` (matching
    `QSpec.to_dict()` for `CustomRangeEstimator`). `Normative` `Policy`/`QSpecQuantizer`/`RHTConfig` schemas are locked
    at `schema_version=1`, while `Provisional` quantizer schemas (`four_over_six`, `ms_eden`) may evolve across `0.x`
    releases.

#### Built-in Presets (`lignax.compute.presets`, canonical `(Free, Contracting)` coordinates)

In `compute.dot_general(lhs, rhs, dimension_numbers)`, `fprop` binds `(lhs_fwd, rhs_fwd)`, `grad_lhs` (`dgrad`) binds
`(dY, rhs_fwd)`, and `grad_rhs` (`wgrad`) binds `(dY, lhs_fwd)`. In `compute.linear(x, w)`, this specializes to `fprop`
`(X, W)`, `grad_lhs` `(dY, W)`, and `grad_rhs` `(dY, X)`. In Lignax's granularity convention, `Channel((-1,))` names the
**reduced** axis—sharing one scale along contracting axis `-1` to yield one scale per row/column (outer-axis scaling).
Microscaling presets derive their `QSpec`s via `dataclasses.replace` on
`lignax.presets.{mxfp8, mxfp4, nvfp4, nvfp4_2d}`. Following NVIDIA `arXiv:2509.25149`, `nvfp4`, `mxfp4`, and
`nvfp4_four_over_six` apply SR exclusively to gradients (`dY`) and RTN to activations (`lhs_fwd`) and weights
(`rhs_fwd`), while `nvfp4_quartet_ii` applies `MsEdenQuantizer` + `RHTConfig(128)` to both operands of `grad_lhs` and
`grad_rhs` per `arXiv:2601.22813`.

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
   - dot_general requires len(lhs_batch) == len(rhs_batch); batch dims -> B_flat, free dims -> M_flat / N_flat,
     contracting dims -> K_flat (compute.linear uses batch_dims=((), ()), folding leading dims of x into M_flat, B_flat=1).
   - Normalize negative `dimension_numbers` axes and run all input/dtype/Policy/hardware validations first; then if any
     of B_flat, M_flat, N_flat, or K_flat satisfies `type(d) is int and d == 0`, short-circuit to zeros of output shape.
   |
   v
[2. Contracting-axis alignment]
   - hw_contract_align = 16 (native xla_fp8), 32 (native scaled_matmul), or 1 (emulated / high_precision)
   - req_div = lcm(lhs.contracting_multiple, rhs.contracting_multiple, rht.block_size or 1, hw_contract_align)
   - If K_flat is a symbolic jax.export dimension: raise ValueError (contracting dims must be concrete).
   - If K_flat % req_div != 0:
       if policy.pad_contracting: zero-pad K_flat on lhs_canon & rhs_canon to ceil(K_flat / req_div) * req_div
       else: raise ComputeCompatibilityError(backend, gemm, reason="contracting dim not divisible ...")
   - Free axes (M_flat / N_flat) are NEVER padded here (Block2D non-divisible free axes raise ComputeCompatibilityError).
     XLA pads them for the hardware kernel and slices the output back (see "Measured lowering" in §5).
   |
   v
[3. Optional symmetric contracting-axis RHT]
   - If gemm.rht is not None: apply shared random signs s (from k_rht) then Sylvester H_d to axis -1 of both operands
   |
   v
[4. Per-operand quantization (or zero-copy frozen QArray validation)]
   - Quantize lhs_canon (k_sr_lhs, ctx) and rhs_canon (k_sr_rhs, ctx) -> unpacked QArray
   |
   v
[5. Deterministic backend execution (native xla_fp8 / scaled_matmul | emulated | high_precision)]
   - Output (B_flat, M_flat, N_flat) -> reshape/unpermute back to standard lax.dot_general output shape
```

- **`compute.dot_general(lhs, rhs, dimension_numbers, *, policy, backend="native", vmap_axes="coalesce", precision=None, preferred_element_type=None, key=None, shard_axes=None, out_sharding=None, require_hardware=False)`:**
  Canonical low-level entry point. Floating `Array` inputs must have dtype in `{bfloat16, float16, float32}` (rejecting
  `float64`, `complex*`, integers, and raw `float8_*`/`float4_*` arrays with `TypeError`; pass pre-quantized operands as
  unpacked `QArray`s). `preferred_element_type` defaults to `jnp.result_type(lhs_float_dtype, rhs_float_dtype)`, where
  `*_float_dtype` is `jnp.dtype(op.compute_dtype)` for a `QArray` and `op.dtype` for a floating `Array`. Raises
  `TypeError` if `precision is not None` alongside any non-`HIGH_PRECISION` pass in `Policy` (permitted only when all
  passes are `HIGH_PRECISION`) or if a `FakeQuantized` node is passed. Raises `ValueError` if `backend == "emulated"`
  and `require_hardware=True`, or if `vmap_axes not in {"coalesce", "independent"}`. `vmap_axes` is a runtime execution
  argument strictly outside `Policy` (never persisted in `Policy.to_dict()` / `.fingerprint()`) and is honored
  identically by both `backend="native"` and `backend="emulated"` (Technical Plan §6). Symbolic `jax.export` batch/free
  dims (`"B"`) are supported on forward-only deterministic RTN `fprop` with concrete contracting dims (symbolic
  contracting dims or symbolic stochastic shapes fail closed with `ValueError`). `out_sharding` mirrors
  `jax.lax.dot_general` for `AxisType.Explicit` meshes (rejected if no explicit mesh axes are active).
- **`compute.linear(x, weight, bias=None, *, policy, backend="native", vmap_axes="coalesce", preferred_element_type=None, key=None, shard_axes=None, out_sharding=None, require_hardware=False)`:**
  Explicit `(activation, weight)` entry point matching Equinox/`meristax` `weight: (out_features, in_features)` and
  `x: (..., in_features)`. Flattens leading free dims of `x` into `M_flat` with `B_flat = 1` (single Tensor Core GEMM
  with `dimension_numbers=(((-1,), (-1,)), ((), ()))`), validates optional `bias` (real floating scalar or 1D shape
  `(out_features,)`), adds `y + bias.astype(y.dtype)` without upcasting `y`, and binds `lhs -> x`, `rhs -> weight`.
- **`compute.einsum(subscripts, lhs, rhs, *, policy, backend="native", vmap_axes="coalesce", preferred_element_type=None, key=None, shard_axes=None, out_sharding=None, require_hardware=False)`:**
  Strictly 2-operand contraction parser supporting explicit `"->"` and implicit output indices plus ellipsis `"..."`:
  - When `"..."` appears in both operands, both operands must have equal ellipsis rank and matching ellipsis dimensions
    (no size-1 broadcasting); ellipsis axes map to `batch_dims` when `"..."` appears in the output (explicitly or
    implicitly) and to `contracting_dims` when omitted from explicit `"->"` (e.g., `"...k,...k->"`).
  - When `"..."` appears in one operand only, `"..."` must appear in the output (mapping to free dimensions of that
    operand, e.g., `"...k,nk->...n"`); omitting a one-sided `"..."` from the output (e.g., `"...k,nk->n"`) is a
    single-operand sum reduction and raises `ValueError`.
  - Rejects unary, `>= 3` operands, repeated indices within a single operand (trace/diagonal), single-operand sum
    reductions (`"ij,jk->k"`), and 0-contracting-axis outer products with `ValueError`, lowering 1-to-1 to `dot_general`
    \+ optional output transpose.

### 5. Two-Backend Dispatch, `capabilities()`, and `explain_policy()`

Execution `backend` is strictly separated from `Policy` and takes two explicit values (`"native"` | `"emulated"`).
`"native"` **never falls back to `"emulated"`**; `classify_gemm_operands(lhs, rhs, backend) -> GemmClassification` (in
`_policy.py`, accepting `HighPrecisionPass | OperandQuantizer | Encoding` descriptors) maps each GEMM statically:

| GEMM Operand Pair `(lhs, rhs)`                                                                                                                                                                                                                                                                                                                                                                                                     | `backend="native"` Lowering                                                                                                                                                                                                                                                                                           | `backend="emulated"` Lowering                                                                                                       |
| :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------- |
| Both `HIGH_PRECISION`                                                                                                                                                                                                                                                                                                                                                                                                              | `lax.dot_general` in `preferred_element_type`                                                                                                                                                                                                                                                                         | `lax.dot_general` in `preferred_element_type`                                                                                       |
| **FP8 pair:** both symmetric `fp8_e4m3fn \| fp8_e5m2` (excluding `e5m2 × e5m2`), `rounding != "floor"`, each with 1-level `Tensor \| Channel` `float32` scale where `reduce_axes is None` or `(set(reduce_axes) <= {-3, -2, -1} and -1 in reduce_axes)`                                                                                                                                                                            | **`xla_fp8`:** native FP8 `lax.dot_general(..., preferred_element_type=jnp.float32)`, unconditional `jnp.swapaxes(s_rhs, -2, -1)` (covering `(1, 1, 1)`, `(B_flat, 1, 1)`, `(B_flat, N_flat, 1)`, and `(1, N_flat, 1)` uniformly), outer-axis FP32 epilogue `(out * s_lhs) * s_rhs`, cast to `preferred_element_type` | Integer-ALU `FloatFormat` dequantize -> FP32 `lax.dot_general(Precision.HIGHEST)` -> cast                                           |
| **MXFP8 pair:** both symmetric `fp8_e4m3fn \| fp8_e5m2` (excluding `e5m2 × e5m2`), `Block(-1, 32, reduce_axes=())`, `float8_e8m0fnu`, 1-level.<br>**NVFP4 pair:** both symmetric `fp4_e2m1fn`, `Block(-1, 16, reduce_axes=()) \| Block2D((-2, -1) \| (-1, -2), (16, 16))`, `float8_e4m3fn` + `Tensor()` FP32, 2-level.<br>**MXFP4 pair:** both symmetric `fp4_e2m1fn`, `Block(-1, 32, reduce_axes=())`, `float8_e8m0fnu`, 1-level. | **`scaled_matmul`:** expand any `Block2D` scales along non-contracting axis (`jnp.repeat(..., 16, axis=-2)`), call `jax.nn.scaled_matmul(q_lhs, q_rhs, s_lhs, s_rhs, preferred_element_type=jnp.float32)`, multiply `(out * gs_lhs) * gs_rhs` in FP32 (squeezing `(1, 1, 1)`), then cast to `preferred_element_type`  | Integer-ALU `FloatFormat` + DAZ/FTZ-safe `_decode_e8m0_scale_parts` dequantize -> FP32 `lax.dot_general(Precision.HIGHEST)` -> cast |
| Any other pair (cross-family mismatches like `mxfp8 × nvfp4`, `e5m2 × e5m2`, `rounding="floor"`, single-operand `HIGH_PRECISION` `W4A16`, DeepSeek `128x128` FP32 blocks, `int4`/`int8`/`nf4`, asymmetric `zero_point`, `CodebookFormat`)                                                                                                                                                                                          | **Raises `ComputeCompatibilityError`** at trace time                                                                                                                                                                                                                                                                  | Integer-ALU `numerics` quantize + dequantize -> FP32 `lax.dot_general(Precision.HIGHEST)` -> cast                                   |

- **Native RTN fast path with unconditional decode-only barrier (`QuantizeContext` & `numerics._quantize_raw`):** On
  `backend="native"` RTN paths for `FloatFormat`s, `ctx.quantize` and
  `numerics._quantize_raw(..., native_float_rtn=True)` emit clamped native casts (`FloatFormat.encode`) rather than
  Design 01's `uint32` integer-ALU emulation path so XLA emits hardware `cvt.rn.satfinite` instructions. Every
  `FloatFormat` decode edge (`ctx.decode` and narrow float `scale` widening in `numerics._reshape_params_for_view` under
  `native_float_rtn=True`) unconditionally emits `jax.lax.optimization_barrier(codes).astype(jnp.float32)` (mirroring
  `auxinax`'s `_widen_scale_f32`). Because hot GEMM operands (`fp8_*`, `mxfp8`, `mxfp4`, and `nvfp4` FP4 `values`) never
  call `ctx.decode`, hot GEMM paths carry no barrier, except one-row `xla_fp8` products, while `1/16`-sized `s_block`
  widening and `FourOverSixQuantizer`/`MsEdenQuantizer` probes stay protected on every XLA build without running runtime
  cast-elision canaries during tracing.
- **Symbolic-safe barrier on one-row `xla_fp8` products:** Evaluated independently per canonical GEMM (`fprop`,
  `grad_lhs`, `grad_rhs`), the `xla_fp8` executor applies `jax.lax.optimization_barrier` to the codes of both operands
  whenever `type(M_flat) is not int or M_flat == 1 or type(N_flat) is not int or N_flat == 1`, and only then. Without
  it, `jax` before `0.12.1` drops the FP8 rounding of the other operand on one-row products ("Measured lowering" below).
  Treating non-integer symbolic `jax.export` dimensions conservatively keeps `jax.export` safe with zero `jax`
  version-string parsing, while larger concrete products (`M_flat > 1` and `N_flat > 1`) stay unbarriered and avoid the
  barrier overhead measured on `RTX 4080`.
- **Unified `jax>=0.11.2` minimum dependency:** On `jax==0.11.1`, `jax.nn.scaled_matmul` raises `AssertionError` when a
  `jax.vmap` maps only one operand (as happens around every Meristax model). Rather than adding a runtime version guard,
  `lignax v0.3.0` raises its package floor in `pyproject.toml` from `jax>=0.11.1` to `jax>=0.11.2` (aligned across
  `lignax 0.3.0`, `meristax 3.0.0`, and `auxinax 3.0.0`).
- **`capabilities(device=None) -> Capabilities`:** Frozen host-only diagnostic dataclass with `.to_dict()`, reporting
  pure host metadata (`platform`, `device_kind`, `compute_capability` such as `(8, 9)`, `(9, 0)`, `(10, 0)`, or `None`
  on non-CUDA, `jax_version`, `ml_dtypes_version`) plus four probed hardware GEMM flags (`native_fp8: bool`,
  `native_scaled_matmul_mxfp8: bool`, `native_scaled_matmul_nvfp4: bool`, `native_scaled_matmul_mxfp4: bool`).
  - **Lazy per-lowering probe mechanics & `jax.ensure_compile_time_eval`:** `capabilities()` is never invoked at import
    time or during default `require_hardware=False` tracing (keeping `jax.eval_shape` and cross-platform `jax.export`
    100% probe-free; exporting a `scaled_matmul` pass for CUDA also requires
    `disabled_checks=[jax.export.DisabledSafetyCheck.custom_call("__op$block_scaled_dot")]`, because JAX gives this
    custom call no compatibility guarantee). Probes are memoized per
    `(platform, device_kind, compute_capability, jax_version, xla_flags)` with internal
    `_probe_fn(kind, device) -> bool` and `_clear_capabilities_cache()` test seams. Non-CUDA platforms report all four
    GPU flags `False` in $O(1)$ without compiling HLO. On CUDA GPUs, probes compile inside
    `with jax.ensure_compile_time_eval():`—safe whether invoked eagerly or inside cold `@jax.jit`: a `(64, 64)` FP8
    `dot_general` (`sm_89+`, matching `"__cublas$lt$matmul$f8"`) and per-format `(1, 128, 128)` `scaled_matmul` calls
    (`sm_100+`, exceeding cuDNN's `128×4` scale-factor tile minimum, matching `"__cudnn$blockScaledDot"`; the software
    fallback shows as a plain `"__cublas$lt$matmul"` on `float32`). The FP8 probe compiles with
    `compiler_options={"xla_gpu_enable_triton_gemm": False}`: XLA times its kernels, and on `H100` and `B200` it
    otherwise picks a Triton kernel for such small products, so the probe would report no native FP8. Under
    `require_hardware=True`, each active/traced non-`HIGH_PRECISION` pass runs only its single required probe.
  - **Target-device resolution for `require_hardware=True`:** Ops resolve the target device in order: active operand
    device/sharding (`NamedSharding` concrete mesh devices or concrete `Array.devices()`) ->
    `jax.config.jax_default_device` -> `jax.devices()[0]` (failing closed with `ComputeCompatibilityError` if no
    concrete device runtime exists; callers using `jax.jit(..., backend="cpu")` on a GPU host should pair with
    `jax.default_device(cpu)`).
- **`explain_policy(policy, lhs, rhs, dimension_numbers=(((-1,), (-1,)), ((), ())), *, backend="native", capabilities=None) -> PolicyExplanation`:**
  Pure-Python zero-allocation static analyzer accepting `lhs` and `rhs` as shape tuples, `Array`s, `ShapeDtypeStruct`s,
  or unpacked `QArray`s (defaulting `dimension_numbers` to `compute.linear`'s `(((-1,), (-1,)), ((), ()))`, and
  accepting an optional `Capabilities` override for AOT cross-target validation). Returns a frozen host-only
  `PolicyExplanation(backend, fprop, grad_lhs, grad_rhs, compatible, errors)` dataclass with `.to_dict()` and
  human-readable `__str__` (matching `PlanReport.__str__`), where each pass is a
  `GemmExplanation(gemm, canonical_lhs_shape, canonical_rhs_shape, contracting_pad, free_axis_aligned, lowering, hardware_native, error)`
  with `.to_dict()`, `lowering in {"xla_fp8", "scaled_matmul", "high_precision", "emulated", "skipped", "unsupported"}`,
  and `hardware_native: bool | None` (`None` when `capabilities is None`, guaranteeing zero probe compilation).

#### Measured lowering

The compiled HLO, the results and the times of small test programs were checked on `RTX 4080` (`sm_89`), `H100`
(`sm_90`) and `B200` (`sm_100`) with `jax==0.11.2` and `0.12.1`, on `H100` and `B200` also with `0.11.1`, and on `B200`
also with `0.12.0`. The programs quantize as `fp8_tensorwise`, `fp8_rowwise`, `mxfp8` and `mxfp4` do, but always round
to nearest. `nvfp4` is simplified to 1D blocks on both operands, without RHT.

- **`fp8_rowwise` lowers natively.** The outer-axis epilogue does not disturb the FP8 GEMM: products as large as those
  of a ViT contain one `__cublas$lt$matmul$f8`, like `fp8_tensorwise`. The result differs from the exact product of the
  same codes by at most `7.4e-4` (relative norm) on `RTX 4080` and `H100`, and `1e-7` on `B200`. Comparisons with
  `emulated` on `sm_89` and `sm_90` therefore need a tolerance on the norm, not on each element.
- **Free axes need no alignment by the caller.** XLA pads `M`, `N` and `K` to multiples of 16 for `cublasLt` and slices
  the output back, so `M = 1576` runs as `1584`. For cuDNN block-scaled GEMMs it pads `M` and `N` to multiples of 128
  (`1576` to `1664`). Results were correct for all 26 shapes tried with FP8 (`M` from 2 to 1600, and `N` and `K` that
  are not multiples of 16) and all 17 with block scales.
- **XLA's autotuner chooses the kernel.** On `H100` and `B200`, small FP8 products run in a Triton kernel instead of
  `cublasLt`: mostly those with up to 16 rows, square ones up to `512 x 512`, and on `B200` some with `M = 1576` and `N`
  near 1000. A test or probe must not expect `__cublas$lt$matmul$f8` there unless it compiles with
  `xla_gpu_enable_triton_gemm=False`.
- **Products with a one-row operand lose part of the FP8 rounding before `jax 0.12.1`.** With `M = 1` or `N = 1` XLA
  emits no GEMM, and on `0.11.1`, `0.11.2` and `0.12.0` it removes the FP8 cast of the other operand (for `M = 1`, the
  weight). The result then differs from the quantized product by about 3%. On `0.12.1` the rounding is kept.
  `jax.lax.optimization_barrier` on the codes restores the rounding, also on `0.12.1`, where it is not needed. No
  measured product with `M > 1` and `N > 1` loses the rounding, for `K` down to `1`. At `M = 1576` a barrier does not
  change the compiled program on `H100` and `B200`, but `fp8_rowwise` took 6 to 10% longer on `RTX 4080`. The barrier
  therefore depends on the shape. Under a `jax.vmap` over single tokens, the products with a barrier still compile to
  one FP8 GEMM, as fast as without it (`RTX 4080`, `0.11.2` and `0.12.1`).
- **`mxfp4` needs `jax>=0.12.1`.** On `B200`, `mxfp8` (also with its `fp8_e5m2` gradients) and `nvfp4` lower to
  `__cudnn$blockScaledDot` on all four versions, `mxfp4` only on `0.12.1`. On the older ones it runs as a `float32` GEMM
  without a warning, as all three formats do on `RTX 4080` and `H100`.
- **Blackwell needs a recent cuBLAS.** With the `jax[cuda12]` wheels (cuBLAS 12.9), every program on `B200` logged that
  cuBLAS before 13.2 can silently corrupt data when kernels run concurrently. No wrong result showed here. Use wheels
  with cuBLAS 13.2 or later there; none were tested.

Forward pass and both gradients of one linear layer (`B = 8`, `T = 197`, `768 -> 3072`, `bfloat16`) inside
`jax.vmap(model)`, with contracting axes padded as in §4, on `jax==0.12.1`, as the fastest run in milliseconds:

| Policy            | Calls to `compute.linear`                 |    `RTX 4080` |     `H100` | `B200` | Temporary memory (`B200`) |
| :---------------- | :---------------------------------------- | ------------: | ---------: | -----: | ------------------------: |
| none (`bfloat16`) | one matrix `(B * T, K)`                   |          0.29 |       0.13 |   0.10 |                    41 MiB |
| `fp8_rowwise`     | one per token, `jax.vmap(layer)`          | out of memory |       11.2 |    7.5 |                  14.0 GiB |
| `fp8_rowwise`     | one per image, `(T, K)` (`_call_batched`) |          0.40 |       0.27 |   0.19 |                   115 MiB |
| `fp8_rowwise`     | one matrix `(B * T, K)`                   |          0.24 |       0.24 |   0.18 |                    51 MiB |
| `mxfp8`           | one per token, `jax.vmap(layer)`          |    not native | not native |    9.2 |                  14.1 GiB |
| `mxfp8`           | one per image, `(T, K)` (`_call_batched`) |    not native | not native |   0.22 |                   111 MiB |
| `mxfp8`           | one matrix `(B * T, K)`                   |    not native | not native |   0.19 |                    52 MiB |

- **Per token, the layer loses its native `wgrad`.** For FP8, XLA merges the vmapped `fprop` and `grad_lhs` into one
  native GEMM each; for block scales it runs both as 1,576 GEMMs. The per-token `wgrad` is a sum of 1,576 outer
  products, and contracting padding (1 to 16 for `xla_fp8`, 32 for `scaled_matmul`) turns it into 1,576 GEMMs whose
  outputs take 14 GiB. With `Channel` scales it is not even rounded, because each row holds one element.
- **Per image, all three GEMMs are native.** Without a batch-coalescing primitive, `wgrad` runs as a batch of `B` GEMMs,
  with `T = 197` padded to 208 for FP8 and to 224 for block scales, whose other two GEMMs also run as batches. One
  matrix for all images needs at most half the memory and usually less time (clearly on `RTX 4080`, within the noise on
  `B200`); `lignax.compute` closes this gap directly inside `jax.vmap(model)` via `_prim.py`'s `vmap_axes="coalesce"`
  batchers (Technical Plan §6).
- **FP8 gives little or no speedup for a layer of this size.** Per image it is slower than `bfloat16` on all three GPUs.
  An isolated `8192 x 8192 x 8192` `fp8_rowwise` product is faster on `RTX 4080` (10.5 ms to 7.0 ms) and `H100` (1.57 ms
  to 1.20 ms); on `B200` the runs do not settle it. The fastest times varied by up to a factor of 3 between runs on
  `B200` and 1.5 on `H100`, so small differences in the table mean nothing.

### 6. Unified `@jax.custom_jvp`, `jax.vmap` Batch Coalescing, Residual Selection, Frozen `QArray`s, and Multi-GPU Sharding

```text
                dot_general(lhs, rhs, ..., vmap_axes="coalesce", key, out_sharding)
                                                 |
        [Validate inputs, stop_gradient(QArray/key), wrap in auto_axes if AxisType.Explicit]
                                                 |
                                                 v
         _execute_dot_jvp(static_cfg, lhs_s, rhs_s, key_s)   [.defjvp(_jvp, symbolic_zeros=True)]
          |
          +--> _jvp(static_cfg, (lhs, rhs, key), (t_lhs, t_rhs, _t_key)):
          |      - Compute lhs_pert / rhs_pert from non-SymbolicZero tangent leaves
          |      - Bind compute_fprop_p (primal forward GEMM; returns y, plus optional x_q iff static_cfg.cache_lhs_xq and rhs_pert)
          |        * static_cfg.cache_lhs_xq is disabled statically when vmap_axes == "coalesce" on outer-scaled formats
          |      - Bind compute_dgrad_adjoint_p(t_lhs, rhs, key) iff lhs_pert (linear in t_lhs; 0-extra-byte W or compact QArray)
          |      - Bind compute_wgrad_adjoint_p(t_rhs, x_q_or_lhs, key) iff rhs_pert (linear in t_rhs; skipped for frozen QArray / stop_gradient W!)
          |      - Sub-byte residual leaves widened to whole bytes before binding and narrowed inside transpose (CUDA lax.scan safety)
          |
          +--> _prim.py fancy_primitive_batchers (vmap_axes="coalesce" | "independent", native & emulated):
          |      - Coalesce iff vmap_axes == "coalesce", mapped lhs, unmapped rhs, unmapped key (mapped key -> ValueError; both mapped -> independent)
          |      - compute_fprop_p & grad_lhs transpose: per-example (B, 1, 1) outer scales + Block2D T-padding -> ONE (1, B * T_pad, K) GEMM -> FP32 epilogue
          |      - compute_wgrad_adjoint_p transpose under grad(vmap(f)): ONE coalesced (N, B * T) @ (B * T, K) GEMM (zero (B, N, K) FP32 buffer!)
          |      - vmap(grad(f)): transpose binds compute_fprop_p(grad_rhs) first, then both operands are mapped -> exact per-example (B, N, K)
          |      - Composes with nested vmap (coalesced_batch_dims), jax.checkpoint, spmd_axis_name, and symbolic "B"
          |
          +--> Fail-closed unsupported AD:
                 - Forward-mode jvp / jacfwd: compute_{dgrad,wgrad}_adjoint_p def_impl & MLIR lowering raise TypeError
                 - Second-order grad(grad(...)): compute_fprop_p registers no JVP rule -> NotImplementedError across all backends
```

- **Unified `@jax.custom_jvp` + three minimal internal primitives (`_prim.py`, Sub-tier 3), zero
  `float8_e8m0fnu`/`int4`/`key` cotangent crashes, and full `vmap`/`lax.scan`/`checkpoint` compatibility:** One
  module-level `@functools.partial(jax.custom_jvp, nondiff_argnums=(0,))` function (`_execute_dot_jvp`) registered via
  `.defjvp(_jvp, symbolic_zeros=True)` in `_ops.py` handles all `(Array | QArray) × (Array | QArray)` combinations
  uniformly while delegating execution and batching to three internal JAX primitives quarantined in `_prim.py`:

  1. `compute_fprop_p`: primal forward GEMM (and the transposed `grad_lhs` / unbatched `grad_rhs` execution primitive).
     Intentionally registers no JVP rule so second-order `grad(grad(...))` fails closed with `NotImplementedError`
     uniformly across all backends (`xla_fp8`, `scaled_matmul`, `emulated`, `high_precision`).
  1. `compute_dgrad_adjoint_p`: linear-only forward placeholder in `t_lhs` closing over primal `rhs` and `key`. Its
     `def_impl` and MLIR lowering raise `TypeError` (failing closed on `jax.jvp`/`jacfwd`), while its
     `ad.primitive_transposes` rule short-circuits `ad.Zero` cotangents and routes `(ct_y, rhs, key)` through
     `compute_fprop_p` configured for `grad_lhs`.
  1. `compute_wgrad_adjoint_p`: linear-only forward placeholder in `t_rhs` closing over primal `x_q_or_lhs` and `key`.
     Its `def_impl` and MLIR lowering raise `TypeError`, while its `ad.primitive_transposes` rule runs ONE coalesced
     `(N, B * T) @ (B * T, K)` GEMM when batched with unmapped `t_rhs` (`grad(vmap(f))`) or routes `(ct_y, lhs, key)`
     through `compute_fprop_p` configured for `grad_rhs` (so `vmap(grad(f))` batches both mapped operands into exact
     per-example `(B, N, K)` gradients).

  Frozen `QArray` and `key` leaves are wrapped in `jax.lax.stop_gradient` *outside* `_execute_dot_jvp` and passed as
  explicit positional arguments (never closing over traced `QArray`s). Inside `_jvp`, checking non-`SymbolicZero`
  tangent leaves omits `compute_wgrad_adjoint_p` (and activation residual saving) whenever `rhs` is a frozen `QArray` or
  `stop_gradient` float weight, and omits `compute_dgrad_adjoint_p` whenever `lhs` is unperturbed—eliminating
  `float8_e8m0fnu`/`int4`/`key` cotangent crashes and cutting backward GEMM FLOPs by 50% on frozen-weight LoRA/QLoRA.

- **`jax.vmap` batch coalescing (`vmap_axes="coalesce" | "independent"`, honored identically by `"native"` and
  `"emulated"`):** Registered via JAX's `fancy_primitive_batchers` on the three primitives in `_prim.py`:

  - *Coalescing trigger & fail-closed boundaries:* Coalescing activates when `vmap_axes == "coalesce"`, `lhs` is mapped
    (`lhs_bdim is not None`), `rhs` is unmapped (`rhs_bdim is None`), and `key` is unmapped (`key_bdim is None`).
    Passing a mapped `key` (`key_bdim is not None`) under `vmap_axes="coalesce"` raises `ValueError` (directing callers
    to pass an unmapped step key outside `jax.vmap` or set `vmap_axes="independent"`). When both operands are mapped
    (`lhs_bdim is not None and rhs_bdim is not None`) or `vmap_axes == "independent"`, primitives dispatch as
    independent batched GEMMs (preserving per-example weights and `vmap(grad(f))`).
  - *Lane-independent per-example outer scaling:* Under `vmap_axes="coalesce"`, `fprop` and `dgrad` compute per-example
    `(B, 1, 1)` `Tensor()` or NVFP4 `global_scale` factors (preserving bit-identical per-example quantization regardless
    of batch size `B`), flatten quantized codes and micro-scales into one `(1, B * T_pad, K)` hardware GEMM, and apply
    `(B, 1, 1)` outer scales in the `(B, T, N)` FP32 epilogue. In `wgrad`, `grad(vmap(f))` executes one coalesced
    `(N, B * T) @ (B * T, K)` GEMM directly into `(N, K)` with zero `(B, N, K)` FP32 temporary buffer allocation.
  - *`Block2D` non-divisible `T` padding:* Whenever a per-example operand uses `Block2D` along `T` and `T % 16 != 0`
    (e.g., ViT `T = 197, 261, 1214`), per-example `T` is zero-padded to `T_pad = ceil(T / 16) * 16` before coalescing
    into `(1, B * T_pad, K)`, discarding padded rows after `fprop`/`dgrad` (with padded rows contributing zero to
    `wgrad`).
  - *Composition:* Nested `jax.vmap` threads `coalesced_batch_dims` recursively; `axis_data.spmd_axis_name` is
    preserved; symbolic `jax.export` batch dimensions `"B"` flow through `fprop` without `int` assertions; and
    `grad(vmap(checkpoint(f)))` composes cleanly because `defjvp` traces the unbatched body into the checkpoint jaxpr
    before `fancy_primitive_batchers` and `ad.primitive_transposes` execute.

- **Frozen `QArray` vs. `Policy` rules & zero `export_ops` leakage:**

  - *Precedence:* A frozen `QArray` supplies its own `q_array.encoding` directly in `fprop` (bypassing
    `policy.fprop.{lhs,rhs}` re-quantization; if `policy.fprop` or that operand slot is `HIGH_PRECISION`, `q_array`
    dequantizes via `numerics.dequantize` to `preferred_element_type`). Under `backend="native"`, the resulting
    `(lhs_descriptor, rhs_descriptor)` pair is validated by `classify_gemm_operands` (so an `int4` `QArray` fails closed
    under `backend="native"` and runs via `numerics.dequantize` under `backend="emulated"`).
  - *Orientation & padding:* On `backend="emulated"`, frozen `QArray`s **always** dequantize via
    `numerics.dequantize(q.values, q.scale, q.zero_point, encoding=q.encoding, out_dtype=jnp.float32, global_scale=q.global_scale)`
    **before** canonicalization and float zero-padding (handling arbitrary orientations, asymmetric `zero_point`, and
    `CodebookFormat`/`NF4` uniformly with zero quantized-domain padding). On `backend="native"`, `QArray` granularity
    axes are validated *after* mapping through `dimension_numbers` (permuting `scale` in lockstep with `values`) so
    canonical `(B_flat, Free, Contracting)` orientation holds (`Block` along contracting axis, `Channel`/`Tensor`
    reducing `-1`, `Block2D` spanning `(Free, Contracting)`—else `ComputeCompatibilityError`). Under
    `pad_contracting=True` on `"native"`, whenever `K_flat % req_div != 0` (requiring `K_flat` divisible by the
    `QArray`'s own block size), symmetric `FloatFormat` `values` are zero-padded along contracting `-1`,
    `Tensor`/`Channel` `scale` stays unpadded, and added `Block`/`Block2D` scale blocks are padded with `1.0`
    (`float8_e4m3fn`/`float32`) or `0x00` (`float8_e8m0fnu`).
  - *RHT & positional-role-symmetric backward handling:* Online RHT on any pass consuming a frozen `QArray` raises
    `ComputeCompatibilityError`. RHT signs are drawn per call from `k_rht`, while a frozen `QArray` holds codes in the
    one basis it was quantized in, so the two bases would not match. Callers that want a rotated frozen weight apply a
    fixed, sign-free $H_d$ themselves: they quantize $W H_d$ once, record the rotation in their own layer, and pass
    $x H_d$ with `rht=None`. When differentiating with respect to the floating peer operand (`grad_lhs` when `rhs` is a
    `QArray`, or identically `grad_rhs` when `lhs` is a `QArray`): transposition-invariant `QArray`s (`Tensor` or square
    `Block2D`) transpose `values` and `scale` across `(Free, Contracting)` without dequantizing; non-invariant `QArray`s
    (`Block(-1, b)`, `Channel`) raise `ComputeCompatibilityError` under `qarray_bwd="error"`, or dequantize via
    `numerics.dequantize` and run that backward GEMM in `preferred_element_type` (both `dY` and peer in high precision)
    under `qarray_bwd="dequantize_hp"`.
  - *Zero `export_ops` leakage:* Every internal `QArray` dequantization calls `numerics.dequantize` directly, never
    `QArray.dequantize()`, preserving isolation under `export_ops.lowering_context(mode="qdq" | "plain_onnx")`.

- **FSDP-safe backward residual policy & static `cache_lhs_xq` rule:** Frozen `QArray`s are retained compactly as primal
  operands to `compute_dgrad_adjoint_p` / `compute_wgrad_adjoint_p` (never dequantized to BF16). For trainable float
  weights `W`, `params.w` is already live in HBM across `value_and_grad`, so `compute_dgrad_adjoint_p` retains the
  0-extra-byte `W` reference (FSDP-safe, avoiding `+0.5–1 B/param` `w_q` accumulation across uncheckpointed layers). For
  transient float activations `x` (when `rhs_pert` is `True`), `compute_wgrad_adjoint_p` saves quantized `x_q` when
  static `cache_lhs_xq` holds: `not lhs_is_qarray`, `fprop is not HIGH_PRECISION`, `fprop.lhs is not HIGH_PRECISION`,
  `grad_rhs is not HIGH_PRECISION`, **both** `fprop.rht is None` and `grad_rhs.rht is None`,
  `fprop.lhs == grad_rhs.rhs`, `not fprop.lhs.requires_key`, `isinstance(fprop.lhs.encoding.format, FloatFormat)`,
  `fprop.lhs.encoding.scales[0].symmetric`, `fprop.lhs.encoding` is `Tensor(reduce_axes=None)` or square `Block2D` with
  unpadded `K_flat` in `fprop`, **and** `not (vmap_axes == "coalesce" and _has_outer_scale(fprop.lhs.encoding))` (where
  `_has_outer_scale` is `True` for `Tensor(reduce_axes=None)` or 2-level NVFP4 `global_scale`). Because `defjvp` traces
  the unbatched body *before* `fancy_primitive_batchers` runs (and inside `jax.checkpoint` with no `BatchTracer`),
  disabling `cache_lhs_xq` statically in `defjvp` on coalesced outer-scaled formats keeps `compute_fprop_p`
  single-output and lets coalesced `wgrad` quantize `lhs` once across `(B * T, K)` with one global outer scale and one
  GEMM (on `vmap_axes="independent"`, `cache_lhs_xq` remains active on `fp8_tensorwise`, halving activation residual
  HBM). In `grad_rhs`, cached `x_q` reuses the same pre-quantized `QArray` execution path as transposition-invariant
  frozen `QArray` `lhs` (`numerics.dequantize(..., out_dtype=jnp.float32)` before transpose and float zero-padding on
  `backend="emulated"`; quantized-domain `pad_contracting` zero-padding and safe unit-scale padding for square `Block2D`
  along contracting `-1` on `backend="native"`). A sub-byte residual leaf (`values` or `zero_point`) whose bits do not
  fill whole bytes is widened to the whole-byte dtype that `gptq` uses (`int4 -> int8`,
  `float4_e2m1fn -> float8_e4m3fn`) before binding into the adjoint primitive and narrowed again inside transpose,
  because `lax.scan` stacks residuals and XLA cannot compile such a scan on CUDA.

- **Two-domain PRNG splitting, `AxisType.Explicit`, & 4-role `ShardAxes`:**

  - Derive 9 disjoint domain-tagged subkeys per call
    (`{fprop: 0, grad_lhs: 1, grad_rhs: 2} × {lhs_sr: 0, rhs_sr: 1, rht: 2}`) using deterministic `jax.random.fold_in`
    (failing closed with `ValueError` if any **traced/executed** GEMM pass has `gemm.requires_key == True` with
    `key=None`—so forward-only `nvfp4` inference succeeds without a key).
  - Under automatic **GSPMD** (`shard_axes=None`): never call `jax.lax.axis_index`. Under `AxisType.Auto`, internal
    Tier-1 Threefry-2x32-12 handles SR over global shapes and tile-scoped `(d,)` RHT signs are bit-identical across
    shards. Under **`AxisType.Explicit`** (`jax.sharding.get_abstract_mesh().explicit_axes` non-empty; passing both
    `out_sharding` and `shard_axes` raises `ValueError`): ops resolve `out_sharding` (inferring via `jax.eval_shape` on
    `ShapeDtypeStruct` proxies for `QArray` operands—including `einsum` post-transpose when present—which raises JAX's
    standard `ShardingTypeError` asking for `out_sharding=` whenever contracting axes are explicitly sharded) and wrap
    the outer `_execute_dot_jvp` invocation—along with optional `compute.linear` `bias` addition and `compute.einsum`
    post-transpose—in `jax.sharding.auto_axes(..., out_sharding=resolved_out_sharding)` so internal `pad_contracting`,
    RHT, and blocked-view reshapes execute safely while preserving exact explicit output and gradient shardings.
    *(Verified JAX `0.12.1` host note: on CPU host, `jax.nn.scaled_matmul` inside `auto_axes` hits an XLA CPU Shardy
    custom-call gap, while `xla_fp8`, `emulated`, and `AxisType.Auto` / manual `shard_map` `scaled_matmul` succeed;
    Blackwell CUDA `AxisType.Explicit` `scaled_matmul` is verified under Open Question 1.)*
  - Under manual **`shard_map`**: accept canonical 4-role
    `ShardAxes(batch: tuple[str, ...] = (), lhs_free: tuple[str, ...] = (), rhs_free: tuple[str, ...] = (), contract: tuple[str, ...] = ())`
    corresponding to `fprop`'s `(B, M, N, K)` coordinates, validated via private `paths._validate_axis_tuple` with
    non-empty axis checks and pairwise disjointness across all four tuples enforced in `__post_init__`. Convenience
    constructors for `compute.linear` (`B_flat = 1`, leading batch/token axes in `lhs_free`) accept `tuple[str, ...]`:
    `ShardAxes.data_parallel(dp: tuple[str, ...])`,
    `ShardAxes.column_parallel(*, tp: tuple[str, ...], dp: tuple[str, ...] = ())`, and
    `ShardAxes.row_parallel(*, tp: tuple[str, ...], dp: tuple[str, ...] = ())`.
    - *Two-domain folding (per-shard SR vs. contracting-shared RHT):* `fprop` folds SR keys over
      `(batch+lhs_free+contract, batch+rhs_free+contract)`; `grad_lhs` over
      `(batch+lhs_free+rhs_free, batch+rhs_free+contract)`; `grad_rhs` over
      `(batch+lhs_free+rhs_free, batch+lhs_free+contract)`. `k_rht` folds **only `shard_axes.batch`** (never `contract`,
      `lhs_free`, or `rhs_free`), so every contracting shard draws the exact same `(d,)` sign vector as 1-device and
      GSPMD execution with zero collectives (`K_local % d == 0` when `pad_contracting=False`).
    - *Collective-free `shard_map` scaling:* `lignax.compute` injects zero hidden `lax.pmax` collectives inside
      `shard_map`. `Block(-1, b)` and `Block2D` scales are shard-exact for divisible local extents; scales reducing over
      a sharded axis (`Tensor()`, NVFP4 `global_scale`, or `Channel((-1,))` on a sharded contracting axis) are computed
      shard-locally and multiplied in the FP32 epilogue **before** returning `y_local`, so an external caller
      `jax.lax.psum` across contracting shards remains algebraically valid and unbiased. Callers requiring globally
      reduced outer scales use GSPMD.

- **Autodiff, `vmap`, and `jax.checkpoint` boundaries:**

  - Supports reverse-mode AD (`grad`, `value_and_grad`, `vjp`) only; forward-mode `jvp`/`jacfwd` raises `TypeError` and
    second-order `grad(grad(...))` raises `NotImplementedError` consistently across all backends (`xla_fp8`,
    `scaled_matmul`, `emulated`, `high_precision`).
  - Under `jax.vmap`: with default `vmap_axes="coalesce"`, mapping `lhs` with unmapped `rhs` and unmapped `key`
    coalesces `fprop`, `dgrad`, and `wgrad` into single hardware GEMMs with per-example `(B, 1, 1)` outer scales and
    zero `(B, N, K)` FP32 `wgrad` temporary buffer allocation. `meristax` Design `06` pairs this with flat standalone
    `ComputeLinear` (`_is_batched_dispatch = True`), passing one image's `(T, K)` tokens per call so an outer
    `jax.vmap(model)` coalesces all `B` images into one `(1, B * T, K)` GEMM. Callers needing uncoalesced per-lane
    execution (or mapped per-example keys) pass `vmap_axes="independent"`, which also serves as an explicit runtime
    fallback.
  - Under `jax.checkpoint`: `@jax.custom_jvp` + `_prim.py` composes with `grad(vmap(checkpoint(f)))`,
    `jax.checkpoint_policies.nothing_saveable`, and `jax.ad_checkpoint.checkpoint_name(..., "resolved_weight")`.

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
  `convert()` time, and `Log2Format` / signed-to-unsigned QNN re-encoding have no scheduled export consumer. Designing
  unconsumed APIs risks premature contracts that must be reworked once a consumer appears.
- **Reason for Rejection:** Scope discipline and contract stability: keep Design 03 scoped strictly to low-precision
  compute primitives and track deferred items under [Future Improvements](#future-improvements) until a concrete
  consumer specifies their contract.

### Alternative 3: Pre-Building Delayed-Scaling `amax`-History Rules, `ExternalScales`, and Backward `amax(dY)` Carriers in Initial Design 03

- **Pros:** Avoids touching `lignax.compute` signatures if delayed FP8 scaling later proves faster than current scaling.
- **Cons:** Block-scaled and rowwise recipes (`mxfp8`, `nvfp4`, `fp8_rowwise`, `FourOverSixQuantizer`, `Quartet II`)
  rely exclusively on current scaling; only tensorwise FP8 considers delayed scaling. Exposing backward `amax(dY)` out
  of `@jax.custom_jvp` / `_prim.py` requires either side-effecting callbacks (breaking CUDA graphs and `auxinax`
  rollback) or a differentiable cotangent-carrier leaf (adding `vmap` summation hazards and `"quant.frozen"`
  role-classification tree plumbing) for an unverified optimization.
- **Reason for Rejection:** Premature complexity for an unverified speedup: defer delayed-scaling hooks and update rules
  until `meristax` Design `06`'s standalone ViT GPU benchmark demonstrates `>= 5%` end-to-end step-time speedup at equal
  accuracy (tracked under [Future Improvements](#future-improvements)).

### Alternative 4: Shipping `fp8_blockwise` (DeepSeek-V3 `1x128 × 128x128`), `mxfp4_quartet`, and `fp8_rowwise_gw_hp` as Built-In Presets

- **Pros:** Provides built-in single-import presets for DeepSeek-V3, Quartet v1, and TorchAO `rowwise_with_gw_hp`
  recipes.
- **Cons:** DeepSeek-V3 `fp8_blockwise` (`1x128` acts × `128x128` weights with FP32 scales) has no fast native kernel in
  pure JAX (`xla_fp8` cannot apply varying scales along contracting `K`, and `jax.nn.scaled_matmul` does not support
  FP32 block-128 scales), so advertising it as a built-in preset invites engineers into software FP32 dequantization
  without native FP8 Tensor Core lowering; `mxfp4_quartet` (`arXiv:2505.14669`) is superseded on Blackwell NVFP4 by
  `nvfp4_quartet_ii` (`arXiv:2601.22813`) while requiring separate QuEST RMS clipping and coarse 2× E8M0 EDEN scale
  workarounds; and `fp8_rowwise_gw_hp` invites combinatorial `*_gw_hp`/`*_dgrad_hp` preset proliferation.
- **Reason for Rejection:** Hardware alignment and preset hygiene: keep built-in presets targeting native hardware
  kernels (`fp8_tensorwise`, `fp8_rowwise`, `mxfp8`, `nvfp4`, plus `Provisional` `mxfp4`, `nvfp4_four_over_six`,
  `nvfp4_quartet_ii`), provide `Policy.with_high_precision(grad_rhs=True)` for high-precision `wgrad`, and verify
  DeepSeek-V3 `1x128 × 128x128` composition as a tested `emulated` documentation recipe.

### Alternative 5: Embedding Three Backend Names (`emulated`, `xla_fp8`, `scaled_matmul`) on `Policy` or Adding Hidden `backend="auto"`

- **Pros:** Surfaces explicit `xla_fp8` vs. `scaled_matmul` strings directly at call sites, or avoids choosing a backend
  with `backend="auto"`.
- **Cons:** Storing `backend` on `Policy` couples hardware-agnostic mathematical recipes (persisted in `meristax`
  `config.json["quantization"]["compute"]`) to the execution machine; separating `"xla_fp8"` and `"scaled_matmul"`
  creates invalid user pairs (`mxfp8 + xla_fp8`, `fp8_tensorwise + scaled_matmul`) and blocks hybrid per-GEMM policies
  even though the two native primitives cover mathematically disjoint encodings; and `backend="auto"` with warn-once
  fallback violates [Design 01 Alternative 5](./01-core-spine.md#alternative-5-hidden-backendauto-fallback-dispatch)
  (Lignax's fail-closed no-silent-degradation rule) by masking silent emulation regressions.
- **Reason for Rejection:** Separation of concerns and fail-closed safety: keep execution
  `backend: Literal["native", "emulated"]` and `require_hardware: bool` separate from `Policy`, mapping `"native"`
  statically per GEMM with zero fallback to `"emulated"`.

### Alternative 6: Flipping Layer-1 `lignax.presets.{mxfp8, mxfp4}` Globally to E8M0 `"ceil"` or Placing `FourOverSix` in Core Spine `spec.py` / `numerics.py`

- **Pros:** One uniform default E8M0 rounding mode across every preset, or exposing `FourOverSix` inside `QSpec.range`.
- **Cons:** OCP MX v1.0 §6.3 explicitly specifies `"floor"` exponent extraction for storage and PTQ/ONNX interchange,
  and flipping `AbsMax()` globally alters existing Design 01/02 conformance tests and
  `tests/data/v0_1_wire_reference.json` on every preset (leaking an E8M0-only JSON key onto INT8/NF4/NVFP4 specs).
  Placing `FourOverSix` in Tier-3/4 `spec.py`/`numerics.py` mutates six Core Spine and Design 02 modules (`spec`,
  `numerics`, `export_ops`, `quantizer`, `calibrate`, `__init__`) for a single `Provisional` online-compute heuristic
  (offline PTQ is already strictly generalized by Design 02's dense `calibrate.mse` / `gptq` grids) and forces
  duplicating native hardware casts vs. pure-ALU emulation.
- **Reason for Rejection:** Backward compatibility and minimal Core Spine footprint: keep
  `AbsMax(e8m0_rounding="floor")` as the Layer-1 default (omitting `"e8m0_rounding"` from JSON when `"floor"` and
  rejecting `"ceil"` on non-E8M0 encodings) while `lignax.compute.presets` select `AbsMax(e8m0_rounding="ceil")` over
  the shared `numerics.py` path, and place `FourOverSixQuantizer` on `OperandQuantizer` inside `lignax.compute` where it
  shares `QuantizeContext` with `MsEdenQuantizer`.

### Alternative 7: Including General Spatial `conv_general_dilated` and Distributed Data-Parallel Gradient Compression

- **Pros:** Covers spatial `3x3`/`7x7` convolutions and inter-rank gradient reduction compression inside one design.
- **Cons:** JAX/cuDNN exposes no block-scaled convolution primitive (`1x1` convolutions already execute as `linear`/
  `dot_general` over the channel axis), and XLA GPU FP8 convolution lowering imposes layout-dependent constraints and
  can fall back to BF16 across common channel/spatial layouts; distributed DP gradient compression belongs to step-level
  collective reducers in `auxinax` rather than per-layer matmuls.
- **Reason for Rejection:** Missing hardware primitives and library boundary separation: defer both capabilities under
  [Future Improvements](#future-improvements) until hardware kernel support and a concrete consumer exist.

### Alternative 8: Restricting `dot_general` Strictly to Float Operands or Implicitly Unpacking `QArray(packed=True)`

- **Pros:** Omitting `QArray` simplifies `@jax.custom_jvp` / `_prim.py`; implicitly unpacking `packed=True` avoids an
  explicit `unpack_tree` (Design 01's tree-wide `QArray` bit-unpacker) call.
- **Cons:** Omitting `QArray` prevents PTQ-converted FP8/MXFP8/NVFP4 checkpoints from using native Ada/Hopper/Blackwell
  Tensor Cores without full BF16 dequantization; conversely, silently unpacking `packed=True` `uint8` lanes inside inner
  matmuls allocates hidden full-weight device buffers on every call and violates QLoRA HBM budgets (whereas in-memory
  Lignax/`meristax` `QArray`s already default to `packed=False`).
- **Reason for Rejection:** Memory safety and inference throughput: support unpacked frozen `QArray` operands via
  outside-boundary `stop_gradient` isolation passed positionally to the unified module-level `@jax.custom_jvp`
  (`_ops.py` + `_prim.py`), skipped `wgrad`, direct `numerics.dequantize`, and explicit
  `qarray_bwd="error" | "dequantize_hp"`, while failing closed on `QArray(packed=True)`.

### Alternative 9: Full-Length Butterfly FWHT and Flat `partition_axes` Tuple for RHT + Stochastic Rounding

- **Pros:** Arbitrary power-of-two rotation length via a Fast Walsh-Hadamard Transform (FWHT) and a single
  `tuple[str, ...]` argument matching `lignax.resolve` (Design 01's tree-wide `QArray`/`FakeQuantized` materializer).
- **Cons:** Full-length $O(K \log K)$ butterfly loops compile into $\log_2(K)$ memory-bound elementwise stages on GPU
  (4–7 stages even for local `d in {16, 32, 64, 128}`) instead of a single BF16/FP16 Tensor Core `(d, d)` matmul for
  unnormalized `±1` $\tilde{H}_d$; and a flat `partition_axes` tuple (or 3-field `fprop`-only tuple) under 2D
  `shard_map` cannot keep RHT sign vectors identical across `lhs`/`rhs` while keeping SR independent across
  asymmetrically sharded operands and rotated backward GEMMs (`X: P("dp", "tp")`, `W: P(None, "tp")`).
- **Reason for Rejection:** Performance and distributed correctness: use local power-of-2 materialized `(d, d)`
  Sylvester matmuls (BF16/FP16 Tensor Core unnormalized $\tilde{H}_d$ on `native`, FP32 `Precision.HIGHEST` on
  `emulated`) and canonical 4-role `ShardAxes(batch, lhs_free, rhs_free, contract)` key splitting.

______________________________________________________________________

## Risks & Mitigations

- **Untrusted `Policy` JSON deserialization (`Policy.from_dict()` / `from_json()`):**
  - *Risk:* Python's `json.loads` accepts `NaN`/`Infinity` by default, and dynamic class loading for custom
    `OperandQuantizer`s would create an arbitrary code-execution surface when loading untrusted `config.json` files.
  - *Mitigation:* `Policy.from_dict()` reconstructs only a static built-in allowlist (`high_precision`, `qspec`,
    `four_over_six`, `ms_eden`, `RHTConfig`) with zero dynamic imports or `eval`, validates exact key sets and
    `schema_version == 1`, shares `spec._strict_json_loads`/`_strict_json_dumps` (`allow_nan=False`, `parse_constant`
    rejecting `NaN`/`Infinity`), and fails closed with `TypeError` on custom `OperandQuantizer` serialization.
- **Silent XLA/cuDNN software fallback and `simplify-fp-conversions` cast elision:**
  - *Risk:* `jax.nn.scaled_matmul` silently software-emulates on CPU and pre-Blackwell GPUs when
    `require_hardware=False`, and XLA's `simplify-fp-conversions` pass can elide internal `f32 -> narrow -> f32`
    round-trips (`s_block`, `FourOverSixQuantizer` probes, `MsEdenQuantizer` step 2→3) on affected XLA builds.
  - *Mitigation:* `require_hardware=True` fails closed via `ComputeCompatibilityError` using device resolution and lazy
    per-lowering compiled HLO custom-call inspection (`capabilities()`, running safely inside `jax.jit` via
    `jax.ensure_compile_time_eval()`, never invoked on default `require_hardware=False` traces);
    `QuantizeContext.decode` (and `numerics._reshape_params_for_view` under `native_float_rtn=True`) unconditionally
    guard every `"native"` `FloatFormat` decode edge with `jax.lax.optimization_barrier(codes).astype(jnp.float32)`
    while keeping hot GEMM operands unbarriered, except one-row or symbolic `xla_fp8` products (Technical Plan §5).
- **Sub-byte codes on CUDA:**
  - *Risk:* XLA cannot compile a `lax.scan` on CUDA that stacks sub-byte slices ending inside a byte (VJP residuals with
    an odd number of 4-bit codes or zero points), and before `jaxlib 0.12.1` it packs wrong `int2` codes when it fuses
    the conversion with a reduction (`backend="emulated"` with 2-bit formats). Tests on a CPU show neither.
  - *Mitigation:* Residuals take whole bytes (Technical Plan §6); block-scaled presets always fill whole bytes, and no
    preset uses a 2-bit format; `tests/test_compute_gpu.py` compares emulated 2-bit and 4-bit operands with the CPU.
- **Scalability, XLA compile time, and HBM growth (`vmap`, FSDP, `Block2D`, multi-layer SR):**
  - *Risk:* Variable input sequence lengths compile separate XLA executables per `(M, N, K)` shape; caching `w_q`
    alongside live float `params.w` would add `+0.5–1 B/param` across uncheckpointed layers and pin post-AllGather FSDP
    weights; `Block2D` `jnp.repeat` allocates a transient expanded scale tensor (`1/16` of weight elements) inside
    `scaled_matmul`; calling `compute.linear` inside unbatched `jax.vmap` (`M = 1`) inflates `pad_contracting` by
    `16×–128×` and turns `wgrad` into one GEMM per token, whose outputs needed 14 GiB for one ViT-B layer (Technical
    Plan §5); and `jax.random.bits` across equal-shaped layers can trigger $O(L)$ horizontal-fusion temporary HBM
    spikes.
  - *Mitigation:* Callers bucket variable sequence lengths before `jax.jit`; trainable float weights keep 0-extra-byte
    `W` references in backward residuals (FSDP-safe); operators wishing to avoid `Block2D`'s `1/16`-sized scale repeat
    can select 1D `Block(-1, 16)` (e.g., `nvfp4_quartet_ii`); `meristax` Design `06` pairs flat standalone
    `ComputeLinear` (`_is_batched_dispatch = True`, passing `(T, K)` per image) with `_prim.py`'s default
    `vmap_axes="coalesce"` so `grad(vmap(model))` runs single `(1, B * T, K)` GEMMs with zero `(B, N, K)` FP32 `wgrad`
    temporary buffer; internal Tier-1 `rounding._stochastic_bits_u32` uses shape-cached 12-round Weyl-premixed
    Threefry-2x32-12 upfront (gated by `compiled.memory_analysis()` on RTX 4080 and H100); and `explain_policy` surfaces
    exact padding inflation statically.
- **JAX semi-public primitive registration drift (`_prim.py`):**
  - *Risk:* `fancy_primitive_batchers` and `ad.primitive_transposes` are JAX extender APIs that can shift across minor
    JAX releases.
  - *Mitigation:* All three internal primitives and their batcher/transpose registrations are quarantined inside
    `src/lignax/compute/_prim.py` (Sub-tier 3), gated in Phase 3/4 across both `jax==0.11.2` and `0.12.1` (CPU +
    Blackwell `B200`) on `grad(vmap(checkpoint(f)))`, `vmap(grad(f))`, nested `vmap`, `spmd_axis_name`,
    `AxisType.Explicit`, symbolic `"B"` `jax.export`, frozen `int4`/`float8_e8m0fnu` `SymbolicZero` cotangents, and
    multi-layer compiled ViT HBM parity, while preserving `vmap_axes="independent"` as an explicit runtime fallback.
- **Numerical saturation, `float8_e8m0fnu` autodiff, and `Provisional` recipe evolution:**
  - *Risk:* `MsEdenQuantizer` saturates decode-only E4M3 micro-scales at `448.0` if $\gamma > 448 / 256 = 1.75$ on a
    peak block (and may emit `0.0` on tiny subnormals to preserve unbiasedness); NVFP4 RTN-rounded E4M3 micro-scales can
    round down by up to `6.25%` and clip block maxima under SR; differentiating directly with respect to a
    `float8_e8m0fnu`-scaled `QArray` silently returns `NaN` (`0xFF`) scale cotangents because `float8_e8m0fnu` lacks a
    zero codepoint; and `Provisional` presets (`mxfp4`, `nvfp4_four_over_six`, `nvfp4_quartet_ii`) may refine defaults
    across `0.x` releases.
  - *Mitigation:* `MsEdenQuantizer` normalizes chunks before computing $\gamma$ and `GemmSpec` enforces matched
    `RHTConfig` pairing; callers partition frozen `QArray`s out of differentiated arguments using
    `lignax.trainable_mask` / `lignax.partition` before `jax.grad` (while compute ops isolate `QArray` leaves with
    `stop_gradient` outside `.defjvp(..., symbolic_zeros=True)`); and adopters requiring locked defaults either select
    `Normative` presets or pin serialized `Policy` JSON and minor `lignax` versions for `Provisional` recipes.

______________________________________________________________________

## Open Questions

- **Question 1 — `AxisType.Explicit` (`auto_axes`) on Blackwell `B200` (`sm_100+`) across `jax==0.11.2` vs. `0.12.x`:**
  JAX `0.12.1` on a CPU host lacks a Shardy custom-call rule for `jax.nn.scaled_matmul` inside `jax.sharding.auto_axes`.
  Confirm whether it succeeds on the CUDA GPU runtime under `AxisType.Explicit`.

______________________________________________________________________

## Non-Functional Requirements

- **Performance, HBM, and Compilation Scaling:**
  - `import lignax` and `import lignax.compute` must execute zero JIT compilations, zero device allocations, and zero
    Design 02 or `scipy` imports.
  - Native RTN quantization paths (including `QSpecQuantizer`, `FourOverSixQuantizer`, and `MsEdenQuantizer`) must emit
    clamped native casts (`FloatFormat.encode`) rather than Design 01's `uint32` integer-ALU emulation path, leaving hot
    GEMM operands unbarriered, except one-row or symbolic `xla_fp8` products, while unconditionally guarding `"native"`
    `FloatFormat` decode edges (`ctx.decode` and narrow float `scale` widening) with
    `jax.lax.optimization_barrier(codes).astype(jnp.float32)`. Default `require_hardware=False` traces
    (`jax.eval_shape`, `jax.export`) must invoke zero hardware probes.
  - VJP residuals must never hold dequantized BF16/FP32 weight copies alongside frozen `QArray`s and must never allocate
    extra quantized weight buffers alongside live trainable float `params.w` (verified via `jax.make_jaxpr` and
    `compiled.memory_analysis()`).
  - Multi-layer equal-shape FP4 SR backward passes must keep temporary HBM bounded per layer rather than growing as
    $O(L)$: on an unrolled `L`-layer equal-shape ViT-dimensioned `nvfp4` `value_and_grad` benchmark (`RTX 4080` and
    `H100`, shared `x: (1576, 768)` and `L` distinct `w_i: (3072, 768)` in `bfloat16`, isolating RNG/epilogue HBM from
    saved activation stacks), `temp_size_in_bytes(L=16) <= 2.0 * temp_size_in_bytes(L=1)` via internal Tier-1
    `rounding._stochastic_bits_u32`.
- **Numerical Fidelity and Determinism:**
  - On RHT-free deterministic (`RTN`) recipes, quantized operands and scales produced by `backend="native"` must match
    `backend="emulated"` bit-for-bit, while matmul outputs match within `rtol=1e-3, atol=1e-3` (matching hardware Tensor
    Core FP32 accumulation order). When BF16/FP16 `RHTConfig` is active on `d in {32, 128}`, outputs match within tight
    numerical tolerance rather than bit-for-bit at quantization midpoints.
  - Bitwise E8M0 `"ceil"` and `"floor"` scale extraction must be immune to XLA CPU DAZ/FTZ subnormal flushing down to
    $2^{-149}$.
  - Stochastic estimator unbiasedness & MSE bounds (verified across magnitudes down to `1e-5`):
    - Single-operand SR converges as $O(1/\sqrt{N})$ to $x$ exactly on all finite `mxfp4` (`e8m0_rounding="ceil"`)
      inputs and on in-range `nvfp4` / `FourOverSixQuantizer` blocks (with arbitrary NVFP4 blocks bounded by the known
      RTN-E4M3 round-down peak-clipping floor matching `arXiv:2509.25149`).
    - For `nvfp4`, `mxfp4`, and `nvfp4_four_over_six`, `grad_lhs` converges as $O(1/\sqrt{N})$ to
      $dY \cdot Q_{\text{RTN}}(W)$ and `grad_rhs` to $dY^\top Q_{\text{RTN}}(X)$ (exact on `mxfp4`, within RTN-E4M3
      peak-clipping bound on NVFP4).
    - For `nvfp4_quartet_ii` (`MsEdenQuantizer` + `RHTConfig(128)`), `grad_lhs` and `grad_rhs` converge jointly over
      `(k_rht, k_sr)` on non-collinear operands toward $g_{\text{fp32}}$ up to residual `448.0`-saturation tails, and
      `MsEdenQuantizer` achieves strictly lower quantization MSE than elementwise NVFP4 SR on Gaussian and heavy-tailed
      test tensors.
  - 1-device vs. 4-device GSPMD (`AxisType.Auto` across all backends; `AxisType.Explicit` via `auto_axes` on `xla_fp8`
    and `emulated`, plus CUDA `scaled_matmul` pending Open Question 1) must match within `rtol=1e-3, atol=1e-3`;
    4-device manual `shard_map` with `ShardAxes` must match 1-device within `rtol=1e-3, atol=1e-3` on shard-exact
    deterministic recipes with bit-identical cross-rank RHT signs, and preserve replica bit-identity and unbiased Monte
    Carlo expectation under shard-independent SR folding.
- **Serialization, Rollout, Compatibility, and Rollback (`v0.2.0` -> `v0.3.0`):**
  - All PyTree/JIT aux-data descriptors (`Policy`, `GemmSpec`, `RHTConfig`, `ShardAxes`, and built-in
    `OperandQuantizer`s) must pass `spec.validate_aux_data_object`; built-in `Policy` graphs must round-trip through
    fail-closed JSON (`schema_version=1`, `allow_nan=False`, `parse_constant` rejecting `NaN`/`Infinity`, exact key
    sets, canonical `.fingerprint()`), while custom `OperandQuantizer` implementations fail closed with `TypeError` on
    serialization.
  - Existing `tests/data/v0_1_wire_reference.json` entries for all Design 01 `QSpec`/`Encoding` presets and
    `PlanManifest` (Design 01's checkpoint schema manifest) wire fixtures must remain byte-identical
    (`AbsMax(e8m0_rounding="floor")` omits `"e8m0_rounding"` on serialization).
  - *Rollout & rollback (`v0.2.0` -> `v0.3.0`):* Design 03 targets `lignax v0.3.0`. Because `v0.3.0` makes zero breaking
    changes to Design 01's `QArray`/`StaticQuantizer` PyTree schemas or `v0.1.x`/`v0.2.0` wire JSON, existing
    checkpoints remain forward- and backward-loadable across `v0.2.0` and `v0.3.0`. Replacing `jax.random.bits` with
    internal Tier-1 12-round Threefry-2x32-12 (`rounding._stochastic_bits_u32`) changes fixed-seed pseudorandom
    bitstreams of Design 01 stochastic rounding (`round_to`, `fake_quant`, `resolve`) while preserving statistical
    unbiasedness, determinism, and 1-vs-multi-device bit-identity; `meristax` Design `06` (`3.0.0`) bumps its pins to
    `jax>=0.11.2` and `lignax>=0.3.0,<0.4.0`, and `auxinax` (`3.0.0`) aligns its pins accordingly.
  - `lignax` wheel packaging (`pyproject.toml`) must exclude all `EGM.md` files including `src/lignax/compute/EGM.md`.

______________________________________________________________________

## Additional Resources

- **Internal Specifications & Guides:**
  - [Design 01: Lignax Core Spine](./01-core-spine.md)
  - [Design 02: Calibration, PTQ Solvers, and Mixed-Precision Allocation](./02-calibration-and-ptq.md)
  - [Lignax Design Sitemap](./SITEMAP.md)
  - [Core Engineering Guide (`src/lignax/EGM.md`)](../../src/lignax/EGM.md)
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

- **Delayed-scaling FP8 hooks and `amax`-history update rule (benchmark-gated):** If sibling repository `meristax`
  Design `06`'s standalone Ada/Hopper ViT benchmark comparing current vs. delayed FP8 scaling through `auxinax`'s
  `make_leaf_state_aggregator` (an optimizer leaf-state reducer) achieves `>= 5%` end-to-end step-time speedup at equal
  validation accuracy, mutate this spec in place to add `ExternalScales`, an opt-in differentiable backward `amax(dY)`
  cotangent carrier, and a pure `amax`-window update rule.
- **Custom Pallas/FFI blockwise FP8 kernels:** If Hopper/Blackwell `1x128 × 128x128` FP32-scaled DeepSeek-V3 FP8
  training becomes a priority, add an optional hardware lowering path for `Block(-1, 128)` /
  `Block2D((-2, -1), (128, 128))` FP32 scales behind `backend="native"` without altering `Policy`.
- **Deferred cross-library items (tracked outside this spec):** Latent-free integer/FP8 grid updates (`grids()`),
  `absmean` BitNet b1.58 range estimator, `"noise"` rounding, `rms` range estimator, `Log2Format`, `QArray`
  signed/unsigned re-encoding, spatial `conv_general_dilated`, `OsciReset` oscillation suppression (`auxinax`),
  distributed data-parallel gradient compression codecs (`auxinax`), and autoregressive KV-cache quantization
  (`meristax`).

______________________________________________________________________

## Detailed Implementation Plan

Implementation is partitioned into five sequential, independently buildable and testable phases. File deltas below
cross-reference [Technical Plan (Architecture)](#technical-plan-architecture) rather than repeating architectural
contracts, pinning every remaining signature, constant, and edge-case rule.

### Phase 1: Core Spine & Calibration Foundations

- **`src/lignax/errors.py` (Modify, Tier 0):** Add `ComputeCompatibilityError(LignaxError, ValueError)` with
  `__init__(self, backend: str, gemm: str, reason: str) -> None` storing `self.backend`, `self.gemm`, and `self.reason`,
  formatting `f"Incompatible low-precision compute configuration (backend={backend!r}, gemm={gemm!r}): {reason}"`;
  export in `__all__`.
- **`src/lignax/rounding.py` & `src/lignax/formats.py` (Modify, Tiers 1–2):**
  - Add private `_stochastic_bits_u32(key, shape, *, like=None) -> Array` in `rounding.py` (not in `rounding.__all__`):
    - Validate `type(d) is int and d >= 0` for every `d in shape` (`ValueError` on symbolic dims, `bool`, or negatives).
    - Extract 2-word `uint32` keys via `_key_to_words(key)` (XOR-folding 4-word keys,
      `jax.random.bits(key, (2,), jnp.uint32)` fallback for non-2/4-word 0D typed keys), validating
      `key_words.shape == (2,)` (`ValueError` on batched or malformed keys).
    - Implement 12-round Weyl-premixed Threefry-2x32-12 (`ROUNDS=12`, `ROTS=(13, 15, 26, 6, 17, 29, 16, 24)`,
      `PARITY=0x1BD11BDA`, `WEYL0=0x9E3779B9`, `WEYL1=0xBB67AE85`, premixing `k0 = key_words[0] ^ WEYL0`,
      `k1 = key_words[1] ^ WEYL1`, `k2 = k0 ^ k1 ^ PARITY`, initializing `x0 = left_idx + k0`, `x1 = right_idx + k1`
      with `x0, x1 = k0, k1` for `shape == ()`, injecting `(ks[inj % 3], ks[(inj + 1) % 3] + inj)` every 4 rounds, and
      returning `x0`) with greedy balanced `(left_axes, right_axes)` partitioning (`left_prod <= right_prod`),
      `jax.lax.broadcast_in_dim(k_word, shape, (), out_sharding=out_sharding)` scalar key mixing (`jax.vmap`-safe across
      batched keys), `_explicit_iota_sharding(like, shape)`, and shape-cached
      `jax.jit(_threefry_u32_impl, static_argnums=(1, 2))` (zero compilation at import time; short-circuiting
      `0 in shape`).
  - Extract private `_round_stochastic_from_bits(x, bits_u32)` in `rounding.py`, wire `like=x` through
    `_uniform_f32_01`, `round_to` (`rounding.py:60`), and `CodebookFormat._quantize_to_indices` (`formats.py:436`), and
    refactor `FloatFormat.quantize_elements` (`formats.py:290, 313`) to draw
    `_stochastic_bits_u32(key, x.shape, like=x)` once for both subnormal and normal branches.
- **`src/lignax/spec.py`, `src/lignax/ptq.py`, & `src/lignax/allocate.py` (Modify, Tiers 3, 12, 13; `plan.py`
  untouched):**
  - Hoist `_reject_nonfinite_json_constant`, `_strict_json_dumps`, and `_strict_json_loads` from `ptq.py` into `spec.py`
    alongside `_require_exact_keys`, updating imports in `ptq.py` and `allocate.py:29`.
  - Add `e8m0_rounding: Literal["floor", "ceil"] = "floor"` to `AbsMax` (validating exact string in `{"floor", "ceil"}`,
    preserving `absmax = AbsMax()`); reject `"ceil"` on non-E8M0 in `QSpec.__post_init__`; update `QSpec.to_dict()`
    (omit `"e8m0_rounding"` when `"floor"`) and `QSpec.from_dict()` (split `"absmax"` out of `_RANGE_SINGLETONS` to
    accept `{"kind"}` or `{"kind", "e8m0_rounding"}`, canonicalizing `"floor"` to `absmax`, while `"minmax"`/`"fixed"`
    stay exact `{"kind"}`).
- **`src/lignax/numerics.py`, `src/lignax/qarray.py`, & `src/lignax/quantizer.py` (Modify, Tiers 4 & 7):**
  - Extend `_quantize_e8m0_scale_with_clamp` and `_quantize_e8m0_scale` with
    `rounding: Literal["floor", "ceil"] = "floor"` (validating value; pure-`uint32` `"ceil"` per Technical Plan §2);
    thread `e8m0_rounding` through `estimate_absmax`, `scales_from_range` (rejecting invalid rounding or `"ceil"` on
    non-E8M0; computing `zero_fallback_scale` `sub_e8m0` via floor `frexp` for `"floor"` and exact `frexp` ceil
    `((e_64 - 1) if m_64 == 0.5 else e_64) + 127` clamped to `[0, 254]` for `"ceil"`), `_estimate_dynamic`, and
    `StaticQuantizer.from_range` (`quantizer.py:345`).
  - Factor internal `numerics._quantize_raw(..., native_float_rtn: bool = False)` (threading `native_float_rtn` through
    `_estimate_dynamic` -> `_estimate_absmax` -> `_quantize_e4m3_scale` with native `_FP8_E4M3_FORMAT.encode`,
    decode-only `jax.lax.optimization_barrier(scale).astype(jnp.float32)` when widening narrow float `scale` in
    `_reshape_params_for_view`, and direct `FloatFormat.encode` on symmetric `"nearest"` `FloatFormat`s), keeping public
    `numerics.quantize_raw` (`native_float_rtn=False`) and `numerics.estimate_absmax` free of private underscore
    parameters.
  - Update `QArray._op_error_hint` in `qarray.py` to mention `lignax.compute.linear` / `lignax.compute.dot_general`.
- **`src/lignax/calibrate.py` (Modify, Tier 11):**
  - Automatically thread `QSpec.range.e8m0_rounding` (`"floor"` for raw `Encoding`, no new public kwargs) through
    `estimate_scales` (both `estimate_absmax` at line 1791 and `scales_from_range` at line 1794), `minmax`, and
    `percentile`.
  - Replace `_e8m0_candidate_amaxes` in `calibrate.mse` with direct 16-code sweeps
    `clip(min(u8_floor + 1, 254) + arange(-15, 1), 0, 254)`, preserving `scales_from_range`'s `sub_e8m0` with
    `r_min = r_max = 0.0` (`degenerate_fallback=True`) on all-zero blocks, setting
    `(r_min, r_max) = numerics.representable_range(enc, best_scale)` on non-zero blocks, and adding `scale_override` to
    `_finalize_hist_calibration` (line 1642) mirroring `_finalize_array_calibration` (line 1705).
- **Phase 1 Tests (`tests/test_numerics_and_ste.py`, `tests/test_formats_conformance.py`,
  `tests/test_plans_and_lifecycle.py`, `tests/test_qarray_and_packing.py`, `tests/test_quantizer.py`,
  `tests/test_calibrate.py` [Modify]):**
  - Update `tests/test_numerics_and_ste.py:110` (`test_codebook_codes_preserve_rounding_ties_and_nan`) to derive
    expected draws from a standalone pure-NumPy/Python Threefry-2x32-12 reference; test `_stochastic_bits_u32`
    (`AxisType.Auto` vs. `AxisType.Explicit`, `jax.vmap` over batched keys, invalid/symbolic shapes and batched-key
    `ValueError`), E8M0 `"ceil"` boundaries ($2^{-149}$ subnormals, `qmax ± 1 ULP`, `zero_fallback_scale`), and
    `numerics._quantize_raw(..., native_float_rtn=True)` bit-identity; add `FloatFormat.quantize_elements` single-draw
    SR and `CodebookFormat` `like=x` coverage in `tests/test_formats_conformance.py`.
  - Verify `v0_1_wire_reference.json` byte-identity in `tests/test_plans_and_lifecycle.py`, `QArray._op_error_hint` in
    `tests/test_qarray_and_packing.py`, `StaticQuantizer.from_range` E8M0 `"ceil"` in `tests/test_quantizer.py`, and
    `calibrate.{estimate_scales, minmax, percentile, mse}` (array and histogram, all-zero and non-zero blocks) in
    `tests/test_calibrate.py`.
- **Phase 1 Exit Gate:**
  `uv run --locked ruff check src tests && uv run --locked ty check src && uv run --locked pytest tests/test_numerics_and_ste.py tests/test_formats_conformance.py tests/test_plans_and_lifecycle.py tests/test_qarray_and_packing.py tests/test_quantizer.py tests/test_calibrate.py`

### Phase 2: Policy, Capabilities, & Backend Execution

- **`src/lignax/compute/_policy.py` (Create, Sub-tier 0):**
  - Define `HighPrecisionPass`, `HIGH_PRECISION` (`.requires_key = False`), `RHTConfig(block_size=16)`,
    `QuantizeContext` (`is_native: bool`, `quantize`, `decode`), `OperandQuantizer` protocol, and `ShardAxes` (reusing
    private `paths._validate_axis_tuple`, rejecting empty axis strings, intra-field duplicates, and cross-field
    overlaps; convenience mappings `data_parallel(dp) -> ShardAxes(lhs_free=dp)`,
    `column_parallel(*, tp, dp=()) -> ShardAxes(lhs_free=dp, rhs_free=tp)`,
    `row_parallel(*, tp, dp=()) -> ShardAxes(lhs_free=dp, contract=tp)`).
  - Define `QSpecQuantizer` (delegating directly to
    `numerics._quantize_raw(x_canon, self.spec, key=key, native_float_rtn=ctx.is_native)`), shared
    `_nvfp4_global_scale_and_view` and `_quantize_positive_e4m3_scale` helpers (reusing
    `numerics.{_FP8_E4M3_SCALE_MIN, _FP8_E4M3_SCALE_MAX, _reduce_blocked_absmax}`), `FourOverSixQuantizer` (validating
    2-level symmetric `fp4_e2m1fn` + `float8_e4m3fn` `Block(-1, 16)` or `Block2D((-2, -1) | (-1, -2), (16, 16))` +
    `Tensor()` `float32`, `rounding in {"nearest", "stochastic"}`), and `MsEdenQuantizer` (validating
    `type(block_size) is int and block_size >= 2`,
    `type(rht_group_size) is int and rht_group_size in {16, 32, 64, 128} and rht_group_size >= block_size and rht_group_size % block_size == 0`,
    finite `0.0 < global_scale_headroom <= 448.0`, finite `eps > 0.0`).
  - Define `GemmSpec` (auto-wrapping `QSpec`, validating custom `OperandQuantizer` attributes and
    `spec.validate_aux_data_object`, rejecting `rht is not None` alongside `HIGH_PRECISION`, enforcing `MsEdenQuantizer`
    and `RHTConfig` coupling, exposing `.requires_key: bool`) and `Policy` (`.requires_key`, `.with_high_precision`,
    strict JSON via `spec._strict_json_*` and `.fingerprint()` matching Technical Plan §3).
  - Implement 9-way PRNG derivation `subkey = fold_in(fold_in(key, gemm_id), role_id)`
    (`gemm_id = {fprop: 0, grad_lhs: 1, grad_rhs: 2}`, `role_id = {lhs_sr: 0, rhs_sr: 1, rht: 2}`) with sequential
    `fold_in(subkey, axis_index(ax))` order (`rht`: `batch`; `fprop`: `(*batch, *lhs_free, *contract)` /
    `(*batch, *rhs_free, *contract)`; `grad_lhs`: `(*batch, *lhs_free, *rhs_free)` / `(*batch, *rhs_free, *contract)`;
    `grad_rhs`: `(*batch, *lhs_free, *rhs_free)` / `(*batch, *lhs_free, *contract)`), plus `GemmClassification` and
    `classify_gemm_operands(lhs, rhs, backend)` (Technical Plan §5).
- **`src/lignax/compute/_capabilities.py` (Create, Sub-tier 1):**
  - Implement host-only `Capabilities`, `GemmExplanation`, and `PolicyExplanation` dataclasses (all with `.to_dict()`,
    plus `PolicyExplanation.__str__` matching `PlanReport.__str__`; no `validate_aux_data_object` requirement).
  - Implement `capabilities(device=None)` with lazy per-lowering probe memoization keyed by
    `(platform, device_kind, compute_capability, jax_version, xla_flags)` with `_probe_fn(kind, device) -> bool` and
    `_clear_capabilities_cache()` test seams, target-device resolution, and HLO matchers (`"__cublas$lt$matmul$f8"` for
    `xla_fp8`, compiled without Triton GEMMs; `"__cudnn$blockScaledDot"` for `scaled_matmul`).
  - Implement
    `explain_policy(policy, lhs, rhs, dimension_numbers=(((-1,), (-1,)), ((), ())), *, backend="native", capabilities=None)`
    (Technical Plan §5; `free_axis_aligned` checks `Block2D` free-axis divisibility, the only free-axis requirement).
- **`src/lignax/compute/_backends.py` (Create, Sub-tier 2):**
  - Implement `_NativeQuantizeContext` and `_EmulatedQuantizeContext` (`is_native`, `quantize` with
    `_canonicalize_zero_f32` for non-floating formats, `decode` with unconditional
    `jax.lax.optimization_barrier(codes).astype(jnp.float32)` on `"native"` `FloatFormat`s).
  - Implement cached Sylvester Hadamard matrices (`block_size in {16, 32, 64, 128}`) drawing signs via
    `rounding._stochastic_bits_u32(k_rht, (block_size,))` (`(bits & 1) == 0 -> +1.0 else -1.0`), using unnormalized
    $\tilde{H}_d$ BF16/FP16 Tensor Core matmul + FP32 $1/\sqrt{d}$ epilogue on `"native"` and FP32 `Precision.HIGHEST`
    on `"emulated"`/FP32.
  - Implement contracting-axis alignment and padding: route both frozen `QArray`s and cached `x_q` in `grad_rhs` through
    one shared pre-quantized `QArray` path—on `backend="emulated"`, always dequantize via
    `numerics.dequantize(..., out_dtype=jnp.float32)` before canonicalization/transpose and float zero-padding; on
    `backend="native"`, restrict quantized-domain `pad_contracting` to symmetric `FloatFormat` `QArray`s (requiring
    `K_flat % q_block_size == 0`).
  - Implement active-pass `require_hardware=True` enforcement (rejecting `backend="emulated", require_hardware=True`
    with `ValueError`), `xla_fp8` (unconditional `jnp.swapaxes(s_rhs, -2, -1)`, barrier on both operands' codes whenever
    `type(M_flat) is not int or M_flat == 1 or type(N_flat) is not int or N_flat == 1`, evaluated independently per
    canonical GEMM with zero `jax` version-string parsing), `scaled_matmul` (`Block2D` `jnp.repeat`,
    `jax.nn.scaled_matmul(..., preferred_element_type=jnp.float32)`, and squeezed FP32 `global_scale` epilogue),
    `emulated` (FP32 `Precision.HIGHEST` via `numerics.dequantize`), and `high_precision` executors.
- **Phase 2 Tests (`tests/test_compute.py` [Create], reusing `tests/conftest.py` helpers `assert_aux_data_allowed`,
  `assert_bitwise_equal`, `partition_tree_with_none`, `combine_tree_with_none`):**
  - Cover `Policy`/`GemmSpec` validation, strict JSON/fingerprint, custom `OperandQuantizer` `TypeError`, `ShardAxes`
    constructors and disjointness, 9-way PRNG folding, `classify_gemm_operands`, `capabilities()` / `_probe_fn` /
    `explain_policy` (shapes, `Array`s, `QArray`s, `capabilities=None` zero-probe guarantee), `QuantizeContext`
    decode-only barrier placement and `IntFormat` RTN safety, the symbolic-safe barriers of `xla_fp8` products with
    `M = 1`, `N = 1`, or symbolic dimensions and their absence for concrete `M > 1, N > 1` (`jax.make_jaxpr`),
    `FourOverSixQuantizer`/`MsEdenQuantizer` `1e-30..1e30` scale-invariance (`0.0` lower tail and `448.0` saturation),
    Sylvester RHT orthogonality, `pad_contracting`, and all backend executors.
- **Phase 2 Exit Gate:**
  `uv run --locked ruff check src tests && uv run --locked ty check src && uv run --locked pytest tests/test_compute.py`

### Phase 3: Canonical 3-GEMM Engine, `vmap` Coalescing Primitives, Unified `@jax.custom_jvp`, Presets, & Packaging

- **`src/lignax/compute/_prim.py` (Create, Sub-tier 3):**
  - Define internal JAX primitives `compute_fprop_p`, `compute_dgrad_adjoint_p`, and `compute_wgrad_adjoint_p` with MLIR
    lowerings (`compute_fprop_p` lowers via `mlir.lower_fun` and registers no JVP rule so `grad(grad(...))` raises
    `NotImplementedError` across all backends; `compute_dgrad_adjoint_p` and `compute_wgrad_adjoint_p` raise `TypeError`
    from `def_impl` and `mlir.register_lowering` so `jvp`/`jacfwd` fail closed).
  - Register `fancy_primitive_batchers` honoring `vmap_axes: Literal["coalesce", "independent"]` identically on
    `"native"` and `"emulated"`: coalesce mapped `lhs` + unmapped `rhs` + unmapped `key` with per-example `(B, 1, 1)`
    outer scales in `fprop`/`dgrad`, per-example `Block2D` `T`-padding to multiples of `16`, recursive nested `vmap`
    (`coalesced_batch_dims`), `axis_data.spmd_axis_name` preservation, and symbolic `"B"` support; fail closed with
    `ValueError` on mapped `key` under `vmap_axes="coalesce"`; dispatch independent batched GEMMs when both operands are
    mapped or `vmap_axes == "independent"`.
  - Register `ad.primitive_transposes`: `compute_dgrad_adjoint_p` routes `(ct_y, rhs, key)` through `compute_fprop_p`
    configured for `grad_lhs`; `compute_wgrad_adjoint_p` runs one coalesced `(N, B * T) @ (B * T, K)` GEMM under
    `grad(vmap(f))` (zero `(B, N, K)` FP32 buffer) or routes unbatched `(ct_y, lhs, key)` through `compute_fprop_p`
    configured for `grad_rhs` (so `vmap(grad(f))` produces exact per-example `(B, N, K)` gradients); narrow widened
    sub-byte residual leaves (`int8 -> int4`, `float8_e4m3fn -> float4_e2m1fn`) inside transpose for CUDA `lax.scan`
    compatibility.
- **`src/lignax/compute/_ops.py` (Create, Sub-tier 4):**
  - Normalize negative `dimension_numbers` axes (`ax + ndim` after bounds, duplicate, and overlap checks), call
    `q._check_integrity()` on any `QArray` operand, and execute all static input, dtype, `precision`, `backend`,
    `vmap_axes`, `require_hardware`, `FakeQuantized`, `QArray(packed=True)`, `Policy`, and
    `out_sharding`-vs-`shard_axes` validations **before** the symbolic-safe
    `any(type(d) is int and d == 0 for d in (B_flat, M_flat, N_flat, K_flat))` short-circuit (preserving
    `resolved_out_sharding` on 0-length outputs under `AxisType.Explicit`, e.g., inside `auto_axes`).
  - Implement unified module-level `@functools.partial(jax.custom_jvp, nondiff_argnums=(0,))` `_execute_dot_jvp`
    (`.defjvp(_jvp, symbolic_zeros=True)`) computing `lhs_pert`/`rhs_pert` from non-`SymbolicZero` tangents, disabling
    `cache_lhs_xq` statically in `static_cfg` whenever `vmap_axes == "coalesce"` on outer-scaled formats, widening
    sub-byte residual leaves before binding into `_prim.py`'s adjoint primitives, enforcing FSDP-safe residuals, and
    preserving positional-role-symmetric `qarray_bwd` (Technical Plan §6).
  - Wrap `_execute_dot_jvp`—along with `linear`'s `bias` addition and `einsum`'s post-transpose—in
    `jax.sharding.auto_axes(..., out_sharding=resolved_out_sharding)` when `AxisType.Explicit` is active (inferring
    `out_sharding` via `ShapeDtypeStruct` proxies for `QArray`s), and implement public `dot_general`, `linear`, and
    strict 2-operand `einsum` (each accepting `vmap_axes="coalesce"` strictly outside `Policy`).
- **`src/lignax/compute/presets.py` & `src/lignax/compute/__init__.py` (Create, Sub-tiers 5–6):**
  - `presets.py`: derive microscaling `QSpec`s via `dataclasses.replace` on `lignax.presets` and define the 4
    `Normative` presets (`fp8_tensorwise`, `fp8_rowwise`, `mxfp8`, `nvfp4` with RTN `grad_rhs.rhs` per
    `arXiv:2509.25149`) and 3 `Provisional` presets (`mxfp4`, `nvfp4_four_over_six`, `nvfp4_quartet_ii`);
    `__all__ = ["fp8_rowwise", "fp8_tensorwise", "mxfp4", "mxfp8", "nvfp4", "nvfp4_four_over_six", "nvfp4_quartet_ii"]`.
  - `__init__.py`: re-export public symbols with exact
    `__all__ = ["Capabilities", "FourOverSixQuantizer", "GemmExplanation", "GemmSpec", "HIGH_PRECISION", "HighPrecisionPass", "MsEdenQuantizer", "OperandQuantizer", "Policy", "PolicyExplanation", "QSpecQuantizer", "QuantizeContext", "RHTConfig", "ShardAxes", "capabilities", "dot_general", "einsum", "explain_policy", "linear", "presets"]`.
- **`src/lignax/__init__.py`, `pyproject.toml`, & `.gitlab-ci.yml` (Modify):**
  - `src/lignax/__init__.py`: add `compute` to `if TYPE_CHECKING:` (lines 9–10), import `ComputeCompatibilityError`, add
    both to `__all__` (`__dir__()` derives dynamically from `__all__`), and add `"compute"` to `_LAZY_SUBMODULES` (line
    228).
  - `pyproject.toml`: raise `"jax>=0.11.1"` to `"jax>=0.11.2"` on line 32 (packaging needs no change;
    `wheel-exclude = ["EGM.md"]` on line 57 already matches `src/lignax/compute/EGM.md`).
  - `.gitlab-ci.yml`: add `'lignax.compute'` to `banned` (line 31).
- **Phase 3 Tests (`tests/test_export_ops.py` [Modify], `tests/test_compute.py` [Extend]):**
  - `tests/test_export_ops.py`: walk both `src/lignax/*.py` and `src/lignax/compute/*.py` in
    `test_runtime_import_dag_strict_15_tier_order`; add `"compute": 11` to `_IMPORT_TIERS`,
    `_DESIGN02_MODULES = frozenset({"calibrate", "ptq", "allocate"})`, and
    `_COMPUTE_SUB_TIERS = {"_policy": 0, "_capabilities": 1, "_backends": 2, "_prim": 3, "_ops": 4, "presets": 5, "__init__": 6}`;
    assert `deps.isdisjoint({"compute"})` on every Design 02 module (bidirectional disjointness); extend
    `_collect_runtime_lignax_imports` to resolve `level=1` (intra-subpackage `< sub_tier`), `level=2` (top-level
    `< 11`), both `lignax.compute` and `lignax.compute.*` (intra-subpackage inside `compute/`), and `lignax.<mod>`
    (`< 11`, excluding `calibrate`, `ptq`, `allocate`, `__init__`); add `'lignax.compute'` to
    `test_lazy_submodules_and_scipy_import_isolation` and verify `import lignax.compute` loads zero Design 02 or `scipy`
    modules.
  - `tests/test_compute.py`:
    - *Entry points & presets:* `dot_general`/`linear`/`einsum` (negative axes, `vmap_axes` validation before 0-length
      short-circuit, ellipsis rules, `precision` guard, `bias` non-promotion), ViT `T=197`/`201` `pad_contracting`, all
      7 presets, `.with_high_precision(grad_rhs=True)`, emulated `W4A16`, and emulated DeepSeek-V3 `1x128 × 128x128`.
    - *Unified `@jax.custom_jvp`, `_prim.py` `vmap` coalescing, & `QArray` isolation:* `grad(vmap(f))`,
      `grad(vmap(checkpoint(f)))`, `vmap(grad(f))`, nested `vmap(vmap(f))`, `spmd_axis_name`, `lax.scan`,
      `jax.checkpoint`, `SymbolicZero`, per-example `(B, 1, 1)` outer-scale bit-identity independent of batch size `B`,
      static `cache_lhs_xq=False` on coalesced outer-scaled formats vs. `cache_lhs_xq=True` on `vmap_axes="independent"`
      (including unperturbed float `lhs`), `Block2D` `T=197` padding, mapped-`key` `ValueError`, both-mapped independent
      dispatch, `vmap_axes="coalesce"` parity between `"native"` and `"emulated"`, `jvp`/`jacfwd` `TypeError`,
      `grad(grad)` `NotImplementedError` across all backends, `stop_gradient` float weights skipping `grad_rhs`, frozen
      `int4`/`float8_e8m0fnu` `SymbolicZero` cotangents and orientation, `NF4`/asymmetric `"emulated"`
      dequantize-before-pad, and `export_ops` isolation.
    - *Tracing, oracles, & sharding:* zero-probe `jax.eval_shape` and symbolic-`"B"` `jax.export` (direct and
      `vmap`-coalesced) under `require_hardware=False`, Monte Carlo unbiasedness/MSE checks, and 1- vs. 4-CPU-device
      GSPMD (`AxisType.Auto` and `AxisType.Explicit`) and 2D `shard_map` parity.
- **Phase 3 Exit Gate:** Run the full CPU CI verification commands under [Verification Plan](#verification-plan) plus
  `uv build --no-cache --no-sources` confirming zero `EGM.md` entries inside `dist/*.whl`.

### Phase 4: Multi-Tier GPU Hardware Qualification

- **`tests/test_compute_gpu.py` (Create, skipped when no CUDA GPU is present):** Verify Ada (`sm_89`), Hopper (`sm_90`,
  4-GPU NVLink), and Blackwell (`sm_100+`, `B200`) hardware lowering, multi-layer SR HBM bounds, multi-GPU parity, and
  minimum-dependency compatibility (`jax==0.11.2, ml-dtypes==0.5.0` vs. the latest locked `jax` version). On
  `jax==0.11.2` and `0.12.1` (and latest locked), verify:
  - `xla_fp8` products with `M = 1` and with `N = 1` match `emulated`, and a `jax.vmap` over single tokens compiles to
    one FP8 GEMM.
  - Pre-release `_prim.py` `vmap` coalescing gate (CPU + Blackwell `B200`): `grad(vmap(checkpoint(f)))`,
    `vmap(grad(f))`, nested `vmap`, `spmd_axis_name`, `AxisType.Explicit`, symbolic `"B"` `jax.export`, frozen
    `int4`/`float8_e8m0fnu` `SymbolicZero` cotangents, and multi-layer compiled ViT HBM parity confirming single-GEMM
    `fprop`/`dgrad`/`wgrad` with zero `(B, N, K)` FP32 `wgrad` temporary buffer (retaining `vmap_axes="independent"` as
    explicit runtime fallback if an unresolvable `B200`/`jax` compiler blocker arises).
- **Open Question Resolution Rules (Executed During Phase 4):**
  - *Open Question 1 (CUDA `AxisType.Explicit` `auto_axes` on Blackwell `B200`):* If `scaled_matmul` inside `auto_axes`
    fails on CUDA, fail closed with `ComputeCompatibilityError` on `AxisType.Explicit` `scaled_matmul` and document
    `AxisType.Auto` / manual `shard_map`.
- **Phase 4 Exit Gate:** GPU qualification checks pass on target tiers and the Open Question 1 decision is recorded.

### Phase 5: Documentation, EGM Guides, Spec Sync, & Release Prep

- **Engineering Guides & User Docs (`src/lignax/compute/EGM.md`, `docs/low-precision-compute.md` [Create];
  `src/lignax/EGM.md`, `README.md`,
  `docs/{formats-and-specs,api-reference,getting-started,plans-and-qat,calibration-and-ptq,development}.md` [Modify]):**
  - Document the 7-module internal DAG (`0..6`), `QuantizeContext`, canonical GEMM invariants, unified `@jax.custom_jvp`
    \+ `_prim.py` `vmap` coalescing (`vmap_axes`), `QArray` rules, `AxisType.Explicit` `auto_axes` wrapper, and GPU
    pitfalls in `src/lignax/compute/EGM.md`.
  - Update `src/lignax/EGM.md`'s existing 15-tier DAG with Tier-11 `compute/` and Design 03 invariants, index
    `docs/low-precision-compute.md` from `README.md`, and sync all affected user guides.
- **Authoritative Design Specs (`docs/designs/{01-core-spine,02-calibration-and-ptq,SITEMAP}.md`, Modify; requires prior
  author approval per `AGENTS.md`):**
  - Sync `01-core-spine.md` (`AbsMax.e8m0_rounding`, `ComputeCompatibilityError`, internal Tier-1 Threefry-2x32-12 and
    `v0.3.0` stochastic PRNG stream note, Tier-3 `_strict_json_*`, Layer 4.2 promotion to `Normative`, cleaning stale
    `12-tier` / Layer 4.2 `Provisional` tags, the "planned sibling specs" notes, and the cast-elision canary in Future
    Improvements, and replacing stale `jax.nn.scaled_dot_general` (line 138) with `jax.nn.scaled_matmul`),
    `02-calibration-and-ptq.md` (direct E8M0 code sweep in `calibrate.mse`, `e8m0_rounding` threading, shared
    `_strict_json_*`), and `SITEMAP.md`.
- **Release Prep (`pyproject.toml`, `uv.lock`, `tests/test_hygiene.py`, `CHANGELOG.md` [Modify]):** Bump
  `version = "0.3.0"` in `pyproject.toml:3` (with `jax>=0.11.2` on line 32 from Phase 3), refresh `uv.lock` via
  `uv lock --offline` (zero unexpected dependency upgrades so `uv run --locked` passes), update
  `assert lignax.__version__ == "0.3.0"` in `tests/test_hygiene.py:583`, and record `v0.3.0` changes in `CHANGELOG.md`.
- **Phase 5 Exit Gate:** `uv run --locked mdformat --check --wrap 120 ./*.md docs src tests` + full `.gitlab-ci.yml`
  suite passes.

### Explicitly Excluded From Initial Implementation

- **Delayed-scaling FP8 (`ExternalScales`, backward `amax(dY)` carriers, `amax`-window rules):** Excluded from initial
  implementation and gated on `meristax` Design `06`'s standalone ViT GPU benchmark (`>= 5%` step-time speedup at equal
  accuracy; see [Future Improvements](#future-improvements)).

### Post-Qualification Cross-Library Coordination (Non-Tracked)

After Phase 4 GPU qualification and Phase 5 release prep pass all gates, update the git-ignored cross-library intake
documents (plain filenames only, never linked from tracked files per `AGENTS.md`):

- `cross_library_quantization_contract.md` and `meristax_from_lignax.md`: record shipped `lignax v0.3.0` APIs, replace
  stale `jax.nn.scaled_dot_general` references with `jax.nn.scaled_matmul`, update `meristax` Design `06` version pins,
  and add a dedicated top-level **Backlog** section outside the work-order section listing the deferred items catalogued
  in [Future Improvements](#future-improvements).
- `auxinax_from_lignax.md`: record shipped `lignax v0.3.0` APIs and widen the `auxinax` dev version pin.

### Verification Plan

- **Static Analysis, Typing, Formatting, Import Isolation, & Packaging (Exact `.gitlab-ci.yml` Commands):**
  - `uv run --locked ruff check src tests`
  - `uv run --locked ruff format --check src tests`
  - `uv run --locked mdformat --check --wrap 120 ./*.md docs src tests`
  - `uv run --locked ty check src`
  - `uv run --locked --no-dev python -c "import sys, lignax; banned={'equinox','flax','optax','onnx','onnxruntime','tensorrt','scipy','lignax.calibrate','lignax.ptq','lignax.allocate','lignax.compute'}; assert not (banned & set(sys.modules))"`
  - `uv build --no-cache --no-sources` followed by verifying zero `EGM.md` files inside `dist/*.whl`
- **Unit, Conformance, Multi-Device CPU, & Combined Branch Coverage (`>= 90%`, Exact `.gitlab-ci.yml` Two-Pass Run):**
  - `uv run --locked coverage run --parallel-mode -m pytest tests/test_export_ops.py tests/test_allocate.py`
  - `XLA_FLAGS="--xla_cpu_enable_fast_math=false --xla_force_host_platform_device_count=4" uv run --locked --extra milp coverage run --parallel-mode -m pytest`
  - `uv run --locked coverage combine && uv run --locked coverage report` (verifying `fail_under = 90`, 15-tier +
    7-sub-tier AST DAG compliance, byte-identical `v0_1_wire_reference.json`, CPU `require_hardware=True` fail-closed
    checks, `_prim.py` `vmap` coalescing parity, and 1- vs. 4-CPU-device GSPMD/`AxisType.Explicit`/`shard_map` parity).
  - Minimum-dependency matrix check on `jax==0.11.2, ml-dtypes==0.5.0` and the latest locked `jax` version (`0.12.1`).
- **Reference Paper & Statistical Oracle Checks:**
  - *Deterministic bit-exact checks:* standalone reference parity for bitwise E8M0 `"ceil"`/`"floor"`,
    `FourOverSixQuantizer` (`arXiv:2512.02010`) codes/scales, DeepSeek-V3 `1x128 × 128x128` codes/scales, and RHT-free
    `backend="native"` vs. `backend="emulated"` quantized operands and scales.
  - *Algebraic & FP32 accumulation tolerance checks:* Sylvester RHT orthogonality
    $\|H_d H_d^\top - I\|_\infty \le 10^{-6}$ in `jnp.float32`, and `backend="native"` vs. `backend="emulated"` GEMM
    outputs within `rtol=1e-3, atol=1e-3`.
  - *Statistical Monte Carlo bounds (`x: (32, 128)` for single-operand checks and `x: (128, 32), w: (128, 32)`
    `compute.linear` for 3-GEMM backward checks—`M = N = 128, K = 32` satisfying `16`/`32`/`128` and `Block2D(16, 16)`
    across all passes with zero padding—on seeded Gaussian $\mathcal{N}(0, 1)$, Student-$t(\nu=3)$, and `1e-5`-scaled
    tensors, `N = 2048` independent trials):*
    - All-finite `mxfp4` (`e8m0_rounding="ceil"`) SR and in-range `nvfp4`/`FourOverSixQuantizer` SR:
      `max |mean(Q_SR(x)) - x| <= 5.5 * emp_se + 1e-6 * max(|x|)` with `>= 2.0×` error reduction from `N = 256` to
      `N = 2048`.
    - All-finite `mxfp4` and in-range `nvfp4`/`nvfp4_four_over_six` `grad_lhs` / `grad_rhs` against
      $dY \cdot Q_{\text{RTN}}(W)$ and $dY^\top Q_{\text{RTN}}(X)$:
      `max |mean(g_sr) - g_ref| <= 5.5 * emp_se + 1e-5 * max(|g_ref|)`.
    - Joint `(k_rht, k_sr)` `nvfp4_quartet_ii` (`MsEdenQuantizer` + `RHTConfig(128)`) at `|dY| = 1.0` and `1e-5`:
      `max |mean(g_quartet) - g_fp32| <= 5.5 * emp_se + 5e-3 * max(|g_fp32|)` on non-collinear operands, and
      `mse(MsEdenQuantizer) < mse(NVFP4_SR)` strictly on both Gaussian and Student-$t(\nu=3)$ tensors
      (`arXiv:2601.22813`).
- **GPU Hardware Qualification (Ada `RTX 4080`, Hopper `H100`, & Blackwell `B200`):**
  - On NixOS remote CUDA hosts (per `AGENTS.md`), prefix non-interactive `pytest` runs with
    `env LD_LIBRARY_PATH=/run/opengl-driver/lib PYTHONDONTWRITEBYTECODE=1 UV_PROJECT_ENVIRONMENT=$HOME/.cache/lignax-gpu-venv uv run --locked pytest -o cache_dir=$HOME/.cache/pytest-lignax tests/test_compute_gpu.py`.
  - **Ada `RTX 4080` (`sm_89`):** Verify `xla_fp8` HLO `__cublas$lt$matmul$f8` emission for `fp8_tensorwise` and
    `fp8_rowwise` at `M = 1576`, BF16 Tensor Core RHT lowering, `require_hardware=True` fail-closed rejection of
    `mxfp8`/`nvfp4`, and unrolled shared-input `nvfp4` `value_and_grad` (`x: (1576, 768)`, `L` distinct
    `w_i: (3072, 768)`, `bfloat16`) `temp_size_in_bytes(L=16) <= 2.0 * temp_size_in_bytes(L=1)`. Also verify that
    `jax.grad` through a `lax.scan` over stacked frozen `int4` and asymmetric `uint4` `QArray`s with odd dimensions
    compiles, and that emulated `int2`, `int4`, and `fp4_e2m1fn` codes equal the CPU codes when the same program also
    returns a reduction.
  - **Hopper `H100` (`sm_90`, 4-GPU NVLink):** Verify 4-GPU NVLink GSPMD (`AxisType.Auto` and `AxisType.Explicit`) and
    2D `shard_map` (`ShardAxes`) parity, `require_hardware=True` fail-closed rejection of `mxfp8`/`nvfp4`, and the same
    unrolled shared-input `nvfp4` `value_and_grad` `temp_size_in_bytes(L=16) <= 2.0 * temp_size_in_bytes(L=1)` gate.
  - **Blackwell `B200` (`sm_100+`):** Verify native cuDNN `scaled_matmul` HLO custom calls across `mxfp8`, `nvfp4`,
    `nvfp4_four_over_six`, `nvfp4_quartet_ii`, and `mxfp4` (from `jax==0.12.1`), verify `_prim.py` `vmap` coalescing
    (`grad(vmap(checkpoint(f)))`, `vmap(grad(f))`, nested `vmap`, `spmd_axis_name`, symbolic `"B"` `jax.export`, frozen
    `int4`/`float8_e8m0fnu` `SymbolicZero` cotangents, and multi-layer compiled ViT HBM parity with zero `(B, N, K)`
    FP32 `wgrad` buffer on `jax==0.11.2` and `0.12.1`), and resolve CUDA `AxisType.Explicit` `auto_axes` on
    `jax==0.11.2` and `0.12.x` per Open Question 1, confirming bit-exact operand/scale agreement and
    `rtol=1e-3, atol=1e-3` output agreement against `backend="emulated"` on RHT-free passes.

______________________________________________________________________

*Drafted with EGM*
