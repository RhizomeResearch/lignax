# Design 02: Calibration, PTQ Solvers, and Mixed-Precision Allocation

- **Author:** clementpoiret
- **Status:** Draft
- **Date:** 2026-12-14

______________________________________________________________________

## Overview

Design 02 (`docs/designs/02-calibration-and-ptq.md`, indexed in [SITEMAP.md](./SITEMAP.md)) extends
[Design 01 (`01-core-spine.md`)](./01-core-spine.md) with framework-free post-training quantization (PTQ), offline range
calibration, and mixed-precision bit allocation while keeping Design 01's frozen `Format`, `Encoding`, `QSpec`,
`QArray`, and `PlanManifest` schemas unchanged.

The runtime dependency boundary stays strict: `import lignax` requires only `jax>=0.11.1` and `ml-dtypes>=0.5.0`, with
zero imports of Equinox, Flax, Optax, ONNX, ONNX Runtime, TensorRT, or eager SciPy. Multi-budget exact integer
programming (`scipy.optimize.milp`) sits behind an optional `lignax[milp]` extra imported strictly inside the solver
function body.

Design 02 uses the same two API stability tiers defined in Design 01: `Normative` marks semver-stable public APIs, while
`Provisional` marks experimental public APIs that may evolve across `0.x` minor releases while validation evidence
matures. To keep top-level startup fast and avoid colliding with existing `lignax.minmax` (`MinMax()` singleton), Design
02 exposes three PEP 562 lazy submodules placed strictly above Design 01's `lifecycle` tier in the import DAG, serving
two audiences through one layered API:

1. **Engineers (`lignax.calibrate`, `lignax.ptq`, `lignax.allocate` — `Normative` surface):** One-call defaults that
   work directly on built-in presets (including `presets.w4_per_channel` and two-level `nvfp4`) and multi-GPU GSPMD
   meshes—single-pass outlier-resistant activation calibration, bounded-memory left-looking GPTQ with on-device non-PSD
   recovery, opt-in post-PTQ `QArray` health telemetry, zero-SciPy single-budget mixed-precision allocation with exact
   LP lower bounds, and JSON-serializable provenance reports (`PTQReport`, `AllocationReport`).
1. **Researchers (low-level composable primitives + `Provisional` extensions):** Direct access to dual-layout
   associative `Histogram` containers (`"log_linear"` and `"linear"`), `Encoding`-level dynamic scale estimation
   (`estimate_scales`), reusable `damped_cholesky` / `HessianFactor` objects, stateless `grid_brackets` and
   rectified-sigmoid `soft_round` / `soft_round_init` primitives, a `Provisional` closed-form completing-the-square
   asymmetric pre-shift (`asymmetric_weight_target`), optional frozen-scale column permutations (`perm`), additive local
   sensitivity scorers, and normalized multi-budget `scipy.optimize.milp` solving—without duplicating format arithmetic,
   sub-byte bit layout, or XLA CPU `float8_e8m0fnu` DAZ/FTZ safeguards.

### Cross-Library Ownership and Glossary

Two sibling JAX libraries consume `lignax`: `meristax` (Equinox model definitions, activation sites, forward-pass
streaming calibration, quantized checkpoints, and ONNX export across its Designs `03`–`05`) and `auxinax` (Optax-based
optimizers, quantization-aware parameter routing, and training step builders across its Designs `01`–`03`). Ownership
across `lignax`, `meristax`, and `auxinax` follows one boundary: **`lignax` never mutates or couples two distinct
parameter leaves**. `auxinax` requires zero runtime, API, or spec changes for Design 02 (only widening its
`[dependency-groups].dev` pin from `<0.2.0` to `<0.3.0`); `meristax` Design `05` owns all Equinox model traversal,
forward-pass streaming collectors, and multi-parameter layer transforms, while `lignax` consolidates all single-tensor
quantization, range, Cholesky, glob-escaping, and table allocation math.

| Term / Symbol                                                                                                            | Owner                                                | Stability     | Definition and Role                                                                                                                                                                                                                                                          |
| :----------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------- | :------------ | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Histogram`                                                                                                              | `lignax.calibrate`                                   | `Normative`   | Immutable PyTree container holding overflow-safe bin counts, layout metadata (`"log_linear"` static IEEE-754 bit buckets or `"linear"` fixed-edge bins), sample/non-finite/tail counts, and exact associative merging.                                                       |
| `CalibratedParams` / `RangeDiagnostics`                                                                                  | `lignax.calibrate`                                   | `Normative`   | Intermediary range/scale results emitted by offline `minmax`, `percentile`, `mse`, and `estimate_scales`, carrying saturation/clamping diagnostics and bridging `0D` `StaticQuantizer`/`LearnedQuantizer` vs. `keepdims` `QArray`.                                           |
| `scales_from_range` / `estimate_scales`                                                                                  | `lignax.numerics` / `calibrate`                      | `Normative`   | Shared Layer-1 range-to-scale derivation and `Encoding`-level dynamic trial scale estimator (resolving `presets.w4_per_channel`'s `range=Learned` without errors and replacing duplicated clamp math in `meristax`).                                                         |
| `InputStats`                                                                                                             | `lignax.ptq`                                         | `Normative`   | Associative running-sum monoid accumulating per-input-site second-order Gram sums ($X^\top X$), sums ($X^\top \mathbf{1}$), activation L1 sums, sample counts, and non-finite row counts with optional `valid_mask`.                                                         |
| `HessianFactor` / `damped_cholesky`                                                                                      | `lignax.ptq`                                         | `Normative`   | Reusable single reversed-Cholesky inverse factor ($U^\top U = H_{\text{damped}}^{-1}$) with dead-channel decoupling and bounded on-device adaptive damping; shared across sibling projections and `meristax` `CLoQ` (Calibrated LoRA Initialization for Quantized Models).   |
| `gptq` / `gptq_conv` / `PTQReport`                                                                                       | `lignax.ptq`                                         | `Normative`   | 2D-core left-looking static-`lax.scan` block-Cholesky PTQ solver (`actorder: bool`, optional frozen-scale `perm`, explicit `OIHW` Conv adapter, transient TP resharding) plus lazy-provider `QuantPlan` PTQ applier.                                                         |
| `grid_brackets` / `soft_round` / `soft_round_init`                                                                       | `lignax.ptq`                                         | `Normative`   | Stateless lower/upper grid neighbor extractor `(x_lo, x_hi)` / `(q_lo, q_hi)` across `IntFormat`, `FloatFormat`, asymmetric `NF4`, and `e8m0` scales plus rectified-sigmoid soft interpolation and initialization for caller-owned AdaRound loops.                           |
| `asymmetric_weight_target`                                                                                               | `lignax.ptq`                                         | `Provisional` | Closed-form completing-the-square weight pre-shift $W_{\text{eff}} = W + \alpha (W G^\top)\tilde{H}_{\text{damped}}^{-1}$ over paired float/quantized-upstream activations ($X, \tilde{X}$) enabling ICML 2025 `GPTAQ` error-propagation composition over unmodified `gptq`. |
| `SensitivityTable` / `AllocationResult` / `AllocationReport`                                                             | `lignax.allocate`                                    | `Normative`   | Versioned JSON (`schema_version=1`) key-agnostic sensitivity table with string `group_id` + `members`, additive local proxy scorers (`sse`, `hessian_trace`, `fisher_diagonal`), LP-hull / MILP solvers, and reports.                                                        |
| `escape_glob_path` / `quantizer_health(..., include_qarray=...)`                                                         | `lignax.paths` / `hygiene`                           | `Normative`   | Shared per-segment `glob.escape` path escaper (used by `AllocationResult.to_quant_plan` and `meristax`) and opt-in `QArray` scale/saturation inspection closing the post-PTQ observability blind spot (complementing `hygiene.quantized_codes`).                             |
| `Conv-BN`, `SmoothQuant`, `RepQ-ViT`, `AWQ`, `bias_correction`, post-activation `AdaRound`, `CLoQ`, streaming collectors | `meristax` Design `05` (`05-calibration-and-ptq.md`) | Consumer      | Equinox layer-topology transforms, multi-leaf weight/bias/norm folding, block-streamed gradient `AdaRound` (via `optax`/`auxinax`), and JAX `DebugEffect` streaming forward-pass calibration collectors built atop `lignax` Design 02.                                       |

## The Problem

After Design 01 (`v0.1.2`), Lignax supports QAT and round-to-nearest (RTN) weight quantization, while `meristax` Design
`04` ships min-max activation calibration and ONNX Q/DQ export. Four concrete numerical, memory, performance, and
cross-library gaps prevent accurate post-training quantization and mixed-precision deployment below 8 bits:

1. **Range calibration breaks on single-pass streams, heavy-tailed outliers, 32-bit counters, and scale-shape
   mismatches:**

   - Standard uniform linear histograms require a first pass to find `[min_val, max_val]` before a second binning pass,
     breaking single-use `Iterable` calibration streams in `meristax` and compressing 99.9% of bulk values into a few
     bins whenever Vision Transformer (ViT) or LLM activations exhibit 50x–1000x outliers.
   - Under JAX's default `jax_enable_x64=False`, `int32`/`uint32` bin and sample counts silently wrap around modulo
     $2^{32}$ once calibration crosses ~4.3 billion elements (a routine 512-batch ViT run), while `jnp.histogram`
     invokes `searchsorted` (which allocates full-size temporary index buffers on GPU).
   - Design 01's `StaticQuantizer.from_range` and `LearnedQuantizer.from_range` reshape `Tensor()` scales to `0D` `()`
     and reject two-level encodings (`nvfp4`, two-level `nf4`), whereas `QArray.from_parts` requires `keepdims`
     `(1,) * ndim` shapes—raising `ValueError` during conversion if unbridged. Meanwhile, scale/clamp math is duplicated
     three times across `StaticQuantizer.from_range`, `LearnedQuantizer.from_range`, and `meristax`'s calibration
     module.

1. **RTN degrades severely at 3–4 bits, while porting reference GPTQ directly to JAX introduces silent `NaN`s, compile
   blowups, HBM OOMs, and sharding stalls:**

   - Independent per-weight RTN ignores input channel correlations $H = \frac{1}{N} X^\top X$, causing sharp accuracy
     drops on 4-bit integer, `nf4`, `mxfp4`, and `nvfp4` backbones.
   - Reference `IST-DASLab/gptq` computes a double Cholesky (`cholesky(H) -> cholesky_inverse -> cholesky(H_inv)`),
     squaring the Cholesky factor's condition number ($\kappa(L)^2 = \kappa(H)$) and doubling Cholesky FLOPs;
     Ampere/Hopper TF32 matmuls (`10`-bit mantissa) introduce `~1e-3` drift capable of producing negative eigenvalues;
     and XLA GPU `jnp.linalg.cholesky` cannot raise Python exceptions on rank-deficient Hessians, silently writing
     `NaN`s that `IntFormat.encode`, `fp4_e2m1fn`, and `CodebookFormat` then silently replace with `0`. Because
     `lignax.quantizer_health` currently skips every `QArray` leaf, a collapsed all-zero PTQ layer emits zero diagnostic
     signal.
   - Right-looking shrinking slices (`W[:, i2:] -= Err @ U[i1:i2, i2:]`) cannot run in static-shape `jax.lax.scan`,
     causing multi-minute XLA compilation if unrolled or $n_{\text{blocks}}\times$ HBM write amplification if masked.
     Holding all layers' FP32 `H` simultaneously in a `path -> stats` dict consumes 26–105 GB on 32-layer models
     (`d_in = 14336..28672`), and 50% of Tensor-Parallel (TP) Transformer weights (`o_proj`, `down_proj`) are
     column-sharded `P(None, "tp")`, which triggers thousands of inner-loop GSPMD `AllGather` collectives unless
     resharded.
   - Built-in `presets.w4_per_channel` carries `range=Learned()`, which raises `ValueError` in Design 01's dynamic
     estimator; naive `float8_e8m0fnu` casts flush code `0x00` ($2^{-127}$) to `0.0` on XLA CPU DAZ/FTZ; and implicit
     N-D `(out, ..., in)` Conv assumptions clash with Equinox/Meristax `OIHW` `(C_out, C_in, kH, kW)` layouts.

1. **Uniform precision wastes bits on insensitive layers, while naive mixed-precision allocators fail at scale or pull
   SciPy into the core import path:**

   - Scoring layers with element-averaged `MSE` is non-additive across heterogeneous layer sizes, systematically
     over-protecting small layers and starving large projections in a bit-budget knapsack.
   - Keying sensitivity tables by Python tuples (`("q", "k", "v")`) violates JSON serialization; coupling rows directly
     to `QSpec` blocks `"keep_float"` unquantized candidates and 0-bit activation sites; and inner-loop greedy
     validation callbacks trigger $O(N \cdot K) \approx 1,200$ full model evaluations (for $N \approx 300$ layer groups
     and $K = 4$ candidate bitwidths).
   - Passing raw 70B bit counts (`~3e11` bits) alongside Fisher damages (`~1e-9`) directly into `scipy.optimize.milp`
     spans 20 orders of magnitude and breaks HiGHS `1e-7` feasibility tolerances, while emitting one `QuantPlan` `Rule`
     per leaf raises `ValueError` past `_MAX_PLAN_RULES = 1_000`.

1. **Misplaced multi-leaf algorithms and optimizer loops blur cross-library ownership:**

   - Putting iterative gradient `AdaRound` inside zero-Optax `lignax` forces a hand-rolled Adam loop over a linear
     quadratic surrogate (1,000x–10,000x slower than `gptq` for the same objective without post-activation
     nonlinearities); splitting `AWQ` block search via host callbacks breaks `jax.jit` and duplicates `meristax`'s
     cross-layer `SmoothQuant`/`RepQ-ViT` folding boundary; and `bias_correction` mutates sibling `.bias` leaves that
     `lignax.QuantPlan` never visits.

## Goals

- **Zero base-dependency regression and zero Design 01 schema churn:** Keep `import lignax` strictly on `jax>=0.11.1`
  and `ml-dtypes>=0.5.0` (zero eager `scipy`, Equinox, Flax, Optax, or ONNX imports), expose Design 02 behind three lazy
  submodules (`lignax.calibrate`, `lignax.ptq`, `lignax.allocate`) placed strictly above Tier 10 (`lifecycle.py`) in the
  AST-verified import DAG, and leave Design 01's `Format` required protocol, `Encoding`, `QSpec`, `QArray` (no
  per-column group-index permutation buffer `g_idx`), and `PlanManifest` v1 schemas untouched.
- **Single-pass outlier-resistant calibration and unified range-to-scale math:** Provide dual-layout (`"log_linear"`
  default for streaming activations with bounded relative bin width `1.56%–3.125%` across $[2^{-20}, 2^{16})$ for
  `percentile` and `mse`, `"linear"` for narrow/fixed-edge distributions) immutable `Histogram` containers with optional
  `valid_mask`, 64-bit overflow safety under `jax_enable_x64=False`, exact associative/commutative merges across `vmap`
  and multi-host shards, offline `minmax`/`percentile`/format-exact `mse` solvers, and a shared `scales_from_range` +
  `estimate_scales` + `CalibratedParams` bridge reconciling `0D` vs. `keepdims` scales and two-level `nvfp4` across
  `StaticQuantizer`, `LearnedQuantizer`, and `QArray`.
- **Bounded-memory, multi-GPU, reference-verified matrix PTQ:** Ship reusable `damped_cholesky` / `factor_hessian`
  (single reversed-Cholesky, `Precision.HIGHEST`, dead-channel decoupling without weight zeroing, bounded on-device
  adaptive damping) and left-looking static-`lax.scan` 2D `gptq` (`actorder: bool`, optional frozen-scale `perm`,
  explicit `OIHW` Conv adapter, transient GSPMD TP column-to-row resharding, and `QArray.compute_dtype` preserving input
  `W.dtype`) with $O(d_{\text{in}}^2)$ active workspace, stateless `grid_brackets` + `soft_round` / `soft_round_init`,
  `Provisional` closed-form `asymmetric_weight_target`, a lazy-provider `QuantPlan` PTQ applier returning JSON
  `PTQReport`, and opt-in `QArray` inspection in `lignax.hygiene.quantizer_health`.
- **Zero-SciPy LP-hull single-budget and normalized `lignax[milp]` multi-budget allocation:** Ship versioned JSON
  `SensitivityTable` (`schema_version=1`, string `group_id` + `members`, `"keep_float"` baseline, multi-cost dict,
  separate group-union vs. sample-average merges), strictly additive scorers (`sse`, `hessian_trace`,
  `fisher_diagonal`), a pure-Python Sinha-Zoltners LP-hull single-budget solver reporting an exact continuous LP lower
  bound and instance-specific optimality gap (typically `< 0.1%` on homogeneous multi-hundred-group tables without a
  dominant split group), a normalized lazy `scipy.optimize.milp` multi-budget solver verified against exact unscaled
  integer budgets at 70B scale, external $O(\log(1/\epsilon))$ `bisect_budget`, and compact
  `AllocationResult.to_quant_plan()` built on shared `lignax.paths.escape_glob_path`.
- **Reference-grounded CI verification (`>= 90%` combined branch coverage):** Verify numerical parity in CI (across both
  base and `--extra milp` environments combined via `coverage combine`) against `IST-DASLab/gptq`, ICML 2025 `GPTAQ`
  closed-form equations, Nagel et al. (ICML 2020) / `quic/aimet` soft-rounding equations, and `HAWQ-V3` /
  `scipy.optimize.milp`.

## Non-Goals

- Modifying Design 01's frozen `Format` required protocol, `QSpec` JSON schema, `QArray` fields (no `g_idx`), or
  `PlanManifest` v1 wire format.
- Adding runtime dependencies on Equinox, Flax, Optax, ONNX, ONNX Runtime, TensorRT, or eager `scipy`, or requiring any
  runtime, API, or spec changes in `auxinax` Designs `01`–`03` (only widening `auxinax`'s `[dependency-groups].dev` pin
  from `<0.2.0` to `<0.3.0`).
- Implementing iterative gradient-based `AdaRound` loops inside `lignax` (owned by `meristax` Design `05` using
  `optax`/`auxinax` over block-streamed post-activation reconstructions).
- Implementing multi-parameter / layer-topology PTQ transforms inside `lignax`: `Conv-BN` folding, `SmoothQuant`,
  `RepQ-ViT`, `AWQ` block search and upstream folding, `bias_correction`, `CLoQ`, JAX `DebugEffect` forward-pass
  streaming calibration collectors, and output-noise forward evaluation sweeps (all owned by `meristax` Design `05`,
  `docs/designs/05-calibration-and-ptq.md`).
- Shipping legacy uniform-int-only TensorRT `kl` calibration, unreferenced `actorder="group"` GPTQ heuristics,
  multi-gigabyte raw activation caching `X`, sibling `.bias` path guessing in PyTree appliers, or runtime grid-search
  `QSpec.range` descriptors.

## Critical User Journeys (CUJs)

### CUJ 1: Single-Pass Outlier-Safe Activation Calibration Across Multi-Host Shards

- **Given:** A model producing heavy-tailed `bfloat16` activations (outliers 500x larger than the bulk, padded token
  masks, and >5 billion total elements across batches) on a multi-host JAX cluster with default `jax_enable_x64=False`,
  targeting `presets.a8_static_per_tensor` or `presets.a8_learned_per_tensor`.
- **When:** A calibration driver (such as `meristax`'s streaming forward-pass collector or a standalone JAX loop)
  streams a single-use batch iterator through
  `lignax.calibrate.Histogram.observe(..., layout="log_linear", valid_mask=...)`, merges per-batch and per-host
  histograms via overflow-safe integer addition, and finalizes via `lignax.calibrate.mse(hist, spec)` (or `percentile`)
  followed by `.to_static_quantizer(spec)` or `.to_learned_quantizer(spec)`.
- **Then:** Calibration completes in one pass with bounded relative bin resolution (`1.56%–3.125%` across
  $[2^{-20}, 2^{16})$) and zero 32-bit count wraparound; merging batches or shards in any order yields bit-identical
  counts and identical calibrated parameters; `RangeDiagnostics` reports piecewise-uniform clipping estimates alongside
  exact `eps`-clamping and non-finite counts without duplicated scale math; and the resulting `StaticQuantizer` (`0D`
  `()` scale) or `LearnedQuantizer` passes Design 01's `mode="qdq"` and checkpoint contracts.

### CUJ 2: Bounded-Memory 4-Bit GPTQ Across Row- and Column-Sharded Tensor-Parallel Weights

- **Given:** A Transformer model in `bfloat16` sharded across a multi-GPU GSPMD TP mesh (row-sharded `P("tp", None)` on
  `q/k/v` and `gate/up`; column-sharded `P(None, "tp")` on `o_proj` and `down_proj`), a `QuantPlan` using
  `presets.w4_per_channel` (which has `range=Learned()`), `presets.nf4`, or `presets.nvfp4`, and a lazy per-group
  provider yielding `InputStats` ($H = \frac{1}{N} X^\top X$) with dead channels and one ill-conditioned layer.
- **When:** The engineer runs
  `lignax.ptq.quantize_plan(model, plan, stats_provider, stats_groups=..., method="gptq", actorder=True)` (or factors
  shared `HessianFactor` once per `q/k/v` group and calls `lignax.ptq.gptq` directly).
- **Then:** Peak Hessian scratch stays bounded to one active $O(d_{\text{in}}^2)$ group; `q/k/v` and `gate/up` factor
  their shared `H` once; `presets.w4_per_channel` resolves initial scales without `range=Learned` errors; column-sharded
  weights transiently reshard to `P("tp", None)` with zero inner-loop collectives and return per-child sharded `QArray`s
  preserving `compute_dtype="bfloat16"` (`compile_plan().fingerprint() == extract_manifest().fingerprint()`, since
  Design 01 `PlanManifest` hashes `compute_dtype`); dead channels degrade to RTN without zeroing weights; the
  ill-conditioned layer heals on-device via adaptive damping; `PTQReport` confirms zero `NaN`s and lower damped Hessian
  reconstruction loss than RTN on well-conditioned layers (flagging any regressions); and
  `lignax.quantizer_health(q_model, include_qarray=True)` confirms finite scales and non-saturated ranges (with
  `lignax.quantized_codes` available for code-distribution inspection).

### CUJ 3: Zero-SciPy Single-Budget and `lignax[milp]` Multi-Budget Mixed-Precision Allocation

- **Given:** A model whose layers (including coupled `q/k/v` decision groups, an unquantized `"keep_float"` baseline
  option, and optional `meristax` activation-site rows with `storage_bits=0`) are scored across candidate encodings
  (`int4`, `nf4`, `int8`, `keep_float`) using additive `score_hessian_trace` or `score_fisher_diagonal` across sharded
  scoring jobs.
- **When:** The engineer merges shard tables via `SensitivityTable.merge_groups` (or `merge_samples`), solves an
  average-4.5-bits-per-parameter budget using zero-SciPy `lignax.allocate.allocate_lp_hull(table, budget=...)` (or
  multi-budget `lignax.allocate.allocate_milp` with `lignax[milp]` installed, or `bisect_budget` with a validation
  callback), and calls `result.to_quant_plan()`.
- **Then:** Single-budget allocation runs in milliseconds with zero SciPy import and reports an exact continuous LP
  lower bound and instance-specific optimality gap (typically `< 0.1%` on homogeneous multi-hundred-group tables);
  multi-budget MILP normalizes both 70B-scale bit budgets and tiny Fisher damages to `O(1)` and verifies exact unscaled
  integer feasibility; `bisect_budget` finds a feasible allocation meeting the accuracy target within
  `[min_budget, max_budget]` in at most `max_evals` (`<= 12`) validation passes; and `to_quant_plan()` emits a
  glob-escaped `Rule(predicate=Or(Pattern(...)))` `QuantPlan` with `Rule(..., skip=True)` for kept float groups without
  exceeding `_MAX_PLAN_RULES = 1_000`.

### CUJ 4: Researcher Composition of Soft-Rounding Grid Brackets and Asymmetric Weight Pre-Shifts

- **Given:** A researcher implementing post-activation block `AdaRound` (e.g., in `meristax` Design `05` with `optax`)
  or sequential block-by-block ICML 2025 `GPTAQ` error propagation over `int4`, `fp4_e2m1fn`, `mxfp4`, or asymmetric
  `nf4` encodings, capturing paired float upstream activations $X$ and quantized-upstream activations $\tilde{X}$ to
  form $\tilde{H} = \frac{1}{N} \tilde{X}^\top \tilde{X}$ and cross-covariance
  $G = \frac{1}{N} \tilde{X}^\top (X - \tilde{X})$.
- **When:** The researcher calls `lignax.ptq.grid_brackets` + `lignax.ptq.soft_round` / `soft_round_init` inside a
  custom gradient loop, or computes `h_tilde_factor = lignax.ptq.factor_hessian(H_tilde)` and
  `w_eff = lignax.ptq.asymmetric_weight_target(w, g_cross, h_tilde_factor, alpha=...)` before calling
  `lignax.ptq.gptq(w_eff, h_tilde_factor, spec)`.
- **Then:** Asymmetric `NF4`, `IntFormat`, `FloatFormat`, and `float8_e8m0fnu` brackets are exact with zero `0/0` `NaN`s
  on saturated weights and zero private `lignax` imports; `asymmetric_weight_target` reduces asymmetric output error
  $\|W X^\top - \hat{W}\tilde{X}^\top\|_F^2$ below symmetric `gptq` without adding branching to the core `gptq` scan
  kernel; and the resulting `QArray`s pass `validate_codes_host` and `quantizer_health(..., include_qarray=True)`.

## Technical Plan (Architecture)

Design 02 layers three lazy, framework-free modules (`calibrate.py`, `ptq.py`, `allocate.py`) above Design 01's
`lifecycle.py` tier and factors shared primitives into Design 01's existing tiers (`numerics.py`, `paths.py`, `plan.py`,
`roles.py`, `hygiene.py`) without altering any Design 01 wire schema.

### 1. Module Topology, 15-Tier Import DAG, Packaging, and PyTree Role Isolation

```mermaid
flowchart TD
    L1["Tiers 0-4: errors, rounding, formats, spec, presets, numerics (scales_from_range)"]
    L15["Tier 5: export_ops"]
    L2["Tiers 6-7: packing, qarray, quantizer"]
    L3A["Tier 8: paths (escape_glob_path)"]
    L3B["Tier 9: plan (stat-node skip), roles (_map_tree_with_roles, leaf_roles), hygiene (opt-in QArray quantizer_health)"]
    L3C["Tier 10: lifecycle"]
    CAL["Tier 11: calibrate (Histogram, minmax, percentile, mse, estimate_scales, CalibratedParams)"]
    PTQ["Tier 12: ptq (InputStats, damped_cholesky, factor_hessian, gptq, grid_brackets, soft_round, quantize_plan)"]
    ALLOC["Tier 13: allocate (SensitivityTable, scorers, allocate_lp_hull, allocate_milp, bisect_budget)"]
    INIT["Tier 14: __init__ (PEP 562 lazy calibrate / ptq / allocate)"]
    MER["Meristax Design 05: streaming collectors, Conv-BN, SmoothQuant, RepQ-ViT, AWQ, bias_correction, AdaRound, CLoQ"]
    AUX["Auxinax Designs 01-03: zero runtime/API changes (dev cap <0.3.0)"]

    L1 --> L15 --> L2 --> L3A --> L3B --> L3C
    L3C --> CAL --> PTQ --> ALLOC --> INIT
    CAL --> MER
    PTQ --> MER
    ALLOC --> MER
    L3B -.-> AUX
```

- **Target release, dependency bounds (`v0.2.0`), and dual-environment CI:** Design 02 ships as `lignax v0.2.0` strictly
  after `lignax v0.1.2` is published to PyPI (preserving `v0.1.2` as a rollback baseline for `meristax` Designs
  `03`–`04` and `auxinax` Designs `01`–`02`). Base `[project.dependencies]` stays `["jax>=0.11.1", "ml-dtypes>=0.5.0"]`.
  Multi-budget exact allocation adds `[project.optional-dependencies] milp = ["scipy>=1.14.1"]` and adds `"scipy.**"` to
  `[tool.ty.analysis].allowed-unresolved-imports`. `scipy.optimize` (`milp`, `LinearConstraint`, `Bounds`) is imported
  strictly inside `allocate_milp(...)`; when `scipy` is absent, `allocate_milp` raises an `ImportError` recommending
  `pip install 'lignax[milp]'` or `allocate_lp_hull`. CI runs `uv run --locked coverage run --parallel-mode -m pytest`
  in the base environment (zero `scipy`, plus the isolated `--no-dev` banned-module check covering `scipy`,
  `lignax.calibrate`, `lignax.ptq`, and `lignax.allocate`), `--extra milp`, and the 4-CPU-device
  `XLA_FLAGS="--xla_cpu_enable_fast_math=false --xla_force_host_platform_device_count=4"` conformance/GSPMD pass, then
  merges branch coverage with `coverage combine` before enforcing `coverage report` (`fail_under = 90`). When `v0.2.0`
  lands, `meristax` Design `05` updates its dependency to `lignax>=0.2.0,<0.3.0` and `auxinax` widens its dev cap to
  `<0.3.0`.
- **15-tier acyclic runtime import DAG:** `_IMPORT_TIERS` in [tests/test_export_ops.py](../../tests/test_export_ops.py)
  extends from 12 tiers to 15 tiers: `calibrate` at Tier `11`, `ptq` at Tier `12`, `allocate` at Tier `13`, and
  `__init__` shifted to Tier `14`. Layers 1–3 (Tiers `0`–`10`) never import Design 02 modules. An isolated-subprocess
  import test asserts `import lignax` loads none of `lignax.calibrate`, `lignax.ptq`, `lignax.allocate`, `scipy`,
  `equinox`, `flax`, `optax`, or `onnx`.
- **PEP 562 lazy submodule loading:** [src/lignax/\_\_init\_\_.py](../../src/lignax/__init__.py) defines
  `__getattr__(name: str)` and `__dir__()` loading `"calibrate"`, `"ptq"`, and `"allocate"` via
  `importlib.import_module` on first access, paired with `if TYPE_CHECKING:` imports and `"calibrate"`, `"ptq"`,
  `"allocate"` in `__all__`. Top-level `lignax.minmax` remains the `MinMax()` singleton with zero symbol collision.
- **PyTree contracts, role isolation, and concrete-vs-JIT validation boundaries:**
  - All eight array-bearing Design 02 device containers (`Histogram`, `CalibratedParams`, `RangeDiagnostics`,
    `InputStats`, `HessianFactor`, `CholeskyStatus`, `GPTQDiagnostics`, `GridBrackets`) obey four PyTree registration
    invariants: `@dataclass(frozen=True, eq=False)`, `register_pytree_with_keys` emitting `GetAttrKey`, plain-primitive
    `aux_data` validated via `spec.validate_aux_data_object`, and zero shape/dtype/`None` validation inside
    `__post_init__` or `tree_unflatten` (Whole-Node Integrity and `_NoDirectOpsMixin` remain scoped to Design 01
    model-resident parameter/quantizer nodes, while Design 02 containers enforce explicit validation at solver entry
    points).
  - None of these containers is added to `paths.ATOMIC_NODE_TYPES` (reserved exclusively for model parameter/quantizer
    nodes), and `paths.iter_tree_leaves`, `paths.map_tree_leaves`, and `paths._is_direct_leaf` remain unchanged so
    `hygiene.tree_nbytes` counts all stat array bytes accurately and `roles.combine` stays intact. To prevent accidental
    inclusion inside a model PyTree from marking floating-point buffers (`min_val`, `max_val`, `xxt`, `x_sum`,
    `act_abs_sum`, `u_inv`, `scale`, `r_min`, `r_max`) as trainable or matching them under `QuantPlan` rules
    (`default=...`, `MinNdim(2)`), all eight array-bearing Design 02 containers set
    `_lignax_frozen_stat_node: ClassVar[bool] = True`:
    - In [src/lignax/roles.py](../../src/lignax/roles.py) (Tier 9), both entry points check
      `getattr(type(node), "_lignax_frozen_stat_node", False)` with zero upward runtime import from Tier 9 to Tiers
      11–12: (a) `leaf_roles(node)` flattens one level
      (`jtu.tree_flatten_with_path(node, is_leaf=lambda x: x is not node)`) and maps every direct non-`None`
      `GetAttrKey.name` child to `ROLE_QUANT_FROZEN` (`"quant.frozen"`), matching `meristax`'s
      `type(node).__module__.startswith("lignax.") -> lignax.leaf_roles(node)` delegation contract; and (b)
      `_map_tree_with_roles(node, leaf_fn)` (backing `roles()`, `trainable_mask()`, `decay_mask()`, and `partition()`)
      recursively traverses the stat subtree (including nested `CholeskyStatus` inside `HessianFactor` and
      `RangeDiagnostics` inside `CalibratedParams`) and calls `leaf_fn(leaf, ROLE_QUANT_FROZEN)` on every non-`None`
      descendant leaf while preserving `None`.
    - In [src/lignax/plan.py](../../src/lignax/plan.py) (Tier 9), `_evaluate_plan_matches` and `explain` already receive
      each leaf's `ancestors` tuple from `paths.iter_tree_leaves(model)`; any leaf whose `ancestors` contain a node with
      `getattr(type(anc), "_lignax_frozen_stat_node", False)` is classified as `"non_float"` (appended to
      `skipped_non_float` in `explain` and skipped by rule matching and quantization).
  - Pure-Python JSON/provenance records (`SensitivityTable`, `GroupSensitivity`, `CandidateScore`, `AllocationResult`,
    `AllocationReport`, `LeafPTQReport`, `PTQReport`) are `@dataclass(frozen=True)` with value equality (`eq=True`),
    strict `to_dict`/`from_dict`/`to_json`/`from_json` (`allow_nan=False` on `json.dumps` and strict `parse_constant`
    rejection of `NaN`/`Infinity` on `json.loads`, converting non-finite/unconverged/infeasible numeric fields to `None`
    / JSON `null`, plus exact-key validation), canonical SHA-256 `.fingerprint()`, and concise `__str__` summaries
    matching `PlanReport.__str__`.
  - **Concrete-vs-`jax.jit` validation boundary:** Host orchestrators and deserializers (`quantize_plan`,
    `Histogram.merge_host`, `InputStats.merge_host`, `SensitivityTable`, `allocate_*`) raise fail-closed Python
    `ValueError`s directly. JIT-traceable device primitives (`Histogram.observe`, `calibrate.{minmax, percentile, mse}`,
    `InputStats.observe`, `damped_cholesky`, `factor_hessian`, `gptq`, `grid_brackets`, `score_fisher_diagonal`)
    validate static Python arguments at trace time, record runtime data anomalies in device diagnostic flags
    (`nonfinite_count`, `bounds_mismatch`, `CholeskyStatus.nonfinite_input`, `GPTQDiagnostics.nonfinite_output_count`),
    and raise data-value `ValueError`s only when inputs are concrete (non-`jax.core.Tracer`).

### 2. Shared Core Consolidations (`numerics`, `paths`, `hygiene`)

- **Shared Layer-1 `numerics.scales_from_range` ([src/lignax/numerics.py](../../src/lignax/numerics.py)):**

  ```python
  def scales_from_range(
      r_min: Array,
      r_max: Array,
      encoding: Encoding,
      *,
      eps: float = 1e-7,
      zero_fallback_scale: float | None = None,
      centered_zero_point: bool = False,
      global_amax: Array | None = None,
  ) -> tuple[Array, Array | None, Array | None, Array, Array]:
      ...
  ```

  - Returns `(scale, zero_point, global_scale, eps_clamped, scale_clamped)`, where `eps_clamped` and `scale_clamped` are
    elementwise `bool_` arrays matching `scale.shape`, and `zero_point` has dtype `encoding.format.native_dtype` (or
    `None` when symmetric or non-`IntFormat`). Handles single-level `float32`, `float8_e8m0fnu` (`_quantize_e8m0_scale`,
    flagging `scale_clamped` when clamping to `[2^-127, 2^127]`), `float8_e4m3fn` (`_quantize_e4m3_scale`, flagging
    `scale_clamped` when clamping to `[2^-9, 448.0]`), asymmetric zero-inclusive `IntFormat` zero points, and two-level
    `nvfp4` / `make_nf4(two_level_scale=True)` (computing FP32 `global_scale` from `global_amax`—shaped broadcastable to
    `r_min`/`r_max`, typically scalar `()` or `(1,) * r_min.ndim`—or `max(|r_min|, |r_max|)`, OR-broadcasting any outer
    `global_scale` `eps`-clamping into `eps_clamped`, and quantizing inner `float8_e4m3fn` block scales). When a channel
    or block has zero span (`raw_s == 0.0`), `zero_fallback_scale` supplies the substitute scale (defaulting to `1.0`
    when `None`, floored at `eps`, setting `eps_clamped = True` iff the substitute scale is `< eps`, and setting
    `scale_clamped` iff format clamping applies to the substitute scale); `centered_zero_point=True` selects the
    centered zero-point fallback (`0.0` for signed ints, `round((qmin + qmax) / 2)` for unsigned ints, cast to
    `encoding.format.native_dtype`) used by `LearnedQuantizer.from_range`.
  - `StaticQuantizer.from_range`, `LearnedQuantizer.from_range`
    ([src/lignax/quantizer.py](../../src/lignax/quantizer.py)), and `lignax.calibrate` delegate single-level scale
    derivation to `numerics.scales_from_range` (passing `centered_zero_point=True` in `LearnedQuantizer.from_range` to
    preserve its Design 01 zero-range asymmetric behavior), with `from_range` adding fail-closed concrete checks on
    non-finite bounds and `r_min > r_max` (preserving `0D` `()` scale output for standalone `Tensor()` activations so
    `meristax` Design `04` checkpoints and `export_ops` stay backward-compatible).

- **Shared `paths.escape_glob_path` ([src/lignax/paths.py](../../src/lignax/paths.py)):**

  ```python
  def escape_glob_path(path: str) -> str: ...
  ```

  - Splits `path` via `split_unescaped_dots` and applies Python's standard-library `glob.escape(segment)` (escaping
    literal `*`, `?`, `[`) within each segment before rejoining with `.`. Metacharacter-free canonical leaf paths remain
    unchanged and register in `Or._exact_paths` for $O(1)$ lookup ([src/lignax/plan.py](../../src/lignax/plan.py)),
    while escaped metacharacter paths match exact characters via `Or._fallback`. Shared between `lignax.allocate` and
    `meristax`'s weight-plan builder.

- **Opt-in `QArray` inspection in `hygiene.quantizer_health` ([src/lignax/hygiene.py](../../src/lignax/hygiene.py)):**

  ```python
  def quantizer_health(
      model: Any,
      frozen: Any = None,
      *,
      partition_axes: tuple[str, ...] | None = None,
      include_qarray: bool = False,
  ) -> dict[str, Any]:
      ...
  ```

  - Preserves Design 01's exact signature (`partition_axes: tuple[str, ...] | None = None`, rejecting bare `str` with
    `TypeError`), validates `type(include_qarray) is bool` (`TypeError` otherwise), and preserves Design 01's default
    behavior (`include_qarray=False` skips `QArray` leaves after `_check_integrity`, keeping existing
    `tests/test_hygiene.py` assertions intact, preventing frozen QLoRA base weights from polluting QAT rollups, and
    avoiding extra quantization work inside JIT QAT telemetry loops).
  - Retains the exact existing 5-key `per_leaf` schema across `FakeQuantized`, `StaticQuantizer`, `LearnedQuantizer`,
    and (when `include_qarray=True`) `QArray`: `scale_min`, `scale_max`, `scale_at_eps_fraction` (`0.0` on `QArray` and
    `StaticQuantizer`, since neither retains `eps`), `nonfinite_scale_count`, and `saturation_fraction` (pointing
    code-distribution inspection to `hygiene.quantized_codes`).
  - When `include_qarray=True`, inspects `QArray` leaves by calling `leaf._check_integrity()`, locally unpacking
    sub-byte `values` if `leaf.packed=True`, decoding `float8_e8m0fnu` scale extrema in `uint8` code order (avoiding XLA
    CPU DAZ/FTZ flushing of `0x00`), computing `eff_scale = scale * global_scale` on two-level encodings, and computing
    `saturation_fraction` as `(decoded_codes <= qmin) | (decoded_codes >= qmax)` for `IntFormat`/`FloatFormat` (via
    `fmt.decode`) and `(raw_idx == 0) | (raw_idx == len(fmt.levels) - 1)` for `CodebookFormat` (returning `0.0` when
    `values.size == 0` and reducing numerator/denominator counts via `_psum_over(..., axes)` under `partition_axes`).
    Pre-encode `NaN -> 0` solver poisoning is caught fail-closed inside `gptq` and `quantize_plan` prior to encoding.
  - Feeds global `scale_min`, `scale_max`, `nonfinite_scale_count`, and `saturation_fraction` rollups identically to
    `FakeQuantized` (standalone weightless `StaticQuantizer` leaves have `weight=None` and do not contribute to global
    `saturation_fraction`).

### 3. Single-Pass Outlier-Safe Range Calibration (`lignax.calibrate`)

- **Dual-Layout Overflow-Safe `Histogram` PyTree:**

  - Static `aux_data`: `layout: Literal["log_linear", "linear"]`, `num_bins: int`, `exp_min: int = -20`,
    `exp_max: int = 15`, `mantissa_bits: int = 5`.

    - For `"log_linear"` defaults, monotonic signed buckets cover `1,152` negative bins + `1` exact-zero center bin
      (index `1152`) + `1,152` positive bins = `2,305` total bins (`2 * (15 - (-20) + 1) * 2^5 + 1`). Because IEEE-754
      mantissa bucketing partitions each binary octave $[2^e, 2^{e+1})$ linearly into $32$ bins of width $2^e / 32$,
      relative bin width spans `1.5625%–3.125%` (worst-case `3.125%`, midpoint error `<= 1.5625%`) across
      $[2^{-20}, 2^{16})$. Bin edges are globally constant and data-independent.

  - Dynamic array children (`GetAttrKey`), parameterized over leading `scale_shape` (`()` for `Tensor()`, kept dims for
    `Channel(...)`):

    - `counts_lo: uint32[*scale_shape, B]`, `counts_hi: uint32[*scale_shape, B]` (split 64-bit unsigned integer counts).
    - `min_val: float32[*scale_shape]` (initialized `+inf`), `max_val: float32[*scale_shape]` (initialized `-inf`).
    - `linear_lo: float32[*scale_shape] | None`, `linear_hi: float32[*scale_shape] | None` (present iff
      `layout == "linear"`).
    - `sample_count_lo: uint32[*scale_shape]`, `sample_count_hi: uint32[*scale_shape]` (per-`scale_shape` so per-channel
      masked `percentile` tracks exact valid sample counts per slice), `nonfinite_count_lo: uint32[*scale_shape]`,
      `nonfinite_count_hi: uint32[*scale_shape]`, `underflow_count_lo: uint32[*scale_shape]`,
      `underflow_count_hi: uint32[*scale_shape]`, `overflow_count_lo: uint32[*scale_shape]`,
      `overflow_count_hi: uint32[*scale_shape]`, plus scalar `bounds_mismatch: bool_`.

  - **Exact 64-bit associative carry addition under `jax_enable_x64=False`:**

    - Device merge (`Histogram.merge(a, b)`) computes `lo = a_lo + b_lo`, `carry = (lo < a_lo).astype(jnp.uint32)`,
      `hi = a_hi + b_hi + carry`. Unsigned 64-bit counters represent up to $2^{64} - 1$ elements (wrapping only at
      $2^{64}$) and follow the same split-64-bit `(lo, hi)` `uint32` convention used by `meristax`'s multi-host
      `process_allgather` collectors. Under `layout == "linear"`, merging two non-empty histograms with differing
      `linear_lo` or `linear_hi` sets `bounds_mismatch = True` (empty histograms act as exact monoid identities and
      adopt the non-empty partner's `linear_lo`/`linear_hi`).
    - `Histogram.merge_host(histograms: Sequence[Histogram]) -> Histogram` executes strictly in pure NumPy `uint64` on
      CPU (zero JAX device calls, safe inside `jax.debug.callback` host callbacks) and fails closed (`ValueError`) on
      mismatched `(layout, num_bins, exp_min, exp_max, mantissa_bits)`, mismatched `linear_lo`/`linear_hi`, or
      `bounds_mismatch == True`. Host helper `Histogram.counts_u64() -> np.ndarray` recombines `(counts_lo, counts_hi)`
      into a CPU `np.uint64` array.

  - **Granularity and binning contract (`Histogram.observe`):**

    ```python
    @classmethod
    def observe(
        cls,
        x: Array,
        encoding_or_spec: Encoding | QSpec | None = None,
        *,
        layout: Literal["log_linear", "linear"] = "log_linear",
        reduce_axes: tuple[int, ...] | None = None,
        keepdims: bool | None = None,
        valid_mask: Array | None = None,
        linear_bounds: tuple[Array, Array] | None = None,
        num_bins: int | None = None,
        exp_min: int = -20,
        exp_max: int = 15,
        mantissa_bits: int = 5,
        max_channels: int = 16384,
    ) -> Histogram:
        ...
    ```

    - `encoding_or_spec` and `reduce_axes` are mutually exclusive (`ValueError` if both are supplied; if both are
      `None`, reduces all axes to `scale_shape = ()`). When `keepdims is None`, infers `True` for both `Channel` and
      `Tensor(reduce_axes=(...))` granularities (and `False` only for full-tensor `Tensor(reduce_axes=None)` or when
      `encoding_or_spec is None`). Under `layout == "log_linear"`, `num_bins` defaults to `None` (derived as
      `2 * (exp_max - exp_min + 1) * 2**mantissa_bits + 1`, raising `ValueError` if an explicit `num_bins` disagrees);
      under `layout == "linear"`, `num_bins` defaults to `2048` and ignores `exp_min`/`exp_max`/`mantissa_bits`.
    - Rejects `Block` and `Block2D` granularities (`ValueError`, directing callers to direct-array
      `minmax`/`percentile`/`mse`) and guards `Channel` cardinality against `max_channels` (preventing multi-GB
      per-channel histograms).
    - Validates `x` via `rounding._check_real_floating`, promotes to `float32`, applies optional `valid_mask` (boolean
      array broadcastable to `x.shape`), counts masked-in non-finite entries into `nonfinite_count`, updates
      `min_val`/`max_val` with `initial=±inf`, and indexes bins with zero `searchsorted`:
      - `"log_linear"`: extracts IEEE-754 sign, biased exponent, and top `mantissa_bits` via
        `lax.bitcast_convert_type(x_f32, jnp.uint32)`. To avoid GPU global atomic contention on post-ReLU exact-`0.0`
        activations, counts `valid_finite & (x_f32 == 0.0)` via a parallel `jnp.sum` reduction fused alongside the
        summary counters, routes exact-zero, masked-out, and non-finite entries to out-of-bounds sentinel bin index `B`
        under `.at[idx].add(1, mode="drop")`, and adds the reduced `zero_count` once into the center bin (`1152`) after
        the scatter. Maps `0 < |x| < 2^{exp_min}` to the innermost signed bin (+ `underflow_count`) and
        `|x| >= 2^{exp_max + 1}` to the outermost signed bin (+ `overflow_count`).
      - `"linear"`: requires `linear_bounds=(lo, hi)` (accepting both concrete and traced arrays under `jax.jit`;
        validating finite `lo <= hi` strictly when concrete and setting `bounds_mismatch = True` on non-finite or
        inverted runtime bounds under `jit`), computes `floor((x - lo) * inv_w)` with edge clamping tracking
        `underflow_count`/`overflow_count`, and maps constant `lo == hi` finite in-range samples to bin `0`.
    - Empty batches (`sample_count == 0`) act as exact monoid identities under `merge` and `merge_host`.

- **Encoding-Level Dynamic Scale Estimator (`calibrate.estimate_scales`):**

  ```python
  def estimate_scales(
      x: Array,
      encoding_or_spec: Encoding | QSpec,
      *,
      eps: float | None = None,
  ) -> CalibratedParams:
      ...
  ```

  - Computes dynamic scales directly from `encoding` (`estimate_absmax` when symmetric else zero-inclusive
    `estimate_minmax`, or invoking `spec.range.estimate` for `(scale, zp, gs)` when a `CustomRangeEstimator` is provided
    while computing `r_min`/`r_max` from `x` for `CalibratedParams` and `RangeDiagnostics(method="estimate")`),
    bypassing `numerics._estimate_dynamic`'s `ValueError` on `Fixed` and `Learned`. Resolves `eps` to `spec.eps` when
    given a `QSpec` and `eps is None`, otherwise `1e-7`. Fails closed (`ValueError`) on concrete non-finite `x`.
    Built-in presets such as `presets.w4_per_channel` (`range=Learned()`) and `meristax` Design `05` `AWQ` trial-scale
    evaluations call this directly without mutating `QSpec.range`.

- **Offline Range Solvers and `CalibratedParams` Finalizer Bridge:**

  - `calibrate.minmax(source: Array | Histogram, encoding_or_spec: Encoding | QSpec, *, eps: float | None = None) -> CalibratedParams`
  - `calibrate.percentile(source: Array | Histogram, encoding_or_spec: Encoding | QSpec, *, percentile: float = 99.99, eps: float | None = None) -> CalibratedParams`
    - Validates `50.0 < percentile <= 100.0`. For symmetric encodings, takes the one-sided quantile of `|x|` at
      `percentile` (`[-t, +t]`); for asymmetric encodings, takes two-sided signed quantiles at
      `[(100 - percentile) / 2, 100 - (100 - percentile) / 2]` and enforces zero-inclusive `[min(lo, 0), max(hi, 0)]`.
      Uses piecewise-uniform within-bin CDF interpolation on `Histogram` (anchoring outer overflow/underflow tail bins
      with `[hist.min_val, hist.max_val]`; for symmetric encodings on an asymmetric `"linear"` `Histogram` where
      `lo != -hi`, constructs the folded `|x|` CDF by merging positive and negative bin intervals mapped to `[|a|, |b|]`
      and splitting any bin straddling `0.0`) or exact order statistics on `Array`.
  - `calibrate.mse(source: Array | Histogram, encoding_or_spec: Encoding | QSpec, *, num_candidates: int = 100, min_shrink: float = 0.2, p_norm: float = 2.0, eps: float | None = None) -> CalibratedParams`
    - Validates `isinstance(num_candidates, int)` with `num_candidates >= 2`, `0.0 < min_shrink < 1.0`, and
      `p_norm > 0.0`, and forces `"nearest"` rounding during offline `mse` evaluation (rejecting
      `rounding == "stochastic"` with `ValueError`, since `mse` accepts no PRNG `key`).
    - Evaluates candidate clipping thresholds inside a constant-memory `jax.lax.scan`, snapping every trial scale
      through `numerics.scales_from_range` (including `float8_e8m0fnu`, `float8_e4m3fn`, and two-level `nvfp4` scale
      quantization) and evaluating `|x - fake_quant(x)|^p_norm` via `Format.quantize_elements` on the array or
      density-weighted bin midpoints (anchored on `[hist.min_val, hist.max_val]`).
    - Deterministic static candidate grid (`M = num_candidates`):
      - `float8_e8m0fnu`: fixed static `M_e8m0 = 16` candidate exponents `e_max - 15 .. e_max` (derived from
        `floor(log2(raw_amax / qmax))`, clamped to `[-127, 127]`), independent of `num_candidates` for constant-shape
        `jax.jit`.
      - Other formats on `Histogram`: `M // 2` log-spaced thresholds from `max(min_shrink * raw_amax, median_abs)` to
        `raw_amax` plus the remaining `M - M // 2` empirical CDF quantiles spaced evenly across `[90%, 100%]`.
      - Other formats on direct `Array`: 2-stage static scan with `M_coarse = M // 2` log-spaced thresholds from
        `min_shrink * raw_amax` to `raw_amax` (or `1e-3 * raw_amax` when `raw_amax > 10 * rms`, floored at `eps`)
        followed by `M - M_coarse` linearly spaced fine candidates across
        `[0.5 * t_coarse, min(2.0 * t_coarse, raw_amax)]`.
      - Asymmetric (`symmetric=False`): initializes `(r_min, r_max)` from `(min(raw_min, 0), max(raw_max, 0))`, then
        runs 2 passes of
        `(sweep r_max holding r_min fixed over max(1, M // 4) candidates, then sweep r_min holding r_max fixed over max(1, M // 4) candidates)`
        enforcing `r_min <= 0 <= r_max`.
      - Two-level `nvfp4` / two-level `nf4`: fixes outer FP32 `global_scale` once from unclipped tensor
        `raw_amax / (qmax * 448.0)` and sweeps inner block clipping thresholds independently per block via
        `scales_from_range(..., global_amax=raw_amax)`. On `Array` inputs with `Channel`, `Block`, or `Block2D`
        granularity, selects the optimal threshold independently per channel/block.
  - **Defaults and fail-closed guards:** All three solvers resolve `eps` to `spec.eps` (when given a `QSpec` and
    `eps is None`) or `1e-7`, and fail closed (`ValueError`) on concrete `sample_count == 0`, `nonfinite_count > 0`,
    `bounds_mismatch == True`, or `r_min > r_max`.
  - **`CalibratedParams` container and target bridges:** Device PyTree (`_lignax_frozen_stat_node = True`) holding
    dynamic children `(scale, optional zero_point, optional global_scale, r_min, r_max, diagnostics: RangeDiagnostics)`
    with optional `zero_point`/`global_scale` children gated strictly on static `Encoding` (matching `QArray` /
    `StaticQuantizer`), and `(encoding, eps)` in static `aux_data`. `RangeDiagnostics` is a device PyTree
    (`_lignax_frozen_stat_node = True`) storing `method: Literal["minmax", "percentile", "mse", "estimate"]` (static
    `aux_data`), `raw_min`, `raw_max`, `clipped_min`, `clipped_max`, `clipping_fraction`, `eps_clamped`,
    `scale_clamped`, `degenerate_fallback: bool_[*scale_shape]` (flags zero-span `raw_s == 0` slices that used
    `zero_fallback_scale`), and explicit split-64-bit `uint32[*scale_shape]` fields `sample_count_lo`,
    `sample_count_hi`, `nonfinite_count_lo`, `nonfinite_count_hi`, `underflow_count_lo`, `underflow_count_hi`,
    `overflow_count_lo`, and `overflow_count_hi`.
    - `.to_static_quantizer(spec: QSpec, *, target_shape: tuple[int, ...] | None = None) -> StaticQuantizer`: validates
      `spec.encoding == self.encoding`, reshapes `Tensor(reduce_axes=None)` scales to `0D` `()` when
      `target_shape is None` (matching Design 01 / `meristax` Design `04` standalone activation contracts) or to
      `Encoding.layout(target_shape, ...).scale.shape` when `target_shape` is supplied, normalizes `spec.range` to
      `Fixed` (`fixed`), and supports two-level `global_scale` via `StaticQuantizer.from_parts`.
    - `.to_learned_quantizer(spec: QSpec) -> LearnedQuantizer`: validates `spec.encoding == self.encoding`,
      `isinstance(spec.range, Learned)` (matching `LearnedQuantizer.from_range`), and single-level `float32` scale
      constraints, and constructs `LearnedQuantizer.from_range(r_min, r_max, spec)`.
    - `.quantize(x: Array, spec_or_encoding: QSpec | Encoding, *, compute_dtype: DTypeLike | None = None) -> QArray`:
      validates matching `Encoding`, rejects `rounding == "stochastic"` (`ValueError`, no PRNG `key` argument),
      broadcasts/reshapes `0D` `Tensor()` scales to `(1,) * x.ndim` matching `Encoding.layout(x.shape, ...)`, and emits
      an unpacked live `QArray(packed=False)` preserving `x.dtype` when `compute_dtype is None`.

### 4. Bounded-Memory Matrix PTQ & Soft-Rounding Primitives (`lignax.ptq`)

```mermaid
flowchart LR
    STATS["InputStats monoid (xxt, x_sum, act_abs_sum, 64-bit counts)"] --> FH["factor_hessian (single reversed-Cholesky, dead-col decouple, adaptive damp)"]
    FH --> |"HessianFactor (reused by q/k/v, gate/up, CLoQ)"| PRE["Optional Provisional asymmetric_weight_target"]
    PRE --> RESHARD["Transient GSPMD TP reshard: P(None, tp) -> P(tp, None)"]
    RESHARD --> GPTQ["Left-looking static-lax.scan gptq (Precision.HIGHEST, Layer 1 numerics)"]
    GPTQ --> GUARD["In-scan pre-encode finiteness count + QArray(packed=False, compute_dtype=W.dtype)"]
    GUARD --> REPORT["GPTQDiagnostics + PTQReport (manifest_fingerprint) + quantizer_health"]
```

- **`InputStats` Associative Running-Sum Monoid:**

  - `@dataclass(frozen=True, eq=False)` PyTree (`_lignax_frozen_stat_node = True`) storing float32 running sums
    `xxt: float32[d_in, d_in]` (accumulated with `precision=jax.lax.Precision.HIGHEST` after casting
    `bfloat16`/`float16` inputs to `float32` so squared entries never overflow FP16 `65504`), `x_sum: float32[d_in]`,
    `act_abs_sum: float32[d_in]`, and scalar `()` split-64-bit `uint32` row-count fields `sample_count_lo`,
    `sample_count_hi`, `nonfinite_count_lo`, and `nonfinite_count_hi`.
  - `InputStats.observe(x: Array, *, valid_mask: Array | None = None) -> InputStats` flattens leading batch/token axes
    `(..., d_in) -> (N, d_in)` (Conv callers extract `im2col` patches into `(..., d_in)` before calling `observe`),
    validates `valid_mask.shape == x.shape[:-1]` when supplied, counts masked-in rows containing any non-finite entry
    into `nonfinite_count`, zeroes masked-out and non-finite rows before accumulation, and supports associative
    `.merge(a, b)` and host NumPy `.merge_host(seq)`. Normalized views `.hessian()` (`xxt / N`), `.mean()`
    (`x_sum / N`), and `.act_abs_mean()` (`act_abs_sum / N`) divide by exact 64-bit `N` and fail closed (`ValueError`)
    on concrete `sample_count == 0` or `nonfinite_count > 0`.

- **Single Reversed-Cholesky (`damped_cholesky`, `factor_hessian`, `HessianFactor`):**

  - `CholeskyStatus` (`_lignax_frozen_stat_node = True`) holds scalar device fields `converged: bool_`,
    `effective_damping: float32`, `damp_retries: int32`, `dead_columns: int32`, and `nonfinite_input: bool_`.
  - `damped_cholesky(h: Array, *, percdamp: float = 0.01, adaptive_damping: bool = True, max_damp_retries: int = 6) -> tuple[Array, CholeskyStatus]`
    validates `percdamp > 0` (`ValueError`), short-circuits immediately to
    `(I, CholeskyStatus(converged=False, nonfinite_input=True, ...))` if `~jnp.all(jnp.isfinite(h))`, symmetrizes
    $H \leftarrow \frac{1}{2}(H + H^\top)$ in `float32`, identifies dead columns (`dead = diag(H) <= 0`), decouples them
    (`H[dead, :] = 0; H[:, dead] = 0; H[dead, dead] = 1.0`, never zeroing `W`), computes base damping
    $\lambda_0 = \text{percdamp} \cdot \text{mean}(\text{diag}(H_{\text{active}}))$ (when all columns are dead, returns
    `(I, CholeskyStatus(converged=True, effective_damping=0.0, damp_retries=0, dead_columns=d_in, nonfinite_input=False))`),
    adds $\lambda$ exclusively to active (`~dead`) diagonal entries (keeping `dead` diagonals at `1.0`), and executes a
    bounded on-device `jax.lax.while_loop` (`retry < max_damp_retries`, escalating $\lambda \leftarrow 10\lambda$ while
    `~jnp.all(jnp.isfinite(L) & (jnp.diag(L) > 0))`, falling back to `L = I` with `converged=False` on exhaustion).
    Exposed directly for reuse by `meristax` Design `05` `CLoQ`.
  - `factor_hessian(h_or_stats: Array | InputStats, *, percdamp: float = 0.01, adaptive_damping: bool = True, max_damp_retries: int = 6, actorder: bool = False, perm: Array | None = None) -> HessianFactor`
    validates `not (actorder and perm is not None)`, records `dead_mask = (jnp.diag(H) <= 0)` in **original
    (unpermuted)** column order, sets `perm = jnp.argsort(-jnp.diag(H))` when `actorder=True` (explicit
    concrete-validated 1D bijection when `perm` is supplied; identity `jnp.arange(d_in)` otherwise, with inverse
    `inv_perm`), permutes $H_p = H[\text{perm}, :][:, \text{perm}]$, and computes the upper-triangular inverse Cholesky
    factor $U$ ($U^\top U = (H_p + \lambda I_{\text{active}})^{-1}$) in **one** reversed Cholesky plus one triangular
    solve ($P$ reverses `[::-1, ::-1]`): $L_{\text{rev}} = \text{cholesky}(P(H_p + \lambda I_{\text{active}})P)$ and
    $U = P\,\text{solve\_triangular}(L_{\text{rev}}, I, \text{lower}=\text{True})\,P$, returning
    `HessianFactor(u_inv=U, perm=perm, inv_perm=inv_perm, dead_mask=dead_mask, status=status)` reusable across sibling
    `q/k/v` and `gate/up` projections regardless of per-weight `QSpec`.

- **2D Left-Looking Static-`lax.scan` `gptq` and Explicit `OIHW` Conv Adapter:**

  ```python
  def gptq(
      weight: Array,
      hessian: Array | InputStats | HessianFactor,
      spec_or_encoding: QSpec | Encoding,
      *,
      block_size: int = 128,
      percdamp: float | None = None,
      actorder: bool | None = None,
      dynamic_groups: bool = False,
      perm: Array | None = None,
      adaptive_damping: bool | None = None,
      scale: Array | None = None,
      zero_point: Array | None = None,
      global_scale: Array | None = None,
      compute_dtype: DTypeLike | None = None,
      return_info: bool = False,
  ) -> QArray | tuple[QArray, GPTQDiagnostics]:
      ...

  def fold_weight_2d(
      weight: Array,
      encoding: Encoding,
      *,
      out_axis: int = 0,
  ) -> tuple[Array, tuple[int, ...], Encoding]:
      ...

  def unfold_qarray_nd(
      qarray: QArray,
      orig_shape: tuple[int, ...],
      orig_encoding: Encoding,
      *,
      out_axis: int = 0,
  ) -> QArray:
      ...

  def gptq_conv(
      weight: Array,
      hessian: Array | InputStats | HessianFactor,
      spec_or_encoding: QSpec | Encoding,
      *,
      out_axis: int = 0,
      **gptq_kwargs: Any,
  ) -> QArray | tuple[QArray, GPTQDiagnostics]:
      ...
  ```

  - **2D core and Conv contract:** `gptq` requires `weight.ndim == 2` `(d_out, d_in)` and `H.shape == (d_in, d_in)`.
    `gptq_conv` calls `fold_weight_2d` to move `out_axis` to axis `0`, row-major flatten remaining axes
    (`d_in = prod(W.shape[1:])` on Equinox/Meristax `OIHW` `(C_out, C_in, kH, kW)`, matching `per_channel_conv2d` and
    `im2col`), and adapt `encoding`: accepting `Tensor`, `Channel` (preserving `out_axis` and mapping contracting reduce
    axes to `(-1,)`), or trailing-axis `Block(-1, G)` whose block size divides `W.shape[-1]` (rejecting all other
    `Block`/`Block2D` granularities with `ValueError`). Explicit N-D `scale` / `zero_point` arguments passed to
    `gptq_conv` are folded identically to `weight` before calling `gptq`, and `unfold_qarray_nd` restores original N-D
    `values`, `scale`, and `zero_point` shapes via `QArray.from_parts`. Callers with stacked `lax.scan` `(L, out, in)`
    weights `jax.vmap` explicitly over axis `0`.
  - **Fail-closed flag, granularity, and preset guards:**
    - Rejects `rounding == "stochastic"` (`ValueError`).
    - When `hessian` is already a pre-factored `HessianFactor`, rejects any explicitly provided factoring kwargs
      (`percdamp`, `actorder`, `perm`, `adaptive_damping` not `None`, raising `ValueError`); when `hessian` is an
      `Array` or `InputStats`, defaults resolve to `percdamp=0.01`, `actorder=False`, `adaptive_damping=True`.
    - Under default `dynamic_groups=False` (frozen scales), supports all Design 01 2D weight granularities (`Tensor`,
      `Channel((-1,))`, `Channel((-2,))`, `Block(-1, G)`, `Block(-2, G)`, and `Block2D` such as `presets.nvfp4_2d`) via
      `(row, col)` scale indexing.
    - Rejects `dynamic_groups=True` when combined with `actorder=True`, `perm is not None`, `scale is not None`,
      two-level encodings (`nvfp4`, two-level `nf4`), `Block2D`, or non-`Block(-1, G)` granularities (`ValueError`;
      never adds `g_idx` to `QArray`). When `dynamic_groups=True` on single-level `Block(-1, G)`, requires
      `block_size % G == 0` (`G <= block_size`) so every `G`-column group sits entirely inside the pulled `W_blk` window
      whose prior error fronts are already flushed.
    - Resolves initial scales via `calibrate.estimate_scales` when `scale is None` (handling `presets.w4_per_channel`'s
      `range=Learned()`) and defaults `compute_dtype` to `weight.dtype` (preserving
      `compile_plan().fingerprint() == extract_manifest().fingerprint()`).
  - **Left-looking pull-based static-`lax.scan` algorithm:** Pads `d_in` to
    `D_pad = ceil(d_in / block_size) * block_size` (zeros on `W_perm`, identity `1` on padded diagonal of `U`, clamping
    padded column indices `col >= d_in` to valid dummy scale/perm indices with zeroed error contribution). Outer
    `lax.scan` over `k = 0 .. n_blocks - 1` keeps `W_perm` read-only, carries `Err: float32[d_out, D_pad]` and scalar
    `nonfinite_output_count: int32`, and emits encoded block codes `q_blk: native[d_out, B]` as scan output `ys` (under
    `dynamic_groups=True`, also emitting recomputed per-group `scale_blk` and optional `zp_blk` shaped `[d_out, B // G]`
    in `ys`, avoiding carrying full `Q_codes` or mutable scale buffers):
    1. Pulls all prior-block error updates in one constant-shape `Precision.HIGHEST` GEMM:
       `W_blk = W_perm[:, k*B:(k+1)*B] - lax.dot_general(Err, U[:, k*B:(k+1)*B], ..., precision=Precision.HIGHEST)`.
    1. Inner `lax.scan` over `j = 0 .. B - 1` scales column `j` in `float32` (decoding `float8_e8m0fnu` via Design 01's
       `numerics._decode_e8m0_scale_parts`—which splits E8M0 exponents into float32 factors immune to XLA CPU `0x00`
       DAZ/FTZ flushing—indexing frozen original scales via `perm[k*B + j]`, or recomputing fresh `G`-column scales via
       `lax.cond((j % G) == 0, ...)` over `lax.dynamic_slice_in_dim(W_blk, j, G, axis=1)` when `dynamic_groups=True`),
       increments `nonfinite_output_count` on `~jnp.isfinite(w_j) | ~jnp.isfinite(v_j)` (masked strictly to
       `k*B + j < d_in`) **before** `Format.encode` / `_encode_scaled` can replace `NaN` with `0`, quantizes via Layer 1
       primitives (never calling `QArray.dequantize`, preventing `export_ops` trace-state leakage and avoiding
       `searchsorted` temporaries), computes `err_j = (w_j - w_hat_j) / U_bb[j, j]` (zeroed for padded columns), updates
       trailing block columns `W_blk -= outer(err_j, triu(U_bb, k=1)[j])`, and emits `err_j` and `q_j`.
    1. Writes `err_blk` into `Err` via `lax.dynamic_update_slice`, reshapes scan output `ys` to `[d_out, D_pad]`, slices
       `:d_in` (and under `dynamic_groups=True`, reshapes emitted `scale_blk` / `zp_blk` and slices `:(d_in // G)`),
       applies `inv_perm`, and returns `QArray.from_parts(..., packed=False)`. `gptq` records runtime device anomalies
       in `GPTQDiagnostics` without raising Python exceptions on device values inside `gptq` (while `quantize_plan`
       fails closed on `nonfinite_input` or `nonfinite_output_count > 0`). When `return_info=True`, emits
       `GPTQDiagnostics` (`rtn_hessian_loss`, `hessian_loss_after`, `dead_columns`, `effective_damping`, `damp_retries`,
       `cholesky_converged`, `fell_back_to_rtn = ~cholesky_converged | (dead_columns == d_in)`, `nonfinite_input`,
       `nonfinite_output_count`), computing both damped Hessian losses
       $\text{Tr}(\Delta W H_{\text{damped}} \Delta W^\top)$ directly from `U` via
       `||solve_triangular(U, Delta_W_p.T, lower=False, trans="T")||_F^2` (reporting `nan` on device when
       `not cholesky_converged`, which `LeafPTQReport` converts to `None`) without storing raw `H`.
  - **Multi-GPU GSPMD TP resharding:** Operates on global GSPMD arrays (not manual `shard_map`) with replicated `H` /
    `HessianFactor`. Row-sharded `W` (`P("tp", None)`) executes with zero inner-loop collectives. When eager concrete
    `W` has a `NamedSharding` sharded along axis `-1` (`pspec[-1] is not None`, e.g., `o_proj`/`down_proj` with
    `P(None, "tp")` or 2D `P("fsdp", "tp")`), `gptq` transiently reshards the single active layer to row-sharded
    `P(combined_row_axes, None)` if `d_out` is divisible by the combined row-mesh size (falling back to existing
    `P(pspec[0], None)` before full replication), executes the solve with zero inner-loop collectives, and applies
    per-child output shardings via `jax.lax.with_sharding_constraint` gating **both** axes of every `QArray` child
    (`values`, `scale`, optional `zero_point`, optional `global_scale`) by divisibility:
    - Axis `0` uses `pspec[0]` iff `pspec[0] is not None` and `child.shape[0] % row_mesh_size == 0`, else `None`
      (replicating `(1, 1)` `global_scale`, `Tensor()`, and `Channel((-2,))` scales cleanly under 2D `P("fsdp", "tp")`).
    - Axis `1` uses `pspec[1]` iff `pspec[1] is not None` and `child.shape[1] % tp_size == 0`, else `None` (returning
      `values` to the input `NamedSharding`, replicating `Channel((-1,))` `(d_out, 1)` and `Tensor()` `(1, 1)` children
      across `tp_axes`, and sharding `Block(-1, G)` children along `tp_axes` iff `(d_in // G) % tp_size == 0`, checking
      divisibility directly rather than calling `qarray.validate_sharding`, which is a no-op on unpacked
      `QArray(packed=False)`).
    - Inside an outer `jax.jit` where `W` is a `Tracer`, callers pass row-sharded weights directly or invoke
      `quantize_plan` outside `jit` (which performs per-leaf transient resharding before invoking compiled `gptq`).

- **Stateless Soft-Rounding Primitives (`grid_brackets`, `soft_round`, `soft_round_init`) and `Provisional`
  `asymmetric_weight_target`:**

  - `GridBrackets` (`_lignax_frozen_stat_node = True`) holds `(x_lo, x_hi, q_lo, q_hi, scale, zero_point, global_scale)`
    as array children and `encoding` in static `aux_data`.
  - `grid_brackets(x: Array, encoding_or_spec: Encoding | QSpec, *, scale: Array | None = None, zero_point: Array | None = None, global_scale: Array | None = None) -> GridBrackets`
    resolves missing `scale` via `calibrate.estimate_scales(x, encoding_or_spec)` (handling `presets.w4_per_channel`),
    computes scaled values `v = x / eff_scale` (decoding `e8m0` via `_decode_e8m0_scale_parts`), and returns exact
    lower/upper neighbors `(x_lo, x_hi)` in dequantized `float32` space and `(q_lo, q_hi)` as `float32` unscaled
    grid-level values **in scaled grid space** (before multiplying by `eff_scale`, so callers can encode discrete
    selections uniformly via `fmt.encode` across `IntFormat`, `FloatFormat`, and `CodebookFormat`) without altering
    `spec._REQUIRED_FORMAT_METHODS`:
    - `IntFormat`: `q_lo = clip(floor(v) + zp, qmin, qmax)` and
      `q_hi = jnp.where(v + zp <= qmin, qmin, jnp.minimum(q_lo + 1, qmax))` (so both negative and positive saturated
      outliers collapse to `(qmin, qmin)` and `(qmax, qmax)` and never round inward).
    - `FloatFormat`: `q_lo = fmt.quantize_elements(v, "floor", None)` and
      `q_hi = -fmt.quantize_elements(-v, "floor", None)` (clamped to finite format bounds; exact on sign-symmetric
      IEEE-like grids, collapsing to `q_lo == q_hi` at exact grid points and saturated outliers).
    - `CodebookFormat`: reuses `CodebookFormat`'s register binary search `(lvls[lo_idx], lvls[hi_idx])` clamped to
      `(lvls[0], lvls[0])` for `v <= lvls[0]` and `(lvls[-1], lvls[-1])` for `v >= lvls[-1]` (exact on asymmetric `NF4`
      and preventing saturated outliers from rounding inward).
    - Custom third-party `Format`: checks optional duck-typed `fmt.grid_brackets(v)` hook and raises `TypeError` if
      absent.
  - `soft_round(v_param: Array, brackets: GridBrackets, *, gamma: float = -0.1, zeta: float = 1.1) -> Array` returns
    `brackets.x_lo + h(v_param) * (brackets.x_hi - brackets.x_lo)` where
    $h(V) = \text{clip}(\sigma(V)(\zeta - \gamma) + \gamma, 0, 1)$ (Nagel et al., ICML 2020, Eq. 23).
  - `soft_round_init(x: Array, brackets: GridBrackets, *, gamma: float = -0.1, zeta: float = 1.1, eps: float = 1e-6) -> Array`
    computes `eq = (brackets.x_hi == brackets.x_lo) | ~jnp.isfinite(brackets.x_lo) | ~jnp.isfinite(brackets.x_hi)`, uses
    a JAX double-where guard `span = jnp.where(eq, 1.0, brackets.x_hi - brackets.x_lo)`, clamps
    `rest = jnp.clip((x - brackets.x_lo) / span, eps, 1.0 - eps)`, and returns
    `V_0 = jnp.where(eq, 0.0, jnp.log((rest - gamma) / (zeta - rest)))` so saturated, exact-grid, or non-finite
    `fp8_e5m2` endpoints produce zero `0/0` `NaN`s in both forward values and VJP gradients.
  - `asymmetric_weight_target(weight: Array, cross_cov: Array, h_tilde_factor: HessianFactor, *, alpha: float = 1.0) -> Array`
    (`Provisional`): takes unpermuted `weight` `(d_out, d_in)`, cross-covariance `cross_cov`
    $G = \frac{1}{N} \tilde{X}^\top (X - \tilde{X})$ `(d_in, d_in)` computed externally from paired float upstream
    activations $X$ and quantized-upstream activations $\tilde{X}$, and `h_tilde_factor = factor_hessian(H_tilde)`
    ($\tilde{H} = \frac{1}{N} \tilde{X}^\top \tilde{X}$). Validates `0.0 <= alpha <= 1.0` and matching shapes, permutes
    `delta = (weight @ cross_cov.T)[:, perm]` into `h_tilde_factor`'s permuted basis, solves
    `delta_scaled = delta @ U.T @ U` (`Precision.HIGHEST`), unpermutes `shift = delta_scaled[:, inv_perm]`, zeroes
    original-order dead columns (`shift = jnp.where(h_tilde_factor.dead_mask, 0.0, shift)`), and returns
    `jnp.where(h_tilde_factor.status.converged, weight + alpha * shift, weight)` (no-op fallback when Cholesky did not
    converge, avoiding wrong-units `U = I` weight explosion).

- **Lazy-Provider `QuantPlan` PTQ Applier (`quantize_plan`) and `PTQReport`:**

  ```python
  def quantize_plan(
      model: Any,
      plan_or_manifest: QuantPlan | PlanManifest,
      stats: (
          Mapping[str, Array | InputStats | HessianFactor]
          | Callable[[str], Array | InputStats | HessianFactor | None]
          | None
      ) = None,
      *,
      stats_groups: Mapping[str, str] | None = None,
      method: Literal["rtn", "mse", "gptq"] = "gptq",
      conv_out_axis: int | None = None,
      on_missing_stats: Literal["error", "rtn"] = "error",
      allow_unused_stats: bool = False,
      compute_dtype: DTypeLike | None = None,
      on_leaf: Callable[[str, LeafPTQReport], None] | None = None,
      **solver_kwargs: Any,
  ) -> tuple[Any, PTQReport]:
      ...
  ```

  - Reuses [src/lignax/plan.py](../../src/lignax/plan.py)'s match and double-quantization validation upfront (when given
    a `PlanManifest`, verifies manifest compatibility via `verify_plan_compatibility`—raising `PlanCompatibilityError`
    on manifest path/dtype/shape/fingerprint mismatches—synthesizes `QSpec(entry.encoding, fixed)` per matched entry,
    and defaults each leaf's `compute_dtype` to `entry.compute_dtype` unless overridden by `compute_dtype`).
  - Under `method="rtn"` (and per-leaf `on_missing_stats="rtn"` fallback), quantizes via
    `calibrate.estimate_scales(weight, spec).quantize(weight, spec, compute_dtype=...)` (handling `PlanManifest`'s
    `range=Fixed` and `presets.w4_per_channel`'s `range=Learned`), and under `method="rtn"` fails closed (`ValueError`)
    under `allow_unused_stats=False` if a non-empty `stats` mapping is passed. Under `method="mse"`, runs
    `calibrate.mse(weight, spec).quantize(weight, spec, compute_dtype=...)` directly without requiring `stats` (likewise
    raising `ValueError` under `allow_unused_stats=False` if a non-empty `stats` mapping is passed).
  - Under `method="gptq"`, validates `stats_groups` (when provided, keys are canonical leaf paths mapped to `group_id`
    strings; every key must match a quantized leaf, else `ValueError`) and resolves each matched leaf's lookup key as
    `stats_key = stats_groups.get(path, path)` for both `Mapping` and `Callable[[str], ...]` providers. Validates all
    `Mapping` keys upfront before allocating device scratch, raising `ValueError` with a canonical-path diff on missing
    keys under `on_missing_stats="error"` or stale/unused stats keys under `allow_unused_stats=False`. For `ndim != 2`
    matched leaves, fails closed with `ValueError` when `conv_out_axis is None`, or routes `ndim >= 3` weights through
    `gptq_conv(..., out_axis=conv_out_axis)`.
  - **Group-scoped `HessianFactor` sharing & bounded HBM:** Clusters matched leaves by `stats_key` (sharing a single
    `HessianFactor` across sibling `q/k/v` or `gate/up` paths mapped to the same `group_id` in `stats_groups`), factors
    `HessianFactor` once per group, quantizes all sibling leaves in that group, calls `jax.block_until_ready`, and drops
    the `HessianFactor` reference before loading the next group—so peak HBM stays bounded to one active group's
    $O(d_{\text{in}}^2)$ workspace.
  - Compiles per `(shape, dtype, encoding, compute_dtype, sharding_spec, flags)` signature; fails closed on any
    `nonfinite_input` or `nonfinite_output_count > 0` (annotating leaf exceptions with `(path, shape, format)`); never
    guesses sibling `.bias` paths; and emits JSON-serializable `PTQReport` / `LeafPTQReport`:
    - `LeafPTQReport(path: str, shape: tuple[int, ...], format: str, method: Literal["rtn", "mse", "gptq"], rtn_hessian_loss: float | None, hessian_loss_after: float | None, dead_columns: int, effective_damping: float | None, damp_retries: int, cholesky_converged: bool | None, fell_back_to_rtn: bool)`
      — converting non-finite/unconverged or non-GPTQ (`"rtn"` / `"mse"`) fields to `None` (JSON `null`) so `to_json()`
      satisfies `allow_nan=False`.
    - `PTQReport(schema_version: int = 1, lignax_version: str, method: str, manifest_fingerprint: str | None, leaves: tuple[LeafPTQReport, ...], regression_warnings: tuple[str, ...])`
      — populating `manifest_fingerprint` via `extract_manifest(q_model).fingerprint()` when all quantized leaves are
      `QArray` (or `None` when untouched `FakeQuantized` leaves remain), recording canonical leaf paths in
      `regression_warnings` wherever both losses are non-`None` and `hessian_loss_after > rtn_hessian_loss`, and
      excluding `lignax_version` from `.fingerprint()`.

### 5. Key-Agnostic Mixed-Precision Allocation (`lignax.allocate`)

- **Versioned Pure-Data `SensitivityTable` (`schema_version=1`):**

  - `CandidateScore(choice_id: str, damage: float, costs: dict[str, float], metadata: dict[str, Any] = {})`
  - `GroupSensitivity(group_id: str, members: tuple[str, ...], candidates: tuple[CandidateScore, ...], sample_count: int | None = None)`
  - `SensitivityTable(groups: tuple[GroupSensitivity, ...], metric: str, cost_units: dict[str, str] = {"storage_bits": "bits"}, metadata: dict[str, Any] = {}, schema_version: int = 1)`
  - Validates string-only JSON keys (`group_id`, `choice_id`, cost names), non-empty `groups`/`members`/`candidates`,
    unique `group_id` across groups, unique `choice_id` within each group, disjoint `members` across groups, finite
    non-negative `damage >= 0.0`, non-negative finite `costs`, identical cost-key sets across all candidates,
    `allow_nan=False` on `json.dumps` and strict `parse_constant` rejection of `NaN`/`Infinity` on `json.loads`, total
    `sum(len(g.candidates) + len(g.members)) <= _MAX_MANIFEST_ENTRIES`, and canonical SHA-256 `.fingerprint()` (hashing
    `schema_version`, `metric`, `cost_units`, and canonical `groups`, excluding free-form `metadata`). Encodes single
    leaves (`members=(path,)`), coupled groups (`group_id="blocks.0.attn.qkv"`,
    `members=("...q.weight", "...k.weight", "...v.weight")`), unquantized baselines (`choice_id="keep_float"`,
    `damage=0.0`), and activation sites (`costs={"storage_bits": 0.0, ...}`).
  - Explicit merge operations: `SensitivityTable.merge_groups(*tables)` performs fail-closed disjoint `group_id` and
    member union (checking matching `(metric, cost_units)`); `SensitivityTable.merge_samples(*tables)` computes
    sample-count-weighted averages of `damage` across data shards (requiring matching `(metric, cost_units)`, exact
    alignment of `group_id`, `members`, and `choice_id` sets across tables, positive `sample_count`, and identical
    `costs` per `(group_id, choice_id)`).

- **Strictly Additive Local Scorers and Cost Helpers:**

  - `score_sse(reference, quantized) -> Array` ($\sum (\hat{W} - W)^2$),
    `score_hessian_trace(reference, quantized, hessian: Array | InputStats) -> Array` (2D weights,
    $\sum ((\Delta W \, H) \odot \Delta W)$ in `float32` `Precision.HIGHEST`, never materializing `(d_out, d_out)`), and
    `score_fisher_diagonal(reference, quantized, fisher_diag) -> Array` ($\sum F \odot \Delta W^2$, failing closed on
    concrete negative or non-finite Fisher values). All three accept `QArray | FakeQuantized | Array` and reconstruct
    quantized leaves deterministically to `float32` via `hygiene._reconstruct_f32_deterministic` (locally unpacking
    `QArray(packed=True)` and casting plain `Array` inputs to `float32`).
  - `candidate_storage_bits(shapes_and_dtypes: Sequence[tuple[tuple[int, ...], DTypeLike]], encoding: Encoding | None, *, packed: bool = True) -> int`
    sums `spec.storage_bits(encoding, shape, packed=packed)` when `encoding is not None` and
    `prod(shape) * itemsize * 8` when `encoding is None` (`"keep_float"` baseline), alongside
    `budget_from_avg_bits(total_params, avg_bits)` and `budget_from_bytes(nbytes)`.

- **Zero-SciPy Sinha-Zoltners LP-Hull Allocator (`allocate_lp_hull`) and Normalized `lignax[milp]` (`allocate_milp`):**

  - **`allocate_lp_hull(table: SensitivityTable, *, budget: float, cost_key: str = "storage_bits") -> AllocationResult`:**
    1. Checks `budget >= min_achievable_cost` (returning `status="infeasible"` with `min_achievable_costs` and
       `max_achievable_costs` if infeasible).
    1. Per group, sorts candidates by `(cost, damage, choice_id)` and builds two views: (a) the **Pareto-nondominated
       set** (dropping equal-cost higher-damage duplicates and strictly dominated points with `cost_a <= cost_b` and
       `damage_a <= damage_b`), and (b) the strict **lower convex hull** of `(cost, damage)`.
    1. Starts every group at its minimum-cost hull point and upgrades along ascending marginal slope
       `(delta_damage / delta_cost)` (Sinha & Zoltners, *Operations Research* 1979) until budget exhaustion. This yields
       the **exact continuous LP-relaxation lower bound** (`lower_bound`, with at most one fractional split group), then
       runs split-group rounding and feasible integer slack fill across the full **Pareto-nondominated set** (preserving
       non-convex intermediate formats such as `int6` between `int4` and `int8`) to produce `upper_bound`, exact
       instance-specific `optimality_gap` (`0.0` when `upper_bound == lower_bound`, else
       `(upper_bound - lower_bound) / max(lower_bound, 1e-12)`), and exact `achieved_budgets` in pure Python with zero
       SciPy import—reporting `status="optimal"` when `optimality_gap == 0.0` and `status="feasible"` for non-zero-gap
       split-group integer solutions.
  - **`allocate_milp(table: SensitivityTable, *, budgets: Mapping[str, float], time_limit: float = 60.0, mip_rel_gap: float = 1e-4) -> AllocationResult`:**
    1. Lazily imports `scipy.optimize` (`milp`, `LinearConstraint`, `Bounds`) and prunes strictly dominated candidates
       before building the MILP (recording `pruned_dominated_count` consistently with `allocate_lp_hull`).
    1. Normalizes any non-zero objective vector by `c / max(|c|)` (no `1.0` floor, scaling `~1e-9` Fisher damages up to
       `O(1)` above HiGHS `mip_abs_gap`; skipping scaling only when `max(|c|) == 0.0`) and normalizes every non-zero
       budget constraint row by `row_k / max(budget_k, max(row_k))` to `O(1)` before calling HiGHS with tight primal and
       integrality tolerances (`1e-9` where supported by the installed SciPy version).
    1. Verifies the decoded binary assignment (`sum_j x_{g,j} == 1`) against the **unscaled exact budgets** (exact
       Python `int` arithmetic whenever all costs and budgets are integral, `float64` otherwise). If HiGHS primal
       tolerance allows any overshoot $\Delta_k = \text{achieved}_k - \text{budget}_k > 0$, executes one Pass-2
       tightened re-solve with RHS `(budget_k - max(Delta_k, margin_k)) / scale_k` where
       `margin_k = max(abs(budget_k) * 1e-9, 1.0)` (at least `1` for integer budgets, clamped above
       `min_achievable_cost`) within remaining `time_limit`, falling back to a greedy feasible integer downgrade repair
       ordered by ascending `(delta_damage / max(cost_saved, 1e-12), group_id, choice_id)` (or returning
       `status="infeasible"` with `stop_reason="tolerance_overshoot_unrepairable"` if no feasible repair exists).
  - Both allocators return `AllocationResult(choices: dict[str, str], report: AllocationReport)` where
    `AllocationReport` is a JSON-serializable frozen dataclass:
    `AllocationReport(schema_version: int = 1, status: Literal["optimal", "feasible", "feasible_time_limit", "infeasible", "tolerance_reached"], stop_reason: str, elapsed_seconds: float, lower_bound: float | None, upper_bound: float | None, optimality_gap: float | None, min_achievable_costs: dict[str, float], max_achievable_costs: dict[str, float], target_budgets: dict[str, float], achieved_budgets: dict[str, float] | None, exact_budget_slack: dict[str, float] | None, binding_budgets: tuple[str, ...], pruned_dominated_count: int, choice_histogram: dict[str, int], eval_count: int = 0, eval_history: tuple[dict[str, Any], ...] = ())`.
    On `status="infeasible"`, `lower_bound`, `upper_bound`, `optimality_gap`, `achieved_budgets`, and
    `exact_budget_slack` are `None` (JSON `null`); `choice_histogram` counts assigned member leaves per `choice_id`; and
    `.fingerprint()` excludes `elapsed_seconds`.

- **External Pareto Budget Bisection (`bisect_budget`) and `QuantPlan` Bridge (`to_quant_plan`):**

  ```python
  def bisect_budget(
      table: SensitivityTable,
      eval_fn: Callable[[AllocationResult], bool],
      *,
      cost_key: str = "storage_bits",
      allocator: Literal["lp_hull", "milp"] = "lp_hull",
      max_evals: int = 12,
      rel_tol: float = 1e-3,
      min_budget: float | None = None,
      max_budget: float | None = None,
      secondary_budgets: Mapping[str, float] | None = None,
      **allocator_kwargs: Any,
  ) -> AllocationResult:
      ...
  ```

  - Runs binary search over scalar budget $B \in [B_{\min}, B_{\max}]$ assuming monotonic threshold behavior for
    `eval_fn(result) -> bool` (returns `status="infeasible"` if `eval_fn` fails at `max_budget`, returns immediately if
    `eval_fn` passes at `min_budget`, passes `{cost_key: B, **(secondary_budgets or {})}` when `allocator="milp"`,
    deduplicates repeated discrete assignments, and terminates with `status="tolerance_reached"` once
    `(hi - lo) / max(hi, 1.0) <= rel_tol` or `eval_count == max_evals`, requiring
    $\lceil \log_2(1/\text{rel\_tol}) \rceil \approx 10$ evaluations at `rel_tol=1e-3`).
  - `AllocationResult.to_quant_plan(table: SensitivityTable, choice_specs: Mapping[str, QSpec | None], *, filter_paths: Callable[[str], bool] | None = None) -> QuantPlan`
    fails closed (`ValueError`) if `self.report.status == "infeasible"` or if any assigned `choice_id` is absent from
    `choice_specs`; expands each group's `members`, filters out non-weight paths (such as `meristax` activation sites
    when `filter_paths` is supplied), omits any choice with zero surviving paths after filtering (preventing dead
    required `Rule(allow_empty=False)` `ValueError`s in `plan._evaluate_plan_matches`), escapes every member path via
    `paths.escape_glob_path`, and groups paths sharing an identical `QSpec` (or `skip=True` for `None`) into compact
    rules—emitting `Pattern(p)` directly for single-path choices and `Or(tuple(Pattern(p) for p in paths))` for
    multi-path choices—keeping rule counts $O(N_{\text{choices}}) \le 1,000$ (`_MAX_PLAN_RULES`) and hitting
    `Or._exact_paths` in $O(1)$ on metacharacter-free paths.

## Alternatives Considered

### Alternative 1: Iterative Linear `AdaRound` Optimizer Loop Inside `lignax`

- **Pros:** Gives standalone `lignax` users a one-call `adaround(weight, H, spec)` function over the same
  $O(d_{\text{in}}^2)$ Gram matrix `H` used by `gptq`, without requiring cached activations `X` or Equinox modules.
- **Cons:** Without post-layer activation nonlinearities $\phi(\cdot)$, linear
  $\text{Tr}(\Delta W \, H \, \Delta W^\top)$ minimizes the same quadratic objective that `gptq` already solves
  analytically in one pass, at 1,000x–10,000x higher compute cost (`~17 PFLOPs` FP32 on a `(4096, 14336)` MLP layer at
  10,000 steps) while forcing zero-Optax `lignax` to maintain a hand-rolled Adam optimizer loop.
- **Reason for Rejection:** Keeping iterative optimization inside `lignax` adds optimizer maintenance debt and
  duplicates `gptq`'s objective while missing the post-activation reconstruction gain of Nagel et al. (ICML 2020).
  Replaced by stateless `grid_brackets` + rectified-sigmoid `soft_round` / `soft_round_init` in `lignax.ptq` feeding
  post-activation block AdaRound in `meristax` Design `05` (using `optax`/`auxinax` over one streamed block at a time).

### Alternative 2: Keeping Partial `AWQ` Scale Search and `bias_correction` Inside `lignax`

- **Pros:** Exposes linear-proxy AWQ scale search and empirical bias shift `(W - W_hat) @ mu_x` to standalone JAX
  callers without `meristax`.
- **Cons:** Upstream `mit-han-lab/llm-awq` evaluates the 20-step $\alpha \in [0, 1]$ grid over coupled sibling
  projections (`q/k/v`, `gate/up`) through nonlinear block outputs and folds $1/s$ into upstream norms or
  linears—splitting that loop across two repositories via host callbacks breaks `jax.jit` and duplicates `meristax`
  Design `05`'s `SmoothQuant` and `RepQ-ViT` folding boundary. Likewise, `bias_correction` mutates sibling `.bias`
  leaves (`(C_out, 1, 1)` on Equinox `Conv` vs. `(C_out,)` on `Linear`, or `bias=None`) that `lignax.QuantPlan` never
  addresses.
- **Reason for Rejection:** Moving both wholly to `meristax` Design `05` enforces the strict single-leaf boundary in
  `lignax` (`lignax` never couples or mutates two distinct parameter leaves), while `lignax.calibrate.estimate_scales`
  exposes trial scale re-estimation across all formats and presets.

### Alternative 3: Legacy 2017 TensorRT `kl` (Entropy) Range Calibration in v1

- **Pros:** Familiar name for engineers porting legacy CNN/ResNet INT8 TensorRT pipelines.
- **Cons:** TensorRT bin-merging KL is mathematically invalid on `FloatFormat` (`fp8`/`fp4`), `CodebookFormat` (`nf4`),
  and `int16` (`65536 > num_bins`), and requires fragile zero-bin smoothing and $O(B^2)$ search for 2D asymmetric
  ranges.
- **Reason for Rejection:** Adds uniform-int-only legacy complexity that fails on all `FloatFormat`, `CodebookFormat`,
  and 16-bit `IntFormat` entries (7 of 29 registry entries), whereas `minmax`, `percentile`, and format-exact `mse` over
  static IEEE-754 `"log_linear"` histograms cover every format uniformly.

### Alternative 4: Hierarchical `actorder="group"` Heuristic in GPTQ v1

- **Pros:** Sorting contiguous `Block(-1, G)` groups by aggregate Hessian salience and columns within each group would
  permit dynamic block-scale recomputation alongside partial Hessian ordering for `mxfp4`/`nvfp4`/`nf4` without adding
  `g_idx` to `QArray`.
- **Cons:** Introduces an unpublished heuristic with no external reference paper or reference implementation to verify
  against in CI, adds group-permutation alignment coupling inside `gptq`, and can degrade accuracy when one outlier
  channel sits inside an otherwise low-salience block.
- **Reason for Rejection:** Fails the requirement that PTQ solver methods be verified against published papers or
  reference implementations. Design 02 ships `actorder: bool` for 1-to-1 `IST-DASLab/gptq` parity plus an optional
  frozen-scale `perm` argument for researcher column-ordering experiments.

### Alternative 5: Shipping Design 02 as Additive Patch `lignax v0.1.3`

- **Pros:** Keeps `auxinax`'s existing `"lignax>=0.1.2,<0.2.0"` dev pin valid without edits while `meristax` Design `05`
  bumps only its floor to `>=0.1.3`.
- **Cons:** Introduces three new public submodules (`calibrate`, `ptq`, `allocate`) and a new optional extra
  (`lignax[milp]`) inside a patch increment, conflicting with `0.y.z` versioning expectations for external callers.
- **Reason for Rejection:** Three new public submodules and a new optional extra warrant a minor increment (`v0.2.0`)
  after `v0.1.2` publishes to PyPI, with coordinated `<0.3.0` upper-cap updates in `meristax` Design `05` and
  `auxinax`'s dev dependencies.

### Alternative 6: Two-Pass Fixed-Edge Linear Histograms as Sole Streaming Default

- **Pros:** Uniform bin spacing simplifies percentile and MSE bin indexing slightly on narrow distributions.
- **Cons:** Requires a full Pass-1 min-max scan before Pass-2 binning (doubling forward passes and breaking single-use
  `Iterable` streams in `meristax`'s calibration driver) and collapses 99.9% of bulk values into a handful of bins
  whenever ViT/LLM activations exhibit 50x–1000x outliers.
- **Reason for Rejection:** Rejected as the sole streaming default because static IEEE-754 `"log_linear"` bit-buckets
  deliver single-pass associative merges with bounded `1.56%–3.125%` relative bin width across 10+ orders of magnitude;
  fixed-edge `"linear"` layout is retained as an explicit option for narrow shifted distributions.

### Alternative 7: Single-Pass Dynamically Stretching and Rebinning Histograms

- **Pros:** Runs in a single pass with linear bin spacing.
- **Cons:** Resampling counts when bin edges expand introduces rounding drift that depends on batch arrival order and
  multi-host merge tree topology, violating associative and commutative determinism.
- **Reason for Rejection:** Rejected because merge order-invariance across batches, `vmap`, and multi-host shards is a
  determinism invariant for offline calibration.

### Alternative 8: `IST-DASLab/gptq` Double-Cholesky and Right-Looking Shrinking-Slice Loops

- **Pros:** Line-by-line mirror of upstream PyTorch `gptq.py`.
- **Cons:** Double-Cholesky (`cholesky -> cholesky_inverse -> cholesky`) squares the Cholesky factor's condition number
  ($\kappa(L)^2 = \kappa(H)$) and doubles Cholesky FLOPs, causing silent cuSOLVER `NaN`s on GPU; right-looking shrinking
  slices `W[:, i2:]` are illegal in static-shape `jax.lax.scan`, causing multi-minute HLO compilation when unrolled or
  $n_{\text{blocks}}\times$ HBM write amplification when masked.
- **Reason for Rejection:** Rejected in favor of mathematically equivalent single reversed-Cholesky
  ($U = P \, \text{solve\_triangular}(\text{cholesky}(P H_{\text{damped}} P), I) \, P$) plus left-looking read-only-`W`
  static-`lax.scan` blocks (`Precision.HIGHEST`), to be verified 1-to-1 against `IST-DASLab/gptq` in CI.

### Alternative 9: Adding a `g_idx` Column-Permutation Field to `QArray`

- **Pros:** Allows combining `actorder=True` with dynamic `Block(-1, G)` scale recomputation during GPTQ.
- **Cons:** Mutates Design 01's frozen `QArray` PyTree schema, breaks `meristax` Designs `03`–`04` checkpoint and PEFT
  contracts, complicates ONNX `DequantizeLinear` lowering, and adds indirect gather overhead at every dequantization
  step.
- **Reason for Rejection:** Preserving Design 01's frozen `QArray` and `PlanManifest` v1 wire formats is an invariant;
  `actorder=True` pairs with frozen scales (`dynamic_groups=False`, equivalent to upstream `static_groups=True`).

### Alternative 10: Pre-Collected Full-Model Hessian Dictionaries and In-Kernel GPTAQ Cross-Covariance

- **Pros:** Simple flat dict signature `quantize_plan(model, plan, stats_dict)` with built-in GPTAQ flag on `gptq`.
- **Cons:** Holding 32 layers of FP32 `H` simultaneously consumes 26–105 GB RAM/HBM; GPTAQ's cross-covariance
  $G = \frac{1}{N} \tilde{X}^\top (X - \tilde{X})$ requires quantized inputs $\tilde{X}$ from already-quantized earlier
  layers (causally impossible to pre-collect before quantizing layer 0) and must pair with quantized-input $\tilde{H}$,
  not float $H$.
- **Reason for Rejection:** Rejected in favor of a lazy `Callable[[str], ...]` provider (with a `Mapping` adapter for
  small models and optional `stats_groups`), reusable `HessianFactor`, and extracted closed-form `Provisional`
  `asymmetric_weight_target`.

### Alternative 11: Multi-Gigabyte Raw Activation Caching `X` Inside `lignax`

- **Pros:** Enables post-activation loss evaluation directly inside `lignax` array solvers.
- **Cons:** Caching $10^6$ high-resolution ViT patch tokens $\times 1536$ dims in `float32` requires ~6 GiB per layer
  and breaks `meristax`'s $O(1)$-memory streaming calibration.
- **Reason for Rejection:** Rejected in favor of bounded $O(d_{\text{in}}^2)$ `InputStats` summary matrices inside
  `lignax`, while `meristax` Design `05` streams one active block's activations at a time when running post-activation
  `AdaRound` or block-level `AWQ`.

### Alternative 12: Implicit N-D Conv Unfolding Assuming Trailing Input Axis `(out, ..., in)`

- **Pros:** Single `gptq` entry point for both Linear and Conv tensors.
- **Cons:** Directly conflicts with Equinox/Meristax `OIHW` `(C_out, C_in, kH, kW)` (where `W.shape[-1]` is `kW`, not
  `d_in = C_in * kH * kW`), Flax `HWIO`, and Design 01 CUJ 4 stacked `lax.scan` `(L, out, in)` weights—risking silent
  column scrambling against `im2col` Hessians.
- **Reason for Rejection:** Rejected in favor of a strict 2D `(d_out, d_in)` `gptq` core plus an explicit `out_axis=0`
  Conv adapter (`gptq_conv`, `fold_weight_2d`, `unfold_qarray_nd`) that validates axis compatibility and rejects
  non-contiguous spatial `Block`/`Block2D` granularities.

### Alternative 13: Runtime `MSE` / `Percentile` `QSpec.range` Descriptors or Mandatory `Format.brackets` Protocol

- **Pros:** Allows specifying `range=mse()` inside `QuantPlan` rules and calling `fmt.brackets(...)` unconditionally.
- **Cons:** Mutates Design 01's frozen `QSpec` JSON schema and `PlanManifest`, triggers expensive iterative grid search
  during QAT forward passes if placed inside `FakeQuantized`/`DynamicQuantizer`, and breaks existing third-party
  `Format` implementations validated by `spec._REQUIRED_FORMAT_METHODS`.
- **Reason for Rejection:** Rejected in favor of offline `lignax.calibrate` solvers emitting `CalibratedParams` and an
  additive `grid_brackets` dispatch helper with an optional duck-typed hook for custom formats.

### Alternative 14: Element-Averaged `MSE` Knapsack Scores, Tuple JSON Keys, and Inner-Loop Greedy `eval_fn` Callbacks

- **Pros:** Mirrors informal research scripts for mixed-precision search.
- **Cons:** Element-averaged `MSE` is non-additive across heterogeneous layer sizes (over-protecting small layers in a
  bit-budget knapsack); Python tuples are illegal JSON object keys; and invoking `eval_fn` inside every greedy step
  requires $O(N \cdot K) \approx 1,200$ full validation passes (for $N \approx 300$ layer groups and $K = 4$ candidates)
  instead of $O(\log(1/\epsilon)) \approx 8\text{–}12$.
- **Reason for Rejection:** Rejected in favor of strictly additive `score_sse`/`score_hessian_trace`/
  `score_fisher_diagonal`, string-keyed `group_id` + `members: tuple[str, ...]` JSON records, zero-SciPy Sinha-Zoltners
  LP-hull solving, and external `bisect_budget`.

### Alternative 15: Exporting Design 02 Functions Directly in Top-Level `lignax.__init__`

- **Pros:** Shorter call paths such as `lignax.gptq(...)`.
- **Cons:** Directly collides with existing `lignax.minmax` (`MinMax()` singleton), adds ~30 symbols to an already
  91-symbol root namespace, and slows `import lignax` for pure-QAT, inference, and `auxinax` consumers.
- **Reason for Rejection:** Rejected in favor of PEP 562 lazy submodules (`lignax.calibrate`, `lignax.ptq`,
  `lignax.allocate`) with zero root import overhead and zero symbol collision.

______________________________________________________________________

## Risks & Mitigations

- **GPU atomic contention on post-ReLU exact-zero histogram bins:**
  - *Risk:* Post-ReLU activations place 50%–95% of entries at exact `0.0`, which would serialize GPU global atomic
    `scatter_add` updates if routed into the center bin.
  - *Mitigation:* `Histogram.observe` counts `valid_finite & (x_f32 == 0.0)` via a parallel `jnp.sum` reduction, routes
    exact-zero, masked-out, and non-finite entries to an out-of-bounds sentinel index under `mode="drop"`, and adds the
    reduced count once into index `1152` after the scatter (gated by a pre-release GPU latency check `<= 1.5x` uniform
    random inputs).
- **Non-PSD Hessians and peak `factor_hessian` HBM on wide MLP layers (`d_in >= 14336..28672`):**
  - *Risk:* Rank-deficient calibration batches or TF32 drift can trigger silent cuSOLVER `NaN`s, and holding `H`, `H_p`,
    `L_rev`, `I`, and `U` simultaneously consumes `~4.11 GB` at `d_in=14336` and `~16.4 GB` at `d_in=28672` per rank.
  - *Mitigation:* `damped_cholesky` runs in `float32` `Precision.HIGHEST`, short-circuits non-finite inputs, decouples
    dead columns without zeroing weights, and escalates damping on-device before falling back to `L = I`
    (`converged=False`) with explicit `PTQReport` telemetry. `quantize_plan` enforces single-group lifetimes via
    `stats_groups` and `jax.block_until_ready`.
- **MCKP integrality gaps and HiGHS primal tolerance overshoots at 70B scale:**
  - *Risk:* A single dominant layer (such as `lm_head` or embeddings) can widen the continuous-LP-to-integer gap beyond
    `0.1%`, while normalizing `3e11` bits to `1.0` allows HiGHS `1e-7` tolerances to overshoot exact budgets by ~30,000
    bits.
  - *Mitigation:* `allocate_lp_hull` reports the exact instance-specific `optimality_gap` and retains
    Pareto-nondominated non-convex candidates for integer slack fill; `allocate_milp` normalizes both tiny (`1e-9`) and
    huge (`3e11`) scales to `O(1)`, sets tight `1e-9` HiGHS tolerances where supported, verifies exact unscaled integer
    feasibility, and runs one tightened Pass-2 re-solve plus downgrade repair on overshoot.
- **Untrusted JSON DoS and `NaN`/`Infinity` injection:**
  - *Risk:* Python `json.loads` accepts `NaN`/`Infinity` by default, and capping only group count permits a 1-group ×
    10M-candidate payload.
  - *Mitigation:* All JSON deserializers supply `parse_constant` rejecting non-finite tokens, enforce exact key sets and
    `schema_version == 1`, validate uniqueness/disjointness/non-emptiness, and bound total
    `sum(len(g.candidates) + len(g.members)) <= _MAX_MANIFEST_ENTRIES`.
- **Concrete-vs-`jax.jit` validation divergence:**
  - *Risk:* Checking runtime array values with Python `if` inside `jax.jit` raises `TracerBoolConversionError`.
  - *Mitigation:* Device primitives record anomalies in JAX-array diagnostic fields (`nonfinite_count`,
    `bounds_mismatch`, `CholeskyStatus.nonfinite_input`, `GPTQDiagnostics.nonfinite_output_count`) and raise Python
    `ValueError` on data values strictly when inputs are concrete (non-`Tracer`); host orchestrators (`quantize_plan`,
    `merge_host`) enforce fail-closed checks outside `jit`.
- **Multi-GPU GSPMD TP resharding divisibility edge cases:**
  - *Risk:* Resharding `Channel((-1,))` `(d_out, 1)` or non-divisible `Block(-1, G)` scales along `tp_axes` fails in
    XLA, and `qarray.validate_sharding` is a no-op on unpacked `QArray(packed=False)`.
  - *Mitigation:* `gptq` applies per-child `QArray` shardings gating both axes of every child by divisibility (`axis 0`
    sharded by `pspec[0]` iff `child.shape[0] % row_mesh_size == 0`, `axis 1` sharded by `pspec[1]` iff
    `child.shape[1] % tp_size == 0`, else `None`), validates `d_in` and `(d_in // G)` divisibility directly, and
    documents replicated-`H` and `jit` boundary contracts explicitly.
- **`Provisional` API churn on `asymmetric_weight_target`:**
  - *Risk:* Upstream asymmetric calibration literature (ICML 2025 `GPTAQ` follow-ups) may refine damping or scaling
    conventions.
  - *Mitigation:* `asymmetric_weight_target` is isolated outside `gptq` and explicitly tagged `Provisional`, keeping the
    `Normative` `gptq` kernel and `HessianFactor` schema insulated from changes.

______________________________________________________________________

## Open Questions

None — all architectural, contract, and packaging questions have been resolved. Design 02 targets `lignax v0.2.0`
following PyPI publication of `v0.1.2`, coordinating `<0.3.0` upper-cap updates in `meristax` Design `05` and
`auxinax`'s dev pin.

______________________________________________________________________

## Non-Functional Requirements

- **Performance, Memory, and XLA Compilation Bounds:**
  - *Import latency:* Base `import lignax` executes zero imports of `calibrate`, `ptq`, `allocate`, or `scipy` (`< 1 ms`
    delta over `v0.1.2`).
  - *Histogram footprint:* One `Tensor()` `"log_linear"` `Histogram` occupies `2,305 × 8 B = 18.44 KB` (split `uint32`
    pairs); `Channel` histograms enforce `max_channels=16,384` (`~303 MB` / `~289 MiB` ceiling per site), while
    `Block`/`Block2D` histograms are rejected upfront.
  - *PTQ workspace & compile cost:* Peak Hessian scratch is bounded to one active layer/group per rank: one FP32
    `(d_in, d_in)` matrix occupies `67.1 MB` at `d_in=4096` (`~134 MB` steady `H`+`U`, `~336 MB` 5-buffer peak during
    `factor_hessian`) and `822.1 MB` at `d_in=14336` (`~1.64 GB` steady `H`+`U`, `~4.11 GB` 5-buffer peak during
    `factor_hessian`), plus `1/TP` weight/error buffers under GSPMD, enforced across models by lazy `stats` providers,
    `stats_groups`, and per-leaf `jax.block_until_ready`. Static-shape `lax.scan` compiles once per
    `(d_out, D_pad, dtype, encoding, compute_dtype, sharding_spec, flags)` signature.
  - *Allocator latency & conditioning:* Target latency for `allocate_lp_hull` on 3,000 four-candidate groups is `< 5 ms`
    in pure Python on a reference desktop/server CPU, returning an exact continuous LP `lower_bound` and
    instance-specific `optimality_gap` (typically `< 0.1%` on homogeneous multi-hundred-group tables); `allocate_milp`
    normalizes non-zero objective and constraint vectors to `O(1)` before HiGHS with default `time_limit=60.0` s and
    `mip_rel_gap=1e-4`.
- **Untrusted Input Safety and Numerical Observability:**
  - All JSON deserializers (`SensitivityTable.from_json`/`from_dict`, `PTQReport.from_dict`,
    `AllocationReport.from_dict`) validate exact key sets, `schema_version == 1`, `allow_nan=False` on serialization
    plus strict `parse_constant` rejection of `NaN`/`Infinity` on `json.loads`, finite non-negative damages and costs,
    uniqueness/disjointness, and `_MAX_MANIFEST_ENTRIES = 100,000` total entry limits.
  - All PTQ solvers emit `QArray`s through `QArray.from_parts(..., packed=False)` compliant with
    `packing.validate_codes_host`, count pre-encode `nonfinite_output_count` inside the scan *before* `Format.encode`
    can replace `NaN` with `0`, and expose post-conversion `QArray` scale/saturation health via
    `hygiene.quantizer_health(..., include_qarray=True)` (with `hygiene.quantized_codes` for code-distribution checks).
- **Rollout, Backward Compatibility, and Rollback (`v0.1.2` -> `v0.2.0`):**
  - *Prerequisite:* Publish `lignax v0.1.2` to PyPI and remove temporary local path sources in `meristax/pyproject.toml`
    before tagging `v0.2.0`, establishing an immutable baseline for `meristax` Designs `03`–`04` and `auxinax` Designs
    `01`–`02`.
  - *Compatibility and rollback:* Because `v0.2.0` makes zero changes to Design 01's `QArray` / `StaticQuantizer` PyTree
    schemas or `QSpec` / `PlanManifest` v1 JSON wire formats, weight and activation checkpoints written under `v0.2.0`
    remain loadable under `v0.1.2`, enabling package rollback with zero checkpoint migration. `meristax` Design `05`
    bumps its pin to `lignax>=0.2.0,<0.3.0` and `auxinax` widens its dev pin to `<0.3.0`.

______________________________________________________________________

## Additional Resources

- **Internal Specifications & Guides:**
  - [Design 01: Lignax Core Spine](./01-core-spine.md)
  - [Lignax Design Sitemap](./SITEMAP.md)
  - [Core Engineering Guide (`src/lignax/EGM.md`)](../../src/lignax/EGM.md)
  - [Repository Agent Guidelines (`AGENTS.md`)](../../AGENTS.md)
  - Companion consumer specs in sibling repositories: `meristax` (`docs/designs/03-core-qat-and-qlora.md`,
    `04-activation-quantization-and-onnx.md`, planned `05-calibration-and-ptq.md`) and `auxinax`
    (`docs/designs/01-quantization-routing-and-steps.md`, `02-qat-recipes-cautious-adamw-and-dynamic-projection.md`,
    `03-low-precision-storage-and-codecs.md`).
- **Literature & Reference Implementations:**
  - Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-Trained Transformers* (ICLR 2023,
    `arXiv:2210.17323`, `IST-DASLab/gptq`).
  - Li et al., *GPTAQ: Efficient Finetuning-Free Quantization for Asymmetric Calibration* (ICML 2025,
    `arXiv:2504.02692`).
  - Nagel et al., *Up or Down? Adaptive Rounding for Post-Training Quantization* (ICML 2020, `arXiv:2004.10568`,
    `quic/aimet`).
  - Sinha & Zoltners, *The Multiple-Choice Knapsack Problem* (*Operations Research* 27(3), 1979,
    `DOI:10.1287/opre.27.3.503`).
  - Dong et al., *HAWQ-V3: Dyadic Neural Network Quantization* (ICML 2021, `arXiv:2011.10680`, `Zhen-Dong/HAWQ`).
  - Pandey et al., *A Practical Mixed-Precision Quantization Framework* (`arXiv:2302.05397`, `quic/aimet`).
  - Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (NeurIPS 2023, `arXiv:2305.14314`, `NF4`).
  - *CLoQ: Calibrated LoRA Initialization for Quantized LLMs* (TMLR 2025).
  - Rouhani et al., *OCP Microscaling Formats (MX) Specification v1.0* (`arXiv:2310.10537`).

______________________________________________________________________

## Future Improvements

- **Multi-stage segmented left-looking `lax.scan` in `gptq`:** Split the outer scan into 2–4 segments if profiling on
  tall projections (`d_out >= 32768`) shows the trailing-zero region of `Err @ U[:, k]` contributing measurable wall
  time (cutting GEMM FLOPs from `2.0x` toward `~1.25x` while preserving $O(1)$ compile time).
- **Benchmark-gated `actorder="group"` for dynamic microscaling blocks:** Evaluate contiguous group-level Hessian
  ordering for `mxfp4`/`nvfp4`/`nf4` against frozen-scale `actorder=True` on `meristax` ViT/LLM benchmarks before
  considering inclusion in a future minor release.
- **Interaction-aware mixed-precision allocation (pairwise second-order `MPQCO` / `CoopQ` extensions):** Extend
  `lignax.allocate` with pairwise inter-layer interaction terms only if sub-3-bit mixed-precision evaluations
  demonstrate measurable additive-proxy ranking error.

______________________________________________________________________

## Detailed Implementation Plan

All implementation work is additive on top of Design 01 (`v0.1.2`) and leaves Design 01's `Format` required protocol,
`QArray` PyTree schema, and `Encoding`, `QSpec`, and `PlanManifest` v1 JSON wire formats unchanged. Publish `v0.1.2` to
PyPI before Phase 4 bumps `project.version` to `"0.2.0"` and tags the release.

### Implementation Phases

1. **Phase 1 — Shared Core Consolidations and Stat-Node Role Isolation:**
   - Factor `numerics.scales_from_range`; delegate `StaticQuantizer.from_range` and `LearnedQuantizer.from_range` with
     concrete non-finite and `r_min > r_max` validation; add `paths.escape_glob_path` (keeping `paths.iter_tree_leaves`
     unchanged so `hygiene.tree_nbytes` stays accurate); classify `_lignax_frozen_stat_node` descendants in
     `plan._evaluate_plan_matches`, `plan.explain`, `roles.leaf_roles`, and `roles._map_tree_with_roles`; add opt-in
     `include_qarray: bool = False` to `hygiene.quantizer_health` (retaining the 5-key schema) and plain-`Array` +
     `_check_integrity()` support to `hygiene._reconstruct_f32_deterministic`.
   - *Exit gate:* new Phase 1 unit tests in `tests/test_numerics_and_ste.py`, `tests/test_quantizer.py`, and
     `tests/test_hygiene.py` (using a dummy `_lignax_frozen_stat_node` dataclass) plus all existing tests pass.
1. **Phase 2 — `lignax.calibrate` Histograms and Offline Range Solvers:**
   - Implement `src/lignax/calibrate.py` (Tier 11) with dual-layout split-`uint32` `Histogram`, `estimate_scales`,
     `minmax`, `percentile`, deterministic `mse`, and `CalibratedParams` / `RangeDiagnostics` target bridges; extend
     `_IMPORT_TIERS` in `tests/test_export_ops.py` for Tier 11.
   - *Exit gate:* `tests/test_calibrate.py` passes (including `--xla_cpu_enable_fast_math=false` and `> 2^32` counter
     checks), and `tests/test_hygiene.py` verifies role/plan isolation across `Histogram`, `CalibratedParams`, and
     `RangeDiagnostics`.
1. **Phase 3 — `lignax.ptq` Single-Cholesky Left-Looking GPTQ, Soft-Rounding Brackets, and `quantize_plan`:**
   - Implement `src/lignax/ptq.py` (Tier 12) with `InputStats`, `CholeskyStatus`, `damped_cholesky`, `factor_hessian`,
     left-looking static-`lax.scan` `gptq` + `gptq_conv`, stateless `grid_brackets` / `soft_round` / `soft_round_init`,
     `Provisional` `asymmetric_weight_target`, and group-scheduled `quantize_plan` + `PTQReport`; extend `_IMPORT_TIERS`
     for Tier 12.
   - *Exit gate:* `tests/test_ptq.py` passes (including `IST-DASLab/gptq` uniform-int parity, Nagel et al. Eq. 23
     soft-rounding parity, ICML 2025 `GPTAQ` error reduction, and 4-CPU-device GSPMD sharding emulation), and
     `tests/test_hygiene.py` covers all 8 concrete `_lignax_frozen_stat_node` containers.
1. **Phase 4 — `lignax.allocate`, Lazy `__init__`, Packaging (`0.2.0` + `lignax[milp]`), CI, and Documentation:**
   - Implement `src/lignax/allocate.py` (Tier 13) with `SensitivityTable`, additive scorers via
     `hygiene._reconstruct_f32_deterministic`, `allocate_lp_hull`, normalized lazy `allocate_milp`, `bisect_budget`, and
     `to_quant_plan`; implement PEP 562 lazy attributes in `src/lignax/__init__.py` (Tier 14); finalize the 15-tier DAG
     test in `tests/test_export_ops.py`; after `v0.1.2` PyPI publication, bump `pyproject.toml` to `"0.2.0"` with
     optional `lignax[milp]`, update `tests/test_hygiene.py:583`, `uv.lock`, `.gitlab-ci.yml`, `src/lignax/EGM.md`, user
     docs, and `CHANGELOG.md`.
   - *Exit gate:* full lint, type, import-isolation, combined base/`[milp]`/4-device branch coverage (`>= 90%`), build,
     and pre-tag GPU gates pass.

### Target Files to Create/Modify

#### 1. `./pyproject.toml` (`Modify`)

- **Type / Scope:** Package build, dependency, and static-analysis configuration.
- **Proposed Changes:** Bump `project.version` to `"0.2.0"` (after `v0.1.2` PyPI release); add
  `[project.optional-dependencies]` with `milp = ["scipy>=1.14.1"]`; add `[tool.ty.analysis]` setting
  `allowed-unresolved-imports = ["scipy.**"]` so `ty check src` passes in base environments where `scipy` is absent;
  retain `dependencies = ["jax>=0.11.1", "ml-dtypes>=0.5.0"]`, `[tool.coverage.run] branch = true`, and
  `[tool.coverage.report] fail_under = 90`.

#### 2. `./uv.lock` (`Modify`)

- **Type / Scope:** Resolved dependency lockfile.
- **Proposed Changes:** Regenerate via `uv lock` so `0.2.0` package metadata and the optional `milp` extra resolve
  deterministically across Python `3.12`–`3.14` without adding `scipy` to the base dependency tree.

#### 3. `./.gitlab-ci.yml` (`Modify`)

- **Type / Scope:** CI pipeline verification.
- **Proposed Changes:** Within the existing single `test` job using `uv run --locked`: extend the isolated `--no-dev`
  import-isolation check to assert `import lignax` loads none of
  `{'equinox', 'flax', 'optax', 'onnx', 'onnxruntime', 'tensorrt', 'scipy', 'lignax.calibrate', 'lignax.ptq', 'lignax.allocate'}`;
  run `uv run --locked coverage run --parallel-mode -m pytest` (base, zero `scipy`),
  `uv run --locked --extra milp coverage run --parallel-mode -m pytest` (with SciPy), and
  `XLA_FLAGS="--xla_cpu_enable_fast_math=false --xla_force_host_platform_device_count=4" uv run --locked --extra milp coverage run --parallel-mode -m pytest tests/test_formats_conformance.py tests/test_numerics_and_ste.py tests/test_hygiene.py tests/test_calibrate.py tests/test_ptq.py tests/test_allocate.py`
  (IEEE-754 conformance + 4-CPU-device GSPMD sharding emulation), followed by `uv run --locked coverage combine` and
  `uv run --locked coverage report` (`>= 90%` combined branch coverage).

#### 4. `./src/lignax/numerics.py` (`Modify`)

- **Type / Scope:** Tier 4 Layer 1 pure array numerics.
- **Proposed Changes:** Factor and export
  `scales_from_range(r_min, r_max, encoding, *, eps=1e-7, zero_fallback_scale=None, centered_zero_point=False, global_amax=None) -> tuple[Array, Array | None, Array | None, Array, Array]`
  returning `(scale, zero_point, global_scale, eps_clamped, scale_clamped)`, with `zero_point` cast to
  `encoding.format.native_dtype` (`None` when symmetric or non-`IntFormat`), elementwise `bool_[*scale_shape]` clamping
  flags, and `global_amax` broadcastable to `r_min`/`r_max`. Handle single-level `float32`, `float8_e8m0fnu`
  (`[2^-127, 2^127]`), `float8_e4m3fn` (`[2^-9, 448.0]`), zero-span `zero_fallback_scale` (`eps_clamped = True` iff
  fallback `< eps`, `scale_clamped` iff format clamping applies), asymmetric zero-inclusive `IntFormat` zero points
  (including `centered_zero_point=True`), and two-level `nvfp4` / two-level `nf4` (OR-broadcasting outer `global_scale`
  `eps`-clamping into `eps_clamped`), shared across `quantizer.py` and `calibrate.py`.

#### 5. `./src/lignax/quantizer.py` (`Modify`)

- **Type / Scope:** Tier 7 Layer 2 quantizer nodes.
- **Proposed Changes:** Refactor `StaticQuantizer.from_range` and `LearnedQuantizer.from_range` to delegate single-level
  scale/zero-point derivation to `numerics.scales_from_range` (preserving existing `0D` `()` scale reshaping for
  standalone `Tensor(reduce_axes=None)` quantizers, `zero_init_scale`, and `centered_zero_point=True` in
  `LearnedQuantizer.from_range`), and add fail-closed concrete checks rejecting non-finite bounds or `r_min > r_max`
  with `ValueError`.

#### 6. `./src/lignax/paths.py` (`Modify`)

- **Type / Scope:** Tier 8 Layer 3 canonical PyTree path utilities.
- **Proposed Changes:** Add and export `escape_glob_path(path: str) -> str`, splitting via `split_unescaped_dots` and
  applying `glob.escape` per segment (`*`, `?`, `[`) so metacharacter-free paths hit `Or._exact_paths` in $O(1)$ and
  escaped metacharacter paths match exact characters via `Or._fallback`. Keep `iter_tree_leaves`, `map_tree_leaves`,
  `_is_direct_leaf`, and `ATOMIC_NODE_TYPES` unchanged so `hygiene.tree_nbytes` counts all stat array bytes accurately
  and `roles.combine` stays intact.

#### 7. `./src/lignax/plan.py` (`Modify`)

- **Type / Scope:** Tier 9 Layer 3 quantization plan matching and validation.
- **Proposed Changes:** In `_evaluate_plan_matches` (`L768`) and `explain` (`L827`), inspect each leaf's `ancestors`
  tuple from `paths.iter_tree_leaves(model)` and treat any leaf whose `ancestors` contain a node with
  `getattr(type(anc), "_lignax_frozen_stat_node", False)` as `"non_float"` (appending to `skipped_non_float` in
  `explain` and skipping rule matching/quantization so `QuantPlan` rules never quantize stat buffers).

#### 8. `./src/lignax/roles.py` (`Modify`)

- **Type / Scope:** Tier 9 Layer 3 semantic leaf role classification.
- **Proposed Changes:** Add duck-typed `getattr(type(node), "_lignax_frozen_stat_node", False)` handling with zero
  upward imports in both entry points: (a) `leaf_roles(node)` flattens one level
  (`jtu.tree_flatten_with_path(node, is_leaf=lambda x: x is not node)`) and maps every direct non-`None`
  `GetAttrKey.name` child to `ROLE_QUANT_FROZEN` (`"quant.frozen"`); (b) `_map_tree_with_roles(node, leaf_fn)`
  recursively traverses the stat subtree (including nested `CholeskyStatus` and `RangeDiagnostics`) and calls
  `leaf_fn(leaf, ROLE_QUANT_FROZEN)` on every non-`None` descendant leaf while preserving `None`. This classifies
  stat-container leaves as `ROLE_QUANT_FROZEN` / `False` across `roles()`, `trainable_mask()`, `decay_mask()`,
  `partition()`, and `meristax`'s `leaf_roles` delegation.

#### 9. `./src/lignax/hygiene.py` (`Modify`)

- **Type / Scope:** Tier 9 Layer 3 QAT/PTQ diagnostics and telemetry.
- **Proposed Changes:**
  - `quantizer_health`: keep `partition_axes: tuple[str, ...] | None = None` (rejecting bare `str` with `TypeError`),
    add `include_qarray: bool = False` (validating `type(include_qarray) is bool`, preserving Design 01's default skip
    behavior), and retain the exact existing 5-key `per_leaf` schema (`scale_min`, `scale_max`, `scale_at_eps_fraction`,
    `nonfinite_scale_count`, `saturation_fraction`—pointing code inspection to `hygiene.quantized_codes`). When
    `include_qarray=True`, inspect `QArray` leaves: call `leaf._check_integrity()`, locally unpack sub-byte `values` if
    `leaf.packed=True`, compute `float8_e8m0fnu` extrema via `uint8` code order, multiply `scale * global_scale` on
    two-level encodings, compute `saturation_fraction` (`(decoded <= qmin) | (decoded >= qmax)` for
    `IntFormat`/`FloatFormat`, `(raw_idx == 0) | (raw_idx == len(levels) - 1)` for `CodebookFormat`, `0.0` when
    `values.size == 0`, reduced via `_psum_over(..., axes)`), and feed global rollups.
  - `_reconstruct_f32_deterministic`: extend to accept plain real-floating `Array` inputs (via
    `rounding._check_real_floating` + `astype(jnp.float32)`) and call `leaf._check_integrity()` on `FakeQuantized` and
    `QArray` leaves before reconstructing `float32`.

#### 10. `./src/lignax/calibrate.py` (`Create`)

- **Type / Scope:** Tier 11 Design 02 offline range calibration module.
- **Proposed Changes:** Implement and export:
  - `Histogram` (`_lignax_frozen_stat_node = True`): dual-mode (`"log_linear"` default with `2,305` monotonic signed
    bins, `1.56%–3.125%` relative bin width, fused `jnp.sum` zero-bin extraction + `mode="drop"` scatter; `"linear"`
    with `num_bins=2048` default, concrete or traced `linear_bounds`, and `bounds_mismatch` detection), explicit
    `uint32[*scale_shape]` split-64-bit fields (`counts_lo`/`counts_hi`, `sample_count_lo`/`sample_count_hi`,
    `nonfinite_count_lo`/`nonfinite_count_hi`, `underflow_count_lo`/`underflow_count_hi`,
    `overflow_count_lo`/`overflow_count_hi`), `Histogram.observe(...)` (`num_bins=None`, `keepdims=None` inferring
    `True` for `Channel` and `Tensor(reduce_axes=(...))`, mutually exclusive `encoding_or_spec` vs. `reduce_axes`,
    `valid_mask`, rejecting `Block`/`Block2D`, `max_channels=16384`), `Histogram.merge`, pure-NumPy
    `Histogram.merge_host`, and `Histogram.counts_u64()`.
  - `RangeDiagnostics` (`_lignax_frozen_stat_node = True`, static
    `method: Literal["minmax", "percentile", "mse", "estimate"]`, explicit `*_lo`/`*_hi` `uint32[*scale_shape]` counts,
    `degenerate_fallback`) and `CalibratedParams` (`_lignax_frozen_stat_node = True`, optional
    `zero_point`/`global_scale` PyTree children gated on static `Encoding`, and target bridges `.to_static_quantizer`,
    `.to_learned_quantizer` requiring `isinstance(spec.range, Learned)`, and `.quantize` rejecting
    `rounding == "stochastic"` and validating `spec.encoding == self.encoding`).
  - `estimate_scales(x, encoding_or_spec, *, eps=None)` (handling `Fixed`/`Learned` presets such as
    `presets.w4_per_channel`, and computing `r_min`/`r_max` from `x` for diagnostics when `CustomRangeEstimator` is
    used), plus offline solvers `minmax`, `percentile` (one-sided `|x|` symmetric—using folded `|x|` CDF on asymmetric
    `"linear"` `Histogram`—and two-sided zero-inclusive asymmetric, tail-anchored on `[hist.min_val, hist.max_val]`),
    and deterministic `mse` (`num_candidates >= 2`, `0 < min_shrink < 1`, `p_norm > 0`, rejecting
    `rounding == "stochastic"`, static `M_e8m0 = 16` exponents on `float8_e8m0fnu`, `M // 2` log-spaced + `M - M // 2`
    `[90%, 100%]` CDF quantiles on `Histogram`, 2-stage `M // 2` coarse + `M - M // 2` fine bracket on `Array`,
    asymmetric 2-pass `max(1, M // 4)` sweeps, fixed outer `global_scale` on two-level `nvfp4`/`nf4`).

#### 11. `./src/lignax/ptq.py` (`Create`)

- **Type / Scope:** Tier 12 Design 02 matrix PTQ solvers and soft-rounding primitives.
- **Proposed Changes:** Implement and export:
  - `InputStats` (`_lignax_frozen_stat_node = True`): running-sum monoid (`xxt` in `Precision.HIGHEST`, `x_sum`,
    `act_abs_sum`, scalar `()` `uint32` `sample_count_lo`/`sample_count_hi`/`nonfinite_count_lo`/`nonfinite_count_hi`),
    `observe(x, valid_mask=None)` requiring `valid_mask.shape == x.shape[:-1]`, `merge`, `merge_host`, `.hessian()`,
    `.mean()`, and `.act_abs_mean()`.
  - `CholeskyStatus` (`_lignax_frozen_stat_node = True`, `converged`, `effective_damping`, `damp_retries`,
    `dead_columns`, `nonfinite_input`), `damped_cholesky` (`percdamp > 0`, non-finite short-circuit, dead-column
    decoupling with $\lambda$ added only to active diagonals and all-dead returning `L = I, converged = True`, bounded
    `lax.while_loop`), `HessianFactor` (`_lignax_frozen_stat_node = True`, `dead_mask: bool_[d_in]` in original
    unpermuted column order), and `factor_hessian` (single reversed-Cholesky).
  - `GPTQDiagnostics` (`_lignax_frozen_stat_node = True`,
    `fell_back_to_rtn = ~cholesky_converged | (dead_columns == d_in)`) and 2D `gptq`: left-looking static-`lax.scan`
    emitting `q_blk` (plus `scale_blk`/`zp_blk` under `dynamic_groups=True`, sliced `:(d_in // G)` post-scan) as scan
    outputs `ys`, accumulating pre-encode `nonfinite_output_count` inside the inner column scan before `Format.encode` /
    `_encode_scaled`, recording device diagnostics without raising inside `gptq`, validating `HessianFactor` kwarg
    conflicts, supporting all frozen-scale Design 01 2D granularities under `dynamic_groups=False`, restricting
    `dynamic_groups=True` to `block_size % G == 0` (`G <= block_size`) on single-level `Block(-1, G)` with
    `actorder=False`, `perm=None`, `scale=None`, computing damped Hessian losses via
    `solve_triangular(U, Delta_W_p.T, lower=False, trans="T")`, and per-child GSPMD TP resharding gating both axes of
    every `QArray` child by divisibility (`axis 0` by `row_mesh_size`, `axis 1` by `tp_size`).
  - Explicit N-D Conv adapters `fold_weight_2d` (accepting `Tensor`, `Channel` preserving `out_axis`, or trailing
    `Block(-1, G)` dividing `W.shape[-1]`, rejecting other `Block`/`Block2D` with `ValueError`), `unfold_qarray_nd`, and
    `gptq_conv` (folding explicit N-D `scale`/`zero_point` identically to `weight`).
  - Stateless soft-rounding primitives `GridBrackets` (`_lignax_frozen_stat_node = True`, `q_lo`/`q_hi` as `float32`
    unscaled values in scaled grid space), `grid_brackets` (collapsing negative saturated `IntFormat` bounds to
    `(qmin, qmin)`, `scale=None` via `estimate_scales`, and optional `fmt.grid_brackets` hook), `soft_round`, and
    `soft_round_init` (double-where `NaN`-gradient guards).
  - `Provisional` `asymmetric_weight_target` (permuting/unpermuting via `h_tilde_factor.perm`/`inv_perm`, zeroing
    original-order `h_tilde_factor.dead_mask` after `inv_perm`, no-op when `~status.converged`).
  - `LeafPTQReport` / `PTQReport` (exact typed schemas converting unconverged/non-GPTQ fields to `None` / JSON `null`,
    `PTQReport.leaves: tuple[LeafPTQReport, ...]`, `manifest_fingerprint: str | None`, `.fingerprint()` excluding
    `lignax_version`) and `quantize_plan` (`PlanManifest` via `verify_plan_compatibility`, `method="rtn"` and
    `on_missing_stats="rtn"` via `calibrate.estimate_scales(...).quantize(...)`, `method="mse"`, `conv_out_axis`,
    `stats_groups` path-to-`group_id` validation + `stats_groups.get(path, path)` lookup without `id()` deduplication,
    `ValueError` on missing/unused stats-key diffs, complete compile cache key, `jax.block_until_ready`).

#### 12. `./src/lignax/allocate.py` (`Create`)

- **Type / Scope:** Tier 13 Design 02 mixed-precision sensitivity table and knapsack allocators.
- **Proposed Changes:** Implement and export:
  - `CandidateScore`, `GroupSensitivity`, and `SensitivityTable` (`schema_version=1`, finite non-negative `damage >= 0`,
    `parse_constant` rejecting `NaN`/`Infinity`, non-empty/unique/disjoint checks, total candidate+member cap
    `<= _MAX_MANIFEST_ENTRIES`, `.fingerprint()` hashing `schema_version`, `metric`, `cost_units`, and canonical
    `groups` excluding `metadata`, `__str__`, `merge_groups`, `merge_samples` enforcing exact group/member/choice
    alignment).
  - Additive local scorers `score_sse`, `score_hessian_trace` (`Array | InputStats`, 2D), and `score_fisher_diagonal`
    reconstructing `QArray | FakeQuantized | Array` via `hygiene._reconstruct_f32_deterministic`; cost helpers
    `candidate_storage_bits`, `budget_from_avg_bits`, and `budget_from_bytes`.
  - `AllocationReport` (`schema_version=1`,
    `status: Literal["optimal", "feasible", "feasible_time_limit", "infeasible", "tolerance_reached"]`, nullable
    `lower_bound`/`upper_bound`/`optimality_gap`/`achieved_budgets`/`exact_budget_slack` on `"infeasible"`,
    `choice_histogram: dict[str, int]`, `eval_count=0`, `eval_history=()`, `.fingerprint()` excluding `elapsed_seconds`)
    and `AllocationResult` (`.to_quant_plan` raising `ValueError` on infeasible reports or missing `choice_specs`,
    emitting `Pattern(p)` for single-path choices and `Or(tuple(Pattern(p) for p in paths))` for multi-path choices,
    omitting empty filtered choices to prevent dead-rule `ValueError` in `plan._evaluate_plan_matches`, keeping rule
    count `<= _MAX_PLAN_RULES`).
  - Zero-SciPy `allocate_lp_hull` (Pareto-nondominated set for integer split/slack fill, lower convex hull for exact LP
    `lower_bound`, `"optimal"` at gap `0.0` / `"feasible"` otherwise), lazy-SciPy `allocate_milp`
    (`pruned_dominated_count`, `c / max(|c|)` normalization without `1.0` floor, tight HiGHS tolerances, exact unscaled
    verification, Pass-2 `margin_k = max(abs(budget_k) * 1e-9, 1.0)`, greedy downgrade tie-breaking by
    `(delta_damage / max(cost_saved, 1e-12), group_id, choice_id)`), and `bisect_budget` (`rel_tol=1e-3`,
    `secondary_budgets`, boundary contracts).

#### 13. `./src/lignax/__init__.py` (`Modify`)

- **Type / Scope:** Tier 14 top-level package facade.
- **Proposed Changes:** Add `if TYPE_CHECKING:` imports for `allocate`, `calibrate`, and `ptq`; add `"allocate"`,
  `"calibrate"`, and `"ptq"` (sorted) to `__all__`; implement PEP 562 `__getattr__(name: str)` and `__dir__()` loading
  those three submodules lazily via `importlib.import_module` so `import lignax` keeps zero eager import of Design 02 or
  `scipy` and preserves `lignax.minmax` unchanged.

#### 14. `./src/lignax/EGM.md` (`Modify`)

- **Type / Scope:** Internal module engineering guide.
- **Proposed Changes:** Update the 1-indexed runtime import DAG numbered list to 15 tiers (`calibrate` [11], `ptq` [12],
  `allocate` [13], `__init__` [14]), record stability tiers (`Normative` vs. `Provisional` `asymmetric_weight_target`),
  document the `_lignax_frozen_stat_node` stat-container classification invariant across `plan.py` and `roles.py`
  (keeping `paths.iter_tree_leaves` intact for `hygiene.tree_nbytes`), and document JAX/XLA pitfalls for split-`uint32`
  64-bit counters, single reversed-Cholesky `Precision.HIGHEST`, and `CodebookFormat` asymmetric bracketing.

#### 15. `./tests/test_export_ops.py` (`Modify`)

- **Type / Scope:** AST import-DAG and lazy-import isolation test suite.
- **Proposed Changes:** Update `_IMPORT_TIERS` and the tier comment at line 33 to the 15-tier map (`calibrate: 11`,
  `ptq: 12`, `allocate: 13`, `__init__: 14`), rename `test_runtime_import_dag_strict_12_tier_order` to
  `test_runtime_import_dag_strict_15_tier_order`, and add isolated-subprocess tests verifying `import lignax` loads none
  of `lignax.calibrate`, `lignax.ptq`, `lignax.allocate`, or `scipy`, and `import lignax.allocate` loads zero `scipy`
  modules until `allocate_milp` is called.

#### 16. `./tests/test_numerics_and_ste.py` (`Modify`), `./tests/test_quantizer.py` (`Modify`), and `./tests/test_hygiene.py` (`Modify`)

- **Type / Scope:** Phase 1 core consolidations, version/export checks, stat-node isolation, and `quantizer_health`
  tests.
- **Proposed Changes:**
  - `./tests/test_numerics_and_ste.py`: test `numerics.scales_from_range` across `float32`, `float8_e8m0fnu`,
    `float8_e4m3fn`, two-level `nvfp4` (`global_amax` + outer `eps_clamped` OR-broadcast), `fmt.native_dtype`
    `zero_point`, zero-span `zero_fallback_scale`, and `centered_zero_point=True`.
  - `./tests/test_quantizer.py`: test `StaticQuantizer.from_range` and `LearnedQuantizer.from_range` delegation,
    concrete non-finite and `r_min > r_max` rejection, preserved `0D` `Tensor()` scales, and `centered_zero_point=True`
    behavior in `LearnedQuantizer.from_range`.
  - `./tests/test_hygiene.py`:
    - Update line 583 version assertion (`"0.1.2"` -> `"0.2.0"`) and verify `"calibrate"`, `"ptq"`, and `"allocate"` in
      `lignax.__all__` and `dir(lignax)`.
    - Test `paths.escape_glob_path`, `hygiene._reconstruct_f32_deterministic` on plain `Array` + `_check_integrity()`,
      and `hygiene.tree_nbytes` accuracy on stat containers.
    - Keep default `include_qarray=False` assertions passing; test 5-key `quantizer_health(..., include_qarray=True)` on
      unpacked/packed `QArray` (`float32`, `e8m0` code `0x00` DAZ/FTZ safety, two-level `nvfp4`, `CodebookFormat` index
      saturation, `size == 0 -> 0.0`, `type(include_qarray) is bool`, `partition_axes` rejecting bare `str`, and
      4-CPU-device SPMD collectives gated with `pytest.mark.skipif(jax.device_count() < 4, ...)`).
    - Test `roles.leaf_roles`, `_map_tree_with_roles`, `trainable_mask`, `decay_mask`, `partition`, and `QuantPlan`
      classification using a Phase 1 dummy `_lignax_frozen_stat_node` dataclass, extended in Phases 2–3 to all 8
      concrete containers (including nested `CholeskyStatus` and `RangeDiagnostics`).

#### 17. `./tests/test_calibrate.py` (`Create`)

- **Type / Scope:** Range calibration conformance and overflow test suite (reusing `assert_aux_data_allowed` and
  `assert_bitwise_equal` from `tests/conftest.py`).
- **Proposed Changes:**
  - *`Histogram` monoid and overflow:* verify `"log_linear"` (including exact-zero `jnp.sum` extraction) and `"linear"`
    (concrete and traced `linear_bounds`) associativity/commutativity across shard permutations, `> 2^32` accumulation
    under `jax_enable_x64=False`, `valid_mask`, empty-batch identity, `bounds_mismatch`, `keepdims=None` on `Channel`
    and `Tensor(reduce_axes=(...))`, `Block`/`Block2D` rejection, `counts_u64()`, and pure-NumPy `merge_host`.
  - *Range solvers and `estimate_scales`:* verify `estimate_scales` on `presets.w4_per_channel` (`range=Learned`) and
    `CustomRangeEstimator`; test `minmax`, `percentile` (including folded `|x|` CDF for symmetric encodings on
    asymmetric `"linear"` histograms), and deterministic `mse` (500x-outlier activations, static `M_e8m0=16` `e8m0`
    exponents, `e4m3fn`, two-level `nvfp4` fixed outer `global_scale`, asymmetric 2-pass `max(1, M // 4)` sweeps, and
    `rounding == "stochastic"` rejection).
  - *`CalibratedParams` bridges:* verify static `Encoding`-gated PyTree children, `.to_static_quantizer`,
    `.to_learned_quantizer` (`Learned` range guard), `.quantize` (`stochastic` rejection), and encoding-mismatch
    rejection.

#### 18. `./tests/test_ptq.py` (`Create`)

- **Type / Scope:** Matrix PTQ, 4-CPU-device GSPMD sharding emulation, and reference-paper parity test suite (reusing
  `assert_aux_data_allowed`, `assert_bitwise_equal`, `MockLinear`, `MockConv2d`, `make_mock_vit`, and
  `make_stacked_model` from `tests/conftest.py`).
- **Proposed Changes:**
  - *`InputStats` and `damped_cholesky` / `factor_hessian`:* verify running-sum associativity,
    `valid_mask.shape == x.shape[:-1]`, `.act_abs_mean()`, FP16/BF16 overflow safety, `percdamp > 0`, non-finite
    short-circuit, dead-column decoupling (active-only $\lambda$, all-dead `converged=True`, original-order
    `dead_mask`), rank-deficient `N < d_in` adaptive damping, and single reversed-Cholesky equivalence to
    $(H + \lambda I_{\text{active}})^{-1}$.
  - *`gptq` reference parity and format coverage:* verify 1-to-1 numerical parity on uniform integer encodings against a
    standalone `IST-DASLab/gptq` reference implementation (`atol=1e-4` on dequantized weights / exact integer codes for
    `actorder=False`, `actorder=True` frozen scales, and `dynamic_groups=True` with `block_size % G == 0`); separately
    verify Lignax formats (`nf4`, `mxfp4` `e8m0` `0x00`, `nvfp4`, `Block2D`), `G > block_size` and `HessianFactor`
    kwarg-conflict rejection, in-scan pre-encode `nonfinite_output_count`, `fell_back_to_rtn`, and
    `packing.validate_codes_host`.
  - *Conv adapter and 4-CPU-device GSPMD sharding emulation:* verify `gptq_conv` `OIHW` equivalence to `im2col`
    (including explicit N-D `scale`/`zero_point` folding and invalid `Block`/`Block2D` rejection); verify 4-CPU-device
    GSPMD sharding emulation (gated with `pytest.mark.skipif(jax.device_count() < 4, ...)`) across replicated,
    `P("tp", None)`, `P(None, "tp")`, and 2D `P("fsdp", "tp")` weights checking both-axis divisibility on every `QArray`
    child.
  - *Soft-rounding, `asymmetric_weight_target`, and `quantize_plan`:* verify `soft_round` / `soft_round_init` parity
    against Nagel et al. (ICML 2020) Eq. 23 and `grid_brackets` (`float32` scaled-grid `(q_lo, q_hi)` across `IntFormat`
    including negative saturated outliers, `FloatFormat`, asymmetric `NF4`, `e8m0`, and `x_hi == x_lo` zero-`NaN`
    gradients); verify `asymmetric_weight_target` ICML 2025 `GPTAQ` error reduction under unpermuted and permuted
    `HessianFactor`s (applying original-order `dead_mask` after `inv_perm`) plus `converged=False` no-op; verify
    `quantize_plan` + `PTQReport` JSON round-trips (including unconverged/non-GPTQ `null` fields, `.fingerprint()`
    excluding `lignax_version`, `stats_groups` lookup, `method="rtn"`/`"mse"`, `PlanManifest`, `conv_out_axis`,
    `ValueError` stats-key diffs, and `compile_plan().fingerprint() == extract_manifest().fingerprint()`).

#### 19. `./tests/test_allocate.py` (`Create`)

- **Type / Scope:** Mixed-precision sensitivity table and knapsack reference-parity test suite (gating SciPy tests with
  `pytest.importorskip("scipy")`).
- **Proposed Changes:**
  - *Table schema, merges, and scorers:* verify `SensitivityTable` JSON round-trips (`parse_constant` `NaN`/`Infinity`
    rejection, duplicate/overlap/empty/entry-cap errors, `.fingerprint()` excluding `metadata`, `merge_groups`, and
    `merge_samples` exact group/member/choice alignment); verify `score_sse`, `score_hessian_trace`, and
    `score_fisher_diagonal` across unpacked/packed `QArray`, `FakeQuantized`, and `Array` (plus negative-Fisher
    rejection) and `candidate_storage_bits` including `"keep_float"`.
  - *Solvers and reports:* verify `allocate_lp_hull` LP lower bound, Pareto-nondominated non-convex integer slack fill,
    `"optimal"` vs. `"feasible"` statuses, and gap against `scipy.optimize.milp` (HAWQ-V3 formulation); verify
    normalized `allocate_milp` exact unscaled integer feasibility on synthetic 70B-scale magnitudes (`~3e11` bits +
    `~1e-9` Fisher damages, including Pass-2 `margin_k` tightening and greedy downgrade tie-breaking), multi-budget
    solving, `AllocationReport` JSON round-trips (including `"infeasible"` `null` fields and `.fingerprint()`), and
    `ImportError` mentioning `lignax[milp]` and `allocate_lp_hull` when `scipy` is monkeypatched absent.
  - *Bisection and `QuantPlan` bridge:* verify `bisect_budget` (`rel_tol`, boundary cases, deduplicated `<= 12`-eval
    convergence) and `AllocationResult.to_quant_plan()` (`ValueError` on infeasible/missing `choice_specs`, `Pattern(p)`
    for 1-path choices and `Or(...)` for multi-path choices, `<= _MAX_PLAN_RULES`, `"keep_float"` `Rule(skip=True)`,
    omitting empty filtered choices, and `Or._exact_paths` / `Or._fallback` matching on escaped metacharacters).

#### 20. Documentation and Release Metadata (`Create` / `Modify`)

- `./docs/calibration-and-ptq.md` (`Create`) — User guide covering single-pass activation calibration, bounded-memory
  GPTQ (single- and multi-GPU TP), researcher soft-rounding/GPTAQ composition, and mixed-precision allocation.
- `./docs/api-reference.md` (`Modify`) — Document public APIs for `lignax.calibrate`, `lignax.ptq`, `lignax.allocate`,
  `numerics.scales_from_range`, `paths.escape_glob_path`, and `hygiene.quantizer_health(..., include_qarray=...)`.
- `./docs/development.md` (`Modify`) — Update the 4-bullet layer architecture list (`Layers 1–4`), the `--no-dev`
  import-isolation check, the 4-CPU-device `XLA_FLAGS` conformance/GSPMD command, and dual base/`[milp]`
  `coverage combine` verification commands.
- `./docs/designs/02-calibration-and-ptq.md` (`Modify`) and `./docs/designs/SITEMAP.md` (`Modify`) — Update Design 02
  status from `Draft` to `Implemented` upon release completion.
- `./README.md` (`Modify`) and `./CHANGELOG.md` (`Modify`) — Add `pip install 'lignax[milp]'` note, link
  `./docs/calibration-and-ptq.md`, and add the `v0.2.0` release entry.

### Verification Plan

- **Lint, Format, Markdown, and Type Checking:**
  ```bash
  devenv shell -- uv run --locked ruff check src tests && \
  devenv shell -- uv run --locked ruff format --check src tests && \
  devenv shell -- uv run --locked mdformat --check --wrap 120 ./*.md docs src tests && \
  devenv shell -- uv run --locked ty check src
  ```
- **Isolated Base-Import Isolation Check (Zero Eager Design 02 or `scipy` Imports):**
  ```bash
  devenv shell -- uv run --locked --no-dev python -c "import sys, lignax; banned = {'equinox', 'flax', 'optax', 'onnx', 'onnxruntime', 'tensorrt', 'scipy', 'lignax.calibrate', 'lignax.ptq', 'lignax.allocate'}; assert not (banned & set(sys.modules))"
  ```
- **Unit, Reference Parity, IEEE-754 Conformance, 4-CPU-Device GSPMD Sharding Emulation, and Combined Branch Coverage
  (`>= 90%`):**
  ```bash
  rm -f .coverage .coverage.* && \
  devenv shell -- uv run --locked coverage run --parallel-mode -m pytest && \
  devenv shell -- uv run --locked --extra milp coverage run --parallel-mode -m pytest && \
  XLA_FLAGS="--xla_cpu_enable_fast_math=false --xla_force_host_platform_device_count=4" \
    devenv shell -- uv run --locked --extra milp coverage run --parallel-mode -m pytest \
      tests/test_formats_conformance.py tests/test_numerics_and_ste.py tests/test_hygiene.py \
      tests/test_calibrate.py tests/test_ptq.py tests/test_allocate.py && \
  devenv shell -- uv run --locked coverage combine && \
  devenv shell -- uv run --locked coverage report
  ```
- **Package Build Verification:**
  ```bash
  devenv shell -- uv build --no-cache --no-sources
  ```
- **GPU Temporary-Memory and Contention Gate (before tagging `v0.2.0`):** On a single-layer `(4096, 14336)` GPTQ solve
  (`nf4` and `int4`), inspect lowered HLO text to confirm zero `sort` / `searchsorted` ops and inspect
  `compiled.memory_analysis().temp_size_in_bytes` (per [AGENTS.md](../../AGENTS.md)) against
  `<= 2.0 * (2 * d_in^2 + 2 * d_out * D_pad) * 4` bytes; benchmark `"log_linear"` `Histogram.observe` on
  `(16, 4096, 1024)` `bfloat16` 90%-zero post-ReLU tensors confirming wall time stays `<= 1.5x` dense uniform-random
  inputs.

______________________________________________________________________

*Drafted with EGM*
