# Design 02: Calibration, PTQ Solvers, and Mixed-Precision Allocation

- **Author:** clementpoiret
- **Status:** Implemented (`v0.3.0`)
- **Date:** 2026-12-14

______________________________________________________________________

## Overview

Design 02 (`docs/designs/02-calibration-and-ptq.md`, indexed in [SITEMAP.md](./SITEMAP.md)) extends
[Design 01 (`01-core-spine.md`)](./01-core-spine.md) with framework-free post-training quantization (PTQ), offline range
calibration, and mixed-precision bit allocation while keeping Design 01's frozen `Format`, `Encoding`, `QSpec`,
`QArray`, and `PlanManifest` schemas unchanged.

The runtime dependency boundary stays strict: `import lignax` requires only `jax>=0.11.2` and `ml-dtypes>=0.5.0`, with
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
   rectified-sigmoid `soft_round` / `soft_round_init` primitives, closed-form completing-the-square asymmetric
   pre-shifts (`asymmetric_weight_target`, `Normative`), `Provisional` single-leaf proximal weight-magnitude
   preprocessing (`magr`), optional frozen-scale column permutations (`perm`), additive local sensitivity scorers, and
   normalized multi-budget `scipy.optimize.milp` solving—without duplicating format arithmetic, sub-byte bit layout, or
   XLA CPU `float8_e8m0fnu` DAZ/FTZ safeguards.

### Cross-Library Ownership and Glossary

Two sibling JAX libraries consume `lignax`: `meristax` (Equinox model definitions, activation sites, forward-pass
streaming calibration, quantized checkpoints, and ONNX export across its Designs `03`–`05`) and `auxinax` (Optax-based
optimizers, quantization-aware parameter routing, and training step builders across its Designs `01`–`03`). Ownership
across `lignax`, `meristax`, and `auxinax` follows one boundary: **`lignax` never mutates or couples two distinct
parameter leaves**. Lignax owns stateless solvers, including iterative single-matrix proximal updates. Auxinax owns
persistent optimizer state and training. Meristax Design `05` owns Equinox model traversal, forward-pass streaming
collectors, and multi-parameter layer transforms, while `lignax` consolidates all single-tensor quantization, range,
Cholesky, glob-escaping, and table allocation math.

| Term / Symbol                                                                                                                                                                                                              | Owner                                                 | Stability     | Definition and Role                                                                                                                                                                                                                                                                                                            |
| :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------- | :------------ | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Histogram`                                                                                                                                                                                                                | `lignax.calibrate`                                    | `Normative`   | Immutable PyTree container holding overflow-safe bin counts, layout metadata (`"log_linear"` static IEEE-754 bit buckets or `"linear"` fixed-edge bins), sample/non-finite/tail counts, and exact associative merging.                                                                                                         |
| `CalibratedParams` / `RangeDiagnostics`                                                                                                                                                                                    | `lignax.calibrate`                                    | `Normative`   | Intermediary range/scale results emitted by offline `minmax`, `percentile`, `mse`, and `estimate_scales`, carrying saturation/clamping diagnostics and bridging `0D` `StaticQuantizer`/`LearnedQuantizer` vs. `keepdims` `QArray`.                                                                                             |
| `scales_from_range` / `estimate_scales`                                                                                                                                                                                    | `lignax.numerics` / `calibrate`                       | `Normative`   | Shared Layer-1 range-to-scale derivation and `Encoding`-level dynamic trial scale estimator (resolving `presets.w4_per_channel`'s `range=Learned` without errors and replacing duplicated clamp math in `meristax`).                                                                                                           |
| `InputStats`                                                                                                                                                                                                               | `lignax.ptq`                                          | `Normative`   | Per-site FP32 Gram sums ($X^\top X$), sums ($X^\top \mathbf{1}$), activation L1 sums, sample counts, and non-finite row counts with optional `valid_mask`.                                                                                                                                                                     |
| `HessianFactor` / `damped_cholesky`                                                                                                                                                                                        | `lignax.ptq`                                          | `Normative`   | Reusable single reversed-Cholesky inverse factor ($U^\top U = H_{\text{damped}}^{-1}$) with dead-channel decoupling and bounded on-device adaptive damping; shared across sibling projections and `meristax` `CLoQ` (Calibrated LoRA Initialization for Quantized Models).                                                     |
| `gptq` / `gptq_conv` / `PTQReport`                                                                                                                                                                                         | `lignax.ptq`                                          | `Normative`   | 2D-core left-looking static-`lax.scan` block-Cholesky PTQ solver (`actorder: bool`, optional frozen-scale `perm`, explicit `OIHW` Conv adapter, transient TP resharding) plus lazy-provider `QuantPlan` PTQ applier.                                                                                                           |
| `grid_brackets` / `soft_round` / `soft_round_init`                                                                                                                                                                         | `lignax.ptq`                                          | `Normative`   | Stateless lower/upper grid neighbor extractor `(x_lo, x_hi)` / `(q_lo, q_hi)` across `IntFormat`, `FloatFormat`, asymmetric `NF4`, and `e8m0` scales plus rectified-sigmoid soft interpolation and initialization for caller-owned AdaRound loops.                                                                             |
| `asymmetric_weight_target`                                                                                                                                                                                                 | `lignax.ptq`                                          | `Normative`   | Closed-form completing-the-square weight pre-shift $W_{\text{eff}} = W + \alpha (W G^\top)\tilde{H}_{\text{damped}}^{-1}$ over paired float/quantized-upstream activations ($X, \tilde{X}$) enabling `QEP` ($\alpha \in (0, 1)$) and ICML 2025 `GPTAQ` ($\alpha = 1.0$) error-propagation composition over unmodified `gptq`.  |
| `magr`                                                                                                                                                                                                                     | `lignax.ptq`                                          | `Provisional` | Single-leaf fixed-count `jax.lax.fori_loop` $\ell_\infty$ weight-magnitude preprocessor (`Precision.HIGHEST`, 15-step power-iteration $\lambda_{\max}(H_{\text{reg}})$ step bound, row-wise Moreau $\ell_1$-ball projection, zero optimizer state; NeurIPS 2024 `MagR`).                                                       |
| `SensitivityTable` / `AllocationResult` / `AllocationReport`                                                                                                                                                               | `lignax.allocate`                                     | `Normative`   | Versioned JSON (`schema_version=1`) key-agnostic sensitivity table with string `group_id` + `members`, additive local proxy scorers (`sse`, `hessian_trace`, `fisher_diagonal`), LP-hull / MILP solvers, and reports.                                                                                                          |
| `escape_glob_path` / `split_unescaped_dots` / `key_path_to_str` / `spec.normalize_float_dtype_name` / `validate_node_integrity` / `StaticQuantizer.validate_scale_structure` / `quantizer_health(..., include_qarray=...)` | `lignax` / `paths` / `spec` / `quantizer` / `hygiene` | `Normative`   | Public path, float-dtype, node-integrity, and static-scale validators eliminating internal `lignax` imports in `meristax`, plus opt-in `QArray` scale/saturation inspection closing the post-PTQ observability blind spot (complementing `hygiene.quantized_codes`).                                                           |
| `SmoothQuant`, `RepQ-ViT`, `AWQ`, `bias_correction`, post-activation `AdaRound`/`FIMA-Q`, `CLoQ`, streaming collectors                                                                                                     | `meristax` Design `05` (`05-calibration-and-ptq.md`)  | Consumer      | Equinox layer-topology transforms, multi-leaf weight/bias/norm folding, block-streamed `AdaRound`/`FIMA-Q` (via Meristax's private `optax`/`auxinax`-free `_adaround_math.py` scanned FP32 Adam + annealed-$\beta$ kernel), and JAX `DebugEffect` streaming forward-pass calibration collectors built atop `lignax` Design 02. |

## The Problem

Under Design 01, Lignax supports QAT and round-to-nearest (RTN) weight quantization, while `meristax` Design `04` ships
min-max activation calibration and ONNX Q/DQ export. Four concrete numerical, memory, performance, and cross-library
gaps prevent accurate post-training quantization and mixed-precision deployment below 8 bits:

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
   - The reference `IST-DASLab/gptq` factors the Hessian, forms its inverse and factors that inverse again. The
     additional rounding can erase positive definiteness on ill-conditioned problems. Reduced-precision products can
     also perturb small eigenvalues. Check Cholesky results and quantization inputs before encoding. A non-finite value
     can become a valid code, including a zero. Opt-in `quantizer_health(..., include_qarray=True)` measures saturation
     and scale health, but cannot recover that information from the codes.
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

- **Zero base-dependency regression and zero Design 01 schema churn:** Keep `import lignax` strictly on `jax>=0.11.2`
  and `ml-dtypes>=0.5.0` (zero eager `scipy`, Equinox, Flax, Optax, or ONNX imports), expose Design 02 behind three lazy
  submodules (`lignax.calibrate`, `lignax.ptq`, `lignax.allocate`) placed strictly above Tier 10 (`lifecycle.py`) in the
  AST-verified import DAG, and leave Design 01's `Format` required protocol, `Encoding`, `QSpec`, `QArray` (no
  per-column group-index permutation buffer `g_idx`), and `PlanManifest` v1 schemas untouched with byte-identical
  `v0.1.x` `QSpec`, `Encoding`, and `PlanManifest` `to_dict()` JSON output.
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
  `Normative` closed-form `asymmetric_weight_target`, `Provisional` single-leaf `magr`, publicized path/dtype/integrity
  hooks (`paths.escape_glob_path`, `paths.split_unescaped_dots`, `paths.key_path_to_str`,
  `spec.normalize_float_dtype_name`, `validate_node_integrity`, `StaticQuantizer.validate_scale_structure`), a
  lazy-provider `QuantPlan` PTQ applier returning JSON `PTQReport`, and opt-in `QArray` inspection in
  `lignax.hygiene.quantizer_health`.
- **Zero-SciPy LP-hull single-budget and normalized `lignax[milp]` multi-budget allocation:** Ship versioned JSON
  `SensitivityTable` (`schema_version=1`, string `group_id` + `members`, `"keep_float"` baseline, multi-cost dict,
  separate group-union vs. sample-average merges), strictly additive scorers (`sse`, `hessian_trace`,
  `fisher_diagonal`), a NumPy-based Sinha-Zoltners LP-hull single-budget solver reporting an exact continuous LP lower
  bound and instance-specific optimality gap (typically `< 0.1%` on homogeneous multi-hundred-group tables without a
  dominant split group), a normalized lazy `scipy.optimize.milp` multi-budget solver verified against exact unscaled
  integer budgets at 70B scale, external $O(\log(1/\epsilon))$ `bisect_budget`, and compact
  `AllocationResult.to_quant_plan()` built on shared `lignax.paths.escape_glob_path`.
- **Reference-grounded CI verification (`>= 90%` combined branch coverage):** Verify numerical parity in CI (across both
  base and `--extra milp` environments combined via `coverage combine`) against `IST-DASLab/gptq`, ICML 2025 `GPTAQ` /
  Arai et al. (2025) `QEP` closed-form equations, Zhang et al. (NeurIPS 2024) `MagR`, Nagel et al. (ICML 2020) /
  `quic/aimet` soft-rounding equations, and `HAWQ-V3` / `scipy.optimize.milp`.

## Non-Goals

- Modifying Design 01's frozen `Format` required protocol, `QSpec` JSON schema, `QArray` fields (no `g_idx`), or
  `PlanManifest` v1 wire format.
- Adding runtime dependencies on Equinox, Flax, Optax, ONNX, ONNX Runtime, TensorRT, or eager `scipy`, or requiring any
  runtime changes in `auxinax` to call the single-matrix PTQ solvers.
- Implementing iterative gradient-based optimizer loops (`AdaRound` / `FIMA-Q`) inside `lignax` (owned by `meristax`
  Design `05` in its private `optax`/`auxinax`-free `_adaround_math.py` scanned FP32 Adam + annealed-$\beta$ block
  reconstructor).
- Implementing multi-parameter / layer-topology PTQ transforms inside `lignax`: `SmoothQuant`, `RepQ-ViT` (`repq_ln`),
  `AWQ` scale search and upstream folding, `bias_correction`, `CLoQ`, JAX `DebugEffect` forward-pass streaming
  calibration collectors, and output-noise forward evaluation sweeps (all owned by `meristax` Design `05`,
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

- **Given:** A researcher implementing post-activation block `AdaRound`/`FIMA-Q` (e.g., in `meristax` Design `05`) or
  sequential block-by-block `QEP` / ICML 2025 `GPTAQ` error propagation over `int4`, `fp4_e2m1fn`, `mxfp4`, or
  asymmetric `nf4` encodings, capturing paired float upstream activations $X$ and quantized-upstream activations
  $\tilde{X}$ to form $\tilde{H} = \frac{1}{N} \tilde{X}^\top \tilde{X}$ and cross-covariance
  $G = \frac{1}{N} \tilde{X}^\top (X - \tilde{X})$.
- **When:** The researcher calls `lignax.ptq.grid_brackets` + `lignax.ptq.soft_round` / `soft_round_init` inside a
  custom gradient loop, or computes `h_tilde_factor = lignax.ptq.factor_hessian(H_tilde)`,
  `w_eff = lignax.ptq.asymmetric_weight_target(w, g_cross, h_tilde_factor, alpha=...)`, and optional
  `w_eff = lignax.ptq.magr(w_eff, H_tilde, alpha=1e-4)` before calling
  `lignax.ptq.gptq(w_eff, h_tilde_factor, spec, compute_dtype=w.dtype)`.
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
    L2["Tiers 6-7: packing, qarray, quantizer (StaticQuantizer.validate_scale_structure)"]
    L3A["Tier 8: paths (escape_glob_path, split_unescaped_dots, key_path_to_str, validate_node_integrity)"]
    L3B["Tier 9: plan (stat-node skip), roles (_map_tree_with_roles, leaf_roles), hygiene (opt-in QArray quantizer_health)"]
    L3C["Tier 10: lifecycle"]
    CAL["Tier 11: calibrate (Histogram, minmax, percentile, mse, estimate_scales, CalibratedParams) | compute/ (Design 03, disjoint)"]
    PTQ["Tier 12: ptq (InputStats, damped_cholesky, factor_hessian, gptq, grid_brackets, soft_round, asymmetric_weight_target, magr, quantize_plan)"]
    ALLOC["Tier 13: allocate (SensitivityTable, scorers, allocate_lp_hull, allocate_milp, bisect_budget)"]
    INIT["Tier 14: __init__ (PEP 562 lazy calibrate / ptq / allocate / compute + numerics / paths / spec + validate_node_integrity)"]
    MER["Meristax Design 05: streaming collectors, SmoothQuant, RepQ-ViT, AWQ, bias_correction, AdaRound/FIMA-Q, CLoQ"]
    AUX["Auxinax Designs 01-03: optional integrations, development tests against Lignax 0.3"]

    L1 --> L15 --> L2 --> L3A --> L3B --> L3C
    L3C --> CAL --> PTQ --> ALLOC --> INIT
    CAL --> MER
    PTQ --> MER
    ALLOC --> MER
    L3B -.-> AUX
```

- **Packaging and CI.** The checkout declares `jax>=0.11.2`, `ml-dtypes>=0.5.0` and an optional `milp` extra with
  `scipy>=1.14.1`. Meristax's dependency and Auxinax's development requirement both select `lignax>=0.3.0,<0.4.0`. Use
  the [sibling checkouts](../getting-started.md#installation) or the same locally built wheel for integration tests.
  Import `scipy.optimize` inside `allocate_milp`. If unavailable, the error points to `lignax[milp]` and
  `allocate_lp_hull`. Check the minimal import separately from solver availability. CI runs the export and allocation
  tests in the base environment, then the suite with `--extra milp` and four forced CPU devices. It combines branch
  coverage before enforcing the 90% threshold.
- **15-tier acyclic runtime import DAG:** `_IMPORT_TIERS` in [tests/test_export_ops.py](../../tests/test_export_ops.py)
  enforces 15 tiers: `calibrate` and Design 03's `compute/` subpackage sit as mutually disjoint siblings at Tier `11`,
  `ptq` at Tier `12`, `allocate` at Tier `13`, and `__init__` at Tier `14`. Layers 1–3 (Tiers `0`–`10`) never import
  Design 02 or `compute/` modules. An isolated-subprocess import test asserts `import lignax` loads none of
  `lignax.calibrate`, `lignax.ptq`, `lignax.allocate`, `lignax.compute`, `scipy`, `equinox`, `flax`, `optax`, or `onnx`.
- **PEP 562 lazy submodule loading:** [src/lignax/\_\_init\_\_.py](../../src/lignax/__init__.py) defines
  `__getattr__(name: str)` and `__dir__()` loading `"calibrate"`, `"ptq"`, and `"allocate"` via
  `importlib.import_module` on first access, paired with `if TYPE_CHECKING:` imports and `"calibrate"`, `"ptq"`,
  `"allocate"` in `__all__`. Top-level `lignax.minmax` remains the `MinMax()` singleton with zero symbol collision.
- **PyTree contracts, role isolation, and concrete-vs-JIT validation boundaries:**
  - All eight array-bearing Design 02 device containers (`Histogram`, `CalibratedParams`, `RangeDiagnostics`,
    `InputStats`, `HessianFactor`, `CholeskyStatus`, `GPTQDiagnostics`, `GridBrackets`) are frozen dataclasses with
    `eq=False` registered via `jax.tree_util.register_dataclass`. Keys identify fields by attribute name. Mark static
    fields such as encoding, layout and flags with `metadata={"static": True}`. Absent scales and zero points are empty
    `None` subtrees. Validate inputs at solver boundaries so tracing and abstract reconstruction work without concrete
    buffers. Whole-node integrity checks stay scoped to the model's parameter and quantizer nodes.
  - None of these containers is added to `paths.ATOMIC_NODE_TYPES` (reserved exclusively for model parameter/quantizer
    nodes), keeping `paths.iter_tree_leaves` unchanged so `hygiene.tree_nbytes` accounts for every buffer accurately. To
    prevent accidental inclusion inside a model PyTree from marking floating-point stat buffers as trainable or matching
    them under `QuantPlan` rules, all eight containers set `_lignax_frozen_stat_node: ClassVar[bool] = True`. Tier 9
    ([src/lignax/roles.py](../../src/lignax/roles.py) and [src/lignax/plan.py](../../src/lignax/plan.py)) inspects that
    attribute via duck typing—classifying all non-`None` descendant leaves as `ROLE_QUANT_FROZEN` (`"quant.frozen"`) and
    skipping them as `"non_float"` during plan matching with zero upward imports (see
    [src/lignax/EGM.md](../../src/lignax/EGM.md#pytree-node-invariants)).
  - The frozen records support `to_dict` and `from_dict`. `CandidateScore` and `GroupSensitivity` serialize through
    their containing table. `SensitivityTable`, `AllocationResult`, `AllocationReport`, `LeafPTQReport` and `PTQReport`
    also support `to_json`, `from_json` and string summaries. JSON uses exact keys and rejects `NaN` and infinities.
    Reports encode unavailable metrics as `null`. `SensitivityTable`, `AllocationReport` and `PTQReport` expose
    canonical SHA-256 fingerprints.
  - **Concrete-vs-`jax.jit` validation boundary:** Host orchestrators and deserializers (`quantize_plan`,
    `Histogram.merge_host`, `InputStats.merge_host`, `SensitivityTable`, `allocate_*`) raise fail-closed Python
    `ValueError`s directly. JIT-traceable device primitives (`Histogram.observe`, `calibrate.{minmax, percentile, mse}`,
    `InputStats.observe`, `damped_cholesky`, `factor_hessian`, `gptq`, `grid_brackets`, `score_fisher_diagonal`)
    validate static Python arguments at trace time, record runtime data anomalies in device diagnostic flags
    (`nonfinite_count`, `bounds_mismatch`, `CholeskyStatus.nonfinite_input`, `GPTQDiagnostics.nonfinite_output_count`),
    and raise data-value `ValueError`s only when inputs are concrete (non-`jax.core.Tracer`).

### 2. Shared Core Consolidations (`numerics`, `spec`, `quantizer`, `paths`, `hygiene`)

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
      e8m0_rounding: Literal["floor", "ceil"] = "floor",
  ) -> tuple[Array, Array | None, Array | None, Array, Array]: ...
  ```

  - Returns `(scale, zero_point, global_scale, eps_clamped, scale_clamped)`, where `eps_clamped` and `scale_clamped` are
    elementwise `bool_` arrays matching `scale.shape`, and `zero_point` has dtype `encoding.format.native_dtype` (or
    `None` when symmetric or non-`IntFormat`). Handles single-level `float32`, `float8_e8m0fnu`
    (`_quantize_e8m0_scale_with_clamp(..., rounding=e8m0_rounding)`, rejecting `"ceil"` on non-E8M0 encodings and
    flagging `scale_clamped` when clamping to `[2^-127, 2^127]`), `float8_e4m3fn` (`_quantize_e4m3_scale`, flagging
    `scale_clamped` when clamping to `[2^-9, 448.0]`), asymmetric zero-inclusive `IntFormat` zero points, and two-level
    `nvfp4` / `make_nf4(two_level_scale=True)` (computing FP32 `global_scale` from `global_amax`—shaped broadcastable to
    `r_min`/`r_max`, typically scalar `()` or `(1,) * r_min.ndim`—or `max(|r_min|, |r_max|)`, OR-broadcasting any outer
    `global_scale` `eps`-clamping into `eps_clamped`, and quantizing inner `float8_e4m3fn` block scales). When the
    zero-inclusive range is exactly `[0, 0]`, `zero_fallback_scale` supplies the substitute scale (defaulting to `1.0`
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

- **Shared path utilities (`paths.escape_glob_path`, `paths.split_unescaped_dots`, and existing `paths.key_path_to_str`
  in [src/lignax/paths.py](../../src/lignax/paths.py)):**

  ```python
  def escape_glob_path(path: str) -> str: ...
  def split_unescaped_dots(text: str) -> tuple[str, ...]: ...
  def key_path_to_str(key_path: Sequence[Any]) -> str: ...
  ```

  - `escape_glob_path` splits `path` via `split_unescaped_dots` and applies Python's standard-library
    `glob.escape(segment)` (escaping literal `*`, `?`, `[`) within each segment before rejoining with `.`.
    Metacharacter-free canonical leaf paths remain unchanged and register in `Or._exact_paths` for $O(1)$ lookup
    ([src/lignax/plan.py](../../src/lignax/plan.py)), while escaped metacharacter paths match exact characters via
    `Or._fallback`. Shared between `lignax.allocate` and `meristax`'s weight-plan builder.
  - `meristax` reuses already-public `lignax.paths.key_path_to_str` directly (replacing internal
    `lignax.errors.format_key_path` with zero alias churn).

- **Public node-integrity, static-scale, float-dtype, and `v0.1.x` wire-stability contracts:**

  ```python
  def validate_node_integrity(node: Any, *, path: str = "") -> None: ...
  ```

  - `paths.validate_node_integrity` lives at Tier 8 ([src/lignax/paths.py](../../src/lignax/paths.py), which already
    imports all five `ATOMIC_NODE_TYPES`, preserving `_IMPORT_TIERS`'s prohibition against imports between Tier-7
    siblings `qarray.py` and `quantizer.py`) and is re-exported at top-level `lignax.validate_node_integrity`
    ([src/lignax/\_\_init\_\_.py](../../src/lignax/__init__.py)). It dispatches node integrity
    (`_check_integrity(path=path)`) across `QArray`, `StaticQuantizer`, `DynamicQuantizer`, `LearnedQuantizer`, and
    `FakeQuantized`—raising `TypeError` for any non-atomic object—so `meristax` never calls private
    `node._check_integrity()`.
  - `StaticQuantizer.validate_scale_structure(cls, encoding: Encoding, scale_shape: tuple[int, ...], zero_point: Array | None = None, global_scale: Array | None = None) -> None`
    in [src/lignax/quantizer.py](../../src/lignax/quantizer.py) exposes `_validate_static_scale_structure` as a public
    classmethod for `meristax.serialization`.
  - `meristax` reuses already-public `lignax.spec.normalize_float_dtype_name` directly (no top-level alias needed).
  - The [wire fixture](../../tests/data/v0_1_wire_reference.json) checks specific `QSpec`, `Encoding`, `RangeEstimator`
    and `PlanManifest` serializations and fingerprints. It gives no general guarantee that an older development checkout
    can read newer models.

- **Opt-in `QArray` inspection in `hygiene.quantizer_health` ([src/lignax/hygiene.py](../../src/lignax/hygiene.py)):**

  ```python
  def quantizer_health(
      model: Any,
      frozen: Any = None,
      *,
      partition_axes: tuple[str, ...] | None = None,
      include_qarray: bool = False,
  ) -> dict[str, Any]: ...
  ```

  - Require a tuple or `None` for `partition_axes` and an exact bool for `include_qarray`. By default, skip `QArray`
    leaves after integrity checks so a frozen base does not dominate QAT statistics. Outside transforms,
    `quantizer_health_host(model, frozen=None, *, include_qarray=False)` returns Python scalars for the same metrics and
    shares compiled reductions across equal layouts. It takes global arrays and no `partition_axes`. Use the JAX variant
    above for local shards under named collectives.
  - Each inspected leaf reports `scale_min`, `scale_max`, `nonfinite_scale_count`, `scale_at_eps_fraction` and
    `saturation_fraction`. Only learned quantizers contribute `raw_scale <= eps` to the global fraction. Standalone
    quantizers have no weight to test for saturation. See
    [the metric definitions](01-core-spine.md#33-semantic-roles-masks-clip_latent-and-jit-safe-telemetry).
  - For a `QArray`, count codes at either endpoint, using the first and last indices for codebooks. Inspect the lanes of
    built-in packed formats directly, excluding padding. Unpack custom packed formats for decoding. Sum counts and
    logical sizes across `partition_axes` before division. Preserve the byte ordering of `float8_e8m0fnu` scales to
    avoid flushing the minimum value. For two-level encodings, inspect `scale * global_scale`. Check
    `gptq(..., return_info=True)` diagnostics separately for nonfinite outputs. `quantize_plan` rejects these before
    returning a model.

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
        linear_bounds: tuple[Array | float, Array | float] | None = None,
        num_bins: int | None = None,
        exp_min: int = -20,
        exp_max: int = 15,
        mantissa_bits: int = 5,
        max_channels: int = 16384,
    ) -> Histogram: ...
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
      `min_val`/`max_val` with `initial=±inf`, and indexes bins with zero `searchsorted` (`"log_linear"` extracts
      IEEE-754 exponent/mantissa bits with fused parallel zero-bin reduction to eliminate post-ReLU GPU atomic
      contention; `"linear"` requires `linear_bounds=(lo, hi)` and flags runtime bound mismatches in `bounds_mismatch`;
      see [src/lignax/EGM.md](../../src/lignax/EGM.md#calibration-ptq-and-allocation-mechanics)).
    - Empty batches (`sample_count == 0`) act as exact monoid identities under `merge` and `merge_host`.

- **Encoding-Level Dynamic Scale Estimator (`calibrate.estimate_scales`):**

  ```python
  def estimate_scales(
      x: Array,
      encoding_or_spec: Encoding | QSpec,
      *,
      eps: float | None = None,
  ) -> CalibratedParams: ...
  ```

  - Computes dynamic scales directly from `encoding` (`estimate_absmax` when symmetric—automatically threading
    `AbsMax.e8m0_rounding` when a `QSpec` is supplied, defaulting to `"floor"` for raw `Encoding`—else zero-inclusive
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
      Use exact order statistics for arrays. For histograms, anchor the tails to observed extrema and interpolate
      uniformly within each bin. Interpolate offsets from the endpoint nearest zero, using zero for intervals that cross
      it. This preserves point masses and adjacent FP32 values without subtracting opposite extremes. Accumulate lower
      and upper tails independently so a small tail survives when the other side contains millions of samples. For
      symmetric ranges, bisect the ordered positive FP32 bit patterns and evaluate both signed tails at each threshold.
      This also handles a linear bin straddling zero without a threshold-by-bin array.
  - `calibrate.mse(source: Array | Histogram, encoding_or_spec: Encoding | QSpec, *, num_candidates: int = 100, min_shrink: float = 0.2, p_norm: float = 2.0, eps: float | None = None) -> CalibratedParams`
    - Require an integer `num_candidates >= 2`, `0.0 < min_shrink < 1.0` and finite `p_norm > 0.0`. Evaluate each
      candidate with the requested `QSpec.rounding` (`"nearest"` or `"floor"`). A bare `Encoding` uses nearest rounding.
      Reject stochastic rounding because `mse` has no PRNG key.
    - Evaluates deterministic static candidate grids in bounded batches inside `jax.lax.scan`, snapping trial scales
      through `numerics.scales_from_range` across `float32`, `float8_e8m0fnu` (direct 16-code E8M0 sweep via
      `scale_override`, exact under both `"floor"` and `"ceil"`), `float8_e4m3fn`, two-level `nvfp4`/`nf4` (fixed outer
      `global_scale` with independent per-block inner sweeps), and asymmetric 2-pass coordinate sweeps, evaluating
      `|x - fake_quant(x)|^p_norm` on the array or density-weighted bin midpoints (candidate grid schedules are detailed
      in [src/lignax/EGM.md](../../src/lignax/EGM.md#calibration-ptq-and-allocation-mechanics)).
  - **Defaults and fail-closed guards:** All three solvers resolve `eps` to `spec.eps` (when given a `QSpec` and
    `eps is None`) or `1e-7`, thread `AbsMax.e8m0_rounding` automatically from `QSpec` (`"floor"` for raw `Encoding`),
    and fail closed (`ValueError`) on concrete `sample_count == 0`, `nonfinite_count > 0`, `bounds_mismatch == True`, or
    `r_min > r_max`.
  - **`CalibratedParams` container and target bridges:** Device PyTree (`_lignax_frozen_stat_node = True`) holding
    dynamic children `(scale, optional zero_point, optional global_scale, r_min, r_max, diagnostics: RangeDiagnostics)`
    with optional `zero_point`/`global_scale` children gated strictly on static `Encoding` (matching `QArray` /
    `StaticQuantizer`), and `(encoding, eps)` in static `aux_data`. `RangeDiagnostics` is a device PyTree
    (`_lignax_frozen_stat_node = True`) storing `method: Literal["minmax", "percentile", "mse", "estimate"]` (static
    `aux_data`), `raw_min`, `raw_max`, `clipped_min`, `clipped_max`, `clipping_fraction`, `eps_clamped`,
    `scale_clamped`, `degenerate_fallback: bool_[*scale_shape]` (flags use of `zero_fallback_scale` for a zero-inclusive
    range of `[0, 0]`), and explicit split-64-bit `uint32[*scale_shape]` fields `sample_count_lo`, `sample_count_hi`,
    `nonfinite_count_lo`, `nonfinite_count_hi`, `underflow_count_lo`, `underflow_count_hi`, `overflow_count_lo`, and
    `overflow_count_hi`. The scalar `bounds_mismatch` records incompatible linear edges. Inspect `diagnostics.valid` per
    slice after JIT before consuming results. It checks finite extrema, nonempty counts, nonfinite observations and that
    edge flag. Bound individual count reductions and scatter updates to chunks of at most `2**30` observations, then add
    with carry. A single hot bin can overflow before the final reduction.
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
    STATS["InputStats (xxt, x_sum, act_abs_sum, 64-bit counts)"] --> FH["factor_hessian (single reversed-Cholesky, dead-col decouple, adaptive damp)"]
    FH --> |"HessianFactor (reused by q/k/v, gate/up, CLoQ)"| PRE["Optional Normative asymmetric_weight_target + Provisional magr"]
    PRE --> RESHARD["Transient GSPMD TP reshard: P(None, tp) -> P(tp, None)"]
    RESHARD --> GPTQ["Left-looking static-lax.scan gptq (Precision.HIGHEST, Layer 1 numerics)"]
    GPTQ --> GUARD["In-scan pre-encode finiteness count + QArray(packed=False, compute_dtype=W.dtype)"]
    GUARD --> REPORT["GPTQDiagnostics + PTQReport (manifest_fingerprint) + quantizer_health"]
```

- **`InputStats` running sums and exact counts:**

  - `@dataclass(frozen=True, eq=False)` PyTree (`_lignax_frozen_stat_node = True`) storing float32 running sums
    `xxt: float32[d_in, d_in]` (accumulated with `precision=jax.lax.Precision.HIGHEST` after casting
    `bfloat16`/`float16` inputs to `float32` so squared entries never overflow FP16 `65504`), `x_sum: float32[d_in]`,
    `act_abs_sum: float32[d_in]`, and scalar `()` split-64-bit `uint32` row-count fields `sample_count_lo`,
    `sample_count_hi`, `nonfinite_count_lo`, and `nonfinite_count_hi`.
  - `InputStats.observe(x: Array, *, valid_mask: Array | None = None) -> InputStats` flattens leading batch/token axes
    `(..., d_in) -> (N, d_in)` (Conv callers extract `im2col` patches into `(..., d_in)` before calling `observe`),
    validates `valid_mask.shape == x.shape[:-1]` when supplied, counts masked-in rows containing any non-finite entry
    into `nonfinite_count`, zeroes masked-out and non-finite rows before accumulation, and supports device
    `InputStats.merge(a, b)` and host NumPy `InputStats.merge_host(seq)`. Counts merge exactly within their 64-bit
    range. The FP32 arrays can vary with partitioning, merge order and GPU kernel selection. In two fresh H100
    compilations with JAX 0.12.1, identical 384 × 384 BF16 inputs produced different FP32 Hessians. With the same 1536 ×
    384 BF16 weights, dynamic NF4 G32 GPTQ changed 22 of 589,824 codes by one. Repeated calls to each executable agreed.
    Two further runs using the
    [controlled refit settings](../how-to/calibration-and-ptq.md#second-order-matrix-ptq-and-gptq-lignaxptq) reproduced
    the Hessian, factor, codes, scales and loss exactly on this stack. Normalized views `.hessian()` (`xxt / N`),
    `.mean()` (`x_sum / N`), and `.act_abs_mean()` (`act_abs_sum / N`) convert the split 64-bit count to FP32 before
    dividing. Zero valid rows or any masked-in nonfinite row raise `ValueError` on concrete input. Under JIT the
    denominator becomes NaN so `factor_hessian` reports `nonfinite_input=True` and `converged=False`.

- **Single Reversed-Cholesky (`damped_cholesky`, `factor_hessian`, `HessianFactor`):**

  - `CholeskyStatus` (`_lignax_frozen_stat_node = True`) holds scalar device fields `converged: bool_`,
    `effective_damping: float32`, `damp_retries: int32`, `dead_columns: int32`, and `nonfinite_input: bool_`.
  - `damped_cholesky(h: Array, *, percdamp: float = 0.01, adaptive_damping: bool = True, max_damp_retries: int = 6) -> tuple[Array, CholeskyStatus]`
    validates `percdamp > 0` (`ValueError`), short-circuits immediately to
    `(I, CholeskyStatus(converged=False, nonfinite_input=True, ...))` if `~jnp.all(jnp.isfinite(h))`, symmetrizes
    $H \leftarrow \frac{1}{2}(H + H^\top)$ in `float32`, identifies dead columns (`dead = diag(H) <= 0`), decouples them
    (`H[dead, :] = 0; H[:, dead] = 0; H[dead, dead] = 1.0`, never zeroing `W`), computes base damping
    $\lambda_0 = \max(10^{-30},\, \text{percdamp} \cdot \text{mean}(\text{diag}(H_{\text{active}})))$ (when all columns
    are dead, returns
    `(I, CholeskyStatus(converged=True, effective_damping=0.0, damp_retries=0, dead_columns=d_in, nonfinite_input=False))`),
    adds $\lambda$ exclusively to active (`~dead`) diagonal entries (keeping `dead` diagonals at `1.0`), and executes a
    bounded on-device `jax.lax.while_loop` (`retry < max_damp_retries`, escalating $\lambda \leftarrow 10\lambda$ while
    `~jnp.all(jnp.isfinite(L) & (jnp.diag(L) > 0))`, falling back to `L = I` with `converged=False` on exhaustion).
    Exposed directly for reuse by `meristax` Design `05` `CLoQ`.
  - `factor_hessian(h_or_stats: Array | InputStats, *, percdamp: float = 0.01, adaptive_damping: bool = True, max_damp_retries: int = 6, actorder: bool = False, perm: Array | None = None, keep_root: bool = False) -> HessianFactor`
    validates `not (actorder and perm is not None)`, records `dead_mask = isfinite(diag(H)) & (diag(H) <= 0)` in
    **original (unpermuted)** column order, sets `perm = jnp.argsort(-jnp.diag(H))` when `actorder=True` (explicit
    concrete-validated 1D bijection when `perm` is supplied; identity `jnp.arange(d_in)` otherwise, with inverse
    `inv_perm`). Let $H_p$ denote the symmetrized matrix in permutation order after decoupling dead columns as above. On
    convergence the solver obtains the upper-triangular inverse Cholesky factor $U$
    ($U^\top U = (H_p + \lambda I_{\text{active}})^{-1}$) in **one** reversed Cholesky plus one triangular solve ($P$
    reverses `[::-1, ::-1]`): $L_{\text{rev}} = \text{cholesky}(P(H_p + \lambda I_{\text{active}})P)$ and
    $U = P\,\text{solve\_triangular}(L_{\text{rev}}, I, \text{lower}=\text{True})\,P$, returning
    `HessianFactor(u_inv=U, perm=perm, inv_perm=inv_perm, dead_mask=dead_mask, status=status, is_permuted=is_permuted, root=root)`
    (`is_permuted: bool | None = None` stored in static `aux_data` so `@jax.jit` skips permutation gathers for
    `actorder=False, perm=None` or a concrete identity permutation) reusable across sibling `q/k/v` and `gate/up`
    projections regardless of per-weight `QSpec`. With `keep_root=True` retain the reversed triangular factor
    `root = U⁻¹` for CLoQ. Its product `root @ root.T` reconstructs the damped, permuted Hessian with dead columns
    decoupled. GPTQ alone uses the default `root=None` to avoid keeping an additional square FP32 matrix.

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
  ) -> QArray | tuple[QArray, GPTQDiagnostics]: ...


  def fold_weight_2d(
      weight: Array,
      encoding: Encoding,
      *,
      out_axis: int = 0,
  ) -> tuple[Array, tuple[int, ...], Encoding]: ...


  def unfold_qarray_nd(
      qarray: QArray,
      orig_shape: tuple[int, ...],
      orig_encoding: Encoding,
      *,
      out_axis: int = 0,
  ) -> QArray: ...


  def gptq_conv(
      weight: Array,
      hessian: Array | InputStats | HessianFactor,
      spec_or_encoding: QSpec | Encoding,
      *,
      out_axis: int = 0,
      **gptq_kwargs: Any,
  ) -> QArray | tuple[QArray, GPTQDiagnostics]: ...
  ```

  - **2D core and Conv contract:** `gptq` requires `weight.ndim == 2` `(d_out, d_in)` and `H.shape == (d_in, d_in)`.
    `gptq_conv` calls `fold_weight_2d` to move `out_axis` to the front and flatten the remaining axes in row-major
    order. Use the same order for each input patch. Equinox `OIHW` contracts channel, height, width. Flax `HWIO`
    contracts height, width, channel. A tensor or channel grid can reduce all contracting axes, the output axis alone,
    or all axes. A convolution block grid must divide the trailing input dimension exactly, with no other reduction and
    a non-trailing output axis. Reject `Block2D` on convolutions. Fold explicit scales and zero points consistently.
    `unfold_qarray_nd` checks the adapted encoding and logical shape, then restores N-D payloads with
    `QArray.from_parts`. Use `jax.vmap` over axis 0 for stacked `(L, out, in)` weights.
  - **Fail-closed flag, granularity, and preset guards:**
    - Rejects `rounding == "stochastic"` (`ValueError`). Validate explicit permutations on concrete inputs before
      tracing. Check the original host values before narrowing to int32. A traced array allows static shape and dtype
      checks only.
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
      whose prior errors have already been applied. Remove any padded groups. Preserve `(d_out, d_in // G)` for per-row
      scale and zero-point arrays and `(1, d_in // G)` for `reduce_axes=(-2,)`.
    - For a frozen grid with no explicit scale, `gptq` reuses `calibrate._estimate_params` from
      `calibrate.estimate_scales`. It substitutes zeros for nonfinite weights only during scale initialization. The scan
      sees the original values and records anomalies. The default `compute_dtype` is `weight.dtype`.
  - **Left-looking pull-based static-`lax.scan` algorithm:** Pads `d_in` to `D_pad = ceil(d_in / B) * B` with
    `B = min(block_size, d_in)` for frozen and dynamic grids, keeps permuted `W` read-only across an outer block
    `lax.scan` pulling prior-block errors in one constant-shape `Precision.HIGHEST` GEMM, and quantizes columns inside a
    nested `B`-step scan using Layer 1 primitives while counting pre-encode `nonfinite_output_count` *before*
    `Format.encode` can map `NaN -> 0` (scan carry/output layout and `dynamic_groups=True` scale slicing are documented
    in [src/lignax/EGM.md](../../src/lignax/EGM.md#calibration-ptq-and-allocation-mechanics)). `gptq` records runtime
    device anomalies in `GPTQDiagnostics` without raising Python exceptions on device values inside `gptq` (while
    `quantize_plan` fails closed on `nonfinite_input` or `nonfinite_output_count > 0`). When `return_info=True`, emits
    `GPTQDiagnostics` (`rtn_hessian_loss`, `hessian_loss_after`, `dead_columns`, `effective_damping`, `damp_retries`,
    `cholesky_converged`, `fell_back_to_rtn = ~cholesky_converged | (dead_columns == d_in)`, `nonfinite_input`,
    `nonfinite_output_count`), reporting damped Hessian losses. RTN uses a triangular solve against `U`. The fitted loss
    reuses the normalized scan errors `E`. Since `W - Q = E @ U` in permutation order and `U.T @ U = inv(H_damped)`, the
    trace loss is the sum of squared errors in `E`. Both paths avoid keeping the original Hessian.
  - **Multi-GPU GSPMD TP resharding:** Operates on global GSPMD arrays with replicated `H` / `HessianFactor`. Accumulate
    counts per output row and reduce once after the scan. Row-sharded `W` with frozen or row-local dynamic grids needs
    no collective inside the column loop. Sharing a dynamic grid across rows requires a cross-shard reduction per group.
    For eager `P(None, "tp")` or `P("fsdp", "tp")`, use `jax.device_put` on automatic and explicit meshes. Combine the
    two axes on the rows if divisible, otherwise retain only the original row partitions or replicate. Restore each
    output child on the original axes where divisible. With multiple row partitions, `jax.shard_map` distributes the
    columns of the transposed RTN residual across the row owners for the triangular solve. See the
    [placement contract](../../src/lignax/EGM.md#calibration-ptq-and-allocation-mechanics). In an outer `jax.jit`,
    supply row-sharded weights directly. The compiler chooses placement for the diagnostic solve in this case and can
    gather the right-hand sides.

- **Stateless Soft-Rounding Primitives (`grid_brackets`, `rectified_sigmoid`, `soft_round`, `soft_round_init`),
  `Normative` `asymmetric_weight_target`, and `Provisional` `magr`:**

  - `GridBrackets` (`_lignax_frozen_stat_node = True`) holds `(x_lo, x_hi, q_lo, q_hi, scale, zero_point, global_scale)`
    as array children and `encoding` in static `aux_data`.
  - `grid_brackets(x: Array, encoding_or_spec: Encoding | QSpec, *, scale: Array | None = None, zero_point: Array | None = None, global_scale: Array | None = None) -> GridBrackets`
    resolves missing `scale` via `calibrate.estimate_scales(x, encoding_or_spec)`, returns lower/upper neighbors
    `(x_lo, x_hi)` in dequantized `float32` space and `(q_lo, q_hi)` as `float32` unscaled values **in scaled grid
    space** (encodable uniformly via `fmt.encode`) across `IntFormat`, `FloatFormat`, `CodebookFormat` (`NF4`), and an
    optional `fmt.grid_brackets(v)` hook on custom formats (`TypeError` if absent), collapsing saturated low and high
    outliers to `x_lo == x_hi` so they never round inward (format-specific bracketing and double-where VJP guards are
    detailed in [src/lignax/EGM.md](../../src/lignax/EGM.md#calibration-ptq-and-allocation-mechanics)).
  - `rectified_sigmoid(v_param, *, gamma=-0.1, zeta=1.1)` computes the FP32 fraction $h(V)$ used by
    [AdaRound](https://proceedings.mlr.press/v119/nagel20a.html). Use the same fraction in penalty terms, hardening at
    0.5 and near-binary diagnostics. Meristax owns scheduling, optimizer state and rollback.
  - `soft_round(v_param: Array, brackets: GridBrackets, *, gamma: float = -0.1, zeta: float = 1.1) -> Array` returns
    `brackets.x_lo + h(v_param) * (brackets.x_hi - brackets.x_lo)` where
    $h(V) = \text{clip}(\sigma(V)(\zeta - \gamma) + \gamma, 0, 1)$ (Nagel et al., ICML 2020, Eq. 23), and
    `soft_round_init(x: Array, brackets: GridBrackets, *, gamma: float = -0.1, zeta: float = 1.1, eps: float = 1e-6) -> Array`
    inverts $h(V_0) \approx (x - x_{\text{lo}}) / (x_{\text{hi}} - x_{\text{lo}})$ with zero `0/0` `NaN`s in forward
    values or VJP gradients at `x_hi == x_lo`.
  - `asymmetric_weight_target(weight: Array, cross_cov: Array, h_tilde_factor: HessianFactor, *, alpha: float = 1.0) -> Array`
    (`Normative`): takes unpermuted `weight` `(d_out, d_in)`, cross-covariance `cross_cov`
    $G = \frac{1}{N} \tilde{X}^\top (X - \tilde{X})$ `(d_in, d_in)` computed externally from paired float upstream
    activations $X$ and quantized-upstream activations $\tilde{X}$, and `h_tilde_factor = factor_hessian(H_tilde)`
    ($\tilde{H} = \frac{1}{N} \tilde{X}^\top \tilde{X}$), covering both `QEP` ($\alpha \in (0, 1)$, Arai et al. 2025)
    and `GPTAQ` ($\alpha = 1.0$, Li et al. ICML 2025). Validates `0.0 <= alpha <= 1.0` and matching shapes, permutes
    `delta = (weight @ cross_cov.T)[:, perm]` into `h_tilde_factor`'s permuted basis, solves
    `delta_scaled = delta @ U.T @ U` (`Precision.HIGHEST`), unpermutes `shift = delta_scaled[:, inv_perm]`, zeroes
    original-order dead columns (`shift = jnp.where(h_tilde_factor.dead_mask, 0.0, shift)`), and returns
    `jnp.where(h_tilde_factor.status.converged, w_f32 + alpha * shift, w_f32)` in `float32` (no-op fallback when
    Cholesky did not converge, avoiding wrong-units `U = I` weight explosion, and preserving sub-`bfloat16` pre-shift
    precision prior to `magr` or `gptq`; callers quantizing a `bfloat16` weight pass `compute_dtype=orig_weight.dtype`
    to `gptq`).
  - `magr(weight: Array, hessian: Array | InputStats, *, alpha: float = 1e-4, num_iters: int = 200, ridge: float = 1e-4) -> Array`
    (`Provisional`, Zhang et al., NeurIPS 2024) operates on a single matrix with one independent problem per row.
    Minimize $\tfrac12 d H_{\mathrm{reg}} d^\top + \alpha \|w\|_\infty$ with $d=w-w_0$ and
    $H_{\mathrm{reg}}=(H+H^\top)/2+\mathrm{ridge}\,I$. Supply a positive semidefinite Gram. Use `Precision.HIGHEST` and
    FP32 displacements so small changes can accumulate before writing a low-precision weight. Match GPTQ's transient row
    sharding.
    - The author code normalizes activations by their leading singular value. Here the penalty is specified in the units
      of the supplied Gram. Rescale the Hessian, ridge and penalty together internally before estimating the spectral
      radius. A nonuniform deterministic seed avoids the constant nullspace of a centered Gram. Use the larger of the
      largest diagonal and the norm of the matrix times the direction after 15 power iterations. With that estimate $L$,
      take $\eta=0.95/L$ and a Moreau projection onto an $\ell_1$ ball of radius $\eta\alpha$ in the rescaled problem.
      Compute the threshold from cumulative gaps below the row maximum so a tied peak can move by fractions of a ULP.
    - `alpha=0` is an identity. A zero Gram and zero ridge with positive penalty have minimizer zero. Keep the input on
      nonfinite data or an unusable output. Reject individual proposals that increase the FP32 row objective. The fixed
      iteration count gives an approximate solution. Verify a known optimum, changes of units, nullspaces and a direct
      KKT residual in [the PTQ suite](../../tests/test_ptq.py). Apply before `gptq` or `quantize` and after any
      `asymmetric_weight_target` shift.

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
  ) -> tuple[Any, PTQReport]: ...
  ```

  - Reuses [src/lignax/plan.py](../../src/lignax/plan.py)'s match and double-quantization validation upfront (when given
    a `PlanManifest`, verifies manifest compatibility via `verify_plan_compatibility`—raising `PlanCompatibilityError`
    on manifest path/dtype/shape/fingerprint mismatches—synthesizes `QSpec(entry.encoding, fixed)` per matched entry,
    and defaults each leaf's `compute_dtype` to `entry.compute_dtype` unless overridden by `compute_dtype`). Manifest
    reconstruction uses nearest rounding. Pass the original `QuantPlan` to retain other rounding policies.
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
    - Each `LeafPTQReport` identifies the leaf by `path`, `shape` and `format`. Its `method` records the actual solver.
      With missing stats and RTN fallback, that is `"rtn"` with `fell_back_to_rtn=True`. A failed GPTQ factorization
      retains `"gptq"` and reports `cholesky_converged=False` and `fell_back_to_rtn=True`. Keep `dead_columns` and
      `damp_retries` even on failure. Unavailable or nonfinite `rtn_hessian_loss`, `hessian_loss_after` and
      `effective_damping` serialize as JSON `null`.
    - `PTQReport(method=method, leaves=ordered_reports, manifest_fingerprint=manifest_fp, regression_warnings=warnings)`
      records the requested method and paths where both losses are available and the fitted loss strictly exceeds RTN.
      The two FP32 computations can differ by a rounding unit even when both sets of codes agree. `manifest_fp` comes
      from `extract_manifest(q_model).fingerprint()` unless untouched `FakeQuantized` leaves remain, in which case it is
      `None`. The report defaults to `schema_version=1` and excludes `lignax_version` from its fingerprint.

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
    concrete negative or non-finite Fisher values). The Fisher scorer computes `(F * delta) * delta` to avoid premature
    underflow or overflow when squaring the residual. All three accept `QArray | FakeQuantized | Array` and reconstruct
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
    1. Compile a flat index per cost key. Use segmented prefix minima and adjacent hull pruning so scratch grows with
       candidate count even when group sizes vary. For fractional costs, accumulate integer numerators under one
       power-of-two denominator and round each prefix once. Compute the relaxation loss directly from the selected
       vertices, interpolating the split group's damage before `math.fsum`. Subtracting upgrades from a large initial
       total can erase a small remaining loss.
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
    1. Discard choices that exceed a budget on their own. For integral costs, reserve the exact minimum payable by every
       other group first. For each group subtract its minimum damage and its minimum cost on each budget axis. Divide
       each residual constraint by the larger of the remaining budget and the largest increment, using unit scale on a
       zero row.
    1. Divide the residual objective by its maximum for typical inputs. When adjacent losses differ by at most `1e-8`
       times that maximum, use a binary scale to bring the largest coefficient below `2**20`. Round remaining unresolved
       runs down to their smallest loss for a conservative dual. Restore the offset and scale when reporting the bound.
    1. Verify one assignment per group and check every original budget. Keep integral costs in exact integer arithmetic.
       On overshoot, retry within the remaining time with the offending normalized limit reduced by at least `2e-9` and
       by at least the overshoot in matching units. Use a one-unit minimum only for integral cost, and clamp the
       remaining budget at zero. Accept a retry only after it passes the unscaled checks. Otherwise try a greedy
       downgrade and verify again. If repair fails, return `status="infeasible"` with the reason. A tighter constraint
       can increase the optimum, so discard that retry's dual.
    1. With widely separated losses and time remaining, remove residuals larger than the feasible incumbent's total
       residual. They cannot contribute to a better assignment. Rescale and solve with the original constraints, and
       keep the best verified choice. Stop when no further candidates are excluded or the time limit is reached.
       `mip_rel_gap` controls solver termination. Report `optimal` only for a zero gap in original units. A finite
       incumbent can have a gap too large to represent, recorded as `null`.
  - Both allocators return `AllocationResult(choices: dict[str, str], report: AllocationReport)` where
    `AllocationReport` is a frozen JSON record. Its required fields are `status`, `stop_reason`, `elapsed_seconds`,
    `min_achievable_costs`, `max_achievable_costs`, `target_budgets` and `choice_histogram`. Schema version 1 records
    `binding_budgets` and `pruned_dominated_count`. Bisection also populates `eval_count` and `eval_history`. Status is
    one of `"optimal"`, `"feasible"`, `"feasible_time_limit"`, `"infeasible"` or `"tolerance_reached"`. On
    `status="infeasible"`, `lower_bound`, `upper_bound`, `optimality_gap`, `achieved_budgets`, and `exact_budget_slack`
    are `None` (JSON `null`); `choice_histogram` counts assigned member leaves per `choice_id`; and `.fingerprint()`
    excludes `elapsed_seconds`.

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
  ) -> AllocationResult: ...
  ```

  - Runs binary search over scalar budget $B \in [B_{\min}, B_{\max}]$ assuming monotonic threshold behavior for
    `eval_fn(result) -> bool` (returns `status="infeasible"` if `eval_fn` fails at `max_budget`, returns immediately if
    `eval_fn` passes at `min_budget`, passes `{cost_key: B, **(secondary_budgets or {})}` when `allocator="milp"`,
    deduplicates repeated discrete assignments, and stops when the bracket width is at most `abs(hi) * rel_tol`, the
    evaluation budget is exhausted or no representable budget is strictly between the endpoints. Use integer midpoints
    for integer endpoints and integral cost. The last condition prevents a cached assignment from stalling the search.
    Inspect `stop_reason` alongside `status="tolerance_reached"`).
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
  post-activation block `AdaRound`/`FIMA-Q` in `meristax` Design `05` (using a private `optax`/`auxinax`-free ~25-line
  scanned FP32 Adam + annealed-$\beta$ helper over one streamed block at a time).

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

### Alternative 5: Retaining both Hessian factors by default

- **Pros**. A downstream whitening solve can reuse the forward factor immediately.
- **Cons**. GPTQ only needs the inverse factor. The extra FP32 matrix costs 64 MiB at 4096 inputs and 784 MiB at 14336.
- **Decision**. Request `keep_root=True` only for consumers such as CLoQ that also whiten residuals.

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
- **Cons:** A second Cholesky factors an explicitly rounded inverse, which can lose positive definiteness. The condition
  number of the exact inverse equals that of the Hessian. Right-looking shrinking slices `W[:, i2:]` are illegal in
  static-shape `jax.lax.scan`, causing multi-minute HLO compilation when unrolled or $n_{\text{blocks}}\times$ HBM write
  amplification when masked.
- **Reason for Rejection:** Rejected in favor of mathematically equivalent single reversed-Cholesky
  ($U = P \, \text{solve\_triangular}(\text{cholesky}(P H_{\text{damped}} P), I) \, P$) plus left-looking read-only-`W`
  static-`lax.scan` blocks (`Precision.HIGHEST`), checked against an independent
  [NumPy inverse-Hessian oracle](../../tests/test_ptq.py).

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
  small models and optional `stats_groups`), reusable `HessianFactor`, and extracted closed-form `Normative`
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
- **Cons:** Directly collides with existing `lignax.minmax` (`MinMax()` singleton), expands the root namespace, and
  slows `import lignax` for pure-QAT, inference, and `auxinax` consumers.
- **Reason for Rejection:** Rejected in favor of PEP 562 lazy submodules (`lignax.calibrate`, `lignax.ptq`,
  `lignax.allocate`) with zero root import overhead and zero symbol collision.

______________________________________________________________________

## Risks & Mitigations

- **GPU atomic contention on post-ReLU exact-zero histogram bins:**
  - *Risk:* Post-ReLU activations place 50%–95% of entries at exact `0.0`, which would serialize GPU global atomic
    `scatter_add` updates if routed into the center bin.
  - *Mitigation:* In the log-linear layout, classify exact zeros by their FP32 magnitude bits. Reduce the count of valid
    zeros separately. Route zero, masked and nonfinite entries to an out-of-bounds index with `mode="drop"`. Write the
    count into `num_bins // 2` (default `1152`) after the scatter (verified on RTX 4080 at `0.28x` uniform-random
    latency, well below the `<= 1.5x` gate).
- **Non-PSD Hessians and peak `factor_hessian` HBM on wide MLP layers (`d_in >= 14336..28672`):**
  - *Risk:* Rank-deficient calibration batches or TF32 drift can trigger silent cuSOLVER `NaN`s, and holding `H`, `H_p`,
    `L_rev`, `I`, and `U` simultaneously consumes `~4.11 GB` at `d_in=14336` and `~16.4 GB` at `d_in=28672` per rank.
  - *Mitigation:* `damped_cholesky` works in `float32`, short-circuits non-finite inputs, decouples dead columns without
    zeroing weights, and escalates damping on-device before falling back to `L = I` (`converged=False`) with explicit
    `PTQReport` telemetry. `quantize_plan` enforces single-group lifetimes via `stats_groups` and
    `jax.block_until_ready`.
- **MCKP integrality gaps and HiGHS primal tolerance overshoots at 70B scale:**
  - *Risk:* A single dominant layer (such as `lm_head` or embeddings) can widen the continuous-LP-to-integer gap beyond
    `0.1%`, while normalizing `3e11` bits to `1.0` allows HiGHS `1e-7` tolerances to overshoot exact budgets by ~30,000
    bits.
  - *Mitigation:* `allocate_lp_hull` reports the exact instance-specific `optimality_gap` and retains
    Pareto-nondominated non-convex candidates for integer slack fill; `allocate_milp` rescales residual costs and losses
    separately, sets tight `1e-9` HiGHS tolerances where supported, verifies exact unscaled integer feasibility, and
    handles overshoot with a tightened retry and downgrade repair.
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
- **MagR step-size estimation.** Power iteration can underestimate the largest eigenvalue. Compare the candidate and
  initial row objectives in FP32 before accepting a proposed reduction. Treat the penalty and ridge as tuning parameters
  in the supplied covariance units. Measure downstream quantized error on held-out activations even if the proxy
  improves.

______________________________________________________________________

## Open Questions

The default activation clipping and MagR penalty are workload dependent. Record the calibration split, input Gram
convention and deployment metric for any proposed default change.

______________________________________________________________________

## Non-Functional Requirements

- **Performance, Memory, and XLA Compilation Bounds:**
  - *Import latency.* Base `import lignax` leaves `calibrate`, `ptq`, `allocate`, `compute` and `scipy` unloaded.
  - *Histogram footprint:* One `Tensor()` `"log_linear"` `Histogram` occupies `2,305 × 8 B = 18.44 KB` (split `uint32`
    pairs); `Channel` histograms enforce `max_channels=16,384` (`~303 MB` / `~289 MiB` ceiling per site), while
    `Block`/`Block2D` histograms are rejected upfront.
  - *PTQ workspace & compile cost:* Peak Hessian scratch is bounded to one active layer/group per rank: one FP32
    `(d_in, d_in)` matrix occupies `67.1 MB` at `d_in=4096` (`~134 MB` steady `H`+`U`, `~201 MB` 3-buffer temp peak
    during `factor_hessian`) and `822.1 MB` at `d_in=14336` (`~1.64 GB` steady `H`+`U`, `2.47 GB` / `2.30 GiB` 3-buffer
    `temp_size_in_bytes` during `factor_hessian` and `492.1 MB` / `0.458 GiB` `temp_size_in_bytes` on pre-factored
    `(4096, 14336)` `nf4`/`int4` `jax.jit(ptq.gptq)` \[`3.29 GB` / `3.06 GiB` when factoring raw `H` inline\] measured
    on RTX 4080), plus `1/TP` weight/error buffers under GSPMD, enforced across models by lazy `stats` providers,
    `stats_groups`, and per-leaf `jax.block_until_ready`. Static-shape `lax.scan` compiles once per input shape, dtype,
    grid, block size, placement and static solver settings.
  - *Distributed diagnostics.* On four H100s, the prefactored solve for a BF16 `(4096, 1024)` matrix with
    `block_size=64` preserved every payload value and both losses when moving counts outside the column loop and
    distributing the RTN solve by row. In optimized HLO, the per-column all-reduce and the diagnostic all-gather both
    disappeared. On JAX 0.11.2, compiler temporary memory fell from 37 to 17 MiB for per-output W4 and from 36.13 to
    17.13 MiB for dynamic NF4 G32. On 0.12.1 the respective changes were 36 to 18.26 MiB and 40 to 16 MiB. On four
    B200s, the same payload and loss checks passed on both versions. Both collectives again disappeared from their
    original sites. The row-local solves had the same final scratch estimates as on H100. For the larger NF4 case on
    B200 with 0.12.1, scratch fell from 40 to 16 MiB and mean solve time from 17.77 to 15.37 ms. Each time averages two
    medians from 24 synchronized calls after four warmups, reversing compilation order for the second run. These figures
    exclude factorization, conversion to native storage and external resharding. For a smaller `(1536, 384)` W4 matrix,
    one GPU was faster than four on both versions and both GPU families. Prefer one device for a small layer already
    resident there.
  - *Allocator latency & conditioning:* Target latency for `allocate_lp_hull` on 3,000 four-candidate groups is `< 5 ms`
    in pure Python on a reference desktop/server CPU, returning an exact continuous LP `lower_bound` and
    instance-specific `optimality_gap` (typically `< 0.1%` on homogeneous multi-hundred-group tables); `allocate_milp`
    conditions the objective and normalizes constraint rows before HiGHS with default `time_limit=60.0` s and
    `mip_rel_gap=1e-4`.
- **Untrusted Input Safety and Numerical Observability:**
  - All JSON deserializers (`SensitivityTable.from_json`/`from_dict`, `PTQReport.from_dict`,
    `AllocationReport.from_dict`) validate exact key sets, `schema_version == 1`, share Tier-3
    `spec._strict_json_dumps`/`_strict_json_loads` (`allow_nan=False` and `parse_constant` rejecting `NaN`/`Infinity`),
    and enforce finite non-negative damages and costs, uniqueness/disjointness, and `_MAX_MANIFEST_ENTRIES = 100,000`
    total entry limits.
  - All PTQ solvers emit `QArray`s through `QArray.from_parts(..., packed=False)` compliant with
    `packing.validate_codes_host`, count pre-encode `nonfinite_output_count` inside the scan *before* `Format.encode`
    can replace `NaN` with `0`, and expose post-conversion `QArray` scale/saturation health via
    `hygiene.quantizer_health(..., include_qarray=True)` (with `hygiene.quantized_codes` for code-distribution checks).
- **Consumer validation.** Verify manifest fingerprints and model round trips against the selected consumer versions.
  Exercise both source checkouts and clean wheel installs. Checkpoints with unsupported encodings or mismatched
  fingerprints fail closed.

______________________________________________________________________

## Additional Resources

- **Internal Specifications & Guides:**
  - [Design 01: Lignax Core Spine](./01-core-spine.md)
  - [Lignax Design Sitemap](./SITEMAP.md)
  - [Core Engineering Guide (`src/lignax/EGM.md`)](../../src/lignax/EGM.md)
  - [Repository Agent Guidelines (`AGENTS.md`)](../../AGENTS.md)
  - Companion consumer specs in sibling repositories: `meristax` (`docs/designs/03-core-qat-and-qlora.md`,
    `04-activation-quantization-and-onnx.md`, `05-calibration-and-ptq.md`) and `auxinax`
    (`docs/designs/01-quantization-routing-and-steps.md`, `02-qat-recipes-cautious-adamw-and-dynamic-projection.md`,
    `03-low-precision-storage-and-codecs.md`).
- **Literature & Reference Implementations:**
  - [A White Paper on Neural Network Quantization](https://arxiv.org/abs/2106.08295) and
    [Qwix PTQ](https://qwix.readthedocs.io/en/latest/ptq.html) give background on range choice and post-training
    conversion.
  - Frantar et al., [GPTQ](https://arxiv.org/abs/2210.17323) and
    [reference solver](https://github.com/IST-DASLab/gptq/blob/main/gptq.py).
  - Li et al., [GPTAQ](https://arxiv.org/abs/2504.02692) and
    [reference implementation](https://github.com/Intelligent-Computing-Lab-Panda/GPTAQ).
  - Arai and Ichikawa, [Quantization Error Propagation](https://arxiv.org/abs/2504.09629) and
    [reference implementation](https://github.com/FujitsuResearch/qep).
  - Zhang et al., [MagR](https://arxiv.org/abs/2406.00800), Algorithm 1 and the
    [authors' proximal solver](https://github.com/AozhongZhang/MagR/blob/main/MagR.py).
  - Nagel et al., [AdaRound](https://arxiv.org/abs/2004.10568) and [AIMET](https://github.com/quic/aimet). Lignax owns
    the grid interpolation. The reconstruction loop belongs to the model library.
  - Sinha and Zoltners,
    [The Multiple-Choice Knapsack Problem](https://ideas.repec.org/a/inm/oropre/v27y1979i3p503-515.html). Each target
    contributes one candidate to the allocation.
  - Yao et al., [HAWQ-V3](https://arxiv.org/abs/2011.10680) and [HAWQ](https://github.com/Zhen-Dong/HAWQ), and Pandey et
    al., [A Practical Mixed Precision Algorithm for Post-Training Quantization](https://arxiv.org/abs/2302.05397).
    Compare the budget definition and score model before comparing allocations.
  - Dettmers et al., [QLoRA](https://arxiv.org/abs/2305.14314) for NF4, and Deng et al.,
    [CLoQ](https://arxiv.org/abs/2501.18475) for calibration-aware adapter initialization.
  - Rouhani et al., [Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537) and the
    [OCP MX specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1.0-spec-final-pdf/). The
    [compute design](03-low-precision-compute.md) separates format requirements from execution policies.

______________________________________________________________________

## Future Improvements

- **Data-free convolution rounding.** [SQuant](https://arxiv.org/abs/2202.07471)
  ([implementation](https://github.com/clevercool/SQuant)) balances kernel and output-channel rounding errors. Revisit
  if RTN and MSE leave accuracy gaps on small filters without calibration examples. Verify residual sums after each
  adjustment on dense and depthwise filters. Measure filters per second and peak scratch space, keeping the inference
  graph unchanged.
- **Scale and integer refinement.** [JointQ](https://arxiv.org/abs/2611.20384)
  ([OneCompression](https://github.com/FujitsuResearch/OneCompression/blob/main/example/example_jointq.py)) offers
  limited evidence of gains over tuned GPTQ for W4 with groups of 128. On W2 and coarse-group W4, compare grouped GPTQ
  and MSE-initialized GPTQ with a damped fixed-code scale refit. Then vary one integer, refit its scale and periodically
  solve for coupled group scales. Check scalar optima and tiny exhaustive searches on the deployable grid. Reject
  increases in the same fitted objective beyond solver tolerance. Require held-out gains over refitting alone and report
  fit time and factorization memory.
- **Weight-only fitting without examples.** [HQQ](https://dropbox.github.io/hqq_blog/)
  ([optimizer](https://github.com/dropbox/hqq/blob/master/hqq/core/optimize.py)) can fit fractional offsets. Check
  alternating updates and reject offsets the integer zero point cannot represent.
  [SINQ](https://arxiv.org/abs/2509.22944) ([implementation](https://github.com/huawei-csl/SINQ)) adds a second axis
  scale. The block-plus-global layout cannot encode arbitrary row and column scales. Verify reconstruction after folding
  or measure the extra runtime operation. Require gains over grouped RTN and MSE at equal packed bytes including scales,
  with fit time and inference cost reported.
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

*Drafted with EGM*
