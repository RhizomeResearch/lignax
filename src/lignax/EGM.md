# `src/lignax/` Engineering Guide

This directory implements the pure-JAX Lignax quantization core spine
([Design 01](../../docs/designs/01-core-spine.md)), offline calibration, single-leaf PTQ solvers, and mixed-precision
allocation ([Design 02](../../docs/designs/02-calibration-and-ptq.md)), and low-precision compute primitives
([Design 03](../../docs/designs/03-low-precision-compute.md); see also [`compute/EGM.md`](./compute/EGM.md)). No module
under `src/lignax/` may import Equinox, Flax, Optax, ONNX, ONNX Runtime, or TensorRT; `scipy` is imported lazily
strictly inside `allocate.allocate_milp` (`lignax[milp]`), and `compute/` is bidirectionally import-disjoint from Design
02 (`calibrate`, `ptq`, `allocate`).

## Runtime Import DAG and Stability Tiers

Runtime imports (excluding `if TYPE_CHECKING:` blocks) must strictly follow this 15-tier acyclic order. Higher tiers may
only import strictly lower tiers, and siblings within the same tier must never import one another (enforced by an AST
test in `tests/test_export_ops.py`):

1. `errors.py` (Tier 0, Layer 1, `Normative`) — `LignaxError`, `PartitionedNodeError`, `PlanCompatibilityError`,
   `ComputeCompatibilityError` (`backend`, `gemm`, `reason`), and `format_key_path`. Zero internal imports.
1. `rounding.py` (Tier 1, Layer 1, `Normative`) — `round_to`, `_hard_clip`, decoupled STE primitives, `_grad_scale`,
   `GradientEstimator`, `ste_clipped`, `ste_identity`, and internal shape-cached 12-round Weyl-premixed pure-`uint32`
   Threefry-2x32-12 bit generator `_stochastic_bits_u32(key, shape, *, like=None)` (with `_explicit_iota_sharding`,
   `_uniform_f32_from_bits`, and `_round_stochastic_from_bits`).
1. `formats.py` (Tier 2, Layer 1 + Layer 4.2 extensions) — `Format` protocol, `IntFormat`, `FloatFormat` integer-ALU
   IEEE-754 oracle (single-draw `_stochastic_bits_u32` across subnormal/normal lanes), `CodebookFormat` (`nf4`, with
   `AxisType.Explicit`-safe `lvls.at[idx].get(out_sharding=...)` gather), lane/pad helpers, and bijective format
   registry.
1. `spec.py` (Tier 3, Layer 1, `Normative`) — negative-from-right granularities (`Tensor`, `Channel`, `Block`,
   `Block2D`), symbolic-dim-safe blocked-view shape math (concrete positive integers required on block axes),
   `ScaleLevel`, `Encoding` (microscaling schema slots `Block2D`, `float8_e8m0fnu`, `float8_e4m3fn`, and two-level
   `Encoding.scales` promoted to `Normative`), pure-Python `Encoding.layout`, `storage_bits`, range descriptors
   (including `AbsMax(e8m0_rounding: Literal["floor", "ceil"] = "floor")`, omitted from JSON when `"floor"` and rejected
   on non-E8M0), `QSpec`, exact-type `aux_data` validation, and shared strict JSON helpers
   (`_reject_nonfinite_json_constant`, `_strict_json_dumps`, `_strict_json_loads`). Executes zero JAX array operations.
1. `presets.py` and `numerics.py` (Tier 4, Layer 1) — built-in `QSpec` presets (including full-range `int8` activation
   presets `a8_dynamic_per_token`, `a8_static_per_tensor`, `a8_learned_per_tensor`, `mxfp8`/`mxfp4`/`nvfp4`/`nvfp4_2d`,
   and provisional `make_nf4`/`nf4`); pure float32 `representable_range`, shared `scales_from_range` (threading
   `e8m0_rounding`), dynamic `absmax`/`minmax`/MX/NVFP4 scale estimation with DAZ/FTZ-immune pure-`uint32` E8M0
   `"floor"`/`"ceil"` extraction, `fake_quant`, internal `_quantize_raw(..., native_float_rtn=False)` (emitting clamped
   `FloatFormat.encode` and decode-only `optimization_barrier` on narrow-float scale widening when
   `native_float_rtn=True`), public `quantize_raw`, and `dequantize`. Neither imports `export_ops` or Layer 2.
1. `export_ops.py` (Tier 5, Layer 4.1 `Provisional`, Import Slot 1.5) — flat unpacked `dequantize_linear`,
   `quantize_dequantize_linear`, custom JAX primitives `dequantize_linear_p` (`"lignax.dequantize_linear"`) and
   `quantize_dequantize_linear_p` (`"lignax.quantize_dequantize_linear"`) with MLIR lowering and `vmap` axis-shifting
   batching rules, thread-safe `ContextVar` `lowering_context(mode="default" | "plain_onnx" | "qdq")`, `MIN_ONNX_OPSET`,
   and ONNX-canonical shape helpers (`onnx_lowering_params(..., is_activation=..., scale_ndim=...)`).
1. `packing.py` (Tier 6, Layer 2, `Normative`) — LSB-first last-axis `uint8` sub-byte lane codecs (device `pack_values`
   / `unpack_values` and pure-NumPy host `pack_values_host` / `unpack_values_host` / `validate_codes_host`) and pure-JAX
   1-byte `ml_dtypes` `deserialise_filter_spec`.
1. `qarray.py` and `quantizer.py` (Tier 7, Layer 2, `Normative`) — `QArray` (error hint directing direct arithmetic to
   `lignax.resolve`, `.dequantize()`, or `lignax.compute.linear`/`dot_general`), `quantize`, `pack_tree`/`unpack_tree`,
   host-side `validate_sharding`; `DynamicQuantizer`, `StaticQuantizer` (including `from_range` threading
   `e8m0_rounding` into `numerics.scales_from_range` and public `validate_scale_structure`), `LearnedQuantizer`
   (including `from_range` with `centered_zero_point=True` and `n_group` override on `__call__`), `FakeQuantized`, and
   fail-closed `mode="qdq"` export guards.
1. `paths.py` (Tier 8, Layer 3, `Normative`) — Meristax-aligned escaped dot-path codec (`key_path_to_str`,
   `split_unescaped_dots`, `escape_glob_path`), segment-aware glob matching, `validate_node_integrity` across all five
   `ATOMIC_NODE_TYPES`, single-level recursive PyTree walker/rewriter, and 64-bit `blake2b` PRNG key derivation.
1. `plan.py`, `roles.py`, and `hygiene.py` (Tier 9, Layer 3, `Normative`) — `QuantPlan`, declarative predicates (with
   $O(1)$ exact-path `Or` indexing), `PlanManifest` JSON and canonical sha256 fingerprints, `explain`, `compile_plan`,
   `extract_manifest`, `verify_plan_compatibility`, `apply_plan`; `leaf_roles`/`roles`/`trainable_mask`/
   `decay_mask(..., decay_latent=True)`/`partition`/`combine` (with zero-upward-import `_lignax_frozen_stat_node`
   duck-typed isolation); partitioned-tree-aware `clip_latent`, `quantizer_health(..., include_qarray=False)` (with SPMD
   `partition_axes` collectives), `quantized_codes`, `grid_flip_fraction`, `quantization_snr`, `tree_nbytes`.
1. `lifecycle.py` (Tier 10, Layer 3, `Normative`) — `prepare`, scoped `resolve` (with `prefix=`), `convert` (converting
   both `FakeQuantized -> QArray` and standalone `LearnedQuantizer -> StaticQuantizer`), strict `strip`,
   `with_compute_dtype`, pure-Python `converted_template`, and locally memoized `prepared_template`.
1. `calibrate.py` and `compute/` (Tier 11, mutually disjoint siblings) —
   - `calibrate.py` (Design 02, `Normative`): dual-layout split-`uint32` 64-bit `Histogram` (`"log_linear"` and
     `"linear"`, `observe`, `merge`, pure-NumPy `merge_host`, `counts_u64`), `RangeDiagnostics`, `CalibratedParams`
     (`.to_static_quantizer`, `.to_learned_quantizer`, `.quantize`), `estimate_scales`, `minmax`, `percentile` (reading
     `AbsMax.e8m0_rounding` automatically from `QSpec`), and format-exact `mse` (direct 16-code E8M0 sweep with
     `scale_override` in both array and histogram finalizers).
   - `compute/` (Design 03, 7-sub-tier subpackage `0..6`, `Normative` core + `Provisional`
     `mxfp4`/`FourOverSixQuantizer`/ `MsEdenQuantizer` — see [`compute/EGM.md`](./compute/EGM.md)): hardware-agnostic
     3-GEMM `Policy`, `QuantizeContext`, `OperandQuantizer`, `capabilities()`, `explain_policy()`, `vmap`-coalescing
     `@jax.custom_jvp` + `_prim.py` engine (`dot_general`, `linear`, `einsum`), and 7 built-in presets. Never imports
     `calibrate`, `ptq`, `allocate`, or `scipy` (and vice versa).
1. `ptq.py` (Tier 12, Design 02, `Normative` + `Provisional` `magr`) — `InputStats`, `CholeskyStatus`,
   `damped_cholesky`, `HessianFactor`, single reversed-Cholesky `factor_hessian`, `GPTQDiagnostics`, 2D left-looking
   static-`lax.scan` `gptq` with transient GSPMD TP resharding, explicit N-D Conv adapters (`fold_weight_2d`,
   `unfold_qarray_nd`, `gptq_conv`), stateless soft-rounding primitives (`GridBrackets`, `grid_brackets`, `soft_round`,
   `soft_round_init`), `Normative` float32 `asymmetric_weight_target` (`QEP` / `GPTAQ`), `Provisional` single-leaf
   `magr`, and group-scheduled `quantize_plan` + `LeafPTQReport` / `PTQReport`.
1. `allocate.py` (Tier 13, Design 02, `Normative`) — `CandidateScore`, `GroupSensitivity`, `SensitivityTable`
   (`merge_groups`, `merge_samples`), additive scorers (`score_sse`, `score_hessian_trace`, `score_fisher_diagonal`),
   cost/budget helpers (`candidate_storage_bits`, `budget_from_avg_bits`, `budget_from_bytes`), `AllocationReport`,
   `AllocationResult` (`.to_quant_plan`), zero-SciPy Sinha-Zoltners `allocate_lp_hull`, normalized lazy-SciPy
   `allocate_milp`, and `bisect_budget`.
1. `__init__.py` (Tier 14) — top-level public exports (including `numerics`, `paths`, `spec`,
   `ComputeCompatibilityError`, and `validate_node_integrity`), `__version__`, and PEP 562 lazy `__getattr__` /
   `__dir__` exposing `lignax.calibrate`, `lignax.ptq`, `lignax.allocate`, and `lignax.compute` without loading optional
   subsystems or `scipy` on `import lignax` (and preserving `lignax.minmax` unchanged).

Stability tiers are orthogonal to import order: Layers 1–3 (including promoted microscaling schema slots `Block2D`,
`float8_e8m0fnu`, `float8_e4m3fn`, and two-level `Encoding.scales`), Design 02 APIs, and Design 03 core compute APIs
(`Policy`, `GemmSpec`, `HIGH_PRECISION`, `RHTConfig`, `QuantizeContext`, `OperandQuantizer`, `QSpecQuantizer`,
`ShardAxes`, `capabilities`, `explain_policy`, `dot_general`, `linear`, `einsum`, and presets
`fp8_tensorwise`/`fp8_rowwise`/`mxfp8`/`nvfp4`) are `Normative` (with `v0.1.x` `QSpec`/`Encoding`/`PlanManifest`
`to_dict()` JSON byte-identity pinned in `tests/data/v0_1_wire_reference.json`). `export_ops.py` (Layer 4.1), codebook /
odd-width extensions (`CodebookFormat`, `nf4`, `int2`/`uint2`), `ptq.magr`, and Design 03 research recipes
(`FourOverSixQuantizer`, `MsEdenQuantizer`, `compute.presets.{mxfp4, nvfp4_four_over_six, nvfp4_quartet_ii}`) are
`Provisional`.

## PyTree Node Invariants

Every Layer 2 atomic PyTree node (`QArray`, `FakeQuantized`, `DynamicQuantizer`, `StaticQuantizer`, `LearnedQuantizer`)
must preserve all six contracts:

- Declared as `@dataclass(frozen=True, eq=False)` to avoid `TracerBoolConversionError` inside `jit` and satisfy
  dataclass-based checkpointers.
- Registered via `jax.tree_util.register_pytree_with_keys` emitting `GetAttrKey(field_name)` for each dynamic child;
  optional children (`zero_point`, `raw_zero_point`, `global_scale`) are gated strictly on `Encoding`, never on runtime
  array values.
- Static `aux_data` contains exclusively `None`, exact `bool`, exact `int`, exact `str`, finite `float`, `tuple`,
  `frozenset`, `np.dtype`, frozen `@dataclass` instances, or top-level named functions—zero `Enum` subclasses, closures,
  lambdas, or non-finite floats.
- `__post_init__` and `tree_unflatten` perform zero shape, dtype, or `None`-leaf validation so `tree_map`, `vmap`,
  `eval_shape`, `eqx.partition`, and template construction operate on `ShapeDtypeStruct` and `None` placeholders.
- `QArray` and `FakeQuantized` never implement `__jax_array__`, provide a non-raising `__repr__`, and inherit
  `errors._NoDirectOpsMixin` to override `__array__` and arithmetic dunders with `TypeError`s directing callers to
  `lignax.resolve(model)` or `.dequantize()`.
- Numerical and lifecycle operations enforce Whole-Node Integrity (raising `PartitionedNodeError` if any expected
  dynamic child is `None`), whereas `roles`, `trainable_mask`, and `decay_mask` are exempt and preserve `None` children
  as `None`.

Design 02 statistical and solver PyTree containers (`Histogram`, `RangeDiagnostics`, `CalibratedParams`, `InputStats`,
`CholeskyStatus`, `HessianFactor`, `GPTQDiagnostics`, `GridBrackets`) follow the same
`@dataclass(frozen=True, eq=False)` `GetAttrKey` and strict `aux_data` contracts, remain **outside**
`paths.ATOMIC_NODE_TYPES` (so `paths.iter_tree_leaves` traverses their array children and `hygiene.tree_nbytes` accounts
for every buffer accurately), and set `_lignax_frozen_stat_node: ClassVar[bool] = True`. Tier 9 inspects
`getattr(type(node), "_lignax_frozen_stat_node", False)` with zero upward imports: `roles.leaf_roles` and
`roles._map_tree_with_roles` classify every non-`None` descendant leaf as `ROLE_QUANT_FROZEN` (`"quant.frozen"`), and
`plan._evaluate_plan_matches` / `plan.explain` skip any leaf with a frozen-stat ancestor as `"non_float"`.

## Export Lowering Invariants

- Never decorate `export_ops.dequantize_linear` or `export_ops.quantize_dequantize_linear` with `@jax.jit` at import
  time; JIT compilation caches jaxprs without keying on `ContextVar` state or monkey-patched module attributes.
- Layer 2 callers (`QArray.dequantize`, `StaticQuantizer.__call__`) must invoke `export_ops.dequantize_linear` and
  `export_ops.quantize_dequantize_linear` via module-attribute lookup (`export_ops.<fn>`) rather than by-value imports.
- Layer 1 `numerics.fake_quant` and Design 02 inner loops (`calibrate.mse`, `ptq.gptq`, `ptq.grid_brackets`) must never
  import or call `export_ops` or `QArray.dequantize`, keeping the integer-ALU FP8/FP4 oracle active and avoiding export
  `ContextVar` leakage.
- Under `lowering_context(mode="qdq")`, `QArray.dequantize` and `StaticQuantizer.__call__` fail closed (`ValueError`)
  instead of falling back to Layer 1 whenever the encoding is not ONNX Q/DQ-lowerable (`scale_dtype` outside
  `{"float32", "float8_e8m0fnu"}` \[with `MIN_ONNX_OPSET["float8_e8m0fnu"] == 24`\], multi-level scale, non-uniform
  codebook, odd integer width, `Block2D`, or narrow integer / `Block` on activations), and `DynamicQuantizer` and
  `LearnedQuantizer` always raise `ValueError`. `QArray.dequantize` also requires `values` to be a `jax.core.Tracer`
  (preventing traced constant folding of raw codes) and elides `stop_gradient` so downstream exporters bind the traced
  weight operand directly.

## Calibration, PTQ, and Allocation Mechanics

- **Concrete-vs-`jax.jit` validation and fail-closed JSON:** JIT-traceable primitives (`Histogram.observe`,
  `calibrate.{minmax, percentile, mse}`, `InputStats.observe`, `damped_cholesky`, `factor_hessian`, `gptq`,
  `grid_brackets`, `score_fisher_diagonal`) validate static Python arguments, `aux_data` (`validate_aux_data_object`),
  and container child shapes/non-`None` structure at solver entry points, record runtime data anomalies in device
  diagnostic fields (`nonfinite_count`, `bounds_mismatch`, `CholeskyStatus.nonfinite_input`,
  `GPTQDiagnostics.nonfinite_output_count`), and raise data-value `ValueError`s strictly when inputs are concrete
  (non-`jax.core.Tracer`). Host orchestrators (`quantize_plan`, `merge_host`) and JSON deserializers
  (`SensitivityTable`, `PTQReport`, `AllocationReport`) fail closed immediately, enforcing `allow_nan=False` on
  `json.dumps`, `parse_constant` rejecting `NaN`/`Infinity` on `json.loads`, exact key sets, and
  `_MAX_MANIFEST_ENTRIES = 100,000` caps.
- **Histogram binning and candidate grids (`calibrate.py`):**
  - `"log_linear"` extracts IEEE-754 sign, biased exponent, and top `mantissa_bits` via
    `bitcast_convert_type(x_f32, uint32)`. To eliminate GPU global atomic `scatter_add` contention on post-ReLU
    exact-`0.0` activations, `observe` counts `valid_finite & (x_f32 == 0.0)` via a parallel `jnp.sum` reduction, routes
    exact-zero, masked-out, and non-finite entries to out-of-bounds sentinel bin `B` under
    `.at[idx].add(1, mode="drop")`, and adds `zero_count` once into center bin `1152`.
  - Symmetric `percentile` over asymmetric `"linear"` histograms builds a folded `|x|` interval list (splitting any bin
    straddling `0.0`) and runs 32-step IEEE-754 ordered-`uint32` survival bisection (`_f32_to_ord_u32` /
    `_ord_u32_to_f32`, converging to 1 ULP across all finite `float32` values `[-3.4e38, +3.4e38]` even under extreme
    `bfloat16` spikes) anchored on `[hist.min_val, hist.max_val]`.
  - `mse` runs inside a constant-memory `jax.lax.scan` snapping every trial threshold through
    `numerics.scales_from_range` and normalizing per-slice errors and RMS by `raw_amax` (preventing `float32` power
    overflow above `1e19` and underflow below `1e-20` without altering `argmin`): `float8_e8m0fnu` evaluates a direct
    16-code exponent grid `clip(min(u8_floor + 1, 254) + arange(-15, 1), 0, 254)` via `scale_override` (exact under both
    `"floor"` and `"ceil"`); two-level `nvfp4`/`nf4` fixes outer `global_scale` from unclipped `raw_amax` while sweeping
    inner block scales; other symmetric encodings combine `M // 2` log-spaced thresholds (using
    `eff_shrink = min(min_shrink, 1e-3)` whenever `raw_amax > 10 * rms`) with `M - M // 2` `[90%, 100%]` CDF quantiles
    on `Histogram` or a fine linear bracket `[0.5 * t_coarse, 2.0 * t_coarse]` on `Array`; asymmetric encodings run 2
    coordinate-sweep passes of `max(1, M // 4)` candidates per bound.
- **Single reversed-Cholesky, left-looking GPTQ, and GSPMD TP resharding (`ptq.py`):**
  - `damped_cholesky` decouples dead columns (`diag <= 0 -> e_i e_i^T`), damps active diagonals only
    ($\lambda_0 = \text{percdamp} \cdot \text{mean}(\text{diag}_{\text{active}})$, escalating $10\times$ up to
    `max_damp_retries` in a `lax.while_loop`), and returns `L = I, converged = True` when all columns are dead.
  - `factor_hessian` avoids `IST-DASLab/gptq`'s condition-squaring double-Cholesky by computing a single lower Cholesky
    of the reversed permuted matrix $L_{\text{rev}} = \text{cholesky}(J H_{p,\text{damped}} J)$ and reversing one
    triangular solve $U = J \, \text{solve\_triangular}(L_{\text{rev}}, I, \text{lower}=\text{True}) \, J$ in
    `Precision.HIGHEST` ($U^\top U = H_{p,\text{damped}}^{-1}$), building `inv_perm` via scatter
    (`zeros.at[perm].set(arange)`) and recording static `HessianFactor.is_permuted` in `aux_data` (validated via
    `_validate_hessian_factor`, including concrete permutation-bijection and inverse checks) so `actorder=False` emits
    zero `sort` HLO ops and skips `(d_out, d_in)` permutation gathers in both `gptq` and `asymmetric_weight_target` even
    when `HessianFactor` is passed inside `@jax.jit`.
  - `gptq` pads `d_in` to `D_pad = ceil(d_in / B) * B`, runs an outer static-shape left-looking `lax.scan` reading
    permuted `W` without mutating a full-matrix carry (`W_blk = W[:, k*B:(k+1)*B] - Err @ U[:, k*B:(k+1)*B]`) and an
    inner `B`-step column scan counting `nonfinite_output_count` *before* `Format.encode` can turn `NaN` into `0`. For
    eager GSPMD weights sharded along axis `-1` (`P(None, "tp")` or `P("fsdp", "tp")`), `gptq` transiently reshards the
    active layer to row-sharded `P(row_axes, None)` for zero-collective inner scans, then constrains both axes of every
    output `QArray` child individually by divisibility (`axis 0` by `row_mesh_size`, `axis 1` by `tp_size`).
  - The compiled `gptq` kernel returns sub-byte codes and zero points in whole bytes (`_BYTE_DTYPES`), and `gptq`
    converts them to `native_dtype` afterwards. On CUDA, XLA cannot compile a `lax.scan` that stacks slices ending
    inside a byte (odd row counts at 4 bits), and before `jaxlib 0.12.1` it packs `int2` wrongly when it fuses the
    conversion with a reduction (`jax.jit(lambda v: (jnp.rint(v).astype("int2"), v.sum()))`).
  - `grid_brackets` returns `(q_lo, q_hi)` as `float32` unscaled values in scaled grid space: `IntFormat` collapses both
    negative (`v + zp <= qmin -> (qmin, qmin)`) and positive saturated outliers; `FloatFormat` uses floor/negated-floor;
    `CodebookFormat` reuses register binary search clamped at `(levels[0], levels[0])` and `(levels[-1], levels[-1])` so
    asymmetric `NF4` never rounds saturated outliers inward and never allocates `searchsorted` index buffers.
    `soft_round` and `soft_round_init` use JAX double-where guards on `x_hi == x_lo` so VJP gradients stay `NaN`-free.
  - `magr` (`Provisional`) transiently reshards eager GSPMD TP column-sharded weights (`P(None, "tp")` /
    `P("fsdp", "tp")`) to row-sharded work buffers for zero inner-loop collectives before restoring input sharding, and
    runs inside a `@jax.jit(..., static_argnames=("num_iters",))` `jax.lax.fori_loop` adding `ridge` via
    `.at[idx, idx].add(ridge)` (zero dense `jnp.eye` buffer), estimating $\lambda_{\max}(H_{\text{reg}})$ from a
    non-uniform deterministic unit seed floored by $\|H_{\text{reg}} v_{\text{top}}\|_2$ and
    $\max(\operatorname{diag}(H_{\text{reg}}))$ (preventing zero-row-sum $H \mathbf{1} = 0$ nullspace step-size
    blowups), and iterating in displacement coordinates $\Delta_t = W_t - W_0$ with telescoping water-filling Moreau
    $\ell_1$-ball projections ($W_k = \sum_{j < k}(j + 1)(u_j - u_{j+1})$, zero `searchsorted` and zero float32
    catastrophic cancellation on sub-ULP steps or tied `bfloat16` maxima).
- **Exact knapsack accounting and MILP conditioning (`allocate.py`):**
  - `SensitivityTable` packs flat NumPy candidate buffers (`_flat_costs`, `_flat_damage`, `_flat_choice_codes`) and
    precomputes exact Python-`int` (`_min_int_costs`, `_max_int_costs`) and `math.fsum` min/max achievable bounds plus
    integrality/safe-`int64` (`max(|cost|) <= 4e18`) flags at construction (using `_f64_at_least_int` in `bisect_budget`
    / `allocate_milp` so default bounds above $2^{53}$ never round down below exact integer minima or maxima), lazily
    caching vectorized Pareto/Graham-scan cumulative-edge tables (`_CompiledHullIndex`) per `cost_key`.
    `allocate_lp_hull` sweeps ascending Sinha-Zoltners marginal slopes via `np.searchsorted` for the exact continuous LP
    `lower_bound` (`< 5 ms` on 3,000 four-candidate groups) and fills remaining slack via incremental single-row
    `_fill_pareto_slack` across the full Pareto-nondominated set (retaining non-convex interior choices).
  - `allocate_milp` normalizes non-zero objective vectors by `c / max(|c|)` (no `1.0` floor, scaling `~1e-9` Fisher
    damages to `O(1)`) and constraint rows by `row_k / max(|budget_k|, max(|row_k|))` (scaling `~3e11` 70B bit budgets
    to `O(1)`), checks unscaled feasibility in exact Python `int` arithmetic against `math.floor(budget_k)` whenever all
    candidate costs are integral, and repairs any HiGHS primal-tolerance overshoot via one tightened Pass-2 re-solve
    (`margin_k = max(|budget_k| * 1e-9, 1.0)`, adopted only if relative overshoot decreases) followed by
    overshoot-normalized greedy feasible downgrade repair (`_greedy_downgrade_repair`).

## JAX and XLA Pitfalls

- `quantize_raw` and `grid_brackets` index `CodebookFormat` levels via unrolled register binary search (`jnp.where`),
  never `jnp.searchsorted`, avoiding multi-buffer full-tensor index temporaries on GPU. Under `AxisType.Explicit`
  meshes, `CodebookFormat` gathers decoded levels with `lvls.at[idx].get(out_sharding=...)` so explicit sharding
  propagates cleanly across the 1D table lookup.

- All stochastic rounding (`rounding.round_to`, `FloatFormat.quantize_elements`, `CodebookFormat._quantize_to_indices`)
  routes through Tier-1 `rounding._stochastic_bits_u32` (shape-cached 12-round Weyl-premixed Threefry-2x32-12) rather
  than `jax.random.bits`. `jax.random.bits`'s shared `iota_2x32_shape` triggers cross-layer XLA GPU CSE and
  `HorizontalInputFusion` ($12\times$ temporary HBM spikes across 16 equal-shaped layers), whereas per-leaf
  `_stochastic_bits_u32` keeps multi-layer SR HBM flat at $O(1)$ while preserving `AxisType.Explicit` `out_sharding` and
  `jax.vmap` safety.

- On wide `(d_in, d_in)` Hessians (`d_in >= 14336`, `822 MB` per `float32` matrix), avoid `jnp.diag(vec_1d)` (which
  materializes a full dense `(d_in, d_in)` buffer per call), skip identity-permutation gathers `H[perm, :][:, perm]` and
  `W[:, perm]` when `actorder=False and perm is None`, guard fallback `jnp.eye(d_in)` allocations behind `jax.lax.cond`
  rather than `jnp.where`, and slice `U[:, c0:c0+B]` via `jax.lax.dynamic_slice` inside `gptq`'s outer `lax.scan`
  instead of transposing `U` into `(n_blocks, D_pad, B)` beforehand.

- Under default `jax_enable_x64=False`, JAX truncates `uint64`/`int64` literals and reductions to 32-bit (`2^32 - 1`
  wraps at ~4.29B elements). Represent multi-billion-element device counters (`Histogram`, `RangeDiagnostics`,
  `InputStats`) as explicit split `(lo, hi)` `uint32` pairs with unsigned carry detection
  `lo = a_lo + b_lo; carry = (lo < a_lo).astype(jnp.uint32); hi = a_hi + b_hi + carry`, recombining to native
  `np.uint64` only on CPU (`counts_u64`, `merge_host`).

- Always pass `precision=jax.lax.Precision.HIGHEST` to `jnp.matmul` / `lax.dot_general` inside `InputStats.observe`,
  `gptq` block updates, `asymmetric_weight_target`, `magr`, and `score_hessian_trace`; default TF32 matmuls on
  Hopper/Ampere break PSD Gram symmetry and accumulate left-looking Cholesky error drift.

- `float8_e8m0fnu` code `0x00` ($2^{-127}$) converts to a float32 subnormal whose arithmetic ops flush to `0.0` on XLA
  CPU worker threads (`MXCSR DAZ=1, FTZ=1`) even under `--xla_cpu_enable_fast_math=false`. In `mode="default"`, decode
  `float8_e8m0fnu` scales through normal float32 exponent splits (`numerics._decode_e8m0_scale_parts`, wrapped in
  unit-tangent `_mul_primal_only` during `fake_quant`) and reduce single-level `float8_e8m0fnu` min/max in `uint8` code
  order per leaf plus IEEE-754 integer order across multi-leaf models (`hygiene.quantizer_health`, including
  `include_qarray=True`), without emitting `bitcast_convert_type` on `float32` or `float8_e4m3fn` scales (or on
  `float8_e8m0fnu` under `export_ops.lowering_context(mode="plain_onnx")`, which guards flushed-zero scales via
  `jnp.where` instead).

- `jax.tree_util.treedef_is_leaf(td)` checks `td.num_nodes == 1`, returning `True` for 0-child containers (`{}`, `[]`,
  `()`, and empty custom PyTree nodes). Check `treedef == jax.tree_util.tree_structure(0)` (and `node is None`) instead.

- `jnp.dtype(None)` resolves to `float64`, `jnp.issubdtype(jnp.dtype("float8_e8m0fnu"), jnp.floating)` is `True`, and
  calling `jnp.dtype(x.dtype)` / `np.dtype(x.dtype)` on typed JAX PRNG keys (`jax.dtypes.prng_key`, e.g. `key<fry>`)
  raises `TypeError`. Reuse `rounding._is_real_float_dtype` / `_check_real_floating` (and `paths._is_real_float_leaf` in
  Layer 3) to reject `None` and `float8_e8m0fnu` on real-float paths without calling `jnp.dtype(x.dtype)` /
  `np.dtype(x.dtype)` on arbitrary leaves.
