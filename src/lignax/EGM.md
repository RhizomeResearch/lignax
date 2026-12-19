# `src/lignax/` Engineering Guide

This directory implements the pure-JAX Lignax quantization core spine
([Design 01](../../docs/designs/01-core-spine.md)), offline calibration, single-leaf PTQ solvers, and mixed-precision
allocation ([Design 02](../../docs/designs/02-calibration-and-ptq.md)), and low-precision compute primitives
([Design 03](../../docs/designs/03-low-precision-compute.md); see also [`compute/EGM.md`](compute/EGM.md)). No module
under `src/lignax/` may import Equinox, Flax, Optax, ONNX, ONNX Runtime, or TensorRT; `scipy` is imported lazily
strictly inside `allocate.allocate_milp` (`lignax[milp]`), and `compute/` is bidirectionally import-disjoint from Design
02 (`calibrate`, `ptq`, `allocate`).

The [consumer skill](.agents/skills/lignax/SKILL.md) ships inside this package. Keep its lifecycle and storage advice
aligned with the [public guides](../../docs/index.md).

## Runtime Import DAG and Stability Tiers

Runtime imports (excluding `if TYPE_CHECKING:` blocks) must strictly follow this 15-tier acyclic order. Higher tiers may
only import strictly lower tiers, and siblings within the same tier must never import one another (enforced by an AST
test in `tests/test_export_ops.py`):

1. `errors.py` (Tier 0, Layer 1, `Normative`) — `LignaxError`, `PartitionedNodeError`, `PlanCompatibilityError`,
   `ComputeCompatibilityError` (`backend`, `gemm`, `reason`), and `format_key_path`. Zero internal imports.
1. `rounding.py` (Tier 1, Layer 1, `Normative`) — `round_to`, `_hard_clip`, `inward_clip`, decoupled STE primitives,
   `_grad_scale`, `GradientEstimator`, `ste_clipped`, `ste_identity`, and internal shape-cached 12-round Weyl-premixed
   pure-`uint32` Threefry-2x32-12 bit generator `_stochastic_bits_u32(key, shape, *, like=None)` (with
   `_explicit_iota_sharding`, `_uniform_f32_from_bits`, and `_round_stochastic_from_bits`).
1. `formats.py` (Tier 2, Layer 1 + Layer 4.2 extensions) — `Format` protocol, `IntFormat`, `FloatFormat` integer-ALU
   IEEE-754 oracle (single-draw `_stochastic_bits_u32` across subnormal/normal lanes), `CodebookFormat` (`nf4`, with
   `AxisType.Explicit`-safe `lvls.at[idx].get(out_sharding=...)` gather), lane/pad helpers, and bijective format
   registry.
1. `spec.py` (Tier 3, Layer 1, `Normative`) — negative-from-right granularities (`Tensor`, `Channel`, `Block`,
   `Block2D`), symbolic-dim-safe blocked-view shape math (concrete positive integers required on block axes),
   `ScaleLevel`, `Encoding` (microscaling schema slots `Block2D`, `float8_e8m0fnu`, `float8_e4m3fn`, and two-level
   `Encoding.scales` promoted to `Normative`), pure-Python `Encoding.layout` (including `row_ndim`), `storage_bits`,
   range descriptors (including `AbsMax(e8m0_rounding: Literal["floor", "ceil"] = "floor")`, omitted from JSON when
   `"floor"` and rejected on non-E8M0), `QSpec`, exact-type `aux_data` validation, and shared strict JSON helpers
   (`_reject_nonfinite_json_constant`, `_strict_json_dumps`, `_strict_json_loads`). Executes zero JAX array operations.
1. `presets.py` and `numerics.py` (Tier 4, Layer 1) — built-in `QSpec` presets (including full-range `int8` activation
   presets `a8_dynamic_per_token`, `a8_static_per_tensor`, `a8_learned_per_tensor`, `mxfp8`/`mxfp4`/`nvfp4`/`nvfp4_2d`,
   and provisional `make_nf4`/`nf4`); pure float32 `representable_range`, shared `scales_from_range` (threading
   `e8m0_rounding`), dynamic `absmax`/`minmax`/MX/NVFP4 scale estimation with binary32 peak-bit E8M0 `"floor"`/`"ceil"`
   extraction, `fake_quant`, internal `_quantize_raw(..., native_float_rtn=False)` (emitting clamped
   `FloatFormat.encode` and decode-only `optimization_barrier` on narrow-float scale widening when
   `native_float_rtn=True`), public `quantize_raw`, and `dequantize`. For built-in integer storage, round before adding
   the zero point and let `IntFormat.encode` clamp once, map NaNs to zero and cast. Preserve format-specific rounding in
   custom implementations. Neither module imports `export_ops` or Layer 2.
1. `export_ops.py` (Tier 5, Layer 4.1 `Provisional`, Import Slot 1.5) — flat unpacked `dequantize_linear`,
   `quantize_dequantize_linear`, custom JAX primitives `dequantize_linear_p` (`"lignax.dequantize_linear"`) and
   `quantize_dequantize_linear_p` (`"lignax.quantize_dequantize_linear"`) with MLIR lowering and `vmap` axis-shifting
   batching rules, thread-safe `ContextVar` `lowering_context(mode="default" | "plain_onnx" | "qdq")`, `MIN_ONNX_OPSET`,
   and ONNX-canonical shape helpers (`onnx_lowering_params(..., is_activation=..., scale_ndim=...)`).
1. `packing.py` (Tier 6, Layer 2, `Normative`) — LSB-first last-axis `uint8` sub-byte lane codecs (device `pack_values`
   / `unpack_values` and pure-NumPy host `pack_values_host` / `unpack_values_host` / `validate_codes_host` /
   `validate_packed_values_host`) and pure-JAX 1-byte `ml_dtypes` `deserialise_filter_spec`.
1. `qarray.py` and `quantizer.py` (Tier 7, Layer 2, `Normative`) — `QArray` (error hint directing direct arithmetic to
   `lignax.resolve`, `.dequantize()`, or `lignax.compute.linear`/`dot_general`), `quantize`, `pack_tree`/`unpack_tree`,
   `gather`, host-side `validate_sharding`; `DynamicQuantizer`, `StaticQuantizer` (including `from_range` threading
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
   `partition_axes` collectives), host-side `quantizer_health_host`, `quantized_codes`, `grid_flip_fraction`,
   `quantization_snr`, `tree_nbytes` (default unpacked projection, `packed=True` packed projection, `packed=None` as
   stored).
1. `lifecycle.py` (Tier 10, Layer 3, `Normative`) — `prepare`, scoped `resolve` (with `prefix=`), `convert` (converting
   both `FakeQuantized -> QArray` and deterministic standalone `LearnedQuantizer -> StaticQuantizer`), strict `strip`,
   `with_compute_dtype`, pure-Python `converted_template`, and locally memoized `prepared_template`.
1. `calibrate.py` and `compute/` (Tier 11, mutually disjoint siblings) —
   - `calibrate.py` (Design 02, `Normative`): dual-layout split-`uint32` 64-bit `Histogram` (`"log_linear"` and
     `"linear"`, `observe`, `merge`, pure-NumPy `merge_host`, `counts_u64`), `RangeDiagnostics`, `CalibratedParams`
     (`.to_static_quantizer`, `.to_learned_quantizer`, `.quantize`), `estimate_scales`, `minmax`, `percentile` (reading
     `AbsMax.e8m0_rounding` automatically from `QSpec`), and format-exact `mse` (direct 16-code E8M0 sweep with
     `scale_override` in both array and histogram finalizers).
   - `compute/` (Design 03, 7-sub-tier subpackage `0..6`, `Normative` core + `Provisional`
     `mxfp4`/`FourOverSixQuantizer`/`MsEdenQuantizer` — see [`compute/EGM.md`](compute/EGM.md)): hardware-agnostic
     3-GEMM `Policy`, `QuantizeContext`, `OperandQuantizer`, `capabilities()`, `explain_policy()`, `vmap`-coalescing
     `@jax.custom_jvp` + `_prim.py` engine (`dot_general`, `linear`, `einsum`), and 8 built-in presets. `mxfp8` uses
     E4M3 in all three products. `mxfp8_hybrid` keeps E5M2 for incoming gradients. `Policy.backward_from_forward=True`
     persists the use of decoded forward operands for Quartet II in a version 2 descriptor. Version 1 descriptors retain
     independent casts. Never imports `calibrate`, `ptq`, `allocate` or `scipy` (and vice versa).
1. `ptq.py` (Tier 12, Design 02, `Normative` + `Provisional` `magr`) — `InputStats`, `CholeskyStatus`,
   `damped_cholesky`, `HessianFactor`, single reversed-Cholesky `factor_hessian`, `GPTQDiagnostics`, 2D left-looking
   static-`lax.scan` `gptq` with transient GSPMD TP resharding, explicit N-D Conv adapters (`fold_weight_2d`,
   `unfold_qarray_nd`, `gptq_conv`), stateless soft-rounding primitives (`GridBrackets`, `grid_brackets`,
   `rectified_sigmoid`, `soft_round`, `soft_round_init`), `Normative` float32 `asymmetric_weight_target` (`QEP` /
   `GPTAQ`), `Provisional` single-leaf `magr`, and group-scheduled `quantize_plan` + `LeafPTQReport` / `PTQReport`.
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
`fp8_tensorwise`/`fp8_rowwise`/`mxfp8`/`mxfp8_hybrid`/`nvfp4`) are `Normative` (with `v0.1.x`
`QSpec`/`Encoding`/`PlanManifest` `to_dict()` JSON byte-identity pinned in `tests/data/v0_1_wire_reference.json`).
`export_ops.py` (Layer 4.1), codebooks (`CodebookFormat`, `nf4`) and 3-, 5-, 6- and 7-bit integers, `ptq.magr`, and
Design 03 research recipes (`FourOverSixQuantizer`, `MsEdenQuantizer`,
`compute.presets.{mxfp4, nvfp4_four_over_six, nvfp4_quartet_ii}`) are `Provisional`.

## PyTree Node Invariants

Every Layer 2 atomic PyTree node (`QArray`, `FakeQuantized`, `DynamicQuantizer`, `StaticQuantizer`, `LearnedQuantizer`)
must preserve these invariants.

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

## Storage, quantizer state and diagnostics

- See
  [the layout contract](../../docs/designs/01-core-spine.md#22-qarray-checkpoint-packing-and-1-byte-ml_dtypes-deserialization).
  `Encoding.layout` owns shapes and byte counts. `storage_bits` projects packed storage by default. `tree_nbytes`
  projects unpacked storage by default and counts the resident buffers with `packed=None`. Only nonscalar 1–4-bit values
  can pack. Preserve static `pad_last` in lanes per row and `unpacked_tail_shape` on packed multi-axis rows. Keep native
  parameter shapes and omit the default `row_ndim=1` from JSON. Validate checkpoint metadata with `QArray.from_parts`
  and packed byte contents separately with `validate_packed_values_host`. Keep packing, unpacking,
  `LearnedQuantizer.init` and `numerics.quantize_raw` fused in eager conversion. Carry Python layout metadata outside
  compiled outputs.
- `row_ndim>1` needs tensor or channel scales reducing the whole tail. `validate_sharding` rejects any split of that
  flattened row, including a constraint on its parameter axes when given per-child specs. For packed ordinary rows, keep
  padded bytes local to a single shard along the last axis. Check that shards on a blocked last axis contain whole
  groups using `NamedSharding` or `mesh=`.
- `gather(table, token_ids, *, mode="fill", out_sharding=None)` accepts nonempty rank-two `QArray` tables with
  `row_ndim=1`. Gather selected rows and corresponding **original** parameter groups before decoding, even when token
  IDs repeat or reorder rows. Convert NumPy payloads restored on the host to JAX arrays before indexing with traced IDs.
  Stop all table gradients. Protect wide host IDs before narrowing. Route sub-byte token IDs through
  `formats._widen_codes` before the checked bounds reduction. Fill negative and out-of-vocabulary IDs with NaNs and
  additionally signal `checkify` errors in checked mode. Preserve token axes, propagate nonconflicting feature sharding
  and reject export lowering. Reject FP4 compute because invalid rows require NaNs.
- Keep sub-byte integer reads behind `formats._widen_codes`. CUDA fusion can drop alternate signed INT4 values from a
  reduction. Read unsigned lanes and sign-extend after widening, including when packing, saving operands and reading
  affine zero points during calibration and PTQ. Reuse `numerics._encode_zero_point` for external offsets in conversion,
  GPTQ and soft rounding. Separate native two-bit reads from reductions with a barrier **after** widening on both JAX
  0.11.2 and 0.12.1. Before 0.12.1 also separate `IntFormat.encode` writes. For packed INT2, decode the byte lanes
  directly using `packing._unpack_for_decode` in ordinary inference and gather. Public unpacking and ONNX lowering
  retain native types. Test the chained products, cast and sum, and scaled finiteness check in
  `tests/test_formats_conformance.py` and preserve bitcast-free plain ONNX lowering.
- `LearnedQuantizer` freezes `base_scale`. Only `raw_scale` and the optional normalized `raw_zero_point` are trainable
  grid parameters. Keep both grid endpoints inside `ste_clipped` even with `grad_scale="lsq"`. Test input and scale
  derivatives at equality in `tests/test_numerics_and_ste.py`. Apply `inward_clip` before gradient scaling and pass the
  zero-point tangent through rounding. This bound depends on the incoming cotangent and supports reverse mode only.
  Preserve `n_group` on symbolic LSQ calls and test explicit batch counts for shared quantizers under `vmap`. Keep
  direct `scale()` and `zero_point()` usable for inspection. Reuse `FakeQuantized._freeze_params` for conversion and
  deterministic code inspection. The [QAT guide](../../docs/concepts/plans-and-qat.md) exercises the split tree.
- `clip_latent` checks static endpoints in both weight and grid coordinates. Preserve narrow rounding across XLA
  widening and move only out-of-range endpoints inward. Learned bounds have an outer margin. Stop derivatives through
  `nextafter` itself. Verify idempotence and input gradients under JIT.
- Share measurements and size-weighted aggregation between `quantizer_health` and `quantizer_health_host`. Preserve
  infinities as extrema. Any NaN invalidates both extrema, even across shards. The host variant compiles batches of up
  to 16 matching layouts and transfers report columns only. Keep the weights separate. See
  [health and SQNR](../../docs/designs/01-core-spine.md#33-semantic-roles-masks-clip_latent-and-jit-safe-telemetry).
  Check large opposite-sign and tiny finite values against a NumPy FP64 reference. Squaring unscaled FP32 inputs or
  subtracting them before rescaling can lose a finite error ratio.

## Export Lowering Invariants

- Never decorate `export_ops.dequantize_linear` or `export_ops.quantize_dequantize_linear` with `@jax.jit` at import
  time; JIT compilation caches jaxprs without keying on `ContextVar` state or monkey-patched module attributes.
- Layer 2 callers (`QArray.dequantize`, `StaticQuantizer.__call__`) must invoke `export_ops.dequantize_linear` and
  `export_ops.quantize_dequantize_linear` via module-attribute lookup (`export_ops.<fn>`) rather than by-value imports.
- Layer 1 `numerics.fake_quant` and Design 02 inner loops (`calibrate.mse`, `ptq.gptq`, `ptq.grid_brackets`) must never
  import or call `export_ops` or `QArray.dequantize`, keeping the integer-ALU FP8/FP4 oracle active and avoiding export
  `ContextVar` leakage.
- In `qdq` mode, eligible `QArray` weights and `StaticQuantizer` activations bind inference primitives. Check
  `onnx_lowering_params` first. Require nearest rounding, a single FP32 or E8M0 scale (opset 24 for E8M0), a 2-, 4-, 8-
  or 16-bit integer or built-in float format, and `Tensor()` or `Channel` keeping one parameter axis. Only weights may
  use narrow integers or `Block` without extra reductions. Check actual shapes with `_prepare_onnx_lowering`. Dynamic
  and learned activations and ineligible grids raise `ValueError`. Nonempty weights require traced, unpacked `values` at
  the primitive boundary. Elide `stop_gradient` there so the converter can preserve the weight dequantizer.
- Under `lowering_context(mode="plain_onnx")`, `DynamicQuantizer` and noncanonical static grids call
  `export_ops._plain_fake_quant`. Share unencoded `numerics._absmax_grid` and `numerics._minmax_grid` with training.
  Trace sub-byte affine zero points in floating point. For nearest FP4/FP8 use powers of two and ties-to-even
  arithmetic. Keep the FP8 rounded reciprocal even when direct ONNX Q/DQ division picks an adjacent code. Preserve the
  two-factor E8M0 minimum (`0x00`) and invalid scale (`0xFF`) without an ONNX `BitCast`.
- Trace a fresh function inside the context, including deferred bodies. Test all floating midpoints, MX floor and
  ceiling transitions, extreme scales and invalid blocks in [the export suite](../../tests/test_export_ops.py). The
  [export guide](../../docs/how-to/storage-and-export.md#choose-how-to-trace-the-model) explains weight preparation.
  Meristax validates deployment profiles, chooses constant storage and verifies actual runtime execution.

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
  - `_log_bin` extracts IEEE-754 sign, biased exponent and high mantissa bits. Check the magnitude bits to distinguish
    both signs of zero from subnormals. To avoid atomic contention on sparse activations, count valid zeros separately.
    Scatter only valid nonzeros by directing other values to bin `num_bins` with `mode="drop"`. Write the two zero-count
    words at `num_bins // 2` (default `1152`).
  - Chunk count reductions and per-bin scatter updates at `2**30` observations or fewer before combining the two
    `uint32` words. Preserve the bounds mismatch bit through calibration. Check `diagnostics.valid` after JIT before
    consuming estimated ranges.
  - `_hist_quantiles` accumulates prefix and suffix counts independently. Subtracting a prefix from a large FP32 total
    loses rare tails. For signed ranges, search the corresponding tail and interpolate in the bin. For a symmetric
    range, bisect the ordered bits of nonnegative FP32 thresholds. Evaluate each signed tail by indexing its bin and
    adding the partial mass. Anchor tail bins to the observed extrema. For signed bins and raw order statistics,
    `_interpolate_quantile` interpolates relative to the point in the interval nearest zero to avoid overflow and
    one-ULP shifts of point masses.
  - `mse` evaluates the deterministic rounding requested by the spec. Normalize errors and RMS by a common scale capped
    at `2**126` before taking powers. `_scan_best_candidates` tests up to five candidates per iteration for up to 4,096
    scale elements and one for larger grids. Preserve the first optimum, including ties with the full range. E8M0 uses a
    separate 16-code sweep from `max(0, top - 15)` to `top = min(u8_floor + 1, 254)`. Keep the initial scale when the
    slice is zero. For two-level `nvfp4` or `nf4`, fix the outer `global_scale` from the unclipped maximum while
    sweeping inner block scales.
  - For other symmetric scales, use half the candidates for logarithmic thresholds. Reduce `min_shrink` to at most
    `1e-3` when `raw_amax > 10 * rms`. On histograms, bound the first threshold below by the median magnitude, then try
    the 90th through 100th percentiles. On arrays, refine linearly from half to twice the best coarse threshold, capped
    at the peak or `eps`, whichever is larger. Affine grids use two coordinate sweeps with `max(1, num_candidates // 4)`
    trials per bound.
- **Single reversed-Cholesky, left-looking GPTQ, and GSPMD TP resharding (`ptq.py`):**
  - `_symmetrize` halves the summands before adding them to avoid overflow. For pairs with either magnitude below
    `2**-125`, add first so halving each input cannot flush a smallest normal diagonal to zero. `damped_cholesky`
    decouples dead columns (`diag <= 0 -> e_i e_i^T`), damps active diagonals only
    ($\lambda_0 = \max(10^{-30},\, \text{percdamp} \cdot \text{mean}(\text{diag}_{\text{active}}))$, escalating
    $10\times$ up to `max_damp_retries` in a `lax.while_loop`), and returns `L = I, converged = True` when all columns
    are dead.
  - `factor_hessian` avoids forming and refactoring the full inverse by computing one lower Cholesky of the reversed
    permuted matrix $L_{\text{rev}} = \text{cholesky}(J H_{p,\text{damped}} J)$ and reversing one triangular solve
    $U = J \, \text{solve\_triangular}(L_{\text{rev}}, I, \text{lower}=\text{True}) \, J$ in FP32
    ($U^\top U = H_{p,\text{damped}}^{-1}$), building `inv_perm` via scatter (`zeros.at[perm].set(arange)`) and
    recording static `HessianFactor.is_permuted` in `aux_data` (validated via `_validate_hessian_factor`, including
    concrete permutation-bijection and inverse checks before narrowing host indices) so the default order with no
    explicit permutation emits zero `sort` HLO ops and skips `(d_out, d_in)` permutation gathers in both `gptq` and
    `asymmetric_weight_target` even when `HessianFactor` is passed inside `@jax.jit`. With `keep_root=True`, store the
    reversed Cholesky as `root` for CLoQ. Its product `root @ root.T` reconstructs the damped, permuted Hessian with
    dead columns decoupled. Keep the default `False` for GPTQ alone.
  - `gptq` uses `B = min(block_size, d_in)` and pads `d_in` to `D_pad = ceil(d_in / B) * B`, runs an outer static-shape
    left-looking `lax.scan` reading permuted `W` without mutating a full-matrix carry
    (`W_blk = W[:, k*B:(k+1)*B] - Err @ U[:, k*B:(k+1)*B]`) and an inner column scan. Count nonfinite entries before
    encoding, per row, then reduce once after the scan. Preserve the input row sharding on both scan carries. For eager
    GSPMD inputs, use `jax.device_put` to move column-sharded weights to divisible row axes and restore both axes of
    each output child where divisible. Replicate the factor and use `jax.shard_map` for the diagnostic RTN solve when
    multiple devices own rows. Frozen and row-local dynamic grids avoid collectives inside the column loop. Dynamic
    `Block(-1, G, reduce_axes=(-2,))` needs a reduction across row shards per group. Keep its scales and optional zero
    points at `(1, d_in // G)`. Drop padded groups for both layouts.
  - Use the same column scan for frozen and dynamic group scales. The normalized errors `E` satisfy `W - Q = E @ U` in
    permutation order. Sum `E**2` for the damped fitted loss and reserve the triangular solve for the RTN comparison.
  - Flatten convolution inputs in weight order after moving the output axis to the front. Check both folded shape and
    adapted encoding in `unfold_qarray_nd` before restoring the original layout.
  - The compiled `gptq` kernel returns sub-byte codes and zero points in whole bytes (`_BYTE_DTYPES`), and `gptq`
    converts them to `native_dtype` afterwards. On CUDA, XLA cannot compile a `lax.scan` that stacks slices ending
    inside a byte (odd row counts at 4 bits), and before `jaxlib 0.12.1` it packs `int2` wrongly when it fuses the
    conversion with a reduction (`jax.jit(lambda v: (jnp.rint(v).astype("int2"), v.sum()))`).
  - `grid_brackets` returns `(q_lo, q_hi)` as `float32` unscaled values in scaled grid space: `IntFormat` collapses both
    negative (`v + zp <= qmin -> (qmin, qmin)`) and positive saturated outliers; `FloatFormat` uses floor/negated-floor;
    `CodebookFormat` reuses register binary search clamped at `(levels[0], levels[0])` and `(levels[-1], levels[-1])` so
    asymmetric `NF4` never rounds saturated outliers inward and never allocates `searchsorted` index buffers.
    `soft_round` and `soft_round_init` use JAX double-where guards on `x_hi == x_lo` so VJP gradients stay `NaN`-free.
  - `magr` solves one proximal problem per row and uses the same transient row sharding. Rescale the Hessian, ridge and
    penalty together before the power iteration. Iterate on FP32 displacements and project with cumulative gaps below
    the row maximum. The spectral estimate may be low, so check the FP32 objective per row before accepting an update.
    Cover unit changes, tied maxima, nullspaces and a closed-form optimum.
- **Knapsack accounting and MILP conditioning (`allocate.py`).**
  - Keep `SensitivityTable` flat. Cache `_CompiledHullIndex` per cost key. Build strict Pareto fronts and hull edges
    without a dense rectangle padded to the largest group. Preserve integer budgets beyond $2^{53}$ and use integer
    numerators under one binary denominator for fractional prefix costs. Sum vertex losses with `math.fsum` to preserve
    small residual damages. `_fill_pareto_slack` may choose nondominated formats off the convex hull.
  - Reserve the other groups' minimum integral costs before pruning unaffordable choices. Remove group minima before
    scaling for HiGHS. Round unresolved losses down, restore dual bounds in original units and refine with choices no
    more expensive in residual loss than the verified incumbent. Check original budgets. A tightened retry uses the
    remaining time and a one-unit minimum only for integer costs. Discard its dual. If needed,
    `_greedy_downgrade_repair` must produce a checked feasible assignment or report failure. A nonzero gap still means
    `feasible` even if HiGHS stopped within its relative tolerance.
  - `bisect_budget` caches evaluations by assignment. Stop at adjacent representable budgets even if the cached
    assignment consumes no evaluation. Compare to LP and exhaustive small tables, including fractional and very large
    integer costs.

## JAX and XLA Pitfalls

- For nearest rounding with at most 16 codebook entries, `formats._nearest_small_codebook` compares adjacent FP32
  distances and breaks ties toward the even index. Preserve both neighbors of each threshold in tests. Larger or
  stochastic tables use an unrolled binary search. Avoid `jnp.searchsorted` here because it can materialize full-tensor
  index buffers. Pass `out_sharding` to `lvls.at[idx].get` on explicit meshes.

- Stochastic rounding shares `rounding._stochastic_bits_u32`. Compare both distribution and compiler temporaries if
  changing this sequence. On RTX 4080 the 16-layer program used 1.05× the temporary bytes of one layer with the local
  generator. The older `jax.random.bits` path reached 12.18× due to cross-layer fusion. See
  [the measured configuration](../../docs/designs/03-low-precision-compute.md). Retain `jax.vmap` and explicit sharding
  coverage.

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

- `InputStats.merge` and `merge_host` preserve 64-bit counts. Their FP32 Gram and activation sums can vary with merge
  order. Compare those arrays with tolerances across partitions.

- Always pass `precision=jax.lax.Precision.HIGHEST` to `jnp.matmul` / `lax.dot_general` inside `InputStats.observe`,
  `gptq` block updates, `asymmetric_weight_target`, `magr`, and `score_hessian_trace`; default TF32 matmuls on
  Hopper/Ampere break PSD Gram symmetry and accumulate left-looking Cholesky error drift.

- Use `numerics._abs_for_amax` before reducing block peaks. A vectorized max can lose isolated NaNs. Any NaN or infinity
  invalidates the block scale (E8M0 code `0xFF`) or the tensor scale for a two-level encoding. `_peak_scale` rounds
  reduced peaks once. `_two_level_grid` passes the rounded FP32 product `qmax * global_scale` to `_grid_divide` for both
  dynamic and calibrated scales. Preserve division at integer, codebook and FP4 boundaries and the rounded reciprocal
  for ordinary FP8. Check ties and their two nearest FP32 neighbors on CPU and CUDA.

- E8M0 `0x00` represents $2^{-127}$. XLA can flush this FP32 subnormal even under `--xla_cpu_enable_fast_math=false`.
  Split the scale into two normal factors (`numerics._decode_e8m0_scale_parts`) and keep the pre/post scaling tangents
  at one with `rounding._ste_decoupled` on the fake-quant path. In `_scale_input` and before the estimator,
  `_finite_grid_overflow` distinguishes FP32 overflow on finite E5M2 inputs from genuine infinities. Preserve a value
  outside the grid for the clipped STE. Compare single-level E8M0 health extrema in byte order within each leaf and
  across its shards, then use IEEE-754 order when merging leaves. Use numerical guards for the minimum code in
  `plain_onnx` to avoid bitcasts.

- `jax.tree_util.treedef_is_leaf(td)` checks `td.num_nodes == 1`, returning `True` for 0-child containers (`{}`, `[]`,
  `()`, and empty custom PyTree nodes). Check `treedef == jax.tree_util.tree_structure(0)` (and `node is None`) instead.

- `jnp.dtype(None)` resolves to `float64`, `jnp.issubdtype(jnp.dtype("float8_e8m0fnu"), jnp.floating)` is `True`, and
  calling `jnp.dtype(x.dtype)` / `np.dtype(x.dtype)` on typed JAX PRNG keys (`jax.dtypes.prng_key`, e.g. `key<fry>`)
  raises `TypeError`. Reuse `rounding._is_real_float_dtype` / `_check_real_floating` (and `paths._is_real_float_leaf` in
  Layer 3) to reject `None` and `float8_e8m0fnu` on real-float paths without calling `jnp.dtype(x.dtype)` /
  `np.dtype(x.dtype)` on arbitrary leaves.
