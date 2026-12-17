# API Reference

All symbols listed without a module prefix are exported from top-level `lignax` (`lignax.__version__` exposes the
installed package version). Items marked *(Provisional)* belong to Layer 4 extensions and may evolve before freezing.

## Formats (`lignax` & `lignax.formats`)

- `Format` *(Protocol)* — Scalar element grid interface (`name`, `bits`, `native_dtype`, `is_floating`,
  `supports_zero_point`, `qmin`, `qmax`, `outer_step_width`, `quantize_elements`, `encode`, `decode`, `to_descriptor`).
- `IntFormat(bits, signed=True, narrow=False)` — Fixed-width integer format for `bits` in `ALLOWED_INT_BITS`
  (`{2, 3, 4, 5, 6, 7, 8, 16}`; odd widths `3, 5, 6, 7` are *Provisional*).
- `FloatFormat(name, e, m, bias, has_inf, has_nan=True)` — Mini-float format (`fp8_e4m3fn`, `fp8_e5m2`, `fp4_e2m1fn`)
  emulated via integer-ALU IEEE-754 `uint32` bit manipulation.
- `CodebookFormat(name, levels)` *(Provisional)* — Non-uniform lookup-table grid (2–256 strictly ascending finite
  float32 levels spanning zero). Built-in: `nf4` (`formats.NF4_LEVELS`).
- `formats.get(name) -> Format` — Look up a built-in or registered format by name or alias (e.g. `"ternary"`).
- `formats.list_formats() -> tuple[str, ...]` — Sorted registered format names and aliases.
- `formats.from_native_dtype(native_dtype, *, qmin=None, qmax=None) -> Format` — Resolve a format from a canonical
  `ml_dtypes` name and optional bounds.
- `formats.from_descriptor(d) -> Format` — Reconstruct a format from its JSON descriptor (fail-closed).
- `formats.register(kind, factory, *, aliases=()) -> None` — Register a custom format kind and optional aliases.
- `formats.lanes_per_byte(bits) -> int` — Number of packed sub-byte lanes per `uint8` byte (`4` for `<=2`, `2` for
  `3..4`, `1` for `>=5`).
- `formats.compute_pad_last(logical_last, bits) -> int` — Trailing zero-fill lane count on axis `-1`.

## Granularities, `Encoding`, and `QSpec`

- `Tensor(reduce_axes=None)` — Per-tensor granularity (reduces all axes when `reduce_axes=None`, or explicit negative
  axes).
- `Channel(reduce_axes)` — Per-channel granularity reducing specified negative-from-right axes.
- `Block(axis, size, reduce_axes=())` — 1D blockwise granularity along negative `axis` (`size >= 2`).
- `Block2D(axes=(-2, -1), sizes=(16, 16))` — 2D blockwise tiling over two distinct negative axes.
- `per_channel_linear() -> Channel` — `Channel((-1,))`.
- `per_channel_conv2d() -> Channel` — `Channel((-3, -2, -1))`.
- `per_token() -> Channel` — `Channel((-1,))`.
- `ScaleLevel(granularity, scale_dtype="float32", symmetric=True)` — One level of a scale hierarchy. Valid
  `scale_dtype`: `"float32"`, `"float8_e8m0fnu"`, and `"float8_e4m3fn"`.
- `Encoding(format, scales)` — Pure, hashable, JSON-serializable storage schema (`scales` is a 1- or 2-tuple of
  `ScaleLevel`).
  - `.layout(shape, compute_dtype, *, packed=False, path="") -> EncodingLayout` — Pure-Python shape/dtype layout.
  - `.to_dict() -> dict` / `Encoding.from_dict(d) -> Encoding`.
- `EncodingLayout` — Dataclass with `values`, `scale`, `zero_point`, `global_scale` (`ShapeDtypeStruct | None`),
  `compute_dtype`, `packed`, `pad_last`, and `.nbytes`.
- `storage_bits(encoding, shape, *, packed=True) -> int` — Total physical storage bits (`layout.nbytes * 8`).
- Range descriptors (`RangeEstimator`):
  - `AbsMax(e8m0_rounding="floor")` / `absmax` — Dynamic symmetric max-abs estimator (`"floor"` default; `"ceil"` valid
    when `scale_dtype="float8_e8m0fnu"`).
  - `MinMax` / `minmax` — Dynamic asymmetric zero-inclusive min/max estimator.
  - `Fixed` / `fixed` — Externally calibrated static scale descriptor.
  - `Learned(init=None, grad_scale=None, zero_init_scale=1e-2)` / `learned` — Trainable scale/zero-point descriptor.
  - `CustomRangeEstimator` *(Protocol)* — Custom estimator implementing `estimate(x_f32, encoding, eps)`.
- `QSpec(encoding, range, rounding="nearest", estimator=ste_clipped, eps=1e-7)` — Runtime quantization policy.
  - `.to_dict() -> dict` / `QSpec.from_dict(d) -> QSpec`.
- `spec.normalize_float_dtype_name(dtype) -> str` — Validate and normalize a real floating dtype (`"float32"`,
  `"bfloat16"`, `"float16"`, or `"float64"` when enabled) to its canonical name.

## Presets (`lignax.presets`)

- `presets.w4_per_channel` — `int4_narrow`, `Channel((-1,))`, `float32` symmetric, `learned()`.
- `presets.w8_per_channel` — `int8_narrow`, `Channel((-1,))`, `float32` symmetric, `absmax`.
- `presets.a8_per_tensor` — `int8`, `Tensor()`, `float32` symmetric, `absmax`.
- `presets.a8_dynamic_per_token` — `int8`, `Channel((-1,))`, `float32` symmetric, `absmax`.
- `presets.a8_static_per_tensor` — `int8`, `Tensor()`, `float32` symmetric, `fixed`.
- `presets.a8_learned_per_tensor` — `int8`, `Tensor()`, `float32` symmetric, `learned()`.
- `presets.mxfp4` — `fp4_e2m1fn`, `Block(-1, 32)`, `float8_e8m0fnu` symmetric, `absmax` (`e8m0_rounding="floor"`).
- `presets.mxfp8` — `fp8_e4m3fn`, `Block(-1, 32)`, `float8_e8m0fnu` symmetric, `absmax` (`e8m0_rounding="floor"`).
- `presets.nvfp4` — `fp4_e2m1fn`, `Block(-1, 16)` (`float8_e4m3fn`) + `Tensor()` (`float32`), `absmax`.
- `presets.nvfp4_2d` — `fp4_e2m1fn`, `Block2D((-2, -1), (16, 16))` (`float8_e4m3fn`) + `Tensor()` (`float32`), `absmax`.
- `presets.make_nf4(block_size=64, *, two_level_scale=False) -> QSpec` *(Provisional)* — Build an `nf4` `QSpec` with
  single-level `float32` block scales or two-level `(Block(-1, block_size), "float8_e4m3fn")` + `(Tensor(), "float32")`
  scales (`absmax`, `nearest`, `ste_clipped`, `eps=1e-7`).
- `presets.nf4` *(Provisional)* — Default `make_nf4()` (`Block(-1, 64)`, single-level `float32`).

## Rounding, Gradients, and Array Numerics

- `round_to(x, mode, *, key=None) -> Array` — Round floating `x` with `"nearest"`, `"floor"`, or `"stochastic"`.
- `GradientEstimator` *(Protocol)* — Callable interface for fake-quantization estimators.
- `ste_clipped(...)` — Inner decoupled STE with strict-outside clipping.
- `ste_identity(...)` — Outer decoupled STE passing `dx_hat/dx = 1` everywhere.
- `fake_quant(x, spec, *, scale=None, zero_point=None, global_scale=None, key=None, out_dtype=None) -> Array` —
  Differentiable float32 fake quantization.
- `quantize(x, spec, *, scale=None, zero_point=None, global_scale=None, key=None, compute_dtype=None) -> QArray` —
  Quantize floating `x` into a live unpacked `QArray`.
- `dequantize(codes, scale, zero_point=None, *, encoding, out_dtype, global_scale=None) -> Array` — Low-level
  dequantization from native `codes` and scale arrays.
- `representable_range(encoding, scale, zero_point=None, *, global_scale=None) -> tuple[Array, Array]` — Float32
  representable `(lo, hi)` bounds.
- `numerics.scales_from_range(r_min, r_max, encoding, *, eps=1e-7, zero_fallback_scale=None, centered_zero_point=False, global_amax=None, e8m0_rounding="floor") -> tuple[Array, Array | None, Array | None, Array, Array]`
  — Derive `(scale, zero_point, global_scale, eps_clamped, scale_clamped)` across `float32`, `float8_e8m0fnu`,
  `float8_e4m3fn`, and two-level `Encoding`s.

## Storage, Packing, and Quantizer PyTree Nodes

- `QArray` — Frozen PyTree node (`values`, `scale`, optional `zero_point`/`global_scale`, static `encoding`,
  `compute_dtype`, `packed`, `pad_last`).
  - `QArray.from_parts(values, scale, encoding, *, zero_point=None, global_scale=None, compute_dtype="float32", packed=False, pad_last=0) -> QArray`
  - `.logical_shape -> tuple[int, ...]`, `.nbytes -> int`
  - `.pack() -> QArray`, `.unpack() -> QArray` (idempotent sub-byte `uint8` packing on axis `-1`)
  - `.dequantize(dtype=None) -> Array` (auto-unpacks, applies `stop_gradient` to all leaves)
- `pack_tree(model)` / `unpack_tree(model)` — Pack or unpack every `QArray` leaf in a PyTree.
- `pack_values_host(values, fmt) -> tuple[np.ndarray, bool, int]` *(also `lignax.packing.pack_values_host`)* —
  Pure-NumPy LSB-first sub-byte host packer with zero JAX calls.
- `unpack_values_host(packed_values, fmt, pad_last, *, align_bytes=64) -> np.ndarray` *(also
  `lignax.packing.unpack_values_host`)* — Pure-NumPy `align_bytes`-aligned sub-byte host unpacker checking zero trailing
  padding bits and delegating code bounds checks to `validate_codes_host`.
- `validate_codes_host(codes, fmt) -> None` *(also `lignax.packing.validate_codes_host`)* — Pure-NumPy untrusted-code
  bounds validator across all bit widths `2..16` and `CodebookFormat` tables.
- `validate_sharding(tree, shardings, *, mesh=None) -> None` — Host-side check rejecting unsafe axis `-1` sharding on
  packed `QArray`s.
- `deserialise_filter_spec(f, x, *, fallback=None)` — Pure-JAX `.npy` deserializer supporting all eight 1-byte
  `ml_dtypes` alongside standard JAX/NumPy arrays and scalars.
- `DynamicQuantizer(spec)` — Stateless dynamic-scale quantizer (`__call__(x, *, key=None, out_dtype=None)`).
- `StaticQuantizer` — Frozen calibrated quantizer (`scale`, optional `zero_point`/`global_scale`, static `spec`).
  - `StaticQuantizer.from_parts(scale, spec, *, zero_point=None, global_scale=None, target_shape=None) -> StaticQuantizer`
  - `StaticQuantizer.from_range(r_min, r_max, spec) -> StaticQuantizer`
  - `StaticQuantizer.validate_scale_structure(encoding, scale_shape, zero_point=None, global_scale=None) -> None`
- `LearnedQuantizer` — Trainable LSQ/LSQ+ quantizer (`base_scale`, `raw_scale`, optional `raw_zero_point`, static
  `spec`).
  - `LearnedQuantizer.init(spec, example) -> LearnedQuantizer`
  - `LearnedQuantizer.from_range(r_min, r_max, spec) -> LearnedQuantizer`
  - `.scale(*, n_group=None) -> Array`, `.zero_point(*, n_group=None) -> Array | None`
- `FakeQuantized(weight, quantizer, compute_dtype=...)` — QAT PyTree node pairing a latent master weight with a
  quantizer and compute dtype.
- `validate_node_integrity(node, *, path="") -> None` *(also `lignax.paths.validate_node_integrity`)* — Validate
  Whole-Node Integrity across `QArray`, `StaticQuantizer`, `DynamicQuantizer`, `LearnedQuantizer`, and `FakeQuantized`
  (raising `PartitionedNodeError` on missing children and `TypeError` on non-atomic objects).

## Plans, Predicates, and Manifests

- Declarative predicates (`to_dict()` / `from_dict()`):
  - `Pattern(glob)`, `TypeQualname(qualname)`, `MinNdim(value)`, `MaxNdim(value)`, `MinSize(value)`
  - `And(predicates)`, `Or(predicates)`, `Not(predicate)`
- `Rule(pattern=None, type_qualname=None, type_cls=None, min_ndim=None, max_ndim=None, min_size=None, predicate=None, where=None, spec=None, skip=False, allow_empty=False)`
- `QuantPlan(rules=(), *, default=None)` — Ordered first-match-wins plan (`.to_dict()` / `.from_dict(d)`).
- `ManifestEntry(encoding, logical_shape, compute_dtype)` — Compiled per-leaf storage entry.
- `PlanManifest(entries, schema_version=1, lignax_version=...)` — Compiled schema-versioned manifest (`.to_dict()`,
  `.from_dict(d)`, `.to_json()`, `.from_json(payload)`, `.fingerprint()`).
- `PlanReport` — Audit result returned by `explain()`.
- `explain(model, plan, *, check_values=False) -> PlanReport` — Single-pass zero-allocation plan audit.
- `compile_plan(model, plan, *, compute_dtype=None) -> PlanManifest` — Compile a `QuantPlan` against a concrete or
  abstract model.
- `extract_manifest(q_model) -> PlanManifest` — Extract a `PlanManifest` from a converted model holding `QArray` leaves.
- `verify_plan_compatibility(abstract_model, expected_manifest, *, checkpoint_manifest=None) -> None` — Verify model and
  optional checkpoint manifest compatibility (raises `PlanCompatibilityError`).
- `apply_plan(model, plan_or_manifest, leaf_fn)` — Apply `leaf_fn(path, leaf, spec_or_entry)` to every matched float
  leaf.
- `paths.escape_glob_path(path) -> str` — Escape glob metacharacters (`*`, `?`, `[`) within each canonical path segment
  while keeping metacharacter-free paths unchanged for $O(1)$ `Or` lookup.
- `paths.split_unescaped_dots(text) -> tuple[str, ...]` — Split a canonical dot-path only on unescaped `.` separators.
- `paths.key_path_to_str(key_path) -> str` — Encode a JAX `KeyPath` tuple into Lignax's canonical escaped dot-path.

## Lifecycle and Templates

- `prepare(model, plan, *, compute_dtype=None)` — Wrap matched float leaves in `FakeQuantized` nodes.
- `resolve(subtree, *, key=None, layer_index=None, partition_axes=None, prefix="")` — Materialize floating weights for
  `FakeQuantized` and `QArray` leaves in `subtree` (prepending `prefix` to canonical paths when set).
- `convert(model, *, key=None, layer_index=None, partition_axes=None)` — Freeze `FakeQuantized` nodes into live unpacked
  `QArray` leaves.
- `strip(model)` — Unwrap `FakeQuantized` nodes to exact latent weights (raises `TypeError` on `QArray`).
- `with_compute_dtype(tree, compute_dtype)` — Update `compute_dtype` on `QArray` and `FakeQuantized` nodes without
  recasting unquantized floating leaves.
- `prepared_template(abstract_model, plan, *, compute_dtype=None)` — Zero-allocation abstract `FakeQuantized` template.
- `converted_template(abstract_model, manifest, *, packed=False)` — Zero-allocation pure-Python abstract `QArray`
  template.

## Roles, Hygiene, and Telemetry

- `leaf_roles(node) -> dict[str, str]` — Direct non-`None` field-to-role mapping for a Lignax node.
- `roles(model)` — Matching PyTree with plain-string role leaves (`"latent_weight"`, `"quant.scale"`,
  `"quant.zero_point"`, `"quant.frozen"`, or `None`). Constants are importable via
  `from lignax.roles import ROLE_LATENT_WEIGHT, ROLE_QUANT_SCALE, ROLE_QUANT_ZERO_POINT, ROLE_QUANT_FROZEN`.
- `trainable_mask(model)` — Boolean PyTree mask (`True` for trainable real floats, `False` for frozen/non-float, `None`
  preserved).
- `decay_mask(model, *, min_ndim=2, decay_latent=True)` — Weight-decay PyTree mask (`False` for all quant leaves,
  `ndim < min_ndim`, and `FakeQuantized.weight` when `decay_latent=False`; `None` preserved).
- `partition(model, filter_spec=None)` / `combine(trainable, frozen)` — Split and recombine PyTrees into complementary
  `None`-masked subtrees (`filter_spec` defaults to `trainable_mask(model)`).
- `clip_latent(model, frozen=None, *, learned_margin_steps=0.5, return_metrics=False)` — Clip latent QAT weights to
  representable bounds (with ULP-floored margin for `LearnedQuantizer`) and clamp learned scale/zero-point parameters.
- `quantizer_health(model, frozen=None, *, partition_axes=None, include_qarray=False) -> dict[str, Any]` — Pure-JAX
  JIT-safe global and per-leaf quantizer health metrics (`scale_min`, `scale_max`, `scale_at_eps_fraction`,
  `nonfinite_scale_count`, `saturation_fraction`), optionally inspecting `QArray` leaves when `include_qarray=True`.
- `quantized_codes(model, frozen=None) -> dict[str, Array]` — Deterministic nearest-rounded integer/code snapshot per
  quantized leaf.
- `grid_flip_fraction(before, after, frozen=None, *, partition_axes=None) -> dict[str, Any]` — Global and per-leaf
  fraction of quantized elements that changed discrete grid codes between two snapshots.
- `quantization_snr(float_model, q_model) -> dict[str, dict[str, Array]]` — Per-leaf float32 `sqnr_db` and
  `rel_l2_error`.
- `tree_nbytes(tree, *, packed=False) -> int` — Total physical byte size across `QArray` (sizing `values` for the
  requested `packed` state and counting actual stored scales, including `vmap`/`lax.scan`-stacked layers),
  `FakeQuantized`, quantizer nodes, plain arrays, abstract `ShapeDtypeStruct` templates, and typed JAX PRNG keys.

## Export Lowering (`lignax.export_ops`) *(Provisional)*

- `export_ops.dequantize_linear(codes, scale, zero_point, *, axis, block_size, out_dtype) -> Array` — Flat unpacked
  `DequantizeLinear` lowering boundary.
- `export_ops.quantize_dequantize_linear(x, scale, zero_point, *, qmin, qmax, code_dtype, axis, block_size, out_dtype=None, estimator=ste_clipped) -> Array`
  — Flat unpacked `QuantizeLinear` + `DequantizeLinear` lowering boundary.
- `export_ops.lowering_context(*, dequantize=None, qdq=None, mode="default")` — Context manager configuring trace-time
  export hooks or `"plain_onnx"` mode.
- `export_ops.onnx_lowering_params(encoding, ndim, *, rounding="nearest") -> tuple[bool, int | None, int | None, tuple[int, ...]]`
  — Eligibility check and canonical `(axis, block_size, squeeze_axes)`.
- `export_ops.to_onnx_canonical_param(arr, encoding, squeeze_axes) -> Array` — Reshape keepdims scale/zero-point leaves
  to ONNX-canonical shapes.
- `export_ops.MIN_ONNX_OPSET: dict[str, int]` — Minimum ONNX opset per dtype / feature.

## Range Calibration (`lignax.calibrate`)

Loaded lazily via PEP 562 (`lignax.calibrate` or `from lignax import calibrate`).

- `calibrate.Histogram` — Dual-layout (`"log_linear"` default with `2,305` bins; `"linear"` with fixed `linear_bounds`)
  associative PyTree with split-`uint32` 64-bit counters (`_lignax_frozen_stat_node = True`).
  - `Histogram.observe(x, encoding_or_spec=None, *, layout="log_linear", reduce_axes=None, keepdims=None, valid_mask=None, linear_bounds=None, num_bins=None, exp_min=-20, exp_max=15, mantissa_bits=5, max_channels=16384) -> Histogram`
  - `Histogram.merge(a, b) -> Histogram` — Carry-safe 64-bit device merge.
  - `Histogram.merge_host(histograms) -> Histogram` — Pure-NumPy `uint64` CPU merge (zero JAX device calls).
  - `.counts_u64() -> np.ndarray` — Recombined host `np.uint64` bin counts.
- `calibrate.RangeDiagnostics` — Frozen stat PyTree recording `raw_min`, `raw_max`, `clipped_min`, `clipped_max`,
  `clipping_fraction`, `eps_clamped`, `scale_clamped`, `degenerate_fallback`, split-64-bit sample/nonfinite/tail counts,
  and static `method`.
- `calibrate.CalibratedParams` — Frozen stat PyTree holding calibrated
  `(scale, zero_point, global_scale, r_min, r_max, diagnostics)` and static `(encoding, eps)`.
  - `.to_static_quantizer(spec, *, target_shape=None) -> StaticQuantizer`
  - `.to_learned_quantizer(spec) -> LearnedQuantizer`
  - `.quantize(x, spec_or_encoding, *, compute_dtype=None) -> QArray`
- `calibrate.estimate_scales(x, encoding_or_spec, *, eps=None) -> CalibratedParams` — Dynamic trial scale estimator
  bypassing `Fixed`/`Learned` runtime guards (e.g. `presets.w4_per_channel`).
- `calibrate.minmax(source, encoding_or_spec, *, eps=None) -> CalibratedParams` — Full-extrema calibration over an
  `Array` or `Histogram`.
- `calibrate.percentile(source, encoding_or_spec, *, percentile=99.99, eps=None) -> CalibratedParams` — Outlier-clipped
  quantile calibration (`50.0 < percentile <= 100.0`).
- `calibrate.mse(source, encoding_or_spec, *, num_candidates=100, min_shrink=0.2, p_norm=2.0, eps=None) -> CalibratedParams`
  — Constant-memory `lax.scan` minimum-$L_p$-error range solver across all formats and scale dtypes.

## Matrix PTQ and Soft-Rounding (`lignax.ptq`)

Loaded lazily via PEP 562 (`lignax.ptq` or `from lignax import ptq`).

- `ptq.InputStats` — Running-sum monoid PyTree accumulating `xxt` (`Precision.HIGHEST`), `x_sum`, `act_abs_sum`, and
  split-64-bit `sample_count`/`nonfinite_count`.
  - `InputStats.observe(x, *, valid_mask=None) -> InputStats` (`valid_mask.shape == x.shape[:-1]`)
  - `InputStats.merge(a, b) -> InputStats` / `InputStats.merge_host(stats_seq) -> InputStats`
  - `.hessian() -> Array`, `.mean() -> Array`, `.act_abs_mean() -> Array`
- `ptq.CholeskyStatus` /
  `ptq.damped_cholesky(h, *, percdamp=0.01, adaptive_damping=True, max_damp_retries=6) -> tuple[Array, CholeskyStatus]`
  — Dead-column-decoupled, adaptively damped lower Cholesky factorization.
- `ptq.HessianFactor` /
  `ptq.factor_hessian(h_or_stats, *, percdamp=0.01, adaptive_damping=True, max_damp_retries=6, actorder=False, perm=None) -> HessianFactor`
  — Reusable single reversed-Cholesky inverse factor `U` ($U^\top U = H_{\text{damped}}^{-1}$, carrying
  `(u_inv, perm, inv_perm, dead_mask, status)` and static `is_permuted`).
- `ptq.GPTQDiagnostics` /
  `ptq.gptq(weight, hessian, spec_or_encoding, *, block_size=128, percdamp=None, actorder=None, perm=None, dynamic_groups=False, adaptive_damping=None, scale=None, zero_point=None, global_scale=None, compute_dtype=None, return_info=False) -> QArray | tuple[QArray, GPTQDiagnostics]`
  — 2D left-looking static-`lax.scan` GPTQ solver with transient GSPMD TP resharding.
- `ptq.fold_weight_2d(weight, encoding, *, out_axis=0)`,
  `ptq.unfold_qarray_nd(qarray, orig_shape, orig_encoding, *, out_axis=0)`,
  `ptq.gptq_conv(weight, hessian, spec_or_encoding, *, out_axis=0, **gptq_kwargs)` — Explicit N-D Conv GPTQ adapters.
- `ptq.GridBrackets`,
  `ptq.grid_brackets(x, encoding_or_spec, *, scale=None, zero_point=None, global_scale=None) -> GridBrackets`,
  `ptq.soft_round(v_param, brackets, *, gamma=-0.1, zeta=1.1) -> Array`, and
  `ptq.soft_round_init(x, brackets, *, gamma=-0.1, zeta=1.1, eps=1e-6) -> Array` — Stateless rectified-sigmoid
  soft-rounding primitives with zero-`NaN` VJP guards.
- `ptq.asymmetric_weight_target(weight, cross_cov, h_tilde_factor, *, alpha=1.0) -> Array` — Closed-form float32
  asymmetric upstream-drift pre-shift ($W + \alpha (W G^\top) \tilde{H}_{\text{damped}}^{-1}$) for `QEP`
  ($\alpha \in (0, 1)$) and `GPTAQ` ($\alpha = 1.0$).
- `ptq.magr(weight, hessian, *, alpha=1e-4, num_iters=200, ridge=1e-4) -> Array` *(Provisional)* — Single-leaf proximal
  $\ell_\infty$ weight-magnitude preprocessor (Zhang et al., NeurIPS 2024).
- `ptq.LeafPTQReport`, `ptq.PTQReport`, and
  `ptq.quantize_plan(model, plan_or_manifest, stats=None, *, stats_groups=None, method="gptq", conv_out_axis=None, on_missing_stats="error", allow_unused_stats=False, compute_dtype=None, on_leaf=None, **solver_kwargs) -> tuple[Any, PTQReport]`
  — Bounded-HBM group-factored PTQ plan applier with JSON-serializable provenance reports.

## Mixed-Precision Allocation (`lignax.allocate`)

Loaded lazily via PEP 562 (`lignax.allocate` or `from lignax import allocate`).

- `allocate.CandidateScore(choice_id, damage, costs, metadata={})`,
  `allocate.GroupSensitivity(group_id, members, candidates, sample_count=None)`, and
  `allocate.SensitivityTable(groups, metric, cost_units={"storage_bits": "bits"}, metadata={}, schema_version=1)` —
  Versioned JSON-serializable sensitivity table (`to_json`/`from_json`, `.fingerprint()`, `merge_groups`,
  `merge_samples`).
- `allocate.score_sse(reference, quantized) -> Array`,
  `allocate.score_hessian_trace(reference, quantized, hessian) -> Array`, and
  `allocate.score_fisher_diagonal(reference, quantized, fisher_diag) -> Array` — Strictly additive float32 damage
  proxies accepting `QArray | FakeQuantized | Array`.
- `allocate.candidate_storage_bits(shapes_and_dtypes, encoding, *, packed=True) -> int`,
  `allocate.budget_from_avg_bits(total_params, avg_bits) -> float`, and `allocate.budget_from_bytes(nbytes) -> float` —
  Exact storage cost and budget helpers.
- `allocate.AllocationReport` and `allocate.AllocationResult(choices, report)` — JSON-serializable solver provenance and
  assignment container (`.to_quant_plan(table, choice_specs, *, filter_paths=None) -> QuantPlan`).
- `allocate.allocate_lp_hull(table, *, budget, cost_key="storage_bits") -> AllocationResult` — Zero-SciPy Sinha-Zoltners
  lower-hull single-budget allocator with exact LP `lower_bound` and `optimality_gap`.
- `allocate.allocate_milp(table, *, budgets, time_limit=60.0, mip_rel_gap=1e-4) -> AllocationResult` — Normalized
  multi-budget exact MILP allocator via lazy `scipy.optimize.milp` (requires `pip install 'lignax[milp]'`).
- `allocate.bisect_budget(table, eval_fn, *, cost_key="storage_bits", allocator="lp_hull", max_evals=12, rel_tol=1e-3, min_budget=None, max_budget=None, secondary_budgets=None, **allocator_kwargs) -> AllocationResult`
  — Deduplicated binary search finding the smallest feasible budget passing `eval_fn(result)`.

## Low-Precision Compute (`lignax.compute`)

Loaded lazily via PEP 562 (`lignax.compute` or `from lignax import compute`), bidirectionally disjoint from Design 02
(`calibrate`, `ptq`, `allocate`) and `scipy`.

- **Descriptors & policies:**
  - `compute.HighPrecisionPass` / `compute.HIGH_PRECISION` — Frozen sentinel marking an unquantized GEMM pass or single
    operand slot inside `GemmSpec`.
  - `compute.RHTConfig(block_size=16)` — Local contracting-axis Sylvester Random Hadamard Transform
    (`block_size in {16, 32, 64, 128}`).
  - `compute.ShardAxes(batch=(), lhs_free=(), rhs_free=(), contract=())` — Canonical 4-role manual `shard_map` axis
    descriptor with `ShardAxes.data_parallel(dp)`, `ShardAxes.column_parallel(*, tp, dp=())`, and
    `ShardAxes.row_parallel(*, tp, dp=())`.
  - `compute.GemmSpec(lhs, rhs, rht=None)` — Single-GEMM specification in canonical `(Free, Contracting)` coordinates
    (auto-wrapping `QSpec` in `QSpecQuantizer`; `.requires_key`).
  - `compute.Policy(fprop, grad_lhs, grad_rhs, *, pad_contracting=True, qarray_bwd="error")` — Hardware-agnostic 3-GEMM
    policy (`.requires_key`, `.with_high_precision(*, fprop=False, grad_lhs=False, grad_rhs=False)`, `.to_dict()`,
    `.from_dict(d)`, `.to_json()`, `.from_json(payload)`, `.fingerprint()`).
- **Quantizer protocol & built-ins:**
  - `compute.QuantizeContext` *(Protocol)* — Execution-mode quantization context (`is_native`,
    `quantize(x_scaled, fmt, *, rounding="nearest", key=None)`, `decode(codes, fmt)`).
  - `compute.OperandQuantizer` *(Protocol)* — Per-operand canonical quantizer (`encoding`, `requires_key`,
    `contracting_multiple`, `quantize_operand(x_canon, *, key, ctx) -> QArray`).
  - `compute.QSpecQuantizer(spec)` — Dynamic `OperandQuantizer` wrapping a Design 01 `QSpec` (rejects
    `Fixed`/`Learned`).
  - `compute.FourOverSixQuantizer(encoding, rounding="nearest")` *(Provisional)* — Adaptive Four-Over-Six NVFP4
    quantizer (`arXiv:2512.02010`).
  - `compute.MsEdenQuantizer(block_size=16, rht_group_size=128, global_scale_headroom=256.0, eps=1e-7)` *(Provisional)*
    — Quartet II `MS-EDEN` decode-only SR micro-scale NVFP4 quantizer (`arXiv:2601.22813`, requires paired `RHTConfig`).
- **Diagnostics & capability probes:**
  - `compute.Capabilities` / `compute.capabilities(device=None) -> Capabilities` — Memoized host metadata and lazy
    per-lowering CUDA HLO GEMM probes (`native_fp8`, `native_scaled_matmul_mxfp8`, `native_scaled_matmul_nvfp4`,
    `native_scaled_matmul_mxfp4`, `.to_dict()`).
  - `compute.GemmExplanation` / `compute.PolicyExplanation` /
    `compute.explain_policy(policy, lhs, rhs, dimension_numbers=(((-1,), (-1,)), ((), ())), *, backend="native", capabilities=None) -> PolicyExplanation`
    — Pure-Python zero-allocation, zero-probe static analyzer accepting shapes, arrays, `ShapeDtypeStruct`s, or unpacked
    `QArray`s.
- **Matrix multiplication entry points:**
  - `compute.dot_general(lhs, rhs, dimension_numbers, *, policy, backend="native", vmap_axes="coalesce", precision=None, preferred_element_type=None, key=None, shard_axes=None, out_sharding=None, require_hardware=False) -> Array`
  - `compute.linear(x, weight, bias=None, *, policy, backend="native", vmap_axes="coalesce", preferred_element_type=None, key=None, shard_axes=None, out_sharding=None, require_hardware=False) -> Array`
  - `compute.einsum(subscripts, lhs, rhs, *, policy, backend="native", vmap_axes="coalesce", preferred_element_type=None, key=None, shard_axes=None, out_sharding=None, require_hardware=False) -> Array`
- **Built-in compute presets (`lignax.compute.presets`):**
  - *Normative:* `presets.fp8_tensorwise`, `presets.fp8_rowwise`, `presets.mxfp8`, `presets.nvfp4`.
  - *Provisional:* `presets.mxfp4`, `presets.nvfp4_four_over_six`, `presets.nvfp4_quartet_ii`.

## Exceptions

- `LignaxError(Exception)` — Base exception class for Lignax.
- `PartitionedNodeError(LignaxError, TypeError)` — Raised when a Lignax PyTree node is missing an expected dynamic child
  (`path`, `node_type`, `missing_fields`).
- `PlanCompatibilityError(LignaxError, ValueError)` — Raised by `verify_plan_compatibility` on model or checkpoint
  manifest mismatches (`missing_paths`, `invalid_dtype_paths`, `shape_errors`, `fingerprint_mismatch`).
- `ComputeCompatibilityError(LignaxError, ValueError)` — Raised by `lignax.compute` on fail-closed policy, operand, or
  `require_hardware=True` incompatibilities (`backend`, `gemm`, `reason`).
