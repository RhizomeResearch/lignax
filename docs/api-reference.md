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
- `Block2D(axes=(-2, -1), sizes=(16, 16))` *(Provisional)* — 2D blockwise tiling over two distinct negative axes.
- `per_channel_linear() -> Channel` — `Channel((-1,))`.
- `per_channel_conv2d() -> Channel` — `Channel((-3, -2, -1))`.
- `per_token() -> Channel` — `Channel((-1,))`.
- `ScaleLevel(granularity, scale_dtype="float32", symmetric=True)` — One level of a scale hierarchy. Valid
  `scale_dtype`: `"float32"`, plus *(Provisional)* `"float8_e8m0fnu"` and `"float8_e4m3fn"`.
- `Encoding(format, scales)` — Pure, hashable, JSON-serializable storage schema (`scales` is a 1- or 2-tuple of
  `ScaleLevel`).
  - `.layout(shape, compute_dtype, *, packed=False, path="") -> EncodingLayout` — Pure-Python shape/dtype layout.
  - `.to_dict() -> dict` / `Encoding.from_dict(d) -> Encoding`.
- `EncodingLayout` — Dataclass with `values`, `scale`, `zero_point`, `global_scale` (`ShapeDtypeStruct | None`),
  `compute_dtype`, `packed`, `pad_last`, and `.nbytes`.
- `storage_bits(encoding, shape, *, packed=True) -> int` — Total physical storage bits (`layout.nbytes * 8`).
- Range descriptors (`RangeEstimator`):
  - `AbsMax` / `absmax` — Dynamic symmetric max-abs estimator.
  - `MinMax` / `minmax` — Dynamic asymmetric zero-inclusive min/max estimator.
  - `Fixed` / `fixed` — Externally calibrated static scale descriptor.
  - `Learned(init=None, grad_scale=None, zero_init_scale=1e-2)` / `learned` — Trainable scale/zero-point descriptor.
  - `CustomRangeEstimator` *(Protocol)* — Custom estimator implementing `estimate(x_f32, encoding, eps)`.
- `QSpec(encoding, range, rounding="nearest", estimator=ste_clipped, eps=1e-7)` — Runtime quantization policy.
  - `.to_dict() -> dict` / `QSpec.from_dict(d) -> QSpec`.

## Presets (`lignax.presets`)

- `presets.w4_per_channel` — `int4_narrow`, `Channel((-1,))`, `float32` symmetric, `learned()`.
- `presets.w8_per_channel` — `int8_narrow`, `Channel((-1,))`, `float32` symmetric, `absmax`.
- `presets.a8_per_tensor` — `int8`, `Tensor()`, `float32` symmetric, `absmax`.
- `presets.mxfp4` *(Provisional)* — `fp4_e2m1fn`, `Block(-1, 32)`, `float8_e8m0fnu` symmetric, `absmax`.
- `presets.mxfp8` *(Provisional)* — `fp8_e4m3fn`, `Block(-1, 32)`, `float8_e8m0fnu` symmetric, `absmax`.
- `presets.nvfp4` *(Provisional)* — `fp4_e2m1fn`, `Block(-1, 16)` (`float8_e4m3fn`) + `Tensor()` (`float32`), `absmax`.
- `presets.nvfp4_2d` *(Provisional)* — `fp4_e2m1fn`, `Block2D((-2, -1), (16, 16))` (`float8_e4m3fn`) + `Tensor()`
  (`float32`), `absmax`.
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
- `LearnedQuantizer` — Trainable LSQ/LSQ+ quantizer (`base_scale`, `raw_scale`, optional `raw_zero_point`, static
  `spec`).
  - `LearnedQuantizer.init(spec, example) -> LearnedQuantizer`
  - `.scale(*, n_group=None) -> Array`, `.zero_point(*, n_group=None) -> Array | None`
- `FakeQuantized(weight, quantizer, compute_dtype=...)` — QAT PyTree node pairing a latent master weight with a
  quantizer and compute dtype.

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
- `decay_mask(model, *, min_ndim=2)` — Weight-decay PyTree mask (`False` for all quant leaves and `ndim < min_ndim`,
  `None` preserved).
- `clip_latent(model, *, learned_margin_steps=0.5, return_metrics=False)` — Clip latent QAT weights to representable
  bounds (with ULP-floored margin for `LearnedQuantizer`) and clamp learned scale/zero-point parameters.
- `quantizer_health(model) -> dict[str, Any]` — Pure-JAX JIT-safe global and per-leaf quantizer health metrics.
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

## Exceptions

- `LignaxError(Exception)` — Base exception class for Lignax.
- `PartitionedNodeError(LignaxError, TypeError)` — Raised when a Lignax PyTree node is missing an expected dynamic child
  (`path`, `node_type`, `missing_fields`).
- `PlanCompatibilityError(LignaxError, ValueError)` — Raised by `verify_plan_compatibility` on model or checkpoint
  manifest mismatches (`missing_paths`, `invalid_dtype_paths`, `shape_errors`, `fingerprint_mismatch`).
