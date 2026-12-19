# API Reference

Import the unqualified core symbols below from `lignax`. `lignax.__version__` reports the installed package version. The
calibration, PTQ, allocation and compute sections use their named submodules. Provisional interfaces may change. See
[plans and QAT](../../concepts/plans-and-qat.md) for a complete training and conversion example.

## Formats (`lignax` & `lignax.formats`)

- `Format` *(Protocol)* — Scalar element grid interface (`name`, `bits`, `native_dtype`, `is_floating`,
  `supports_zero_point`, `qmin`, `qmax`, `outer_step_width`, `quantize_elements`, `encode`, `decode`, `to_descriptor`).
- `IntFormat(bits, signed=True, narrow=False)` — Fixed-width integer format for `bits` in `formats.ALLOWED_INT_BITS`
  (`{2, 3, 4, 5, 6, 7, 8, 16}`). Widths `3, 5, 6, 7` are *Provisional*.
- `FloatFormat(name, e, m, bias, has_inf, has_nan=True)` — Mini-float format (`fp8_e4m3fn`, `fp8_e5m2`, `fp4_e2m1fn`)
  emulated via integer-ALU IEEE-754 `uint32` bit manipulation.
- `CodebookFormat(name, levels)` *(Provisional)* — Non-uniform lookup-table grid (2–256 strictly ascending finite
  float32 levels spanning zero). `nf4` uses `formats.NF4_LEVELS`.
- `formats.get(name) -> Format` — Look up a built-in or registered format by name or alias (e.g. `"ternary"`).
- `formats.list_formats() -> tuple[str, ...]` — Sorted registered format names and aliases.
- `formats.from_native_dtype(native_dtype, *, qmin=None, qmax=None) -> Format` — Resolve a format from a canonical
  `ml_dtypes` name and optional bounds.
- `formats.from_descriptor(d) -> Format` — Reconstruct a format from its JSON descriptor (fail-closed).
- `formats.register(kind, factory, *, aliases=()) -> None` — Register a format kind with optional `(name, format)` alias
  pairs.
- `formats.lanes_per_byte(bits) -> int` — Number of packed sub-byte lanes per `uint8` byte (`4` for `<=2`, `2` for
  `3..4`, `1` for `>=5`).
- `formats.compute_pad_last(logical_last, bits) -> int` — Trailing zero-fill lane count on axis `-1`.

## Granularities, `Encoding`, and `QSpec`

- `Tensor(reduce_axes=None)` — Per-tensor granularity (reduces all axes when `reduce_axes=None`, or explicit negative
  axes).
- `Channel(reduce_axes)` — Per-channel granularity reducing specified negative-from-right axes.
- `Block(axis, size, reduce_axes=())` — 1D blockwise granularity along negative `axis` (`size >= 2`, divides the axis
  exactly).
- `Block2D(axes=(-2, -1), sizes=(16, 16))` — 2D blockwise tiling over two distinct negative axes, each divisible by its
  tile size.
- `per_channel_linear() -> Channel` — `Channel((-1,))`.
- `per_channel_conv2d() -> Channel` — `Channel((-3, -2, -1))`.
- `per_token() -> Channel` — `Channel((-1,))`.
- `ScaleLevel(granularity, scale_dtype="float32", symmetric=True)` — One level of a scale hierarchy. Valid scale dtypes
  are `"float32"`, `"float8_e8m0fnu"` and `"float8_e4m3fn"`. Asymmetric grids require FP32 and a format supporting zero
  points.
- `Encoding(format, scales, row_ndim=1)` — Pure, hashable, JSON-serializable storage schema (`scales` is a 1- or 2-tuple
  of `ScaleLevel`). `row_ndim` counts trailing axes flattened together when packing. Values above one require at most
  four-bit codes and `Tensor` or `Channel` scales reducing the entire row. Two-level grids require symmetric E4M3 block
  scales and one symmetric tensor FP32 scale.
  - `.layout(shape, compute_dtype, *, packed=False, path="") -> EncodingLayout` — Pure-Python shape/dtype layout.
  - `.to_dict() -> dict` / `Encoding.from_dict(d) -> Encoding`.
- `EncodingLayout` — Dataclass with `values`, `scale`, `zero_point`, `global_scale` (`ShapeDtypeStruct | None`),
  `compute_dtype`, `packed`, `pad_last`, `unpacked_tail_shape`, and `.nbytes`.
- `storage_bits(encoding, shape, *, packed=True) -> int` — Total physical storage bits (`layout.nbytes * 8`).
- Range descriptors (`RangeEstimator`):
  - `AbsMax(e8m0_rounding="floor")` / `absmax` — Dynamic symmetric max-abs estimator (`"floor"` default; `"ceil"` valid
    when `scale_dtype="float8_e8m0fnu"`).
  - `MinMax` / `minmax` — Dynamic asymmetric zero-inclusive min/max estimator.
  - `Fixed` / `fixed` — Externally calibrated static scale descriptor.
  - `Learned(init=None, grad_scale=None, zero_init_scale=1e-2)` / `learned` — Trainable parameters for a single FP32
    scale level. Set `grad_scale="lsq"` for integer grids or supply a positive scalar multiplier. The default applies no
    gradient multiplier.
  - `CustomRangeEstimator` *(Protocol)* — Custom estimator implementing `estimate(x_f32, encoding, eps)`.
- `QSpec(encoding, range, rounding="nearest", estimator=ste_clipped, eps=1e-7)` — Runtime quantization policy. `eps`,
  `zero_init_scale` and numeric `grad_scale` must be positive, normal, finite FP32 values.
  - `.to_dict() -> dict` / `QSpec.from_dict(d) -> QSpec`.
- `spec.normalize_float_dtype_name(dtype) -> str` — Return the canonical name of a real floating compute dtype. The
  scale-only `float8_e8m0fnu` is excluded.

## Presets (`lignax.presets`)

These are `QSpec` objects for storage or fake quantization. For matrix product policies and their own scale and rounding
defaults, see [`lignax.compute.presets`](../../how-to/low-precision-compute.md).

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

- `round_to(x, mode, *, key=None) -> Array` rounds to integer-valued grid coordinates. Choose `"nearest"` (ties to
  even), `"floor"` or `"stochastic"` (requires a key).
- `GradientEstimator` is the callable protocol
  `(x_f32, scale, zp_f32, format, rounding, key, out_dtype, *, global_scale=None) -> Array`. `ste_clipped` passes the
  input derivative on and within the endpoints and zeros it outside. `ste_identity` passes a unit input derivative and
  blocks the scale derivative. See
  [rounding and gradients](../../designs/01-core-spine.md#13-grid-arithmetic-rounding-and-gradients) for grid ties,
  overflow handling and scale and zero-point derivatives.
- `inward_clip(x, lower, upper=None) -> Array` clips a real floating parameter with static scalar bounds. At and beyond
  the bounds the reverse pass accepts only gradients that move the parameter inward under gradient descent. This rule
  depends on the incoming cotangent and supports reverse mode only.
- `fake_quant(x, spec, *, scale=None, zero_point=None, global_scale=None, key=None, out_dtype=None) -> Array` evaluates
  the grid in FP32 and casts to `out_dtype` (default `x.dtype`). Supply explicit grid parameters for `fixed` and
  `learned()` specs or use the corresponding quantizer.
- `quantize(x, spec, *, scale=None, zero_point=None, global_scale=None, key=None, compute_dtype=None) -> QArray` returns
  native unpacked codes with `compute_dtype` defaulting to `x.dtype`.
- `numerics.quantize_raw(x, spec, *, scale=None, zero_point=None, global_scale=None, key=None)` returns
  `(codes, scale, zero_point, global_scale)`. Unused parameters are `None`.
- `dequantize(codes, scale, zero_point=None, *, encoding, out_dtype, global_scale=None) -> Array` reconstructs values
  from native codes and scales.
- `representable_range(encoding, scale, zero_point=None, *, global_scale=None)` returns FP32 `(lo, hi)` bounds.
- `numerics.estimate_absmax(x_f32, encoding, eps, *, e8m0_rounding="floor")` and
  `numerics.estimate_minmax(x_f32, encoding, eps)` return `(scale, zero_point, global_scale)`.
- `numerics.scales_from_range(r_min, r_max, encoding, *, eps=1e-7, zero_fallback_scale=None, centered_zero_point=False, global_amax=None, e8m0_rounding="floor")`
  returns `(scale, zero_point, global_scale, eps_clamped, scale_clamped)`. Zero ranges use a fallback of one by default.
  `global_amax` applies only to two-level encodings. For E8M0 the dynamic estimator maps a zero block to `0x00` and any
  NaN or infinity in a block to `0xFF`. See
  [MX and two-level scaling](../../designs/01-core-spine.md#42-additive-extensions-on-encodingscales-and-format).

## Storage, Packing, and Quantizer PyTree Nodes

See [storage and export](../../how-to/storage-and-export.md) for executable checkpoint and lookup examples.

- `QArray` holds `values`, `scale` and optional `zero_point` and `global_scale`. The other fields are static.
  - `QArray.from_parts(values, scale, encoding, *, zero_point=None, global_scale=None, compute_dtype="float32", packed=False, pad_last=0, unpacked_tail_shape=())`
    checks structure, shapes, dtypes and layout metadata. Validate untrusted code contents separately.
  - `.logical_shape` is the native tensor shape. `.nbytes` counts resident arrays.
  - `.pack()` and `.unpack()` are idempotent. Non-scalar codes up to four bits pack into `uint8` rows. `pad_last` counts
    unused lanes in each row. Packed multi-axis rows also carry `unpacked_tail_shape`.
  - `.dequantize(dtype=None)` unpacks if needed and defaults to `compute_dtype`. Ordinary execution stops gradients
    through every table parameter. See [Q/DQ tracing](#export-lowering-lignaxexport_ops-provisional) for the
    inference-only export path.
- `pack_tree(model)` and `unpack_tree(model)` transform all `QArray` leaves.
- `gather(table, token_ids, *, mode="fill", out_sharding=None) -> Array` accepts a nonempty native or packed
  `(vocab, features)` table with `row_ndim=1`. Gather selected rows and corresponding scale groups before decoding. The
  array has `token_ids.shape + (features,)` and `table.compute_dtype`. Invalid integer IDs yield NaN rows. Use
  `mode="checked"` with `checkify` to signal an error too. The table is frozen. ONNX tracing is unsupported.
- `packing.pack_values(values, fmt)` returns `(values, packed, pad_last)` for ordinary rows on device.
  `packing.unpack_values(packed_values, fmt, pad_last)` returns native codes.
- `pack_values_host(values, fmt, *, layout=None)` returns `(values, packed, pad_last)` using NumPy, least significant
  lane first. Pass the packed layout for multi-axis rows.
- `unpack_values_host(packed_values, fmt, pad_last, *, align_bytes=64, layout=None)` checks padding and code bounds and
  unpacks to an aligned NumPy array.
- `validate_packed_values_host(packed_values, fmt, pad_last, *, layout=None)` checks padding and codes in chunks.
  Include a trusted `layout` to check buffer extents. `validate_codes_host(codes, fmt)` checks native dtypes and the
  integer or codebook bounds.
- `validate_sharding(tree, shardings, *, mesh=None)` checks packed rows on the host. Multi-axis rows must remain intact.
  For ordinary rows, avoid sharding a padded last axis. Blocked last-axis shards must contain whole groups. Use
  `NamedSharding` or pass `mesh=` to check local widths.
- `deserialise_filter_spec(f, x, *, fallback=None)` restores the eight supported one-byte `ml_dtypes` formats, standard
  JAX and NumPy arrays and scalars from `.npy` streams.
- `DynamicQuantizer(spec)` recomputes scales at each `__call__(x, *, key=None, out_dtype=None)`.
- `StaticQuantizer` uses frozen grid parameters and the same call signature.
  - `StaticQuantizer.from_parts(scale, spec, *, zero_point=None, global_scale=None, target_shape=None)`
  - `StaticQuantizer.from_range(r_min, r_max, spec)` derives single-level parameters and sets `range=fixed`.
  - `StaticQuantizer.validate_scale_structure(encoding, scale_shape, zero_point=None, global_scale=None)`
- `LearnedQuantizer` trains `raw_scale` and, on affine grids, normalized `raw_zero_point`. `base_scale` is frozen.
  - `LearnedQuantizer.init(spec, example)` or `LearnedQuantizer.from_range(r_min, r_max, spec)`
  - `.scale(*, n_group=None)` and `.zero_point(*, n_group=None)` return the effective FP32 parameters. Symmetric zero
    points are `None`.
  - `__call__(x, *, key=None, out_dtype=None, n_group=None)` infers the LSQ group size from concrete input and parameter
    shapes. Pass a positive integer `n_group` for symbolic LSQ calls. See
    [the learned grid equations](../../designs/01-core-spine.md#23-non-nullable-quantizer-variants-and-fakequantized).
- `FakeQuantized(weight, quantizer, compute_dtype=...)` pairs a latent weight with any of the three variants. The
  compute dtype defaults to the weight dtype.
- `validate_node_integrity(node, *, path="")` raises `PartitionedNodeError` for missing required children in the five
  node types above and `TypeError` for other objects.

## Plans, Predicates, and Manifests

- Declarative predicates (`to_dict()` / `from_dict()`):
  - `Pattern(glob)`, `TypeQualname(qualname)`, `MinNdim(value)`, `MaxNdim(value)`, `MinSize(value)`
  - `And(predicates)`, `Or(predicates)`, `Not(predicate)`
- `Rule(pattern=None, type_qualname=None, type_cls=None, min_ndim=None, max_ndim=None, min_size=None, predicate=None, where=None, spec=None, skip=False, allow_empty=False)`
  combines its filters by logical AND. Supply exactly one of `spec=...` and `skip=True`. A rule must win at least once
  unless `allow_empty=True`. Python `where(path, leaf)` callbacks cannot be serialized.
- `QuantPlan(rules=(), *, default=None)` — The first matching rule wins. Unmatched leaves remain unchanged unless a
  default spec is supplied. Use `.to_dict()` and `QuantPlan.from_dict(d)` for declarative plans.
- `ManifestEntry(encoding, logical_shape, compute_dtype)` — Compiled per-leaf storage entry.
- `PlanManifest(entries, schema_version=1, lignax_version=...)` — Compiled schema-versioned manifest (`.to_dict()`,
  `.from_dict(d)`, `.to_json()`, `.from_json(payload)`, `.fingerprint()`).
- `PlanReport` — Reports matched paths, dead and shadowed rules, skipped non-floating paths, shape errors, zero-leaf
  warnings, baseline and packed bit counts, and the savings ratio.
- `explain(model, plan, *, check_values=False) -> PlanReport` — Inspect coverage and packed storage without quantizing.
  `check_values=True` also reads matched concrete arrays for all-zero leaves and can synchronize the device.
- `compile_plan(model, plan, *, compute_dtype=None) -> PlanManifest` — Compile a `QuantPlan` against a concrete or
  abstract model. The dtype override applies only to newly matched leaves.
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

- `prepare(model, plan, *, compute_dtype=None)` — Wrap matched float leaves in `FakeQuantized` nodes. Preserve their
  compute dtype by default. `range=fixed` requires a calibrated `StaticQuantizer` or PTQ.
- `resolve(subtree, *, key=None, layer_index=None, partition_axes=None, prefix="")` — Materialize floating weights for
  `FakeQuantized` and `QArray` leaves in `subtree`. A stochastic leaf needs `key`. Set `prefix` to the canonical subtree
  path and supply `layer_index` for scanned layers.
- `convert(model, *, key=None, layer_index=None, partition_axes=None)` — Freeze `FakeQuantized` nodes into live unpacked
  `QArray` leaves. Stochastic weights use nearest without a key. A standalone `LearnedQuantizer` freezes to
  `StaticQuantizer` for deterministic rounding. A stochastic standalone learned grid raises even with a key. Dynamic
  quantizers remain dynamic.
- `strip(model)` — Unwrap `FakeQuantized` nodes to exact latent weights (raises `TypeError` on `QArray`).
- `with_compute_dtype(tree, compute_dtype)` — Update `compute_dtype` on `QArray` and `FakeQuantized` nodes without
  recasting unquantized floating leaves.
- `prepared_template(abstract_model, plan, *, compute_dtype=None)` — Build an abstract `FakeQuantized` template,
  memoizing `jax.eval_shape` within this call.
- `converted_template(abstract_model, manifest, *, packed=False)` — Build an abstract `QArray` template from layout
  metadata without materializing device arrays.

## Roles, Hygiene, and Telemetry

- `leaf_roles(node) -> dict[str, str]` — Direct non-`None` field-to-role mapping for a Lignax node.
- `roles(model)` — Matching PyTree with plain-string role leaves (`"latent_weight"`, `"quant.scale"`,
  `"quant.zero_point"`, `"quant.frozen"`, or `None`). Constants are importable via
  `from lignax.roles import ROLE_LATENT_WEIGHT, ROLE_QUANT_SCALE, ROLE_QUANT_ZERO_POINT, ROLE_QUANT_FROZEN`.
- `trainable_mask(model)` — Boolean PyTree mask (`True` for trainable real floats, `False` for frozen/non-float, `None`
  preserved).
- `decay_mask(model, *, min_ndim=2, decay_latent=True)` — Weight-decay PyTree mask for eligible arrays of rank at least
  `min_ndim`. Frozen data and grid parameters are excluded. Use `decay_latent=False` to exclude `FakeQuantized.weight`
  too. `None` is preserved.
- `partition(model, mask=None)` splits a model into complementary `(trainable, frozen)` PyTrees with `None`
  placeholders. The default is `trainable_mask(model)`. Supply a mask tree or a per-leaf predicate to override it.
- `combine(trainable, frozen, *rest)` takes the first non-`None` leaf at each position.
- `clip_latent(model, frozen=None, *, learned_margin_steps=0.5, return_metrics=False)` — Clip latent QAT weights to
  representable bounds and clamp learned scale and zero-point parameters. Static bounds round inward if the nearest
  endpoint would disable the clipped input gradient. Learned bounds allow a margin of at least two representable steps
  where the dtype permits.
- `quantizer_health(model, frozen=None, *, partition_axes=None, include_qarray=False) -> dict[str, Any]` — Pure-JAX
  JIT-safe global and per-leaf quantizer health metrics (`scale_min`, `scale_max`, `scale_at_eps_fraction`,
  `nonfinite_scale_count`, `saturation_fraction`), optionally inspecting `QArray` leaves when `include_qarray=True`.
  Dynamic quantizers have no persistent grid and are omitted. Global fractions weight eligible elements by count. Any
  NaN invalidates both extrema. Infinities remain extrema.
- `quantizer_health_host(model, frozen=None, *, include_qarray=False) -> dict[str, Any]` — Compute the same metrics for
  global arrays outside transforms. Batches up to 16 matching layouts at a time and transfers only report columns.
  Returns Python scalars.
- `quantized_codes(model, frozen=None) -> dict[str, Array]` — Deterministic code snapshot per quantized leaf. Uses
  nearest rounding for stochastic quantizers.
- `grid_flip_fraction(before, after, frozen=None, *, partition_axes=None) -> dict[str, Any]` — Global and per-leaf
  fraction of quantized elements that changed discrete grid codes between two snapshots.
- `quantization_snr(float_model, q_model) -> dict[str, dict[str, Array]]` — Returns FP32 `sqnr_db` and `rel_l2_error` at
  matching floating-reference and quantized paths. Power reductions use widened or scaled arithmetic for extreme FP32
  inputs. Identical nonzero signals give `+inf` dB. Two zero signals give 0 dB. Zero reference with nonzero error gives
  `-inf` dB. See
  [the metric definitions](../../designs/01-core-spine.md#33-semantic-roles-masks-clip_latent-and-jit-safe-telemetry).
- `tree_nbytes(tree, *, packed=False) -> int` — Total physical byte size across `QArray` (sizing `values` for the
  requested `packed` state or as stored for `None`, counting actual scales including `vmap`/`lax.scan`-stacked layers),
  `FakeQuantized`, quantizer nodes, plain arrays, abstract `ShapeDtypeStruct` templates, and typed JAX PRNG keys.

## Export Lowering (`lignax.export_ops`) *(Provisional)*

- `export_ops.dequantize_linear(codes, scale, zero_point, *, axis, block_size, out_dtype) -> Array` — Flat unpacked
  `DequantizeLinear` lowering boundary.
- `export_ops.quantize_dequantize_linear(x, scale, zero_point, *, qmin, qmax, code_dtype, axis, block_size, out_dtype=None, estimator=ste_clipped) -> Array`
  — Flat unpacked `QuantizeLinear` + `DequantizeLinear` lowering boundary.
- `export_ops.lowering_context(mode="default")` — Select `"default"`, `"plain_onnx"` or `"qdq"` for a fresh trace. See
  [Choose how to trace the model](../../how-to/storage-and-export.md#choose-how-to-trace-the-model).
- `export_ops.onnx_lowering_params(encoding, ndim, *, rounding="nearest", is_activation=False, scale_ndim=None)` —
  Returns `(eligible, axis, block_size, squeeze_axes)` for a weight or activation encoding. Actual operand shapes are
  checked separately at the call site.
- `export_ops.to_onnx_canonical_param(arr, encoding, squeeze_axes) -> Array` — Reshape keepdims scale/zero-point leaves
  to ONNX-canonical shapes.
- `export_ops.MIN_ONNX_OPSET: dict[str, int]` — Minimum ONNX opset per dtype or feature. Also verify the IR version and
  the target provider.

`"qdq"` requires a nearest grid with a single FP32 or E8M0 scale, a supported integer width (2, 4, 8, 16) or float
format, and `Tensor()` or `Channel` retaining one parameter axis. Only weights may use narrow integers or `Block`
without extra reductions. Lift nonempty frozen codes into the trace, unpack before conversion and freeze learned
activations. Dynamic activations require another mode. `"plain_onnx"` traces arithmetic, including dynamic and
noncanonical static grids. See
[the lowering contract](../../designs/01-core-spine.md#layer-4-provisional-export-seam-and-additive-extensions).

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
  `bounds_mismatch` and static `method`. Check `.valid` after a staged fit. It requires samples, no nonfinite
  observations, matching bounds and finite ordered extrema per slice.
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

- `ptq.InputStats` — PyTree with order-sensitive FP32 sums (`xxt` at `Precision.HIGHEST`, `x_sum`, `act_abs_sum`) and
  exact split-64-bit counts (`sample_count`, `nonfinite_count`).
  - `InputStats.observe(x, *, valid_mask=None) -> InputStats` (`valid_mask.shape == x.shape[:-1]`)
  - `InputStats.merge(a, b) -> InputStats` / `InputStats.merge_host(stats_seq) -> InputStats`
  - `.hessian() -> Array`, `.mean() -> Array`, `.act_abs_mean() -> Array`
- `ptq.CholeskyStatus` /
  `ptq.damped_cholesky(h, *, percdamp=0.01, adaptive_damping=True, max_damp_retries=6) -> tuple[Array, CholeskyStatus]`
  — Dead-column-decoupled, adaptively damped lower Cholesky factorization.
- `ptq.HessianFactor` /
  `ptq.factor_hessian(h_or_stats, *, percdamp=0.01, adaptive_damping=True, max_damp_retries=6, actorder=False, perm=None, keep_root=False) -> HessianFactor`
  — Reusable single reversed-Cholesky inverse factor `U` ($U^\top U = H_{\text{damped}}^{-1}$, carrying
  `(u_inv, perm, inv_perm, dead_mask, status)` and static `is_permuted`). `keep_root=True` also retains `root = U⁻¹` for
  whitening, as in CLoQ. `root @ root.T` recovers the damped Hessian in permuted coordinates with dead columns
  decoupled. The default saves one square matrix.
- `ptq.GPTQDiagnostics` /
  `ptq.gptq(weight, hessian, spec_or_encoding, *, block_size=128, percdamp=None, actorder=None, perm=None, dynamic_groups=False, adaptive_damping=None, scale=None, zero_point=None, global_scale=None, compute_dtype=None, return_info=False) -> QArray | tuple[QArray, GPTQDiagnostics]`
  — 2D left-looking static-`lax.scan` GPTQ solver with transient GSPMD TP resharding.
- `ptq.fold_weight_2d(weight, encoding, *, out_axis=0)`,
  `ptq.unfold_qarray_nd(qarray, orig_shape, orig_encoding, *, out_axis=0)`,
  `ptq.gptq_conv(weight, hessian, spec_or_encoding, *, out_axis=0, **gptq_kwargs)` — Explicit N-D Conv GPTQ adapters.
- `ptq.GridBrackets`,
  `ptq.grid_brackets(x, encoding_or_spec, *, scale=None, zero_point=None, global_scale=None) -> GridBrackets`,
  `ptq.rectified_sigmoid(v_param, *, gamma=-0.1, zeta=1.1) -> Array`,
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
  multi-budget MILP via lazy `scipy.optimize.milp` (requires `pip install 'lignax[milp]>=0.3,<0.4'`). Checks the
  original budgets and reports the residual gap in original loss units.
- `allocate.bisect_budget(table, eval_fn, *, cost_key="storage_bits", allocator="lp_hull", max_evals=12, rel_tol=1e-3, min_budget=None, max_budget=None, secondary_budgets=None, **allocator_kwargs) -> AllocationResult`
  — Binary search for the smallest tested passing budget, subject to the evaluation cap, tolerance and the assumption
  that `eval_fn(result)` is monotone. Repeated assignments reuse the cached evaluation.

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
  - `compute.Policy(fprop, grad_lhs, grad_rhs, *, pad_contracting=True, qarray_bwd="error", backward_from_forward=False)`
    — Hardware-agnostic policy with `.requires_key`,
    `.with_high_precision(*, fprop=False, grad_lhs=False, grad_rhs=False)`, `.to_dict()`, `.from_dict(d)`, `.to_json()`,
    `.from_json(payload)` and `.fingerprint()`. Setting `backward_from_forward=True` transposes decoded forward operands
    for quantized backward products. This requires deterministic forward casts without a forward rotation and emits a
    version 2 descriptor. Version 1 descriptors retain independent backward casts. For a frozen operand whose scales
    cannot be transposed, `qarray_bwd="dequantize_hp"` permits the affected backward product to run in high precision.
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
  - *Normative:* `presets.fp8_tensorwise`, `presets.fp8_rowwise`, `presets.mxfp8`, `presets.mxfp8_hybrid`,
    `presets.nvfp4`.
  - *Provisional:* `presets.mxfp4`, `presets.nvfp4_four_over_six`, `presets.nvfp4_quartet_ii`.
  - `mxfp8` uses E4M3 throughout. `mxfp8_hybrid` uses E5M2 for incoming gradients. Both use a ceiling scale over blocks
    of 32. `nvfp4_quartet_ii` uses `backward_from_forward=True`. See the
    [compute guide](../../how-to/low-precision-compute.md) for training examples, policy serialization and hardware
    support.

## Exceptions

- `LignaxError(Exception)` — Base exception class for Lignax.
- `PartitionedNodeError(LignaxError, TypeError)` — Raised when a Lignax PyTree node is missing an expected dynamic child
  (`path`, `node_type`, `missing_fields`).
- `PlanCompatibilityError(LignaxError, ValueError)` — Raised by `verify_plan_compatibility` on model or checkpoint
  manifest mismatches (`missing_paths`, `invalid_dtype_paths`, `shape_errors`, `fingerprint_mismatch`).
- `ComputeCompatibilityError(LignaxError, ValueError)` — Raised by `lignax.compute` on fail-closed policy, operand, or
  `require_hardware=True` incompatibilities (`backend`, `gemm`, `reason`).
