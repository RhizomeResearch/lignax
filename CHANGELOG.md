# Changelog

All notable changes to Lignax are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and Lignax adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-12-11

### Added

- **Pure-NumPy host packing & code validation (`lignax.packing` & top-level `lignax`):**
  - `pack_values_host(values, fmt)` and `unpack_values_host(packed_values, fmt, pad_last, *, align_bytes=64)` for
    zero-JAX-dispatch, bounded-memory (`<= 1x` extra host bytes on pack via a single reusable scratch buffer; single
    64-byte-aligned output buffer on unpack) LSB-first sub-byte checkpoint I/O (bit-identical to device
    `pack_values`/`unpack_values`), failing closed on non-zero trailing padding bits.
  - `validate_codes_host(codes, fmt)` for pure-NumPy untrusted-code range validation across all bit widths (`2..16`) and
    `CodebookFormat` tables (returning in $O(1)$ on `FloatFormat`, full-range integer formats, and 256-level `uint8`
    codebooks, and rejecting dirty upper bits on narrow/odd sub-byte `ml_dtypes` and `uint4` codebooks).
  - Re-exported `lignax.packing` alongside `pack_values_host`, `unpack_values_host`, and `validate_codes_host` in
    `lignax.__all__` for PEP 561 typing compatibility.
- **NF4 presets (`lignax.presets`):**
  - Provisional `presets.make_nf4(block_size=64, *, two_level_scale=False)` and `presets.nf4` (`nf4` `CodebookFormat`
    with single-level `float32` block scales or two-level `float8_e4m3fn` + `float32` tensor scales).
- **Lifecycle, byte accounting, and plan matching (`lignax`):**
  - `tree_nbytes(tree, *, packed=False)` computing physical byte sizes across `QArray` (matching `QArray.nbytes`
    including `vmap`/`lax.scan`-stacked layers, with `values` sized for the requested `packed` state), `FakeQuantized`,
    quantizer nodes, plain arrays, abstract `ShapeDtypeStruct` templates, and typed JAX PRNG keys.
  - `resolve(..., prefix="")` prepending a canonical root-path prefix for per-submodule rematerialized stochastic key
    derivation, `partition_axes` selectors, and error diagnostics.
  - `with_compute_dtype(tree, compute_dtype)` updating `compute_dtype` across `QArray` and `FakeQuantized` leaves
    without recasting unquantized floating arrays.
  - Internal $O(1)$ `frozenset` exact-path fast-path in `Or` for literal `Pattern` children (preserving `QuantPlan`
    JSON, equality, and hashing).

## [0.1.0] - 2026-12-09

Initial public release of Lignax, a pure-JAX quantization library (`jax>=0.11.1`, `ml-dtypes>=0.5.0`) with zero runtime
dependencies on Equinox, Flax, Optax, ONNX, ONNX Runtime, or TensorRT.

### Added

- **Formats, encodings, and float32 numerics:**
  - `Format` protocol, `IntFormat` (`int2`/`int4`/`int8`/`int16`, `_narrow`, `uint*`, plus `"ternary"` alias for
    `int2_narrow`), `FloatFormat` (`fp8_e4m3fn`, `fp8_e5m2`, `fp4_e2m1fn`) with integer-ALU IEEE-754 `uint32` emulation,
    and bijective registry (`formats.get`, `list_formats`, `from_native_dtype`, `from_descriptor`, `register`).
  - Negative-from-right reduced-axis granularities (`Tensor`, `Channel`, `Block`, plus `per_channel_linear`,
    `per_channel_conv2d`, `per_token`) with `keepdims=True` scales invariant under `vmap` and stacked `lax.scan`.
  - Pure, JSON-serializable `Encoding` and `ScaleLevel` separated from runtime `QSpec` (`absmax`, `minmax`, `fixed`,
    `learned`, `CustomRangeEstimator`), pure-Python `Encoding.layout` and `storage_bits`, and built-in presets
    (`presets.w4_per_channel`, `w8_per_channel`, `a8_per_tensor`).
  - Float32 `round_to` (`"nearest"`, `"stochastic"`, `"floor"`), `ste_clipped` / `ste_identity`, `fake_quant`,
    `quantize`, `dequantize`, and `representable_range` with finite-input ONNX `"nearest"` parity and bit-exact
    `fake_quant == quantize.dequantize`.
- **Storage, packing, and QAT PyTree nodes:**
  - Frozen `@dataclass(frozen=True, eq=False)` PyTree nodes (`QArray`, `FakeQuantized`, `DynamicQuantizer`,
    `StaticQuantizer`, `LearnedQuantizer`) registered with `GetAttrKey`, plain-primitive `aux_data`, Whole-Node
    Integrity (`PartitionedNodeError`), and direct-operator guards.
  - Native `ml_dtypes` live `QArray` storage with explicit idempotent sub-byte `uint8` checkpoint packing (`pack`,
    `unpack`, `pack_tree`, `unpack_tree`), host-side `validate_sharding`, and pure-JAX `deserialise_filter_spec`
    handling all eight 1-byte `ml_dtypes` (`.npy` `<V1`/`<f1`).
- **Plans, lifecycle, roles, hygiene, and telemetry:**
  - First-match-wins `QuantPlan` and `Rule` with canonical escaped dot-paths, segment-aware globs, composable
    declarative predicates (`Pattern`, `TypeQualname`, `MinNdim`, `MaxNdim`, `MinSize`, `And`, `Or`, `Not`), single-pass
    zero-allocation `explain` (`PlanReport`), schema-versioned `PlanManifest` JSON with canonical `sha256` fingerprints
    (`compile_plan`, `extract_manifest`, `verify_plan_compatibility`, `PlanCompatibilityError`), and `apply_plan`.
  - Model lifecycle transforms (`prepare`, scoped `resolve`, `convert`, `strip`) with deterministic 64-bit `blake2b`
    per-leaf stochastic key derivation (`layer_index`, `partition_axes`), plus zero-allocation templates
    (`prepared_template`, `converted_template`).
  - Semantic roles and partition-safe optimizer masks (`leaf_roles`, `roles`, `trainable_mask`, `decay_mask`), ULP-safe
    `clip_latent`, and JIT-safe telemetry (`quantizer_health`, `quantization_snr`).
- **Provisional export seam and microscaling extensions:**
  - Flat unpacked `lignax.export_ops` lowering boundaries (`dequantize_linear`, `quantize_dequantize_linear`,
    `lowering_context` with trace hooks and `mode="plain_onnx"`, `onnx_lowering_params`, `to_onnx_canonical_param`,
    `MIN_ONNX_OPSET`).
  - Provisional `Block2D`, FP8 scale dtypes (`float8_e8m0fnu` with subnormal-safe decoding, `float8_e4m3fn`),
    microscaling presets (`presets.mxfp4`, `mxfp8`, `nvfp4`, `nvfp4_2d`), `CodebookFormat` (`nf4`), and odd integer bit
    widths (`int3`, `int5`–`int7`).
- **Documentation:** User guides, API reference, and development guide under `docs/` with a minimal landing-page
  `README.md`.
