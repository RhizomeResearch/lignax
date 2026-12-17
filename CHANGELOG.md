# Changelog

All notable changes to Lignax are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and Lignax adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-17

### Added

- **Pure-JAX low-precision compute subsystem (`lignax.compute`, PEP 562 lazy subpackage):**
  - Canonical `(B_flat, Free, Contracting)` 3-GEMM engine (`compute.linear`, `compute.dot_general`, and strict 2-operand
    `compute.einsum`) with deterministic two-backend dispatch (`backend="native" | "emulated"`, zero silent fallback)
    routing natively to XLA FP8 (`cublasLt`) and Blackwell block-scaled GEMMs (`jax.nn.scaled_matmul` -> cuDNN).
  - Hardware-agnostic, `validate_aux_data_object`-safe, strict-JSON-serializable (`schema_version=1`, `.fingerprint()`)
    3-GEMM descriptors: `Policy` (`.requires_key`, `.with_high_precision`, keyword-only `pad_contracting` and
    `qarray_bwd="error" | "dequantize_hp"`), `GemmSpec`, `HIGH_PRECISION` / `HighPrecisionPass`, `RHTConfig` (local
    power-of-2 contracting-axis Sylvester Random Hadamard Transform with bit-exact `±1` sign folding), and 4-role
    `ShardAxes` (`data_parallel`, `column_parallel`, `row_parallel`).
  - Extensible `OperandQuantizer` protocol and `QuantizeContext` (clamped native RTN fast path + unconditional
    decode-only `optimization_barrier` cast-elision protection), backing `QSpecQuantizer` and *Provisional*
    `FourOverSixQuantizer` (`arXiv:2512.02010`) and `MsEdenQuantizer` (`Quartet II`, `arXiv:2601.22813`).
  - Built-in `lignax.compute.presets`: *Normative* `fp8_tensorwise`, `fp8_rowwise`, `mxfp8`, `nvfp4`
    (`arXiv:2509.25149`), and *Provisional* `mxfp4`, `nvfp4_four_over_six`, `nvfp4_quartet_ii`.
  - Unified reverse-mode `@jax.custom_jvp` + batch-coalescing primitives (`vmap_axes="coalesce" | "independent"`):
    coalesces unmapped-`rhs` `grad(vmap(checkpoint(f)))` into single hardware GEMMs with per-example `(B, 1, 1)` outer
    scales and zero `(B, N, K)` FP32 `wgrad` buffers, preserves exact per-example `vmap(grad(f))` gradients, skips
    unperturbed backward passes via `SymbolicZero` tangents (zero `float8_e8m0fnu`/`int4` cotangent errors for frozen
    `QArray`s), widens sub-byte residuals to whole bytes for CUDA `lax.scan`, and supports `AxisType.Explicit` meshes
    via `out_sharding=` / `jax.sharding.auto_axes`.
  - Lazy, memoized `capabilities()` probes (running safely inside `@jax.jit` via `jax.ensure_compile_time_eval()`, never
    invoked on default `require_hardware=False` traces), pure-Python zero-probe `explain_policy()` (`PolicyExplanation`,
    `GemmExplanation`), and structured `ComputeCompatibilityError(LignaxError, ValueError)` exported from top-level
    `lignax`.
- **Core spine & calibration updates (`lignax.spec`, `lignax.numerics`, `lignax.rounding`, `lignax.calibrate`):**
  - `AbsMax(e8m0_rounding="floor" | "ceil")` with DAZ/FTZ-immune pure-`uint32` E8M0 `"ceil"` scale extraction (keeping
    storage presets and `v0.1.x` JSON byte-identical on `"floor"`), threaded through `numerics.scales_from_range`,
    `StaticQuantizer.from_range`, and `calibrate.{estimate_scales, minmax, percentile}`, plus direct E8M0 candidate
    scale-code sweeps in `calibrate.mse`.
  - Internal Tier-1 shape-cached 12-round Weyl-premixed pure-`uint32` Threefry-2x32-12 stochastic bit generator
    eliminating multi-layer GPU `jax.random.bits` `HorizontalInputFusion` HBM spikes while supporting
    `AxisType.Explicit` `out_sharding` propagation across `round_to`, `FloatFormat`, and `CodebookFormat`.
  - Promoted microscaling schema slots (`Block2D`, `float8_e8m0fnu`, `float8_e4m3fn`, two-level `Encoding.scales`) from
    *Provisional* to *Normative*.

### Changed

- Raised minimum JAX dependency from `jax>=0.11.1` to `jax>=0.11.2` (resolving `0.11.1`'s `vmap(scaled_matmul)`
  `AssertionError`).

## [0.2.0] - 2026-12-14

### Added

- **Single-pass outlier-safe range calibration (`lignax.calibrate`, PEP 562 lazy submodule):**
  - Dual-layout `Histogram` PyTree (`"log_linear"` default with `2,305` monotonic signed IEEE-754 bins and fused
    parallel zero-bin extraction; `"linear"` with concrete or traced `linear_bounds` and `bounds_mismatch` detection)
    backed by split-`uint32` 64-bit counters (`observe`, `merge`, pure-NumPy `merge_host`, `counts_u64`).
  - `estimate_scales`, `minmax`, `percentile` (with folded `|x|` survival bisection on asymmetric linear histograms),
    and constant-memory `lax.scan` format-exact `mse` across all formats and scale dtypes (`float32`, `float8_e8m0fnu`,
    `float8_e4m3fn`, two-level `nvfp4`/`nf4`), returning `CalibratedParams` + `RangeDiagnostics` with
    `.to_static_quantizer`, `.to_learned_quantizer`, and `.quantize` bridges.
- **Second-order matrix PTQ and soft-rounding (`lignax.ptq`, PEP 562 lazy submodule):**
  - `InputStats` running-sum monoid (`Precision.HIGHEST` `xxt`, `x_sum`, `act_abs_sum`, 64-bit counts), dead-column-safe
    `damped_cholesky` (`CholeskyStatus`), and single reversed-Cholesky `factor_hessian` (`HessianFactor`).
  - 2D left-looking static-`lax.scan` `gptq` (`GPTQDiagnostics`, `actorder`, `perm`, `dynamic_groups`, transient GSPMD
    TP column-to-row resharding) and explicit N-D Conv adapters (`fold_weight_2d`, `unfold_qarray_nd`, `gptq_conv`).
  - Stateless rectified-sigmoid soft-rounding primitives (`GridBrackets`, `grid_brackets`, `soft_round`,
    `soft_round_init` with zero-`NaN` VJP guards), float32 `asymmetric_weight_target` (`QEP` / `GPTAQ` completing-the-
    square drift pre-shift), *Provisional* single-leaf `magr` (Zhang et al., NeurIPS 2024 $\ell_\infty$ weight-magnitude
    reduction), and bounded-HBM group-scheduled `quantize_plan` (`LeafPTQReport`, `PTQReport`).
- **Key-agnostic mixed-precision bit allocation (`lignax.allocate`, PEP 562 lazy submodule & optional `lignax[milp]`):**
  - Versioned JSON-serializable `SensitivityTable` (`GroupSensitivity`, `CandidateScore`, `merge_groups`,
    `merge_samples`), strictly additive scorers (`score_sse`, `score_hessian_trace`, `score_fisher_diagonal`), and cost
    helpers (`candidate_storage_bits`, `budget_from_avg_bits`, `budget_from_bytes`).
  - Zero-SciPy Sinha-Zoltners `allocate_lp_hull` (exact continuous LP lower bound + full Pareto-nondominated slack
    fill), normalized lazy-SciPy `allocate_milp` (`scipy>=1.14.1` via `lignax[milp]`), `bisect_budget`, and
    `AllocationResult.to_quant_plan` (`AllocationReport`).
- **Core spine consolidations (`lignax.numerics`, `lignax.quantizer`, `lignax.paths`, `lignax.hygiene`, `lignax.roles`,
  `lignax.plan`):**
  - `numerics.scales_from_range` shared across `StaticQuantizer.from_range`, `LearnedQuantizer.from_range`, and
    `lignax.calibrate`; public `StaticQuantizer.validate_scale_structure` and `validate_node_integrity`
    (`lignax.validate_node_integrity` & `lignax.paths.validate_node_integrity`); `paths.escape_glob_path` alongside
    re-exported `numerics`, `paths` (`split_unescaped_dots`, `key_path_to_str`), and `spec`
    (`normalize_float_dtype_name`) submodules; frozen `v0.1.x` `to_dict()` / `PlanManifest` JSON byte-identity pinning;
    opt-in `QArray` telemetry via `quantizer_health(..., include_qarray=True)`; and zero-upward-import
    `_lignax_frozen_stat_node` role/plan fencing.

### Fixed

- Updated `export_ops.MIN_ONNX_OPSET["float8_e8m0fnu"]` from `23` to `24` to match ONNX opset 24's `FLOAT8E8M0` scale
  support.

## [0.1.2] - 2026-12-14

### Added

- **Activation presets and standalone quantizer lifecycle (`lignax.presets`, `lignax.quantizer`, `lignax.lifecycle`):**
  - Full-range 8-bit activation presets `a8_dynamic_per_token`, `a8_static_per_tensor`, and `a8_learned_per_tensor`.
  - `StaticQuantizer.from_range`, `LearnedQuantizer.from_range`, canonical 0D `()` scales for standalone `Tensor()`
    quantizers, `LearnedQuantizer.__call__(..., n_group=...)`, and standalone `LearnedQuantizer -> StaticQuantizer`
    conversion in `convert()`.
- **ONNX `Q/DQ` lowering primitives (`lignax.export_ops`):**
  - `lowering_context(mode="default" | "plain_onnx" | "qdq")`, custom JAX primitives `dequantize_linear_p` and
    `quantize_dequantize_linear_p` with MLIR lowerings and `vmap` batchers, and symbolic batch dimension support.
- **Partitioned QAT hygiene and oscillation telemetry (`lignax.roles`, `lignax.hygiene`):**
  - `partition`, `combine`, `decay_mask(..., decay_latent=True)`, partitioned `clip_latent(model, frozen=None, ...)`,
    SPMD-aware `quantizer_health(model, frozen=None, *, partition_axes=None)`, `quantized_codes`, and
    `grid_flip_fraction`.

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
