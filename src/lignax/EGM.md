# `src/lignax/` Engineering Guide

This directory implements the pure-JAX Lignax quantization core spine specified in
[Design 01](../../docs/designs/01-core-spine.md). No module under `src/lignax/` may import Equinox, Flax, Optax, ONNX,
ONNX Runtime, or TensorRT.

## Runtime Import DAG and Stability Tiers

Runtime imports (excluding `if TYPE_CHECKING:` blocks) must strictly follow this 12-tier acyclic order. Higher tiers may
only import strictly lower tiers, and siblings within the same tier must never import one another (enforced by an AST
test in `tests/test_export_ops.py`):

1. `errors.py` (Layer 1, `Normative`) — `LignaxError`, `PartitionedNodeError`, `PlanCompatibilityError`, and
   `format_key_path`. Zero internal imports.
1. `rounding.py` (Layer 1, `Normative`) — `round_to`, `_hard_clip`, decoupled STE primitives, `_grad_scale`,
   `GradientEstimator`, `ste_clipped`, `ste_identity`.
1. `formats.py` (Layer 1 + Layer 4.2 `Provisional` extensions) — `Format` protocol, `IntFormat`, `FloatFormat`
   integer-ALU IEEE-754 oracle, `CodebookFormat` (`nf4`), lane/pad helpers, and bijective format registry.
1. `spec.py` (Layer 1 + Layer 4.2 `Provisional` extensions) — negative-from-right granularities (`Tensor`, `Channel`,
   `Block`, `Block2D`), blocked-view shape math, `ScaleLevel`, `Encoding`, pure-Python `Encoding.layout`,
   `storage_bits`, range descriptors, `QSpec`, and exact-type `aux_data` validation. Executes zero JAX array operations.
1. `presets.py` and `numerics.py` (Layer 1 + Layer 4.2 `Provisional` extensions) — built-in `QSpec` presets (including
   provisional `make_nf4`/`nf4`); pure float32 `representable_range`, dynamic `absmax`/`minmax`/MX/NVFP4 scale
   estimation, `fake_quant`, `quantize_raw`, and `dequantize`. Neither imports `export_ops` or Layer 2.
1. `export_ops.py` (Layer 4.1 `Provisional`, Import Slot 1.5) — flat unpacked `dequantize_linear`,
   `quantize_dequantize_linear`, thread-safe `ContextVar` `lowering_context`, `MIN_ONNX_OPSET`, and ONNX-canonical shape
   helpers.
1. `packing.py` (Layer 2, `Normative`) — LSB-first last-axis `uint8` sub-byte lane codecs (device `pack_values` /
   `unpack_values` and pure-NumPy host `pack_values_host` / `unpack_values_host` / `validate_codes_host`) and pure-JAX
   1-byte `ml_dtypes` `deserialise_filter_spec`.
1. `qarray.py` and `quantizer.py` (Layer 2, `Normative`) — `QArray`, `quantize`, `pack_tree`/`unpack_tree`, host-side
   `validate_sharding`; `DynamicQuantizer`, `StaticQuantizer`, `LearnedQuantizer`, `FakeQuantized`.
1. `paths.py` (Layer 3, `Normative`) — Meristax-aligned escaped dot-path codec, segment-aware glob matching,
   single-level recursive PyTree walker/rewriter, and 64-bit `blake2b` PRNG key derivation.
1. `plan.py`, `roles.py`, and `hygiene.py` (Layer 3, `Normative`) — `QuantPlan`, declarative predicates (with $O(1)$
   exact-path `Or` indexing), `PlanManifest` JSON and canonical sha256 fingerprints, `explain`, `compile_plan`,
   `extract_manifest`, `verify_plan_compatibility`, `apply_plan`; `leaf_roles`/`roles`/`trainable_mask`/`decay_mask`;
   `clip_latent`, `quantizer_health`, `quantization_snr`, `tree_nbytes`.
1. `lifecycle.py` (Layer 3, `Normative`) — `prepare`, scoped `resolve` (with `prefix=`), `convert`, strict `strip`,
   `with_compute_dtype`, pure-Python `converted_template`, and locally memoized `prepared_template`.
1. `__init__.py` — top-level public exports (including `packing`, `pack_values_host`, `unpack_values_host`,
   `validate_codes_host`, `tree_nbytes`, `with_compute_dtype`) and `__version__`.

Stability tiers are orthogonal to import order: Layers 1–3 are `Normative` (frozen schemas and wire contracts), while
`export_ops.py` (Layer 4.1) and the microscaling/codebook/odd-width extensions on `Encoding.scales` and `Format` (Layer
4.2) are `Provisional`.

## PyTree Node Invariants

Every Layer 2 PyTree node (`QArray`, `FakeQuantized`, `DynamicQuantizer`, `StaticQuantizer`, `LearnedQuantizer`) must
preserve all six contracts:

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

## Export Lowering Invariants

- Never decorate `export_ops.dequantize_linear` or `export_ops.quantize_dequantize_linear` with `@jax.jit` at import
  time; JIT compilation caches jaxprs without keying on `ContextVar` state or monkey-patched module attributes.
- Layer 2 callers (`QArray.dequantize`, `StaticQuantizer.__call__`) must invoke `export_ops.dequantize_linear` and
  `export_ops.quantize_dequantize_linear` via module-attribute lookup (`export_ops.<fn>`) rather than by-value imports.
- Layer 1 `numerics.fake_quant` must never import or call `export_ops`, keeping the integer-ALU FP8/FP4 oracle active
  during training regardless of export hooks.

## JAX and XLA Pitfalls

- `quantize_raw` encodes codebook indices directly. The static binary search compares distances in float32, breaks
  nearest ties by even index, and encodes NaNs as the nearest representation of zero for every rounding mode.

- `float8_e8m0fnu` code `0x00` ($2^{-127}$) converts to a float32 subnormal whose arithmetic ops flush to `0.0` on XLA
  CPU worker threads (`MXCSR DAZ=1, FTZ=1`) even under `--xla_cpu_enable_fast_math=false`. In `mode="default"`, decode
  `float8_e8m0fnu` scales through normal float32 exponent splits (`numerics._decode_e8m0_scale_parts`, wrapped in
  unit-tangent `_mul_primal_only` during `fake_quant`) and reduce single-level `float8_e8m0fnu` min/max in `uint8` code
  order per leaf plus IEEE-754 integer order across multi-leaf models (`hygiene.quantizer_health`), without emitting
  `bitcast_convert_type` on `float32` or `float8_e4m3fn` scales (or on `float8_e8m0fnu` under
  `export_ops.lowering_context(mode="plain_onnx")`, which guards flushed-zero scales via `jnp.where` instead).

- `jax.tree_util.treedef_is_leaf(td)` checks `td.num_nodes == 1`, returning `True` for 0-child containers (`{}`, `[]`,
  `()`, and empty custom PyTree nodes). Check `treedef == jax.tree_util.tree_structure(0)` (and `node is None`) instead.

- `jnp.dtype(None)` resolves to `float64`, `jnp.issubdtype(jnp.dtype("float8_e8m0fnu"), jnp.floating)` is `True`, and
  calling `jnp.dtype(x.dtype)` / `np.dtype(x.dtype)` on typed JAX PRNG keys (`jax.dtypes.prng_key`, e.g. `key<fry>`)
  raises `TypeError`. Reuse `rounding._is_real_float_dtype` / `_check_real_floating` (and `paths._is_real_float_leaf` in
  Layer 3) to reject `None` and `float8_e8m0fnu` on real-float paths without calling `jnp.dtype(x.dtype)` /
  `np.dtype(x.dtype)` on arbitrary leaves.
