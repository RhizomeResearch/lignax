# Plans, Lifecycle, and QAT

This guide covers declarative quantization plans, dry-run auditing, model lifecycle transforms, optimizer integration,
training hygiene, telemetry, and scanned/sharded stochastic rounding.

## Authoring a `QuantPlan`

A `QuantPlan` assigns `QSpec` policies to floating-point leaves of any JAX PyTree using ordered **first-match-wins**
`Rule`s plus an optional `default`:

```python
import lignax

plan = lignax.QuantPlan(
    rules=[
        lignax.Rule(pattern="embed.*", skip=True),
        lignax.Rule(pattern="**.bias", skip=True),
        lignax.Rule(pattern="head.weight", spec=lignax.presets.w8_per_channel),
        lignax.Rule(min_ndim=2, min_size=1024, spec=lignax.presets.w4_per_channel),
    ],
    default=None,
)
```

### `Rule` Selection Fields

Every populated field on a `Rule` combines by logical **AND**:

| Field                   | Type                                 | Behavior                                                                                                                  |
| ----------------------- | ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------- |
| `pattern`               | `str \| None`                        | Segment-aware glob over canonical leaf paths (`*` = 1 segment, `**` = 0+ segments, intra-segment `fnmatch`).              |
| `type_qualname`         | `str \| None`                        | Matches if any enclosing PyTree ancestor's MRO contains `"{module}.{qualname}"`.                                          |
| `type_cls`              | `type \| None`                       | Matches if any enclosing ancestor satisfies `isinstance(anc, type_cls)`. Serializes as `type_qualname`.                   |
| `min_ndim` / `max_ndim` | `int \| None`                        | Inclusive rank bounds (`len(shape)`).                                                                                     |
| `min_size`              | `int \| None`                        | Inclusive minimum element count (`math.prod(shape)`).                                                                     |
| `predicate`             | `LeafPredicate \| None`              | Composable declarative AST: `Pattern`, `TypeQualname`, `MinNdim`, `MaxNdim`, `MinSize`, `And`, `Or`, `Not`.               |
| `where`                 | `Callable[[str, Any], bool] \| None` | Python escape hatch receiving `(canonical_path, leaf)`. Not JSON-serializable.                                            |
| `spec` / `skip`         | `QSpec \| None` / `bool`             | **Exactly one** of `spec=...` or `skip=True` must be set.                                                                 |
| `allow_empty`           | `bool`                               | Defaults to `False`. When `False`, `compile_plan`/`prepare`/`apply_plan` raise `ValueError` if the rule wins zero leaves. |

Key matching rules:

- **Non-float leaves are skipped automatically:** integers, booleans, PRNG keys, strings, `None`, `float8_e8m0fnu`, and
  standalone `Quantizer` nodes are ignored by plan matching.
- **No silent double-quantization:** existing `FakeQuantized` or `QArray` leaves raise `ValueError` if matched by a
  non-skip rule or `default`. Match them with `Rule(..., skip=True)` or leave them unmatched (`default=None`).
- **Canonical path encoding:** PyTree key paths are joined by `.` with literal `.` and `\` escaped (`\.`, `\\`). Integer
  `DictKey`s use `\i<n>`; ambiguous string `DictKey`s (empty, digits, or prefixed with `#`, `\s`, `\i`) use `\s<key>`;
  `FlattenedIndexKey` uses `#<idx>`.
- **Serialization:** `QuantPlan.to_dict()` and `QuantPlan.from_dict(d)` round-trip declarative plans
  (`schema_version: 1`). Plans using `where=` or custom range/gradient estimators raise `TypeError` when serialized.

## Auditing with `explain`

Run `lignax.explain(model, plan, *, check_values=False)` before training to inspect coverage, savings, and all errors in
one zero-allocation pass (works on concrete models or abstract `jax.eval_shape` / `ShapeDtypeStruct` trees):

```python
report = lignax.explain(model, plan, check_values=True)
print(report)
```

`PlanReport` fields:

- `matched`: `dict[path, (rule_idx_or_None, Encoding, nominal_bits, physical_bits)]`
- `dead_rules`: indices of rules that won zero leaves
- `shadowed_rules`: `(rule_idx, shadowing_rule_idx)` pairs for rules that matched leaves only after an earlier rule won
- `skipped_non_float`: canonical paths of skipped non-float leaves
- `shape_errors`: `dict[path, message]` collecting every divisibility or double-quantization error
- `zero_leaf_warnings`: paths of non-empty concrete matched leaves whose values are all zero (only when
  `check_values=True`)
- `baseline_bits`, `quantized_bits`, `savings_ratio`: aggregate bit accounting using packed storage sizes

## `PlanManifest` and `apply_plan`

A `PlanManifest` is the compiled, schema-versioned record of which leaf paths are quantized, their `Encoding`,
`logical_shape`, and `compute_dtype`:

```python
# Compile from a float model (or abstract jax.eval_shape tree) + QuantPlan
manifest = lignax.compile_plan(model, plan, compute_dtype="bfloat16")

# Or extract directly from an already-converted model holding QArray leaves
manifest_from_q = lignax.extract_manifest(q_model)

# JSON persistence and canonical sha256 fingerprint (excludes lignax_version)
payload = manifest.to_json()
loaded = lignax.PlanManifest.from_json(payload)
fp = loaded.fingerprint()  # "sha256:..."

# Validate an abstract model (and optional checkpoint manifest) before loading weights
lignax.verify_plan_compatibility(abstract_model, manifest, checkpoint_manifest=loaded)
```

`verify_plan_compatibility` raises `PlanCompatibilityError` containing structured diagnostics (`missing_paths`,
`invalid_dtype_paths`, `shape_errors`, `fingerprint_mismatch`).

For custom per-leaf transforms (such as building custom calibration or PTQ passes), use
`lignax.apply_plan(model, plan_or_manifest, leaf_fn)` where `leaf_fn(path, leaf, spec_or_entry)` is invoked on each
matched float leaf.

## Quantizer Nodes and `FakeQuantized`

Lignax provides three non-nullable quantizer PyTree nodes and the `FakeQuantized` weight wrapper:

- **`DynamicQuantizer(spec)`** — Stateless; computes dynamic scales (`absmax`, `minmax`, or custom) on every call.
- **`StaticQuantizer.from_parts(scale, spec, *, zero_point=None, global_scale=None, target_shape=None)`** — Frozen
  calibrated quantizer holding fixed scale leaves (for PTQ / calibrated activation sites).
- **`LearnedQuantizer.init(spec, example)`** — Trainable LSQ / LSQ+ quantizer parameterizing the effective scale as
  `s = stop_gradient(base_scale) * max(raw_scale, eps)` with `raw_scale` initialized to `1.0` and an inward-passing STE
  at `eps`. When asymmetric, also learns `raw_zero_point` normalized to `[0, 1]` with a two-sided box STE. Supports LSQ
  gradient scaling (`grad_scale="lsq"`) or a constant float factor.
- **`FakeQuantized(weight, quantizer, compute_dtype=...)`** — Pairs a latent master weight (e.g. `float32`) with a
  quantizer and target `compute_dtype` (e.g. `"bfloat16"`).

### Structural Safeguards

- **No silent arithmetic:** `FakeQuantized` and `QArray` do not implement `__jax_array__` and reject `__array__` and
  arithmetic operators (`+`, `-`, `*`, `@`, `/`, unary `-`) with a `TypeError` directing callers to `lignax.resolve()`
  or `.dequantize()`.
- **Whole-Node Integrity:** Numerical and lifecycle operations verify that no expected dynamic child has been replaced
  by `None` (for example after `eqx.partition`), raising `PartitionedNodeError` with the exact node path and missing
  fields. Always pass the *combined* model to `resolve`, `convert`, `strip`, `clip_latent`, `quantizer_health`, and
  `quantization_snr`.

## Lifecycle Transforms and Zero-Allocation Templates

| Operation                                                                         | Input                                            | Output                                    | Notes                                                                                                                         |
| --------------------------------------------------------------------------------- | ------------------------------------------------ | ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `prepare(model, plan, *, compute_dtype=None)`                                     | Float model + `QuantPlan`                        | Model with `FakeQuantized` leaves         | Rejects `range=fixed` (reserved for `StaticQuantizer`).                                                                       |
| `resolve(subtree, *, key=None, layer_index=None, partition_axes=None, prefix="")` | Model or sub-module (`FakeQuantized` / `QArray`) | Floating-point weights in `compute_dtype` | Requires `key=` if any `FakeQuantized` leaf uses stochastic rounding; `prefix` prepends the root path for per-layer wrappers. |
| `convert(model, *, key=None, layer_index=None, partition_axes=None)`              | Prepared model                                   | Model with live unpacked `QArray` leaves  | Preserves `compute_dtype`; stochastic leaves fall back to `"nearest"` if `key=None`.                                          |
| `strip(model)`                                                                    | Prepared model                                   | Original latent float weights             | Raises `TypeError` on `QArray` (use `resolve` or `.dequantize()` instead).                                                    |
| `with_compute_dtype(tree, compute_dtype)`                                         | Prepared or converted model                      | Model with updated `compute_dtype`        | Updates `QArray` and `FakeQuantized` `compute_dtype` only; leaves unquantized arrays untouched.                               |
| `prepared_template(abstract_model, plan, *, compute_dtype=None)`                  | Abstract float tree                              | Abstract `FakeQuantized` template         | Zero device bytes (memoized `jax.eval_shape`).                                                                                |
| `converted_template(abstract_model, manifest, *, packed=False)`                   | Abstract float tree + `PlanManifest`             | Abstract `QArray` template                | Pure-Python `Encoding.layout`; zero device bytes.                                                                             |

**Scoped resolution for memory efficiency:** Call `lignax.resolve(block)` inside each layer or `jax.checkpoint` /
`lax.scan` body rather than once at the top of a full model forward pass. That keeps base weights compressed in memory
and rematerializes dequantized weights one block at a time.

## Semantic Roles and Optimizer Masks

JAX considers `float8_*` arrays inexact, and multi-axis `keepdims` scales have rank `>= 2`. Naive trainability or
weight-decay filters therefore risk training frozen `QArray` leaves or decaying quantization scales.

Lignax assigns every child leaf of its PyTree nodes one of four plain-string roles (also importable via
`from lignax.roles import ROLE_LATENT_WEIGHT, ROLE_QUANT_SCALE, ROLE_QUANT_ZERO_POINT, ROLE_QUANT_FROZEN`):

| Role String          | Assigned To                                                    | `trainable_mask`    | `decay_mask`                 |
| -------------------- | -------------------------------------------------------------- | ------------------- | ---------------------------- |
| `"latent_weight"`    | `FakeQuantized.weight`                                         | `True` (real float) | `True` if `ndim >= min_ndim` |
| `"quant.scale"`      | `LearnedQuantizer.raw_scale`                                   | `True` (real float) | `False`                      |
| `"quant.zero_point"` | `LearnedQuantizer.raw_zero_point`                              | `True` (real float) | `False`                      |
| `"quant.frozen"`     | `QArray.*`, `StaticQuantizer.*`, `LearnedQuantizer.base_scale` | `False`             | `False`                      |

Helper functions:

- `lignax.leaf_roles(node)` — Direct `{field_name: role}` dict for a single Lignax node.
- `lignax.roles(model)` — Tree matching `model`'s structure with role strings (or `None` for non-Lignax leaves).
- `lignax.trainable_mask(model)` — Boolean mask (`True` for trainable real floats, `False` for frozen/non-float leaves).
- `lignax.decay_mask(model, *, min_ndim=2)` — Weight-decay mask (`False` for all quantization leaves and leaves with
  `ndim < min_ndim`).

`roles`, `trainable_mask`, and `decay_mask` are **exempt from Whole-Node Integrity**: they preserve `None` children and
stateless nodes (`DynamicQuantizer`) unchanged, so they work directly on partitioned trainable slices (e.g. Equinox +
Optax):

```python
# Sketch with Equinox + Optax (neither is a dependency of Lignax)
params, static = eqx.partition(qat_model, lignax.trainable_mask(qat_model))
optimizer = optax.adamw(learning_rate=1e-4, weight_decay=0.01, mask=lignax.decay_mask(params))
```

To assign a separate learning rate to `"quant.scale"` / `"quant.zero_point"`, build an Optax `multi_transform` label
tree from `lignax.roles(params)`.

## Hygiene and Telemetry

### Latent-Weight Clipping (`clip_latent`)

During QAT, optimizer updates (and momentum) can push latent master weights outside the quantizer's representable range
where clipped STE gradients vanish. Call `lignax.clip_latent` on the **combined** model after each optimizer step:

```python
qat_model, clip_metrics = lignax.clip_latent(
    qat_model,
    learned_margin_steps=0.5,
    return_metrics=True,
)
# clip_metrics == {"global_clipped_fraction": Array, "per_leaf": {path: Array, ...}}
```

Behavior by quantizer type:

- `DynamicQuantizer`: left unchanged.
- `StaticQuantizer`: clips `weight` strictly to `representable_range`.
- `LearnedQuantizer`: clamps `raw_scale >= eps` and `raw_zero_point` to `[0, 1]`, and clips `weight` to
  `[lo - delta_lo, hi + delta_hi]`, where `delta = max(learned_margin_steps * outer_step_width * scale, 2 * ulp)`. The
  ULP-floored margin keeps weights just outside the outer grid endpoints when needed so LSQ's scale-growth gradient
  stays alive.

### JIT-Safe Telemetry (`quantizer_health` & `quantization_snr`)

Both telemetry helpers are pure JAX with zero host synchronization and can run inside `@jax.jit`:

```python
health = lignax.quantizer_health(qat_model)
# Keys: "scale_min", "scale_max", "scale_at_eps_fraction",
#       "nonfinite_scale_count", "saturation_fraction", "per_leaf"

snr = lignax.quantization_snr(float_model, q_model)
# Per quantized path: {"sqnr_db": Array, "rel_l2_error": Array}
```

`quantizer_health` inspects both `FakeQuantized` and standalone `StaticQuantizer` / `LearnedQuantizer` nodes.
`quantization_snr` accepts either a prepared (`FakeQuantized`) or converted (`QArray`) model and evaluates stochastic
nodes deterministically using `"nearest"` rounding. Use `lignax.tree_nbytes(model, packed=False | True)` to inspect
total physical byte size across mixed float, `QArray`, `FakeQuantized`, and abstract template trees.

## Scanned Layers and Sharded Stochastic Rounding

When a model uses `rounding="stochastic"`, `resolve()` and `convert()` derive an independent, cross-process
deterministic PRNG key per leaf by folding the 64-bit `blake2b` digest of the leaf's canonical path into `key`:

- **`prefix` (`str = ""`, `resolve` only):** When resolving an extracted submodule (for example inside a per-layer
  rematerialization wrapper), pass the submodule's canonical root path prefix (e.g. `"blocks.0.qkv"`) so `blake2b` key
  derivation, callable `partition_axes(path, weight)` selectors, and diagnostics match top-level `resolve(model)`
  bit-for-bit.

- **`layer_index` (`int | Array | None`):** Pass the scan index (inside `lax.scan`) or block index (for unstacked
  rematerialized blocks) so every layer receives an independent rounding stream even when parameter paths repeat.

- **`partition_axes` (`tuple[str, ...] | Callable[[str, Any], tuple[str, ...]] | None`):** Inside `shard_map`, pass only
  the mesh axis names along which a parameter is sharded so `jax.lax.axis_index` decorrelates rounding noise across
  shards while keeping replicated devices bit-identical. Use a callable `(canonical_path, weight) -> tuple[str, ...]`
  when leaves in the same subtree have different sharding layouts (for example FSDP-sharded vs.
  tensor-parallel-replicated).

```python
# Inside a lax.scan body over stacked layers (layer_idx is a traced scalar int32)
resolved_layer = lignax.resolve(
    layer,
    key=step_key,
    layer_index=layer_idx,
    partition_axes=("fsdp",),
)
```
