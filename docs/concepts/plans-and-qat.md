# Plans, Lifecycle, and QAT

A `QuantPlan` selects which leaves to quantize. Use `explain` to check coverage and storage, `prepare` to start
quantization-aware training (QAT), and `convert` to freeze the result. Run the Python blocks below in order with JAX and
Lignax installed. The example uses a small PyTree to keep the numerical and optimizer choices visible. See the
[storage guide](../how-to/storage-and-export.md) for packed inference and ONNX export.

## Authoring a `QuantPlan`

Choose separate rules for the sensitive output projection and the large hidden weights. Earlier rules win. Here the
embedding and biases stay in their original representation, the head uses dynamically scaled 8-bit weights, and the
large matrix uses a learned 4-bit grid.

```python
from dataclasses import replace
import jax
import jax.numpy as jnp
import lignax

model = {
    "embed": {"weight": jax.random.normal(jax.random.key(0), (64, 32))},
    "body": {"weight": jax.random.normal(jax.random.key(1), (32, 32)), "bias": jnp.zeros(32)},
    "head": {"weight": jax.random.normal(jax.random.key(2), (4, 32)), "bias": jnp.zeros(4)},
}
plan = lignax.QuantPlan(
    rules=[
        lignax.Rule(pattern="embed.*", skip=True),
        lignax.Rule(pattern="**.bias", skip=True),
        lignax.Rule(pattern="head.weight", spec=lignax.presets.w8_per_channel),
        lignax.Rule(min_ndim=2, min_size=1024, spec=lignax.presets.w4_per_channel),
    ],
)
```

`QuantPlan()` has no rules and `default=None`. It leaves every unmatched weight alone. Passing `default=spec` applies
that policy to every eligible unmatched array, including small arrays and biases. Use `skip=True` to exempt selected
paths. A rule must win at least one leaf, even when it skips that leaf, unless you set `allow_empty=True`.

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

- **Non-float leaves are skipped automatically:** integers, booleans, PRNG keys, strings, `None`, `float8_e8m0fnu`,
  frozen statistical buffers and standalone quantizer nodes are ignored by plan matching.
- **No silent double-quantization:** existing `FakeQuantized` or `QArray` leaves raise `ValueError` if matched by a
  non-skip rule or `default`. Match them with `Rule(..., skip=True)` or leave them unmatched (`default=None`).
- **Canonical path encoding:** PyTree key paths are joined by `.` with literal `.` and `\` escaped (`\.`, `\\`). Integer
  `DictKey`s use `\i<n>`; ambiguous string `DictKey`s (empty, digits, or prefixed with `#`, `\s`, `\i`) use `\s<key>`;
  `FlattenedIndexKey` uses `#<idx>`.
- **Serialization:** `QuantPlan.to_dict()` and `QuantPlan.from_dict(d)` round-trip declarative plans
  (`schema_version: 1`). Plans using `where=` or custom range/gradient estimators raise `TypeError` when serialized.

## Auditing with `explain`

Inspect the report before compiling. The default audit with declarative rules only inspects tree structure, shapes and
dtypes. `check_values=True` also reads concrete matched arrays to find all-zero weights. It can synchronize a device.

```python
abstract_model = jax.eval_shape(lambda: model)
report = lignax.explain(abstract_model, plan)
assert set(report.matched) == {"body.weight", "head.weight"}
assert not report.shape_errors and not report.dead_rules
print(report)
```

- `matched` maps each selected float path to `(rule_index, encoding, nominal_bits, physical_bits)`. A match through
  `default` has index `None`. Physical bits include packed lane padding and scale metadata.
- `dead_rules` lists all rules with zero wins, including optional ones. A `shadowed_rules` pair names a zero-win rule
  with an isolated match and the lowest-index rule that beat it.
- `skipped_non_float` lists ineligible paths, including frozen calibration statistics. `shape_errors` covers unsupported
  layouts and attempts to requantize existing nodes. `zero_leaf_warnings` requires `check_values=True` and a nonempty
  concrete array.
- `savings_ratio` is `1 - quantized_bits / baseline_bits`, or zero for an empty baseline. Unchanged floats count at
  their original width. Existing `QArray` and `FakeQuantized` leaves count as packed storage on both sides. Unrelated
  non-float leaves are excluded. This estimates a converted representation. Measure a live training tree with
  `tree_nbytes` and profile peak memory separately.

## `PlanManifest` and `apply_plan`

A `PlanManifest` records the selected paths, logical shapes, storage encodings and compute dtypes. Keep the training
plan separately for the range estimator, rounding and gradient choices.

```python
manifest = lignax.compile_plan(abstract_model, plan, compute_dtype="bfloat16")
loaded = lignax.PlanManifest.from_json(manifest.to_json())
lignax.verify_plan_compatibility(abstract_model, manifest, checkpoint_manifest=loaded)
template = lignax.converted_template(abstract_model, loaded, packed=True)

qat_model = lignax.prepare(model, plan, compute_dtype="bfloat16")
q_model = lignax.convert(qat_model)
assert lignax.extract_manifest(q_model).fingerprint() == loaded.fingerprint()
assert lignax.tree_nbytes(template, packed=None) == lignax.tree_nbytes(q_model, packed=True)
```

The manifest's SHA-256 fingerprint excludes `lignax_version`. A compatible manifest describes storage and does not
authenticate the checkpoint contents. On a mismatch, `PlanCompatibilityError` exposes `missing_paths`,
`invalid_dtype_paths`, `shape_errors` and `fingerprint_mismatch`. The optional `compute_dtype` override applies to newly
selected floats. Existing quantized entries retain their own dtype.

For custom transforms, pass `leaf_fn(path, leaf, spec_or_entry)` to
`lignax.apply_plan(model, plan_or_manifest, leaf_fn)`. A plan supplies the winning `QSpec` and a manifest supplies a
`ManifestEntry`.

## Quantizer Nodes and `FakeQuantized`

- `DynamicQuantizer(spec)` recomputes scales from the current input. Built-in `absmax` uses a symmetric grid and
  `minmax` uses a zero-inclusive affine grid.
- `StaticQuantizer.from_parts(...)` accepts fixed scale buffers. For one-level encodings,
  `StaticQuantizer.from_range(r_min, r_max, spec)` computes the buffers from supplied bounds.
- `LearnedQuantizer.init(spec, example)` starts from observed ranges. Use
  `LearnedQuantizer.from_range(r_min, r_max, spec)` to supply a calibration result.
- `FakeQuantized` pairs a latent weight with one of these quantizers and a compute dtype. The latent dtype can stay FP32
  while `resolve` returns BF16.

### Learnable scales and asymmetric zero points

The default `presets.w4_per_channel` learns one scale per row with no gradient multiplier. A learned scale needs one
FP32 scale level. It uses a frozen initial scale and a trainable multiplier initialized to one. The multiplier is
bounded below by `spec.eps`. Very small configured floors also get a normal FP32 lower bound on the product. At a bound,
the reverse-mode rule passes updates back toward the interior.

For an asymmetric grid, Lignax learns a normalized zero point in `[0, 1]`. It maps that parameter into the integer code
range and rounds ties to even. This differs from the real-valued offset in [LSQ+](https://arxiv.org/abs/2004.09576). For
all-zero ranges the initial scale uses `zero_init_scale` (default `0.01`) divided by the positive maximum code for
symmetric grids or the full span for affine grids, subject to the scale floor. A learned all-zero affine range starts at
signed zero or the nearest-even unsigned midpoint.

```python
affine = lignax.QSpec(
    lignax.Encoding(lignax.IntFormat(4, signed=False), (lignax.ScaleLevel(lignax.Tensor(), symmetric=False),)),
    range=lignax.learned(grad_scale="lsq"),
)
samples = jnp.array([-2.0, -0.5, 0.25, 3.0])
activation = lignax.LearnedQuantizer.init(affine, samples)
frozen_activation = lignax.convert(activation)
assert jnp.array_equal(activation(samples), frozen_activation(samples))
```

`grad_scale="lsq"` is an opt-in multiplier for integer formats based on
[Learned Step Size Quantization](https://arxiv.org/abs/1902.08153). Both raw parameters receive
`1 / sqrt(n_group * qmax)`. A quantizer call infers the group size from concrete input and scale shapes. For symbolic
inputs, pass a positive integer `n_group` explicitly. Under `vmap` the inferred count is per call. For one tensor scale
shared across a batch, use `jax.vmap(lambda x: activation(x, n_group=batch.size))(batch)` to count all batch elements.
For several shared scales use the number of elements per scale. A positive constant factor is also accepted. Use
reverse-mode differentiation for these bounded parameters.

For paper comparisons, `grad_scale="lsq"` changes the multiplier only. At either clipping endpoint the default
`ste_clipped` passes the input gradient and gives zero scale gradient.
[LSQ equation 3](https://arxiv.org/pdf/1902.08153#page=3) uses the outer scale gradient there. See the
[derivative table](../designs/01-core-spine.md#13-grid-arithmetic-rounding-and-gradients). To experiment with a
different endpoint rule, supply a [custom estimator](formats-and-specs.md#rounding-modes-and-gradient-estimators)
through `QSpec(estimator=...)`. Custom estimators require a Python definition when rebuilding the spec.

### Structural Safeguards

`FakeQuantized` and `QArray` reject direct arithmetic. Use `resolve` for a floating view of a tree, `QArray.dequantize`
to decode one leaf or [`lignax.compute`](../how-to/low-precision-compute.md) for a compatible unpacked product.
Whole-node operations raise `PartitionedNodeError` with the offending path and missing children if passed an incomplete
partition. Recombine the tree or pass its complement to helpers that accept `frozen=`.

## Lifecycle Transforms and Zero-Allocation Templates

| Operation                                                                         | Input                                            | Output                                    | Notes                                                                                           |
| --------------------------------------------------------------------------------- | ------------------------------------------------ | ----------------------------------------- | ----------------------------------------------------------------------------------------------- |
| `prepare(model, plan, *, compute_dtype=None)`                                     | Float model + `QuantPlan`                        | Model with `FakeQuantized` leaves         | Rejects `range=fixed` (reserved for `StaticQuantizer`).                                         |
| `resolve(subtree, *, key=None, layer_index=None, partition_axes=None, prefix="")` | Model or sub-module (`FakeQuantized` / `QArray`) | Floating-point weights in `compute_dtype` | Requires `key=` for stochastic weights. `prefix` prepends the root path for per-layer wrappers. |
| `convert(model, *, key=None, layer_index=None, partition_axes=None)`              | Prepared model                                   | Model with live unpacked `QArray` leaves  | Preserves `compute_dtype`. Stochastic weights freeze with `"nearest"` if `key=None`.            |
| `strip(model)`                                                                    | Prepared model                                   | Original latent float weights             | Raises `TypeError` on `QArray` (use `resolve` or `.dequantize()` instead).                      |
| `with_compute_dtype(tree, compute_dtype)`                                         | Prepared or converted model                      | Model with updated `compute_dtype`        | Updates `QArray` and `FakeQuantized` `compute_dtype` only. Unquantized arrays stay unchanged.   |
| `prepared_template(abstract_model, plan, *, compute_dtype=None)`                  | Abstract float tree                              | Abstract `FakeQuantized` template         | Zero device bytes (memoized `jax.eval_shape`).                                                  |
| `converted_template(abstract_model, manifest, *, packed=False)`                   | Abstract float tree + `PlanManifest`             | Abstract `QArray` template                | Pure-Python `Encoding.layout` with zero device bytes.                                           |

A deterministic standalone `LearnedQuantizer` becomes a `StaticQuantizer` on conversion. Stochastic standalone learned
quantizers reject conversion, even with a key. Standalone dynamic quantizers remain dynamic. Calibrate them before
explicit Q/DQ export where required.

For a large model call `lignax.resolve(block)` inside a layer, `jax.checkpoint` or `lax.scan` body. This lets the
compiler rematerialize decoded weights locally. Inspect actual peak memory for the chosen workload.

## Semantic Roles and Optimizer Masks

JAX considers `float8_*` arrays inexact, and multi-axis `keepdims` scales have rank `>= 2`. Naive trainability or
weight-decay filters therefore risk training frozen `QArray` leaves or decaying quantization scales.

Lignax assigns its quantization leaves one of four plain-string roles (also importable via
`from lignax.roles import ROLE_LATENT_WEIGHT, ROLE_QUANT_SCALE, ROLE_QUANT_ZERO_POINT, ROLE_QUANT_FROZEN`):

| Role String          | Assigned To                                                                                | `trainable_mask`    | `decay_mask`                 |
| -------------------- | ------------------------------------------------------------------------------------------ | ------------------- | ---------------------------- |
| `"latent_weight"`    | `FakeQuantized.weight`                                                                     | `True` (real float) | `True` if `ndim >= min_ndim` |
| `"quant.scale"`      | `LearnedQuantizer.raw_scale`                                                               | `True` (real float) | `False`                      |
| `"quant.zero_point"` | `LearnedQuantizer.raw_zero_point`                                                          | `True` (real float) | `False`                      |
| `"quant.frozen"`     | `QArray.*`, `StaticQuantizer.*`, `LearnedQuantizer.base_scale`, frozen statistical buffers | `False`             | `False`                      |

Use the default `lignax.partition(qat_model)` to train floating parameters and the learned grid parameters. For an
explicit selection pass `mask=...` as a Boolean tree or leaf predicate. The split preserves `None` placeholders and
stateless nodes. `roles`, `trainable_mask` and `decay_mask` also work on the trainable slice.
`decay_mask(params, decay_latent=False)` excludes latent weights from decay as well. Pass a decay mask to Optax's
`adamw` or use the roles to assign separate learning rates.

Here is a minimal update without an optimizer dependency. Pass `frozen` to the loss so an accelerator can keep those
arrays as runtime inputs.

```python
params, frozen = lignax.partition(qat_model)
decay = lignax.decay_mask(params)
assert decay["body"]["weight"].weight
assert not decay["body"]["weight"].quantizer.raw_scale

def loss(params, frozen, x):
    m = lignax.resolve(lignax.combine(params, frozen))
    h = jax.nn.gelu(x @ m["body"]["weight"].T + m["body"]["bias"])
    y = h @ m["head"]["weight"].T + m["head"]["bias"]
    return jnp.mean(jnp.square(y.astype(jnp.float32)))

x = jax.random.normal(jax.random.key(3), (8, 32))
value, grads = jax.jit(jax.value_and_grad(loss))(params, frozen, x)
assert jnp.isfinite(value)
updated = jax.tree.map(lambda p, g: p - 1e-4 * g, params, grads)
```

## Hygiene and Telemetry

### Latent-Weight Clipping (`clip_latent`)

A clipped straight-through estimator stops passing weight gradients outside the grid. Optimizer momentum can leave
latent weights far past the endpoints. After the optimizer update, use `clip_latent` on the combined model or the
trainable partition with its complement. The partitioned form returns the updated trainable slice and leaves the frozen
slice untouched.

```python
updated, clip = lignax.clip_latent(updated, frozen=frozen, return_metrics=True)
trained = lignax.combine(updated, frozen)
assert 0 <= clip["global_clipped_fraction"] <= 1
```

- Dynamic quantizers are unchanged. Static quantizers clip to their representable bounds.
- Learned quantizers clamp `raw_scale` to at least `eps` and `raw_zero_point` into `[0, 1]`. Their latent weights can
  remain a little outside the grid so that the scale can grow. At each end the margin is the larger of
  `learned_margin_steps * outer_step_width * scale` (default `0.5` steps) and two outward units in the last place. The
  outer bounds stay finite in the weight dtype and FP32.
- `global_clipped_fraction` counts changed weights across eligible static and learned layers. `per_leaf` reports each
  layer's fraction. Changes to scale and zero-point parameters are excluded.

### JIT-Safe Telemetry (`quantizer_health` & `quantization_snr`)

```python
health = jax.jit(lignax.quantizer_health)(trained)
assert health["nonfinite_scale_count"] == 0
before = lignax.quantized_codes(qat_model)
flips = lignax.grid_flip_fraction(before, lignax.quantized_codes(trained))
assert 0 <= flips["global_flip_fraction"] <= 1

frozen_model = lignax.pack_tree(lignax.convert(trained))
snapshot = lignax.quantizer_health_host(frozen_model, include_qarray=True)
snr = jax.jit(lignax.quantization_snr)(lignax.strip(trained), frozen_model)
print(snapshot["per_leaf"]["body.weight"], snr["body.weight"])
```

Use `quantizer_health` inside JIT and `quantizer_health_host` for occasional reports on global arrays. The host variant
groups compatible layers, transfers report columns and returns Python numbers. Both accept `frozen=` and inspect static
and learned quantizers inside weight wrappers or as standalone nodes. They skip dynamic quantizers. Request
`include_qarray=True` for converted layers. In this example the prepared head uses dynamic scaling and appears only
after conversion.

| Metric                   | Interpretation                                                                                                                                                      |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scale_min`, `scale_max` | Extrema of effective scales, including any tensor multiplier. A NaN invalidates both extrema. Infinities remain visible.                                            |
| `nonfinite_scale_count`  | Number of nonfinite effective scales. Check this before interpreting saturation.                                                                                    |
| `scale_at_eps_fraction`  | Fraction of learned raw scale multipliers at or below `eps`.                                                                                                        |
| `saturation_fraction`    | Fraction of static or learned latent weights at or beyond the grid limits, or stored codes at the endpoints for included frozen tables. Padding lanes are excluded. |

Each fraction weights leaves by the number of eligible elements. An empty metric returns zero. `quantized_codes` takes
deterministic, unpacked snapshots. `grid_flip_fraction` requires matching paths, shapes and dtypes. A scale change alone
need not flip a code. Pass `partition_axes=("tp",)` to device health or flip reports inside a matching named-axis
transform to combine partial counts across shards.

`quantization_snr` compares each quantized leaf to a real floating-point array at the same path and shape. It uses FP32
reconstruction and nearest rounding for stochastic fake quantizers. A converted leaf retains its stored codes. The
relative error is `norm(x - reconstructed) / norm(x)` and SQNR is `-20 * log10(error)` in decibels. Exact nonzero
signals have positive infinite SQNR. Zero signal and zero noise yield zero for both metrics. A zero signal with nonzero
noise has infinite relative error and negative infinite SQNR. The
[design](../designs/01-core-spine.md#33-semantic-roles-masks-clip_latent-and-jit-safe-telemetry) explains how the
reductions handle extreme finite values.

`tree_nbytes(model, packed=None)` counts array bytes as stored. The default `packed=False` estimates unpacked code
storage and `packed=True` estimates packed storage. Neither includes compiler temporaries.

## Scanned Layers and Sharded Stochastic Rounding

For `rounding="stochastic"`, `resolve` requires a key. Pass a key to `convert` for a stochastic weight conversion or
omit it to freeze with nearest rounding. With a key, both functions fold in a 64-bit BLAKE2b digest of the canonical
path, followed by any requested layer and partition indices.

- With `resolve` use `prefix="blocks.0.qkv"` when resolving that submodule alone. Its relative paths then reproduce the
  whole model's leaf keys with the same step key and indices.
- Pass `layer_index` inside a scan or for sibling blocks that share relative parameter paths. The index separates their
  stochastic streams.
- For global arrays under `jax.jit` keep `partition_axes=None`. Within `shard_map` pass a tuple of names for axes that
  shard the parameter. Replicas should share the same draws. For mixed layouts, use a
  `(canonical_path, weight) -> tuple[str, ...]` selector.

The following scan gives each layer its own rounding stream while reusing one step key. For sharded execution, supply
`partition_axes` only inside a transform binding those axis names.

```python
stochastic = replace(lignax.presets.w8_per_channel, rounding="stochastic")
stack = {"weight": jax.random.normal(jax.random.key(4), (3, 8, 8))}
layers = lignax.prepare(stack, lignax.QuantPlan(default=stochastic))

@jax.jit
def run_stack(inputs, layers, key):
    def layer_fn(x, item):
        index, layer = item
        w = lignax.resolve(layer, key=key, layer_index=index, prefix="blocks")["weight"]
        return jnp.tanh(x @ w.T), None

    depth = layers["weight"].weight.shape[0]
    return jax.lax.scan(layer_fn, inputs, (jnp.arange(depth), layers))[0]

y = run_stack(jnp.ones((2, 8)), layers, jax.random.key(5))
assert y.shape == (2, 8)
```
