# Storage, Checkpoints, and Export

This guide covers `QArray` in-memory storage, sub-byte checkpoint packing, sharding validation, 1-byte `ml_dtypes`
deserialization, and the provisional `lignax.export_ops` ONNX lowering seam. Run the Python examples in order. The
checkpoint example uses the weight and packed model from the first two examples.

## `QArray` Storage Model

`QArray` is a frozen PyTree node holding quantized weight codes alongside scale metadata:

- **Dynamic PyTree children (`GetAttrKey`):**
  - `values`: live codes in `encoding.format.native_dtype` (e.g. `int4`, `int8`, `float8_e4m3fn`, `float4_e2m1fn`), or
    `uint8` when `packed=True`.
  - `scale`: inner scale array in `encoding.scales[0].scale_dtype`.
  - `zero_point`: present as a PyTree child **only** when `encoding.scales[0].symmetric is False` (stored in
    `encoding.format.native_dtype`).
  - `global_scale`: present as a PyTree child **only** when `len(encoding.scales) == 2` (two-level encodings such as
    NVFP4, stored in `float32`).
- **Static `aux_data`:** `(encoding, compute_dtype, packed, pad_last, unpacked_tail_shape)`.

Create a `QArray` with `lignax.quantize(x, spec)` or validate externally supplied arrays with `QArray.from_parts(...)`:

```python
import jax.numpy as jnp

import lignax
from lignax import formats

w = jnp.ones((8, 16), dtype=jnp.bfloat16)
w4_absmax = lignax.QSpec(
    encoding=lignax.Encoding(
        format=formats.get("int4_narrow"),
        scales=(lignax.ScaleLevel(lignax.per_channel_linear()),),
    ),
    range=lignax.absmax,
)
q = lignax.quantize(w, w4_absmax)

assert q.logical_shape == (8, 16)
assert q.nbytes == 8 * (16 + 4)  # 16 native codes and one FP32 scale per row
w_hat = q.dequantize()  # bfloat16
w_f32 = q.dequantize("float32")
```

`dequantize()` applies `jax.lax.stop_gradient` to every stored leaf. During fine-tuning, also exclude frozen weights
from optimizer state and weight decay with a
[trainable mask](../concepts/plans-and-qat.md#semantic-roles-and-optimizer-masks).

## Sub-Byte Checkpoint Packing

Use native `ml_dtypes` for general execution and ONNX export. Embedding lookup can keep a packed table on device. Before
writing a checkpoint to disk, pack sub-byte formats (`bits <= 4`) into dense `uint8` lanes. Each row spans the final
axis by default.

```python
q_model = {"weight": q}
packed_model = lignax.pack_tree(q_model)
live_model = lignax.unpack_tree(packed_model)
assert packed_model["weight"].nbytes == 8 * (8 + 4)
assert jnp.array_equal(live_model["weight"].dequantize(), w_hat)
```

Packing and unpacking are idempotent.

- **Lane layout:** LSB-first within a row (`lanes_per_byte`: 4 lanes/byte for 2-bit formats; 2 lanes/byte for 3-bit and
  4-bit formats).
- **Trailing padding.** Compute the row width as the product of the last `encoding.row_ndim` dimensions.
  `pad_last = (-width) % lanes_per_byte` records the number of zero lanes after each row. Packing multiple trailing axes
  also stores their original sizes for unpacking. For example, an INT4 tensor of shape `(8, 8, 1, 1)` with `row_ndim=3`
  needs no padding. With the default `row_ndim=1`, each row needs one extra lane.
- **No-op formats:** Formats with `bits >= 5` (e.g. `int8`, `fp8_e4m3fn`) and 0D scalars are left unchanged
  (`packed=False`, `pad_last=0`).
- **Auto-unpack on dequantize:** `q.dequantize()` automatically unpacks if `q.packed` is `True`, though keeping live
  models unpacked avoids redundant bit-unpacking work on every forward pass.

### Indexed lookup

`lignax.gather` selects rows of a frozen rank-two table, along with their original scale and zero-point groups. It
unpacks only the selected codes. Integer IDs of any shape give `(*ids.shape, width)` in the table's compute dtype.
Negative and out-of-vocabulary IDs produce NaN rows. Use a compute dtype with NaNs, such as BF16 or FP32. An FP4 table
is valid for storage, but `float4_e2m1fn` cannot be the result dtype. Validate wide integer IDs on the host before
passing them to JAX, or enable 64-bit support first. With 64-bit support disabled, an invalid 64-bit ID can narrow to a
valid index before the compiled check runs. To propagate a checked error under JIT, functionalize the check before
compiling.

```python
import jax
import jax.numpy as jnp
from jax.experimental import checkify

import lignax

weights = jnp.arange(35, dtype=jnp.float32).reshape(5, 7)
spec = lignax.QSpec(lignax.presets.w4_per_channel.encoding, lignax.absmax)
table = lignax.quantize(weights, spec, compute_dtype="bfloat16").pack()
ids = jnp.array([[3, 0, 3]])
rows = jax.jit(lignax.gather)(table, ids)
assert rows.shape == (1, 3, 7)
checked = checkify.checkify(lambda t, i: lignax.gather(t, i, mode="checked"))
err, result = jax.jit(checked)(table, ids)
err.throw()
assert lignax.tree_nbytes(table, packed=None) == 5 * (4 + 4)
```

Use `out_sharding=` for explicit placement of the result. Table leaves have stopped gradients. This operation requires
`row_ndim=1` and does not support ONNX lowering. Check the memory and communication cost of a sharded lookup on your
actual mesh.

### Convolution kernels and byte counts

Use `Encoding(..., row_ndim=3)` for a sub-byte OIHW kernel with a single scale per output channel. This flattens I, H
and W for storage only. An `(8, 9, 1, 1)` INT4 kernel then takes 40 code bytes and 32 FP32 scale bytes. Packing each
one-element final axis separately takes 72 code bytes. Only tensor scales or channel scales reducing the complete tail
are supported. Keep each packed row together when sharding.

```python
import jax.numpy as jnp
import numpy as np

import lignax

enc = lignax.Encoding(
    lignax.formats.get("int4"), (lignax.ScaleLevel(lignax.per_channel_conv2d()),), row_ndim=3
)
x = jnp.ones((8, 9, 1, 1), dtype=jnp.float32)
q_conv = lignax.quantize(x, lignax.QSpec(enc, lignax.absmax))
layout = enc.layout(x.shape, "float32", packed=True)
data, _, pad = lignax.pack_values_host(np.asarray(q_conv.values), enc.format, layout=layout)
lignax.validate_packed_values_host(data, enc.format, pad, layout=layout)
assert data.shape == (8, 5) and layout.nbytes == 72
assert lignax.unpack_values_host(data, enc.format, pad, layout=layout).shape == x.shape
```

Derive `layout` from the trusted logical shape and encoding. When constructing a packed `QArray.from_parts` directly,
pass both `pad_last=layout.pad_last` and `unpacked_tail_shape=layout.unpacked_tail_shape`. Use
`tree_nbytes(tree, packed=None)` for a mixed tree as stored, `packed=True` to project packed payload bytes and
`packed=False` (the default) to project native host bytes. File headers, aliasing and allocator overhead are separate.
XLA may already pack native sub-byte arrays on device.

### Pure-NumPy Host Packing & Untrusted-Code Validation

For streamed checkpoint I/O (such as `safetensors`) that must stay on host RAM without staging onto GPU 0 or triggering
per-shape XLA compilation, use the pure-NumPy host codecs exported from `lignax` and `lignax.packing`:

```python
import ml_dtypes
import numpy as np

import lignax
from lignax import formats

fmt = formats.get("int4_narrow")
values_np = np.array([[-7, 0, 7]], dtype=ml_dtypes.int4)
layout = lignax.presets.w4_per_channel.encoding.layout(values_np.shape, "float32", packed=True)
packed_u8, did_pack, pad_last = lignax.pack_values_host(values_np, fmt)
assert did_pack and pad_last == 1
np.testing.assert_array_equal(packed_u8, [[0x09, 0x07]])
lignax.validate_packed_values_host(packed_u8, fmt, pad_last, layout=layout)
unpacked_np = lignax.unpack_values_host(packed_u8, fmt, pad_last, align_bytes=64)
lignax.validate_codes_host(unpacked_np, fmt)
np.testing.assert_array_equal(unpacked_np.astype(np.int8), [[-7, 0, 7]])
```

- `pack_values_host` and `unpack_values_host` use the exact same last-axis LSB-first layout as `pack_tree`/`unpack_tree`
  with zero JAX device calls and zero `int32` widening.
- `validate_packed_values_host(packed_u8, fmt, pad_last, layout=layout)` checks the expected packed shape, padding and
  restricted code ranges in bounded chunks without allocating unpacked weights.
- `unpack_values_host(..., align_bytes=64)` returns a 64-byte-aligned C-contiguous NumPy array. A CPU
  `jax.device_put(..., may_alias=True)` may reuse that buffer. The decoder raises `ValueError` for nonzero padding and
  delegates code-range checks to `validate_codes_host`.
- `validate_codes_host` validates untrusted host `np.ndarray` codes across all bit widths `2..16` (failing closed on
  narrow/odd `IntFormat` bounds, dirty upper bits on narrow/odd sub-byte `ml_dtypes`, and `CodebookFormat` indices
  outside `[0, len(fmt.levels) - 1]`), returning in $O(1)$ on `FloatFormat`, full-range integer formats, and 256-level
  `uint8` codebooks.

## Sharding Validation

When sharding packed `QArray`s with `shard_map` or `NamedSharding`, splitting a packed tensor along axis `-1` can split
a trailing padded byte or break block alignment. Run `lignax.validate_sharding(tree, shardings, *, mesh=None)` on the
host before entering `shard_map` / `jit`:

```python
import jax
from jax.sharding import NamedSharding, PartitionSpec as P

mesh = jax.sharding.AbstractMesh((2,), ("tp",))
sharding = NamedSharding(mesh, P(None, "tp"))

# Raises ValueError if a packed QArray has pad_last > 0 on a sharded axis=-1,
# or if the per-shard logical width is not divisible by a Block/Block2D size on axis=-1.
lignax.validate_sharding(packed_model, sharding)
```

`shardings` may be a single `NamedSharding` / `PartitionSpec` / `None`, a tree matching `tree`'s container structure, or
a tree with per-child `QArray` sharding specs. The example checks the packed codes. For actual placement, replicate the
`(8, 1)` scale across `tp` when splitting codes along the last axis.

## Checkpoint Save and Reload with a Shape-Only Template

Several one-byte `ml_dtypes` formats share the same NumPy `V1` descriptor. A `.npy` header alone cannot distinguish
them. `lignax.deserialise_filter_spec` reads leaves in tree order and uses the template to recover their intended
dtypes. Build the template from a trusted encoding and model structure.

For a QAT model, first freeze its weights with `lignax.convert`. For the already frozen `q_model` above, store the
manifest alongside the packed leaves. Here an in-memory stream stands in for a file.

```python
import io

import jax
import numpy as np

manifest_json = lignax.extract_manifest(q_model).to_json()
payload = io.BytesIO()
for leaf in jax.tree.leaves(packed_model):
    np.save(payload, np.asarray(leaf), allow_pickle=False)
```

At reload, use `jax.eval_shape` or `jax.ShapeDtypeStruct` to describe the float model. Verify the saved manifest against
the expected plan before reading the leaves. Template construction allocates no weight buffers. Loading the arrays and
unpacking them require memory.

```python
abstract_model = {"weight": jax.ShapeDtypeStruct((8, 16), jnp.bfloat16)}
plan = lignax.QuantPlan(rules=[lignax.Rule(pattern="weight", spec=w4_absmax)])
expected_manifest = lignax.compile_plan(abstract_model, plan)
checkpoint_manifest = lignax.PlanManifest.from_json(manifest_json)
lignax.verify_plan_compatibility(
    abstract_model, expected_manifest, checkpoint_manifest=checkpoint_manifest
)
template = lignax.converted_template(abstract_model, expected_manifest, packed=True)

payload.seek(0)
loaded = jax.tree.map(lambda leaf: lignax.deserialise_filter_spec(payload, leaf), template)
restored = lignax.unpack_tree(loaded)
assert jnp.array_equal(restored["weight"].dequantize(), w_hat)
```

With Equinox, use `eqx.tree_deserialise_leaves(path, template, filter_spec=lignax.deserialise_filter_spec)` for a
checkpoint saved by `eqx.tree_serialise_leaves`. The manifest fingerprint covers quantized paths, shapes, encodings and
compute dtypes. Verify the integrity of the payload separately.

## ONNX Export Seam (`lignax.export_ops`) *(Provisional)*

Lignax exposes two flat operations for unpacked arrays. An exporter can lower them without adding ONNX dependencies to
Lignax.

- `export_ops.dequantize_linear(codes, scale, zero_point, *, axis, block_size, out_dtype)`
- `export_ops.quantize_dequantize_linear(x, scale, zero_point, *, qmin, qmax, code_dtype, axis, block_size, out_dtype=None, estimator=ste_clipped)`

### Choose how to trace the model

`export_ops.lowering_context(mode="default")` selects the lowering for the current trace. The default keeps ordinary JAX
training and inference behavior. Use `"qdq"` to preserve quantization boundaries or `"plain_onnx"` for arithmetic
export. Enter the context around the **entire conversion**, including any deferred function bodies. Trace a fresh
function in that context. A previously compiled `jax.jit` function may reuse a trace from another mode.

This example inspects the JAX representation before conversion. It needs no exporter installed.

```python
import jax
import jax.numpy as jnp

import lignax
from lignax import export_ops

x = jnp.linspace(-1.0, 1.0, 64).reshape(2, 32)
weights = lignax.quantize(x, lignax.presets.w8_per_channel)

with export_ops.lowering_context(mode="qdq"):
    traced = jax.make_jaxpr(lambda w: w.dequantize())(weights)

assert any(eqn.primitive.name == "lignax.dequantize_linear" for eqn in traced.jaxpr.eqns)

activation = lignax.DynamicQuantizer(lignax.presets.mxfp4)
with export_ops.lowering_context(mode="plain_onnx"):
    values = jax.jit(activation)(x)

assert values.shape == x.shape
```

**Q/DQ export** binds the JAX primitives `lignax.dequantize_linear` and `lignax.quantize_dequantize_linear`. Use a
converter with plugins for both. Supply nonempty `QArray.values` as traced state so constant folding cannot erase the
weight dequantizer. With a compatible jax2onnx build, use `StateInput(weights.values, "kernel", overridable=False)`. The
PyPI wheels for jax2onnx 0.19.0 and 0.20.0 lack these plugins. Dynamic and learned quantizers raise in this mode.
Calibrate static activations and call `lignax.convert` on prepared weights and learned ranges first.

**Fixed W4 layout.** A converter with
[layout support](../designs/01-core-spine.md#41-provisional-jax2onnx-lowering-seam-lignaxexport_ops) can orient
single-use INT4 or UINT4 linear weights for CPU fusion at opset 21 or later. Pass
`StateInput(weights.values, "kernel", overridable=False, allow_layout_change=True)`. Give the same permission to any
declared scales or zero points that must change layout or move into a loop. Keep the default if another reader depends
on the current layout. Verify the resulting kernel in the runtime profile.

**Plain export** targets inference. Dynamic affine grids keep the zero point in floating point before encoding. Built-in
nearest rounding for [FP4](https://onnx.ai/onnx/technical/float4.html) and
[FP8](https://onnx.ai/onnx/technical/float8.html) uses powers of two and
[ties-to-even rounding](https://onnx.ai/onnx/operators/onnx__Round.html). Plain export supports dynamic MXFP4, MXFP8,
NVFP4 and two-level NF4 activations. For MX, dynamic scales follow the selected floor or ceiling rule. Two normal FP32
factors represent the minimum E8M0 scale of `2^-127`. A NaN or infinity invalidates its entire MX block under
[OCP MX 1.1 §6.3](https://www.opencompute.org/wp-content/uploads/2026/10/OCP_MicroXcaling_Spec_v1.1.0.pdf#page=16). The
split protects the scale. A backend that flushes subnormal input samples to zero can still lose those inputs.

For FP8 with FP32 scales, plain activation arithmetic multiplies by the rounded FP32 reciprocal, following the Lignax
forward pass. ONNX [QuantizeLinear](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html) divides by its scale. The
results can differ by one code near a tie. For example, with `x=700` and scale 448, E4M3FN rounds to 1.625 under
reciprocal multiplication and to 1.5 under division.

The exporter still controls how weights and graph inputs are stored. Some runtimes lack even an `Identity` kernel for
sub-byte inputs. For a float deployment, resolve unpacked weights with `lignax.resolve` before tracing. Budget for their
full compute dtype. Meristax's plain profile also supports wider integer storage for sub-byte integer weights.

### Eligibility Rules

`export_ops.onnx_lowering_params(encoding, ndim, *, rounding="nearest", is_activation=False, scale_ndim=None)` returns
`(eligible, axis, block_size, squeeze_axes)`. The Q/DQ path requires all of the following.

- A single `float32` or `float8_e8m0fnu` scale level and nearest rounding.
- An integer format with 2, 4, 8 or 16 bits, or FP8 E4M3FN, FP8 E5M2 or FP4 E2M1FN. Integer activations must use the
  full range.
- A per-tensor scale (`Tensor(reduce_axes=None)`), one retained axis for `Channel`, or a weight-only `Block` without
  additional reductions. A block scale keeps the tensor rank. The other cases use a scalar or vector.

The operation also checks actual scale and zero-point shapes. In `"qdq"` mode, unsupported encodings raise instead of
silently changing the graph. Use plain export for two-level NVFP4, codebooks or dynamic activations. Custom quantizers
still need a traceable forward pass.

The table gives Lignax's minimum Q/DQ opsets. Verify the resulting model on your execution provider. For example, ONNX
Runtime CPU 1.28 and 1.32 lack several FP4 and E8M0 kernels even for valid ONNX graphs.

### Minimum ONNX Opset Reference (`export_ops.MIN_ONNX_OPSET`)

| Feature / Dtype                                               | Minimum ONNX Opset |
| ------------------------------------------------------------- | ------------------ |
| `int8`, `uint8`                                               | 18                 |
| `float8_e4m3fn`, `float8_e5m2`, `float16_out`, `bfloat16_out` | 19                 |
| `int4`, `uint4`, `int16`, `uint16`, `block_size`              | 21                 |
| `float4_e2m1fn`                                               | 23                 |
| `float8_e8m0fnu`                                              | 24                 |
| `int2`, `uint2`                                               | 25                 |
