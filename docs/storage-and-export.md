# Storage, Checkpoints, and Export

This guide covers `QArray` in-memory storage, sub-byte checkpoint packing, sharding validation, 1-byte `ml_dtypes`
deserialization, and the provisional `lignax.export_ops` ONNX lowering seam.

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
- **Static `aux_data`:** `(encoding, compute_dtype, packed, pad_last)`.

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

q.logical_shape  # (8, 16)
q.nbytes         # live byte count across values + scale (+ optional zero_point/global_scale)
w_hat = q.dequantize()           # returns bfloat16; applies stop_gradient to all QArray leaves
w_f32 = q.dequantize("float32")  # explicit output dtype override
```

Because `dequantize()` applies `jax.lax.stop_gradient` to every stored leaf, gradients never flow into frozen `QArray`
weights even during fine-tuning (such as QLoRA) if a caller omits `trainable_mask`.

## Sub-Byte Checkpoint Packing

Live `QArray`s keep `values` in native `ml_dtypes` for clean execution, `vmap`, `lax.scan`, and ONNX export. Before
writing a checkpoint to disk, pack sub-byte formats (`bits <= 4`) into dense `uint8` lanes along axis `-1`:

```python
packed_model = lignax.pack_tree(q_model)    # packs every QArray leaf (idempotent)
live_model = lignax.unpack_tree(packed_model)  # unpacks back to native ml_dtypes (idempotent)
```

Packing details:

- **Lane layout:** LSB-first along axis `-1` (`lanes_per_byte`: 4 lanes/byte for 2-bit formats; 2 lanes/byte for 3-bit
  and 4-bit formats).
- **Trailing padding:** If `logical_shape[-1]` is not divisible by `lanes_per_byte`, `pad_last`
  (`0 <= pad_last < lanes`) records the trailing zero-fill lane count. Storing `pad_last` instead of a full
  `logical_shape` keeps packed `QArray`s invariant under leading-axis `vmap` and `lax.scan`.
- **No-op formats:** Formats with `bits >= 5` (e.g. `int8`, `fp8_e4m3fn`) and 0D scalars are left unchanged
  (`packed=False`, `pad_last=0`).
- **Auto-unpack on dequantize:** `q.dequantize()` automatically unpacks if `q.packed` is `True`, though keeping live
  models unpacked avoids redundant bit-unpacking work on every forward pass.

### Pure-NumPy Host Packing & Untrusted-Code Validation

For streamed checkpoint I/O (such as `safetensors`) that must stay on host RAM without staging onto GPU 0 or triggering
per-shape XLA compilation, use the pure-NumPy host codecs exported from `lignax` and `lignax.packing`:

```python
import numpy as np
import lignax

packed_u8, did_pack, pad_last = lignax.pack_values_host(values_np, fmt)
unpacked_np = lignax.unpack_values_host(packed_u8, fmt, pad_last, align_bytes=64)
lignax.validate_codes_host(unpacked_np, fmt)  # standalone bounds check across bit widths 2..16
```

- `pack_values_host` and `unpack_values_host` use the exact same last-axis LSB-first layout as `pack_tree`/`unpack_tree`
  with zero JAX device calls and zero `int32` widening.
- `unpack_values_host(..., align_bytes=64)` returns a single 64-byte-aligned C-contiguous NumPy array ready for
  zero-copy CPU `jax.device_put(..., may_alias=True)`, fails closed (`ValueError`) on non-zero trailing `pad_last` bits,
  and delegates decoded code-range checks to `validate_codes_host`.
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
import lignax

mesh = jax.sharding.AbstractMesh((2,), ("tp",))
sharding = NamedSharding(mesh, P(None, "tp"))

# Raises ValueError if a packed QArray has pad_last > 0 on a sharded axis=-1,
# or if the per-shard logical width is not divisible by a Block/Block2D size on axis=-1.
lignax.validate_sharding(packed_model, sharding)
```

`shardings` may be a single `NamedSharding` / `PartitionSpec` / `None`, a tree matching `tree`'s container structure, or
a tree with per-child `QArray` sharding specs.

## Checkpoint Save and Zero-Allocation Reload

### Why `deserialise_filter_spec` Exists

`.npy`-based checkpointers (such as `eqx.tree_serialise_leaves`) serialize 1-byte `ml_dtypes` using custom NumPy headers
(`descr='<V1'` for `int2`, `uint2`, `int4`, `uint4`, `float4_e2m1fn`, `float8_e4m3fn`, `float8_e8m0fnu`; `descr='<f1'`
for `float8_e5m2`). Standard `jnp.load` / `np.load` only special-cases `V2` (`bfloat16`), failing on `<V1` and `<f1`
streams.

`lignax.deserialise_filter_spec(f, x, *, fallback=None)` is a pure-JAX drop-in deserializer that safely validates `.npy`
headers and restores all eight 1-byte `ml_dtypes` alongside standard JAX arrays, NumPy arrays, scalars, and `bfloat16`
(`V2`) leaves.

### Save and Reload Workflow

1. **Save:**

   - Freeze the trained model with `q_model = lignax.convert(qat_model)`.
   - Extract the manifest: `manifest = lignax.extract_manifest(q_model)`.
   - Pack sub-byte weights: `packed_model = lignax.pack_tree(q_model)`.
   - Persist `manifest.to_json()` (and optionally `manifest.fingerprint()`) alongside the serialized leaves of
     `packed_model`.

1. **Reload (zero device allocation for template construction):**

   - Build a float abstract model (`abstract_model = jax.eval_shape(...)`).

   - Load `checkpoint_manifest = lignax.PlanManifest.from_json(payload)`.

   - Verify compatibility against the expected manifest (catches path, shape, dtype, and `<V1` format-swap mismatches
     via the `sha256` fingerprint before reading any bytes):

     ```python
     lignax.verify_plan_compatibility(
         abstract_model,
         expected_manifest,
         checkpoint_manifest=checkpoint_manifest,
     )
     ```

   - Build a zero-allocation packed `QArray` template preserving `compute_dtype`:

     ```python
     template = lignax.converted_template(abstract_model, expected_manifest, packed=True)
     ```

   - Deserialize leaves into `template` using `lignax.deserialise_filter_spec` (for example,
     `eqx.tree_deserialise_leaves(path, template, filter_spec=lignax.deserialise_filter_spec)`), then call
     `q_model = lignax.unpack_tree(loaded_packed)` to restore live native `ml_dtypes`.

## ONNX Export Seam (`lignax.export_ops`) *(Provisional)*

`lignax.export_ops` defines flat, unpacked trace-time lowering boundaries for ONNX exporters such as `jax2onnx` without
introducing any ONNX dependency into Lignax:

- `export_ops.dequantize_linear(codes, scale, zero_point, *, axis, block_size, out_dtype)`
- `export_ops.quantize_dequantize_linear(x, scale, zero_point, *, qmin, qmax, code_dtype, axis, block_size, out_dtype=None, estimator=ste_clipped)`
- `export_ops.lowering_context(*, dequantize=None, qdq=None, mode="default")`

Both `QArray.dequantize()` and `StaticQuantizer.__call__()` automatically route through `export_ops` whenever an
encoding is ONNX-eligible.

### Eligibility Rules

`export_ops.onnx_lowering_params(encoding, ndim, *, rounding="nearest")` reports whether an encoding is export-eligible
and computes canonical ONNX `(axis, block_size, squeeze_axes)`:

- Single-level scale (`len(encoding.scales) == 1`) and `rounding == "nearest"`.
- Power-of-two `IntFormat` (`bits in {2, 4, 8, 16}`) or `FloatFormat` (`fp8_e4m3fn`, `fp8_e5m2`, `fp4_e2m1fn`).
- Granularity is one of:
  - `Tensor(reduce_axes=None)` → `axis=None, block_size=None` (0D scalar scale/zero-point)
  - `Channel` with exactly `ndim - 1` reduced axes → `axis=kept_axis, block_size=None` (1D scale/zero-point)
  - `Block` with `reduce_axes=()` → `axis=ndim + gran.axis, block_size=gran.size` (keepdims scale/zero-point)

Non-eligible encodings (e.g. stochastic rounding, two-level NVFP4, `Block2D`, `CodebookFormat`, odd integer bit widths)
fall back transparently to `lignax.numerics`.

### Plain Arithmetic Export vs. Hooked Q/DQ Lowering

- **Plain ONNX arithmetic (`mode="plain_onnx"`):** In `"default"` mode, FP8/FP4 fake quantization and E8M0 decoding use
  `lax.bitcast_convert_type`, which maps to ONNX opset 26 `BitCast`. Wrapping export tracing in
  `export_ops.lowering_context(mode="plain_onnx")` avoids `BitCast` so exporters can target ONNX opsets 18–25 cleanly:

  ```python
  from lignax import export_ops

  with export_ops.lowering_context(mode="plain_onnx"):
      # Trace / export model forward pass with live unpacked QArray or StaticQuantizer nodes
      out = forward_fn(q_model, x)
  ```

- **Hooked Q/DQ lowering:** Exporters register trace-time callbacks via
  `export_ops.lowering_context(dequantize=..., qdq=...)` (thread/coroutine-safe `ContextVar`) to intercept eligible
  calls and emit native ONNX `DequantizeLinear` / `QuantizeLinear` nodes:

  ```python
  with export_ops.lowering_context(dequantize=my_dq_hook, qdq=my_qdq_hook):
      out = forward_fn(q_model, x)
  ```

Functions in `lignax.export_ops` are never decorated with `@jax.jit` at import time so `lowering_context` hooks and
module-attribute patches always take effect during tracing.

### Minimum ONNX Opset Reference (`export_ops.MIN_ONNX_OPSET`)

| Feature / Dtype                                               | Minimum ONNX Opset |
| ------------------------------------------------------------- | ------------------ |
| `int8`, `uint8`                                               | 18                 |
| `float8_e4m3fn`, `float8_e5m2`, `float16_out`, `bfloat16_out` | 19                 |
| `int4`, `uint4`, `int16`, `uint16`, `block_size`              | 21                 |
| `float4_e2m1fn`                                               | 23                 |
| `float8_e8m0fnu`                                              | 24                 |
| `int2`, `uint2`                                               | 25                 |
