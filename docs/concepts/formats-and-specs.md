# Formats, Encodings, and Specs

This guide covers Lignax's foundational layer: scalar element formats, scale granularities, serializable `Encoding`
schemas, runtime `QSpec` policies, and numerical guarantees.

## Element Formats

Every quantized grid implements the `Format` protocol (`name`, `bits`, `native_dtype`, `is_floating`,
`supports_zero_point`, `qmin`, `qmax`, `outer_step_width`, `quantize_elements`, `encode`, `decode`, `to_descriptor`).

### Built-In Formats

| Format Name                                  | Class            | Bits | `native_dtype`   | `[qmin, qmax]`                        | Zero-Point | Lanes/Byte | Tier        |
| -------------------------------------------- | ---------------- | ---- | ---------------- | ------------------------------------- | ---------- | ---------- | ----------- |
| `int2` / `int2_narrow` (`ternary`)           | `IntFormat`      | 2    | `int2`           | `[-2, 1]` / `[-1, 1]`                 | Yes / No   | 4          | Normative   |
| `uint2`                                      | `IntFormat`      | 2    | `uint2`          | `[0, 3]`                              | Yes        | 4          | Normative   |
| `int3` / `int3_narrow` / `uint3`             | `IntFormat`      | 3    | `int4` / `uint4` | `[-4, 3]` / `[-3, 3]` / `[0, 7]`      | Yes        | 2          | Provisional |
| `int4` / `int4_narrow`                       | `IntFormat`      | 4    | `int4`           | `[-8, 7]` / `[-7, 7]`                 | Yes        | 2          | Normative   |
| `uint4`                                      | `IntFormat`      | 4    | `uint4`          | `[0, 15]`                             | Yes        | 2          | Normative   |
| `int5`–`int7` (+ `_narrow`, `uint5`–`uint7`) | `IntFormat`      | 5–7  | `int8` / `uint8` | `[-2^(b-1), 2^(b-1)-1]` etc.          | Yes        | 1          | Provisional |
| `int8` / `int8_narrow`                       | `IntFormat`      | 8    | `int8`           | `[-128, 127]` / `[-127, 127]`         | Yes        | 1          | Normative   |
| `uint8`                                      | `IntFormat`      | 8    | `uint8`          | `[0, 255]`                            | Yes        | 1          | Normative   |
| `int16` / `int16_narrow`                     | `IntFormat`      | 16   | `int16`          | `[-32768, 32767]` / `[-32767, 32767]` | Yes        | 1          | Normative   |
| `uint16`                                     | `IntFormat`      | 16   | `uint16`         | `[0, 65535]`                          | Yes        | 1          | Normative   |
| `fp8_e4m3fn`                                 | `FloatFormat`    | 8    | `float8_e4m3fn`  | `[-448, 448]`                         | No         | 1          | Normative   |
| `fp8_e5m2`                                   | `FloatFormat`    | 8    | `float8_e5m2`    | `[-57344, 57344]`                     | No         | 1          | Normative   |
| `fp4_e2m1fn`                                 | `FloatFormat`    | 4    | `float4_e2m1fn`  | `[-6, 6]`                             | No         | 2          | Normative   |
| `nf4`                                        | `CodebookFormat` | 4    | `uint4`          | `[-1, 1]`                             | No         | 2          | Provisional |

Notes:

- `ternary` is a registered alias for `int2_narrow` (`{-1, 0, 1}`).
- `IntFormat(bits, signed=False, narrow=True)` is rejected (`ValueError`); `narrow=True` is only valid for signed
  integers.
- `CodebookFormat(name, levels)` supports any strictly ascending float32 tuple of 2–256 finite levels spanning zero
  (`levels[0] < 0 < levels[-1]`).

### Format Registry

Use `lignax.formats` to look up, enumerate, deserialize, or extend formats:

```python
from lignax import formats

fmt = formats.get("int4_narrow")
all_names = formats.list_formats()

# Resolve from a canonical ml_dtypes name (with optional bounds to select narrow or odd-width formats)
assert formats.from_native_dtype("int4") == formats.get("int4")
assert formats.from_native_dtype("int4", qmin=-7, qmax=7) == formats.get("int4_narrow")

# Round-trip JSON descriptor
desc = fmt.to_descriptor()
assert formats.from_descriptor(desc) == fmt
```

Custom `Format` implementations can register a new `kind` (and optional aliases) via
`formats.register(kind, factory, *, aliases=())`. Built-in kinds (`"int"`, `"float"`, `"codebook"`) and built-in names
cannot be overwritten.

## Granularities and Negative-From-Right Axes

Lignax counts explicit reduction axes from the right and keeps reduced dimensions at size one. This makes the choice of
axes stable when you stack layers. For a stack shaped `(12, 64, 128)`, `Tensor(reduce_axes=(-2, -1))` gives one scale
per layer, shaped `(12, 1, 1)`. The default `Tensor()` reduces **all** axes of the array passed to it, including the
stack axis. It gives one scale shaped `(1, 1, 1)`. Using `vmap` to call the quantizer separately on each matrix also
gives independent scales.

| Granularity         | Parameters                        | Reduced Axes                                        | Example Input Shape                            | Scale Shape   |
| ------------------- | --------------------------------- | --------------------------------------------------- | ---------------------------------------------- | ------------- |
| `Tensor`            | `reduce_axes=None`                | All axes (or explicit negative axes)                | `(64, 128)`                                    | `(1, 1)`      |
| `Channel`           | `reduce_axes=(...)`               | Specified negative axes                             | `(64, 128)` with `(-1,)`                       | `(64, 1)`     |
| `Channel` (stacked) | `reduce_axes=(-1,)`               | Last axis only                                      | `(12, 64, 128)`                                | `(12, 64, 1)` |
| `Block`             | `axis`, `size`, `reduce_axes=()`  | Block lanes along `axis` (+ optional `reduce_axes`) | `(64, 128)` with `Block(-1, 32)`               | `(64, 4)`     |
| `Block2D`           | `axes=(-2, -1)`, `sizes=(16, 16)` | 2D tile lanes along both `axes`                     | `(64, 128)` with `Block2D((-2, -1), (16, 16))` | `(4, 8)`      |

Convenience constructors:

- `per_channel_linear()` → `Channel(reduce_axes=(-1,))`
- `per_channel_conv2d()` → `Channel(reduce_axes=(-3, -2, -1))`
- `per_token()` → `Channel(reduce_axes=(-1,))`

**Strict divisibility:** `Block` and `Block2D` require each tiled dimension to be non-zero and evenly divisible by the
block size, and no reduced axis may have length `0`. Violations raise `ValueError` eagerly (and are collected together
in `explain()`).

## `ScaleLevel` and `Encoding`

An `Encoding` describes the complete, self-contained storage schema of a quantized tensor:

```python
import lignax
from lignax import formats

enc = lignax.Encoding(
    format=formats.get("int4_narrow"),
    scales=(lignax.ScaleLevel(lignax.Block(-1, 32), scale_dtype="float32", symmetric=True),),
)
```

Validation rules enforced on construction:

- `scales` is a tuple of 1 or 2 `ScaleLevel`s.
- `row_ndim` defaults to 1. Larger ranks require sub-byte codes and tensor or channel scales reducing the whole row. See
  [convolution kernels and byte counts](../how-to/storage-and-export.md#convolution-kernels-and-byte-counts).
- Valid `scale_dtype` values are `"float32"`, `"float8_e8m0fnu"`, and `"float8_e4m3fn"` (all `Normative` as of
  `v0.3.0`).
- Asymmetric scaling (`symmetric=False`) requires `format.supports_zero_point` and `scale_dtype="float32"`.
- Unsigned `IntFormat` (`uint*`) requires `symmetric=False`.
- Two-level `Encoding` (`Normative`, e.g. NVFP4) requires:
  - `scales[0]`: `Block` or `Block2D` granularity, `scale_dtype="float8_e4m3fn"`, `symmetric=True`
  - `scales[1]`: `ScaleLevel(Tensor(), "float32", True)`

### Pure-Python Layout and Storage Accounting

`Encoding.layout` computes exact `ShapeDtypeStruct` shapes, dtypes, packing flags, and byte counts purely in Python with
zero JAX array execution:

```python
layout = enc.layout((64, 128), "bfloat16", packed=True)
layout.values        # ShapeDtypeStruct(shape=(64, 64), dtype=uint8)
layout.scale         # ShapeDtypeStruct(shape=(64, 4), dtype=float32)
layout.nbytes        # total physical bytes (values + scale [+ zero_point] [+ global_scale])

# Helper returning physical storage bits (defaults to packed=True)
bits = lignax.storage_bits(enc, (64, 128))
assert bits == layout.nbytes * 8
```

`Encoding` serializes losslessly to and from JSON-compatible dictionaries via `enc.to_dict()` and
`Encoding.from_dict(d)`.

## `QSpec`: Runtime Quantization Policy

`QSpec` pairs a storage `Encoding` with runtime quantization rules:

```python
spec = lignax.QSpec(
    encoding=enc,
    range=lignax.learned(init="absmax", grad_scale="lsq"),
    rounding="nearest",          # "nearest" | "stochastic" | "floor"
    estimator=lignax.ste_clipped,  # ste_clipped | ste_identity | custom callable
    eps=1e-7,
)
```

### Range Estimators

- `lignax.absmax` (`AbsMax(e8m0_rounding="floor")`) — Dynamic symmetric max-abs scale (`symmetric=True` only).
  `e8m0_rounding` accepts `"floor"` (OCP MX v1.0 default; omitted from `QSpec.to_dict()` JSON) or `"ceil"` (valid only
  when `scale_dtype="float8_e8m0fnu"`, used by `lignax.compute.presets.{mxfp8, mxfp4}` to avoid top-octave clipping).
- `lignax.minmax` (`MinMax()`) — Dynamic asymmetric zero-inclusive min/max scale and zero point (`symmetric=False`
  only).
- `lignax.fixed` (`Fixed()`) — Externally calibrated scales provided via `StaticQuantizer` or explicit `scale=`
  arguments. Cannot be used with `prepare()` (which expects dynamic or learned QAT specs).
- `lignax.learned(init=None, grad_scale=None, zero_init_scale=1e-2)` (`Learned`) — Trainable scale (and zero point when
  asymmetric) for `LearnedQuantizer`.
  - `init`: `None` (auto: `"absmax"` if symmetric, `"minmax"` if asymmetric), `"absmax"`, or `"minmax"`.
  - `grad_scale`: `None`, `"lsq"` ($1 / \sqrt{n_{\text{group}} \cdot q_{\max}}$, `IntFormat` only), or a positive finite
    float.
  - `zero_init_scale`: positive float fallback numerator used when an all-zero tensor is initialized.
  - Requires single-level `float32` scale dtype and is incompatible with `estimator=ste_identity` (which zeroes
    `d/d(scale)`).
- Custom estimators — Any frozen `@dataclass` (`eq=True`) with plain-primitive fields implementing
  `CustomRangeEstimator`: `estimate(x_f32, encoding, eps) -> (scale, zero_point, global_scale)`.

### Rounding Modes and Gradient Estimators

`lignax.round_to(x, mode, *, key=None)` implements three rounding modes:

- `"nearest"` — IEEE-754 round-to-nearest-even (`jnp.rint`).
- `"floor"` — Floor rounding (`jnp.floor`).
- `"stochastic"` — Unbiased stochastic rounding using 23-bit mantissa uniform sampling (requires a JAX PRNG `key`).

Built-in gradient estimators:

- `ste_clipped` *(default)* — Inner decoupled STE with strict-outside clipping (`[qmin, qmax]` or
  `[qmin - zp, qmax - zp]`). Passes gradients through to both `x` (within bounds) and learned `scale`/`zero_point`.
- `ste_identity` — Outer decoupled STE with `dx_hat/dx = 1` everywhere (including outside clipping bounds). Does not
  propagate gradients to `scale`/`zero_point`.
- Custom estimators — Any top-level named function (no lambdas or closures, so PyTree `aux_data` remains hashable and
  inspectable) matching the `GradientEstimator` protocol.

`QSpec.to_dict()` and `QSpec.from_dict(d)` serialize built-in specs to JSON dictionaries; custom range or gradient
estimators raise `TypeError` on serialization.

## Array-Level Numerics and Guarantees

Low-level array functions operate directly on JAX arrays:

- `lignax.fake_quant(x, spec, *, scale=None, zero_point=None, global_scale=None, key=None, out_dtype=None)`
- `lignax.quantize(x, spec, *, scale=None, zero_point=None, global_scale=None, key=None, compute_dtype=None) -> QArray`
- `lignax.dequantize(codes, scale, zero_point=None, *, encoding, out_dtype, global_scale=None)`
- `lignax.representable_range(encoding, scale, zero_point=None, *, global_scale=None) -> (lo, hi)`

The following rules apply to the built-in formats.

1. **Grid arithmetic.** Lignax computes grid coordinates in FP32 before rounding. Affine integers and FP4 use corrected
   division. Ordinary FP8 uses a reciprocal rounded once to FP32. MX formats handle the smallest E8M0 scale with two
   normal factors.
1. **Training and inference.** For the same finite inputs, valid scales and zero points, deterministic rounding and
   output dtype, compare `fake_quant(x, spec)` with `quantize(x, spec).dequantize(x.dtype)`. Use the same execution
   precision and scale calculation on both paths.
1. **ONNX rounding.** For integer grids with nearest rounding, round to even before adding the integer zero point.
   [ONNX QuantizeLinear](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html) divides by the scale. For FP8 this
   can change the code at a midpoint. With `x=700` and FP32 scale `448`, E4M3FN selects `1.625` in Lignax and `1.5` with
   FP32 division. Choose [plain export](../how-to/storage-and-export.md#choose-how-to-trace-the-model) to preserve the
   scaling rule and verify the actual runtime.
1. **Integer-ALU FP8/FP4 emulation:** `FloatFormat.quantize_elements` emulates mini-float rounding with `uint32`
   IEEE-754 bit manipulation so XLA's `simplify-fp-conversions` pass cannot elide narrow float casts inside `jit`.
1. **Subnormal-safe E8M0 scales:** `float8_e8m0fnu` extraction (`"floor"` and `"ceil"`) operates purely on `uint32` bits
   and code `0x00` ($2^{-127}$) decodes via normal float32 exponent factoring so XLA CPU worker threads with
   Denormals-Are-Zero (`DAZ=1, FTZ=1`) never flush subnormal scales to zero.
