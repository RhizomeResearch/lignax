# Low-Precision Compute (`lignax.compute`)

`lignax.compute` is a lazily loaded JAX subpackage in Lignax 0.3.0 for native FP8, MXFP8, and NVFP4 (plus *Provisional*
MXFP4 and research FP4 recipes) training and frozen-weight inference. Accessing `lignax.compute` never loads Design 02
(`calibrate`, `ptq`, `allocate`) or `scipy`, and triggers zero JIT compilations or GPU allocations at import time.

One canonical-coordinate 3-GEMM engine (`fprop`, `grad_lhs` / `dgrad`, `grad_rhs` / `wgrad`) handles floating-point
training, frozen `QArray` inference and QLoRA, `jax.vmap` batch coalescing, Vision Transformer prime token counts,
multi-GPU GSPMD/`shard_map` execution, and extensible custom quantizers with two execution backends. `backend="native"`
requests a low-precision product. XLA can implement it in software. Set `require_hardware=True` to check native
capability. Use `backend="emulated"` as a reference on decoded operands.

## Quickstart: Native FP8 and NVFP4 Training

Select a hardware-agnostic preset from `lignax.compute.presets` and call `compute.linear`, `compute.dot_general`, or
strict 2-operand `compute.einsum`. Use a fresh JAX PRNG `key` per step when `policy.requires_key` is `True`. A
deterministic forward pass such as `nvfp4` inference can omit the key. Its stochastic backward products still require
one.

```python
import jax
import jax.numpy as jnp
from lignax import compute
from lignax.compute import presets

x = jax.random.normal(jax.random.key(0), (8, 197, 768), dtype=jnp.bfloat16)  # ViT prime tokens
w = jax.random.normal(jax.random.key(1), (3072, 768), dtype=jnp.bfloat16)
b = jnp.zeros((3072,), dtype=jnp.bfloat16)

# 1. Rowwise FP8 on Ada (RTX 4080), Hopper (H100), or Blackwell (B200)
@jax.jit
def fp8_step(x_in, weight, bias):
    def loss_fn(xi, wi, bi):
        y = compute.linear(xi, wi, bi, policy=presets.fp8_rowwise, backend="native")
        return jnp.mean(y.astype(jnp.float32) ** 2)

    return jax.value_and_grad(loss_fn, argnums=(0, 1, 2))(x_in, weight, bias)

loss_fp8, (gx, gw, gb) = fp8_step(x, w, b)

# 2. NVIDIA NVFP4 (2D 16x16 weights, backward SR on dY, 16x16 RHT on wgrad)
#    Set require_hardware=True to reject devices without the native NVFP4 capability.
step_key = jax.random.key(42)

@jax.jit
def nvfp4_step(x_in, weight, key):
    def loss_fn(xi, wi):
        y = compute.linear(
            xi,
            wi,
            policy=presets.nvfp4,
            backend="native",  # use backend="emulated" as a numerical reference on CPU or GPU
            key=key,
        )
        return jnp.mean(y.astype(jnp.float32) ** 2)

    return jax.value_and_grad(loss_fn, argnums=(0, 1))(x_in, weight)

loss_nv4, (gx_nv4, gw_nv4) = nvfp4_step(x, w, step_key)
```

For the direct call above with `T = 197` tokens, the weight gradient contracts over `8 * 197 = 1576` rows. The default
`Policy(..., pad_contracting=True)` pads that axis to 1584 for native FP8 or 1600 for native NVFP4. You can pass the
unpadded inputs shown above.

## Built-In Presets and Hardware Support

`Policy` recipes are strictly hardware-agnostic (no backend or device fields are stored in `Policy`), while execution
explicitly separates `backend="native" | "emulated"` and `require_hardware: bool = False`. `"native"` never silently
falls back to `"emulated"`—incompatible recipes raise `ComputeCompatibilityError(backend, gemm, reason)`.

| Preset (`lignax.compute.presets`) | Tier          | `fprop` (`X`, `W`)                            | `grad_lhs` / `dgrad` (`dY`, `W`)                | `grad_rhs` / `wgrad` (`dY`, `X`)                    | `requires_key` | Native Hardware Lowering                   |
| :-------------------------------- | :------------ | :-------------------------------------------- | :---------------------------------------------- | :-------------------------------------------------- | :------------- | :----------------------------------------- |
| `fp8_tensorwise`                  | `Normative`   | `fp8_e4m3fn` `Tensor()` RTN × same            | `fp8_e5m2` `Tensor()` RTN × `fp8_e4m3fn`        | `fp8_e5m2` `Tensor()` RTN × `fp8_e4m3fn`            | `False`        | `xla_fp8` (Ada / Hopper / Blackwell)       |
| `fp8_rowwise`                     | `Normative`   | `fp8_e4m3fn` `Channel((-1,))` RTN × same      | `fp8_e4m3fn` `Channel((-1,))` RTN × same        | `fp8_e4m3fn` `Channel((-1,))` RTN × same            | `False`        | `xla_fp8` (Ada / Hopper / Blackwell)       |
| `mxfp8`                           | `Normative`   | `fp8_e4m3fn` `Block(-1, 32)` E8M0-ceil × same | `fp8_e4m3fn` `Block(-1, 32)` E8M0-ceil × `e4m3` | `fp8_e4m3fn` `Block(-1, 32)` E8M0-ceil × `e4m3`     | `False`        | `scaled_matmul` (Blackwell)                |
| `mxfp8_hybrid`                    | `Normative`   | `fp8_e4m3fn` `Block(-1, 32)` E8M0-ceil × same | `fp8_e5m2` `Block(-1, 32)` E8M0-ceil × `e4m3`   | `fp8_e5m2` `Block(-1, 32)` E8M0-ceil × `e4m3`       | `False`        | `scaled_matmul` (Blackwell)                |
| `nvfp4`                           | `Normative`   | `fp4` `Block(-1, 16)` RTN × `Block2D(16, 16)` | `fp4` `Block(-1, 16)` **SR** × `Block2D` RTN    | `fp4` `Block(-1, 16)` **SR** × `1D` RTN + `RHT(16)` | `True`         | `scaled_matmul` (Blackwell)                |
| `mxfp4`                           | `Provisional` | `fp4` `Block(-1, 32)` E8M0-ceil RTN × same    | `fp4` `Block(-1, 32)` E8M0-ceil **SR** × RTN    | `fp4` `Block(-1, 32)` E8M0-ceil **SR** × RTN        | `True`         | `scaled_matmul` (Blackwell, `jax>=0.12.1`) |
| `nvfp4_four_over_six`             | `Provisional` | `FourOverSix` 1D RTN × 2D RTN                 | `FourOverSix` 1D **SR** × 2D RTN                | `FourOverSix` 1D **SR** × 1D RTN + `RHT(16)`        | `True`         | `scaled_matmul` (Blackwell)                |
| `nvfp4_quartet_ii`                | `Provisional` | `FourOverSix` 1D RTN × 1D RTN                 | `MsEden(16, 128)` × same + `RHT(128)`           | `MsEden(16, 128)` × same + `RHT(128)`               | `True`         | `scaled_matmul` (Blackwell)                |

- Start with `fp8_rowwise` for native FP8. For Blackwell block scaling, `mxfp8` uses E4M3 in all three products. Try
  `mxfp8_hybrid` if large derivatives repeatedly round their small neighbours to zero inside a 32-value block. Its E5M2
  incoming gradients gain range and lose one mantissa bit. See the
  [matched gradient comparison](../designs/03-low-precision-compute.md#mxfp8-gradient-formats).
- The MX compute presets use `AbsMax(e8m0_rounding="ceil")` to avoid clipping a finite block maximum when the required
  scale fits. The storage presets `lignax.presets.{mxfp8, mxfp4}` retain `"floor"`.
  [OCP MX 1.1, section 6.3](https://www.opencompute.org/wp-content/uploads/2026/10/OCP_MicroXcaling_Spec_v1.1.0.pdf)
  calls this unsigned scale UE8M0 and permits an exponent adjustment. The JAX dtype is `float8_e8m0fnu`. A nonfinite
  observation invalidates its block's dynamic scale (`0xff`). Check inputs and updates for finiteness before committing
  them.
- For `nvfp4`, evaluate the first and last layers separately.
  [NVIDIA's pretraining experiments](https://arxiv.org/html/2509.25149v1) kept sensitive layers in BF16. The preset uses
  16×16 weight tiles and applies a paired Hadamard transform only to the weight gradient. Changing the step key also
  resamples the transform signs.
- On Blackwell, the B200 check with JAX 0.12.1, the CUDA 13 plugin, `ml-dtypes==0.7.0` and `nvidia-cublas==13.11.0.59`
  reported native FP8, MXFP8, NVFP4 and MXFP4. Recheck the installed stack on your own devices. Use a patched cuBLAS
  release. [NVIDIA's release notes](https://docs.nvidia.com/cuda/archive/13.4.3/cublas-patch-release-notes/index.html)
  document the 13.2.2 fix for incorrect results when algorithm 66 overlapped another Tensor Memory kernel on SM 10.x and
  11.x. That fix addresses one specific issue. Hardware probes do not check for vendor-library bugs.
- Validate finite inputs, gradients and outputs. A finite input divided by a tiny positive scale can overflow FP32. On
  the E5M2 grid, finite overflow saturates to signed 57344. A genuine infinity on a fixed E5M2 grid remains an infinity.
  Reconstructing a finite code times its scale can also overflow the requested output dtype.

## Diagnostics: `capabilities()`, `explain_policy()`, and `require_hardware=True`

`lignax.compute` runs zero hardware probes during `import`, `jax.eval_shape`, cross-platform `jax.export`, or default
`require_hardware=False` traces. Use `capabilities()` and pure-Python `explain_policy()` to inspect compatibility before
launching a run, and set `require_hardware=True` in production GPU jobs to fail closed if XLA would silently emulate
`scaled_matmul` on a CPU or pre-Blackwell GPU. The probe checks a representative kernel. Inspect compiled HLO and
profile your actual shapes to verify the selected kernel and speed.

```python
import jax
import jax.numpy as jnp
from lignax import compute
from lignax.compute import presets

# 1. Static analysis without device allocations or probes (accepts shapes, Arrays, ShapeDtypeStructs, or QArrays)
report = compute.explain_policy(
    presets.nvfp4,
    (197, 768),
    jax.ShapeDtypeStruct((3072, 768), jnp.bfloat16),
    backend="native",
)
print(report)
assert report.compatible
assert report.grad_rhs.contracting_pad == 27  # 197 -> 224 (lcm(16, 16, 16, 32) = 32)

# The extra input column can be padded in fprop, but becomes a free axis of the transposed weight in dgrad.
odd = compute.explain_policy(presets.nvfp4, (197, 769), (3072, 769))
assert odd.fprop.contracting_pad == 31
assert odd.grad_lhs.misaligned_axes == ("rhs_free",)

# 2. Lazy, memoized hardware probe (safe eagerly or inside @jax.jit via ensure_compile_time_eval)
caps = compute.capabilities()
hw_report = compute.explain_policy(presets.nvfp4, (197, 768), (3072, 768), capabilities=caps)
print("Hardware native fprop:", hw_report.fprop.hardware_native)

if hw_report.compatible:
    x = jnp.ones((197, 768), dtype=jnp.bfloat16)
    w = jnp.ones((3072, 768), dtype=jnp.bfloat16)
    y = compute.linear(x, w, policy=presets.nvfp4, backend="native", require_hardware=True)
    assert y.shape == (197, 3072)
```

## Entry Points and `jax.vmap` Batch Coalescing

Three entry points share the canonical `(B_flat, Free, Contracting)` engine:

- `compute.linear(x, weight, bias=None, *, policy, ...)` — Matches Equinox/PyTorch `weight: (out_features, in_features)`
  and flattens leading dims of `x` into `M_flat` (`B_flat = 1`), adding optional scalar or 1D `bias` without upcasting
  `y.dtype`.
- `compute.dot_general(lhs, rhs, dimension_numbers, *, policy, ...)` — Full generalized contraction (supporting negative
  axis indices and arbitrary batch/free/contracting tuples).
- `compute.einsum(subscripts, lhs, rhs, *, policy, ...)` — Strict 2-operand contraction parser supporting explicit
  `"->"`, implicit outputs, and one- or two-sided `"..."` ellipsis (rejecting unary, 3+ operand, trace/diagonal,
  single-operand sum reductions, and 0-contracting outer products with `ValueError`).

### Coalescing `grad(vmap(checkpoint(model)))`

When training Equinox or functional models via `jax.vmap(model)` (mapping activations `x` across batch size `B` while
sharing weight `w`), naive per-example `vmap` turns `wgrad` into `B` separate GEMMs and materializes a `(B, N, K)` FP32
gradient buffer before summing. With the default runtime argument `vmap_axes="coalesce"` (honored identically by
`"native"` and `"emulated"`, and kept strictly outside `Policy` JSON):

- `fprop` and `dgrad` compute lane-independent per-example `(B, 1, 1)` outer scales (`Tensor()` or NVFP4 `global_scale`)
  and coalesce compatible examples into one product per pass. A free-axis tile requirement can pad each example
  separately. A tensor-valued input to `linear` outside `vmap` instead uses the flattened rows as one matrix.
- `grad(vmap(checkpoint(model)))` executes `wgrad` as **one** coalesced `(N, B * T) @ (B * T, K)` GEMM directly into
  `(N, K)` for ordinary floating activations. A frozen activation with its own tensor scale needs independent
  per-example products when the incoming derivative is quantized. That case can allocate a `(B, N, K)` intermediate.
- `vmap(grad(model))` automatically retains exact per-example `(B, N, K)` gradients.
- Pass `vmap_axes="independent"` if you need uncoalesced per-lane execution or mapped per-example PRNG keys (mapped keys
  raise `ValueError` under `vmap_axes="coalesce"`).

```python
import jax
import jax.numpy as jnp
from lignax import compute
from lignax.compute import presets

xb = jax.random.normal(jax.random.key(0), (8, 197, 768), dtype=jnp.bfloat16)
w = jax.random.normal(jax.random.key(1), (3072, 768), dtype=jnp.bfloat16)

def batched_loss(x_batch, weight):
    # Share one weight across all eight examples and checkpoint the projection.
    y = jax.vmap(
        jax.checkpoint(lambda xi: compute.linear(xi, weight, policy=presets.mxfp8, backend="native"))
    )(x_batch)
    return jnp.mean(y.astype(jnp.float32) ** 2)

loss, (gx, gw) = jax.jit(jax.value_and_grad(batched_loss, argnums=(0, 1)))(xb, w)
```

## Custom Policies, Research Recipes, and Custom `OperandQuantizer`s

Built-in policies are frozen, hashable and JSON-serializable. Save `policy.to_json()` and restore it with
`Policy.from_json()` to reproduce an experiment. A preset name can change defaults between releases. Existing version 1
descriptors retain their explicit per-product formats and independent casts. The previous mixed MXFP8 descriptor equals
`presets.mxfp8_hybrid`. A changed policy has a distinct SHA-256 `fingerprint()` and may trigger a new JIT compilation.
These presets do not carry a mutable scale history.

### Quartet II and independent backward casts

[Quartet II](https://arxiv.org/html/2601.22813v1) applies deterministic Four Over Six to both forward operands. Its
backward products use the **decoded forward values**, transposed, rotated and quantized again with MS-EDEN. This matters
when comparing gradients against an FP32 reference. To isolate the effect of the first quantization, use the same
inputs, cotangent and key for both variants.

```python
from dataclasses import replace
import jax
import jax.numpy as jnp
from lignax import compute

quartet = compute.presets.nvfp4_quartet_ii
independent = replace(quartet, backward_from_forward=False)
x, w, dy = [jax.random.normal(jax.random.key(i), (128, 128)) for i in range(3)]
key = jax.random.key(42)

def backward(policy):
    def layer(a, b):
        return compute.linear(a, b, policy=policy, key=key, backend="emulated")

    _, pullback = jax.vjp(layer, x, w)
    return pullback(dy)

dx, dw = backward(quartet)
dx_independent, dw_independent = backward(independent)
print(jnp.linalg.norm(dx - dx_independent), jnp.linalg.norm(dw - dw_independent))
```

`backward_from_forward=True` requires deterministic forward casts without a forward rotation and emits a version 2
descriptor. The backward pass can save compact activation codes or replay the cast. It recomputes the weight cast from
the original parameter reference. Whole `HIGH_PRECISION` passes still use their original floating operands. See
[the operand comparison](../designs/03-low-precision-compute.md#fp4-backward-operand-experiment) for the numerical and
memory implications.

### Composing Selective High Precision, Emulated `W4A16`, and DeepSeek-V3 Blockwise FP8

```python
import lignax
from lignax import compute, formats
from lignax.compute import GemmSpec, HIGH_PRECISION, Policy, presets
from lignax.spec import Block, Block2D, Channel, Encoding, QSpec, ScaleLevel, absmax

# 1. Keep wgrad in high precision while running native FP8 fprop and dgrad (TorchAO rowwise_with_gw_hp)
rowwise_gw_hp = presets.fp8_rowwise.with_high_precision(grad_rhs=True)

# 2. Emulated W4A16 weight-only forward pass (per-operand HIGH_PRECISION on activations)
w4_spec = QSpec(
    Encoding(formats.get("int4_narrow"), (ScaleLevel(Channel((-1,)), "float32", True),)),
    absmax,
)
w4a16_policy = Policy(
    fprop=GemmSpec(HIGH_PRECISION, w4_spec),
    grad_lhs=HIGH_PRECISION,
    grad_rhs=HIGH_PRECISION,
)

# 3. Emulate the DeepSeek-V3 FP8 tile layout (1x128 activations, 128x128 weights)
act_1x128 = QSpec(Encoding(formats.get("fp8_e4m3fn"), (ScaleLevel(Block(-1, 128), "float32", True),)), absmax)
wt_128x128 = QSpec(
    Encoding(formats.get("fp8_e4m3fn"), (ScaleLevel(Block2D((-2, -1), (128, 128)), "float32", True),)),
    absmax,
)
deepseek_v3 = Policy(
    fprop=GemmSpec(act_1x128, wt_128x128),
    grad_lhs=GemmSpec(act_1x128, wt_128x128),
    grad_rhs=GemmSpec(act_1x128, act_1x128),
)

# Persist and verify hardware-agnostic Policy JSON
payload = rowwise_gw_hp.to_json()
assert Policy.from_json(payload) == rowwise_gw_hp
print("Policy fingerprint:", rowwise_gw_hp.fingerprint())
```

### Writing a Custom `OperandQuantizer` With `QuantizeContext`

Implement the `OperandQuantizer` protocol on any frozen `@dataclass(frozen=True)` with plain-primitive fields to inherit
3-GEMM autodiff, `vmap` coalescing, RHT, and two-domain PRNG splitting without modifying `lignax.compute`. Always use
`ctx.quantize` and `ctx.decode` so one implementation covers both native hardware casts (with decode-only
`optimization_barrier` protection against XLA cast elision) and bit-exact integer-ALU emulation:

```python
from dataclasses import dataclass
import jax
import jax.numpy as jnp
from lignax import compute, formats
from lignax.compute import GemmSpec, HIGH_PRECISION, Policy, QuantizeContext
from lignax.qarray import QArray
from lignax.spec import Encoding, ScaleLevel, Tensor

@dataclass(frozen=True)
class ClippedInt8Quantizer:
    clip_ratio: float = 0.95

    @property
    def encoding(self) -> Encoding:
        return Encoding(formats.get("int8"), (ScaleLevel(Tensor(), "float32", True),))

    @property
    def requires_key(self) -> bool:
        return False

    @property
    def contracting_multiple(self) -> int:
        return 1

    def quantize_operand(
        self, x_canon: jax.Array, *, key: jax.Array | None, ctx: QuantizeContext
    ) -> QArray:
        del key
        x_f32 = x_canon.astype(jnp.float32)
        amax = jnp.max(jnp.abs(x_f32), keepdims=True) * jnp.float32(self.clip_ratio)
        scale = jnp.where(amax == 0.0, jnp.float32(1.0), jnp.maximum(amax / jnp.float32(127.0), jnp.float32(1e-7)))
        codes = ctx.quantize(x_f32 / scale, "int8", rounding="nearest")
        return QArray.from_parts(codes, scale, self.encoding, compute_dtype=x_canon.dtype, packed=False)

custom_policy = Policy(
    fprop=GemmSpec(ClippedInt8Quantizer(0.95), ClippedInt8Quantizer(0.99)),
    grad_lhs=HIGH_PRECISION,
    grad_rhs=HIGH_PRECISION,
)
# Custom OperandQuantizers fail closed with TypeError on Policy.to_dict() / .fingerprint().
```

## Frozen `QArray` Native Inference and QLoRA

Unpacked `QArray` weights (`packed=False`, from `lignax.convert` or `lignax.ptq.gptq`) plug directly into
`compute.linear`, `compute.dot_general`, and `compute.einsum`:

- **Native inference with `key=None`:** `fprop` uses the `QArray`'s own `encoding` directly without re-quantizing.
  Packed `QArray(packed=True)` fails closed (`ValueError`); call `lignax.unpack_tree(model)` first.
- **QLoRA backpropagation.** Partition trainable adapters from frozen `QArray`s using `lignax.partition`. `wgrad` is
  skipped completely via `SymbolicZero` tangents (zero `float8_e8m0fnu`/`int4` cotangent errors and zero dequantized
  BF16 weight copies in VJP residuals).
- **Frozen backward operands.** A compatible tensor scale or square `Block2D` weight can be transposed directly for a
  native product. For a 1D-block or per-channel weight such as `lignax.presets.mxfp8`, set `qarray_bwd="dequantize_hp"`
  to run the affected backward product in high precision. This resolves the entire pass before applying any online
  rotation. An active low-precision product with a frozen operand cannot apply an online rotation. For example, use
  `presets.nvfp4` with a frozen `nvfp4_2d` weight, or select `.with_high_precision(grad_lhs=True)` to bypass a rotated
  backward pass.

```python
from dataclasses import replace
import jax
import jax.numpy as jnp
import lignax
from lignax import compute
from lignax.compute import presets

w_fp = jax.random.normal(jax.random.key(0), (64, 64), dtype=jnp.bfloat16)
qw_2d = lignax.quantize(w_fp, lignax.presets.nvfp4_2d)  # transposition-invariant 16x16 Block2D
qw_1d = lignax.quantize(w_fp, lignax.presets.mxfp8)     # 1D Block(-1, 32)
x = jax.random.normal(jax.random.key(1), (16, 64), dtype=jnp.bfloat16)

# Native forward inference requires no PRNG key even for NVFP4
y_inf = compute.linear(x, qw_2d, policy=presets.nvfp4, backend="native", key=None)

# QLoRA backward through 2D NVFP4 weight (native dgrad, wgrad skipped automatically)
gx_2d = jax.jit(jax.grad(lambda xi: jnp.sum(compute.linear(xi, qw_2d, policy=presets.nvfp4, key=jax.random.key(2)))))(x)

# QLoRA backward through 1D MXFP8 weight via qarray_bwd="dequantize_hp"
mxfp8_qlora = replace(presets.mxfp8, qarray_bwd="dequantize_hp")
gx_1d = jax.jit(jax.grad(lambda xi: jnp.sum(compute.linear(xi, qw_1d, policy=mxfp8_qlora))))(x)
```

## Distributed Training: GSPMD (`Auto` / `Explicit`) and Manual `shard_map`

### Automatic GSPMD (`AxisType.Auto` and `AxisType.Explicit`)

Pass `shard_axes=None` (the default) for GSPMD meshes:

- **`AxisType.Auto`.** For block-scaled presets such as `mxfp8`, `nvfp4` and `mxfp4`, ensure every sharded block
  dimension satisfies `local_dim % block_size == 0`.
- **`AxisType.Explicit`:** `lignax.compute` automatically wraps execution in `jax.sharding.auto_axes`. Output sharding
  is inferred automatically for data-parallel and column-parallel layers; for row-parallel layers with a sharded
  contracting axis, pass `out_sharding=`. Test block-scaled explicit sharding on a compatible CUDA device. CPU XLA can
  lack the required Shardy custom-call rule. The four-device example uses rowwise FP8.

```python
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
from lignax import compute
from lignax.compute import presets

# Use four GPUs, or set both variables before starting Python for a four-device CPU check.
# JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4
mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("dp", "tp"), axis_types=(AxisType.Explicit, AxisType.Explicit))
x = jax.device_put(jnp.ones((64, 64), dtype=jnp.bfloat16), NamedSharding(mesh, P("dp", "tp")))
w = jax.device_put(jnp.ones((64, 64), dtype=jnp.bfloat16), NamedSharding(mesh, P(None, "tp")))

with jax.set_mesh(mesh):
    y = jax.jit(
        lambda a, b: compute.linear(a, b, policy=presets.fp8_rowwise, backend="native", out_sharding=P("dp", None))
    )(x, w)
```

### Manual 2D `shard_map` With `ShardAxes`

Inside `jax.shard_map`, pass `ShardAxes` describing which mesh axes shard `fprop`'s
`(batch, lhs_free, rhs_free, contract)` dimensions (or use the `compute.linear` constructors `ShardAxes.data_parallel`,
`ShardAxes.column_parallel`, and `ShardAxes.row_parallel`).

`lignax.compute` splits PRNG keys into two domains: stochastic rounding folds every mesh axis sharding that operand in
that GEMM (independent noise per shard), while RHT folds **only** `shard_axes.batch` (so every contracting shard draws
the bit-identical `(d,)` sign vector with zero collectives). No hidden `lax.pmax` collectives are injected inside
`shard_map`; row-parallel callers run their own `jax.lax.psum(..., "tp")` on the returned local partial sums.

Use a four-device mesh. The local contracting dimension must still align with the block and rotation sizes. This forward
example needs no random key. Each shard returns FP32 partial products and the caller sums them before converting to
BF16.

```python
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import AxisType, Mesh, PartitionSpec as P
from lignax import compute
from lignax.compute import ShardAxes, presets

mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("dp", "tp"), axis_types=(AxisType.Auto, AxisType.Auto))
axes = ShardAxes.row_parallel(tp=("tp",), dp=("dp",))

@jax.jit
@jax.shard_map(mesh=mesh, in_specs=(P("dp", "tp"), P(None, "tp")), out_specs=P("dp", None))
def row_parallel(x_local, w_local):
    partial = compute.linear(
        x_local, w_local, policy=presets.nvfp4, shard_axes=axes, preferred_element_type=jnp.float32
    )
    return jax.lax.psum(partial, "tp").astype(jnp.bfloat16)

x = jnp.ones((64, 64), dtype=jnp.bfloat16)
w = jnp.ones((64, 64), dtype=jnp.bfloat16)
y = row_parallel(x, w)
assert jnp.all(y == 64)
```

Data-dependent local scales can differ from a single-device scale. Compare sharded and unsharded losses and each weight
gradient before tuning throughput. For stochastic backward products, pass one shared step key into the mapped function
and let `shard_axes` derive the appropriate shard-specific rounding keys.

## Symbolic `jax.export` and Autodiff Boundaries

- **Symbolic `jax.export`:** Deterministic RTN `fprop` supports symbolic batch/free dimensions (`"B"`) with concrete
  contracting dimensions (including under `jax.vmap` coalescing). Exporting `scaled_matmul` passes for CUDA requires
  `disabled_checks=[jax.export.DisabledSafetyCheck.custom_call("__op$block_scaled_dot")]`. Symbolic contracting
  dimensions and symbolic stochastic shapes fail closed with `ValueError`.
- **Autodiff boundaries:** Reverse-mode AD (`jax.grad`, `jax.value_and_grad`, `jax.vjp`) is supported across
  `jax.checkpoint` and `jax.lax.scan`. Forward-mode AD (`jax.jvp`, `jax.jacfwd`) fails closed with `TypeError` and
  second-order differentiation (`grad(grad(...))`) fails closed with `NotImplementedError` uniformly across all
  backends.

## Next Steps

- [Delayed FP8 experiment](../designs/03-low-precision-compute.md#delayed-fp8-observation-experiment) covers site
  identities, history updates and unsupported execution modes. This remains a benchmark experiment.

- [FP4 operand study](../designs/03-low-precision-compute.md#fp4-backward-operand-experiment) compares the backward
  operands used by Quartet II and several controls.

- [API Reference](../reference/api/index.md#low-precision-compute-lignaxcompute) — Complete `lignax.compute` symbol
  index.

- [Formats, Encodings, and Specs](../concepts/formats-and-specs.md) — `AbsMax(e8m0_rounding=...)`, `Block2D`, and
  microscaling schemas.

- [Design 03: Low-Precision Compute](../designs/03-low-precision-compute.md) — Full architectural specification and
  multi-GPU lowering measurements.
