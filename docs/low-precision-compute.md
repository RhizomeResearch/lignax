# Low-Precision Compute (`lignax.compute`)

`lignax` `v0.3.0` ships `lignax.compute`, a PEP 562 lazy pure-JAX subpackage for native FP8, MXFP8, and NVFP4 (plus
*Provisional* MXFP4 and research FP4 recipes) training and frozen-weight inference. Accessing `lignax.compute` never
loads Design 02 (`calibrate`, `ptq`, `allocate`) or `scipy`, and triggers zero JIT compilations or GPU allocations at
import time.

One canonical-coordinate 3-GEMM engine (`fprop`, `grad_lhs` / `dgrad`, `grad_rhs` / `wgrad`) handles floating-point
training, frozen `QArray` inference and QLoRA, `jax.vmap` batch coalescing, Vision Transformer prime token counts,
multi-GPU GSPMD/`shard_map` execution, and extensible custom quantizers with deterministic two-backend dispatch
(`backend="native"` vs. `backend="emulated"`, zero silent fallback).

## Quickstart: Native FP8 and NVFP4 Training

Select a hardware-agnostic preset from `lignax.compute.presets` and call `compute.linear`, `compute.dot_general`, or
strict 2-operand `compute.einsum`. Pass a JAX PRNG `key` whenever `policy.requires_key` is `True` (stochastic rounding
or Random Hadamard Transforms):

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
#    On Blackwell B200, set require_hardware=True to guarantee native __cudnn$blockScaledDot lowering.
step_key = jax.random.key(42)

@jax.jit
def nvfp4_step(x_in, weight, key):
    def loss_fn(xi, wi):
        y = compute.linear(
            xi,
            wi,
            policy=presets.nvfp4,
            backend="native",  # use backend="emulated" as the bit-exact CPU/GPU reference oracle
            key=key,
        )
        return jnp.mean(y.astype(jnp.float32) ** 2)

    return jax.value_and_grad(loss_fn, argnums=(0, 1))(x_in, weight)

loss_nv4, (gx_nv4, gw_nv4) = nvfp4_step(x, w, step_key)
```

Notice that `T = 197` tokens (`M = 8 * 197 = 1576`) requires zero manual padding: default
`Policy(..., pad_contracting=True)` automatically zero-pads `wgrad`'s non-divisible contracting axis (`1576 -> 1584` for
FP8, `1576 -> 1600` for `scaled_matmul`) while leaving free axes unpadded for XLA to handle cleanly.

## Built-In Presets and Hardware Support

`Policy` recipes are strictly hardware-agnostic (no backend or device fields are stored in `Policy`), while execution
explicitly separates `backend="native" | "emulated"` and `require_hardware: bool = False`. `"native"` never silently
falls back to `"emulated"`—incompatible recipes raise `ComputeCompatibilityError(backend, gemm, reason)`.

| Preset (`lignax.compute.presets`) | Tier          | `fprop` (`X`, `W`)                            | `grad_lhs` / `dgrad` (`dY`, `W`)              | `grad_rhs` / `wgrad` (`dY`, `X`)                    | `requires_key` | Native Hardware Lowering                   |
| :-------------------------------- | :------------ | :-------------------------------------------- | :-------------------------------------------- | :-------------------------------------------------- | :------------- | :----------------------------------------- |
| `fp8_tensorwise`                  | `Normative`   | `fp8_e4m3fn` `Tensor()` RTN × same            | `fp8_e5m2` `Tensor()` RTN × `fp8_e4m3fn`      | `fp8_e5m2` `Tensor()` RTN × `fp8_e4m3fn`            | `False`        | `xla_fp8` (Ada / Hopper / Blackwell)       |
| `fp8_rowwise`                     | `Normative`   | `fp8_e4m3fn` `Channel((-1,))` RTN × same      | `fp8_e4m3fn` `Channel((-1,))` RTN × same      | `fp8_e4m3fn` `Channel((-1,))` RTN × same            | `False`        | `xla_fp8` (Ada / Hopper / Blackwell)       |
| `mxfp8`                           | `Normative`   | `fp8_e4m3fn` `Block(-1, 32)` E8M0-ceil × same | `fp8_e5m2` `Block(-1, 32)` E8M0-ceil × `e4m3` | `fp8_e5m2` `Block(-1, 32)` E8M0-ceil × `e4m3`       | `False`        | `scaled_matmul` (Blackwell)                |
| `nvfp4`                           | `Normative`   | `fp4` `Block(-1, 16)` RTN × `Block2D(16, 16)` | `fp4` `Block(-1, 16)` **SR** × `Block2D` RTN  | `fp4` `Block(-1, 16)` **SR** × `1D` RTN + `RHT(16)` | `True`         | `scaled_matmul` (Blackwell)                |
| `mxfp4`                           | `Provisional` | `fp4` `Block(-1, 32)` E8M0-ceil RTN × same    | `fp4` `Block(-1, 32)` E8M0-ceil **SR** × RTN  | `fp4` `Block(-1, 32)` E8M0-ceil **SR** × RTN        | `True`         | `scaled_matmul` (Blackwell, `jax>=0.12.1`) |
| `nvfp4_four_over_six`             | `Provisional` | `FourOverSix` 1D RTN × 2D RTN                 | `FourOverSix` 1D **SR** × 2D RTN              | `FourOverSix` 1D **SR** × 1D RTN + `RHT(16)`        | `True`         | `scaled_matmul` (Blackwell)                |
| `nvfp4_quartet_ii`                | `Provisional` | `FourOverSix` 1D RTN × 1D RTN                 | `MsEden(16, 128)` × same + `RHT(128)`         | `MsEden(16, 128)` × same + `RHT(128)`               | `True`         | `scaled_matmul` (Blackwell)                |

Notes:

- All microscaling compute presets (`mxfp8`, `mxfp4`) use `AbsMax(e8m0_rounding="ceil")` to prevent top-octave clipping
  across chained forward/backward GEMMs, while Layer-1 storage presets (`lignax.presets.{mxfp8, mxfp4}`) remain on OCP
  MX v1.0 `"floor"`.
- On Blackwell (`B200`, `sm_100+`), install CUDA 13 JAX wheels (`jax[cuda13]>=0.12.1` with cuBLAS `>=13.2`) for full
  native `mxfp8`, `nvfp4`, and `mxfp4` support.

## Diagnostics: `capabilities()`, `explain_policy()`, and `require_hardware=True`

`lignax.compute` runs zero hardware probes during `import`, `jax.eval_shape`, cross-platform `jax.export`, or default
`require_hardware=False` traces. Use `capabilities()` and pure-Python `explain_policy()` to inspect compatibility before
launching a run, and set `require_hardware=True` in production GPU jobs to fail closed if XLA would silently emulate
`scaled_matmul` on a CPU or pre-Blackwell GPU:

```python
import jax
import jax.numpy as jnp
from lignax import compute
from lignax.compute import presets

# 1. Pure-Python, zero-allocation, zero-probe static analysis (accepts shapes, Arrays, ShapeDtypeStructs, or QArrays)
report = compute.explain_policy(
    presets.nvfp4,
    (197, 768),
    jax.ShapeDtypeStruct((3072, 768), jnp.bfloat16),
    backend="native",
)
print(report)
assert report.compatible
assert report.grad_rhs.contracting_pad == 27  # 197 -> 224 (lcm(16, 16, 16, 32) = 32)

# 2. Lazy, memoized hardware probe (safe eagerly or inside @jax.jit via ensure_compile_time_eval)
caps = compute.capabilities()
hw_report = compute.explain_policy(presets.nvfp4, (197, 768), (3072, 768), capabilities=caps)
print("Hardware native fprop:", hw_report.fprop.hardware_native)

# 3. Fail-closed production enforcement (raises ComputeCompatibilityError if device lacks native support)
# y = compute.linear(x, w, policy=presets.nvfp4, backend="native", require_hardware=True, key=key)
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

### Coalesced `grad(vmap(checkpoint(model)))` Without `(B, N, K)` Buffers

When training Equinox or functional models via `jax.vmap(model)` (mapping activations `x` across batch size `B` while
sharing weight `w`), naive per-example `vmap` turns `wgrad` into `B` separate GEMMs and materializes a `(B, N, K)` FP32
gradient buffer before summing. With the default runtime argument `vmap_axes="coalesce"` (honored identically by
`"native"` and `"emulated"`, and kept strictly outside `Policy` JSON):

- `fprop` and `dgrad` compute lane-independent per-example `(B, 1, 1)` outer scales (`Tensor()` or NVFP4 `global_scale`)
  and coalesce all `B` examples into **one** `(1, B * T_pad, K)` hardware GEMM.
- `grad(vmap(checkpoint(model)))` executes `wgrad` as **one** coalesced `(N, B * T) @ (B * T, K)` GEMM directly into
  `(N, K)` with zero `(B, N, K)` temporary buffer.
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
    # Compiles to exactly 3 coalesced GEMMs (fprop, dgrad, wgrad) with zero (8, 3072, 768) wgrad buffer
    y = jax.vmap(
        jax.checkpoint(lambda xi: compute.linear(xi, weight, policy=presets.mxfp8, backend="native"))
    )(x_batch)
    return jnp.mean(y.astype(jnp.float32) ** 2)

loss, (gx, gw) = jax.jit(jax.value_and_grad(batched_loss, argnums=(0, 1)))(xb, w)
```

## Custom Policies, Research Recipes, and Custom `OperandQuantizer`s

Every `Policy` is a frozen, hashable PyTree-aux-safe dataclass with fail-closed JSON serialization (`to_dict()` /
`from_dict()` / `to_json()` / `from_json()` at `schema_version=1`) and canonical SHA-256 `.fingerprint()`.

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

# 3. Emulated DeepSeek-V3 1x128 x 128x128 FP8 blockwise training recipe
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
- **Zero-copy QLoRA backpropagation:** Partition trainable adapters from frozen `QArray`s using `lignax.partition`.
  `wgrad` is skipped completely via `SymbolicZero` tangents (zero `float8_e8m0fnu`/`int4` cotangent errors and zero
  dequantized BF16 weight copies in VJP residuals).
- **Transposition invariance vs. `qarray_bwd="dequantize_hp"`:** Transposition-invariant `QArray`s (`Tensor()` or square
  `Block2D`, such as `lignax.presets.nvfp4_2d`) run `dgrad` natively without dequantizing. For 1D-block or per-channel
  `QArray`s (`mxfp8`, `nvfp4`, `w4_per_channel`), set `Policy(..., qarray_bwd="dequantize_hp")` to dequantize via
  `numerics.dequantize` (zero `export_ops` `ContextVar` leakage) for that backward GEMM.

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

- **`AxisType.Auto`:** Works transparently across all presets. For block-scaled presets (`mxfp8`, `nvfp4`, `mxfp4`),
  ensure every sharded block dimension satisfies `local_dim % block_size == 0`.
- **`AxisType.Explicit`:** `lignax.compute` automatically wraps execution in `jax.sharding.auto_axes`. Output sharding
  is inferred automatically for data-parallel and column-parallel layers; for row-parallel layers with a sharded
  contracting axis, pass `out_sharding=` (mirroring `jax.lax.dot_general`):

```python
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
from lignax import compute
from lignax.compute import presets

# Requires >= 4 devices (e.g. 4 GPUs or XLA_FLAGS=--xla_force_host_platform_device_count=4)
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
`shard_map`; row-parallel callers run their own `jax.lax.psum(..., "tp")` on the returned local partial sums:

```python
from lignax.compute import ShardAxes, presets

sa_col = ShardAxes.column_parallel(tp=("tp",), dp=("dp",))
sa_row = ShardAxes.row_parallel(tp=("tp",), dp=("dp",))

# Inside jax.shard_map(..., in_specs=(P("dp", "tp"), P(None, "tp")), out_specs=P("dp", None)):
# y_local = compute.linear(x_local, w_local, policy=presets.nvfp4, key=step_key, shard_axes=sa_row,
#                          preferred_element_type=jnp.float32)
# y = jax.lax.psum(y_local, "tp").astype(jnp.bfloat16)
```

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

- [API Reference](./api-reference.md#low-precision-compute-lignaxcompute) — Complete `lignax.compute` symbol index.
- [Formats, Encodings, and Specs](./formats-and-specs.md) — `AbsMax(e8m0_rounding=...)`, `Block2D`, and microscaling
  schemas.
- [Design 03: Low-Precision Compute](./designs/03-low-precision-compute.md) — Full architectural specification and
  multi-GPU lowering measurements.
