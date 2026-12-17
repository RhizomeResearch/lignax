# `src/lignax/compute/` Engineering Guide

This subpackage implements Lignax's pure-JAX low-precision matrix multiplication subsystem
([Design 03](../../../docs/designs/03-low-precision-compute.md), Tier 11 of `src/lignax/`). It is exposed lazily as
`lignax.compute` via PEP 562 `__getattr__` in `src/lignax/__init__.py` and is bidirectionally import-disjoint from
Design 02 (`calibrate`, `ptq`, `allocate`) and `scipy` (verified by AST and runtime tests in
`tests/test_export_ops.py`).

## Internal Runtime Import DAG (`0..6`)

Runtime imports inside `src/lignax/compute/` (excluding `if TYPE_CHECKING:` blocks) must strictly follow this 7-sub-tier
acyclic order, importing only strictly lower sub-tiers within `compute/` and Tiers `0..10` of `src/lignax/`:

0. `_policy.py` (Sub-tier 0) — `HighPrecisionPass`, `HIGH_PRECISION`, `RHTConfig`, `QuantizeContext`, `OperandQuantizer`
   protocol, 4-role `ShardAxes` (`data_parallel`, `column_parallel`, `row_parallel`), built-in quantizers
   (`QSpecQuantizer`, `FourOverSixQuantizer`, `MsEdenQuantizer`), `GemmSpec`, `Policy` (`.requires_key`,
   `.with_high_precision`, strict JSON via `spec._strict_json_*`, `.fingerprint()`), 9-way PRNG splitting, canonical
   `dimension_numbers` normalization, `QArray` canonicalization, and `classify_gemm_operands`.
1. `_capabilities.py` (Sub-tier 1) — host-only `Capabilities`, `GemmExplanation`, `PolicyExplanation` (with `__str__`
   and `.to_dict()`), lazy per-lowering HLO probing (`capabilities`, `_probe_fn`, `_clear_capabilities_cache`),
   target-device resolution (`_resolve_target_device`), alignment and frozen peer resolution shared with execution, and
   pure-Python zero-probe `explain_policy`. Map `GemmExplanation.misaligned_axes` to original dimensions using the
   product's canonical order. Preserve `contracting`, `batch`, `lhs_free` and `rhs_free` in both Python and JSON so
   callers never need to parse the diagnostic message.
1. `_backends.py` (Sub-tier 2) — `_NativeQuantizeContext`, `_EmulatedQuantizeContext`, cached Sylvester Hadamard
   transforms with sign folding, contracting-axis alignment & padding, and deterministic backend executors
   (`_exec_high_precision`, `_exec_xla_fp8`, `_exec_scaled_matmul`, `_exec_emulated`, `_execute_canonical_gemm`).
1. `_prim.py` (Sub-tier 3) — quarantined JAX primitives (`compute_fprop_p`, `compute_dgrad_adjoint_p`,
   `compute_wgrad_adjoint_p`), MLIR lowerings, whole-byte sub-byte residual widening (`_whole_byte_dtype`,
   `_to_whole_bytes`), `fancy_primitive_batchers` (`vmap_axes="coalesce" | "independent"`), and
   `ad.primitive_transposes`.
1. `_ops.py` (Sub-tier 4) — unified module-level `@jax.custom_jvp` (`_execute_dot_jvp`,
   `.defjvp(..., symbolic_zeros=True)`), static activation residual selection, `QArray`/`key` `stop_gradient` isolation,
   `AxisType.Explicit` `auto_axes` wrapper, and public entry points `dot_general`, `linear`, and strict 2-operand
   `einsum`.
1. `presets.py` (Sub-tier 5) — 5 `Normative` presets (`fp8_tensorwise`, `fp8_rowwise`, `mxfp8`, `mxfp8_hybrid`, `nvfp4`)
   and 3 `Provisional` presets (`mxfp4`, `nvfp4_four_over_six`, `nvfp4_quartet_ii`).
1. `__init__.py` (Sub-tier 6) — public package re-exports (`__all__`).

## Policy, Quantizer, & `QuantizeContext` Invariants

- **Strict aux-data and fail-closed JSON:** Every descriptor (`Policy`, `GemmSpec`, `RHTConfig`, `ShardAxes`, and
  built-in/custom `OperandQuantizer`s) must pass `spec.validate_aux_data_object` (plain primitives and frozen
  dataclasses only—no `Enum`s, dicts, or closures). `Policy.from_dict()` / `from_json()` reconstruct only the static
  built-in allowlist (`high_precision`, `gemm`, `qspec`, `four_over_six`, `ms_eden`, `RHTConfig`) with an exact key set
  per version. Version 1 preserves independent casts and the original JSON fingerprint. Version 2 requires the boolean
  `backward_from_forward`. `spec._strict_json_*` rejects `NaN` and `Infinity`. A `Policy` containing a custom
  `OperandQuantizer` raises `TypeError` on serialization and fingerprinting.
- **`QuantizeContext` decode-only cast-elision guard:** On `backend="native"`, `ctx.quantize` emits clamped native
  `FloatFormat.encode` on symmetric RTN `FloatFormat`s (leaving hot GEMM operands unbarriered), while `ctx.decode`
  unconditionally emits `jax.lax.optimization_barrier(codes).astype(jnp.float32)` for every `FloatFormat` so XLA's
  `simplify-fp-conversions` pass never elides `quantize -> decode` round-trips (`nvfp4` `s_block` widening,
  `FourOverSixQuantizer` RTN probes, `MsEdenQuantizer` step 2→3). `QSpecQuantizer` delegates directly to
  `numerics._quantize_raw(..., native_float_rtn=ctx.is_native)` with zero duplicated view/scale logic.
- **Scale selection.** The nonzero FP32 scale floor is `float32.tiny` for `fp8_tensorwise` and `fp8_rowwise`. For
  `nvfp4`, preserve `_NVFP4_SCALE_FLOOR` on the outer scale so the smallest E4M3 block scale still gives a normal FP32
  step. Use E4M3 for all three `mxfp8` products. `mxfp8_hybrid` uses E5M2 on incoming gradients. Both use a ceiling
  scale per 32 values. Refer to the
  [format comparison](../../../docs/designs/03-low-precision-compute.md#mxfp8-gradient-formats) before changing either
  preset. Preserve nonfinite peaks with `numerics._abs_for_amax`. A nonfinite element invalidates the block's dynamic
  UE8M0 scale (`0xff`). Validate inputs for finiteness at the training or inference boundary.
- **Adaptive NVFP4 quantizers.** `_nvfp4_global_scale_and_view` uses a nonzero global floor of `float32.tiny / 2**-9` so
  a minimum E4M3 micro-scale still gives a normal FP32 step. An all-zero tensor uses global scale one. Normalize block
  peaks with `rounding._grid_divide` and divide the result by six with `numerics._peak_scale` to keep E4M3 ties stable.
  Compute FP4 codes with `_grid_divide` on the combined step. Four Over Six compares the difference of squared errors in
  one reduction. It shifts the global scale by a power of two and splits its significand to preserve near ties without
  widening full operands. It favours six on an error tie and draws fresh stochastic rounding only on request. MS-EDEN
  uses matching `RHTConfig(rht_group_size)`, the ratio of squared norm to decoded inner product over the entire rotation
  group, and an epsilon guard scaled by its squared peak. Only the corrected E4M3 scales use stochastic rounding,
  retaining the subnormal tail below `2**-9`. Memoize its immutable encoding by validated block size. The key space is
  bounded by the divisors of supported RHT group sizes.
- **Canonical `QArray` contract:** `OperandQuantizer.quantize_operand(x_canon, *, key, ctx)` returns an unpacked
  `QArray` matching `spec.compute_blocked_view` keepdims shapes (`(1, 1, 1)` for `Tensor()`, `(B_flat, Free, 1)` for
  `Channel((-1,))`, `(B_flat, Free, K // b)` for `Block(-1, b)`, `(B_flat, Free // b, K // b)` for `Block2D`), unifying
  dynamic operands with frozen `QArray` inputs.

## Backend Dispatch, Probing, & Canonical GEMM Execution

- **Fail-closed two-backend split:** `backend="native"` never falls back to `backend="emulated"`.
  `classify_gemm_operands` maps each GEMM statically to `"high_precision"`, `"xla_fp8"`, `"scaled_matmul"`,
  `"emulated"`, or `"unsupported"`. For an unsupported pair, `explain_policy` reports the classifier's reason and
  execution raises `ComputeCompatibilityError(backend, gemm, reason)`.
- **Zero-probe tracing & lazy HLO probing:** `import lignax.compute`, `explain_policy`, and default
  `require_hardware=False` traces (`jax.eval_shape`, `jax.export`) execute zero hardware probes. When
  `require_hardware=True` (rejected on `backend="emulated"` with `ValueError`), each active non-`HIGH_PRECISION` pass
  resolves the target device (operand sharding/devices → `jax.config.jax_default_device` → `jax.devices()[0]`) and runs
  only its required memoized probe inside `jax.ensure_compile_time_eval()`, matching `"__cublas$lt$matmul$f8"` (with
  `xla_gpu_enable_triton_gemm=False` so H100/B200 autotuning cannot hide native FP8 behind Triton) or
  `"__cudnn$blockScaledDot"` on `(1, 128, 128)` tiles. Hardware support is a device capability. Verify every performance
  claim on the actual compiled shapes.
- **Bit-exact RHT sign folding:** `_apply_rht_operand` folds the tile-scoped `±1` signs into the small `(d, d)`
  Sylvester Hadamard matrix (`h_signed = H_d * signs[:, None]`) before `lax.dot_general(x_blk, h_signed, ...)`, which is
  bit-identical to `(x_blk * signs) @ H_d` while avoiding a full `(B, Free, K)` signed intermediate buffer (preventing
  multi-layer shared-input HBM inflation on GPU).
- **Symbolic-safe one-row `xla_fp8` guard:** Evaluated per canonical GEMM, `_exec_xla_fp8` applies
  `jax.lax.optimization_barrier` to both operands' FP8 codes iff
  `type(M_flat) is not int or M_flat == 1 or type(N_flat) is not int or N_flat == 1`, keeping concrete `M > 1, N > 1`
  GEMMs unbarriered and fast while preventing pre-`0.12.1` XLA from dropping FP8 rounding on 1-row/symbolic products.
  Small native FP8 dots use `Precision.HIGHEST` and FP32 accumulation. For `K=16` and either symbolic free dimensions or
  `K * (M + N) < 100`, append 16 zeros to avoid a short XLA path that multiplies FP8 codes in FP16.
- **Canonical padding.** `_compute_contracting_pad` uses the least common multiple of both operand requirements,
  rotation width and backend alignment. If `pad_contracting=False`, incompatible K fails. Free-axis blocks require
  aligned extents in ordinary calls. A coalesced floating LHS can pad each lane's rows before folding lanes into one
  product. `_axis_block_size` respects which axes an emulated custom 1D or 2D tile actually spans, including the
  canonical batch axis.

## Unified `@jax.custom_jvp`, `_prim.py` `vmap` Coalescing, & Frozen `QArray`s

- **Single `@jax.custom_jvp` + three quarantined primitives:** `_ops._execute_dot_jvp` uses
  `.defjvp(_jvp, symbolic_zeros=True)` and binds `compute_fprop_p`, `compute_dgrad_adjoint_p`, and
  `compute_wgrad_adjoint_p`. Both adjoint primitives use `_adjoint_primitive` with one static flag identifying the
  floating tangent. The operand leaves after that tangent describe its peer. Preserve this order in shape inference,
  batching and transpose rules.
  - `compute_fprop_p` registers no JVP rule, so `grad(grad(...))` raises `NotImplementedError` uniformly across all
    backends.
  - `compute_dgrad_adjoint_p` and `compute_wgrad_adjoint_p` raise `TypeError` in both `def_impl` and MLIR lowering, so
    forward-mode AD (`jax.jvp`, `jax.jacfwd`) fails closed across all backends. Their batchers include an all-unmapped
    `batch_dims` fast-path so `jax.jacfwd` (which maps tangents only) reaches the adjoint `TypeError` cleanly rather
    than raising an internal `vmap` error.
- **`vmap_axes="coalesce" | "independent"` (strictly outside `Policy`):** Honored identically on `"native"` and
  `"emulated"`:
  - Coalesces when `vmap_axes == "coalesce"`, `lhs` is mapped, `rhs` is unmapped, and `key` is unmapped (mapped `key`
    under `"coalesce"` raises `ValueError`; both operands mapped dispatches independently).
  - `fprop` and `dgrad` compute lane-independent per-example `(B, 1, 1)` outer scales (`Tensor()` or NVFP4
    `global_scale`), pad each blocked lane to its own free-axis tile size, flatten into one `(1, B * T_pad, K)` hardware
    GEMM, and apply `(B, 1, 1)` outer scales in the `(B, T, N)` FP32 epilogue.
  - Under `grad(vmap(f))`, `compute_wgrad_adjoint_p`'s transpose runs one coalesced `(N, B * T) @ (B * T, K)` GEMM
    directly into `(N, K)` with zero `(B, N, K)` FP32 temporary buffer. Under `vmap(grad(f))`, transpose binds
    `compute_fprop_p(grad_rhs)` first so both operands are mapped and produce exact per-example `(B, N, K)` gradients.
  - A mapped **frozen activation** with an outer scale and quantized incoming gradient is an exception. Use independent
    weight-gradient products in that case, preserving each cotangent scale. This can materialize a per-lane
    weight-gradient buffer.
  - `_ops` considers caching the activation for dW only with two floating inputs and no contracting padding.
    `_compute_cache_lhs_xq` requires a symmetric `FloatFormat` grid and aligned free-axis blocks. Direct reuse requires
    the same deterministic, transpose-invariant quantizer without a forward or dW rotation. Coalesced outer scales
    prevent such reuse. `backward_from_forward=True` instead decodes the saved activation before applying the backward
    grid, so it can retain one set of scales per lane. When replaying a cast, restore the original padding, decode to
    FP32 and slice off padding before transpose. Replay X before collapsing lanes and W from its existing floating
    reference. This path requires deterministic forward casts with no forward RHT. Whole `HIGH_PRECISION` passes use the
    original floats.
- **Frozen `QArray` rules & zero `export_ops` leakage:**
  - `QArray` and `key` leaves are wrapped in `jax.lax.stop_gradient` outside `_execute_dot_jvp` and passed positionally;
    unperturbed operands skip their adjoint primitive (`SymbolicZero`), preventing `float8_e8m0fnu`/`int4`/`key`
    cotangent crashes and skipping `wgrad` completely in QLoRA.
  - Trainable float weights keep references to the original `W` in backward residuals. For a native backward RHS blocked
    along the free axis, preserve the pre-transpose barrier in `_transpose_bwd_peer`. Otherwise XLA can keep full-size
    quantization intermediates alive across layers. Check both cases in `test_multilayer_nvfp4_sr_temp_hbm_bounded`.
  - Sub-byte residual leaves (`int2`, `uint2`, `int4`, `uint4`, `float4_e2m1fn`) are widened to whole bytes
    (`_whole_byte_dtype`, `_to_whole_bytes`) before binding into adjoint primitives and narrowed inside transpose so
    CUDA `lax.scan` can stack odd-sized residuals. Use the same signed-lane read as the dequantizer when widening saved
    operands. A direct INT4 to INT8 cast can still drop every other value in a fused reduction.
  - Internal `QArray` dequantization always calls `numerics.dequantize` directly (never `QArray.dequantize()`), keeping
    zero `export_ops.lowering_context` leakage.
  - Use the raw original-shape path for emulation, missing canonical encodings, asymmetric grids and non-floating codes.
    `raw_qarray_perm=None` denotes a canonical operand. An empty tuple is a valid permutation for a frozen scalar.
  - Resolve `_frozen_backward_pass` before constructing emulation slots. The `qarray_bwd="dequantize_hp"` fallback for a
    non-transposable peer replaces the whole product, including any RHT. An explicit high-precision peer slot already
    permits decoding. An active low-precision product with an online RHT rejects a frozen peer on either backend.
  - For zero contracting width, preserve `linear` bias broadcasting and its gradient, and apply any `einsum` output
    permutation. No matrix product is needed.

## Distributed Sharding, PRNG Splitting, & XLA/CUDA Pitfalls

- **Two-domain 9-way PRNG splitting:** Subkeys derive via `fold_in(fold_in(key, gemm_id), role_id)`
  (`{fprop: 0, grad_lhs: 1, grad_rhs: 2} × {lhs_sr: 0, rhs_sr: 1, rht: 2}`). Under `shard_map` with `ShardAxes`, SR
  roles fold over all mesh axes sharding that operand's axes in that GEMM, whereas `rht` folds **only**
  `shard_axes.batch`, keeping tile-scoped `(d,)` RHT sign vectors bit-identical across contracting shards with zero
  collectives. `lignax.compute` never injects hidden `lax.pmax` collectives inside `shard_map`.
- **`AxisType.Explicit` via `auto_axes`:** When `jax.sharding.get_abstract_mesh().explicit_axes` is non-empty, `_ops.py`
  infers `out_sharding` via `jax.eval_shape` on `ShapeDtypeStruct` proxies for `QArray` operands (raising JAX's
  `ShardingTypeError` when contracting axes are sharded without explicit `out_sharding=`) and wraps `_execute_dot_jvp`,
  `linear` `bias`, `einsum` post-transpose, and 0-length short-circuit outputs in
  `jax.sharding.auto_axes(..., out_sharding=resolved_out_sharding)`.
- **Manual `shard_map(..., check_vma=True)` VMA propagation:** `_prim.py`'s abstract evaluations propagate the union of
  operand `manual_axis_type` (`vma`) via `_union_manual_axis_type` / `_shaped_array` (mirroring `jax.lax.dot_general`),
  and `_ops.py`'s `_align_operand_vma` aligns operand VMAs with public `jax.lax.pcast(..., to="varying")` before binding
  into `_execute_dot_jvp`, so `jax.shard_map(..., check_vma=True)` + `jax.value_and_grad` passes without VMA mismatches.
- **JAX/XLA pitfalls to preserve:**
  - `compute_fprop_p` **must** be registered in `jax._src.dispatch.prim_requires_devices_during_lowering` because
    `jax.nn.scaled_matmul` uses `@custom_partitioning` requiring `ShardingContext.device_assignment` during MLIR
    lowering.
  - Under GSPMD `AxisType.Auto` (verified on JAX `0.12.1`), sharding a matrix across a mesh axis such that a
    block-scaled contracting axis has `local_dim < block_size` (e.g., `mxfp8` `M=32` across `dp=2` giving
    `M_local=16 < 32` in `wgrad`) can silently corrupt `jax.nn.scaled_matmul` outputs; callers must keep
    `local_dim % block_size == 0` on sharded block-scaled dimensions.
  - On CUDA, `jax.lax.scan` cannot slice a pre-stacked sub-byte `int4`/`uint4` input leaf whose per-slice element count
    ends inside a byte (e.g., `(3, 13, 13)` = `84.5` bytes); pre-stacked `QArray` scan inputs must be byte-aligned per
    slice (e.g., `(3, 14, 13)`), while odd-sized `QArray`s produced inside the scan body compile cleanly via
    `_prim.py`'s whole-byte residual widening.
  - In `_capabilities._probe_fn`, branch on `hasattr(jax.sharding, "make_single_device_sharding")` before touching
    `jax.sharding.SingleDeviceSharding` so `jax>=0.12.1` emits zero deprecation warnings while remaining `0.11.2`-safe.
  - On Blackwell `B200` (`sm_100`, `jax==0.12.1` with `jax[cuda13]`): all four capability flags report `True`,
    `AxisType.Explicit` `auto_axes` succeeds on CUDA `scaled_matmul` (`mxfp8`, `nvfp4`, `mxfp4`, forward and
    `value_and_grad`), and `grad(vmap(checkpoint(linear)))` emits exactly 3 `__cudnn$blockScaledDot` custom calls with
    zero `(B, N, K)` FP32 temporary buffer. On `jax==0.11.2` + `ml-dtypes==0.5.0`, `mxfp8`/`nvfp4` lower natively while
    `native_scaled_matmul_mxfp4` reports `False`.
  - On Hopper `8×H100 SXM` (`sm_90`, `jax==0.12.1` with `jax[cuda13]`): `native_fp8=True`, block-scaled flags `False`
    (rejected fail-closed under `require_hardware=True`), multi-layer NVFP4 SR temporary HBM stays bounded, and 4-GPU
    NVLink `AxisType.Auto`, `AxisType.Explicit` (row-parallel with `out_sharding`), and manual `shard_map` match
    1-device references within tolerance on forward and `value_and_grad`.
