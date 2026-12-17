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
   target-device resolution (`_resolve_target_device`), and pure-Python zero-probe `explain_policy`.
1. `_backends.py` (Sub-tier 2) — `_NativeQuantizeContext`, `_EmulatedQuantizeContext`, cached Sylvester Hadamard
   transforms with sign folding, contracting-axis alignment & padding, and deterministic backend executors
   (`_exec_high_precision`, `_exec_xla_fp8`, `_exec_scaled_matmul`, `_exec_emulated`, `_execute_canonical_gemm`).
1. `_prim.py` (Sub-tier 3) — quarantined JAX primitives (`compute_fprop_p`, `compute_dgrad_adjoint_p`,
   `compute_wgrad_adjoint_p`), MLIR lowerings, whole-byte sub-byte residual widening (`_BYTE_DTYPES`),
   `fancy_primitive_batchers` (`vmap_axes="coalesce" | "independent"`), and `ad.primitive_transposes`.
1. `_ops.py` (Sub-tier 4) — unified module-level `@jax.custom_jvp` (`_execute_dot_jvp`,
   `.defjvp(..., symbolic_zeros=True)`), static `cache_lhs_xq` policy, `QArray`/`key` `stop_gradient` isolation,
   `AxisType.Explicit` `auto_axes` wrapper, and public entry points `dot_general`, `linear`, and strict 2-operand
   `einsum`.
1. `presets.py` (Sub-tier 5) — 4 `Normative` presets (`fp8_tensorwise`, `fp8_rowwise`, `mxfp8`, `nvfp4`) and 3
   `Provisional` presets (`mxfp4`, `nvfp4_four_over_six`, `nvfp4_quartet_ii`).
1. `__init__.py` (Sub-tier 6) — public package re-exports (`__all__`).

## Policy, Quantizer, & `QuantizeContext` Invariants

- **Strict aux-data and fail-closed JSON:** Every descriptor (`Policy`, `GemmSpec`, `RHTConfig`, `ShardAxes`, and
  built-in/custom `OperandQuantizer`s) must pass `spec.validate_aux_data_object` (plain primitives and frozen
  dataclasses only—no `Enum`s, dicts, or closures). `Policy.from_dict()` / `from_json()` reconstruct only the static
  built-in allowlist (`high_precision`, `gemm`, `qspec`, `four_over_six`, `ms_eden`, `RHTConfig`) with
  `schema_version == 1`, exact key sets, and `spec._strict_json_*` rejecting `NaN`/`Infinity`. Custom `OperandQuantizer`
  implementations fail closed with `TypeError` on `to_dict()` / `.fingerprint()`.
- **`QuantizeContext` decode-only cast-elision guard:** On `backend="native"`, `ctx.quantize` emits clamped native
  `FloatFormat.encode` on symmetric RTN `FloatFormat`s (leaving hot GEMM operands unbarriered), while `ctx.decode`
  unconditionally emits `jax.lax.optimization_barrier(codes).astype(jnp.float32)` for every `FloatFormat` so XLA's
  `simplify-fp-conversions` pass never elides `quantize -> decode` round-trips (`nvfp4` `s_block` widening,
  `FourOverSixQuantizer` RTN probes, `MsEdenQuantizer` step 2→3). `QSpecQuantizer` delegates directly to
  `numerics._quantize_raw(..., native_float_rtn=ctx.is_native)` with zero duplicated view/scale logic.
- **Scale-invariant adaptive quantizers (`FourOverSixQuantizer`, `MsEdenQuantizer`):** Both share
  `_nvfp4_global_scale_and_view` (`float32.tiny` floor) and `_quantize_positive_e4m3_scale` (`[2^-9, 448.0]` clamp).
  Zero-block normalization uses double-where guards (`safe_ab`, `safe_chunk_ab`, `safe_uv`) so `0.0` blocks never divide
  by zero. `FourOverSixQuantizer` always probes candidate scales `6` vs. `4` with deterministic RTN (never correlating
  SR noise with `argmin`), returning the winning RTN pass directly when `rounding="nearest"`. `MsEdenQuantizer` requires
  matched `rht=RHTConfig(rht_group_size)` on `GemmSpec` and stochastically rounds decode-only E4M3 micro-scales without
  re-encoding FP4 codes or clamping the subnormal `(0, 2^-9)` lower tail.
- **Canonical `QArray` contract:** `OperandQuantizer.quantize_operand(x_canon, *, key, ctx)` returns an unpacked
  `QArray` matching `spec.compute_blocked_view` keepdims shapes (`(1, 1, 1)` for `Tensor()`, `(B_flat, Free, 1)` for
  `Channel((-1,))`, `(B_flat, Free, K // b)` for `Block(-1, b)`, `(B_flat, Free // b, K // b)` for `Block2D`), unifying
  dynamic operands with frozen `QArray` inputs.

## Backend Dispatch, Probing, & Canonical GEMM Execution

- **Fail-closed two-backend split:** `backend="native"` never falls back to `backend="emulated"`.
  `classify_gemm_operands` maps each GEMM statically to `"high_precision"`, `"xla_fp8"`, `"scaled_matmul"`,
  `"emulated"`, or `"unsupported"` (raising `ComputeCompatibilityError(backend, gemm, reason)`).
- **Zero-probe tracing & lazy HLO probing:** `import lignax.compute`, `explain_policy`, and default
  `require_hardware=False` traces (`jax.eval_shape`, `jax.export`) execute zero hardware probes. When
  `require_hardware=True` (rejected on `backend="emulated"` with `ValueError`), each active non-`HIGH_PRECISION` pass
  resolves the target device (operand sharding/devices → `jax.config.jax_default_device` → `jax.devices()[0]`) and runs
  only its required memoized probe inside `jax.ensure_compile_time_eval()`, matching `"__cublas$lt$matmul$f8"` (with
  `xla_gpu_enable_triton_gemm=False` so H100/B200 autotuning cannot hide native FP8 behind Triton) or
  `"__cudnn$blockScaledDot"` on `(1, 128, 128)` tiles.
- **Bit-exact RHT sign folding:** `_apply_rht_operand` folds the tile-scoped `±1` signs into the small `(d, d)`
  Sylvester Hadamard matrix (`h_signed = H_d * signs[:, None]`) before `lax.dot_general(x_blk, h_signed, ...)`, which is
  bit-identical to `(x_blk * signs) @ H_d` while avoiding a full `(B, Free, K)` signed intermediate buffer (preventing
  multi-layer shared-input HBM inflation on GPU).
- **Symbolic-safe one-row `xla_fp8` guard:** Evaluated per canonical GEMM, `_exec_xla_fp8` applies
  `jax.lax.optimization_barrier` to both operands' FP8 codes iff
  `type(M_flat) is not int or M_flat == 1 or type(N_flat) is not int or N_flat == 1`, keeping concrete `M > 1, N > 1`
  GEMMs unbarriered and fast while preventing pre-`0.12.1` XLA from dropping FP8 rounding on 1-row/symbolic products.
- **Contracting-only padding:** Only canonical axis `-1` is zero-padded (`lcm(lhs_mult, rhs_mult, rht_d, hw_align)` when
  `pad_contracting=True`; non-divisible `K` fails closed when `pad_contracting=False`). Free axes are never padded by
  `_backends.py` (except per-example `Block2D` `T`-padding inside coalesced `vmap`); non-divisible `Block2D` free axes
  fail closed with `ComputeCompatibilityError`.

## Unified `@jax.custom_jvp`, `_prim.py` `vmap` Coalescing, & Frozen `QArray`s

- **Single `@jax.custom_jvp` + three quarantined primitives:** `_ops._execute_dot_jvp` uses
  `.defjvp(_jvp, symbolic_zeros=True)` and binds `compute_fprop_p`, `compute_dgrad_adjoint_p`, and
  `compute_wgrad_adjoint_p`.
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
    `global_scale`), pad per-example `Block2D` `T` to a multiple of `16`, flatten into one `(1, B * T_pad, K)` hardware
    GEMM, and apply `(B, 1, 1)` outer scales in the `(B, T, N)` FP32 epilogue.
  - Under `grad(vmap(f))`, `compute_wgrad_adjoint_p`'s transpose runs one coalesced `(N, B * T) @ (B * T, K)` GEMM
    directly into `(N, K)` with zero `(B, N, K)` FP32 temporary buffer. Under `vmap(grad(f))`, transpose binds
    `compute_fprop_p(grad_rhs)` first so both operands are mapped and produce exact per-example `(B, N, K)` gradients.
  - Static `cache_lhs_xq` is disabled in `_ops._compute_cache_lhs_xq` whenever `vmap_axes == "coalesce"` on outer-scaled
    formats (`Tensor()` or 2-level NVFP4) so `compute_fprop_p` stays single-output under `jax.checkpoint` and coalesced
    `wgrad` quantizes `(B * T, K)` once; it stays enabled on `vmap_axes="independent"` (e.g., `fp8_tensorwise`).
- **Frozen `QArray` rules & zero `export_ops` leakage:**
  - `QArray` and `key` leaves are wrapped in `jax.lax.stop_gradient` outside `_execute_dot_jvp` and passed positionally;
    unperturbed operands skip their adjoint primitive (`SymbolicZero`), preventing `float8_e8m0fnu`/`int4`/`key`
    cotangent crashes and skipping `wgrad` completely in QLoRA.
  - Trainable float weights keep 0-extra-byte `W` references in backward residuals (FSDP-safe). Sub-byte residual leaves
    (`int2`, `uint2`, `int4`, `uint4`, `float4_e2m1fn`) are widened to whole bytes (`_BYTE_DTYPES`) before binding into
    adjoint primitives and narrowed inside transpose so CUDA `lax.scan` can stack odd-sized residuals.
  - Internal `QArray` dequantization always calls `numerics.dequantize` directly (never `QArray.dequantize()`), keeping
    zero `export_ops.lowering_context` leakage.
  - When a `QArray` is asymmetric (`zero_point is not None`), non-`FloatFormat`, or consumed on a `HIGH_PRECISION`
    pass/slot (even under `backend="native"`), it routes through the raw original-shape `numerics.dequantize` path so
    `zero_point` is preserved. Non-transposition-invariant `QArray`s (`Block(-1, b)`, `Channel`) skip the
    `qarray_bwd="error"` rejection when the relevant backward pass or its peer slot is `HIGH_PRECISION`.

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
