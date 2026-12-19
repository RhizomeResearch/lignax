# Calibration, Post-Training Quantization, and Mixed-Precision Allocation

Lignax loads the calibration, post-training quantization (PTQ) and allocation modules and their dependencies on demand.
The examples below use the base [installation](../getting-started.md#installation). Run the numerical examples in order.
They use synthetic inputs, so you can skip the optional dataset helpers.

The single-budget solver (`allocate_lp_hull`) uses Python and NumPy. For multiple budgets, `allocate_milp` uses SciPy's
HiGHS solver. Install the optional extra from PyPI.

```sh
pip install 'lignax[milp]>=0.3,<0.4'
```

## Loading and Streaming Calibration Datasets

Stream batches into `lignax.calibrate.Histogram` or `lignax.ptq.InputStats` without keeping past activations in memory.
Both use split `uint32` counters to count exactly beyond $2^{32}$ with `jax_enable_x64=False`. Compatible histograms
merge integer bin counts exactly within the 64-bit range. `InputStats` adds FP32 Gram matrices, sums and absolute sums.
Those can depend on batch boundaries and merge order. For reproducible comparisons, reuse the same batches and merge
order, and compare floating-point results with tolerances.

### Text / LLM Calibration (`allenai/c4` and `Salesforce/wikitext`)

For a first calibration run, sample 128 sequences of up to 2,048 tokens from representative text. The helper uses
Hugging Face `datasets` and a tokenizer with a configured padding token. It reads consecutive examples from C4
(`allenai/c4`, `"en"`) or WikiText-2 (`Salesforce/wikitext`, `"wikitext-2-raw-v1"`). Shuffle or stratify the stream for
your deployment domain. Pass the boolean token mask (`shape == (batch, seq_len)`) to
`InputStats.observe(..., valid_mask=mask)` and `Histogram.observe(..., valid_mask=mask[..., None])` to exclude padding.

```python
from collections.abc import Iterator
import jax.numpy as jnp


def stream_c4_token_batches(
    ds, tokenizer,
    *,
    num_samples: int = 128,
    seq_len: int = 2048,
    batch_size: int = 8,
) -> Iterator[tuple[jnp.ndarray, jnp.ndarray]]:
    """Yield (input_ids, valid_mask) batches from C4 or WikiText-2 without downloading full shards."""
    ids_buf, mask_buf = [], []
    collected = 0

    for row in ds:
        text = row["text"].strip()
        if not text:
            continue
        enc = tokenizer(
            text,
            truncation=True,
            max_length=seq_len,
            padding="max_length",
            return_attention_mask=True,
        )
        ids_buf.append(enc["input_ids"])
        mask_buf.append(enc["attention_mask"])
        collected += 1

        if len(ids_buf) == batch_size:
            yield (
                jnp.asarray(ids_buf, dtype=jnp.int32),
                jnp.asarray(mask_buf, dtype=jnp.bool_),
            )
            ids_buf.clear()
            mask_buf.clear()
        if collected >= num_samples:
            break

    if ids_buf:
        yield (
            jnp.asarray(ids_buf, dtype=jnp.int32),
            jnp.asarray(mask_buf, dtype=jnp.bool_),
        )

def tiny_tokenizer(text, **options):
    return {"input_ids": [len(text), 0], "attention_mask": [1, 0]}


ids, valid = next(stream_c4_token_batches([{"text": "test"}], tiny_tokenizer, seq_len=2))
assert ids.tolist() == [[4, 0]] and valid.tolist() == [[True, False]]
```

Pass a streaming iterable of C4 or WikiText-2 rows as `ds`. Keep the same tokenizer and padding policy for both.

### Vision / ViT Calibration (`ILSVRC/imagenet-1k` or Grain Iterators)

Use the preprocessing and image layout expected by your model. The helper below assumes access to the ImageNet-1K
training split through `datasets`. Convert source images to RGB in your preprocessing function. You can also stream
batches from a local Grain or Parquet iterator. Keep evaluation samples separate.

```python
from collections.abc import Iterator
import jax.numpy as jnp
import numpy as np


def stream_imagenet_batches(
    ds, preprocess_fn,
    *,
    num_samples: int = 512,
    batch_size: int = 32,
) -> Iterator[jnp.ndarray]:
    """Stream normalized (B, C, H, W) bfloat16 ImageNet-1K calibration batches."""
    batch = []
    seen = 0
    for row in ds:
        img = row["image"]
        batch.append(preprocess_fn(img))  # returns float32 (C, H, W) numpy array
        seen += 1
        if len(batch) == batch_size:
            yield jnp.asarray(np.stack(batch, axis=0), dtype=jnp.bfloat16)
            batch.clear()
        if seen >= num_samples:
            break
    if batch:
        yield jnp.asarray(np.stack(batch, axis=0), dtype=jnp.bfloat16)

images = [{"image": np.ones((4, 4, 3), dtype=np.float32)}]
x = next(stream_imagenet_batches(images, lambda img: img.transpose(2, 0, 1)))
assert x.shape == (1, 3, 4, 4)
```

## Single-Pass Outlier-Safe Range Calibration (`lignax.calibrate`)

`Histogram.observe` defaults to `layout="log_linear"`. Its 2,305 signed bins use five mantissa bits for magnitudes in
$[2^{-20}, 2^{16})$. Exact zeros are counted separately to reduce contention in sparse activations. Smaller and larger
nonzero magnitudes land in the corresponding edge bins. Check the underflow and overflow counts in the diagnostics when
choosing `exp_min` and `exp_max`.

```python
import jax
import jax.numpy as jnp
import lignax
from lignax import calibrate

# Stream batches with heavy outliers and padded token masks in one pass
hist: calibrate.Histogram | None = None
for step in range(8):
    acts = jax.random.normal(jax.random.key(step), (4, 128, 256), dtype=jnp.bfloat16)
    acts = acts.at[0, 0, 0].set(500.0)  # one outlier per batch
    token_mask = jnp.ones((4, 128), dtype=jnp.bool_).at[:, 120:].set(False)

    batch_h = calibrate.Histogram.observe(
        acts,
        lignax.presets.a8_static_per_tensor,
        layout="log_linear",
        valid_mask=token_mask[..., None],  # broadcast across hidden axis
    )
    hist = batch_h if hist is None else calibrate.Histogram.merge(hist, batch_h)

assert hist is not None

# Search candidate ranges using estimated error from the histogram.
cal = calibrate.mse(hist, lignax.presets.a8_static_per_tensor)
assert bool(jnp.all(cal.diagnostics.valid))
print("Clipped range:", float(cal.r_min), float(cal.r_max))
print("Clipped fraction:", float(cal.diagnostics.clipping_fraction))

# Freeze a scalar activation scale for inference or Q/DQ export.
static_q = cal.to_static_quantizer(lignax.presets.a8_static_per_tensor)

# Or initialize a trainable symmetric scale for QAT.
learned_q = cal.to_learned_quantizer(lignax.presets.a8_learned_per_tensor)
```

`a8_learned_per_tensor` learns one scale with no gradient multiplier. To opt in to LSQ gradient scaling, see
[learnable scales and asymmetric zero points](../concepts/plans-and-qat.md#learnable-scales-and-asymmetric-zero-points).

For multi-host calibration, gather device histograms to CPU and call `calibrate.Histogram.merge_host(host_histograms)`
(pure NumPy `uint64`, zero JAX device dispatch). For weight presets with `range=Learned()` (such as
`presets.w4_per_channel`) or `Block`/`Block2D` encodings (`mxfp4`, `nvfp4`, `nf4`), pass the weight array directly to
`calibrate.estimate_scales(w, spec)` or `calibrate.mse(w, spec)`.

## Second-Order Matrix PTQ and `GPTQ` (`lignax.ptq`)

Use `factor_hessian` to compute $U^\top U = H_{\text{damped}}^{-1}$ in FP32, in the chosen column order with dead
columns decoupled. One reversed Cholesky and a triangular solve avoid factoring an explicitly rounded inverse, which can
lose positive definiteness. The static-shape, left-looking `gptq` solver uses `jax.lax.scan` and supports INT4, UINT4,
NF4, MXFP4 and NVFP4, including NVFP4 2D.

For exact replay, save the fitted `QArray` values, scales, zero points and format metadata. A seed fixes the inputs, but
two fresh GPU compilations can accumulate the same FP32 products in different orders even with `Precision.HIGHEST`.
Small differences in the input second moment can change discrete codes. To investigate, compare the Hessians and factors
before comparing the codes and scales. For a controlled refit on the same hardware and software, start a fresh process
with `XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_gpu_exclude_nondeterministic_ops"` and
`JAX_ENABLE_COMPILATION_CACHE=false`. These [OpenXLA settings](https://openxla.org/xla/determinism) can slow execution
or reject a program that lacks a deterministic kernel. Measure deployment performance separately.

### Single-Layer `GPTQ` and `OIHW` Conv `gptq_conv`

```python
import jax
import jax.numpy as jnp
import lignax
from lignax import ptq

# 1. Accumulate empirical Hessian H = (X^T X) / N across streamed activation batches
stats: ptq.InputStats | None = None
for step in range(4):
    x_batch = jax.random.normal(jax.random.key(step), (8, 64, 128), dtype=jnp.bfloat16)
    mask = jnp.ones((8, 64), dtype=jnp.bool_)
    cur = ptq.InputStats.observe(x_batch, valid_mask=mask)
    stats = cur if stats is None else ptq.InputStats.merge(stats, cur)

assert stats is not None

# 2. Factor once and reuse across sibling projections (e.g. q_proj / k_proj / v_proj)
h_factor = ptq.factor_hessian(stats, percdamp=0.01, actorder=True)
assert bool(h_factor.status.converged)

w_q = jax.random.normal(jax.random.key(10), (128, 128), dtype=jnp.bfloat16)
w_k = jax.random.normal(jax.random.key(11), (64, 128), dtype=jnp.bfloat16)

q_wq, diag_q = ptq.gptq(w_q, h_factor, lignax.presets.w4_per_channel, return_info=True)
q_wk = ptq.gptq(w_k, h_factor, lignax.presets.w4_per_channel)

# 3. Inspect post-PTQ QArray scale and saturation health
health = lignax.quantizer_health({"q": q_wq, "k": q_wk}, include_qarray=True)
```

Call `ptq.gptq_conv(w_conv, stats, spec, out_axis=...)` with `InputStats` from flattened input patches of width
`C_in * kH * kW`. Flatten each patch in the same order as the kernel's input axes. Matching the width alone can silently
pair the wrong features.

| Kernel layout  | `out_axis` | Patch order before flattening | Per-output scale granularity |
| -------------- | ---------- | ----------------------------- | ---------------------------- |
| Equinox `OIHW` | `0`        | channel, height, width        | `Channel((-3, -2, -1))`      |
| Flax `HWIO`    | `-1`       | height, width, channel        | `Channel((-4, -3, -2))`      |

For a custom column order, call `factor_hessian` with a concrete permutation before tracing the solve. This checks each
index and rejects duplicates.

### Bounded-Memory Model PTQ with `quantize_plan`

`ptq.quantize_plan` applies `"gptq"`, `"mse"`, or `"rtn"` across a `QuantPlan` or `PlanManifest`. Here both projections
receive the same activations. Give them one statistics key so GPTQ requests the statistics and factors the Hessian once.
Share a key only when the inputs agree, including their feature order.

```python
model = {"attn": {"q": w_q, "k": w_k}}
plan = lignax.QuantPlan(rules=[lignax.Rule(pattern="attn.*", spec=lignax.presets.w4_per_channel)])
stats_groups = {"attn.q": "attn_in", "attn.k": "attn_in"}
stats_store = {"attn_in": stats}

q_model, ptq_report = ptq.quantize_plan(
    model,
    plan,
    stats_store.get,
    stats_groups=stats_groups,
    method="gptq",
    actorder=True,
)
assert all(isinstance(weight, lignax.QArray) for weight in q_model["attn"].values())
print(ptq_report)
```

For larger models, replace `stats_store.get` with a loader that reads one group at a time. GPTQ releases its
$O(d_{\text{in}}^2)$ factor between groups. Budget separately for the model, outputs, solver workspace and any
statistics retained by your loader.

Pass a `QuantPlan` to retain rounding choices such as `floor`. A `PlanManifest` records encodings and compute dtypes and
uses nearest rounding for a new fit. Review the magnitude of any `regression_warnings`. The fitted and RTN losses use
different FP32 calculations. Even identical codes can give a small difference.

For multi-GPU solves, use row-sharded weights with `P("tp", None)`. GPTQ counts nonfinite entries locally during the
scan. Frozen and per-row dynamic grids need no communication between shards inside the column loop. A shared dynamic
grid requires a reduction per group. Eager `gptq` and `magr` move column-sharded weights to divisible row partitions or
replicate them, then restore each output's compatible axes. Call `gptq` outside an enclosing `jax.jit` to also keep the
diagnostic RTN solve local to the row owners.

### Researcher Building Blocks: Soft-Rounding (`AdaRound`), `QEP` / `GPTAQ`, and `MagR`

For [AdaRound](https://proceedings.mlr.press/v119/nagel20a.html), optimize `v_param` in your block reconstruction loop.
Use the interpolation fractions for the rounding penalty, then harden the learned decisions.

```python
brackets = ptq.grid_brackets(w_q, lignax.presets.w4_per_channel)
v_param = ptq.soft_round_init(w_q, brackets)
fraction = ptq.rectified_sigmoid(v_param)
w_soft = ptq.soft_round(v_param, brackets)
```

For asymmetric compensation, collect paired layer inputs from the float and quantized upstream networks. Use the same
valid rows in the same order for both second moments. Here per-token fake quantization of one unpadded batch simulates
upstream error. Use `alpha=1.0` for the full [GPTAQ](https://proceedings.mlr.press/v267/li25dn.html) correction or a
value between zero and one for a partial [QEP](https://arxiv.org/abs/2504.09629) correction.

```python
x = x_batch.reshape(-1, w_q.shape[1]).astype(jnp.float32)
x_tilde = lignax.fake_quant(x, lignax.presets.a8_dynamic_per_token)
h_tilde = ptq.InputStats.observe(x_tilde).hessian()
cross_cov_g = jnp.matmul(x_tilde.T, x - x_tilde, precision=jax.lax.Precision.HIGHEST) / x.shape[0]
h_tilde_factor = ptq.factor_hessian(h_tilde, actorder=True)
assert bool(h_tilde_factor.status.converged)
w_target = ptq.asymmetric_weight_target(w_q, cross_cov_g, h_tilde_factor, alpha=1.0)
w_target = ptq.magr(w_target, h_tilde, alpha=1e-4)  # optional
q_gptaq = ptq.gptq(
    w_target,
    h_tilde_factor,
    lignax.presets.w4_per_channel,
    compute_dtype=w_q.dtype,
)
```

[MagR](https://arxiv.org/abs/2406.00800) is an optional per-row proximal solve. Start with `alpha=1e-4`, `ridge=1e-4`
and `num_iters=200` for empirical second moments, then measure the deployed error. The
[author implementation](https://github.com/AozhongZhang/MagR/blob/main/MagR.py) normalizes its activations. Here the
penalty uses the supplied Gram's units. If you multiply that Gram by a constant, multiply both `alpha` and `ridge` by
the same constant. A finite power iteration only estimates the step size. The solver rejects a row that increases its
FP32 objective. This check alone cannot guarantee an improvement after quantization.

For CLoQ, use `ptq.factor_hessian(h, keep_root=True)` to retain the triangular whitening factor as well as its inverse.
Each retained root costs another `4 * d_in**2` bytes. Leave it off for GPTQ alone.

## Mixed-Precision Sensitivity Scoring and Allocation (`lignax.allocate`)

`lignax.allocate` separates additive per-group sensitivity scoring (`SensitivityTable` JSON) from knapsack solving:

1. **Score candidate encodings** with additive proxies (`score_sse`, `score_hessian_trace`, or `score_fisher_diagonal`)
   and exact storage costs (`candidate_storage_bits`, including `encoding=None` for `"keep_float"` baselines). Sharded
   scoring jobs can merge disjoint layer tables via `SensitivityTable.merge_groups` or data-parallel shards via
   `SensitivityTable.merge_samples`. The latter requires a positive `sample_count` per group and computes a
   sample-weighted mean. Supply per-sample averages for the same candidates across shards.
1. **Solve the bit budget** using `allocate_lp_hull` (a continuous LP lower bound and a feasible discrete assignment
   when possible), multi-budget `allocate_milp` (`lignax[milp]`), or validation-driven `bisect_budget`.
1. **Compile to a `QuantPlan`** via `result.to_quant_plan(table, choice_specs)` and pass directly to `ptq.quantize_plan`
   or `lignax.prepare`.

Check `result.report.status` and `exact_budget_slack` before using the plan. For MILP, `mip_rel_gap` controls when HiGHS
may stop. A verified assignment can still have a positive gap, especially when competing losses differ by many orders of
magnitude. `feasible_time_limit` includes a checked assignment. A timeout without an incumbent raises `TimeoutError`. A
missing gap can mean an unrepresentably large ratio, so inspect the two damage bounds.

```python
import lignax
from lignax import allocate, ptq

choice_specs = {
    "nf4": lignax.presets.make_nf4(block_size=32),
    "w8": lignax.presets.w8_per_channel,
    "keep_float": None,
}

groups = []
total_params = 0
for name, w in model["attn"].items():
    path = f"attn.{name}"
    total_params += w.size
    cands = []
    for cid, spec in choice_specs.items():
        q_cand = w if spec is None else ptq.gptq(w, h_factor, spec)
        dmg = (
            0.0
            if spec is None
            else float(allocate.score_hessian_trace(w, q_cand, stats))
        )
        bits = allocate.candidate_storage_bits(
            [(w.shape, w.dtype)], None if spec is None else spec.encoding
        )
        cands.append(allocate.CandidateScore(cid, dmg, {"storage_bits": bits}))
    groups.append(
        allocate.GroupSensitivity(
            group_id=path, members=(path,), candidates=tuple(cands)
        )
    )

table = allocate.SensitivityTable(groups=tuple(groups), metric="hessian_trace")

# Budget for one W8 and one NF4 projection, including the scales.
budget_bits = allocate.budget_from_avg_bits(total_params, avg_bits=6.25)
result = allocate.allocate_lp_hull(table, budget=budget_bits)
assert result.report.status != "infeasible"
print(result.report)

mixed_plan = result.to_quant_plan(table, choice_specs)
coverage = lignax.explain(model, mixed_plan)
assert set(coverage.matched) == set(stats_groups)
assert coverage.quantized_bits <= budget_bits
```
