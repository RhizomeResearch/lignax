# Calibration, Post-Training Quantization, and Mixed-Precision Allocation

`lignax` `v0.2.0` ships three PEP 562 lazy submodules—`lignax.calibrate`, `lignax.ptq`, and `lignax.allocate`—for
single-pass outlier-safe activation calibration, second-order matrix Post-Training Quantization (`GPTQ`, `GPTAQ`, and
stateless `AdaRound` soft-rounding primitives), and hardware-agnostic mixed-precision bit allocation.

Accessing `lignax.calibrate`, `lignax.ptq`, or `lignax.allocate` loads only the requested submodule, keeping base
`import lignax` lightweight (`jax` + `ml_dtypes` only). Exact multi-budget Mixed-Integer Linear Programming
(`allocate_milp`) uses SciPy's HiGHS solver via the optional `milp` extra:

```sh
pip install 'lignax[milp]'
```

Single-budget allocation (`allocate_lp_hull`) runs in pure Python/NumPy with zero SciPy dependency.

## Loading and Streaming Calibration Datasets

Both `lignax.calibrate.Histogram` and `lignax.ptq.InputStats` are associative, commutative, bounded-memory monoids
backed by split-`uint32` 64-bit counters (safe beyond $2^{32}$ elements even under JAX's default
`jax_enable_x64=False`). You only need a single-pass Python iterator yielding batches—never cache full activation
tensors in RAM or HBM.

### Text / LLM Calibration (`allenai/c4` and `Salesforce/wikitext`)

Standard `GPTQ` and activation-range calibration typically stream 128–512 sequences of 2,048 tokens from **C4**
(`allenai/c4`, `"en"`) or **WikiText-2** (`Salesforce/wikitext`, `"wikitext-2-raw-v1"`). When sequences are padded, pass
the boolean token mask (`shape == (batch, seq_len)`) as `valid_mask` to `InputStats.observe` and
`valid_mask=mask[..., None]` to `Histogram.observe` so padding tokens never skew range tails or Hessian diagonals:

```python
from collections.abc import Iterator
import jax.numpy as jnp


def stream_c4_token_batches(
    tokenizer,
    *,
    dataset_name: str = "allenai/c4",
    dataset_config: str = "en",
    num_samples: int = 128,
    seq_len: int = 2048,
    batch_size: int = 8,
) -> Iterator[tuple[jnp.ndarray, jnp.ndarray]]:
    """Yield (input_ids, valid_mask) batches from C4 or WikiText-2 without downloading full shards."""
    from datasets import load_dataset  # external loader (not a lignax dependency)

    ds = load_dataset(dataset_name, dataset_config, split="train", streaming=True)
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
```

To switch from C4 to WikiText-2, pass `dataset_name="Salesforce/wikitext", dataset_config="wikitext-2-raw-v1"`.

### Vision / ViT Calibration (`ILSVRC/imagenet-1k` or Grain Iterators)

For Vision Transformers and CNNs (`AdaRound`, `RepQ-ViT`, `HAWQ-V3`, `FIMA-Q`), stream 256–1,024 preprocessed validation
or training images from **ImageNet-1K** (`ILSVRC/imagenet-1k`) or a local Grain / Parquet shard iterator:

```python
from collections.abc import Iterator
import jax.numpy as jnp
import numpy as np


def stream_imagenet_batches(
    preprocess_fn,
    *,
    num_samples: int = 512,
    batch_size: int = 32,
) -> Iterator[jnp.ndarray]:
    """Stream normalized (B, C, H, W) bfloat16 ImageNet-1K calibration batches."""
    from datasets import load_dataset

    ds = load_dataset("ILSVRC/imagenet-1k", split="train", streaming=True)
    batch = []
    seen = 0
    for row in ds:
        img = row["image"].convert("RGB")
        batch.append(preprocess_fn(img))  # returns float32 (C, H, W) numpy array
        seen += 1
        if len(batch) == batch_size:
            yield jnp.asarray(np.stack(batch, axis=0), dtype=jnp.bfloat16)
            batch.clear()
        if seen >= num_samples:
            break
    if batch:
        yield jnp.asarray(np.stack(batch, axis=0), dtype=jnp.bfloat16)
```

## Single-Pass Outlier-Safe Range Calibration (`lignax.calibrate`)

`Histogram.observe` defaults to `layout="log_linear"`, partitioning IEEE-754 exponents $[2^{-20}, 2^{16})$ with 5
mantissa bits (`2,305` monotonic signed bins, `1.56%–3.125%` relative bin width) plus fused parallel zero-bin extraction
so post-ReLU exact zeros cause zero GPU atomic contention.

```python
import jax
import jax.numpy as jnp
import lignax
from lignax import calibrate

# Stream batches with heavy outliers and padded token masks in one pass
hist: calibrate.Histogram | None = None
for step in range(8):
    acts = jax.random.normal(jax.random.key(step), (4, 128, 256), dtype=jnp.bfloat16)
    acts = acts.at[0, 0, 0].set(500.0)  # rare 500x activation spike
    token_mask = jnp.ones((4, 128), dtype=jnp.bool_).at[:, 120:].set(False)

    batch_h = calibrate.Histogram.observe(
        acts,
        lignax.presets.a8_static_per_tensor,
        layout="log_linear",
        valid_mask=token_mask[..., None],  # broadcast across hidden axis
    )
    hist = batch_h if hist is None else calibrate.Histogram.merge(hist, batch_h)

assert hist is not None

# Solve format-exact minimum-MSE (or percentile / minmax) clipping range
cal = calibrate.mse(hist, lignax.presets.a8_static_per_tensor)
print("Clipped range:", float(cal.r_min), float(cal.r_max))
print("Clipped fraction:", float(cal.diagnostics.clipping_fraction))

# Bridge to a frozen StaticQuantizer (0D scale for Tensor(), ready for mode='qdq' ONNX export)
static_q = cal.to_static_quantizer(lignax.presets.a8_static_per_tensor)

# Or warm-start a trainable LSQ/LSQ+ LearnedQuantizer for QAT
learned_q = cal.to_learned_quantizer(lignax.presets.a8_learned_per_tensor)
```

For multi-host calibration, gather device histograms to CPU and call `calibrate.Histogram.merge_host(host_histograms)`
(pure NumPy `uint64`, zero JAX device dispatch). For weight presets with `range=Learned()` (such as
`presets.w4_per_channel`) or `Block`/`Block2D` encodings (`mxfp4`, `nvfp4`, `nf4`), pass the weight array directly to
`calibrate.estimate_scales(w, spec)` or `calibrate.mse(w, spec)`.

## Second-Order Matrix PTQ and `GPTQ` (`lignax.ptq`)

`lignax.ptq` implements single-reversed-Cholesky `factor_hessian` ($U^\top U = H_{\text{damped}}^{-1}$ in `float32`
`Precision.HIGHEST`, avoiding double-Cholesky condition squaring) and a static-shape left-looking `jax.lax.scan` `gptq`
solver across all Lignax formats (`int4`, `uint4`, `nf4`, `mxfp4`, `nvfp4`, `nvfp4_2d`).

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

w_q = jax.random.normal(jax.random.key(10), (128, 128), dtype=jnp.bfloat16)
w_k = jax.random.normal(jax.random.key(11), (64, 128), dtype=jnp.bfloat16)

q_wq, diag_q = ptq.gptq(w_q, h_factor, lignax.presets.w4_per_channel, return_info=True)
q_wk = ptq.gptq(w_k, h_factor, lignax.presets.w4_per_channel)

# 3. Inspect post-PTQ QArray scale and saturation health
health = lignax.quantizer_health({"q": q_wq, "k": q_wk}, include_qarray=True)
```

For N-D convolution weights (such as Equinox `OIHW` `(C_out, C_in, kH, kW)` or Flax `HWIO`) paired with unfolded
`im2col` patch `InputStats` of width `d_in = C_in * kH * kW`, call `ptq.gptq_conv(w_conv, stats, spec, out_axis=0)`.

### Bounded-Memory Model PTQ with `quantize_plan`

`ptq.quantize_plan` applies `"gptq"`, `"mse"`, or `"rtn"` across a `QuantPlan` or `PlanManifest`. Supplying a lazy
`Callable[[str], InputStats | None]` provider and `stats_groups` keeps peak HBM bounded to **one** active
$O(d_{\text{in}}^2)$ `HessianFactor` at a time while factoring shared inputs once per sibling group:

```python
plan = lignax.QuantPlan(
    rules=[
        lignax.Rule(pattern="**.bias", skip=True),
        lignax.Rule(min_ndim=2, spec=lignax.presets.w4_per_channel),
    ]
)

stats_groups = {
    "blocks.0.attn.q_proj": "blocks.0.attn_in",
    "blocks.0.attn.k_proj": "blocks.0.attn_in",
    "blocks.0.attn.v_proj": "blocks.0.attn_in",
}

q_model, ptq_report = ptq.quantize_plan(
    model,
    plan,
    lambda group_key: load_saved_input_stats(group_key),  # lazy per-group loader
    stats_groups=stats_groups,
    method="gptq",
    actorder=True,
)
print(ptq_report)  # JSON-serializable via ptq_report.to_json()
```

Under GSPMD multi-GPU Tensor Parallelism, `gptq` and `magr` execute row-sharded `P("tp", None)` weights with zero
inner-loop collectives and automatically reshard eager column-sharded `P(None, "tp")` or 2D `P("fsdp", "tp")` weights
transiently to row-sharded layout during the solve before restoring output shardings.

### Researcher Building Blocks: Soft-Rounding (`AdaRound`), `QEP` / `GPTAQ`, and `MagR`

`lignax.ptq` exposes stateless primitives for external block-reconstruction loops (Nagel et al., ICML 2020), asymmetric
upstream-drift compensation (Arai et al., 2025 `QEP`; Li et al., ICML 2025 `GPTAQ`), and single-leaf proximal
$\ell_\infty$ weight-magnitude preprocessing (Zhang et al., NeurIPS 2024 `MagR`, *Provisional*):

```python
# 1. Stateless rectified-sigmoid soft rounding (zero-NaN VJP at saturated outliers)
brackets = ptq.grid_brackets(w_q, lignax.presets.w4_per_channel)
v_param = ptq.soft_round_init(w_q, brackets)
w_soft = ptq.soft_round(v_param, brackets)  # plug into an external block-reconstruction loss

# 2. Asymmetric pre-shift (float32) + optional MagR preprocessing before GPTQ
# G = (X_tilde^T @ (X - X_tilde)) / N, H_tilde = (X_tilde^T @ X_tilde) / N
h_tilde_factor = ptq.factor_hessian(h_tilde, actorder=True)
w_target = ptq.asymmetric_weight_target(w_q, cross_cov_g, h_tilde_factor, alpha=1.0)
w_target = ptq.magr(w_target, h_tilde, alpha=1e-4)
q_gptaq = ptq.gptq(
    w_target,
    h_tilde_factor,
    lignax.presets.w4_per_channel,
    compute_dtype=w_q.dtype,
)
```

## Mixed-Precision Sensitivity Scoring and Allocation (`lignax.allocate`)

`lignax.allocate` separates additive per-group sensitivity scoring (`SensitivityTable` JSON) from knapsack solving:

1. **Score candidate encodings** with strictly additive metrics (`score_sse`, `score_hessian_trace`, or
   `score_fisher_diagonal`) and exact storage costs (`candidate_storage_bits`, including `encoding=None` for
   `"keep_float"` baselines). Sharded scoring jobs can merge disjoint layer tables via `SensitivityTable.merge_groups`
   or data-parallel shards via `SensitivityTable.merge_samples`.
1. **Solve the bit budget** using zero-SciPy `allocate_lp_hull` (millisecond Sinha-Zoltners lower-hull solver reporting
   an exact continuous LP `lower_bound` and `optimality_gap`), multi-budget `allocate_milp` (`lignax[milp]`), or
   validation-driven `bisect_budget`.
1. **Compile to a `QuantPlan`** via `result.to_quant_plan(table, choice_specs)` and pass directly to `ptq.quantize_plan`
   or `lignax.prepare`.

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
for path, w in [("attn.qkv", w_q), ("mlp.down", w_k)]:
    total_params += w.size
    cands = []
    for cid, spec in choice_specs.items():
        q_cand = w if spec is None else ptq.gptq(w, h_factor, spec)
        dmg = 0.0 if spec is None else float(allocate.score_hessian_trace(w, q_cand, stats))
        bits = allocate.candidate_storage_bits(
            [(w.shape, w.dtype)], None if spec is None else spec.encoding
        )
        cands.append(allocate.CandidateScore(cid, dmg, {"storage_bits": float(bits)}))
    groups.append(allocate.GroupSensitivity(group_id=path, members=(path,), candidates=tuple(cands)))

table = allocate.SensitivityTable(groups=tuple(groups), metric="hessian_trace")

# Target 5.0 average bits per parameter with zero SciPy import
budget_bits = allocate.budget_from_avg_bits(total_params, avg_bits=5.0)
result = allocate.allocate_lp_hull(table, budget=budget_bits)
print(result.report)

mixed_plan = result.to_quant_plan(table, choice_specs)
```
