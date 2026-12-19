# AGENTS.md

## GPU verification

- Test native sub-byte reads in a fused CUDA reduction. An isolated decode misses dropped INT4 nibbles and a compiler
  crash on a scaled INT2 finiteness check, even with JAX 0.12.1. Run
  `pytest tests/test_formats_conformance.py -k 'read_both_signed or two_bit_casts'` in a fresh process.
- When GPU GPTQ digests change between fresh compilations, compare `InputStats.hessian()` first. Even
  `Precision.HIGHEST` leaves kernel selection open. Use the
  [controlled refit settings](docs/how-to/calibration-and-ptq.md) to isolate autotuning from input or solver changes.
- Inspect compiled temporary bytes as well as latency for codebook searches. A batched `searchsorted` can allocate
  several full-size index buffers even when the codebook has only 16 entries.
- Test eager resharding on both explicit and automatic meshes. On an explicit mesh, `with_sharding_constraint` asserts
  placement. Use `jax.device_put` to move an eager array between layouts.
- Test stochastic rounding with split `rbg` keys. JAX can repeat the two seed words in both halves of a four-word key,
  so folding the halves by unconditional XOR makes different seeds draw identical noise.
- On NixOS remote GPU hosts (e.g. `ssh desktop`, login shell `fish`), prefix non-interactive CUDA JAX runs with
  `env LD_LIBRARY_PATH=/run/opengl-driver/lib PYTHONDONTWRITEBYTECODE=1 UV_PROJECT_ENVIRONMENT=$HOME/.cache/lignax-gpu-venv`
  (and `-o cache_dir=$HOME/.cache/pytest-lignax` for `pytest`) so `libcuda.so.1` loads outside `devenv` without writing
  virtualenvs or caches into Syncthing-replicated `~/Sync` or RAM-backed `/tmp`.
- Custom JAX primitives lowering to `jax.nn.scaled_matmul` must be registered in
  `jax._src.dispatch.prim_requires_devices_during_lowering`, and sharded block-scaled dimensions under GSPMD
  `AxisType.Auto` must keep `local_dim % block_size == 0` (smaller local blocks can silently corrupt outputs). On
  Blackwell (`sm_100+`), use `jax[cuda13]>=0.12.1` (cuBLAS `>= 13.2`) for native `mxfp8`, `nvfp4`, and `mxfp4`.
- When inspecting differentiated GEMMs, check for live primitives after batching. Independent `vmap` in `_fprop_batch`
  can lower the product to ordinary operations, even when coalesced batching retains the primitive.

## Specs and Contracts

- Authoritative specs live under `docs/designs/` and are indexed in `docs/designs/SITEMAP.md`.
- At the end of an implementation, after the checks above (`ruff`, `ty`, `pytest`, ...), update every per-directory
  `EGM.md` the change affects, following the style and format already in it. This needs no prior approval.
- When behavior evolves, mutate the existing `docs/designs/0X-*.md` spec in place rather than adding a new one. Unlike
  `EGM.md` files, changes to `docs/designs/` need approval beforehand.
- Write ephemeral EGM scratch (briefs, plans, checklists, reports) to `tmp/egm/`, which is git-ignored.
- Raw team intake goes in `tmp/intake/`, which is git-ignored. Extract its durable constraints into `docs/designs/` when
  asked, and never link `tmp/intake/` from tracked files.

## Public changes

Read the package and target EGM before editing. Start at [the guide index](docs/index.md). For changes to code or
approved designs, check public annotations, guide links, examples and the
[packaged skill](src/lignax/.agents/skills/lignax/SKILL.md). Update the affected contracts together. Coordinate
cross-library changes with the starter, journeys and orchestration skill. Report significant unchanged surfaces with a
reason. Run the [offline checks](docs/dev/index.md) on four logical CPU devices.

For implementation or design changes without a documentation edit, include `Documentation impact: <reason>` in the merge
request. Update `docs/redirects.json` when moving a published page.
