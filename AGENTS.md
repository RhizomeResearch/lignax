# AGENTS.md

## GPU verification

- Inspect compiled temporary bytes as well as latency for codebook searches. A batched `searchsorted` can allocate
  several full-size index buffers even when the codebook has only 16 entries.
- On NixOS remote GPU hosts (e.g. `ssh desktop`, login shell `fish`), prefix non-interactive CUDA JAX runs with
  `env LD_LIBRARY_PATH=/run/opengl-driver/lib PYTHONDONTWRITEBYTECODE=1 UV_PROJECT_ENVIRONMENT=$HOME/.cache/lignax-gpu-venv`
  (and `-o cache_dir=$HOME/.cache/pytest-lignax` for `pytest`) so `libcuda.so.1` loads outside `devenv` without writing
  virtualenvs or caches into Syncthing-replicated `~/Sync` or RAM-backed `/tmp`.

## Specs and Contracts

- Authoritative specs live under `docs/designs/` and are indexed in `docs/designs/SITEMAP.md`.
- At the end of an implementation, after the checks above (`ruff`, `ty`, `pytest`, ...), update every per-directory
  `EGM.md` the change affects, following the style and format already in it. This needs no prior approval.
- When behavior evolves, mutate the existing `docs/designs/0X-*.md` spec in place rather than adding a new one. Unlike
  `EGM.md` files, changes to `docs/designs/` need approval beforehand.
- Write ephemeral EGM scratch (briefs, plans, checklists, reports) to `tmp/egm/`, which is git-ignored.
- Raw team intake goes in `tmp/intake/`, which is git-ignored. Extract its durable constraints into `docs/designs/` when
  asked, and never link `tmp/intake/` from tracked files.
