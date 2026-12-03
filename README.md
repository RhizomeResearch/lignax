# Lignax

Lignax is a quantization library for JAX. The repository currently contains the package scaffold.

## Development

Use Python 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked ty check .
uv run --locked mdformat --check --wrap 120 ./*.md src
```
