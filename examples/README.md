# Offline CPU examples

From a checkout with the base dependencies installed, run each script directly.

- `python examples/packed_checkpoint.py` writes packed codes into a temporary NumPy archive and checks the decoded
  result after reload.
- `python examples/compare_ptq.py` compares rounding and GPTQ on separate calibration and evaluation records.

See the [training tutorial](../docs/tutorials/train-an-int4-projection.md) for a differentiable example.
