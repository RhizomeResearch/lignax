# Lignax

Make a weight smaller, measure the error, and decide whether to recover accuracy. Lignax works directly on JAX arrays
and PyTrees. You can use every core workflow without a model framework.

## Ship a model

1. [Quantize one array](getting-started.md) and inspect reconstruction.
1. [Train with a quantized projection](tutorials/index.md) or [calibrate an existing model](how-to/index.md).
1. [Save packed codes](how-to/storage-and-export.md) and check the reloaded artifact against the quality budget.

## Test a method

Start with the [numerical contracts](concepts/index.md), then [compare calibration policies](research/index.md) on
identical inputs. The [API reference](reference/index.md) identifies provisional surfaces. For unexpected error,
placement or storage, start with [troubleshooting](troubleshooting.md).

[Offline examples](../examples/README.md) run on CPU. For integrated training see the
[Rhizome journeys](https://docs.rhizome-labs.com/journeys/).
