# Does calibration improve the deployed projection?

Run `python examples/compare_ptq.py` from the repository root. The [experiment](../../examples/compare_ptq.py) fits GPTQ
on correlated inputs and evaluates on new rows from the same distribution. It holds the floating weights and INT4 grid
fixed. Direct rounding is the control.

Compare mean squared projection error and packed bytes. The reconstruction objective weights errors by the empirical
input second moment. A smaller weight error alone need not yield a better projection. The example makes no assumption
that GPTQ wins.

To test calibration sensitivity, repeat with fewer calibration rows, then change only their distribution. Keep the final
split sealed while selecting damping. For each seed record the solver status, sample count and error of both arms. Use
[learned scales](../tutorials/train-an-int4-projection.md) as a separate training-budget experiment.

See [method references](references.md) and [additional solvers](../how-to/calibration-and-ptq.md).
