# Troubleshooting

| Symptom                         | First check                                                 | Correction                                                                        |
| ------------------------------- | ----------------------------------------------------------- | --------------------------------------------------------------------------------- |
| A layer stays floating          | Inspect `lignax.explain` for dead rules and matched paths   | Put exclusions before broad selectors and check the shape                         |
| A checkpoint exceeds the budget | Compare live and packed `nbytes`                            | Include scale arrays and final-axis padding in the estimate                       |
| Gradients move an initial scale | Inspect `lignax.leaf_roles`                                 | Build optimizer state from `partition` and keep frozen leaves out of weight decay |
| GPTQ varies between runs        | Compare input order, valid masks and `InputStats.hessian()` | Reuse the same streaming order and solver settings                                |
| A product runs slowly           | Inspect `explain_policy` and backend capabilities           | Qualify native support separately from numerical emulation                        |

Run [the checkpoint example](../examples/packed_checkpoint.py) to isolate storage from training. See
[calibration](how-to/calibration-and-ptq.md) and [compute](how-to/low-precision-compute.md) for more diagnostics.
