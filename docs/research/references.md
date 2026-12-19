# Methods and evidence

- [GPTQ](https://arxiv.org/abs/2210.17323) motivates sequential reconstruction using second-order information. The
  [offline experiment](../../examples/compare_ptq.py) tests one projection on synthetic inputs.
- [Learned Step Size Quantization](https://arxiv.org/abs/1902.08153) motivates the
  [scale gradient](../concepts/plans-and-qat.md). Check the reduction axes and clipping rule when comparing
  implementations.
- [AdaRound](https://proceedings.mlr.press/v119/nagel20a.html) and
  [GPTAQ](https://proceedings.mlr.press/v267/li25dn.html) address rounding choices and upstream errors. The
  [PTQ guide](../how-to/calibration-and-ptq.md) describes the inputs required by each method.
- [Quartet II](https://arxiv.org/abs/2601.22813) motivates separate operand policies for gradients. See
  [compute recipes](../how-to/low-precision-compute.md) for what the CPU reference can establish.
