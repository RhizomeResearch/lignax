---
name: lignax
description: Use for Lignax PTQ, QAT, mixed-precision allocation, low-bit storage or compute policies on JAX PyTrees.
---

# Lignax

- Check `explain` before preparation. Plan rules use the first match. A broad weight selector can shadow a skip rule or
  quantize a task head. Check the actual reduction axes for the weight orientation.
- Keep the prepared tree for training. Resolve values inside the differentiated forward pass. Optimize the trainable
  partition only, carry the frozen partition through the step and project latent weights after updates. Conversion
  freezes codes. Re-preparing from scratch can change learned-scale initialization. See
  [lifecycle](https://docs.rhizome-labs.com/libraries/lignax/concepts/plans-and-qat.md).
- For GPTQ, exclude padding and compare input second moments before attributing fit differences to the solver. Evaluate
  reloaded candidates on separate data. See the
  [paired comparison](https://gitlab.com/rhizome-labs/public/lignax/-/blob/main/examples/compare_ptq.py).
- Distinguish the storage grid, runtime quantizer and product policy. Live sub-byte codes may occupy a byte each.
  Measure packed bytes including scales and padding. Native dispatch alone does not establish hardware acceleration.
  Check local block alignment after sharding and supply keys for stochastic backward products. See
  [compute policies](https://docs.rhizome-labs.com/libraries/lignax/how-to/low-precision-compute.md).

Use `rhizome` for integration and permission-gated issue reports.
