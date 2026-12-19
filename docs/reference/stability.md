# Stability and compatibility

Lignax 0.3 targets Python 3.12+ and JAX 0.11.2+. Normative interfaces include the core grids, plan lifecycle, packed
storage and the core compute policies. Consult the tier labels in the [API map](api/index.md) before depending on an
extension.

Codebooks, odd integer widths, MagR, the export seam and research FP4 recipes are provisional. Pin the version for
experiments that depend on them. Store the plan manifest, source version, compute dtype, shape and scale layout with a
checkpoint. Validate against a template before reuse.

The CPU reference tests cover decoded arithmetic and logical sharding. Hardware dispatch and throughput require a
separate backend check. See the [compute capability table](../how-to/low-precision-compute.md) and
[release history](../../CHANGELOG.md).
