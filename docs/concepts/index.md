# What changes during quantization?

An [encoding](formats-and-specs.md) describes the grid and the stored scale layout. A `QSpec` adds a way to estimate the
range, round the weights and propagate gradients. Keeping these separate allows two training recipes to target the same
storage format.

A [plan](plans-and-qat.md) selects leaves. Preparation wraps them, resolution supplies values for a forward pass, and
conversion freezes the codes. A [compute policy](../how-to/low-precision-compute.md) independently controls how products
and their gradients run.

For example, INT4 checkpoint storage can coexist with floating-point products. Measure the file after packing and the
actual product backend separately.
