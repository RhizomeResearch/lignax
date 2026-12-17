"""Lignax: JAX-only quantization core spine."""

from __future__ import annotations

import importlib
import importlib.metadata
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from lignax import allocate, calibrate, compute, ptq

from lignax import export_ops, formats, numerics, packing, paths, presets, spec
from lignax.errors import (
    ComputeCompatibilityError,
    LignaxError,
    PartitionedNodeError,
    PlanCompatibilityError,
)
from lignax.formats import (
    CodebookFormat,
    FloatFormat,
    Format,
    IntFormat,
)
from lignax.hygiene import (
    clip_latent,
    grid_flip_fraction,
    quantization_snr,
    quantized_codes,
    quantizer_health,
    quantizer_health_host,
    tree_nbytes,
)
from lignax.lifecycle import (
    convert,
    converted_template,
    prepare,
    prepared_template,
    resolve,
    strip,
    with_compute_dtype,
)
from lignax.numerics import (
    dequantize,
    fake_quant,
    representable_range,
)
from lignax.packing import (
    deserialise_filter_spec,
    pack_values_host,
    unpack_values_host,
    validate_codes_host,
    validate_packed_values_host,
)
from lignax.paths import validate_node_integrity
from lignax.plan import (
    And,
    ManifestEntry,
    MaxNdim,
    MinNdim,
    MinSize,
    Not,
    Or,
    Pattern,
    PlanManifest,
    PlanReport,
    QuantPlan,
    Rule,
    TypeQualname,
    apply_plan,
    compile_plan,
    explain,
    extract_manifest,
    verify_plan_compatibility,
)
from lignax.qarray import (
    QArray,
    gather,
    pack_tree,
    quantize,
    unpack_tree,
    validate_sharding,
)
from lignax.quantizer import (
    DynamicQuantizer,
    FakeQuantized,
    LearnedQuantizer,
    StaticQuantizer,
)
from lignax.roles import (
    combine,
    decay_mask,
    leaf_roles,
    partition,
    roles,
    trainable_mask,
)
from lignax.rounding import (
    GradientEstimator,
    inward_clip,
    round_to,
    ste_clipped,
    ste_identity,
)
from lignax.spec import (
    AbsMax,
    Block,
    Block2D,
    Channel,
    CustomRangeEstimator,
    Encoding,
    EncodingLayout,
    Fixed,
    Learned,
    MinMax,
    QSpec,
    RangeEstimator,
    ScaleLevel,
    Tensor,
    absmax,
    fixed,
    learned,
    minmax,
    per_channel_conv2d,
    per_channel_linear,
    per_token,
    storage_bits,
)

__version__ = importlib.metadata.version("lignax")

__all__ = [
    "AbsMax",
    "And",
    "Block",
    "Block2D",
    "Channel",
    "CodebookFormat",
    "ComputeCompatibilityError",
    "CustomRangeEstimator",
    "DynamicQuantizer",
    "Encoding",
    "EncodingLayout",
    "FakeQuantized",
    "Fixed",
    "FloatFormat",
    "Format",
    "GradientEstimator",
    "IntFormat",
    "Learned",
    "LearnedQuantizer",
    "LignaxError",
    "ManifestEntry",
    "MaxNdim",
    "MinMax",
    "MinNdim",
    "MinSize",
    "Not",
    "Or",
    "PartitionedNodeError",
    "Pattern",
    "PlanCompatibilityError",
    "PlanManifest",
    "PlanReport",
    "QArray",
    "QSpec",
    "QuantPlan",
    "RangeEstimator",
    "Rule",
    "ScaleLevel",
    "StaticQuantizer",
    "Tensor",
    "TypeQualname",
    "__version__",
    "absmax",
    "allocate",
    "apply_plan",
    "calibrate",
    "clip_latent",
    "combine",
    "compile_plan",
    "compute",
    "convert",
    "converted_template",
    "decay_mask",
    "dequantize",
    "deserialise_filter_spec",
    "explain",
    "export_ops",
    "extract_manifest",
    "fake_quant",
    "fixed",
    "formats",
    "gather",
    "grid_flip_fraction",
    "inward_clip",
    "leaf_roles",
    "learned",
    "minmax",
    "numerics",
    "pack_tree",
    "pack_values_host",
    "packing",
    "partition",
    "paths",
    "per_channel_conv2d",
    "per_channel_linear",
    "per_token",
    "prepare",
    "prepared_template",
    "presets",
    "ptq",
    "quantization_snr",
    "quantize",
    "quantized_codes",
    "quantizer_health",
    "quantizer_health_host",
    "representable_range",
    "resolve",
    "roles",
    "round_to",
    "spec",
    "ste_clipped",
    "ste_identity",
    "storage_bits",
    "strip",
    "trainable_mask",
    "tree_nbytes",
    "unpack_tree",
    "unpack_values_host",
    "validate_codes_host",
    "validate_node_integrity",
    "validate_packed_values_host",
    "validate_sharding",
    "verify_plan_compatibility",
    "with_compute_dtype",
]

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {"allocate", "calibrate", "compute", "ptq"}
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"lignax.{name}")
        globals()[name] = mod
        return mod
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
