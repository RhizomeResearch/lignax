"""Pure-JAX low-precision matrix multiplication subsystem (FP8, MXFP8, NVFP4, MXFP4)."""

from __future__ import annotations

from lignax.compute import presets
from lignax.compute._capabilities import (
    Capabilities,
    GemmExplanation,
    PolicyExplanation,
    capabilities,
    explain_policy,
)
from lignax.compute._ops import dot_general, einsum, linear
from lignax.compute._policy import (
    HIGH_PRECISION,
    FourOverSixQuantizer,
    GemmSpec,
    HighPrecisionPass,
    MsEdenQuantizer,
    OperandQuantizer,
    Policy,
    QSpecQuantizer,
    QuantizeContext,
    RHTConfig,
    ShardAxes,
)

__all__ = [
    "HIGH_PRECISION",
    "Capabilities",
    "FourOverSixQuantizer",
    "GemmExplanation",
    "GemmSpec",
    "HighPrecisionPass",
    "MsEdenQuantizer",
    "OperandQuantizer",
    "Policy",
    "PolicyExplanation",
    "QSpecQuantizer",
    "QuantizeContext",
    "RHTConfig",
    "ShardAxes",
    "capabilities",
    "dot_general",
    "einsum",
    "explain_policy",
    "linear",
    "presets",
]
