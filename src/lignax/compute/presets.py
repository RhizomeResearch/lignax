"""Built-in hardware-aligned low-precision compute Policy presets."""

from __future__ import annotations

from dataclasses import replace

from lignax import formats
from lignax import presets as core_presets
from lignax.compute._policy import (
    FourOverSixQuantizer,
    GemmSpec,
    MsEdenQuantizer,
    Policy,
    RHTConfig,
)
from lignax.spec import (
    AbsMax,
    Channel,
    Encoding,
    QSpec,
    ScaleLevel,
    Tensor,
    absmax,
)

# ---------------------------------------------------------------------------
# Normative Presets (Ada / Hopper / Blackwell)
# ---------------------------------------------------------------------------

_FP8_E4_TENSOR = QSpec(
    encoding=Encoding(
        format=formats.get("fp8_e4m3fn"),
        scales=(ScaleLevel(Tensor(), "float32", True),),
    ),
    range=absmax,
    rounding="nearest",
)
_FP8_E5_TENSOR = QSpec(
    encoding=Encoding(
        format=formats.get("fp8_e5m2"),
        scales=(ScaleLevel(Tensor(), "float32", True),),
    ),
    range=absmax,
    rounding="nearest",
)
_FP8_E4_ROWWISE = QSpec(
    encoding=Encoding(
        format=formats.get("fp8_e4m3fn"),
        scales=(ScaleLevel(Channel((-1,)), "float32", True),),
    ),
    range=absmax,
    rounding="nearest",
)

fp8_tensorwise: Policy = Policy(
    fprop=GemmSpec(_FP8_E4_TENSOR, _FP8_E4_TENSOR),
    grad_lhs=GemmSpec(_FP8_E5_TENSOR, _FP8_E4_TENSOR),
    grad_rhs=GemmSpec(_FP8_E5_TENSOR, _FP8_E4_TENSOR),
)

fp8_rowwise: Policy = Policy(
    fprop=GemmSpec(_FP8_E4_ROWWISE, _FP8_E4_ROWWISE),
    grad_lhs=GemmSpec(_FP8_E4_ROWWISE, _FP8_E4_ROWWISE),
    grad_rhs=GemmSpec(_FP8_E4_ROWWISE, _FP8_E4_ROWWISE),
)

_MXFP8_E4_CEIL = replace(core_presets.mxfp8, range=AbsMax("ceil"))
_MXFP8_E5_CEIL = replace(
    _MXFP8_E4_CEIL,
    encoding=replace(_MXFP8_E4_CEIL.encoding, format=formats.get("fp8_e5m2")),
)

mxfp8: Policy = Policy(
    fprop=GemmSpec(_MXFP8_E4_CEIL, _MXFP8_E4_CEIL),
    grad_lhs=GemmSpec(_MXFP8_E5_CEIL, _MXFP8_E4_CEIL),
    grad_rhs=GemmSpec(_MXFP8_E5_CEIL, _MXFP8_E4_CEIL),
)

_NVFP4_1D_RTN = core_presets.nvfp4
_NVFP4_1D_SR = replace(core_presets.nvfp4, rounding="stochastic")
_NVFP4_2D_RTN = core_presets.nvfp4_2d

# NVIDIA arXiv:2509.25149: SR on dY gradients, RTN on activations and weights, 16x16 RHT on wgrad.
nvfp4: Policy = Policy(
    fprop=GemmSpec(_NVFP4_1D_RTN, _NVFP4_2D_RTN),
    grad_lhs=GemmSpec(_NVFP4_1D_SR, _NVFP4_2D_RTN),
    grad_rhs=GemmSpec(_NVFP4_1D_SR, _NVFP4_1D_RTN, rht=RHTConfig(16)),
)

# ---------------------------------------------------------------------------
# Provisional Presets (Blackwell / Research)
# ---------------------------------------------------------------------------

_MXFP4_CEIL_RTN = replace(core_presets.mxfp4, range=AbsMax("ceil"))
_MXFP4_CEIL_SR = replace(_MXFP4_CEIL_RTN, rounding="stochastic")

mxfp4: Policy = Policy(
    fprop=GemmSpec(_MXFP4_CEIL_RTN, _MXFP4_CEIL_RTN),
    grad_lhs=GemmSpec(_MXFP4_CEIL_SR, _MXFP4_CEIL_RTN),
    grad_rhs=GemmSpec(_MXFP4_CEIL_SR, _MXFP4_CEIL_RTN),
)

_FOS_1D_RTN = FourOverSixQuantizer(core_presets.nvfp4.encoding, rounding="nearest")
_FOS_1D_SR = FourOverSixQuantizer(core_presets.nvfp4.encoding, rounding="stochastic")
_FOS_2D_RTN = FourOverSixQuantizer(core_presets.nvfp4_2d.encoding, rounding="nearest")

nvfp4_four_over_six: Policy = Policy(
    fprop=GemmSpec(_FOS_1D_RTN, _FOS_2D_RTN),
    grad_lhs=GemmSpec(_FOS_1D_SR, _FOS_2D_RTN),
    grad_rhs=GemmSpec(_FOS_1D_SR, _FOS_1D_RTN, rht=RHTConfig(16)),
)

_MS_EDEN_128 = MsEdenQuantizer(block_size=16, rht_group_size=128)

nvfp4_quartet_ii: Policy = Policy(
    fprop=GemmSpec(_FOS_1D_RTN, _FOS_1D_RTN),
    grad_lhs=GemmSpec(_MS_EDEN_128, _MS_EDEN_128, rht=RHTConfig(128)),
    grad_rhs=GemmSpec(_MS_EDEN_128, _MS_EDEN_128, rht=RHTConfig(128)),
)

__all__ = [
    "fp8_rowwise",
    "fp8_tensorwise",
    "mxfp4",
    "mxfp8",
    "nvfp4",
    "nvfp4_four_over_six",
    "nvfp4_quartet_ii",
]
