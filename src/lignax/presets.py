"""Built-in QSpec presets."""

from __future__ import annotations

from lignax import formats
from lignax.rounding import ste_clipped
from lignax.spec import (
    Block,
    Block2D,
    Encoding,
    QSpec,
    ScaleLevel,
    Tensor,
    absmax,
    learned,
    per_channel_linear,
)

w4_per_channel = QSpec(
    encoding=Encoding(
        format=formats.get("int4_narrow"),
        scales=(ScaleLevel(per_channel_linear(), "float32", True),),
    ),
    range=learned(),
    rounding="nearest",
    estimator=ste_clipped,
    eps=1e-7,
)

w8_per_channel = QSpec(
    encoding=Encoding(
        format=formats.get("int8_narrow"),
        scales=(ScaleLevel(per_channel_linear(), "float32", True),),
    ),
    range=absmax,
    rounding="nearest",
    estimator=ste_clipped,
    eps=1e-7,
)

a8_per_tensor = QSpec(
    encoding=Encoding(
        format=formats.get("int8"),
        scales=(ScaleLevel(Tensor(), "float32", True),),
    ),
    range=absmax,
    rounding="nearest",
    estimator=ste_clipped,
    eps=1e-7,
)

# Layer 4.2 provisional microscaling presets
mxfp4 = QSpec(
    encoding=Encoding(
        format=formats.get("fp4_e2m1fn"),
        scales=(ScaleLevel(Block(-1, 32), "float8_e8m0fnu", True),),
    ),
    range=absmax,
    rounding="nearest",
    estimator=ste_clipped,
    eps=1e-7,
)

mxfp8 = QSpec(
    encoding=Encoding(
        format=formats.get("fp8_e4m3fn"),
        scales=(ScaleLevel(Block(-1, 32), "float8_e8m0fnu", True),),
    ),
    range=absmax,
    rounding="nearest",
    estimator=ste_clipped,
    eps=1e-7,
)

nvfp4 = QSpec(
    encoding=Encoding(
        format=formats.get("fp4_e2m1fn"),
        scales=(
            ScaleLevel(Block(-1, 16), "float8_e4m3fn", True),
            ScaleLevel(Tensor(), "float32", True),
        ),
    ),
    range=absmax,
    rounding="nearest",
    estimator=ste_clipped,
    eps=1e-7,
)

nvfp4_2d = QSpec(
    encoding=Encoding(
        format=formats.get("fp4_e2m1fn"),
        scales=(
            ScaleLevel(Block2D((-2, -1), (16, 16)), "float8_e4m3fn", True),
            ScaleLevel(Tensor(), "float32", True),
        ),
    ),
    range=absmax,
    rounding="nearest",
    estimator=ste_clipped,
    eps=1e-7,
)

__all__ = [
    "a8_per_tensor",
    "mxfp4",
    "mxfp8",
    "nvfp4",
    "nvfp4_2d",
    "w4_per_channel",
    "w8_per_channel",
]
