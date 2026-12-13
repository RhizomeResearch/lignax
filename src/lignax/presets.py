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
    fixed,
    learned,
    per_channel_linear,
    per_token,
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

a8_dynamic_per_token = QSpec(
    encoding=Encoding(
        format=formats.get("int8"),
        scales=(ScaleLevel(per_token(), "float32", True),),
    ),
    range=absmax,
    rounding="nearest",
    estimator=ste_clipped,
    eps=1e-7,
)

a8_static_per_tensor = QSpec(
    encoding=Encoding(
        format=formats.get("int8"),
        scales=(ScaleLevel(Tensor(), "float32", True),),
    ),
    range=fixed,
    rounding="nearest",
    estimator=ste_clipped,
    eps=1e-7,
)

a8_learned_per_tensor = QSpec(
    encoding=Encoding(
        format=formats.get("int8"),
        scales=(ScaleLevel(Tensor(), "float32", True),),
    ),
    range=learned(),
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


def make_nf4(block_size: int = 64, *, two_level_scale: bool = False) -> QSpec:
    """Build a 4-bit NormalFloat (NF4) QSpec with single-level or two-level scaling."""
    if type(two_level_scale) is not bool:
        msg = f"two_level_scale must be a bool, got {two_level_scale!r}"
        raise ValueError(msg)
    scales: tuple[ScaleLevel, ...] = (
        (
            ScaleLevel(Block(-1, block_size), "float8_e4m3fn", True),
            ScaleLevel(Tensor(), "float32", True),
        )
        if two_level_scale
        else (ScaleLevel(Block(-1, block_size), "float32", True),)
    )
    return QSpec(
        encoding=Encoding(format=formats.get("nf4"), scales=scales),
        range=absmax,
        rounding="nearest",
        estimator=ste_clipped,
        eps=1e-7,
    )


nf4: QSpec = make_nf4()

__all__ = [
    "a8_dynamic_per_token",
    "a8_learned_per_tensor",
    "a8_per_tensor",
    "a8_static_per_tensor",
    "make_nf4",
    "mxfp4",
    "mxfp8",
    "nf4",
    "nvfp4",
    "nvfp4_2d",
    "w4_per_channel",
    "w8_per_channel",
]
