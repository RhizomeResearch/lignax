"""Export lowering seam, plain_onnx mode, and strict import-DAG verification tests."""

from __future__ import annotations

import ast
import functools
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tests.conftest import ref_onnx_dequantize_linear, ref_onnx_quantize_linear

from lignax import export_ops, formats, numerics, presets, spec
from lignax.export_ops import (
    MIN_ONNX_OPSET,
    dequantize_linear_p,
    lowering_context,
    onnx_lowering_params,
    quantize_dequantize_linear_p,
)
from lignax.export_ops import (
    dequantize_linear as imported_dq,
)
from lignax.export_ops import (
    quantize_dequantize_linear as imported_qdq,
)
from lignax.qarray import QArray, quantize
from lignax.quantizer import DynamicQuantizer, LearnedQuantizer, StaticQuantizer

# 15-tier runtime import DAG (siblings within a tier must not import each other)
_IMPORT_TIERS: dict[str, int] = {
    "errors": 0,
    "rounding": 1,
    "formats": 2,
    "spec": 3,
    "presets": 4,
    "numerics": 4,
    "export_ops": 5,
    "packing": 6,
    "qarray": 7,
    "quantizer": 7,
    "paths": 8,
    "plan": 9,
    "roles": 9,
    "hygiene": 9,
    "lifecycle": 10,
    "calibrate": 11,
    "compute": 11,
    "ptq": 12,
    "allocate": 13,
    "__init__": 14,
}
_DESIGN02_MODULES: frozenset[str] = frozenset({"calibrate", "ptq", "allocate"})
_COMPUTE_SUB_TIERS: dict[str, int] = {
    "_policy": 0,
    "_capabilities": 1,
    "_backends": 2,
    "_prim": 3,
    "_ops": 4,
    "presets": 5,
    "__init__": 6,
}


def _collect_runtime_lignax_imports(
    source_path: Path, *, subpackage: str | None = None
) -> tuple[set[str], set[str]]:
    """Parse runtime lignax.* imports from a module, pruning `if TYPE_CHECKING:` blocks.

    Returns ``(top_level_deps, subpackage_deps)``.
    """
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    top_deps: set[str] = set()
    sub_deps: set[str] = set()

    def _is_type_checking_guard(test: ast.expr) -> bool:
        if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
            return True
        return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"

    def _record_abs_module(
        mod_name: str, imported_names: list[str] | None = None
    ) -> None:
        if mod_name == "lignax":
            if imported_names is None:
                top_deps.add("__init__")
            else:
                top_deps.update(imported_names)
            return
        if not mod_name.startswith("lignax."):
            return
        parts = mod_name.split(".")
        if subpackage is not None and len(parts) >= 2 and parts[1] == subpackage:
            if len(parts) == 2:
                if imported_names is None:
                    sub_deps.add("__init__")
                else:
                    sub_deps.update(imported_names)
            else:
                sub_deps.add(parts[2])
            return
        top_deps.add(parts[1])

    def _visit(node: ast.AST) -> None:
        if isinstance(node, ast.If) and _is_type_checking_guard(node.test):
            for stmt in node.orelse:
                _visit(stmt)
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                _record_abs_module(alias.name)
        elif isinstance(node, ast.ImportFrom):
            names = [alias.name for alias in node.names]
            if node.level >= 1:
                if subpackage is not None and node.level == 1:
                    if node.module is None:
                        sub_deps.update(names)
                    else:
                        sub_deps.add(node.module.split(".")[0])
                elif subpackage is not None and node.level == 2:
                    if node.module is None:
                        top_deps.update(names)
                    else:
                        top_deps.add(node.module.split(".")[0])
                elif node.module is None:
                    top_deps.update(names)
                else:
                    top_deps.add(node.module.split(".")[0])
            elif node.module is not None:
                _record_abs_module(node.module, imported_names=names)
        for child in ast.iter_child_nodes(node):
            _visit(child)

    _visit(tree)
    return top_deps, sub_deps


class TestExportOpsSeam:
    def test_not_import_time_jit_wrapped(self) -> None:
        assert not hasattr(export_ops.dequantize_linear, "_fun")
        assert not hasattr(export_ops.quantize_dequantize_linear, "_fun")
        assert type(export_ops.dequantize_linear).__name__ == "function"
        assert type(export_ops.quantize_dequantize_linear).__name__ == "function"
        assert MIN_ONNX_OPSET["int8"] == 18
        assert MIN_ONNX_OPSET["float8_e4m3fn"] == 19
        assert MIN_ONNX_OPSET["int4"] == 21
        assert MIN_ONNX_OPSET["float4_e2m1fn"] == 23
        assert MIN_ONNX_OPSET["float8_e8m0fnu"] == 24
        assert MIN_ONNX_OPSET["int2"] == 25

    def test_packed_affine_two_bit_grid_retains_its_export_dtype(self) -> None:
        weight = QArray.from_parts(
            jnp.array([0xE4], jnp.uint8),  # low lane first: 0, 1, 2, 3
            jnp.array([0.5], jnp.float32),
            spec.Encoding(
                formats.get("uint2"), (spec.ScaleLevel(spec.Tensor(), symmetric=False),)
            ),
            zero_point=jnp.array([2], jnp.uint2),
            packed=True,
        )
        for mode in ("default", "plain_onnx", "qdq"):
            with lowering_context(mode=mode):
                output = jax.jit(lambda q: q.dequantize())(weight)
                np.testing.assert_array_equal(output, [-1.0, -0.5, 0.0, 0.5])
                if mode == "qdq":
                    graph = jax.make_jaxpr(lambda q: q.dequantize())(weight)
                    dq = graph.jaxpr.eqns[-1]
                    assert dq.primitive is dequantize_linear_p
                    assert (
                        dq.invars[0].aval.dtype == dq.invars[2].aval.dtype == jnp.uint2
                    )

    def test_qdq_lowering_context_emits_primitives_and_vmap_batching(self) -> None:
        partial_qdq = functools.partial(
            imported_qdq,
            qmin=-128.0,
            qmax=127.0,
            code_dtype="int8",
            axis=0,
            block_size=None,
        )
        codes = jnp.ones((4, 8), dtype=jnp.int8)
        x = jnp.ones((4, 8), dtype=jnp.float32) * 0.5
        s = jnp.ones((4,), dtype=jnp.float32) * 0.25
        zp = jnp.zeros((4,), dtype=jnp.int8)

        def _dq_fn(c: jax.Array, sc: jax.Array, z: jax.Array) -> jax.Array:
            return imported_dq(c, sc, z, axis=0, block_size=None, out_dtype="bfloat16")

        def _qdq_fn(v: jax.Array, sc: jax.Array, z: jax.Array) -> jax.Array:
            return partial_qdq(v, sc, z)

        with lowering_context(mode="qdq"):
            dq_jaxpr = jax.make_jaxpr(_dq_fn)(codes, s, zp)
            qdq_jaxpr = jax.make_jaxpr(_qdq_fn)(x, s, zp)
            assert [e.primitive for e in dq_jaxpr.jaxpr.eqns] == [dequantize_linear_p]
            assert [e.primitive for e in qdq_jaxpr.jaxpr.eqns] == [
                quantize_dequantize_linear_p
            ]
            out_dq = jax.jit(_dq_fn)(codes, s, zp)
            out_qdq = jax.jit(_qdq_fn)(x, s, zp)

        np.testing.assert_allclose(
            np.asarray(out_dq, dtype=np.float32),
            np.asarray(_dq_fn(codes, s, zp), dtype=np.float32),
        )
        np.testing.assert_allclose(np.asarray(out_qdq), np.asarray(_qdq_fn(x, s, zp)))

        # vmap shifts axis when bdim <= axis, preserves when bdim > axis or axis is None
        batched_x = jnp.ones((2, 4, 8), dtype=jnp.float32) * 0.5
        with lowering_context(mode="qdq"):
            vm_shift = jax.make_jaxpr(
                jax.vmap(
                    lambda v: imported_qdq(
                        v,
                        s,
                        zp,
                        qmin=-128.0,
                        qmax=127.0,
                        code_dtype="int8",
                        axis=0,
                        block_size=None,
                    )
                )
            )(batched_x)
            assert vm_shift.jaxpr.eqns[0].primitive is quantize_dequantize_linear_p
            assert vm_shift.jaxpr.eqns[0].params["axis"] == 1

            # bdim == 2 > axis == 0 preserves axis=0
            vm_keep = jax.make_jaxpr(
                jax.vmap(
                    lambda v: imported_qdq(
                        v,
                        s,
                        None,
                        qmin=-128.0,
                        qmax=127.0,
                        code_dtype="int8",
                        axis=0,
                        block_size=None,
                    ),
                    in_axes=2,
                    out_axes=2,
                )
            )(jnp.ones((4, 8, 2), dtype=jnp.float32))
            assert vm_keep.jaxpr.eqns[0].params["axis"] == 0

            # axis=None stays None under vmap
            vm_tensor = jax.make_jaxpr(
                jax.vmap(
                    lambda c: imported_dq(
                        c,
                        jnp.float32(0.5),
                        None,
                        axis=None,
                        block_size=None,
                        out_dtype="float32",
                    )
                )
            )(jnp.ones((2, 4, 8), dtype=jnp.int8))
            assert vm_tensor.jaxpr.eqns[0].params["axis"] is None

            # Unmapped operand under vmap
            vm_unmapped = jax.make_jaxpr(
                jax.vmap(
                    lambda dummy: (
                        imported_dq(
                            codes,
                            s,
                            None,
                            axis=0,
                            block_size=None,
                            out_dtype="float32",
                        )
                        + dummy
                    )
                )
            )(jnp.zeros((2, 4, 8), dtype=jnp.float32))
            assert any(
                e.primitive is dequantize_linear_p for e in vm_unmapped.jaxpr.eqns
            )

            # Batched scale or zero_point raises ValueError
            with pytest.raises(ValueError, match="batched scale or zero_point"):
                jax.vmap(
                    lambda c, sc: imported_dq(
                        c, sc, None, axis=0, block_size=None, out_dtype="float32"
                    )
                )(
                    jnp.ones((2, 4, 8), dtype=jnp.int8),
                    jnp.ones((2, 4), dtype=jnp.float32),
                )
            with pytest.raises(ValueError, match="batched scale or zero_point"):
                jax.vmap(
                    lambda v, sc: imported_qdq(
                        v,
                        sc,
                        None,
                        qmin=-128.0,
                        qmax=127.0,
                        code_dtype="int8",
                        axis=0,
                        block_size=None,
                    )
                )(batched_x, jnp.ones((2, 4), dtype=jnp.float32))

        # QArray.dequantize under mode="qdq": requires traced values, elides stop_gradient, handles empty
        qa_w = quantize(x, presets.w8_per_channel)
        with lowering_context(mode="qdq"):
            with pytest.raises(ValueError, match="JAX Tracer"):
                qa_w.dequantize()
            qa_jaxpr = jax.make_jaxpr(lambda q: q.dequantize())(qa_w)
            prims = [e.primitive.name for e in qa_jaxpr.jaxpr.eqns]
            assert prims == ["squeeze", "lignax.dequantize_linear"]
            assert "stop_gradient" not in prims

            # Lifting only QArray.values (like jax2onnx.StateInput) constant-folds scale squeeze
            qa_lifted_jaxpr = jax.make_jaxpr(
                lambda vals: QArray(
                    values=vals,
                    scale=qa_w.scale,
                    zero_point=qa_w.zero_point,
                    global_scale=qa_w.global_scale,
                    encoding=qa_w.encoding,
                    compute_dtype=qa_w.compute_dtype,
                ).dequantize()
            )(qa_w.values)
            assert [e.primitive.name for e in qa_lifted_jaxpr.jaxpr.eqns] == [
                "lignax.dequantize_linear"
            ]

            # Empty QArray fast-returns without calling dequantize_linear_p
            qa_empty = quantize(
                jnp.zeros((0, 8), dtype=jnp.float32), presets.w8_per_channel
            )
            empty_jaxpr = jax.make_jaxpr(lambda q: q.dequantize())(qa_empty)
            assert "lignax.dequantize_linear" not in {
                e.primitive.name for e in empty_jaxpr.jaxpr.eqns
            }

            # Ineligible QArray fails closed under mode="qdq"
            qa_nf4 = quantize(x, presets.make_nf4(block_size=4))
            with pytest.raises(ValueError, match="not eligible for ONNX Q/DQ"):
                jax.make_jaxpr(lambda q: q.dequantize())(qa_nf4)

        # Quantizers under mode="qdq": eligible StaticQuantizer emits primitive; narrow/Block/Dynamic/Learned fail closed
        sq_act = StaticQuantizer.from_range(
            jnp.float32(-2.0), jnp.float32(2.0), presets.a8_static_per_tensor
        )
        sq_ch = StaticQuantizer(
            scale=jnp.ones((1, 8), dtype=jnp.float32) * 0.25,
            zero_point=None,
            global_scale=None,
            spec=spec.QSpec(
                spec.Encoding(
                    formats.get("int8"),
                    (spec.ScaleLevel(spec.Channel((-2,)), "float32", True),),
                ),
                spec.fixed,
            ),
        )
        sq_narrow = StaticQuantizer.from_parts(
            qa_w.scale,
            spec.QSpec(presets.w8_per_channel.encoding, spec.fixed),
            target_shape=(4, 8),
        )
        dq_act = DynamicQuantizer(presets.a8_dynamic_per_token)
        lq_act = LearnedQuantizer.from_range(
            jnp.float32(-2.0), jnp.float32(2.0), presets.a8_learned_per_tensor
        )

        with lowering_context(mode="qdq"):
            sq_jaxpr = jax.make_jaxpr(lambda v: sq_act(v))(x)
            assert [e.primitive for e in sq_jaxpr.jaxpr.eqns] == [
                quantize_dequantize_linear_p
            ]
            # Trailing keepdims (1, 8) on 3D (2, 4, 8) lowers with axis=2
            sq_ch_jaxpr = jax.make_jaxpr(lambda v: sq_ch(v))(batched_x)
            assert [e.primitive for e in sq_ch_jaxpr.jaxpr.eqns] == [
                quantize_dequantize_linear_p
            ]
            assert sq_ch_jaxpr.jaxpr.eqns[0].params["axis"] == 2

            with pytest.raises(ValueError, match="not eligible for ONNX Q/DQ"):
                jax.make_jaxpr(lambda v: sq_narrow(v))(x)
            with pytest.raises(ValueError, match="DynamicQuantizer"):
                jax.make_jaxpr(lambda v: dq_act(v))(x)
            with pytest.raises(ValueError, match="LearnedQuantizer"):
                jax.make_jaxpr(lambda v: lq_act(v))(x)

        # onnx_lowering_params checks: single-level FP8 scale rejected, is_activation rejects Block/narrow,
        # symbolic dims supported on unreduced/non-block axes and rejected on block axis.
        enc_fp8_scale = spec.Encoding(
            formats.get("fp4_e2m1fn"),
            (spec.ScaleLevel(spec.Block(-1, 4), "float8_e4m3fn", True),),
        )
        assert onnx_lowering_params(enc_fp8_scale, 2)[0] is False
        enc_blk = spec.Encoding(
            formats.get("int8"),
            (spec.ScaleLevel(spec.Block(-1, 4), "float32", True),),
        )
        assert onnx_lowering_params(enc_blk, 2, is_activation=False) == (
            True,
            1,
            4,
            (),
        )
        assert onnx_lowering_params(enc_blk, 2, is_activation=True)[0] is False
        assert onnx_lowering_params(
            presets.w8_per_channel.encoding, 2, is_activation=False
        ) == (True, 0, None, (1,))
        assert (
            onnx_lowering_params(
                presets.w8_per_channel.encoding, 2, is_activation=True
            )[0]
            is False
        )

        sym_shape = jax.export.symbolic_shape("B, 4, 8")
        sym_sds = jax.ShapeDtypeStruct(sym_shape, jnp.float32)
        with lowering_context(mode="qdq"):
            sym_jaxpr = jax.make_jaxpr(lambda v: sq_act(v))(sym_sds)
            assert [e.primitive for e in sym_jaxpr.jaxpr.eqns] == [
                quantize_dequantize_linear_p
            ]
            sym_ch_jaxpr = jax.make_jaxpr(lambda v: sq_ch(v))(sym_sds)
            assert sym_ch_jaxpr.jaxpr.eqns[0].params["axis"] == 2

        view_sym = spec.compute_blocked_view(spec.Block(-1, 4), tuple(sym_shape))
        assert view_sym.scale_shape[1:] == (4, 2)
        with pytest.raises(ValueError, match="concrete int dimension"):
            spec.compute_blocked_view(
                spec.Block(-1, 4), tuple(jax.export.symbolic_shape("4, B"))
            )

    def test_narrow_int_format_bounds_preserved_in_default_qdq(self) -> None:
        # int4_narrow clips at -7, whereas full int4 would allow -8
        x = jnp.array([[-8.0, -7.0, 7.0, 8.0]], dtype=jnp.float32)
        s = jnp.array([1.0], dtype=jnp.float32)
        out_narrow = export_ops.quantize_dequantize_linear(
            x,
            s,
            None,
            qmin=-7.0,
            qmax=7.0,
            code_dtype="int4",
            axis=0,
            block_size=None,
            out_dtype="float32",
        )
        np.testing.assert_array_equal(
            np.asarray(out_narrow), np.array([[-7.0, -7.0, 7.0, 7.0]], dtype=np.float32)
        )

        # Per-tensor and blockwise dequantize_linear / quantize_dequantize_linear
        xb = jnp.arange(-16, 16, dtype=jnp.float32).reshape(2, 16) * 0.25
        sb = jnp.full((2, 2), 0.5, dtype=jnp.float32)
        out_blk = export_ops.quantize_dequantize_linear(
            xb,
            sb,
            None,
            qmin=-8.0,
            qmax=7.0,
            code_dtype="int4",
            axis=1,
            block_size=8,
            out_dtype="float32",
        )
        assert out_blk.shape == (2, 16)

        codes_t = jnp.array([-8, 0, 7], dtype=jnp.int4)
        out_t = export_ops.dequantize_linear(
            codes_t,
            jnp.float32(0.5),
            None,
            axis=None,
            block_size=None,
            out_dtype="bfloat16",
        )
        assert out_t.dtype == jnp.bfloat16
        np.testing.assert_allclose(
            np.asarray(out_t, dtype=np.float32), np.array([-4.0, 0.0, 3.5])
        )

    @pytest.mark.parametrize(
        ("code_dtype", "qmin", "qmax", "scale_dtype"),
        [
            ("float8_e4m3fn", -448.0, 448.0, jnp.float32),
            ("float8_e5m2", -57344.0, 57344.0, jnp.float32),
            ("float4_e2m1fn", -6.0, 6.0, jnp.float8_e8m0fnu),
            ("float4_e2m1fn", -6.0, 6.0, jnp.float8_e4m3fn),
        ],
    )
    def test_plain_onnx_emits_zero_bitcast_and_clamps_nonfinite(
        self,
        code_dtype: str,
        qmin: float,
        qmax: float,
        scale_dtype: jnp.dtype,
    ) -> None:
        x = jnp.array(
            [-np.inf, -1e6, -1.25, 0.0, 1.25, 1e6, np.inf, np.nan], dtype=jnp.float32
        ).reshape(2, 4)
        s = jnp.ones((2,), dtype=jnp.float32).astype(scale_dtype)

        def _fn(v: jax.Array, sc: jax.Array) -> jax.Array:
            return export_ops.quantize_dequantize_linear(
                v,
                sc,
                None,
                qmin=qmin,
                qmax=qmax,
                code_dtype=code_dtype,
                axis=0,
                block_size=None,
                out_dtype="float32",
            )

        with lowering_context(mode="plain_onnx"):
            jaxpr = jax.make_jaxpr(_fn)(x, s)
            primitives = {eqn.primitive.name for eqn in jaxpr.jaxpr.eqns}
            assert "bitcast_convert_type" not in primitives
            out = _fn(x, s)

        if code_dtype == "float8_e5m2":
            assert bool(jnp.isneginf(out[0, 0]))
            assert bool(jnp.isposinf(out[1, 2]))
            assert float(out[0, 1]) == -57344.0
            assert float(out[1, 1]) == 57344.0
        else:
            assert float(out[0, 0]) == qmin
            assert float(out[1, 2]) == qmax
        assert bool(jnp.isnan(out[1, 3]))

    @pytest.mark.parametrize(
        "code_dtype", ["float4_e2m1fn", "float8_e4m3fn", "float8_e5m2"]
    )
    def test_plain_float_rounding_matches_native_conversions_at_every_boundary(
        self, code_dtype: str
    ) -> None:
        # Enumerate finite levels with ml_dtypes, independently of Lignax's
        # exponent arithmetic, including ties on either side of zero.
        dtype = jnp.dtype(code_dtype)
        codes = np.arange(
            16 if code_dtype.startswith("float4") else 256, dtype=np.uint8
        )
        values = codes.view(dtype).astype(np.float32)
        levels = np.unique(values[np.isfinite(values)])
        mid = (levels[:-1] + levels[1:]) * 0.5
        probes = np.stack(
            (np.nextafter(mid, levels[:-1]), mid, np.nextafter(mid, levels[1:]))
        )
        expected = probes.astype(dtype).astype(np.float32)

        def fn(x):
            return export_ops.quantize_dequantize_linear(
                x,
                jnp.float32(1.0),
                None,
                qmin=float(levels[0]),
                qmax=float(levels[-1]),
                code_dtype=code_dtype,
                axis=None,
                block_size=None,
            )

        with lowering_context(mode="plain_onnx"):
            np.testing.assert_array_equal(jax.jit(fn)(probes), expected)

    def test_plain_e8m0_keeps_extreme_scales_and_propagates_invalid_codes(self):
        scale = jax.lax.bitcast_convert_type(
            jnp.array([0, 1, 127, 254, 255], dtype=jnp.uint8), jnp.float8_e8m0fnu
        )
        codes = jnp.array([4, 2, 1, 1, 1], dtype=jnp.float4_e2m1fn)
        # The smallest E8M0 scale is subnormal in FP32, but the product is normal.
        x = jnp.array([2**-125, 2**-125, 1.0, 2.0**127, 1.0], dtype=jnp.float32)
        expected = np.array([2**-125, 2**-125, 1.0, 2.0**127, np.nan], np.float32)

        def fn(x, codes, scale):
            return (
                export_ops.dequantize_linear(
                    codes, scale, None, axis=0, block_size=None, out_dtype="float32"
                ),
                export_ops.quantize_dequantize_linear(
                    x,
                    scale,
                    None,
                    qmin=-6.0,
                    qmax=6.0,
                    code_dtype="float4_e2m1fn",
                    axis=0,
                    block_size=None,
                ),
            )

        with lowering_context(mode="plain_onnx"):
            for result in jax.jit(fn)(x, codes, scale):
                np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        ("recipe", "limit", "spacing"),
        [(presets.mxfp4, 6.0, 0.5), (presets.mxfp8, 448.0, 2.0**-9)],
        ids=("mxfp4", "mxfp8"),
    )
    def test_plain_mx_scale_changes_at_the_exact_ceiling_boundary(
        self, recipe, limit, spacing
    ):
        # A peak one ULP beyond the largest finite code doubles a ceiling
        # scale. The smallest nonzero lane then lies exactly halfway to zero.
        scales = np.ldexp(np.float32(1), np.arange(-100, 111))
        peaks = limit * scales
        x = np.zeros((2 * scales.size, 32), np.float32)
        x[::2, 0] = peaks
        x[1::2, 0] = np.nextafter(peaks, np.float32(np.inf))
        x[:, 1] = spacing * np.repeat(scales, 2)
        expected = x.copy()
        expected[1::2, 0] = peaks
        for rule in ("floor", "ceil"):
            if rule == "ceil":
                expected[1::2, 1] = 0.0
            quantizer = DynamicQuantizer(
                replace(recipe, range=spec.AbsMax(e8m0_rounding=rule))
            )
            with lowering_context(mode="plain_onnx"):
                actual = jax.jit(quantizer)(x)
            np.testing.assert_array_equal(actual, expected)

    def test_lowering_context_validation_errors(self) -> None:
        with (
            pytest.raises(ValueError, match="Unknown lowering mode"),
            lowering_context(mode="invalid"),  # ty: ignore[invalid-argument-type]
        ):
            pass
        with pytest.raises(TypeError):
            lowering_context(dequantize=lambda *a, **kw: a[0])  # ty: ignore[unknown-argument]
        with pytest.raises(TypeError):
            lowering_context(qdq=lambda *a, **kw: a[0])  # ty: ignore[unknown-argument]

    def test_layer1_fake_quant_never_calls_export_ops(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _boom(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Layer 1 fake_quant must not call export_ops")

        monkeypatch.setattr(export_ops, "quantize_dequantize_linear", _boom)
        monkeypatch.setattr(export_ops, "dequantize_linear", _boom)
        enc = spec.Encoding(
            formats.get("int8"), (spec.ScaleLevel(spec.Tensor(), "float32", True),)
        )
        sp = spec.QSpec(enc, spec.fixed)
        out = numerics.fake_quant(
            jnp.ones((4, 4), dtype=jnp.float32),
            sp,
            scale=jnp.ones((1, 1), dtype=jnp.float32),
        )
        assert out.shape == (4, 4)

    def test_runtime_import_dag_strict_15_tier_order(self) -> None:
        src_dir = Path(__file__).resolve().parents[1] / "src" / "lignax"
        py_files = sorted(src_dir.glob("*.py"))
        assert py_files
        for path in py_files:
            mod_name = path.stem
            assert mod_name in _IMPORT_TIERS, (
                f"Unexpected module {mod_name!r} in src/lignax/"
            )
            mod_tier = _IMPORT_TIERS[mod_name]
            deps, _ = _collect_runtime_lignax_imports(path)
            for dep in deps:
                assert dep in _IMPORT_TIERS, (
                    f"{mod_name} imports unknown lignax module {dep!r}"
                )
                dep_tier = _IMPORT_TIERS[dep]
                assert dep_tier < mod_tier, (
                    f"Import DAG violation: {mod_name} (tier {mod_tier}) imports {dep} (tier {dep_tier}); "
                    "higher tiers may only import strictly lower tiers"
                )
            if mod_name in _DESIGN02_MODULES:
                assert deps.isdisjoint({"compute"}), (
                    f"Design 02 module {mod_name!r} must stay disjoint from lignax.compute"
                )

        # Walk Tier-11 src/lignax/compute/ internal 7-sub-tier DAG (0..6)
        compute_dir = src_dir / "compute"
        compute_files = sorted(compute_dir.glob("*.py"))
        assert compute_files
        assert {p.stem for p in compute_files} == set(_COMPUTE_SUB_TIERS.keys())
        for path in compute_files:
            sub_name = path.stem
            sub_tier = _COMPUTE_SUB_TIERS[sub_name]
            top_deps, sub_deps = _collect_runtime_lignax_imports(
                path, subpackage="compute"
            )
            assert top_deps.isdisjoint(_DESIGN02_MODULES | {"__init__", "compute"}), (
                f"lignax.compute.{sub_name} illegally imports {top_deps & (_DESIGN02_MODULES | {'__init__', 'compute'})}"
            )
            for dep in top_deps:
                assert dep in _IMPORT_TIERS, (
                    f"lignax.compute.{sub_name} imports unknown top-level module {dep!r}"
                )
                assert _IMPORT_TIERS[dep] < _IMPORT_TIERS["compute"], (
                    f"lignax.compute.{sub_name} (tier 11) imports {dep} (tier {_IMPORT_TIERS[dep]})"
                )
            for sdep in sub_deps:
                assert sdep in _COMPUTE_SUB_TIERS, (
                    f"lignax.compute.{sub_name} imports unknown compute module {sdep!r}"
                )
                assert _COMPUTE_SUB_TIERS[sdep] < sub_tier, (
                    f"Compute sub-tier DAG violation: {sub_name} (sub-tier {sub_tier}) "
                    f"imports {sdep} (sub-tier {_COMPUTE_SUB_TIERS[sdep]})"
                )

    def test_lazy_submodules_and_scipy_import_isolation(self) -> None:
        code = (
            "import sys, lignax\n"
            "banned = {'equinox', 'flax', 'optax', 'onnx', 'onnxruntime', 'tensorrt', "
            "'scipy', 'lignax.calibrate', 'lignax.ptq', 'lignax.allocate', 'lignax.compute'}\n"
            "assert not (banned & set(sys.modules)), banned & set(sys.modules)\n"
            "import lignax.compute\n"
            "d02_banned = {'scipy', 'lignax.calibrate', 'lignax.ptq', 'lignax.allocate'}\n"
            "assert not (d02_banned & set(sys.modules)), d02_banned & set(sys.modules)\n"
            "assert not any(m == 'scipy' or m.startswith('scipy.') for m in sys.modules)\n"
            "import lignax.allocate\n"
            "assert not any(m == 'scipy' or m.startswith('scipy.') for m in sys.modules)\n"
            "assert lignax.minmax is lignax.spec.minmax\n"
            "assert callable(lignax.calibrate.minmax)\n"
            "assert callable(lignax.ptq.gptq)\n"
            "assert callable(lignax.compute.linear)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"Isolation check failed:\n{proc.stderr}"


class TestLayer2ExportRouting:
    def test_qarray_and_static_quantizer_use_module_attribute_lookup_and_canonical_shapes(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        dq_calls: list[dict[str, Any]] = []
        qdq_calls: list[dict[str, Any]] = []
        orig_dq = export_ops.dequantize_linear
        orig_qdq = export_ops.quantize_dequantize_linear

        def _spy_dq(
            codes: jax.Array, scale: jax.Array, zp: Any, **kwargs: Any
        ) -> jax.Array:
            dq_calls.append(
                {
                    "scale_shape": scale.shape,
                    "zp_shape": None if zp is None else zp.shape,
                    **kwargs,
                }
            )
            return orig_dq(codes, scale, zp, **kwargs)

        def _spy_qdq(
            x: jax.Array, scale: jax.Array, zp: Any, **kwargs: Any
        ) -> jax.Array:
            qdq_calls.append(
                {
                    "scale_shape": scale.shape,
                    "zp_shape": None if zp is None else zp.shape,
                    **kwargs,
                }
            )
            return orig_qdq(x, scale, zp, **kwargs)

        monkeypatch.setattr(export_ops, "dequantize_linear", _spy_dq)
        monkeypatch.setattr(export_ops, "quantize_dequantize_linear", _spy_qdq)

        # 1-channel (1, 8) weight: explicit-axis squeeze preserves (1,) rather than ()
        x_1ch = jnp.ones((1, 8), dtype=jnp.float32) * 0.5
        qa_1ch = quantize(x_1ch, presets.w8_per_channel, compute_dtype=jnp.bfloat16)
        out_dq = qa_1ch.dequantize()
        assert out_dq.dtype == jnp.bfloat16
        assert dq_calls[-1] == {
            "scale_shape": (1,),
            "zp_shape": None,
            "axis": 0,
            "block_size": None,
            "out_dtype": "bfloat16",
        }

        enc_i8_full_ch = spec.Encoding(
            formats.get("int8"),
            (spec.ScaleLevel(spec.per_channel_linear(), "float32", True),),
        )
        sq_1ch = StaticQuantizer.from_parts(
            qa_1ch.scale,
            spec.QSpec(enc_i8_full_ch, spec.fixed),
            target_shape=(1, 8),
        )
        out_qdq = sq_1ch(x_1ch, out_dtype=jnp.float16)
        assert out_qdq.dtype == jnp.float16
        assert qdq_calls[-1]["scale_shape"] == (1,)
        assert qdq_calls[-1]["axis"] == 0
        assert qdq_calls[-1]["block_size"] is None
        assert qdq_calls[-1]["out_dtype"] == "float16"

        # Narrow int8 on StaticQuantizer intentionally bypasses export_ops (is_activation=True)
        prev_qdq_count = len(qdq_calls)
        sq_narrow = StaticQuantizer.from_parts(
            qa_1ch.scale,
            spec.QSpec(presets.w8_per_channel.encoding, spec.fixed),
            target_shape=(1, 8),
        )
        assert sq_narrow(x_1ch).shape == (1, 8)
        assert len(qdq_calls) == prev_qdq_count

        # Per-tensor reshapes scale to scalar () and axis=None
        qa_tensor = quantize(jnp.ones((4, 8), dtype=jnp.float32), presets.a8_per_tensor)
        qa_tensor.dequantize()
        assert dq_calls[-1]["scale_shape"] == ()
        assert dq_calls[-1]["axis"] is None

        # 1D Block(-1, 4) passes axis=1, block_size=4 and unchanged scale shape
        enc_blk = spec.Encoding(
            formats.get("int4"), (spec.ScaleLevel(spec.Block(-1, 4), "float32", True),)
        )
        qa_blk = quantize(
            jnp.ones((2, 8), dtype=jnp.float32), spec.QSpec(enc_blk, spec.absmax)
        )
        qa_blk.dequantize()
        assert dq_calls[-1]["scale_shape"] == (2, 2)
        assert dq_calls[-1]["axis"] == 1
        assert dq_calls[-1]["block_size"] == 4

    def test_non_exportable_encodings_bypass_export_ops(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _boom(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Non-exportable encoding must bypass export_ops")

        monkeypatch.setattr(export_ops, "dequantize_linear", _boom)
        monkeypatch.setattr(export_ops, "quantize_dequantize_linear", _boom)

        bypass_cases = [
            # Odd integer width (int3)
            (
                spec.QSpec(
                    spec.Encoding(
                        formats.get("int3"),
                        (spec.ScaleLevel(spec.Tensor(), "float32", True),),
                    ),
                    spec.absmax,
                ),
                (4, 8),
            ),
            # CodebookFormat (nf4)
            (
                spec.QSpec(
                    spec.Encoding(
                        formats.get("nf4"),
                        (spec.ScaleLevel(spec.Block(-1, 4), "float32", True),),
                    ),
                    spec.absmax,
                ),
                (4, 8),
            ),
            # Two-level NVFP4
            (presets.nvfp4, (4, 16)),
            # Block with reduce_axes != ()
            (
                spec.QSpec(
                    spec.Encoding(
                        formats.get("int4"),
                        (
                            spec.ScaleLevel(
                                spec.Block(-3, 4, reduce_axes=(-2, -1)), "float32", True
                            ),
                        ),
                    ),
                    spec.absmax,
                ),
                (2, 8, 3, 3),
            ),
            # Multi-axis Channel (3D per_token -> len(reduce_axes)=1 != 3-1)
            (
                spec.QSpec(
                    spec.Encoding(
                        formats.get("int8"),
                        (spec.ScaleLevel(spec.per_token(), "float32", True),),
                    ),
                    spec.absmax,
                ),
                (2, 4, 8),
            ),
            # Block2D
            (
                spec.QSpec(
                    spec.Encoding(
                        formats.get("int4"),
                        (
                            spec.ScaleLevel(
                                spec.Block2D((-2, -1), (4, 4)), "float32", True
                            ),
                        ),
                    ),
                    spec.absmax,
                ),
                (8, 8),
            ),
        ]
        for sp, shape in bypass_cases:
            x = jnp.ones(shape, dtype=jnp.float32) * 0.5
            qa = quantize(x, sp)
            assert qa.dequantize().shape == shape
            sq = StaticQuantizer(
                scale=qa.scale,
                zero_point=qa.zero_point,
                global_scale=qa.global_scale,
                spec=spec.QSpec(sp.encoding, spec.fixed, rounding="nearest"),
            )
            assert sq(x).shape == shape

        # Non-"nearest" rounding on StaticQuantizer bypasses export_ops
        enc_i8 = spec.Encoding(
            formats.get("int8"), (spec.ScaleLevel(spec.Tensor(), "float32", True),)
        )
        sq_floor = StaticQuantizer(
            scale=jnp.ones((1, 1), dtype=jnp.float32),
            zero_point=None,
            global_scale=None,
            spec=spec.QSpec(enc_i8, spec.fixed, rounding="floor"),
        )
        assert sq_floor(jnp.ones((2, 4), dtype=jnp.float32)).shape == (2, 4)

        # Tensor(reduce_axes=(-1,)) with explicit reduce_axes bypasses export_ops
        enc_t_ra = spec.Encoding(
            formats.get("int8"), (spec.ScaleLevel(spec.Tensor((-1,)), "float32", True),)
        )
        qa_t_ra = quantize(
            jnp.ones((2, 4), dtype=jnp.float32), spec.QSpec(enc_t_ra, spec.absmax)
        )
        assert qa_t_ra.dequantize().shape == (2, 4)

    def test_1d_per_channel_block_plain_onnx_and_error_guards(self) -> None:
        # 1D per-channel (axis=0, block_size=None)
        codes_1d = jnp.array([-4, 0, 3], dtype=jnp.int4)
        s_1d = jnp.array([0.5, 1.0, 2.0], dtype=jnp.float32)
        dq_1d = export_ops.dequantize_linear(
            codes_1d, s_1d, None, axis=0, block_size=None, out_dtype="float32"
        )
        np.testing.assert_allclose(np.asarray(dq_1d), np.array([-2.0, 0.0, 6.0]))

        qdq_1d = export_ops.quantize_dequantize_linear(
            jnp.array([-2.0, 0.0, 6.0], dtype=jnp.float32),
            s_1d,
            None,
            qmin=-8.0,
            qmax=7.0,
            code_dtype="int4",
            axis=0,
            block_size=None,
        )
        np.testing.assert_allclose(np.asarray(qdq_1d), np.array([-2.0, 0.0, 6.0]))

        # Non-None zero_point across 0D/2D tensor, 1D channel, 2D axis=1 channel, and 1D block
        zp_cases: list[
            tuple[np.ndarray, np.ndarray, np.ndarray, int | None, int | None]
        ] = [
            (
                np.array(1.75, dtype=np.float32),
                np.array(0.5, dtype=np.float32),
                np.array(3, dtype=np.uint8),
                None,
                None,
            ),
            (
                np.array([[-0.5, 0.0, 1.5, 3.0]], dtype=np.float32),
                np.array(0.5, dtype=np.float32),
                np.array(2, dtype=np.uint8),
                None,
                None,
            ),
            (
                np.array([-0.5, 1.0, 2.5], dtype=np.float32),
                np.array([0.5, 1.0, 0.25], dtype=np.float32),
                np.array([2, 1, 3], dtype=np.uint8),
                0,
                None,
            ),
            (
                np.array([[0.5, -1.0, 2.0], [1.5, 0.0, 3.5]], dtype=np.float32),
                np.array([0.5, 1.0, 0.25], dtype=np.float32),
                np.array([1, 2, 0], dtype=np.uint8),
                1,
                None,
            ),
            (
                np.arange(-4, 4, dtype=np.float32).reshape(2, 4) * 0.3,
                np.array([[0.5, 0.25], [1.0, 0.5]], dtype=np.float32),
                np.array([[2, 4], [1, 3]], dtype=np.uint8),
                1,
                2,
            ),
        ]
        for x_np, s_np, zp_np, ax, bs in zp_cases:
            # Broadcast s_np and zp_np for numpy ONNX reference
            if ax is None:
                s_ref, zp_ref = s_np, zp_np.astype(np.float32)
            elif bs is None:
                shape_b = [1] * x_np.ndim
                shape_b[ax] = s_np.shape[0]
                s_ref = s_np.reshape(shape_b)
                zp_ref = zp_np.astype(np.float32).reshape(shape_b)
            else:
                s_ref = np.repeat(s_np, bs, axis=ax)
                zp_ref = np.repeat(zp_np.astype(np.float32), bs, axis=ax)
            ref_q = ref_onnx_quantize_linear(x_np, s_ref, zp_ref, 0.0, 15.0)
            ref_dq = ref_onnx_dequantize_linear(ref_q, s_ref, zp_ref, np.float32)
            zp_j = jnp.asarray(zp_np, dtype=jnp.uint4)
            codes_j = jnp.asarray(ref_q, dtype=jnp.uint4)
            dq_out = export_ops.dequantize_linear(
                codes_j,
                jnp.asarray(s_np),
                zp_j,
                axis=ax,
                block_size=bs,
                out_dtype="float32",
            )
            qdq_out = export_ops.quantize_dequantize_linear(
                jnp.asarray(x_np),
                jnp.asarray(s_np),
                zp_j,
                qmin=0.0,
                qmax=15.0,
                code_dtype="uint4",
                axis=ax,
                block_size=bs,
            )
            np.testing.assert_allclose(np.asarray(dq_out), ref_dq, atol=1e-6)
            np.testing.assert_allclose(np.asarray(qdq_out), ref_dq, atol=1e-6)

        # 0D scalar plain_onnx & zero bitcast_convert_type on QArray.dequantize
        with lowering_context(mode="plain_onnx"):
            out_0d = export_ops.quantize_dequantize_linear(
                jnp.float32(1.25),
                jnp.float32(0.5),
                None,
                qmin=-6.0,
                qmax=6.0,
                code_dtype="float4_e2m1fn",
                axis=None,
                block_size=None,
            )
        assert out_0d.shape == ()
        for sp_dq in (
            presets.w8_per_channel,
            spec.QSpec(
                spec.Encoding(
                    formats.get("int4"),
                    (spec.ScaleLevel(spec.per_channel_linear(), "float32", True),),
                ),
                spec.absmax,
            ),
            spec.QSpec(
                spec.Encoding(
                    formats.get("fp8_e4m3fn"),
                    (spec.ScaleLevel(spec.per_channel_linear(), "float32", True),),
                ),
                spec.absmax,
            ),
        ):
            qa_nb = quantize(jnp.ones((4, 8), dtype=jnp.float32), sp_dq)
            jaxpr_dq = jax.make_jaxpr(lambda q: q.dequantize())(qa_nb)
            assert "bitcast_convert_type" not in {
                e.primitive.name for e in jaxpr_dq.jaxpr.eqns
            }

        # StaticQuantizer with 2D Block scale applied to batched 3D input falls back cleanly
        enc_blk2 = spec.Encoding(
            formats.get("int4"), (spec.ScaleLevel(spec.Block(-1, 4), "float32", True),)
        )
        sq_blk2 = StaticQuantizer.from_parts(
            jnp.ones((4, 2), dtype=jnp.float32),
            spec.QSpec(enc_blk2, spec.fixed),
            target_shape=(4, 8),
        )
        with lowering_context(mode="plain_onnx"):
            assert sq_blk2(jnp.ones((2, 4, 8), dtype=jnp.float32)).shape == (2, 4, 8)

        # Unvalidated QArray with non-divisible block shape bypasses export_ops and raises ValueError
        bad_qa = QArray(
            values=jnp.zeros((4, 5), dtype=jnp.int4),
            scale=jnp.ones((4, 2), dtype=jnp.float32),
            zero_point=None,
            global_scale=None,
            encoding=enc_blk2,
            compute_dtype="float32",
        )
        with pytest.raises(ValueError, match="Block shape mismatch"):
            bad_qa.dequantize()

        # plain_onnx with Block granularity, live MXFP4/MXFP8 QArray.dequantize, and E8M0 0x00 safety
        xb = jnp.ones((2, 8), dtype=jnp.float32) * 2.0
        sb = jnp.ones((2, 2), dtype=jnp.float32)
        with lowering_context(mode="plain_onnx"):
            out_b = export_ops.quantize_dequantize_linear(
                xb,
                sb,
                None,
                qmin=-6.0,
                qmax=6.0,
                code_dtype="float4_e2m1fn",
                axis=1,
                block_size=4,
            )
        assert out_b.shape == (2, 8)

        s_e8m0_zero = jax.lax.bitcast_convert_type(
            jnp.zeros((2, 1), dtype=jnp.uint8), jnp.float8_e8m0fnu
        )
        for mx_sp in (presets.mxfp4, presets.mxfp8):
            qa_mx = quantize(jnp.ones((2, 32), dtype=jnp.float32), mx_sp)
            with lowering_context(mode="plain_onnx"):
                jaxpr_mx = jax.make_jaxpr(lambda q: q.dequantize())(qa_mx)
                assert "bitcast_convert_type" not in {
                    e.primitive.name for e in jaxpr_mx.jaxpr.eqns
                }
                assert qa_mx.dequantize().shape == (2, 32)
        with lowering_context(mode="plain_onnx"):

            def fn_mx_zero(v: jax.Array, sc: jax.Array) -> jax.Array:
                return export_ops.quantize_dequantize_linear(
                    v,
                    sc,
                    None,
                    qmin=-6.0,
                    qmax=6.0,
                    code_dtype="float4_e2m1fn",
                    axis=1,
                    block_size=32,
                )

            jaxpr_mx_z = jax.make_jaxpr(fn_mx_zero)(
                jnp.zeros((2, 32), dtype=jnp.float32), s_e8m0_zero
            )
            assert "bitcast_convert_type" not in {
                e.primitive.name for e in jaxpr_mx_z.jaxpr.eqns
            }
            out_mx_z = jax.jit(fn_mx_zero)(
                jnp.zeros((2, 32), dtype=jnp.float32), s_e8m0_zero
            )
            assert bool(jnp.all(out_mx_z == 0.0))

            def fn_mx_i8(v: jax.Array, sc: jax.Array) -> jax.Array:
                return export_ops.quantize_dequantize_linear(
                    v,
                    sc,
                    None,
                    qmin=-128.0,
                    qmax=127.0,
                    code_dtype="int8",
                    axis=1,
                    block_size=32,
                )

            jaxpr_mx_i8 = jax.make_jaxpr(fn_mx_i8)(
                jnp.zeros((2, 32), dtype=jnp.float32), s_e8m0_zero
            )
            assert "bitcast_convert_type" not in {
                e.primitive.name for e in jaxpr_mx_i8.jaxpr.eqns
            }
            assert bool(
                jnp.all(
                    jax.jit(fn_mx_i8)(
                        jnp.zeros((2, 32), dtype=jnp.float32), s_e8m0_zero
                    )
                    == 0.0
                )
            )

        # 1D per-channel float8_e8m0fnu 0x00 in default and plain_onnx modes
        s_1d_e8m0 = jax.lax.bitcast_convert_type(
            jnp.zeros((3,), dtype=jnp.uint8), jnp.float8_e8m0fnu
        )
        codes_1d_fp4 = jnp.array([0.0, 2.0, -4.0], dtype=jnp.float4_e2m1fn)
        dq_1d_mx = jax.jit(
            lambda c, sc: export_ops.dequantize_linear(
                c, sc, None, axis=0, block_size=None, out_dtype="float32"
            )
        )(codes_1d_fp4, s_1d_e8m0)
        assert bool(jnp.all(jnp.isfinite(dq_1d_mx)))
        qdq_1d_mx = jax.jit(
            lambda v, sc: export_ops.quantize_dequantize_linear(
                v,
                sc,
                None,
                qmin=-6.0,
                qmax=6.0,
                code_dtype="float4_e2m1fn",
                axis=0,
                block_size=None,
            )
        )(jnp.zeros((3,), dtype=jnp.float32), s_1d_e8m0)
        assert bool(jnp.all(qdq_1d_mx == 0.0))
        with lowering_context(mode="plain_onnx"):
            dq_1d_plain = export_ops.dequantize_linear(
                codes_1d_fp4,
                s_1d_e8m0,
                None,
                axis=0,
                block_size=None,
                out_dtype="float32",
            )
            assert dq_1d_plain.shape == (3,)

        # Error guards
        with pytest.raises(ValueError, match="non-None axis"):
            export_ops.dequantize_linear(
                codes_1d, s_1d, None, axis=None, block_size=4, out_dtype="float32"
            )
        with pytest.raises(ValueError, match="0 <= axis < ndim"):
            export_ops.dequantize_linear(
                codes_1d, s_1d, None, axis=2, block_size=None, out_dtype="float32"
            )
        with pytest.raises(ValueError, match="block_size"):
            export_ops.dequantize_linear(
                codes_1d, s_1d, None, axis=0, block_size=1, out_dtype="float32"
            )
        with pytest.raises(TypeError, match="real floating"):
            export_ops.quantize_dequantize_linear(
                jnp.ones((3,), dtype=jnp.int32),
                s_1d,
                None,
                qmin=-8.0,
                qmax=7.0,
                code_dtype="int4",
                axis=0,
                block_size=None,
            )
        with pytest.raises(ValueError, match="0D scalar"):
            export_ops.dequantize_linear(
                codes_1d, s_1d, None, axis=None, block_size=None, out_dtype="float32"
            )
        with pytest.raises(ValueError, match="1D shape"):
            export_ops.dequantize_linear(
                codes_1d,
                jnp.float32(1.0),
                None,
                axis=0,
                block_size=None,
                out_dtype="float32",
            )
        with pytest.raises(ValueError, match="Blockwise ONNX scale"):
            export_ops.dequantize_linear(
                jnp.zeros((2, 4), dtype=jnp.int4),
                jnp.ones((2, 3), dtype=jnp.float32),
                None,
                axis=1,
                block_size=2,
                out_dtype="float32",
            )
        with pytest.raises(ValueError, match="zero_point shape"):
            export_ops.dequantize_linear(
                codes_1d,
                s_1d,
                jnp.zeros((2,), dtype=jnp.int4),
                axis=0,
                block_size=None,
                out_dtype="float32",
            )
        with pytest.raises(ValueError, match="zero_point dtype"):
            export_ops.dequantize_linear(
                codes_1d,
                s_1d,
                jnp.zeros((3,), dtype=jnp.uint4),
                axis=0,
                block_size=None,
                out_dtype="float32",
            )
