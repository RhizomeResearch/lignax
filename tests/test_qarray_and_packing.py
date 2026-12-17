"""QArray, Layer 1/2 parity, packing golden vectors, sharding guard, and deserialise_filter_spec tests."""

from __future__ import annotations

import io
import operator
import tracemalloc
from dataclasses import replace
from typing import Any, BinaryIO, cast

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
import pytest
from tests.conftest import (
    assert_aux_data_allowed,
    build_npy_stream,
    build_raw_npy_bytes,
    make_mock_vit,
)
from tests.conftest import (
    assert_bitwise_equal as _assert_bitwise_equal,
)

from lignax import export_ops, formats, gather, numerics, presets, tree_nbytes
from lignax.errors import PartitionedNodeError
from lignax.packing import (
    deserialise_filter_spec,
    pack_values,
    pack_values_host,
    unpack_values,
    unpack_values_host,
    validate_codes_host,
    validate_packed_values_host,
)
from lignax.qarray import QArray, pack_tree, quantize, unpack_tree, validate_sharding
from lignax.rounding import ste_identity
from lignax.spec import (
    Block,
    Block2D,
    Channel,
    Encoding,
    QSpec,
    ScaleLevel,
    Tensor,
    absmax,
    fixed,
    minmax,
    per_channel_conv2d,
    per_channel_linear,
)


class TestQArrayContractsAndParity:
    @pytest.mark.parametrize(
        "spec",
        [
            presets.w8_per_channel,
            presets.a8_per_tensor,
            QSpec(
                Encoding(
                    formats.get("int4_narrow"),
                    (ScaleLevel(per_channel_linear(), "float32", True),),
                ),
                absmax,
            ),
            QSpec(
                Encoding(
                    formats.get("uint4"),
                    (ScaleLevel(per_channel_linear(), "float32", False),),
                ),
                minmax,
            ),
            QSpec(
                Encoding(formats.get("int2"), (ScaleLevel(Tensor(), "float32", True),)),
                absmax,
            ),
            QSpec(
                Encoding(
                    formats.get("ternary"),
                    (ScaleLevel(per_channel_linear(), "float32", True),),
                ),
                absmax,
            ),
            QSpec(
                Encoding(
                    formats.get("fp8_e4m3fn"),
                    (ScaleLevel(per_channel_linear(), "float32", True),),
                ),
                absmax,
            ),
            QSpec(
                Encoding(
                    formats.get("fp8_e5m2"), (ScaleLevel(Tensor(), "float32", True),)
                ),
                absmax,
            ),
            QSpec(
                Encoding(
                    formats.get("fp4_e2m1fn"),
                    (ScaleLevel(Block(-1, 8), "float32", True),),
                ),
                absmax,
            ),
            QSpec(
                Encoding(
                    formats.get("nf4"), (ScaleLevel(Block(-1, 8), "float32", True),)
                ),
                absmax,
            ),
            QSpec(
                Encoding(
                    formats.get("int3"), (ScaleLevel(Channel((-1,)), "float32", True),)
                ),
                absmax,
            ),
            presets.mxfp4,
            presets.mxfp8,
            presets.nf4,
            presets.make_nf4(block_size=16, two_level_scale=True),
            presets.nvfp4,
            presets.nvfp4_2d,
            QSpec(
                Encoding(
                    formats.get("int4_narrow"),
                    (ScaleLevel(per_channel_linear(), "float32", True),),
                ),
                absmax,
                estimator=ste_identity,
            ),
        ],
    )
    def test_fake_quant_matches_qarray_dequantize_eager_and_jit(
        self, spec: QSpec
    ) -> None:
        x = jax.random.normal(jax.random.key(5), (16, 64), dtype=jnp.float32) * 2.5
        x = x.at[0, 0].set(jnp.float32(-0.0))
        if spec.estimator is ste_identity:
            x = x.at[1, 0].set(jnp.float32(1e10))

        fq_e = numerics.fake_quant(x, spec)
        qa_e = quantize(x, spec)
        dq_e = qa_e.dequantize(x.dtype)
        _assert_bitwise_equal(fq_e, dq_e)

        @jax.jit
        def _run_jit(v: jax.Array) -> tuple[jax.Array, jax.Array]:
            return numerics.fake_quant(v, spec), quantize(v, spec).dequantize(v.dtype)

        fq_j, dq_j = _run_jit(x)
        _assert_bitwise_equal(fq_j, dq_j)

        # Verify GetAttrKey registration and aux_data allowlist
        children_with_keys, treedef = jtu.tree_flatten_with_path(qa_e)
        key_names = [path[0].name for path, _ in children_with_keys]
        expected_keys = ["values", "scale"]
        if not spec.encoding.scales[0].symmetric:
            expected_keys.append("zero_point")
        if len(spec.encoding.scales) == 2:
            expected_keys.append("global_scale")
        assert key_names == expected_keys
        node_data = treedef.node_data()
        assert node_data is not None
        assert_aux_data_allowed(node_data[1])
        assert_aux_data_allowed(
            (qa_e.encoding, qa_e.compute_dtype, qa_e.packed, qa_e.pad_last)
        )
        assert treedef is not None

    def test_qarray_pytree_invariants_dunders_stop_gradient_and_from_parts(
        self,
    ) -> None:
        x = jax.random.normal(jax.random.key(0), (8, 16), dtype=jnp.float32)
        qa = quantize(x, presets.w8_per_channel, compute_dtype=jnp.bfloat16)
        assert qa.compute_dtype == "bfloat16"
        assert qa.dequantize().dtype == jnp.bfloat16
        assert qa.dequantize(jnp.float32).dtype == jnp.float32

        # eq=False (identity equality; works inside jit without TracerBoolConversionError)
        qa2 = quantize(x, presets.w8_per_channel, compute_dtype=jnp.bfloat16)
        assert (qa == qa2) is False
        qa_same = qa
        assert (qa == qa_same) is True

        def _self_eq(a: QArray) -> jax.Array:
            alias = a
            return jnp.asarray(a == alias)

        jit_self_eq = jax.jit(_self_eq)
        jit_pair_eq = jax.jit(lambda a, b: jnp.asarray(a == b))
        assert bool(jit_self_eq(qa)) is True
        assert bool(jit_pair_eq(qa, qa2)) is False

        # quantize rejects non-float input with TypeError and wrong external scale shape with ValueError
        with pytest.raises(TypeError, match="real floating"):
            quantize(jnp.ones((8, 16), dtype=jnp.int32), presets.w8_per_channel)
        with pytest.raises(ValueError, match="broadcast"):
            quantize(
                x,
                QSpec(qa.encoding, fixed),
                scale=jnp.ones((2, 1), dtype=jnp.float32),
            )
        with pytest.raises(ValueError, match="scale mismatch"):
            quantize(
                x,
                QSpec(qa.encoding, fixed),
                scale=jnp.ones((1, 1), dtype=jnp.float32),
            )

        # Zero-validation __post_init__ and tree_unflatten allow None and ShapeDtypeStruct leaves
        qa_none = QArray(
            values=None,
            scale=None,
            zero_point=None,
            global_scale=None,
            encoding=qa.encoding,
            compute_dtype="bfloat16",
        )
        assert "QArray(" in repr(qa_none)
        assert "QArray(" in repr(qa)

        # Whole-Node Integrity raises PartitionedNodeError on None children
        for method in (qa_none.dequantize, qa_none.pack, qa_none.unpack):
            with pytest.raises(PartitionedNodeError) as exc_info:
                method()
            assert exc_info.value.node_type == "QArray"
            assert exc_info.value.missing_fields == ("values", "scale")

        # Never implements __jax_array__
        assert not hasattr(QArray, "__jax_array__")

        # Arithmetic dunders and __array__ raise descriptive TypeError
        for op in (
            operator.add,
            operator.sub,
            operator.mul,
            operator.matmul,
            operator.truediv,
        ):
            with pytest.raises(TypeError, match="QArray"):
                op(qa, 1.0)
            with pytest.raises(TypeError, match="QArray"):
                op(1.0, qa)
        with pytest.raises(TypeError, match="QArray"):
            _ = -qa
        with pytest.raises(TypeError, match="QArray"):
            np.asarray(qa)

        # stop_gradient blocks gradients into QArray.scale while preserving activation gradient
        def _loss(q_node: QArray, act: jax.Array) -> jax.Array:
            w = q_node.dequantize(jnp.float32)
            return jnp.sum(act @ w.T)

        act = jnp.ones((4, 16), dtype=jnp.float32)
        dq_grad, dact_grad = jax.grad(_loss, argnums=(0, 1), allow_int=True)(qa, act)
        np.testing.assert_array_equal(
            np.asarray(dq_grad.scale), np.zeros_like(qa.scale)
        )
        assert float(jnp.linalg.norm(dact_grad)) > 0.0

        # Also test FP8 QArray where values is inexact floating
        qa_fp8 = quantize(
            x,
            QSpec(
                Encoding(
                    formats.get("fp8_e4m3fn"),
                    (ScaleLevel(per_channel_linear(), "float32", True),),
                ),
                absmax,
            ),
        )
        dq_fp8, dact_fp8 = jax.grad(_loss, argnums=(0, 1))(qa_fp8, act)
        np.testing.assert_array_equal(
            np.asarray(dq_fp8.scale), np.zeros_like(qa_fp8.scale)
        )
        np.testing.assert_array_equal(
            np.asarray(dq_fp8.values.astype(jnp.float32)),
            np.zeros((8, 16), dtype=np.float32),
        )
        assert float(jnp.linalg.norm(dact_fp8)) > 0.0

        # QArray.from_parts validates shapes, dtypes, and packing metadata
        rebuilt = QArray.from_parts(
            qa.values, qa.scale, qa.encoding, compute_dtype=jnp.bfloat16
        )
        assert rebuilt.compute_dtype == "bfloat16"
        with pytest.raises(ValueError, match="zero_point must be None"):
            QArray.from_parts(qa.values, qa.scale, qa.encoding, zero_point=qa.scale)
        with pytest.raises(ValueError, match="pad_last must be 0"):
            QArray.from_parts(qa.values, qa.scale, qa.encoding, pad_last=1)
        with pytest.raises(ValueError, match="scale mismatch"):
            QArray.from_parts(
                qa.values, jnp.ones((2, 1), dtype=jnp.float32), qa.encoding
            )
        with pytest.raises(ValueError, match="bits <= 4"):
            QArray.from_parts(qa.values, qa.scale, qa.encoding, packed=True)
        with pytest.raises(ValueError, match="global_scale must be None"):
            QArray.from_parts(qa.values, qa.scale, qa.encoding, global_scale=qa.scale)

        # Packed QArray.from_parts valid and invalid pad_last
        enc_i4 = Encoding(
            formats.get("int4_narrow"),
            (ScaleLevel(per_channel_linear(), "float32", True),),
        )
        q4_p = quantize(x[:, :5], QSpec(enc_i4, absmax)).pack()
        rebuilt_p = QArray.from_parts(
            q4_p.values, q4_p.scale, enc_i4, packed=True, pad_last=1
        )
        assert rebuilt_p.logical_shape == (8, 5)
        with pytest.raises(ValueError, match="0 <= pad_last < 2"):
            QArray.from_parts(q4_p.values, q4_p.scale, enc_i4, packed=True, pad_last=2)
        with pytest.raises(ValueError, match="0D scalar"):
            QArray.from_parts(
                jnp.uint8(0),
                jnp.float32(1.0),
                Encoding(formats.get("int4"), (ScaleLevel(Tensor(), "float32", True),)),
                packed=True,
            )

        # Two-level QArray missing global_scale raises PartitionedNodeError
        qa_nv_part = QArray(
            values=jnp.zeros((4, 16), dtype=jnp.float4_e2m1fn),
            scale=jnp.ones((4, 1), dtype=jnp.float8_e4m3fn),
            zero_point=None,
            global_scale=None,
            encoding=presets.nvfp4.encoding,
            compute_dtype="float32",
        )
        with pytest.raises(PartitionedNodeError) as nv_exc:
            qa_nv_part.dequantize()
        assert nv_exc.value.missing_fields == ("global_scale",)


class TestGather:
    @pytest.mark.parametrize(
        "spec",
        [
            presets.w8_per_channel,
            QSpec(presets.w4_per_channel.encoding, absmax),
            presets.nvfp4_2d,
            presets.make_nf4(block_size=8),
            QSpec(
                Encoding(
                    formats.get("int2"), (ScaleLevel(Block(-1, 8), symmetric=False),)
                ),
                minmax,
            ),
            QSpec(Encoding(formats.get("int4"), (ScaleLevel(Tensor()),)), absmax),
            QSpec(Encoding(formats.get("int4"), (ScaleLevel(Channel((-2,))),)), absmax),
            QSpec(
                Encoding(
                    formats.get("uint4"), (ScaleLevel(Block(-2, 16), symmetric=False),)
                ),
                minmax,
            ),
            QSpec(
                Encoding(
                    formats.get("uint4"),
                    (ScaleLevel(Block2D((-1, -2), (8, 16)), symmetric=False),),
                ),
                minmax,
            ),
        ],
    )
    def test_selects_original_groups_before_decoding(self, spec):
        x = jax.random.normal(jax.random.key(42), (32, 64))
        q = quantize(x, spec, compute_dtype=jnp.bfloat16)
        packed = q.pack()
        # Full unpacked decode is a control for grouping, broadcasting and casting.
        dense = np.asarray(q.dequantize())
        ids = jnp.array([[17, 0, 17], [31, 15, 16]])
        batched = jax.jit(gather)(packed, ids)
        assert batched.dtype == jnp.bfloat16
        np.testing.assert_array_equal(batched, dense[ids])
        single = jax.checkpoint(lambda i: gather(packed, i))
        np.testing.assert_array_equal(single(ids[0, 0]), dense[17])
        np.testing.assert_array_equal(jax.jit(jax.vmap(single))(ids[0]), dense[ids[0]])
        assert gather(packed, jnp.empty((2, 0), jnp.int32)).shape == (2, 0, 64)

    def test_id_policy_odd_width_frozen_gradients_and_ir(self):
        from jax.experimental import checkify

        x = jnp.arange(257 * 5, dtype=jnp.float32).reshape(257, 5)
        q = quantize(x, QSpec(presets.w4_per_channel.encoding, absmax)).pack()
        ids = jnp.array([-257, -1, 0, 256, 257])
        y = gather(q, ids)
        assert bool(jnp.all(jnp.isnan(y[jnp.array([0, 1, 4])])))
        expected = np.asarray(q.dequantize())[[0, 256]]
        np.testing.assert_array_equal(y[2:4], expected)
        for table in (q, q.unpack()):
            host = jax.tree.map(np.asarray, table)
            np.testing.assert_array_equal(gather(host, ids[2:4]), expected)
        assert bool(jnp.isnan(gather(q, jnp.uint32(2**32 - 1))).all())
        np.testing.assert_array_equal(gather(q, jnp.int8(0)), expected[0])
        assert bool(jnp.isnan(gather(q, 1 << 64)).all())
        for dtype in (np.int64, np.uint64):
            # Narrowing large NumPy IDs to int32 would silently select row zero.
            wide = np.array([256, 1 << 32], dtype=dtype)
            rows = gather(q, wide)
            np.testing.assert_array_equal(rows[0], expected[1])
            assert bool(jnp.isnan(rows[1]).all())
        checked = jax.jit(checkify.checkify(lambda i: gather(q, i, mode="checked")))
        assert "outside" in str(checked(ids)[0].get())
        assert checked(ids[2:4])[0].get() is None

        # A checkify reduction can fuse with the input cast on CUDA.
        narrow = np.zeros((16, 64), np.int8)
        narrow[-1, -1] = -1
        for dtype in (jnp.int2, jnp.int4):
            err, rows = checked(jnp.asarray(narrow, dtype))
            assert "outside" in str(err.get())
            np.testing.assert_array_equal(rows[0, 0], expected[0])
            assert bool(jnp.isnan(rows[-1, -1]).all())
        for table, index in ((q, ids), (q.unpack(), ids[:0])):
            with pytest.raises(ValueError, match="represent NaN"):
                gather(replace(table, compute_dtype="float4_e2m1fn"), index)
        for bad in (jnp.array(1.0), jnp.array(False)):
            with pytest.raises(TypeError, match="integer"):
                gather(q, bad)
        with (
            export_ops.lowering_context(mode="plain_onnx"),
            pytest.raises(ValueError, match="ONNX export"),
        ):
            gather(q, 0)

        def loss(scales, adapter):
            return (gather(replace(q, scale=scales), ids[2:4]) * adapter).sum()

        ds, da = jax.grad(loss, argnums=(0, 1))(q.scale, jnp.ones((5,)))
        np.testing.assert_array_equal(ds, jnp.zeros_like(ds))
        np.testing.assert_array_equal(da, expected.sum(0))
        trace = jax.make_jaxpr(gather)(q, ids)
        assert all(
            getattr(v.aval, "shape", None) != (257, 5)
            for eqn in trace.jaxpr.eqns
            for v in eqn.outvars
        )

    @pytest.mark.parametrize(
        "axis_type", [jax.sharding.AxisType.Explicit, jax.sharding.AxisType.Auto]
    )
    def test_explicit_vocabulary_and_id_shards(self, axis_type):
        if jax.device_count() < 4:
            pytest.skip("requires a 2 x 2 device mesh")
        P = jax.sharding.PartitionSpec
        mesh = jax.sharding.Mesh(
            np.array(jax.devices()[:4]).reshape(2, 2),
            ("v", "dp"),
            axis_types=(axis_type,) * 2,
        )
        q = quantize(
            jnp.arange(32 * 32, dtype=jnp.float32).reshape(32, 32),
            QSpec(presets.w4_per_channel.encoding, absmax),
        ).pack()
        ids = jnp.array([31, 0, 17, 0])
        expected = np.asarray(q.dequantize())[ids]
        with jax.set_mesh(mesh):
            sharded = jax.device_put(q, jax.sharding.NamedSharding(mesh, P("v")))
            batch = jax.device_put(ids, jax.sharding.NamedSharding(mesh, P("dp")))
            out = jax.jit(
                lambda table, index: gather(table, index, out_sharding=P("dp", None))
            )(sharded, batch)
            assert out.sharding.is_equivalent_to(
                jax.sharding.NamedSharding(mesh, P("dp", None)), ndim=2
            )
            np.testing.assert_array_equal(out, expected)

            # Split the sequence axis independently of the table's features.
            sharded = replace(
                q,
                values=jax.device_put(
                    q.values, jax.sharding.NamedSharding(mesh, P(None, "v"))
                ),
            )
            tokens = jax.device_put(
                ids.reshape(2, 2), jax.sharding.NamedSharding(mesh, P(None, "dp"))
            )
            out_spec = P(None, "dp", "v")
            matrix = jax.jit(
                lambda table, index: gather(table, index, out_sharding=out_spec)
            )(sharded, tokens)
            assert matrix.sharding.is_equivalent_to(
                jax.sharding.NamedSharding(mesh, out_spec), ndim=3
            )
            np.testing.assert_array_equal(matrix, expected.reshape(2, 2, 32))


class TestPackingGoldenVectorsAndSharding:
    @pytest.mark.parametrize("tail", [(1, 3, 3), (9, 1, 1)])
    @pytest.mark.parametrize(
        ("dtype", "row", "packed_row", "pad_last"),
        [
            ("int4", range(-4, 5), [0xDC, 0xFE, 0x10, 0x32, 0x04], 1),
            ("int2", [-2, -1, 0, 1] * 2 + [-2], [0x4E, 0x4E, 0x02], 3),
        ],
    )
    def test_packed_rows_reconstruct_distinct_kernels_in_scan(
        self, tail, dtype, row, packed_row, pad_last
    ):
        enc = Encoding(
            formats.get(dtype), (ScaleLevel(per_channel_conv2d()),), row_ndim=3
        )
        assert Encoding.from_dict(enc.to_dict()) == enc
        shape = (2, 32, *tail)
        codes = np.broadcast_to(np.array(row, dtype), (2, 32, 9)).reshape(shape)
        q = QArray.from_parts(jnp.asarray(codes), jnp.ones((2, 32, 1, 1, 1)), enc)
        packed = jax.jit(QArray.pack)(q)
        golden = np.broadcast_to(
            np.array(packed_row, np.uint8), (2, 32, len(packed_row))
        )
        np.testing.assert_array_equal(packed.values, golden)
        layout = enc.layout(shape, "float32", packed=True)
        assert layout.unpacked_tail_shape == packed.unpacked_tail_shape == tail
        assert packed.nbytes == layout.nbytes == 2 * 32 * (len(packed_row) + 4)
        assert packed.logical_shape == shape
        assert packed.unpack().unpacked_tail_shape == ()
        restored = QArray.from_parts(
            packed.values,
            packed.scale,
            enc,
            packed=True,
            pad_last=pad_last,
            unpacked_tail_shape=tail,
        )
        _, scanned = jax.lax.scan(lambda c, x: (c, x.dequantize()), None, restored)
        np.testing.assert_array_equal(scanned, codes.astype(np.float32))
        np.testing.assert_array_equal(jax.vmap(QArray.unpack)(packed).values, codes)
        host, did_pack, pad = pack_values_host(codes, enc.format, layout=layout)
        assert did_pack and pad == pad_last
        np.testing.assert_array_equal(host, golden)
        np.testing.assert_array_equal(
            unpack_values_host(host, enc.format, pad, layout=layout), codes
        )
        with pytest.raises(ValueError, match="does not match"):
            pack_values_host(codes.reshape((2, 32, 3, 1, 3)), enc.format, layout=layout)
        for bad in ((), (3, 3), (1, 1, 10), (-1, -1, 9)):
            with pytest.raises(ValueError, match="unpacked_tail_shape"):
                QArray.from_parts(
                    packed.values,
                    packed.scale,
                    enc,
                    packed=True,
                    pad_last=pad_last,
                    unpacked_tail_shape=bad,
                )

    def test_row_encoding_eligibility_storage_and_partition_limits(self):
        fmt = formats.get("int4")
        for gran in [Channel((-1,)), Tensor((-2, -1)), Block(-1, 4), Block2D()]:
            with pytest.raises(ValueError, match="row"):
                Encoding(fmt, (ScaleLevel(gran),), row_ndim=3)
        for bad in [True, 0, -1, 1.5]:
            with pytest.raises(ValueError, match="row_ndim"):
                Encoding(fmt, (ScaleLevel(Tensor()),), row_ndim=bad)
        enc = Encoding(fmt, (ScaleLevel(Tensor()),), row_ndim=3)
        with pytest.raises(ValueError, match="row_ndim"):
            enc.layout((4, 4), "float32")
        shape = (384, 384, 1, 1)
        assert enc.layout(shape, "float32", packed=True).values.shape == (384, 192)
        assert (
            replace(enc, row_ndim=1).layout(shape, "float32", packed=True).nbytes
            == 147456 + 4
        )
        assert enc.layout(shape, "float32", packed=True).nbytes == 73728 + 4

        model = quantize(jnp.ones((4, 8, 1, 1)), QSpec(enc, absmax)).pack()
        mesh = jax.sharding.AbstractMesh((2,), ("tp",))
        P = jax.sharding.PartitionSpec
        validate_sharding(model, P("tp", None, None, None), mesh=mesh)
        for axis in (1, 2, 3):
            with pytest.raises(ValueError, match="flattened row"):
                validate_sharding(model, P(*(None,) * axis, "tp"), mesh=mesh)
        with pytest.raises(ValueError, match="Non-divisible shard"):
            validate_sharding(
                model, replace(model, values=P("tp"), scale=P("tp")), mesh=mesh
            )
        weights = quantize(
            jnp.ones((4, 5)), QSpec(presets.w4_per_channel.encoding, absmax)
        )
        pair = (model, weights)
        assert tree_nbytes(pair, packed=None) == (16 + 4) + (20 + 16)
        assert tree_nbytes(pair, packed=True) == (16 + 4) + (12 + 16)
        assert tree_nbytes(pair, packed=False) == (32 + 4) + (20 + 16)

    def test_lsb_first_golden_byte_vectors_all_packed_formats(self) -> None:
        # 1. int4 with odd length 5: [-8, -1, 0, 7, -3] -> nibbles [8, 15, 0, 7, 13, 0(pad)]
        # Bytes (LSB-first): [0xF8, 0x70, 0x0D]
        enc_i4 = Encoding(formats.get("int4"), (ScaleLevel(Tensor(), "float32", True),))
        vals_i4 = jnp.array([-8, -1, 0, 7, -3], dtype=jnp.int4)
        qa_i4 = QArray.from_parts(vals_i4, jnp.ones((1,), dtype=jnp.float32), enc_i4)
        packed_i4 = qa_i4.pack()
        assert packed_i4.packed is True
        assert packed_i4.pad_last == 1
        assert packed_i4.logical_shape == (5,)
        np.testing.assert_array_equal(
            np.asarray(packed_i4.values), np.array([0xF8, 0x70, 0x0D], dtype=np.uint8)
        )
        # Idempotent double pack/unpack
        assert packed_i4.pack() is packed_i4
        unpacked_i4 = packed_i4.unpack()
        assert unpacked_i4.unpack() is unpacked_i4
        np.testing.assert_array_equal(
            np.asarray(unpacked_i4.values, dtype=np.int32), np.array([-8, -1, 0, 7, -3])
        )

        # 2. uint4 with length 3: [1, 15, 9] -> nibbles [1, 15, 9, 0(pad)] -> [0xF1, 0x09]
        enc_u4 = Encoding(
            formats.get("uint4"), (ScaleLevel(Tensor(), "float32", False),)
        )
        vals_u4 = jnp.array([1, 15, 9], dtype=jnp.uint4)
        qa_u4 = QArray.from_parts(
            vals_u4,
            jnp.ones((1,), dtype=jnp.float32),
            enc_u4,
            zero_point=jnp.zeros((1,), dtype=jnp.uint4),
        )
        packed_u4 = qa_u4.pack()
        assert packed_u4.pad_last == 1
        np.testing.assert_array_equal(
            np.asarray(packed_u4.values), np.array([0xF1, 0x09], dtype=np.uint8)
        )
        np.testing.assert_array_equal(
            np.asarray(packed_u4.unpack().values, dtype=np.int32), np.array([1, 15, 9])
        )

        # 3. int2 with length 5: [-2, -1, 0, 1, -1] -> crumbs [2, 3, 0, 1, 3, 0, 0, 0]
        # Byte 0: 2 | (3<<2) | (0<<4) | (1<<6) = 2 + 12 + 0 + 64 = 78 (0x4E); Byte 1: 3 (0x03)
        enc_i2 = Encoding(formats.get("int2"), (ScaleLevel(Tensor(), "float32", True),))
        vals_i2 = jnp.array([-2, -1, 0, 1, -1], dtype=jnp.int2)
        qa_i2 = QArray.from_parts(vals_i2, jnp.ones((1,), dtype=jnp.float32), enc_i2)
        packed_i2 = qa_i2.pack()
        assert packed_i2.pad_last == 3
        np.testing.assert_array_equal(
            np.asarray(packed_i2.values), np.array([0x4E, 0x03], dtype=np.uint8)
        )
        np.testing.assert_array_equal(
            np.asarray(packed_i2.unpack().values, dtype=np.int32),
            np.array([-2, -1, 0, 1, -1]),
        )
        np.testing.assert_array_equal(
            jax.jit(QArray.dequantize)(packed_i2), [-2, -1, 0, 1, -1]
        )

        # 4. uint2 with length 4: [0, 1, 2, 3] -> 0 | (1<<2) | (2<<4) | (3<<6) = 0xE4
        enc_u2 = Encoding(
            formats.get("uint2"), (ScaleLevel(Tensor(), "float32", False),)
        )
        vals_u2 = jnp.array([0, 1, 2, 3], dtype=jnp.uint2)
        qa_u2 = QArray.from_parts(
            vals_u2,
            jnp.ones((1,), dtype=jnp.float32),
            enc_u2,
            zero_point=jnp.zeros((1,), dtype=jnp.uint2),
        )
        packed_u2 = qa_u2.pack()
        assert packed_u2.pad_last == 0
        np.testing.assert_array_equal(
            np.asarray(packed_u2.values), np.array([0xE4], dtype=np.uint8)
        )
        np.testing.assert_array_equal(
            np.asarray(packed_u2.unpack().values, dtype=np.int32),
            np.array([0, 1, 2, 3]),
        )

        # 5. int3 (uses 4-bit lanes, 2 lanes/byte): [-4, 3, -1] -> [0x3C, 0x0F]
        enc_i3 = Encoding(formats.get("int3"), (ScaleLevel(Tensor(), "float32", True),))
        vals_i3 = jnp.array([-4, 3, -1], dtype=jnp.int4)
        qa_i3 = QArray.from_parts(vals_i3, jnp.ones((1,), dtype=jnp.float32), enc_i3)
        packed_i3 = qa_i3.pack()
        assert packed_i3.pad_last == 1
        np.testing.assert_array_equal(
            np.asarray(packed_i3.values), np.array([0x3C, 0x0F], dtype=np.uint8)
        )
        np.testing.assert_array_equal(
            np.asarray(packed_i3.unpack().values, dtype=np.int32), np.array([-4, 3, -1])
        )

        # 6. fp4_e2m1fn nibble round-trip: [0.5(1), -6.0(15), -0.0(8)] -> [0xF1, 0x08]
        enc_fp4 = Encoding(
            formats.get("fp4_e2m1fn"), (ScaleLevel(Tensor(), "float32", True),)
        )
        vals_fp4 = jnp.array([0.5, -6.0, -0.0], dtype=jnp.float4_e2m1fn)
        qa_fp4 = QArray.from_parts(vals_fp4, jnp.ones((1,), dtype=jnp.float32), enc_fp4)
        packed_fp4 = qa_fp4.pack()
        assert packed_fp4.pad_last == 1
        np.testing.assert_array_equal(
            np.asarray(packed_fp4.values), np.array([0xF1, 0x08], dtype=np.uint8)
        )
        _assert_bitwise_equal(
            packed_fp4.dequantize(jnp.float32), qa_fp4.dequantize(jnp.float32)
        )

        # 7. No-ops: bits >= 5 (int8) and 0D scalar int4
        qa_i8 = quantize(jnp.ones((4, 5), dtype=jnp.float32), presets.a8_per_tensor)
        assert qa_i8.pack() is qa_i8
        qa_0d = quantize(jnp.float32(1.0), QSpec(enc_i4, absmax))
        assert qa_0d.pack() is qa_0d

        # 8. Leading-axis invariance under vmap and lax.scan
        x_stack = jax.random.normal(jax.random.key(2), (3, 4, 5), dtype=jnp.float32)
        sp_ch = QSpec(
            Encoding(
                formats.get("int4_narrow"),
                (ScaleLevel(per_channel_linear(), "float32", True),),
            ),
            absmax,
        )
        qa_stack = quantize(x_stack, sp_ch).pack()
        assert qa_stack.values.shape == (3, 4, 3)
        assert qa_stack.pad_last == 1
        assert qa_stack.logical_shape == (3, 4, 5)
        vmapped_dq = jax.vmap(lambda q: q.dequantize(jnp.float32))(qa_stack)
        _assert_bitwise_equal(vmapped_dq, qa_stack.dequantize(jnp.float32))

        def _scan_body(
            carry: jax.Array, q_layer: QArray
        ) -> tuple[jax.Array, jax.Array]:
            w = q_layer.dequantize(jnp.float32)
            return carry + jnp.sum(w), w

        _, scanned_w = jax.lax.scan(_scan_body, jnp.float32(0.0), qa_stack)
        _assert_bitwise_equal(scanned_w, qa_stack.dequantize(jnp.float32))

        # 9. pack_tree / unpack_tree and nbytes reduction
        vit = make_mock_vit()
        q_w = quantize(vit.blocks[0].qkv.weight, sp_ch)
        tree = {"q": q_w, "plain": vit.blocks[0].qkv.bias}
        p_tree = pack_tree(tree)
        assert p_tree["q"].packed is True
        assert p_tree["q"].nbytes < q_w.nbytes
        u_tree = unpack_tree(p_tree)
        assert u_tree["q"].packed is False
        _assert_bitwise_equal(u_tree["q"].dequantize(), q_w.dequantize())

        # 10. <16-level CodebookFormat (3 levels -> bits=2, uint4, 4 lanes/byte) and (4, 0) empty last axis
        cb3 = formats.CodebookFormat("cb3", (-1.0, 0.0, 1.0))
        sp_cb3 = QSpec(
            Encoding(cb3, (ScaleLevel(Tensor(), "float32", True),)),
            absmax,
        )
        qa_cb3 = quantize(
            jnp.array([[-1.0, 0.0, 1.0, -1.0, 1.0]], dtype=jnp.float32), sp_cb3
        )
        p_cb3 = qa_cb3.pack()
        assert p_cb3.values.shape == (1, 2) and p_cb3.pad_last == 3
        _assert_bitwise_equal(p_cb3.dequantize(), qa_cb3.dequantize())

        enc_ch_col = Encoding(
            formats.get("int4"), (ScaleLevel(Channel((-2,)), "float32", True),)
        )
        qa_empty_last = QArray.from_parts(
            jnp.zeros((4, 0), dtype=jnp.int4),
            jnp.ones((1, 0), dtype=jnp.float32),
            enc_ch_col,
        )
        p_empty_last = qa_empty_last.pack()
        assert p_empty_last.values.shape == (4, 0) and p_empty_last.pad_last == 0
        assert p_empty_last.unpack().values.shape == (4, 0)

        # pack_tree and unpack_tree report full key path on PartitionedNodeError
        qa_part = QArray(
            values=None,
            scale=None,
            zero_point=None,
            global_scale=None,
            encoding=enc_i4,
            compute_dtype="float32",
        )
        with pytest.raises(PartitionedNodeError) as pack_exc:
            pack_tree({"nested": {"w": qa_part}})
        assert pack_exc.value.path == "nested.w"
        with pytest.raises(PartitionedNodeError) as unpack_exc:
            unpack_tree({"nested": {"w": qa_part}})
        assert unpack_exc.value.path == "nested.w"

    def test_validate_sharding_accepts_and_rejects_packed_axis_minus_one(self) -> None:
        P = jax.sharding.PartitionSpec
        mesh = jax.sharding.AbstractMesh((2, 2), ("dp", "tp"))
        mesh_1 = jax.sharding.AbstractMesh((2, 1), ("dp", "tp"))

        # Odd last dim -> pad_last = 1
        enc_i4 = Encoding(
            formats.get("int4_narrow"),
            (ScaleLevel(per_channel_linear(), "float32", True),),
        )
        q_odd = quantize(
            jnp.ones((4, 5), dtype=jnp.float32), QSpec(enc_i4, absmax)
        ).pack()
        assert q_odd.pad_last == 1

        # Sharding axis != -1 (including short PartitionSpec("dp")) is allowed even with pad_last > 0
        validate_sharding({"w": q_odd}, {"w": P("dp")}, mesh=mesh)
        validate_sharding(
            {"w": q_odd}, {"w": jax.sharding.NamedSharding(mesh, P("dp", None))}
        )
        # Size-1 mesh axis on axis=-1 is unsharded -> allowed
        validate_sharding(
            {"w": q_odd}, {"w": jax.sharding.NamedSharding(mesh_1, P("dp", "tp"))}
        )
        # Leaf-aligned sharding tree also works
        q_sharding_leaf = jtu.tree_map(lambda _: P("dp"), q_odd)
        validate_sharding({"w": q_odd}, {"w": q_sharding_leaf}, mesh=mesh)

        # Sharding axis == -1 with pad_last > 0 raises ValueError
        with pytest.raises(ValueError, match="pad_last=1 > 0"):
            validate_sharding(
                {"w": q_odd}, {"w": jax.sharding.NamedSharding(mesh, P(None, "tp"))}
            )
        with pytest.raises(ValueError, match="pad_last=1 > 0"):
            validate_sharding({"w": q_odd}, {"w": P(None, "tp")})

        # Blocked axis=-1: int2 (lanes=4) + Block(-1, 6) on shape (4, 12) -> packed_last = 3, pad_last = 0
        enc_i2_blk6 = Encoding(
            formats.get("int2"), (ScaleLevel(Block(-1, 6), "float32", True),)
        )
        q_blk6 = quantize(
            jnp.ones((4, 12), dtype=jnp.float32), QSpec(enc_i2_blk6, absmax)
        ).pack()
        assert q_blk6.values.shape == (4, 3) and q_blk6.pad_last == 0
        # Bare PartitionSpec without mesh on blocked axis=-1 raises ValueError
        with pytest.raises(ValueError, match="NamedSharding or an explicit mesh"):
            validate_sharding({"w": q_blk6}, {"w": P(None, "tp")})
        # packed_last=3 not divisible by n_shards=2 -> raises ValueError
        with pytest.raises(ValueError, match="non-divisible shard width"):
            validate_sharding({"w": q_blk6}, {"w": P(None, "tp")}, mesh=mesh)

        # int2 (lanes=4) + Block(-1, 6) on shape (4, 24) -> packed_last = 6; n_shards = 2 -> 3*4=12 % 6 == 0 -> valid!
        q_blk6_ok = quantize(
            jnp.ones((4, 24), dtype=jnp.float32), QSpec(enc_i2_blk6, absmax)
        ).pack()
        validate_sharding(
            {"w": q_blk6_ok}, {"w": jax.sharding.NamedSharding(mesh, P(None, "tp"))}
        )

        # int2 (lanes=4) + Block(-1, 6) on shape (4, 24), n_shards=3 -> packed_last/3=2, 2*4=8 % 6 != 0 -> rejected!
        mesh3 = jax.sharding.AbstractMesh((3,), ("tp",))
        with pytest.raises(ValueError, match="non-divisible shard width"):
            validate_sharding(
                {"w": q_blk6_ok},
                {"w": jax.sharding.NamedSharding(mesh3, P(None, "tp"))},
            )

        # Block2D blocking axis=-1, compound axis tuple, unpacked no-op, invalid sharding type
        enc_b2d = Encoding(
            formats.get("int4"),
            (ScaleLevel(Block2D((-2, -1), (4, 8)), "float32", True),),
        )
        q_b2d_unpacked = quantize(
            jnp.ones((4, 16), dtype=jnp.float32), QSpec(enc_b2d, absmax)
        )
        validate_sharding({"w": q_b2d_unpacked}, {"w": P(None, "tp")}, mesh=mesh)
        q_b2d = q_b2d_unpacked.pack()
        validate_sharding(
            {"w": q_b2d}, {"w": jax.sharding.NamedSharding(mesh, P(None, "tp"))}
        )
        # Compound axis tuple ("dp", "tp") -> 4 shards; packed_last=8 -> 2*2=4 % 8 != 0 -> rejected!
        with pytest.raises(ValueError, match="non-divisible shard width"):
            validate_sharding(
                {"w": q_b2d},
                {"w": jax.sharding.NamedSharding(mesh, P(None, ("dp", "tp")))},
            )
        with pytest.raises(TypeError, match="Expected NamedSharding"):
            validate_sharding({"w": q_b2d}, {"w": "bad_sharding"})
        with pytest.raises(TypeError, match="Expected NamedSharding"):
            validate_sharding({"w": q_b2d_unpacked}, {"w": "bad_sharding"})

        # Prefix/broadcast shardings, UNCONSTRAINED, unknown mesh axis, and PartitionedNodeError path
        validate_sharding({"w": q_odd}, None)
        validate_sharding({"w": q_odd}, P("dp"), mesh=mesh)
        q_even = quantize(
            jnp.ones((4, 6), dtype=jnp.float32), QSpec(enc_i4, absmax)
        ).pack()
        validate_sharding({"w": q_even}, {"w": P("dp", P.UNCONSTRAINED)}, mesh=mesh)
        with pytest.raises(ValueError, match="UNCONSTRAINED"):
            validate_sharding({"w": q_odd}, {"w": P("dp", P.UNCONSTRAINED)}, mesh=mesh)
        with pytest.raises(ValueError, match="Unknown mesh axis"):
            validate_sharding({"w": q_blk6}, {"w": P(None, "unknown_ax")}, mesh=mesh)
        qa_part = QArray(
            values=None,
            scale=None,
            zero_point=None,
            global_scale=None,
            encoding=enc_i4,
            compute_dtype="float32",
        )
        with pytest.raises(PartitionedNodeError) as sh_exc:
            validate_sharding({"nested": {"w": qa_part}}, None)
        assert sh_exc.value.path == "nested.w"


class TestDeserialiseFilterSpec:
    @pytest.mark.parametrize(
        "dt_name",
        [
            "int2",
            "uint2",
            "int4",
            "uint4",
            "float4_e2m1fn",
            "float8_e4m3fn",
            "float8_e5m2",
            "float8_e8m0fnu",
        ],
    )
    def test_all_eight_1byte_ml_dtypes_and_fortran_order(self, dt_name: str) -> None:
        dt = np.dtype(jnp.dtype(dt_name))
        if dt_name in ("int2", "uint2"):
            raw_bytes = (np.arange(12, dtype=np.uint8) % 4).reshape(3, 4)
        elif dt_name in ("int4", "uint4", "float4_e2m1fn"):
            raw_bytes = (np.arange(12, dtype=np.uint8) % 16).reshape(3, 4)
        else:
            raw_bytes = np.arange(12, dtype=np.uint8).reshape(3, 4)
        np_arr = raw_bytes.view(dt)
        expected_jax_u8 = np.asarray(jnp.asarray(np_arr)).view(np.uint8)

        for fortran in (False, True):
            stream = build_npy_stream([np_arr], fortran_order=fortran)
            # Load into ShapeDtypeStruct -> jax.Array
            loaded_jax = deserialise_filter_spec(
                stream, jax.ShapeDtypeStruct((3, 4), jnp.dtype(dt_name))
            )
            assert isinstance(loaded_jax, jax.Array)
            assert loaded_jax.dtype == jnp.dtype(dt_name)
            np.testing.assert_array_equal(
                np.asarray(loaded_jax).view(np.uint8), expected_jax_u8
            )

            # Load into np.ndarray -> writable np.ndarray
            stream.seek(0)
            loaded_np = deserialise_filter_spec(stream, np.empty((3, 4), dtype=dt))
            assert isinstance(loaded_np, np.ndarray)
            assert loaded_np.flags.writeable
            assert loaded_np.dtype == dt
            np.testing.assert_array_equal(loaded_np.view(np.uint8), raw_bytes)

    def test_concatenated_multi_leaf_stream_scalars_bfloat16_and_fallback(self) -> None:
        a_e4m3 = np.array([1.0, -2.0, 0.5], dtype=jnp.dtype("float8_e4m3fn"))
        a_e5m2 = np.array([1.0, -np.inf, np.nan], dtype=jnp.dtype("float8_e5m2"))
        a_bf16 = np.array([1.5, -3.25], dtype=jnp.dtype("bfloat16"))
        a_f32 = np.array([4.0, 5.0], dtype=np.float32)
        s_nan_e4m3 = np.uint8(0x7F).view(np.dtype(jnp.dtype("float8_e4m3fn")))[()]
        s_neg0_e5m2 = np.uint8(0x80).view(np.dtype(jnp.dtype("float8_e5m2")))[()]
        s_py_int = np.array(42, dtype=np.int64)
        s_bf16 = np.array(2.5, dtype=jnp.dtype("bfloat16"))

        stream = build_npy_stream(
            [a_e4m3, a_e5m2, a_bf16, a_f32, s_nan_e4m3, s_neg0_e5m2, s_py_int, s_bf16]
        )

        r0 = deserialise_filter_spec(
            stream, jax.ShapeDtypeStruct((3,), jnp.float8_e4m3fn)
        )
        r1 = deserialise_filter_spec(
            stream, jax.ShapeDtypeStruct((3,), jnp.float8_e5m2)
        )
        r2 = deserialise_filter_spec(
            stream, np.empty((2,), dtype=jnp.dtype("bfloat16"))
        )
        r3 = deserialise_filter_spec(stream, jax.ShapeDtypeStruct((2,), jnp.float32))
        r4 = deserialise_filter_spec(stream, s_nan_e4m3)
        r5 = deserialise_filter_spec(stream, s_neg0_e5m2)
        r6 = deserialise_filter_spec(stream, 0)
        r7 = deserialise_filter_spec(stream, jnp.bfloat16(0.0))

        np.testing.assert_array_equal(
            np.asarray(r0).view(np.uint8), a_e4m3.view(np.uint8)
        )
        np.testing.assert_array_equal(
            np.asarray(r1).view(np.uint8), a_e5m2.view(np.uint8)
        )
        assert r2.dtype == np.dtype(jnp.bfloat16)
        np.testing.assert_array_equal(r2.astype(np.float32), np.array([1.5, -3.25]))
        np.testing.assert_array_equal(np.asarray(r3), a_f32)
        assert isinstance(r4, np.generic) and np.asarray(r4).view(np.uint8) == 0x7F
        assert isinstance(r5, np.generic) and np.asarray(r5).view(np.uint8) == 0x80
        assert r6 == 42 and type(r6) is int
        assert float(r7) == 2.5

        # Non-array leaves and typed PRNG keys pass through or invoke fallback
        sentinel = object()
        assert deserialise_filter_spec(stream, sentinel) is sentinel
        assert (
            deserialise_filter_spec(stream, "x", fallback=lambda _f, v: f"fb:{v}")
            == "fb:x"
        )
        typed_key = jax.random.key(0)
        assert deserialise_filter_spec(stream, typed_key) is typed_key
        assert deserialise_filter_spec(
            stream, typed_key, fallback=lambda _f, v: ("key_fb", v)
        ) == ("key_fb", typed_key)

    def test_security_and_truncation_guards(self) -> None:
        # 1. > 64 KiB v2 header rejected before reading full header
        huge_hdr = build_raw_npy_bytes(
            descr="<V1",
            shape=(4,),
            raw_payload=b"\x00" * 4,
            version=(2, 0),
            extra_header_padding=70_000,
        )
        with pytest.raises(ValueError, match="exceeds maximum allowed"):
            deserialise_filter_spec(
                io.BytesIO(huge_hdr), jax.ShapeDtypeStruct((4,), jnp.float8_e4m3fn)
            )

        # 2. Truncated payload rejected with ValueError
        trunc = build_raw_npy_bytes(descr="<V1", shape=(8,), raw_payload=b"\x01\x02")
        with pytest.raises(ValueError, match="Truncated"):
            deserialise_filter_spec(
                io.BytesIO(trunc), jax.ShapeDtypeStruct((8,), jnp.float8_e4m3fn)
            )

        # 3. Wrong descr (<V1 vs <f1) rejected
        wrong_descr = build_raw_npy_bytes(
            descr="<V1", shape=(4,), raw_payload=b"\x00" * 4
        )
        with pytest.raises(ValueError, match="Invalid .npy descr"):
            deserialise_filter_spec(
                io.BytesIO(wrong_descr), jax.ShapeDtypeStruct((4,), jnp.float8_e5m2)
            )

        # 4. Pickled object array rejected by allow_pickle=False
        buf = io.BytesIO()
        np.save(buf, np.array([{"a": 1}], dtype=object), allow_pickle=True)
        buf.seek(0)
        with pytest.raises(ValueError, match="pickle"):
            deserialise_filter_spec(buf, jax.ShapeDtypeStruct((1,), jnp.float32))

        # 5. Stream without readinto works via exact read fallback
        class _ReadOnlyStream:
            def __init__(self, data: bytes) -> None:
                self._bio = io.BytesIO(data)

            def read(self, n: int = -1) -> bytes:
                return self._bio.read(n)

        valid_bytes = build_raw_npy_bytes(
            descr="<V1", shape=(4,), raw_payload=bytes([1, 2, 3, 4])
        )
        loaded = deserialise_filter_spec(
            cast(BinaryIO, _ReadOnlyStream(valid_bytes)),
            jax.ShapeDtypeStruct((4,), jnp.int4),
        )
        np.testing.assert_array_equal(
            np.asarray(loaded).view(np.uint8), np.array([1, 2, 3, 4], dtype=np.uint8)
        )

        # 6. Additional error guards: bad version, malformed header, shape mismatch, jnp/np mismatch, Python scalars
        bad_ver = build_raw_npy_bytes(
            descr="<V1", shape=(4,), raw_payload=b"\x00" * 4, version=(4, 0)
        )
        with pytest.raises(ValueError, match="Unsupported .npy format major version"):
            deserialise_filter_spec(
                io.BytesIO(bad_ver), jax.ShapeDtypeStruct((4,), jnp.int4)
            )

        wrong_shape = build_raw_npy_bytes(
            descr="<V1", shape=(2,), raw_payload=b"\x00" * 2
        )
        with pytest.raises(ValueError, match="shape mismatch"):
            deserialise_filter_spec(
                io.BytesIO(wrong_shape), jax.ShapeDtypeStruct((4,), jnp.int4)
            )

        stream_f32 = build_npy_stream([np.ones((2, 2), dtype=np.float32)])
        with pytest.raises(ValueError, match="Loaded array mismatch"):
            deserialise_filter_spec(stream_f32, jax.ShapeDtypeStruct((4,), jnp.float32))

        stream_f32.seek(0)
        with pytest.raises(ValueError, match="Loaded ndarray mismatch"):
            deserialise_filter_spec(stream_f32, np.empty((4,), dtype=np.float32))

        stream_f32.seek(0)
        with pytest.raises(ValueError, match="Expected scalar"):
            deserialise_filter_spec(stream_f32, 0.0)

        stream_scalars = build_npy_stream(
            [np.array(True), np.array(3.25), np.array(1.0 + 2.0j)]
        )
        assert deserialise_filter_spec(stream_scalars, False) is True
        assert deserialise_filter_spec(stream_scalars, 0.0) == pytest.approx(3.25)
        assert deserialise_filter_spec(stream_scalars, 0j) == (1.0 + 2.0j)

        from lignax.packing import unpack_values

        with pytest.raises(ValueError, match="pad_last"):
            unpack_values(jnp.zeros((2,), dtype=jnp.uint8), formats.get("int4"), 5)
        with pytest.raises(ValueError, match="0D array"):
            unpack_values(jnp.uint8(0), formats.get("int4"), 0)
        with pytest.raises(ValueError, match="exceeds unpacked lane count"):
            unpack_values(jnp.zeros((0,), dtype=jnp.uint8), formats.get("int4"), 1)

        # Malformed .npy header & non-bool fortran_order & non-scalar np.generic
        malformed_hdr = b"\x93NUMPY\x01\x00\x05\x00{{bad"
        with pytest.raises(ValueError, match="Malformed .npy header"):
            deserialise_filter_spec(
                io.BytesIO(malformed_hdr), jax.ShapeDtypeStruct((2,), jnp.int4)
            )

        non_dict_hdr = b"\x93NUMPY\x01\x00\x04\x00[1]\n"
        with pytest.raises(ValueError, match="Malformed .npy header dictionary"):
            deserialise_filter_spec(
                io.BytesIO(non_dict_hdr), jax.ShapeDtypeStruct((2,), jnp.int4)
            )

        bad_f_order = build_raw_npy_bytes(
            descr="<V1", shape=(2,), raw_payload=b"\x00\x00"
        ).replace(b"False", b"'no' ")
        with pytest.raises(ValueError, match="fortran_order"):
            deserialise_filter_spec(
                io.BytesIO(bad_f_order), jax.ShapeDtypeStruct((2,), jnp.int4)
            )

        stream_f32.seek(0)
        with pytest.raises(ValueError, match="Expected scalar"):
            deserialise_filter_spec(stream_f32, np.float32(0.0))

        # Empty 0-element 1-byte ml_dtype array
        empty_i4 = build_npy_stream([np.empty((0,), dtype=jnp.dtype("int4"))])
        loaded_empty = deserialise_filter_spec(
            empty_i4, jax.ShapeDtypeStruct((0,), jnp.int4)
        )
        assert loaded_empty.shape == (0,) and loaded_empty.dtype == jnp.int4

        # Real ml_dtypes.bfloat16 scalar preserves NaN payload bits; |V2 into Python float raises ValueError
        bf16_dt = np.dtype(jnp.dtype("bfloat16"))
        bf16_nan_scalar = np.uint16(0x7FC1).view(bf16_dt)[()]
        bf16_stream = build_npy_stream([np.asarray(bf16_nan_scalar)])
        loaded_bf16_nan = deserialise_filter_spec(bf16_stream, bf16_dt.type(0.0))
        assert (
            isinstance(loaded_bf16_nan, np.generic)
            and int(np.asarray(loaded_bf16_nan).view(np.uint16)) == 0x7FC1
        )
        # 0x3931 in |V2 would be ASCII b"19" if raw void bytes were passed to float(raw_bytes)!
        v2_ascii_trap = np.uint16(0x3931).view(bf16_dt)[()]
        trap_stream = build_npy_stream([np.asarray(v2_ascii_trap)])
        with pytest.raises(ValueError, match="Expected scalar"):
            deserialise_filter_spec(trap_stream, 0.0)


class _DummySubByteInt8Format:
    """Custom Format with bits <= 4 backed by int8 (unsupported by host bit-lane view)."""

    name = "custom_i4_in_i8"
    bits = 4
    native_dtype = "int8"
    is_floating = False
    supports_zero_point = True
    qmin = -8.0
    qmax = 7.0
    outer_step_width = 1.0

    def quantize_elements(
        self, x_scaled: jax.Array, rounding: str, key: jax.Array | None
    ) -> jax.Array:
        del rounding, key
        return x_scaled

    def encode(self, q_float32: jax.Array) -> jax.Array:
        return q_float32.astype(jnp.int8)

    def decode(self, codes: jax.Array) -> jax.Array:
        return codes.astype(jnp.float32)

    def to_descriptor(self) -> dict[str, Any]:
        return {"kind": "custom_i4_in_i8"}


class TestHostPackingAndCodeValidation:
    @pytest.mark.parametrize(
        "name,bad_byte", [("int3", 0x40), ("int4_narrow", 0x08), ("int2_narrow", 0x20)]
    )
    def test_packed_validation_checks_row_ends_and_lanes_across_chunks(
        self, name, bad_byte
    ):
        fmt = formats.get(name)
        enc = Encoding(fmt, (ScaleLevel(Channel((-1,))),))
        layout = enc.layout((5, 131075), "float32", packed=True)
        buf = np.zeros(layout.values.shape, np.uint8)

        def validate(a):
            validate_packed_values_host(a, fmt, layout.pad_last, layout=layout)

        validate(buf)
        with pytest.raises(ValueError, match="shape"):
            validate(buf[1:])
        with pytest.raises(ValueError, match="padding"):
            validate_packed_values_host(buf, fmt, 0, layout=layout)
        buf[2, -1] = 0x80
        with pytest.raises(ValueError, match="padding bits"):
            validate(buf)
        buf[2, -1] = 0
        buf.flat[65536] = bad_byte
        with pytest.raises(ValueError, match="out of range"):
            validate(buf)

    @pytest.mark.parametrize(
        ("fmt", "shape", "codes_i32"),
        [
            (formats.get("int2"), (2, 5), [-2, -1, 0, 1, -1, 1, 0, -2, -1, 0]),
            (
                formats.get("int2"),
                (2, 7),
                [-2, -1, 0, 1, 1, -2, -1, 0, 1, -2, -1, 1, 0, -2],
            ),
            (formats.get("ternary"), (2, 5), [-1, 0, 1, 0, -1, 1, -1, 0, 1, 0]),
            (formats.get("uint2"), (2, 6), [0, 1, 2, 3, 1, 2, 3, 0, 2, 1, 3, 0]),
            (
                formats.get("uint2"),
                (2, 8),
                [0, 1, 2, 3, 3, 2, 1, 0, 1, 3, 0, 2, 2, 0, 3, 1],
            ),
            (formats.get("int3"), (2, 5), [-4, -1, 0, 3, -2, 3, 1, -4, 0, 2]),
            (formats.get("int3_narrow"), (1, 3), [-3, 0, 3]),
            (formats.get("uint3"), (1, 5), [0, 1, 4, 7, 3]),
            (formats.get("int4"), (2, 5), [-8, -1, 0, 7, -3, 5, -7, 2, 0, -8]),
            (formats.get("int4_narrow"), (2, 5), [-7, -1, 0, 7, -3, 5, -7, 2, 0, 1]),
            (formats.get("uint4"), (1, 3), [1, 15, 9]),
            (formats.get("nf4"), (2, 5), [0, 7, 15, 8, 1, 14, 3, 0, 12, 9]),
            (
                formats.CodebookFormat("cb3", (-1.0, 0.0, 1.0)),
                (2, 5),
                [0, 1, 2, 0, 2, 1, 2, 0, 1, 0],
            ),
            (
                formats.CodebookFormat("cb5", (-1.0, -0.5, 0.0, 0.5, 1.0)),
                (1, 3),
                [0, 4, 2],
            ),
        ],
    )
    def test_pack_unpack_host_parity_alignment_and_zero_jax_calls(
        self,
        fmt: formats.Format,
        shape: tuple[int, ...],
        codes_i32: list[int],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        native_dt = np.dtype(fmt.native_dtype)
        vals_np = np.array(codes_i32, dtype=native_dt).reshape(shape)
        dev_packed, dev_did, dev_pad = pack_values(jnp.asarray(vals_np), fmt)
        dev_unpacked = unpack_values(dev_packed, fmt, dev_pad)

        # Ensure host codec executes zero JAX array/device calls
        import lignax.packing as packing_mod

        monkeypatch.setattr(packing_mod, "jax", None)
        monkeypatch.setattr(packing_mod, "jnp", None)

        host_packed, host_did, host_pad = pack_values_host(vals_np, fmt)
        assert host_did is dev_did is True
        assert host_pad == dev_pad
        assert isinstance(host_packed, np.ndarray)
        assert host_packed.dtype == np.uint8
        np.testing.assert_array_equal(host_packed, np.asarray(dev_packed))

        host_unpacked = unpack_values_host(host_packed, fmt, host_pad)
        assert isinstance(host_unpacked, np.ndarray)
        assert host_unpacked.dtype == native_dt
        assert host_unpacked.shape == shape
        assert host_unpacked.flags.c_contiguous and host_unpacked.flags.writeable
        assert host_unpacked.ctypes.data % 64 == 0
        np.testing.assert_array_equal(
            host_unpacked.view(np.uint8), np.asarray(dev_unpacked).view(np.uint8)
        )

        # Non-contiguous transposed input produces identical bytes
        vals_t = np.asfortranarray(vals_np)
        p_t, did_t, pad_t = pack_values_host(vals_t, fmt)
        assert did_t is True and pad_t == host_pad
        np.testing.assert_array_equal(p_t, host_packed)

    def test_fp4_host_parity_dirty_upper_bits_empty_noops_and_device_put(
        self,
    ) -> None:
        fmt_fp4 = formats.get("fp4_e2m1fn")
        fp4_dt = np.dtype("float4_e2m1fn")
        vals_fp4 = np.array([0.5, -6.0, -0.0, 0.0, 3.0], dtype=fp4_dt)
        dev_p, _, dev_pad = pack_values(jnp.asarray(vals_fp4), fmt_fp4)
        host_p, did_p, host_pad = pack_values_host(vals_fp4, fmt_fp4)
        assert did_p is True and host_pad == dev_pad == 1
        np.testing.assert_array_equal(host_p, np.asarray(dev_p))

        # Dirty upper nibble in input is masked cleanly by pack_values_host
        dirty_fp4 = (vals_fp4.view(np.uint8) | np.uint8(0xF0)).view(fp4_dt)
        dirty_p, _, dirty_pad = pack_values_host(dirty_fp4, fmt_fp4)
        assert dirty_pad == host_pad
        np.testing.assert_array_equal(dirty_p, host_p)

        unpacked_fp4 = unpack_values_host(host_p, fmt_fp4, host_pad, align_bytes=64)
        assert unpacked_fp4.ctypes.data % 64 == 0
        np.testing.assert_array_equal(
            unpacked_fp4.view(np.uint8), vals_fp4.view(np.uint8)
        )

        # 64-byte aligned outputs for all 5 sub-byte ml_dtypes adopt cleanly via CPU device_put(may_alias=True)
        cpu = jax.devices("cpu")[0]
        for fmt_name in ("int2", "uint2", "int4", "uint4", "fp4_e2m1fn"):
            f = formats.get(fmt_name)
            raw = np.zeros((4, 8), dtype=np.dtype(f.native_dtype))
            p, _, pad = pack_values_host(raw, f)
            u = unpack_values_host(p, f, pad, align_bytes=64)
            assert u.ctypes.data % 64 == 0
            adopted = jax.device_put(u, cpu, may_alias=True)
            assert adopted.dtype == jnp.dtype(f.native_dtype)
            assert adopted.shape == (4, 8)

        # Custom align_bytes (1 and 128) and empty shapes (4, 0) / (0, 5) + length-1 edge
        fmt_i4 = formats.get("int4")
        u_a1 = unpack_values_host(
            np.array([0x71], dtype=np.uint8), fmt_i4, 0, align_bytes=1
        )
        assert u_a1.shape == (2,)
        u_a128 = unpack_values_host(
            np.array([0x71], dtype=np.uint8), fmt_i4, 0, align_bytes=128
        )
        assert u_a128.ctypes.data % 128 == 0

        len1 = np.array([3], dtype=np.dtype("int4"))
        p1, did1, pad1 = pack_values_host(len1, fmt_i4)
        assert did1 is True and pad1 == 1 and p1.tolist() == [0x03]
        assert unpack_values_host(p1, fmt_i4, pad1).tolist() == [3]

        for empty_shape, expected_packed_shape, expected_pad in (
            ((4, 0), (4, 0), 0),
            ((0, 5), (0, 3), 1),
        ):
            empty_arr = np.empty(empty_shape, dtype=np.dtype("int4"))
            ep, edid, epad = pack_values_host(empty_arr, fmt_i4)
            assert (
                edid is True
                and ep.shape == expected_packed_shape
                and epad == expected_pad
            )
            eu = unpack_values_host(ep, fmt_i4, epad, align_bytes=64)
            assert eu.shape == empty_shape and eu.ctypes.data % 64 == 0

        # No-ops: bits >= 5 and 0D scalar
        arr_i8 = np.array([[1, -2, 3]], dtype=np.int8)
        out_i8, did_i8, pad_i8 = pack_values_host(arr_i8, formats.get("int8"))
        assert out_i8 is arr_i8 and did_i8 is False and pad_i8 == 0

        arr_0d = np.array(-3, dtype=np.dtype("int4"))
        out_0d, did_0d, pad_0d = pack_values_host(arr_0d, fmt_i4)
        assert out_0d is arr_0d and did_0d is False and pad_0d == 0

    def test_host_packing_and_validate_codes_fail_closed_guards(self) -> None:
        fmt_i4 = formats.get("int4")
        fmt_i4_n = formats.get("int4_narrow")
        fmt_i2_n = formats.get("int2_narrow")
        fmt_i3 = formats.get("int3")
        fmt_u3 = formats.get("uint3")

        # TypeError on non-np.ndarray inputs (e.g. jax.Array)
        j_arr = jnp.zeros((4,), dtype=jnp.int4)
        j_u8 = jnp.zeros((2,), dtype=jnp.uint8)
        with pytest.raises(TypeError, match="numpy.ndarray"):
            pack_values_host(cast(Any, j_arr), fmt_i4)
        with pytest.raises(TypeError, match="numpy.ndarray"):
            unpack_values_host(cast(Any, j_u8), fmt_i4, 0)
        with pytest.raises(TypeError, match="numpy.ndarray"):
            validate_codes_host(cast(Any, j_arr), fmt_i4)

        # Wrong dtype rejected unconditionally (including bits >= 5 and 0D no-ops)
        with pytest.raises(ValueError, match="expected values.dtype"):
            pack_values_host(np.zeros((4,), dtype=np.float32), formats.get("int8"))
        with pytest.raises(ValueError, match="expected values.dtype"):
            pack_values_host(np.array(1.0, dtype=np.float32), fmt_i4)
        with pytest.raises(ValueError, match="expected codes.dtype"):
            validate_codes_host(np.zeros((4,), dtype=np.int8), fmt_i4)

        # Unsupported custom sub-byte format backed by int8
        dummy_fmt = _DummySubByteInt8Format()
        with pytest.raises(ValueError, match="does not support sub-byte"):
            pack_values_host(np.zeros((4,), dtype=np.int8), dummy_fmt)
        with pytest.raises(ValueError, match="does not support sub-byte"):
            unpack_values_host(np.zeros((2,), dtype=np.uint8), dummy_fmt, 0)
        # validate_codes_host still accepts custom Format with matching dtype
        validate_codes_host(np.zeros((4,), dtype=np.int8), dummy_fmt)

        # unpack_values_host structural & alignment guards
        with pytest.raises(ValueError, match="bits=8 >= 5"):
            unpack_values_host(np.zeros((4,), dtype=np.uint8), formats.get("int8"), 0)
        with pytest.raises(ValueError, match="uint8 packed_values"):
            unpack_values_host(np.zeros((4,), dtype=np.int8), fmt_i4, 0)
        with pytest.raises(ValueError, match="0 <= pad_last < 2"):
            unpack_values_host(np.zeros((2,), dtype=np.uint8), fmt_i4, 2)
        with pytest.raises(ValueError, match="0D array"):
            unpack_values_host(np.array(0, dtype=np.uint8), fmt_i4, 0)
        with pytest.raises(ValueError, match="exceeds unpacked lane count"):
            unpack_values_host(np.zeros((4, 0), dtype=np.uint8), fmt_i4, 1)
        for bad_align in (0, -64, 3, 48, True):
            with pytest.raises(ValueError, match="power-of-two"):
                unpack_values_host(
                    np.zeros((2,), dtype=np.uint8),
                    fmt_i4,
                    0,
                    align_bytes=cast(Any, bad_align),
                )

        # Non-zero trailing padding bits rejected (both 4-bit and 2-bit)
        with pytest.raises(ValueError, match="Non-zero trailing padding bits"):
            unpack_values_host(np.array([0x10], dtype=np.uint8), fmt_i4, pad_last=1)
        with pytest.raises(ValueError, match="Non-zero trailing padding bits"):
            unpack_values_host(
                np.array([0x04], dtype=np.uint8), formats.get("int2"), pad_last=3
            )
        with pytest.raises(ValueError, match="Non-zero trailing padding bits"):
            unpack_values_host(
                np.array([0x40], dtype=np.uint8), formats.get("int2"), pad_last=1
            )

        # unpack_values_host fails closed on out-of-range narrow/odd IntFormat & CodebookFormat codes
        with pytest.raises(ValueError, match="Code values out of range"):
            unpack_values_host(
                np.array([0x08], dtype=np.uint8), fmt_i4_n, pad_last=0
            )  # lane 0 == -8
        with pytest.raises(ValueError, match="Code values out of range"):
            unpack_values_host(
                np.array([0x02], dtype=np.uint8), fmt_i2_n, pad_last=0
            )  # lane 0 == -2
        with pytest.raises(ValueError, match="Code values out of range"):
            unpack_values_host(
                np.array([0x04], dtype=np.uint8), fmt_i3, pad_last=0
            )  # lane 0 == +4
        with pytest.raises(ValueError, match="Code values out of range"):
            unpack_values_host(
                np.array([0x0B], dtype=np.uint8), fmt_i3, pad_last=0
            )  # lane 0 == -5
        with pytest.raises(ValueError, match="Code values out of range"):
            unpack_values_host(
                np.array([0x08], dtype=np.uint8), fmt_u3, pad_last=0
            )  # lane 0 == 8
        cb3 = formats.CodebookFormat("cb3", (-1.0, 0.0, 1.0))
        with pytest.raises(ValueError, match="Codebook indices out of range"):
            unpack_values_host(
                np.array([0x03], dtype=np.uint8), cb3, pad_last=0
            )  # index 3 >= 3

        # Standalone validate_codes_host: O(1) full-range / float / 256-codebook + empty arrays
        for full_name in (
            "int2",
            "uint2",
            "int4",
            "uint4",
            "int8",
            "uint8",
            "int16",
            "uint16",
            "fp8_e4m3fn",
            "fp8_e5m2",
            "fp4_e2m1fn",
        ):
            f_full = formats.get(full_name)
            validate_codes_host(
                np.zeros((4,), dtype=np.dtype(f_full.native_dtype)), f_full
            )
        cb256 = formats.CodebookFormat(
            "cb256", tuple(np.linspace(-1.0, 1.0, 256).tolist())
        )
        validate_codes_host(np.arange(256, dtype=np.uint8), cb256)
        validate_codes_host(np.empty((0,), dtype=np.dtype("int4")), fmt_i4_n)

        # Dirty upper bits caught on narrow sub-byte IntFormat (0x88 -> -8, 0xF0 -> dirty 0) and uint4 CodebookFormat
        for dirty_byte in (0x88, 0xF0):
            dirty_i4 = np.array([dirty_byte], dtype=np.uint8).view(np.dtype("int4"))
            with pytest.raises(ValueError, match="Code values out of range"):
                validate_codes_host(dirty_i4, fmt_i4_n)
        dirty_nf4 = np.array([0x10], dtype=np.uint8).view(np.dtype("uint4"))
        with pytest.raises(ValueError, match="Codebook indices out of range"):
            validate_codes_host(dirty_nf4, formats.get("nf4"))

        # 8-bit and 16-bit narrow/odd IntFormat & 17..255-level uint8 CodebookFormat bounds
        validate_codes_host(np.array([-16, 0, 15], dtype=np.int8), formats.get("int5"))
        with pytest.raises(ValueError, match="Code values out of range"):
            validate_codes_host(np.array([16], dtype=np.int8), formats.get("int5"))
        with pytest.raises(ValueError, match="Code values out of range"):
            validate_codes_host(np.array([-17], dtype=np.int8), formats.get("int5"))
        validate_codes_host(np.array([0, 31], dtype=np.uint8), formats.get("uint5"))
        with pytest.raises(ValueError, match="Code values out of range"):
            validate_codes_host(np.array([32], dtype=np.uint8), formats.get("uint5"))
        validate_codes_host(
            np.array([-127, 0, 127], dtype=np.int8), formats.get("int8_narrow")
        )
        with pytest.raises(ValueError, match="Code values out of range"):
            validate_codes_host(
                np.array([-128], dtype=np.int8), formats.get("int8_narrow")
            )
        validate_codes_host(
            np.array([-32767, 0, 32767], dtype=np.int16), formats.get("int16_narrow")
        )
        with pytest.raises(ValueError, match="Code values out of range"):
            validate_codes_host(
                np.array([-32768], dtype=np.int16), formats.get("int16_narrow")
            )

        cb20 = formats.CodebookFormat(
            "cb20", tuple(np.linspace(-1.0, 1.0, 20).tolist())
        )
        validate_codes_host(np.arange(20, dtype=np.uint8), cb20)
        with pytest.raises(ValueError, match="Codebook indices out of range"):
            validate_codes_host(np.array([0, 20], dtype=np.uint8), cb20)

    def test_host_codec_peak_memory_bounds_and_nd_validate_edges(self) -> None:
        # 0D, read-only, and non-contiguous strided arrays in signed narrow sub-byte validate_codes_host
        fmt_i4_n = formats.get("int4_narrow")
        validate_codes_host(np.array(-7, dtype=np.dtype("int4")), fmt_i4_n)
        with pytest.raises(ValueError, match="Code values out of range"):
            validate_codes_host(np.array(-8, dtype=np.dtype("int4")), fmt_i4_n)
        base = np.full((64, 64), 3, dtype=np.dtype("int4"))
        ro_view = base[:, ::2]
        ro_view.flags.writeable = False
        validate_codes_host(ro_view, fmt_i4_n)
        base[-1, 62] = np.dtype("int4").type(-8)
        with pytest.raises(ValueError, match="Code values out of range"):
            validate_codes_host(base[:, ::2], fmt_i4_n)

        # Peak host allocation bounds on ~1 MiB tensors (odd & even trailing lengths)
        # Constant overhead budget covers chunked validation buffers (<= 256 KiB) + alignment slack.
        const_overhead = 320 * 1024

        def _measure_peak(fn: Any) -> tuple[Any, int]:
            tracemalloc.start()
            try:
                tracemalloc.reset_peak()
                res = fn()
                _, peak = tracemalloc.get_traced_memory()
                return res, peak
            finally:
                tracemalloc.stop()

        for fmt_name, shape in (
            ("int4_narrow", (1024, 1025)),
            ("int2_narrow", (1024, 1025)),
            ("nf4", (1024, 1024)),
        ):
            fmt = formats.get(fmt_name)
            vals = np.zeros(shape, dtype=np.dtype(fmt.native_dtype))
            (packed, did_pack, pad_last), pack_peak = _measure_peak(
                lambda v=vals, f=fmt: pack_values_host(v, f)
            )
            assert did_pack is True
            assert pack_peak <= vals.nbytes + const_overhead
            _, checked_peak = _measure_peak(
                lambda p=packed, f=fmt, pl=pad_last: validate_packed_values_host(
                    p, f, pl
                )
            )
            assert checked_peak <= const_overhead

            unpacked, unpack_peak = _measure_peak(
                lambda p=packed, f=fmt, pl=pad_last: unpack_values_host(p, f, pl)
            )
            assert unpacked.shape == shape
            assert unpacked.ctypes.data % 64 == 0
            assert unpack_peak <= unpacked.nbytes + const_overhead

            _, val_peak = _measure_peak(
                lambda u=unpacked, f=fmt: validate_codes_host(u, f)
            )
            assert val_peak <= const_overhead

        vals_i8_n = np.zeros((1024, 1024), dtype=np.int8)
        _, val_i8_peak = _measure_peak(
            lambda: validate_codes_host(vals_i8_n, formats.get("int8_narrow"))
        )
        assert val_i8_peak <= const_overhead

    def test_qarray_op_error_hint_mentions_compute(self) -> None:
        qa = quantize(jnp.ones((4, 8), dtype=jnp.float32), presets.w8_per_channel)
        with pytest.raises(TypeError) as exc_info:
            _ = qa + 1.0
        msg = str(exc_info.value)
        assert "lignax.compute.linear" in msg
        assert "lignax.compute.dot_general" in msg
