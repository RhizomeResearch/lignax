"""CUDA hardware qualification tests for lignax.compute (Ada sm_89, Hopper sm_90, Blackwell sm_100+)."""

from __future__ import annotations

import re
from typing import Any

import jax
import jax.export
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from tests.conftest import assert_int4_scan_gradient

from lignax import compute, formats
from lignax.compute import (
    HIGH_PRECISION,
    Policy,
    ShardAxes,
    capabilities,
    linear,
    presets,
)
from lignax.errors import ComputeCompatibilityError
from lignax.qarray import QArray, quantize
from lignax.spec import Channel, Encoding, QSpec, ScaleLevel, absmax, minmax

_CUDA_DEVICES = [d for d in jax.devices() if d.platform == "gpu"]
pytestmark = pytest.mark.skipif(
    not _CUDA_DEVICES, reason="CUDA GPU required for hardware qualification tests"
)


def _gpu_caps() -> compute.Capabilities:
    return capabilities(_CUDA_DEVICES[0])


def _rel_norm_err(actual: jax.Array, expected: jax.Array) -> float:
    a = np.asarray(actual, dtype=np.float64)
    b = np.asarray(expected, dtype=np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


class TestComputeGpuHardwareQualification:
    def test_vmapped_gradients_are_independent_across_examples(self) -> None:
        rng = np.random.default_rng(44)
        x = jnp.asarray(rng.normal(size=(3, 197, 64)), dtype=jnp.bfloat16)
        w = jnp.asarray(rng.normal(size=(48, 64)), dtype=jnp.bfloat16)

        def loss(a, b):
            y = linear(a, b, policy=presets.fp8_rowwise, backend="emulated")
            return jnp.square(y.astype(jnp.float32)).sum()

        # Keep GEMM geometry fixed so a different reduction order cannot
        # obscure interference from the other examples.
        grad = jax.jit(jax.vmap(jax.grad(loss, argnums=(0, 1)), in_axes=(0, None)))
        for actual, changed in zip(
            grad(x, w), grad(x.at[1:].multiply(1000), w), strict=True
        ):
            np.testing.assert_array_equal(actual[0], changed[0])

    @pytest.mark.parametrize("rowwise", [False, True])
    def test_fp8_accumulation_matches_decoded_product(self, rowwise: bool) -> None:
        if not _gpu_caps().native_fp8:
            pytest.skip("Device lacks native FP8 support")
        rng = np.random.default_rng(11)
        x = jnp.asarray(rng.normal(size=(32, 64)), dtype=jnp.bfloat16)
        w = jnp.asarray(rng.normal(size=(48, 64)), dtype=jnp.bfloat16)
        policy = presets.fp8_rowwise if rowwise else presets.fp8_tensorwise

        def decoded(a):
            values = np.asarray(a, np.float32)
            scale = (
                np.max(np.abs(values), axis=-1 if rowwise else None, keepdims=True)
                / 448
            )
            # Transformer Engine uses a multiplicative FP32 cast factor.
            factor = np.reciprocal(scale)
            codes = (values * factor).astype(ml_dtypes.float8_e4m3fn)
            return codes.astype(np.float64) * scale

        product = jax.jit(
            lambda a, b: linear(
                a,
                b,
                policy=policy,
                backend="native",
                require_hardware=True,
                preferred_element_type=jnp.float32,
            )
        )(x, w)
        assert _rel_norm_err(product, decoded(x) @ decoded(w).T) <= 2e-4

    @pytest.mark.parametrize(
        "policy",
        [
            "fp8_tensorwise",
            "fp8_rowwise",
            "mxfp8",
            "mxfp8_hybrid",
            "nvfp4",
            "nvfp4_quartet_ii",
        ],
    )
    def test_coalesced_forward_and_each_pullback_match_emulation(
        self, policy: str
    ) -> None:
        rng = np.random.default_rng(31)
        x = jnp.asarray(rng.normal(size=(4, 32, 64)), dtype=jnp.bfloat16)
        w = jnp.asarray(rng.normal(size=(48, 64)), dtype=jnp.bfloat16)
        key = jax.random.key(31)

        def batched(a, b, backend):
            return jax.vmap(
                lambda xi: linear(
                    xi, b, policy=getattr(presets, policy), backend=backend, key=key
                )
            )(a)

        # A one-ULP difference in a forward reduction can change stochastic
        # rounding decisions. Feed both pullbacks the same loss derivative.
        ref = batched(x, w, "emulated")
        dy = (ref.astype(jnp.float32) * (2 / ref.size)).astype(ref.dtype)

        def evaluate(backend):
            @jax.jit
            def product(a, b, gradient):
                y, pullback = jax.vjp(lambda u, v: batched(u, v, backend), a, b)
                return y, *pullback(gradient)

            return product(x, w, dy)

        for actual, expected in zip(
            evaluate("native"), evaluate("emulated"), strict=True
        ):
            assert _rel_norm_err(actual, expected) <= 2e-3

    def test_fp8_native_hlo_lowering_one_row_guard_and_vmap_single_gemm(self) -> None:
        caps = _gpu_caps()
        if not caps.native_fp8:
            pytest.skip(f"Device {caps.device_kind} lacks native FP8 support")

        rng = np.random.default_rng(0)
        x = jnp.asarray(rng.normal(size=(1576, 768)), dtype=jnp.bfloat16)
        w = jnp.asarray(rng.normal(size=(3072, 768)), dtype=jnp.bfloat16)

        for pol in (presets.fp8_tensorwise, presets.fp8_rowwise):
            fn = jax.jit(
                lambda a, b, p=pol: linear(
                    a, b, policy=p, backend="native", require_hardware=True
                )
            )
            compiled = fn.lower(x, w).compile(
                compiler_options={"xla_gpu_enable_triton_gemm": False}
            )
            hlo = compiled.as_text() or ""
            assert "__cublas$lt$matmul$f8" in hlo
            y_nat = compiled(x, w)
            y_emu = linear(x, w, policy=pol, backend="emulated")
            assert _rel_norm_err(y_nat, y_emu) <= 2e-3

        # M = 1 and N = 1 one-row FP8 products match emulated (protected by barrier)
        for m_dim, n_dim in ((1, 3072), (1576, 1)):
            xm = jnp.asarray(rng.normal(size=(m_dim, 768)), dtype=jnp.bfloat16)
            wn = jnp.asarray(rng.normal(size=(n_dim, 768)), dtype=jnp.bfloat16)
            y_nat = jax.jit(
                lambda a, b: linear(a, b, policy=presets.fp8_rowwise, backend="native")
            )(xm, wn)
            y_emu = linear(xm, wn, policy=presets.fp8_rowwise, backend="emulated")
            assert _rel_norm_err(y_nat, y_emu) <= 2e-3

        # vmap over single tokens coalesces into ONE native FP8 GEMM
        x_toks = jnp.asarray(rng.normal(size=(1576, 768)), dtype=jnp.bfloat16)
        compiled_vm = (
            jax.jit(
                jax.vmap(
                    lambda xi: linear(
                        xi, w, policy=presets.fp8_rowwise, backend="native"
                    )
                )
            )
            .lower(x_toks)
            .compile(compiler_options={"xla_gpu_enable_triton_gemm": False})
        )
        hlo_vm = compiled_vm.as_text() or ""
        assert hlo_vm.count("__cublas$lt$matmul$f8") == 1

    def test_pre_blackwell_rejects_scaled_matmul_require_hardware(self) -> None:
        caps = _gpu_caps()
        if caps.native_scaled_matmul_nvfp4:
            pytest.skip("Test specifically checks fail-closed pre-Blackwell GPUs")

        x = jnp.ones((32, 64), dtype=jnp.bfloat16)
        w = jnp.ones((64, 64), dtype=jnp.bfloat16)
        for pol in (presets.mxfp8, presets.nvfp4):
            with pytest.raises(ComputeCompatibilityError):
                linear(x, w, policy=pol, backend="native", require_hardware=True)

    def test_multilayer_nvfp4_sr_temp_hbm_bounded(self) -> None:
        rng = np.random.default_rng(7)
        key = jax.random.key(7)

        def _measure_hbm(num_layers: int, *, share_x: bool) -> int:
            ws = tuple(
                jnp.asarray(rng.normal(size=(3072, 768)) * 0.05, dtype=jnp.bfloat16)
                for _ in range(num_layers)
            )
            if share_x:
                # Shared x (argnums=1, scalar reduction before squaring): isolates wgrad SR + RHT(16) HBM.
                x_in: Any = jnp.asarray(
                    rng.normal(size=(1576, 768)), dtype=jnp.bfloat16
                )

                def _loss(
                    x_arg: jax.Array, weights: tuple[jax.Array, ...]
                ) -> jax.Array:
                    total = jnp.float32(0.0)
                    for idx, wi in enumerate(weights):
                        yi = linear(
                            x_arg,
                            wi,
                            policy=presets.nvfp4,
                            backend="native",
                            key=jax.random.fold_in(key, idx),
                        )
                        total = total + jnp.mean(yi.astype(jnp.float32)) ** 2
                    return total

                argnums: int | tuple[int, int] = 1
            else:
                # Separate x_i (argnums=(0, 1)): isolates full fprop + dgrad SR + wgrad SR + RHT(16).
                x_in = tuple(
                    jnp.asarray(rng.normal(size=(1576, 768)) * 0.05, dtype=jnp.bfloat16)
                    for _ in range(num_layers)
                )

                def _loss(
                    x_list: tuple[jax.Array, ...], weights: tuple[jax.Array, ...]
                ) -> jax.Array:
                    total = jnp.float32(0.0)
                    for idx, (xi, wi) in enumerate(zip(x_list, weights, strict=True)):
                        yi = linear(
                            xi,
                            wi,
                            policy=presets.nvfp4,
                            backend="native",
                            key=jax.random.fold_in(key, idx),
                        )
                        total = total + jnp.mean(yi.astype(jnp.float32)) ** 2
                    return total

                argnums = (0, 1)

            compiled = (
                jax.jit(jax.value_and_grad(_loss, argnums=argnums))
                .lower(x_in, ws)
                .compile()
            )
            stats = compiled.memory_analysis()
            assert stats is not None
            return int(stats.temp_size_in_bytes)

        for label, share_x in (("shared x, wgrad", True), ("full dgrad+wgrad", False)):
            temp_1 = _measure_hbm(1, share_x=share_x)
            temp_16 = _measure_hbm(16, share_x=share_x)
            assert temp_16 <= 2.0 * temp_1, (
                f"O(L) HBM growth detected ({label}): L=1 {temp_1}, L=16 {temp_16}"
            )

    def test_cuda_subbyte_scan_and_emulated_reduction_parity(self) -> None:
        rng = np.random.default_rng(13)
        pol_emu = Policy(
            HIGH_PRECISION, HIGH_PRECISION, HIGH_PRECISION, qarray_bwd="dequantize_hp"
        )
        # Stacked byte-aligned odd-K (3, 14, 13) and inside-scan odd (3, 13, 13) int4/uint4
        # QArrays (169 nibbles & 13 zero-points) compile cleanly via whole-byte residual widening.
        for fmt_name, sym in (("int4", True), ("uint4", False)):
            sp = QSpec(
                Encoding(
                    formats.get(fmt_name),
                    (ScaleLevel(Channel((-1,)), "float32", sym),),
                ),
                absmax if sym else minmax,
            )
            ws_stacked = jnp.asarray(rng.normal(size=(3, 14, 13)), dtype=jnp.bfloat16)
            qs_stacked = jax.vmap(lambda wi, cur_sp=sp: quantize(wi, cur_sp))(
                ws_stacked
            )
            x0 = jnp.asarray(rng.normal(size=(5, 13)), dtype=jnp.bfloat16)

            def _scan_stacked(a: jax.Array, cur_qs: QArray = qs_stacked) -> jax.Array:
                def _step(carry: jax.Array, ql: QArray) -> tuple[jax.Array, None]:
                    y = linear(carry, ql, policy=pol_emu, backend="emulated")
                    return y[:, :13], None

                xf, _ = jax.lax.scan(_step, a, cur_qs)
                return jnp.sum(xf.astype(jnp.float32) ** 2)

            gx_stacked = jax.jit(jax.grad(_scan_stacked))(x0)
            assert_int4_scan_gradient(gx_stacked, x0, ws_stacked, signed=sym)

            ws_odd = jnp.asarray(rng.normal(size=(3, 13, 13)), dtype=jnp.bfloat16)

            def _scan_odd_residual(
                a: jax.Array, cur_ws: jax.Array = ws_odd, cur_sp: QSpec = sp
            ) -> jax.Array:
                def _step(carry: jax.Array, wi: jax.Array) -> tuple[jax.Array, None]:
                    ql = quantize(wi, cur_sp)
                    return linear(carry, ql, policy=pol_emu, backend="emulated"), None

                xf, _ = jax.lax.scan(_step, a, cur_ws)
                return jnp.sum(xf.astype(jnp.float32) ** 2)

            gx_odd = jax.jit(jax.grad(_scan_odd_residual))(x0)
            assert_int4_scan_gradient(gx_odd, x0, ws_odd, signed=sym)

        # Emulated int2 (jax>=0.12.1; jaxlib<0.12.1 mispacks int2 fused with a reduction),
        # int4, and fp4_e2m1fn codes match CPU when program also returns a reduction.
        cpu_dev = jax.devices("cpu")[0]
        x_np = rng.normal(size=(16, 32)).astype(np.float32)
        jax_ver = tuple(int(p) for p in jax.__version__.split(".")[:3] if p.isdigit())
        emulated_fmts = (
            ("int2", "int4", "fp4_e2m1fn")
            if jax_ver >= (0, 12, 1)
            else ("int4", "fp4_e2m1fn")
        )
        for fmt_name in emulated_fmts:
            sp = QSpec(
                Encoding(
                    formats.get(fmt_name),
                    (ScaleLevel(Channel((-1,)), "float32", True),),
                ),
                absmax,
            )

            def _enc_and_sum(
                v: jax.Array, cur_sp: QSpec = sp
            ) -> tuple[jax.Array, jax.Array]:
                qa = quantize(v, cur_sp)
                return qa.values, jnp.sum(v)

            c_gpu, _ = jax.jit(_enc_and_sum)(jnp.asarray(x_np))
            with jax.default_device(cpu_dev):
                c_cpu, _ = jax.jit(_enc_and_sum)(jnp.asarray(x_np))
            np.testing.assert_array_equal(np.asarray(c_gpu), np.asarray(c_cpu))

    def test_blackwell_scaled_matmul_and_vmap_coalescing_gate(self) -> None:
        caps = _gpu_caps()
        if not (caps.native_scaled_matmul_mxfp8 and caps.native_scaled_matmul_nvfp4):
            pytest.skip(
                f"Device {caps.device_kind} lacks Blackwell scaled_matmul support"
            )

        rng = np.random.default_rng(21)
        x = jnp.asarray(rng.normal(size=(128, 128)), dtype=jnp.bfloat16)
        w = jnp.asarray(rng.normal(size=(128, 128)), dtype=jnp.bfloat16)

        blackwell_presets = [
            presets.mxfp8,
            presets.nvfp4,
            presets.nvfp4_four_over_six,
            presets.nvfp4_quartet_ii,
        ]
        if caps.native_scaled_matmul_mxfp4:
            blackwell_presets.append(presets.mxfp4)

        for pol in blackwell_presets:
            fn = jax.jit(
                lambda a, b, p=pol: linear(
                    a, b, policy=p, backend="native", require_hardware=True
                )
            )
            compiled = fn.lower(x, w).compile()
            hlo = compiled.as_text() or ""
            assert "__cudnn$blockScaledDot" in hlo
            y_nat = compiled(x, w)
            y_emu = linear(x, w, policy=pol, backend="emulated")
            assert _rel_norm_err(y_nat, y_emu) <= 1e-3

        # Pre-release _prim.py vmap coalescing HBM parity gate on ViT-B shape (B=8, T=197, 768->3072)
        xb = jnp.asarray(rng.normal(size=(8, 197, 768)), dtype=jnp.bfloat16)
        w_vit = jnp.asarray(rng.normal(size=(3072, 768)), dtype=jnp.bfloat16)

        def _vmap_ckpt_loss(x_in: jax.Array, wp: jax.Array) -> jax.Array:
            y = jax.vmap(
                jax.checkpoint(
                    lambda xi: linear(
                        xi,
                        wp,
                        policy=presets.mxfp8,
                        backend="native",
                        require_hardware=True,
                    )
                )
            )(x_in)
            return jnp.mean(y.astype(jnp.float32) ** 2)

        def _flat_loss(x_in: jax.Array, wp: jax.Array) -> jax.Array:
            y = linear(
                x_in.reshape(-1, 768),
                wp,
                policy=presets.mxfp8,
                backend="native",
                require_hardware=True,
            )
            return jnp.mean(y.astype(jnp.float32) ** 2)

        c_vm = (
            jax.jit(jax.value_and_grad(_vmap_ckpt_loss, argnums=(0, 1)))
            .lower(xb, w_vit)
            .compile()
        )
        c_fl = (
            jax.jit(jax.value_and_grad(_flat_loss, argnums=(0, 1)))
            .lower(xb, w_vit)
            .compile()
        )
        hlo_vm = c_vm.as_text() or ""
        assert (
            len(re.findall(r'custom_call_target="__cudnn\$blockScaledDot"', hlo_vm))
            == 3
        )
        vm_stats = c_vm.memory_analysis()
        fl_stats = c_fl.memory_analysis()
        assert vm_stats is not None and fl_stats is not None
        # Zero (B, N, K) FP32 wgrad buffer (~72 MiB overhead avoided)
        assert vm_stats.temp_size_in_bytes <= fl_stats.temp_size_in_bytes * 1.5

        # Symbolic "B" export on CUDA
        sym_b = jax.export.symbolic_shape("B")[0]
        exp = jax.export.export(
            jax.jit(
                lambda x_in, wp: jax.vmap(
                    lambda xi: linear(xi, wp, policy=presets.nvfp4, backend="native")
                )(x_in)
            ),
            platforms=("cuda",),
            disabled_checks=[
                jax.export.DisabledSafetyCheck.custom_call("__op$block_scaled_dot")
            ],
        )(
            jax.ShapeDtypeStruct((sym_b, 16, 64), jnp.bfloat16),
            jax.ShapeDtypeStruct((64, 64), jnp.bfloat16),
        )
        assert exp.out_avals[0].shape == (sym_b, 16, 64)

        # Resolve Open Question 1: AxisType.Explicit scaled_matmul on Blackwell CUDA
        if len(_CUDA_DEVICES) >= 2:
            mesh_exp = Mesh(
                np.array(_CUDA_DEVICES[:2]),
                ("dp",),
                axis_types=(AxisType.Explicit,),
            )
            with jax.set_mesh(mesh_exp):
                x_e = jax.device_put(x, NamedSharding(mesh_exp, P("dp", None)))
                w_e = jax.device_put(w, NamedSharding(mesh_exp, P(None, None)))
                y_e = jax.jit(
                    lambda a, b: linear(a, b, policy=presets.mxfp8, backend="native")
                )(x_e, w_e)
                assert y_e.sharding == NamedSharding(mesh_exp, P("dp", None))

    def test_multi_gpu_nvlink_gspmd_and_shard_map_parity(self) -> None:
        if len(_CUDA_DEVICES) < 4:
            pytest.skip("Requires >= 4 CUDA GPUs for multi-GPU NVLink parity")

        rng = np.random.default_rng(99)
        x_host = jnp.asarray(rng.normal(size=(64, 128)), dtype=jnp.bfloat16)
        w_host = jnp.asarray(rng.normal(size=(128, 128)), dtype=jnp.bfloat16)
        mesh_auto = Mesh(np.array(_CUDA_DEVICES[:4]).reshape(2, 2), ("dp", "tp"))
        mesh_exp = Mesh(
            np.array(_CUDA_DEVICES[:4]).reshape(2, 2),
            ("dp", "tp"),
            axis_types=(AxisType.Explicit, AxisType.Explicit),
        )

        y_ref = linear(x_host, w_host, policy=presets.fp8_rowwise, backend="native")
        with jax.set_mesh(mesh_auto):
            x_sh = jax.device_put(x_host, NamedSharding(mesh_auto, P("dp", None)))
            w_sh = jax.device_put(w_host, NamedSharding(mesh_auto, P("tp", None)))
            y_auto = jax.jit(
                lambda a, b: linear(a, b, policy=presets.fp8_rowwise, backend="native")
            )(x_sh, w_sh)
            assert _rel_norm_err(y_auto, y_ref) <= 2e-3

            sa_col = ShardAxes.column_parallel(tp=("tp",), dp=("dp",))
            y_sm = jax.shard_map(
                lambda xl, wl: linear(
                    xl,
                    wl,
                    policy=presets.fp8_rowwise,
                    backend="native",
                    shard_axes=sa_col,
                ),
                mesh=mesh_auto,
                in_specs=(P("dp", None), P("tp", None)),
                out_specs=P("dp", "tp"),
            )(x_sh, w_sh)
            assert _rel_norm_err(y_sm, y_ref) <= 2e-3

        with jax.set_mesh(mesh_exp):
            x_e = jax.device_put(x_host, NamedSharding(mesh_exp, P("dp", None)))
            w_e = jax.device_put(w_host, NamedSharding(mesh_exp, P("tp", None)))
            y_exp = jax.jit(
                lambda a, b: linear(a, b, policy=presets.fp8_rowwise, backend="native")
            )(x_e, w_e)
            assert y_exp.sharding == NamedSharding(mesh_exp, P("dp", "tp"))
            assert _rel_norm_err(y_exp, y_ref) <= 2e-3
