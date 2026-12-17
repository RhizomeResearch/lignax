"""Measure packed table residency and cold/warm retrieval with increasing V.

Run one case per fresh process to isolate allocator peaks, for example
python benchmarks/lookup.py --vocabulary 262144 --case packed.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import jax
import jax.numpy as jnp
import numpy as np

import lignax


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["packed", "unpacked", "bf16"], required=True)
    parser.add_argument("--vocabulary", type=int, default=262144)
    args = parser.parse_args()
    vocab, width = args.vocabulary, 512
    device = jax.devices()[0]
    rng = np.random.default_rng(42)
    tokens = rng.integers(0, vocab, size=256, dtype=np.int32)
    ids = jax.device_put(tokens).block_until_ready()

    def used():
        return (device.memory_stats() or {}).get("bytes_in_use")

    codes = rng.integers(-7, 8, (vocab, width), dtype=np.int8)
    scales = np.full((vocab, 1), 0.125, dtype=np.float32)
    expected = codes[tokens].astype(np.float32) * scales[tokens]
    before = used()
    if args.case == "bf16":
        table = jax.device_put((codes.astype(np.float32) * scales).astype(jnp.bfloat16))
        lookup = lambda table, i: table[i]
    else:
        enc = lignax.presets.w4_per_channel.encoding
        native = codes.astype(enc.format.native_dtype)
        v, packed, pad = native, False, 0
        if args.case == "packed":
            v, packed, pad = lignax.pack_values_host(native, enc.format)
            lignax.validate_packed_values_host(
                v,
                enc.format,
                pad,
                layout=enc.layout(codes.shape, "bfloat16", packed=True),
            )
        table = lignax.QArray.from_parts(
            jax.device_put(v),
            jax.device_put(scales),
            enc,
            compute_dtype="bfloat16",
            packed=packed,
            pad_last=pad,
        )
        lookup = lignax.gather
    jax.block_until_ready(table)
    current = used()
    start = time.perf_counter()
    compiled = jax.jit(lookup).lower(table, ids).compile()
    compile_ms = (time.perf_counter() - start) * 1e3
    stats = compiled.memory_analysis()
    start = time.perf_counter()
    y = compiled(table, ids).block_until_ready()
    first_us = (time.perf_counter() - start) * 1e6
    np.testing.assert_array_equal(y, expected)
    samples = []
    for _ in range(55):
        start = time.perf_counter()
        compiled(table, ids).block_until_ready()
        samples.append((time.perf_counter() - start) * 1e6)
    print(
        json.dumps(
            {
                "jax": jax.__version__,
                "device": device.device_kind,
                "case": args.case,
                "vocab": vocab,
                "payload_bytes": table.nbytes,
                "allocator_delta": None if before is None else current - before,
                "temporary_bytes": stats.temp_size_in_bytes,
                "argument_bytes": stats.argument_size_in_bytes,
                "compile_ms": compile_ms,
                "first_us": first_us,
                "median_us": statistics.median(samples[5:]),
                "dense_in_hlo": f"bf16[{vocab},{width}]" in compiled.as_text()
                and args.case != "bf16",
            }
        )
    )


if __name__ == "__main__":
    main()
