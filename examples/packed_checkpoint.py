"""Check a packed INT4 projection against a 512-byte array budget."""

from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np

import lignax


def main():
    weight = jax.random.normal(jax.random.key(42), (16, 48))
    q = lignax.quantize(
        weight, lignax.QSpec(lignax.presets.w4_per_channel.encoding, lignax.absmax)
    ).pack()
    assert q.nbytes == 16 * (24 + 4) <= 512
    arrays, structure = jax.tree.flatten(q)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "projection.npz"
        np.savez(path, *arrays)
        with np.load(path, allow_pickle=False) as archive:
            restored = structure.unflatten(
                [jnp.asarray(archive[key]) for key in archive.files]
            )
        np.testing.assert_array_equal(q.dequantize(), restored.dequantize())
        print(f"Payload {q.nbytes} bytes, archive {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
