"""Generators of the repository's synthetic fixtures.

Every committed fixture is reproduced from here, so its provenance is code in
this repository and it can be redistributed under the repository's licence.
The tests check that the committed bytes equal the generated ones.
"""

from __future__ import annotations

import hashlib


def counter_stream(label: bytes, size: int) -> bytes:
    """``size`` bytes of SHA-256 in counter mode over ``label``."""
    blocks = []
    counter = 0
    while sum(len(b) for b in blocks) < size:
        blocks.append(hashlib.sha256(label + counter.to_bytes(8, "big")).digest())
        counter += 1
    return b"".join(blocks)[:size]


FIXTURES = {
    # (profile, version, file name): generator
    ("cpu-hash-chain", "1", "seed.bin"):
        lambda: counter_stream(b"compute-benchmark/cpu-hash-chain/seed/1", 4096),
    ("cpu-hash-chain-smoke", "1", "seed.bin"):
        lambda: counter_stream(b"compute-benchmark/cpu-hash-chain/seed/1", 4096),
    ("cpu-hash-chain", "2", "seed.bin"):
        lambda: counter_stream(b"compute-benchmark/cpu-hash-chain/seed/1", 4096),
    ("cpu-hash-chain-smoke", "2", "seed.bin"):
        lambda: counter_stream(b"compute-benchmark/cpu-hash-chain/seed/1", 4096),
    ("gpu-int32-lcg", "1", "seed.bin"):
        lambda: counter_stream(b"compute-benchmark/gpu-int32-lcg/seed/1", 4096),
    ("gpu-int32-lcg-smoke", "1", "seed.bin"):
        lambda: counter_stream(b"compute-benchmark/gpu-int32-lcg/seed/1", 4096),
}


def write_all(root):
    from pathlib import Path

    for (profile, version, name), generate in FIXTURES.items():
        path = Path(root) / "profiles" / profile / version / "fixtures" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(generate())
