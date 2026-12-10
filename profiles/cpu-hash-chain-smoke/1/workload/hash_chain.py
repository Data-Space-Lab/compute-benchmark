#!/usr/bin/python3
"""cpu-hash-chain workload, version 1.

One Compute Work Unit (CWU) of this workload is 1,048,576 (2**20) chained
SHA-256 digests of a 32-byte state: state = SHA-256(state). The chain starts
from SHA-256 of a domain tag and the 'seed' input. After each unit the state
is recorded as a checkpoint. The result is fully deterministic: it depends
only on the seed and the number of units, never on the machine, the Python
version or the time.

Single-threaded and CPU-bound: the working set is a few kilobytes, the input
is read once and one small JSON file is written.

Usage (from the DIL execution helper): hash_chain.py --units N
"""

import hashlib
import json
import os
import sys

DOMAIN = b"compute-benchmark/cpu-hash-chain/1\x00"
UNIT_ITERATIONS = 1 << 20
MAX_UNITS = 1_000_000


def fail(message):
    print(f"cpu-hash-chain: {message}", file=sys.stderr)
    sys.exit(2)


def parse(argv):
    if len(argv) != 2 or argv[0] != "--units" or not argv[1].isdigit():
        fail("usage: hash_chain.py --units N")
    units = int(argv[1])
    if not 1 <= units <= MAX_UNITS:
        fail(f"units must be between 1 and {MAX_UNITS}")
    return units


def seed():
    with open(os.environ["DIL_INPUT_INDEX"], "rb") as stream:
        index = json.load(stream)
    records = index.get("inputs", {}).get("seed", [])
    if len(records) != 1:
        fail("exactly one 'seed' input is required")
    with open(records[0]["path"], "rb") as stream:
        data = stream.read()
    if hashlib.sha256(data).hexdigest() != records[0]["sha256"]:
        fail("the seed input does not match its digest")
    return data


def main(argv):
    units = parse(argv)
    state = hashlib.sha256(DOMAIN + seed()).digest()
    sha256 = hashlib.sha256
    checkpoints = []
    for _ in range(units):
        for _ in range(UNIT_ITERATIONS):
            state = sha256(state).digest()
        checkpoints.append(state.hex())
    result = {
        "checkpoints": checkpoints,
        "final": state.hex(),
        "unitIterations": UNIT_ITERATIONS,
        "units": units,
        "workload": "cpu-hash-chain",
        "workloadVersion": "1",
    }
    output = os.path.join(os.environ["DIL_OUTPUT_DIR"], "result.json")
    with open(output, "w", encoding="ascii") as stream:
        stream.write(json.dumps(result, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
