#!/usr/bin/python3
"""cpu-hash-chain workload, version 2: chained SHA-256 on several CPUs in parallel.

One Compute Work Unit (CWU) of this workload is 1,048,576 (2**20) chained
SHA-256 digests of a 32-byte state: state = SHA-256(state). The work runs in
--workers independent chains, one per worker process and CPU. Chain w starts
from SHA-256 of a domain tag, the worker number and the 'seed' input, and
takes --units / --workers units; after each unit its state is recorded as a
checkpoint. The result depends only on the seed, the units and the workers,
never on the machine, the Python version, the time or the order in which the
workers finish.

Workers are separate processes started from this file: hashing a 32-byte
state holds Python's global interpreter lock, so threads would not run in
parallel, and multiprocessing needs shared-memory semaphores the execution
helper does not provide. Each worker is CPU-bound on a few kilobytes of
state; the input is read once per worker and one small JSON file is written.

Usage (from the DIL execution helper): hash_chain.py --units N --workers W
"""

import hashlib
import json
import os
import subprocess
import sys

DOMAIN = b"compute-benchmark/cpu-hash-chain/2\x00"
UNIT_ITERATIONS = 1 << 20
MAX_UNITS = 1_000_000
MAX_WORKERS = 4096


def fail(message):
    print(f"cpu-hash-chain: {message}", file=sys.stderr)
    sys.exit(2)


def number(text, low, high, name):
    if not text.isdigit() or not low <= int(text) <= high:
        fail(f"{name} must be between {low} and {high}")
    return int(text)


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


def chain(worker, units):
    """Worker ``worker``'s chain: one checkpoint per unit."""
    state = hashlib.sha256(DOMAIN + worker.to_bytes(4, "big") + seed()).digest()
    sha256 = hashlib.sha256
    checkpoints = []
    for _ in range(units):
        for _ in range(UNIT_ITERATIONS):
            state = sha256(state).digest()
        checkpoints.append(state.hex())
    return checkpoints


def main(argv):
    if len(argv) == 4 and argv[0] == "--worker" and argv[2] == "--units":
        worker = number(argv[1], 0, MAX_WORKERS - 1, "worker")
        units = number(argv[3], 1, MAX_UNITS, "units")
        sys.stdout.write(json.dumps(chain(worker, units)))
        return
    if len(argv) != 4 or argv[0] != "--units" or argv[2] != "--workers":
        fail("usage: hash_chain.py --units N --workers W")
    units = number(argv[1], 1, MAX_UNITS, "units")
    workers = number(argv[3], 1, MAX_WORKERS, "workers")
    if units % workers:
        fail("units must be a multiple of workers")
    share = units // workers
    processes = [
        subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--worker", str(w), "--units", str(share)],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        )
        for w in range(workers)
    ]
    chains = []
    for w, process in enumerate(processes):
        out, _ = process.communicate()
        if process.returncode != 0:
            for other in processes:
                other.kill()
            fail(f"worker {w} failed with exit status {process.returncode}")
        chains.append(json.loads(out))
    finals = b"".join(bytes.fromhex(c[-1]) for c in chains)
    result = {
        "chains": chains,
        "final": hashlib.sha256(finals).hexdigest(),
        "unitIterations": UNIT_ITERATIONS,
        "units": units,
        "workers": workers,
        "workload": "cpu-hash-chain",
        "workloadVersion": "2",
    }
    output = os.path.join(os.environ["DIL_OUTPUT_DIR"], "result.json")
    with open(output, "w", encoding="ascii") as stream:
        stream.write(json.dumps(result, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
