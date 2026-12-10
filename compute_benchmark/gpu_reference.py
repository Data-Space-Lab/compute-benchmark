"""Exact CPU model of the gpu-int32-lcg kernel, for its reference outputs.

Every chain of the kernel is a linear congruential sequence modulo 2**32, so
its state after n steps is a * x + c for constants (a, c) that depend only
on n and the chain. This computes the kernel's final state for every thread
without a GPU. It reuses the workload's own initial state, jump and result
code, so only the kernel's arithmetic is modelled here; the tests check the
model against the PTX's constants and the sealed reference outputs.
"""

from __future__ import annotations

import array
import importlib.util
import json
from pathlib import Path


def load_workload(path: Path):
    spec = importlib.util.spec_from_file_location("gpu_lcg_workload", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def final_states(workload, seed_bytes: bytes, units: int):
    start = workload.initial_states(seed_bytes)
    steps = units * workload.STEPS_PER_UNIT
    final = array.array("I", start)
    for s in range(workload.STREAMS):
        a, c = workload.advance(steps, s)
        final[s::workload.STREAMS] = array.array(
            "I", ((a * x + c) & workload.MASK for x in start[s::workload.STREAMS]))
    return final


def expected_result(profile_directory: Path) -> bytes:
    """The bytes of result.json a correct GPU run of this profile writes."""
    manifest = json.loads((profile_directory / "manifest.json").read_text())
    workload = load_workload(profile_directory / "workload" / manifest["workload"]["entrypoint"])
    arguments = manifest["workload"]["arguments"]
    units = int(arguments[arguments.index("--units") + 1])
    seed = (profile_directory / "fixtures" / manifest["inputs"][0]["name"]).read_bytes()
    document = workload.result_document(units, final_states(workload, seed, units))
    return (json.dumps(document, sort_keys=True, indent=2) + "\n").encode("ascii")
