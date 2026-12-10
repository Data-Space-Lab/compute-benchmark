"""Run a profile locally the way the DIL FirecREST execution helper runs a bundle.

The job gets the same layout and environment as on a DIL backend: the
workload files read-only in a code directory, the fixtures listed by slot in
an input index, an empty output directory, a clean environment and no
arguments other than the manifest's. Locally the entry point is started with
the current Python interpreter instead of its ``#!`` line, and the network is
not isolated; the outputs must be identical all the same.

The elapsed time is informational. Comparable measurements come from runs on
the backend through DIL (#191), with the exact allocation.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .canonical import file_digest
from .manifest import Profile, ValidationError

CLEAN_ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}
OUTPUT_DIRECTORY = "output"


@dataclass(frozen=True)
class RunResult:
    elapsed_seconds: float
    outputs: dict

    def cwu_per_second(self, reference_cwu):
        return reference_cwu / self.elapsed_seconds if self.elapsed_seconds > 0 else None


def _record(path: Path):
    data = path.read_bytes()
    return {"name": path.name, "path": str(path), "bytes": len(data), "sha256": file_digest(data)}


def prepare(profile: Profile, base: Path):
    """Lay out code, inputs, index and output like the execution helper."""
    workspace = base / "work"
    code = base / "code"
    inputs = base / "inputs"
    for directory in (workspace, code, inputs, workspace / OUTPUT_DIRECTORY):
        directory.mkdir(parents=True)
    index = {"code": [], "inputs": {}}
    for record in profile.manifest["workload"]["files"]:
        target = code / record["name"]
        shutil.copyfile(profile.directory / "workload" / record["name"], target)
        target.chmod(0o555 if record["name"] == profile.manifest["workload"]["entrypoint"]
                     else 0o444)
        index["code"].append(_record(target))
    for record in profile.manifest["inputs"]:
        slot = inputs / record["slot"]
        slot.mkdir(exist_ok=True)
        target = slot / record["name"]
        shutil.copyfile(profile.directory / "fixtures" / record["name"], target)
        target.chmod(0o444)
        index["inputs"].setdefault(record["slot"], []).append(_record(target))
    listing = base / "inputs.json"
    listing.write_text(json.dumps(index, sort_keys=True))
    listing.chmod(0o444)
    env = {
        **CLEAN_ENV,
        "HOME": str(workspace),
        "DIL_WORK_DIR": str(workspace),
        "DIL_CODE_DIR": str(code),
        "DIL_INPUTS_DIR": str(inputs),
        "DIL_INPUT_INDEX": str(listing),
        "DIL_OUTPUT_DIR": str(workspace / OUTPUT_DIRECTORY),
    }
    return workspace, code, env


def check_outputs(profile: Profile, output: Path):
    """Exact validation: the declared outputs, byte for byte, and nothing else."""
    declared = {o["name"]: o for o in profile.manifest["outputs"]}
    found = {}
    for path in sorted(output.rglob("*")):
        relative = path.relative_to(output).as_posix()
        if path.is_symlink() or not path.is_file():
            if path.is_dir() and not path.is_symlink():
                continue
            raise ValidationError(f"output {relative}: not a regular file")
        found[relative] = path
    extra = sorted(set(found) - set(declared))
    if extra:
        raise ValidationError(f"unexpected output(s) {', '.join(extra)}")
    results = {}
    for name, record in declared.items():
        path = found.get(name)
        if path is None:
            raise ValidationError(f"output {name} is missing")
        data = path.read_bytes()
        if len(data) != record["bytes"] or file_digest(data) != record["sha256"]:
            raise ValidationError(f"output {name} differs from the reference output")
        results[name] = file_digest(data)
    return results


def run(profile: Profile, *, keep=None) -> RunResult:
    base = Path(keep) if keep else Path(tempfile.mkdtemp(prefix="compute-benchmark-"))
    try:
        workspace, code, env = prepare(profile, base)
        workload = profile.manifest["workload"]
        argv = [sys.executable, str(code / workload["entrypoint"]), *workload["arguments"]]
        started = time.monotonic()
        try:
            completed = subprocess.run(
                argv, cwd=workspace, env=env, stdin=subprocess.DEVNULL,
                capture_output=True, timeout=profile.manifest["allocation"]["walltimeSeconds"],
            )
        except subprocess.TimeoutExpired:
            raise ValidationError("the workload exceeded the profile's wall time") from None
        elapsed = time.monotonic() - started
        if completed.returncode != 0:
            message = completed.stderr.decode("utf-8", "replace").strip()[-2000:]
            raise ValidationError(f"the workload failed with exit status "
                                  f"{completed.returncode}: {message}")
        outputs = check_outputs(profile, workspace / OUTPUT_DIRECTORY)
        return RunResult(elapsed, outputs)
    finally:
        if not keep:
            for path in base.rglob("*"):
                if not path.is_symlink():
                    os.chmod(path, 0o755 if path.is_dir() else 0o644)
            shutil.rmtree(base, ignore_errors=True)
