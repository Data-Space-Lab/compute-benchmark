"""Helpers for adding a profile version: seal its digests and register it.

``seal`` fills in the file records and digests a manifest declares, from the
files on disk; with ``outputs=True`` it first runs the workload and stores
its outputs as the expected outputs. It refuses a registered version: a
registered version never changes.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

from .canonical import digest, file_digest, fileset_digest, load_json
from .manifest import (
    ValidationError,
    load_profile,
    load_runtimes,
    read_json,
    validate_registry,
)


def _records(directory: Path):
    if not directory.is_dir():
        return {}
    return {
        p.name: {"name": p.name, "bytes": p.stat().st_size, "sha256": file_digest(p.read_bytes())}
        for p in sorted(directory.iterdir())
        if p.is_file() and not p.is_symlink()
    }


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def _registered(root: Path, pid, version):
    registry = validate_registry(read_json(root / "registry.json", "registry.json"))
    return any(e["id"] == pid and e["version"] == version for e in registry["profiles"])


def seal(root: Path, pid: str, version: str, *, outputs=False):
    root = Path(root)
    directory = root / "profiles" / pid / version
    if _registered(root, pid, version):
        raise ValidationError(f"{pid} version {version} is registered and cannot change; "
                              "create the next version instead")
    path = directory / "manifest.json"
    manifest = load_json(path.read_bytes())
    runtimes = load_runtimes(root)
    pinned = manifest["runtime"]
    runtime = runtimes.get((pinned["id"], pinned["version"]))
    if runtime is None:
        raise ValidationError("the manifest's runtime is not defined in runtimes/")
    pinned["sha256"] = digest(runtime)

    workload = _records(directory / "workload")
    manifest["workload"]["files"] = [workload[n] for n in sorted(workload)]
    manifest["workload"]["sha256"] = fileset_digest(manifest["workload"]["files"])
    fixtures = _records(directory / "fixtures")
    for record in manifest["inputs"]:
        found = fixtures.get(record["name"])
        if found is None:
            raise ValidationError(f"fixture {record['name']} is missing")
        record.update(bytes=found["bytes"], sha256=found["sha256"])

    if outputs:
        from .local_run import OUTPUT_DIRECTORY, prepare
        import subprocess

        expected = directory / "expected"
        base = Path(tempfile.mkdtemp(prefix="compute-benchmark-seal-"))
        try:
            draft = _draft_profile(directory, manifest, runtime)
            workspace, code, env = prepare(draft, base)
            entry = manifest["workload"]["entrypoint"]
            subprocess.run([sys.executable, str(code / entry), *manifest["workload"]["arguments"]],
                           cwd=workspace, env=env, check=True)
            shutil.rmtree(expected, ignore_errors=True)
            expected.mkdir()
            for produced in sorted((workspace / OUTPUT_DIRECTORY).iterdir()):
                shutil.copyfile(produced, expected / produced.name)
        finally:
            for item in base.rglob("*"):
                item.chmod(0o755 if item.is_dir() else 0o644)
            shutil.rmtree(base, ignore_errors=True)
    produced = _records(directory / "expected")
    manifest["outputs"] = [produced[n] for n in sorted(produced)]
    manifest["validation"]["outputs"] = sorted(produced)
    write_json(path, manifest)
    return load_profile(directory, runtimes, root)


def _draft_profile(directory, manifest, runtime):
    from .manifest import Profile

    return Profile(directory, manifest, runtime)


def register(root: Path, pid: str, version: str):
    """Add a validated profile version to registry.json."""
    root = Path(root)
    profile = load_profile(root / "profiles" / pid / version, load_runtimes(root), root)
    registry = validate_registry(read_json(root / "registry.json", "registry.json"))
    if _registered(root, pid, version):
        raise ValidationError(f"{pid} version {version} is already registered")
    registry["profiles"].append({"id": profile.id, "version": profile.version,
                                 "purpose": profile.purpose, "sha256": profile.sha256})
    registry["profiles"].sort(key=lambda e: (e["id"], int(e["version"])))
    write_json(root / "registry.json", registry)
    return profile
