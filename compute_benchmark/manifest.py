"""Strict validation of runtime definitions, profile manifests and the registry.

See docs/manifest.md for the format and docs/compatibility.md for the rules.
Everything is checked offline from the repository's files.
"""

from __future__ import annotations

import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

from .canonical import SHA256, CanonicalError, digest, file_digest, fileset_digest, load_json

SCHEMA_VERSION = 1

# Names and slots follow what the DIL FirecREST execution helper accepts for a
# workload bundle, so a validated profile can be submitted unchanged.
BUNDLE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
INPUT_SLOT = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
PROFILE_ID = re.compile(r"^[a-z][a-z0-9-]{1,62}[a-z0-9]$")
VERSION = re.compile(r"^[1-9][0-9]{0,8}$")
LICENSE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.+-]{0,63}$")
MAX_ARGUMENTS = 64
MAX_ARGUMENT_CHARS = 4096
MAX_FILE_BYTES = 64 * 1024 * 1024
MIN_WALLTIME_SECONDS = 60
MAX_WALLTIME_SECONDS = 7 * 86400

WORKLOAD_CLASSES = (
    "cpu-integer",
    "cpu-floating-point",
    "memory-bandwidth",
    "io-throughput",
    "mixed",
    "gpu",
)
PURPOSES = ("reference", "smoke")
BOUND_BY = ("cpu", "memory", "io", "gpu")
VALIDATION_METHODS = ("exact-sha256",)
RUNTIME_KINDS = ("native",)

PROFILE_DIRECTORIES = ("workload", "fixtures", "expected")


class ValidationError(ValueError):
    """A definition breaks the format or the compatibility rules."""


def fail(where, message):
    raise ValidationError(f"{where}: {message}")


def _object(value, where, required, optional=()):
    if not isinstance(value, dict):
        fail(where, "must be an object")
    unknown = sorted(set(value) - set(required) - set(optional))
    if unknown:
        fail(where, f"unknown field(s) {', '.join(unknown)}")
    missing = [k for k in required if k not in value]
    if missing:
        fail(where, f"missing field(s) {', '.join(missing)}")
    return value


def _string(value, where, pattern=None, *, max_length=4096):
    if not isinstance(value, str) or not value.strip() or len(value) > max_length:
        fail(where, "must be a non-empty string")
    if "\x00" in value:
        fail(where, "must not contain NUL")
    if pattern is not None and not pattern.fullmatch(value):
        fail(where, f"{value!r} is not allowed")
    return value


def _integer(value, where, minimum, maximum=2**53 - 1):
    if isinstance(value, bool) or not isinstance(value, int):
        fail(where, "must be an integer")
    if value < minimum:
        fail(where, f"must be at least {minimum}")
    if value > maximum:
        fail(where, f"must be at most {maximum}")
    return value


def _choice(value, where, choices):
    if value not in choices:
        fail(where, f"must be one of {', '.join(choices)}")
    return value


def _sha256(value, where):
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        fail(where, "must be a lowercase SHA-256 hex digest")
    return value


def _reference(value, where):
    """An immutable reference: id, version and the SHA-256 of its content."""
    if isinstance(value, dict) and "sha256" not in value:
        fail(where, "is a mutable reference; pin it with its sha256 digest")
    _object(value, where, ("id", "version", "sha256"))
    _string(value["id"], f"{where}.id", PROFILE_ID)
    _string(value["version"], f"{where}.version", VERSION)
    _sha256(value["sha256"], f"{where}.sha256")
    return value


def safe_name(name, where, pattern=BUNDLE_NAME):
    """A flat file name: no directories, no traversal, nothing hidden."""
    if not isinstance(name, str) or "/" in name or "\\" in name or name in (".", ".."):
        fail(where, f"{name!r} is not a safe file name")
    _string(name, where, pattern)
    return name


def read_json(path: Path, where):
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        fail(where, "file is missing")
    if not stat.S_ISREG(info.st_mode):
        fail(where, "must be a regular file, not a link or directory")
    try:
        return load_json(path.read_bytes())
    except CanonicalError as ex:
        fail(where, str(ex))


def _regular_files(directory: Path, where):
    """The regular files of a flat directory; anything else is refused."""
    if not directory.exists():
        return {}
    if directory.is_symlink() or not directory.is_dir():
        fail(where, "must be a directory")
    files = {}
    for entry in sorted(os.scandir(directory), key=lambda e: e.name):
        here = f"{where}/{entry.name}"
        if entry.is_symlink():
            fail(here, "symbolic links are not allowed")
        if not entry.is_file(follow_symlinks=False):
            fail(here, "only regular files are allowed (no subdirectories)")
        safe_name(entry.name, here)
        size = entry.stat(follow_symlinks=False).st_size
        if size > MAX_FILE_BYTES:
            fail(here, f"is larger than {MAX_FILE_BYTES} bytes")
        files[entry.name] = Path(entry.path)
    return files


def _check_files(declared, actual, where, kind):
    """Declared ``{name, bytes, sha256}`` records match the files exactly."""
    names = [d["name"] for d in declared]
    if len(set(names)) != len(names):
        fail(where, f"duplicate {kind} name")
    extra = sorted(set(actual) - set(names))
    if extra:
        fail(where, f"undeclared {kind} file(s) {', '.join(extra)}")
    for n, record in enumerate(declared):
        here = f"{where}[{n}]"
        path = actual.get(record["name"])
        if path is None:
            fail(here, f"{kind} file {record['name']} is missing")
        data = path.read_bytes()
        if len(data) != record["bytes"]:
            fail(here, f"{record['name']} has {len(data)} bytes, declared {record['bytes']}")
        if file_digest(data) != record["sha256"]:
            fail(here, f"{record['name']} digest mismatch")


def _file_record(value, where, extra_required=(), extra_optional=()):
    _object(value, where, ("name", "bytes", "sha256", *extra_required), extra_optional)
    safe_name(value["name"], f"{where}.name")
    _integer(value["bytes"], f"{where}.bytes", 0, MAX_FILE_BYTES)
    _sha256(value["sha256"], f"{where}.sha256")
    return value


# -- runtime definitions -------------------------------------------------------

RUNTIME_FIELDS = (
    "schemaVersion",
    "id",
    "version",
    "kind",
    "description",
    "interpreter",
    "minimumVersion",
    "modules",
    "network",
    "environment",
)


ACCELERATOR_FIELDS = ("vendor", "driverLibrary", "minimumComputeCapability", "ptxIsa",
                      "ptxTarget")


def validate_accelerator(value, where):
    """The GPU a runtime needs: driver library, compute capability and PTX target."""
    _object(value, where, ACCELERATOR_FIELDS)
    _choice(value["vendor"], f"{where}.vendor", ("nvidia",))
    _string(value["driverLibrary"], f"{where}.driverLibrary",
            re.compile(r"^lib[a-z0-9_]+\.so\.[0-9]+$"))
    _string(value["minimumComputeCapability"], f"{where}.minimumComputeCapability",
            re.compile(r"^[0-9]+\.[0-9]$"))
    _string(value["ptxIsa"], f"{where}.ptxIsa", re.compile(r"^[0-9]+\.[0-9]$"))
    target = _string(value["ptxTarget"], f"{where}.ptxTarget", re.compile(r"^sm_[0-9]{2,3}$"))
    major, minor = value["minimumComputeCapability"].split(".")
    if target != f"sm_{major}{minor}":
        fail(f"{where}.ptxTarget", "must be the minimum compute capability's target")
    return value


def validate_runtime(document, where="runtime"):
    _object(document, where, RUNTIME_FIELDS, ("accelerator",))
    if "accelerator" in document:
        validate_accelerator(document["accelerator"], f"{where}.accelerator")
    if document["schemaVersion"] != SCHEMA_VERSION:
        fail(f"{where}.schemaVersion", f"must be {SCHEMA_VERSION}")
    _string(document["id"], f"{where}.id", PROFILE_ID)
    _string(document["version"], f"{where}.version", VERSION)
    _choice(document["kind"], f"{where}.kind", RUNTIME_KINDS)
    _string(document["description"], f"{where}.description")
    interpreter = _string(document["interpreter"], f"{where}.interpreter")
    if not interpreter.startswith("/") or ".." in interpreter.split("/"):
        fail(f"{where}.interpreter", "must be an absolute path without '..'")
    _string(document["minimumVersion"], f"{where}.minimumVersion",
            re.compile(r"^[0-9]+(\.[0-9]+){0,2}$"))
    _choice(document["modules"], f"{where}.modules", ("standard-library",))
    _choice(document["network"], f"{where}.network", ("none",))
    environment = document["environment"]
    if not isinstance(environment, list) or not environment:
        fail(f"{where}.environment", "must list the variables the job receives")
    for n, name in enumerate(environment):
        _string(name, f"{where}.environment[{n}]", re.compile(r"^[A-Z][A-Z0-9_]{0,63}$"))
    if len(set(environment)) != len(environment):
        fail(f"{where}.environment", "duplicate variable")
    return document


# -- profile manifests ---------------------------------------------------------

MANIFEST_FIELDS = (
    "schemaVersion",
    "profile",
    "work",
    "characteristics",
    "runtime",
    "workload",
    "inputs",
    "allocation",
    "outputs",
    "validation",
)


def validate_manifest(manifest, where="manifest"):
    """Check the manifest on its own (no files). Returns it unchanged."""
    _object(manifest, where, MANIFEST_FIELDS)
    if manifest["schemaVersion"] != SCHEMA_VERSION:
        fail(f"{where}.schemaVersion", f"must be {SCHEMA_VERSION}")

    profile = _object(manifest["profile"], f"{where}.profile",
                      ("id", "version", "workloadClass", "purpose", "title", "description"))
    _string(profile["id"], f"{where}.profile.id", PROFILE_ID)
    _string(profile["version"], f"{where}.profile.version", VERSION)
    workload_class = _choice(profile["workloadClass"], f"{where}.profile.workloadClass",
                             WORKLOAD_CLASSES)
    _choice(profile["purpose"], f"{where}.profile.purpose", PURPOSES)
    _string(profile["title"], f"{where}.profile.title", max_length=120)
    _string(profile["description"], f"{where}.profile.description")

    work = _object(manifest["work"], f"{where}.work", ("referenceCwu", "definition"))
    _integer(work["referenceCwu"], f"{where}.work.referenceCwu", 1, 1_000_000_000)
    _string(work["definition"], f"{where}.work.definition")

    characteristics = _object(manifest["characteristics"], f"{where}.characteristics",
                              ("boundBy", "threads", "peakMemoryMiB", "readBytes",
                               "writeBytes", "summary"))
    _choice(characteristics["boundBy"], f"{where}.characteristics.boundBy", BOUND_BY)
    threads = _integer(characteristics["threads"], f"{where}.characteristics.threads", 1)
    peak = _integer(characteristics["peakMemoryMiB"],
                    f"{where}.characteristics.peakMemoryMiB", 1)
    _integer(characteristics["readBytes"], f"{where}.characteristics.readBytes", 0)
    _integer(characteristics["writeBytes"], f"{where}.characteristics.writeBytes", 0)
    _string(characteristics["summary"], f"{where}.characteristics.summary")

    _reference(manifest["runtime"], f"{where}.runtime")

    workload = _object(manifest["workload"], f"{where}.workload",
                       ("entrypoint", "arguments", "files", "sha256"))
    entrypoint = safe_name(workload["entrypoint"], f"{where}.workload.entrypoint")
    arguments = workload["arguments"]
    if not isinstance(arguments, list) or len(arguments) > MAX_ARGUMENTS:
        fail(f"{where}.workload.arguments", f"must be a list of at most {MAX_ARGUMENTS}")
    for n, argument in enumerate(arguments):
        if not isinstance(argument, str) or "\x00" in argument \
                or len(argument) > MAX_ARGUMENT_CHARS:
            fail(f"{where}.workload.arguments[{n}]", "must be a string without NUL")
    files = workload["files"]
    if not isinstance(files, list) or not files:
        fail(f"{where}.workload.files", "must list the workload files")
    for n, record in enumerate(files):
        _file_record(record, f"{where}.workload.files[{n}]")
    if entrypoint not in {f["name"] for f in files}:
        fail(f"{where}.workload.entrypoint", "must name one of the workload files")
    _sha256(workload["sha256"], f"{where}.workload.sha256")
    if fileset_digest(files) != workload["sha256"]:
        fail(f"{where}.workload.sha256", "does not match the workload files")

    inputs = manifest["inputs"]
    if not isinstance(inputs, list):
        fail(f"{where}.inputs", "must be a list")
    for n, record in enumerate(inputs):
        here = f"{where}.inputs[{n}]"
        _file_record(record, here, ("slot", "license", "redistributable"))
        _string(record["slot"], f"{here}.slot", INPUT_SLOT)
        _string(record["license"], f"{here}.license", LICENSE)
        if record["redistributable"] is not True:
            fail(f"{here}.redistributable", "fixtures must be redistributable")
    if len({r["name"] for r in inputs}) != len(inputs):
        fail(f"{where}.inputs", "duplicate input name")

    allocation = _object(manifest["allocation"], f"{where}.allocation",
                         ("nodes", "cpus", "memoryMiB", "gpus", "walltimeSeconds"))
    if allocation["nodes"] != 1 or isinstance(allocation["nodes"], bool):
        fail(f"{where}.allocation.nodes", "must be 1: profiles run on one node")
    cpus = _integer(allocation["cpus"], f"{where}.allocation.cpus", 1, 4096)
    memory = _integer(allocation["memoryMiB"], f"{where}.allocation.memoryMiB", 1, 1 << 30)
    gpus = _integer(allocation["gpus"], f"{where}.allocation.gpus", 0, 64)
    _integer(allocation["walltimeSeconds"], f"{where}.allocation.walltimeSeconds",
             MIN_WALLTIME_SECONDS, MAX_WALLTIME_SECONDS)
    if threads > cpus:
        fail(f"{where}.allocation.cpus", "is smaller than the workload's threads")
    if peak > memory:
        fail(f"{where}.allocation.memoryMiB", "is smaller than the workload's peak memory")
    if (gpus > 0) != (workload_class == "gpu"):
        fail(f"{where}.allocation.gpus", "GPUs are allocated exactly for the gpu class")

    outputs = manifest["outputs"]
    if not isinstance(outputs, list) or not outputs:
        fail(f"{where}.outputs", "must list the expected outputs")
    for n, record in enumerate(outputs):
        _file_record(record, f"{where}.outputs[{n}]")
    output_names = [o["name"] for o in outputs]
    if len(set(output_names)) != len(output_names):
        fail(f"{where}.outputs", "duplicate output name")

    validation = manifest["validation"]
    if not validation:
        fail(f"{where}.validation", "is required")
    _object(validation, f"{where}.validation", ("method", "outputs"))
    _choice(validation["method"], f"{where}.validation.method", VALIDATION_METHODS)
    checked = validation["outputs"]
    if not isinstance(checked, list) or sorted(checked) != sorted(output_names) \
            or len(set(checked)) != len(checked):
        fail(f"{where}.validation.outputs", "must name every expected output exactly once")
    return manifest


def manifest_digest(manifest) -> str:
    return digest(manifest)


# -- a profile version on disk -------------------------------------------------


@dataclass(frozen=True)
class Profile:
    directory: Path
    manifest: dict
    runtime: dict

    @property
    def id(self):
        return self.manifest["profile"]["id"]

    @property
    def version(self):
        return self.manifest["profile"]["version"]

    @property
    def purpose(self):
        return self.manifest["profile"]["purpose"]

    @property
    def sha256(self):
        return manifest_digest(self.manifest)

    def reference(self):
        return {"id": self.id, "version": self.version, "sha256": self.sha256}


def load_runtimes(root: Path):
    runtimes = {}
    base = root / "runtimes"
    for directory in sorted(base.glob("*/*")) if base.is_dir() else []:
        where = str(directory.relative_to(root))
        document = validate_runtime(read_json(directory / "runtime.json", where + "/runtime.json"),
                                    where + "/runtime.json")
        if (document["id"], document["version"]) != (directory.parent.name, directory.name):
            fail(where, "directory must be runtimes/<id>/<version>")
        runtimes[(document["id"], document["version"])] = document
    return runtimes


def load_profile(directory: Path, runtimes, root: Path | None = None) -> Profile:
    where = str(directory.relative_to(root)) if root else str(directory)
    if directory.is_symlink():
        fail(where, "symbolic links are not allowed")
    for entry in sorted(os.scandir(directory), key=lambda e: e.name):
        if entry.name == "manifest.json":
            continue
        if entry.name not in PROFILE_DIRECTORIES:
            fail(f"{where}/{entry.name}", "unexpected entry in a profile version")
    manifest = validate_manifest(read_json(directory / "manifest.json", f"{where}/manifest.json"),
                                 f"{where}/manifest.json")
    profile = manifest["profile"]
    if (profile["id"], profile["version"]) != (directory.parent.name, directory.name):
        fail(where, "directory must be profiles/<id>/<version> of the manifest")
    pinned = manifest["runtime"]
    runtime = runtimes.get((pinned["id"], pinned["version"]))
    if runtime is None:
        fail(f"{where}/manifest.json.runtime", "names no runtime of this repository")
    if digest(runtime) != pinned["sha256"]:
        fail(f"{where}/manifest.json.runtime.sha256", "digest mismatch with the runtime definition")
    if (manifest["profile"]["workloadClass"] == "gpu") != ("accelerator" in runtime):
        fail(f"{where}/manifest.json.runtime", "a gpu profile, and only a gpu profile, pins a "
                                               "runtime with an accelerator")
    _check_files(manifest["workload"]["files"],
                 _regular_files(directory / "workload", f"{where}/workload"),
                 f"{where}/manifest.json.workload.files", "workload")
    _check_files(manifest["inputs"],
                 _regular_files(directory / "fixtures", f"{where}/fixtures"),
                 f"{where}/manifest.json.inputs", "fixture")
    _check_files(manifest["outputs"],
                 _regular_files(directory / "expected", f"{where}/expected"),
                 f"{where}/manifest.json.outputs", "expected output")
    return Profile(directory, manifest, runtime)


# -- the registry ---------------------------------------------------------------


def validate_registry(document, where="registry.json"):
    _object(document, where, ("schemaVersion", "repository", "profiles"))
    if document["schemaVersion"] != SCHEMA_VERSION:
        fail(f"{where}.schemaVersion", f"must be {SCHEMA_VERSION}")
    repository = _string(document["repository"], f"{where}.repository")
    if not re.fullmatch(r"https://github\.com/[A-Za-z0-9-]+/[A-Za-z0-9._-]+", repository):
        fail(f"{where}.repository", "must be the https URL of the GitHub repository")
    entries = document["profiles"]
    if not isinstance(entries, list):
        fail(f"{where}.profiles", "must be a list")
    seen = set()
    for n, entry in enumerate(entries):
        here = f"{where}.profiles[{n}]"
        _object(entry, here, ("id", "version", "purpose", "sha256"))
        _reference({k: entry[k] for k in ("id", "version", "sha256")}, here)
        _choice(entry["purpose"], f"{here}.purpose", PURPOSES)
        key = (entry["id"], entry["version"])
        if key in seen:
            fail(here, "profile version listed twice")
        seen.add(key)
    return document


def load_repository(root: Path):
    """Validate the whole repository; returns (registry, runtimes, profiles)."""
    root = Path(root)
    registry = validate_registry(read_json(root / "registry.json", "registry.json"))
    runtimes = load_runtimes(root)
    profiles = {}
    base = root / "profiles"
    for directory in sorted(base.glob("*/*")) if base.is_dir() else []:
        profile = load_profile(directory, runtimes, root)
        profiles[(profile.id, profile.version)] = profile
    listed = {(e["id"], e["version"]): e for e in registry["profiles"]}
    for key, profile in profiles.items():
        entry = listed.get(key)
        where = f"profiles/{key[0]}/{key[1]}"
        if entry is None:
            fail(where, "is not listed in registry.json; register the new version")
        if entry["sha256"] != profile.sha256:
            fail(where, "manifest changed after it was registered; publish a new version "
                        "instead of editing a registered one")
        if entry["purpose"] != profile.purpose:
            fail(where, "purpose differs from registry.json")
    for key in sorted(set(listed) - set(profiles)):
        fail(f"registry.json", f"lists {key[0]} version {key[1]}, which is missing; "
                               "registered versions are never removed")
    for (pid, _), _profile in profiles.items():
        versions = sorted(int(v) for (i, v) in profiles if i == pid)
        if versions != list(range(1, len(versions) + 1)):
            fail(f"profiles/{pid}", "versions must be consecutive from 1")
    return registry, runtimes, profiles


def comparable(profile: Profile) -> bool:
    """Only reference profiles may be compared in a catalogue (#190)."""
    return profile.purpose == "reference"
