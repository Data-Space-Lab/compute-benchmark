"""Release metadata: what a release publishes, pinned by commit and digests.

``release.json`` names the public repository, the release tag and its URL,
the exact 40-character Git commit, and for every profile version its manifest
digest, workload digest, runtime reference and bundle digest. Anyone can check
a release from its assets alone (``verify-release``), and optionally against
a clone of the repository at that commit (``--git``), without DIL-Connector-source.
"""

from __future__ import annotations

import io
import re
import subprocess
import tarfile
from pathlib import Path

from .bundle import bundle_name, bundle_record, build_bundle
from .canonical import CanonicalError, digest, file_digest, fileset_digest, load_json
from .manifest import (
    PROFILE_DIRECTORIES,
    SCHEMA_VERSION,
    ValidationError,
    _choice,
    _integer,
    _object,
    _reference,
    _sha256,
    _string,
    comparable,
    fail,
    manifest_digest,
    validate_manifest,
    validate_runtime,
)

COMMIT = re.compile(r"^[a-f0-9]{40}$")
TAG = re.compile(r"^v[0-9]+(\.[0-9]+){0,2}$")


def release_metadata(registry, profiles, *, tag, commit):
    if not isinstance(commit, str) or not COMMIT.fullmatch(commit):
        raise ValidationError("commit: give the full 40-character Git commit SHA")
    if not isinstance(tag, str) or not TAG.fullmatch(tag):
        raise ValidationError("tag: must look like v1, v1.2 or v1.2.3")
    repository = registry["repository"]
    entries, bundles = [], {}
    for key in sorted(profiles):
        profile = profiles[key]
        data = build_bundle(profile)
        bundles[bundle_name(profile)] = data
        manifest = profile.manifest
        entries.append({
            "id": profile.id,
            "version": profile.version,
            "purpose": profile.purpose,
            "catalogueComparable": comparable(profile),
            "sha256": profile.sha256,
            "workloadSha256": manifest["workload"]["sha256"],
            "referenceCwu": manifest["work"]["referenceCwu"],
            "allocation": dict(manifest["allocation"]),
            "runtime": dict(manifest["runtime"]),
            "path": f"profiles/{profile.id}/{profile.version}/manifest.json",
            "bundle": bundle_record(profile, data),
        })
    metadata = {
        "schemaVersion": SCHEMA_VERSION,
        "repository": repository,
        "tag": tag,
        "commit": commit,
        "releaseUrl": f"{repository}/releases/tag/{tag}",
        "profiles": entries,
    }
    validate_release(metadata)
    return metadata, bundles


def validate_release(metadata, where="release.json"):
    if isinstance(metadata, dict) and "tag" in metadata and "commit" not in metadata:
        fail(where, "names only a tag, which is mutable; pin the exact commit")
    _object(metadata, where,
            ("schemaVersion", "repository", "tag", "commit", "releaseUrl", "profiles"))
    if metadata["schemaVersion"] != SCHEMA_VERSION:
        fail(f"{where}.schemaVersion", f"must be {SCHEMA_VERSION}")
    repository = _string(metadata["repository"], f"{where}.repository")
    if not re.fullmatch(r"https://github\.com/[A-Za-z0-9-]+/[A-Za-z0-9._-]+", repository):
        fail(f"{where}.repository", "must be the https URL of the GitHub repository")
    _string(metadata["tag"], f"{where}.tag", TAG)
    _string(metadata["commit"], f"{where}.commit", COMMIT)
    if metadata["releaseUrl"] != f"{repository}/releases/tag/{metadata['tag']}":
        fail(f"{where}.releaseUrl", "must be the release page of the tag")
    entries = metadata["profiles"]
    if not isinstance(entries, list) or not entries:
        fail(f"{where}.profiles", "must list the released profiles")
    seen = set()
    for n, entry in enumerate(entries):
        here = f"{where}.profiles[{n}]"
        _object(entry, here, ("id", "version", "purpose", "catalogueComparable", "sha256",
                              "workloadSha256", "referenceCwu", "allocation", "runtime",
                              "path", "bundle"))
        _reference({k: entry[k] for k in ("id", "version", "sha256")}, here)
        _choice(entry["purpose"], f"{here}.purpose", ("reference", "smoke"))
        if entry["catalogueComparable"] is not (entry["purpose"] == "reference"):
            fail(f"{here}.catalogueComparable", "only reference profiles are comparable")
        _sha256(entry["workloadSha256"], f"{here}.workloadSha256")
        _integer(entry["referenceCwu"], f"{here}.referenceCwu", 1)
        _reference(entry["runtime"], f"{here}.runtime")
        if entry["path"] != f"profiles/{entry['id']}/{entry['version']}/manifest.json":
            fail(f"{here}.path", "must be the manifest's path in the repository")
        bundle = _object(entry["bundle"], f"{here}.bundle", ("name", "bytes", "sha256"))
        if bundle["name"] != f"{entry['id']}-{entry['version']}.tar.gz":
            fail(f"{here}.bundle.name", "must be <id>-<version>.tar.gz")
        _integer(bundle["bytes"], f"{here}.bundle.bytes", 1)
        _sha256(bundle["sha256"], f"{here}.bundle.sha256")
        key = (entry["id"], entry["version"])
        if key in seen:
            fail(here, "profile version listed twice")
        seen.add(key)
    return metadata


def read_bundle(data: bytes, where):
    """The files of a bundle, refusing anything a bundle never contains."""
    files = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            for member in archive.getmembers():
                name = member.name
                parts = name.split("/")
                if not member.isreg() or name.startswith("/") or ".." in parts \
                        or "" in parts or len(parts) not in (2, 3):
                    fail(where, f"unsafe or unexpected entry {name!r}")
                if len(parts) == 3 and parts[1] not in PROFILE_DIRECTORIES:
                    fail(where, f"unexpected entry {name!r}")
                files[name] = archive.extractfile(member).read()
    except (tarfile.TarError, OSError, EOFError):
        fail(where, "is not a readable tar.gz bundle")
    return files


def verify_bundle(entry, data: bytes, where):
    """Check one bundle's bytes against its release entry and its manifest."""
    if len(data) != entry["bundle"]["bytes"] or file_digest(data) != entry["bundle"]["sha256"]:
        fail(where, "bundle digest mismatch")
    prefix = f"{entry['id']}-{entry['version']}"
    files = read_bundle(data, where)
    if any(not name.startswith(prefix + "/") for name in files):
        fail(where, f"entries must be under {prefix}/")
    try:
        manifest = validate_manifest(load_json(files.pop(f"{prefix}/manifest.json", b"")),
                                     f"{where}:manifest.json")
        runtime = validate_runtime(load_json(files.pop(f"{prefix}/runtime.json", b"")),
                                   f"{where}:runtime.json")
    except CanonicalError as ex:
        fail(where, str(ex))
    if manifest_digest(manifest) != entry["sha256"]:
        fail(where, "manifest digest mismatch")
    if manifest["profile"]["id"] != entry["id"] or manifest["profile"]["version"] != entry["version"]:
        fail(where, "manifest names another profile version")
    if digest(runtime) != manifest["runtime"]["sha256"] or manifest["runtime"] != entry["runtime"]:
        fail(where, "runtime digest mismatch")
    if manifest["workload"]["sha256"] != entry["workloadSha256"]:
        fail(where, "workload digest mismatch")
    if manifest["work"]["referenceCwu"] != entry["referenceCwu"] \
            or manifest["allocation"] != entry["allocation"]:
        fail(where, "reference work or allocation differs from the release entry")
    expected = {}
    for directory, records in (("workload", manifest["workload"]["files"]),
                               ("fixtures", manifest["inputs"]),
                               ("expected", manifest["outputs"])):
        for record in records:
            expected[f"{prefix}/{directory}/{record['name']}"] = record
    if set(files) != set(expected):
        fail(where, "bundle files differ from the manifest")
    for name, record in expected.items():
        if len(files[name]) != record["bytes"] or file_digest(files[name]) != record["sha256"]:
            fail(where, f"{name} digest mismatch")
    if fileset_digest(manifest["workload"]["files"]) != manifest["workload"]["sha256"]:
        fail(where, "workload digest mismatch")
    return manifest


def verify_release(metadata, bundles_dir: Path, *, git_root: Path | None = None):
    validate_release(metadata)
    for entry in metadata["profiles"]:
        path = Path(bundles_dir) / entry["bundle"]["name"]
        where = entry["bundle"]["name"]
        if not path.is_file() or path.is_symlink():
            fail(where, "bundle file is missing")
        verify_bundle(entry, path.read_bytes(), where)
        if git_root is not None:
            verify_git(entry, metadata["commit"], git_root)
    return metadata


def verify_git(entry, commit, root: Path):
    """The manifest at the release commit has the released digest."""
    spec = f"{commit}:{entry['path']}"
    try:
        shown = subprocess.run(["git", "-C", str(root), "show", spec],
                               capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        fail(entry["path"], f"not found at commit {commit}")
    try:
        manifest = load_json(shown)
    except CanonicalError as ex:
        fail(entry["path"], str(ex))
    if manifest_digest(manifest) != entry["sha256"]:
        fail(entry["path"], f"differs at commit {commit} from the released digest")
