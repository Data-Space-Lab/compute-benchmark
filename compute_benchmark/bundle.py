"""Reproducible release bundles.

A bundle is a gzip-compressed tar archive of one profile version:

    <id>-<version>/manifest.json
    <id>-<version>/runtime.json          the pinned runtime definition
    <id>-<version>/workload/<files>
    <id>-<version>/fixtures/<files>
    <id>-<version>/expected/<files>

Entries are sorted, owned by 0:0 with empty owner names, have mtime 0 and
fixed modes (0755 for the entry point, 0644 otherwise), and the gzip header
carries no name or time. The same profile version therefore always gives the
same bytes and the same SHA-256, whoever builds it and whenever.
"""

from __future__ import annotations

import gzip
import io
import tarfile

from .canonical import canonical_json, file_digest
from .manifest import PROFILE_DIRECTORIES, Profile


def bundle_name(profile: Profile) -> str:
    return f"{profile.id}-{profile.version}.tar.gz"


def _entries(profile: Profile):
    prefix = f"{profile.id}-{profile.version}"
    yield f"{prefix}/manifest.json", canonical_json(profile.manifest) + b"\n", 0o644
    yield f"{prefix}/runtime.json", canonical_json(profile.runtime) + b"\n", 0o644
    entrypoint = profile.manifest["workload"]["entrypoint"]
    for directory in PROFILE_DIRECTORIES:
        path = profile.directory / directory
        if not path.is_dir():
            continue
        for file in sorted(path.iterdir(), key=lambda p: p.name):
            mode = 0o755 if directory == "workload" and file.name == entrypoint else 0o644
            yield f"{prefix}/{directory}/{file.name}", file.read_bytes(), mode


def build_bundle(profile: Profile) -> bytes:
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name, data, mode in sorted(_entries(profile)):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = mode
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.type = tarfile.REGTYPE
            archive.addfile(info, io.BytesIO(data))
    compressed = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=compressed, mtime=0,
                       compresslevel=9) as stream:
        stream.write(raw.getvalue())
    return compressed.getvalue()


def bundle_record(profile: Profile, data: bytes) -> dict:
    return {"name": bundle_name(profile), "bytes": len(data), "sha256": file_digest(data)}
