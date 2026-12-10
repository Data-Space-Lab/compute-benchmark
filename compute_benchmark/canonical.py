"""Canonical JSON and SHA-256 digests.

Manifests and runtime definitions hold only objects, arrays, strings,
integers, booleans and null, with ASCII keys. For that subset the output of
``canonical_json`` is identical to RFC 8785 (JSON Canonicalization Scheme),
which DIL-Connector-source uses for its content digests, so both compute the
same digest for the same document.
"""

from __future__ import annotations

import hashlib
import json
import re

SHA256 = re.compile(r"^[a-f0-9]{64}$")


class CanonicalError(ValueError):
    """The value is outside the canonical JSON subset."""


def _check(value, path="$"):
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, int):
        if abs(value) > 2**53 - 1:
            raise CanonicalError(f"{path}: integer outside the interoperable range")
        return
    if isinstance(value, float):
        raise CanonicalError(f"{path}: floating-point numbers are not allowed")
    if isinstance(value, list):
        for n, item in enumerate(value):
            _check(item, f"{path}[{n}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or not key.isascii():
                raise CanonicalError(f"{path}: keys must be ASCII strings")
            _check(item, f"{path}.{key}")
        return
    raise CanonicalError(f"{path}: unsupported JSON value")


def canonical_json(value) -> bytes:
    _check(value)
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def digest(value) -> str:
    """SHA-256 of the canonical JSON form of ``value``."""
    return hashlib.sha256(canonical_json(value)).hexdigest()


def file_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fileset_digest(entries) -> str:
    """The digest of a set of files: canonical JSON of their sorted records.

    ``entries`` are ``{"name", "bytes", "sha256"}`` records. Order is not
    significant; names are unique.
    """
    records = sorted(
        ({"name": e["name"], "bytes": e["bytes"], "sha256": e["sha256"]} for e in entries),
        key=lambda e: e["name"],
    )
    return digest(records)


def load_json(data: bytes):
    """Parse JSON strictly: duplicate keys, NaN and floats are rejected."""

    def pairs(items):
        result = {}
        for key, item in items:
            if key in result:
                raise CanonicalError(f"duplicate key {key!r}")
            result[key] = item
        return result

    def no_constant(name):
        raise CanonicalError(f"{name} is not allowed")

    def no_float(text):
        raise CanonicalError("floating-point numbers are not allowed")

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise CanonicalError("not UTF-8") from None
    try:
        return json.loads(
            text, object_pairs_hook=pairs, parse_constant=no_constant, parse_float=no_float
        )
    except json.JSONDecodeError as ex:
        raise CanonicalError(f"invalid JSON: {ex.msg} at line {ex.lineno}") from None
