"""Command line: python -m compute_benchmark <command> ...

Every command works offline from a checkout (or, for verify-release, from
the release assets alone).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import authoring
from .bundle import build_bundle, bundle_name
from .canonical import CanonicalError, load_json
from .local_run import run
from .manifest import ValidationError, comparable, load_repository
from .release import release_metadata, verify_release


def _root(args):
    return Path(args.root).resolve()


def cmd_validate(args):
    _, runtimes, profiles = load_repository(_root(args))
    print(f"OK: {len(runtimes)} runtime(s), {len(profiles)} profile version(s)")
    for (pid, version), profile in sorted(profiles.items()):
        label = "catalogue-comparable" if comparable(profile) else "smoke test only"
        print(f"  {pid} v{version}  {profile.sha256}  ({label})")


def _profile(args):
    _, _, profiles = load_repository(_root(args))
    profile = profiles.get((args.profile, args.version))
    if profile is None:
        raise ValidationError(f"no profile {args.profile} version {args.version}")
    return profile


def cmd_run(args):
    profile = _profile(args)
    result = run(profile, keep=args.keep)
    cwu = profile.manifest["work"]["referenceCwu"]
    print(f"OK: {profile.id} v{profile.version} outputs match the reference "
          f"({', '.join(sorted(result.outputs))})")
    print(f"  {cwu} CWU in {result.elapsed_seconds:.2f} s "
          f"(local, informational: {result.cwu_per_second(cwu):.3f} CWU/s)")


def cmd_build(args):
    _, _, profiles = load_repository(_root(args))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for _, profile in sorted(profiles.items()):
        (out / bundle_name(profile)).write_bytes(build_bundle(profile))
        print(f"wrote {out / bundle_name(profile)}")


def cmd_release(args):
    registry, _, profiles = load_repository(_root(args))
    metadata, bundles = release_metadata(registry, profiles, tag=args.tag, commit=args.commit)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in bundles.items():
        (out / name).write_bytes(data)
    (out / "release.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"wrote {out / 'release.json'} and {len(bundles)} bundle(s)")


def cmd_verify_release(args):
    path = Path(args.metadata)
    try:
        metadata = load_json(path.read_bytes())
    except CanonicalError as ex:
        raise ValidationError(f"{path}: {ex}") from None
    bundles = Path(args.bundles) if args.bundles else path.parent
    verify_release(metadata, bundles, git_root=Path(args.git) if args.git else None)
    print(f"OK: release {metadata['tag']} at {metadata['commit']}")
    for entry in metadata["profiles"]:
        print(f"  {entry['id']} v{entry['version']}  {entry['bundle']['name']}  "
              f"{entry['bundle']['sha256']}")


def cmd_seal(args):
    profile = authoring.seal(_root(args), args.profile, args.version, outputs=args.outputs)
    print(f"sealed {profile.id} v{profile.version}: {profile.sha256}")


def cmd_register(args):
    profile = authoring.register(_root(args), args.profile, args.version)
    print(f"registered {profile.id} v{profile.version}: {profile.sha256}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m compute_benchmark")
    parser.add_argument("--root", default=".", help="repository checkout (default: .)")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("validate", help="validate every runtime, profile and the registry")
    for name, help_text in (("run", "run a profile locally and check its outputs"),
                            ("seal", "fill in a new profile version's file digests"),
                            ("register", "add a sealed profile version to registry.json")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("profile")
        command.add_argument("version")
        if name == "run":
            command.add_argument("--keep", help="keep the job directory here")
        if name == "seal":
            command.add_argument("--outputs", action="store_true",
                                 help="run the workload and store its outputs as expected")
    build = commands.add_parser("build", help="build reproducible bundles")
    build.add_argument("--out", default="dist")
    release = commands.add_parser("release", help="build bundles and release.json")
    release.add_argument("--tag", required=True)
    release.add_argument("--commit", required=True, help="full 40-character commit SHA")
    release.add_argument("--out", default="dist")
    verify = commands.add_parser("verify-release", help="verify a release's assets")
    verify.add_argument("metadata", help="path to release.json")
    verify.add_argument("--bundles", help="directory of the bundles (default: beside it)")
    verify.add_argument("--git", help="also check manifests at the commit in this clone")

    args = parser.parse_args(argv)
    handler = {
        "validate": cmd_validate, "run": cmd_run, "build": cmd_build, "release": cmd_release,
        "verify-release": cmd_verify_release, "seal": cmd_seal, "register": cmd_register,
    }[args.command]
    try:
        handler(args)
    except ValidationError as ex:
        print(f"error: {ex}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
