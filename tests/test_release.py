"""Bundles and release metadata are reproducible and verifiable on their own."""

import copy
import gzip
import io
import json
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path

from compute_benchmark.bundle import build_bundle
from compute_benchmark.manifest import ValidationError, load_repository
from compute_benchmark.release import release_metadata, validate_release, verify_release
from helpers import ROOT, SMOKE

COMMIT = "0123456789abcdef0123456789abcdef01234567"


class Release(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry, _, cls.profiles = load_repository(ROOT)

    def setUp(self):
        self.out = Path(tempfile.mkdtemp(prefix="compute-benchmark-release-"))
        self.addCleanup(shutil.rmtree, self.out, ignore_errors=True)

    def release(self, tag="v1", commit=COMMIT):
        metadata, bundles = release_metadata(self.registry, self.profiles, tag=tag, commit=commit)
        for name, data in bundles.items():
            (self.out / name).write_bytes(data)
        return metadata

    def test_bundles_and_metadata_are_reproducible(self):
        first, first_bundles = release_metadata(self.registry, self.profiles, tag="v1", commit=COMMIT)
        second, second_bundles = release_metadata(self.registry, self.profiles, tag="v1", commit=COMMIT)
        self.assertEqual(first, second)
        self.assertEqual(first_bundles, second_bundles)
        self.assertEqual(build_bundle(self.profiles[SMOKE]), build_bundle(self.profiles[SMOKE]))

    def test_bundles_carry_no_time_or_owner(self):
        data = build_bundle(self.profiles[SMOKE])
        self.assertEqual(data[4:8], b"\x00\x00\x00\x00")  # gzip MTIME
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            members = archive.getmembers()
        self.assertEqual([m.name for m in members], sorted(m.name for m in members))
        for member in members:
            self.assertEqual((member.mtime, member.uid, member.gid, member.uname, member.gname),
                             (0, 0, 0, "", ""))
        modes = {m.name.split("/", 1)[1]: m.mode for m in members}
        self.assertEqual(modes["workload/hash_chain.py"], 0o755)
        self.assertEqual(modes["manifest.json"], 0o644)

    def test_the_metadata_pins_commit_tag_and_digests(self):
        metadata = self.release()
        self.assertEqual(metadata["repository"], "https://github.com/Data-Space-Lab/compute-benchmark")
        self.assertEqual(metadata["releaseUrl"],
                         "https://github.com/Data-Space-Lab/compute-benchmark/releases/tag/v1")
        smoke = next(e for e in metadata["profiles"] if e["id"] == SMOKE[0])
        self.assertEqual(smoke["sha256"], self.profiles[SMOKE].sha256)
        self.assertFalse(smoke["catalogueComparable"])
        verify_release(metadata, self.out)

    def test_a_release_needs_the_exact_commit(self):
        for commit in ("main", "0123456", COMMIT.upper(), None):
            with self.assertRaisesRegex(ValidationError, "40-character"):
                release_metadata(self.registry, self.profiles, tag="v1", commit=commit)
        metadata = self.release()
        tag_only = {k: v for k, v in metadata.items() if k != "commit"}
        with self.assertRaisesRegex(ValidationError, "only a tag, which is mutable"):
            validate_release(tag_only)
        with self.assertRaisesRegex(ValidationError, "tag"):
            release_metadata(self.registry, self.profiles, tag="latest", commit=COMMIT)

    def test_tampered_bundles_and_metadata_fail(self):
        metadata = self.release()
        smoke = next(e for e in metadata["profiles"] if e["id"] == SMOKE[0])
        path = self.out / smoke["bundle"]["name"]
        original = path.read_bytes()
        path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        with self.assertRaisesRegex(ValidationError, "bundle digest mismatch"):
            verify_release(metadata, self.out)
        path.write_bytes(original)

        changed = copy.deepcopy(metadata)
        next(e for e in changed["profiles"] if e["id"] == SMOKE[0])["referenceCwu"] = 3
        with self.assertRaisesRegex(ValidationError, "reference work or allocation"):
            verify_release(changed, self.out)
        changed = copy.deepcopy(metadata)
        changed["profiles"][0]["unexpected"] = True
        with self.assertRaisesRegex(ValidationError, "unknown field"):
            verify_release(changed, self.out)

    def test_a_bundle_with_unsafe_entries_fails(self):
        metadata = self.release()
        smoke = next(e for e in metadata["profiles"] if e["id"] == SMOKE[0])
        raw = io.BytesIO()
        with tarfile.open(fileobj=raw, mode="w") as archive:
            info = tarfile.TarInfo("cpu-hash-chain-smoke-1/../../evil")
            info.size = 0
            archive.addfile(info, io.BytesIO(b""))
        data = gzip.compress(raw.getvalue())
        (self.out / smoke["bundle"]["name"]).write_bytes(data)
        import hashlib
        smoke["bundle"].update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        with self.assertRaisesRegex(ValidationError, "unsafe or unexpected entry"):
            verify_release(metadata, self.out)

    def test_the_command_line_releases_and_verifies_against_git(self):
        clone = self.out / "clone"
        shutil.copytree(ROOT, clone, ignore=shutil.ignore_patterns(".git", "dist", "__pycache__"))
        git = ["git", "-C", str(clone), "-c", "user.name=t", "-c", "user.email=t@example.org"]
        subprocess.run([*git, "init", "-q"], check=True)
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-q", "-m", "release"], check=True)
        commit = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True,
                                text=True).stdout.strip()
        dist = self.out / "dist"
        python = ["python3", "-m", "compute_benchmark", "--root", str(clone)]
        subprocess.run([*python, "release", "--tag", "v1", "--commit", commit, "--out", str(dist)],
                       check=True, cwd=ROOT, capture_output=True)
        verified = subprocess.run([*python, "verify-release", str(dist / "release.json"),
                                   "--git", str(clone)], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(verified.returncode, 0, verified.stderr)
        self.assertIn(f"at {commit}", verified.stdout)
        # A manifest that differs at the commit is caught.
        manifest = clone / "profiles/cpu-hash-chain-smoke/1/manifest.json"
        manifest.write_text(manifest.read_text().replace("Smoke test only", "Smoke test"))
        subprocess.run([*git, "commit", "-q", "-am", "edit"], check=True)
        metadata = json.loads((dist / "release.json").read_text())
        metadata["commit"] = subprocess.run([*git, "rev-parse", "HEAD"], check=True,
                                            capture_output=True, text=True).stdout.strip()
        with self.assertRaisesRegex(ValidationError, "differs at commit"):
            verify_release(metadata, dist, git_root=clone)


if __name__ == "__main__":
    unittest.main()
