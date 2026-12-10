import json
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = ("cpu-hash-chain", "1")
SMOKE = ("cpu-hash-chain-smoke", "1")


class RepositoryCopy(unittest.TestCase):
    """A writable copy of the repository's definitions for each test."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="compute-benchmark-test-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        for name in ("registry.json",):
            shutil.copyfile(ROOT / name, self.root / name)
        for name in ("runtimes", "profiles"):
            shutil.copytree(ROOT / name, self.root / name)

    def profile_dir(self, key=SMOKE):
        return self.root / "profiles" / key[0] / key[1]

    def manifest(self, key=SMOKE):
        return json.loads((self.profile_dir(key) / "manifest.json").read_text())

    def write_manifest(self, manifest, key=SMOKE):
        (self.profile_dir(key) / "manifest.json").write_text(json.dumps(manifest, indent=2))
