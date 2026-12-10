"""The workloads reproduce their reference outputs, and fixtures their sources."""

import json
import os
import unittest

from compute_benchmark.fixtures import FIXTURES
from compute_benchmark.local_run import run
from compute_benchmark.manifest import ValidationError, comparable, load_repository
from helpers import REFERENCE, ROOT, SMOKE, RepositoryCopy


class ReferenceOutputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.profiles = load_repository(ROOT)

    def test_the_smoke_profile_reproduces_its_output(self):
        result = run(self.profiles[SMOKE])
        self.assertEqual(list(result.outputs), ["result.json"])

    @unittest.skipIf(os.environ.get("COMPUTE_BENCHMARK_QUICK"), "quick run")
    def test_the_reference_profile_reproduces_its_output(self):
        result = run(self.profiles[REFERENCE])
        self.assertEqual(list(result.outputs), ["result.json"])

    def test_the_smoke_run_is_a_prefix_of_the_reference_run(self):
        smoke = json.loads((ROOT / "profiles/cpu-hash-chain-smoke/1/expected/result.json").read_text())
        reference = json.loads((ROOT / "profiles/cpu-hash-chain/1/expected/result.json").read_text())
        self.assertEqual(reference["checkpoints"][:2], smoke["checkpoints"])
        self.assertEqual(len(reference["checkpoints"]), 32)
        self.assertEqual(reference["final"], reference["checkpoints"][-1])

    def test_the_reference_work_matches_the_arguments(self):
        for profile in self.profiles.values():
            arguments = profile.manifest["workload"]["arguments"]
            self.assertEqual(arguments[:2], ["--units", str(profile.manifest["work"]["referenceCwu"])])

    def test_only_the_reference_profile_is_catalogue_comparable(self):
        self.assertTrue(comparable(self.profiles[REFERENCE]))
        self.assertFalse(comparable(self.profiles[SMOKE]))

    def test_fixtures_are_reproduced_by_their_generators(self):
        for (profile, version, name), generate in FIXTURES.items():
            path = ROOT / "profiles" / profile / version / "fixtures" / name
            self.assertEqual(path.read_bytes(), generate(), str(path))


class WrongOutputs(RepositoryCopy):
    def test_an_output_that_differs_from_the_reference_fails(self):
        path = self.profile_dir() / "workload" / "hash_chain.py"
        path.write_text(path.read_text().replace('"final": state.hex()', '"final": "changed"'))
        # Seal the changed workload as if it were new, keeping the old outputs.
        from compute_benchmark.authoring import seal
        registry = json.loads((self.root / "registry.json").read_text())
        registry["profiles"] = [e for e in registry["profiles"] if e["id"] != SMOKE[0]]
        (self.root / "registry.json").write_text(json.dumps(registry))
        profile = seal(self.root, *SMOKE)
        with self.assertRaisesRegex(ValidationError, "differs from the reference output"):
            run(profile)


if __name__ == "__main__":
    unittest.main()
