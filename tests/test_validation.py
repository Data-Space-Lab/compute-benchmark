"""Unknown fields, unsafe paths, digest mismatches, mutable references, invalid
allocations, missing validation and non-positive reference work all fail."""

import copy
import json
import os
import unittest

from compute_benchmark.canonical import CanonicalError, load_json
from compute_benchmark.manifest import (
    ValidationError,
    load_repository,
    validate_manifest,
)
from helpers import ROOT, SMOKE, RepositoryCopy


class ManifestRules(unittest.TestCase):
    def setUp(self):
        self.valid = json.loads((ROOT / "profiles/cpu-hash-chain-smoke/1/manifest.json").read_text())

    def refused(self, change, message):
        manifest = copy.deepcopy(self.valid)
        change(manifest)
        with self.assertRaisesRegex(ValidationError, message):
            validate_manifest(manifest)

    def test_the_committed_manifest_is_valid(self):
        validate_manifest(copy.deepcopy(self.valid))

    def test_unknown_fields_fail_at_every_level(self):
        self.refused(lambda m: m.update(extra=1), r"unknown field\(s\) extra")
        self.refused(lambda m: m["profile"].update(owner="x"), r"profile: unknown field")
        self.refused(lambda m: m["allocation"].update(partition="cpu"), r"allocation: unknown")
        self.refused(lambda m: m["inputs"][0].update(url="https://x"), r"inputs\[0\]: unknown")
        self.refused(lambda m: m["workload"]["files"][0].update(mode=493), r"files\[0\]: unknown")

    def test_missing_fields_fail(self):
        self.refused(lambda m: m.pop("characteristics"), r"missing field\(s\) characteristics")
        self.refused(lambda m: m["work"].pop("definition"), r"work: missing field")

    def test_unsafe_paths_fail(self):
        for name in ("../escape.py", "/etc/passwd", "dir/file.py", ".hidden", "a\\b", "..",
                     "with space.py"):
            self.refused(lambda m, n=name: m["workload"].update(entrypoint=n), r"workload\.entrypoint")
            self.refused(lambda m, n=name: m["inputs"][0].update(name=n), r"inputs\[0\]\.name")
            self.refused(lambda m, n=name: m["outputs"][0].update(name=n), r"outputs\[0\]\.name")
        self.refused(lambda m: m["inputs"][0].update(slot="1seed"), r"inputs\[0\]\.slot")

    def test_the_entrypoint_must_be_a_workload_file(self):
        self.refused(lambda m: m["workload"].update(entrypoint="other.py"),
                     r"must name one of the workload files")

    def test_workload_digest_must_match_its_files(self):
        self.refused(lambda m: m["workload"]["files"][0].update(bytes=1),
                     r"workload\.sha256: does not match")
        self.refused(lambda m: m["workload"].update(sha256="0" * 64), r"does not match")
        self.refused(lambda m: m["workload"].update(sha256="ABC"), r"lowercase SHA-256")

    def test_mutable_only_references_fail(self):
        self.refused(lambda m: m["runtime"].pop("sha256"), r"mutable reference")
        self.refused(lambda m: m["runtime"].update(version="latest"), r"runtime\.version")

    def test_invalid_allocations_fail(self):
        self.refused(lambda m: m["allocation"].update(cpus=0), r"allocation\.cpus")
        self.refused(lambda m: m["allocation"].update(cpus=True), r"allocation\.cpus")
        self.refused(lambda m: m["allocation"].update(nodes=2), r"allocation\.nodes")
        self.refused(lambda m: m["allocation"].update(memoryMiB=32), r"peak memory")
        self.refused(lambda m: m["allocation"].update(gpus=1), r"GPUs are allocated")
        self.refused(lambda m: m["allocation"].update(walltimeSeconds=59), r"walltimeSeconds")
        self.refused(lambda m: m["characteristics"].update(threads=2), r"smaller than the workload")

    def test_missing_validation_fails(self):
        self.refused(lambda m: m.pop("validation"), r"missing field\(s\) validation")
        self.refused(lambda m: m.update(validation={}), r"validation: is required")
        self.refused(lambda m: m.update(validation=None), r"validation: is required")
        self.refused(lambda m: m["validation"].update(outputs=[]), r"every expected output")
        self.refused(lambda m: m["validation"].update(method="looks-plausible"),
                     r"validation\.method")
        self.refused(lambda m: m.update(outputs=[]), r"must list the expected outputs")

    def test_zero_or_negative_reference_work_fails(self):
        for value in (0, -1, True, "32"):
            self.refused(lambda m, v=value: m["work"].update(referenceCwu=v), r"referenceCwu")

    def test_fixtures_must_be_redistributable(self):
        self.refused(lambda m: m["inputs"][0].update(redistributable=False), r"redistributable")

    def test_json_is_parsed_strictly(self):
        with self.assertRaisesRegex(CanonicalError, "duplicate key"):
            load_json(b'{"a": 1, "a": 2}')
        with self.assertRaisesRegex(CanonicalError, "floating-point"):
            load_json(b'{"a": 1.5}')
        with self.assertRaisesRegex(CanonicalError, "NaN"):
            load_json(b'{"a": NaN}')


class RepositoryRules(RepositoryCopy):
    def test_the_repository_is_valid(self):
        _, runtimes, profiles = load_repository(self.root)
        self.assertEqual(sorted(profiles), [
            ("cpu-hash-chain", "1"), ("cpu-hash-chain", "2"),
            ("cpu-hash-chain-smoke", "1"), ("cpu-hash-chain-smoke", "2"),
            ("gpu-int32-lcg", "1"), ("gpu-int32-lcg-smoke", "1")])
        self.assertEqual(sorted(runtimes), [("dil-native-python3", "1"),
                                            ("dil-native-python3-cuda", "1")])

    def test_gpu_profiles_and_only_they_pin_an_accelerator_runtime(self):
        gpu = ("gpu-int32-lcg-smoke", "1")
        manifest = self.manifest(gpu)
        cpu_runtime = self.manifest()["runtime"]
        manifest["runtime"] = cpu_runtime
        self.write_manifest(manifest, gpu)
        with self.assertRaisesRegex(ValidationError, "only a gpu profile, pins a runtime with"):
            load_repository(self.root)

    def test_accelerator_fields_are_strict(self):
        from compute_benchmark.manifest import validate_runtime
        path = self.root / "runtimes/dil-native-python3-cuda/1/runtime.json"
        runtime = json.loads(path.read_text())
        validate_runtime(runtime)
        for change, message in (
                (lambda a: a.update(ptxTarget="sm_80"), "minimum compute capability's target"),
                (lambda a: a.update(vendor="amd"), "vendor"),
                (lambda a: a.update(driverLibrary="/usr/lib/libcuda.so"), "driverLibrary"),
                (lambda a: a.update(extra=1), "unknown field"),
                (lambda a: a.pop("ptxIsa"), "missing field")):
            changed = copy.deepcopy(runtime)
            change(changed["accelerator"])
            with self.assertRaisesRegex(ValidationError, message):
                validate_runtime(changed)

    def test_changed_workload_bytes_fail(self):
        path = self.profile_dir() / "workload" / "hash_chain.py"
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValidationError, r"has \d+ bytes, declared"):
            load_repository(self.root)
        path.write_bytes(original[:-1] + b"#")
        with self.assertRaisesRegex(ValidationError, "hash_chain.py digest mismatch"):
            load_repository(self.root)

    def test_changed_fixture_or_expected_output_fails(self):
        for directory, name in (("fixtures", "seed.bin"), ("expected", "result.json")):
            with self.subTest(directory):
                path = self.profile_dir() / directory / name
                original = path.read_bytes()
                path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
                with self.assertRaisesRegex(ValidationError, f"{name} digest mismatch"):
                    load_repository(self.root)
                path.write_bytes(original)

    def test_runtime_digest_mismatch_fails(self):
        path = self.root / "runtimes/dil-native-python3/1/runtime.json"
        runtime = json.loads(path.read_text())
        runtime["minimumVersion"] = "3.10"
        path.write_text(json.dumps(runtime))
        with self.assertRaisesRegex(ValidationError, "digest mismatch with the runtime"):
            load_repository(self.root)

    def test_undeclared_files_links_and_directories_fail(self):
        workload = self.profile_dir() / "workload"
        (workload / "extra.py").write_text("")
        with self.assertRaisesRegex(ValidationError, "undeclared workload file"):
            load_repository(self.root)
        (workload / "extra.py").unlink()
        os.symlink("/etc/hosts", workload / "link.py")
        with self.assertRaisesRegex(ValidationError, "symbolic links are not allowed"):
            load_repository(self.root)
        (workload / "link.py").unlink()
        (workload / "sub").mkdir()
        with self.assertRaisesRegex(ValidationError, "no subdirectories"):
            load_repository(self.root)
        (workload / "sub").rmdir()
        (self.profile_dir() / "notes.txt").write_text("")
        with self.assertRaisesRegex(ValidationError, "unexpected entry"):
            load_repository(self.root)

    def test_a_registered_version_cannot_change(self):
        manifest = self.manifest()
        manifest["profile"]["description"] += " Edited."
        self.write_manifest(manifest)
        with self.assertRaisesRegex(ValidationError, "changed after it was registered"):
            load_repository(self.root)

    def test_a_new_version_must_be_registered_and_none_removed(self):
        registry = json.loads((self.root / "registry.json").read_text())
        registry["profiles"] = [e for e in registry["profiles"] if e["id"] != SMOKE[0]]
        (self.root / "registry.json").write_text(json.dumps(registry))
        with self.assertRaisesRegex(ValidationError, "not listed in registry.json"):
            load_repository(self.root)
        registry["profiles"].append({"id": "gone", "version": "1", "purpose": "smoke",
                                     "sha256": "0" * 64})
        (self.root / "registry.json").write_text(json.dumps(registry))
        with self.assertRaisesRegex(ValidationError, "not listed|is missing"):
            load_repository(self.root)

    def test_the_directory_must_match_the_manifest(self):
        os.rename(self.profile_dir(), self.profile_dir().parent / "9")
        with self.assertRaisesRegex(ValidationError, "directory must be profiles/<id>/<version>"):
            load_repository(self.root)


if __name__ == "__main__":
    unittest.main()
