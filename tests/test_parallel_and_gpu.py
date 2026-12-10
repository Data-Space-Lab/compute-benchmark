"""CPU profiles run on at least 5 CPUs in parallel; the GPU profiles' reference
outputs are exactly what their kernel computes."""

import json
import os
import re
import sys
import unittest
from pathlib import Path

from compute_benchmark.gpu_reference import expected_result, final_states, load_workload
from compute_benchmark.local_run import run
from compute_benchmark.manifest import ValidationError, load_repository
from helpers import ROOT

CPU_V2 = ("cpu-hash-chain", "2")
CPU_V2_SMOKE = ("cpu-hash-chain-smoke", "2")
GPU = ("gpu-int32-lcg", "1")
GPU_SMOKE = ("gpu-int32-lcg-smoke", "1")


class ParallelCpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.profiles = load_repository(ROOT)

    def latest(self, pid):
        version = max((int(v) for (i, v) in self.profiles if i == pid))
        return self.profiles[(pid, str(version))]

    def test_the_current_cpu_profiles_use_at_least_five_cpus_in_parallel(self):
        for pid in ("cpu-hash-chain", "cpu-hash-chain-smoke"):
            profile = self.latest(pid)
            manifest = profile.manifest
            arguments = manifest["workload"]["arguments"]
            workers = int(arguments[arguments.index("--workers") + 1])
            self.assertGreaterEqual(manifest["allocation"]["cpus"], 5, pid)
            self.assertEqual(workers, manifest["allocation"]["cpus"], pid)
            self.assertEqual(manifest["characteristics"]["threads"], workers, pid)
            self.assertEqual(int(arguments[1]) % workers, 0, pid)

    def test_the_parallel_smoke_profile_reproduces_its_output(self):
        run(self.profiles[CPU_V2_SMOKE])
        result = json.loads((ROOT / "profiles/cpu-hash-chain-smoke/2/expected/result.json").read_text())
        self.assertEqual((result["workers"], len(result["chains"])), (8, 8))
        self.assertEqual(len(set(c[0] for c in result["chains"])), 8)

    @unittest.skipIf(os.environ.get("COMPUTE_BENCHMARK_QUICK"), "quick run")
    def test_the_parallel_reference_profile_reproduces_its_output(self):
        run(self.profiles[CPU_V2])

    def test_the_smoke_chains_are_prefixes_of_the_reference_chains(self):
        smoke = json.loads((ROOT / "profiles/cpu-hash-chain-smoke/2/expected/result.json").read_text())
        reference = json.loads((ROOT / "profiles/cpu-hash-chain/2/expected/result.json").read_text())
        for short, long in zip(smoke["chains"], reference["chains"]):
            self.assertEqual(long[:1], short)
            self.assertEqual(len(long), 32)


class GpuKernel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.runtimes, cls.profiles = load_repository(ROOT)
        cls.workload = load_workload(ROOT / "profiles/gpu-int32-lcg/1/workload/gpu_lcg.py")

    def test_the_reference_outputs_are_the_kernels_exact_result(self):
        for key in (GPU, GPU_SMOKE):
            directory = ROOT / "profiles" / key[0] / key[1]
            self.assertEqual((directory / "expected/result.json").read_bytes(),
                             expected_result(directory), key)

    def test_the_model_matches_step_by_step_chains(self):
        w = self.workload
        seed = (ROOT / "profiles/gpu-int32-lcg-smoke/1/fixtures/seed.bin").read_bytes()
        start, final = w.initial_states(seed), final_states(w, seed, 1)
        for t in (0, 12345, w.THREADS - 1):
            for s in range(w.STREAMS):
                x = start[t * w.STREAMS + s]
                for _ in range(w.STEPS_PER_UNIT):
                    x = (w.MULTIPLIERS[s] * x + w.INCREMENTS[s]) & w.MASK
                self.assertEqual(x, final[t * w.STREAMS + s])

    def test_the_ptx_is_the_modelled_kernel_for_sm_70(self):
        w, ptx = self.workload, self.workload.PTX
        self.assertIn(".version 6.0", ptx)
        self.assertIn(".target sm_70", ptx)
        constants = [int(c) for c in re.findall(r"mov\.u32 %r1[0-7], (\d+);", ptx)]
        self.assertEqual(constants, [*w.MULTIPLIERS, *w.INCREMENTS])
        for a, c in zip(w.MULTIPLIERS, w.INCREMENTS):
            self.assertEqual((a % 4, c % 2), (1, 1))  # full period modulo 2**32
        loop = ptx.split("LOOP:")[1].split("DONE:")[0]
        for register, a, c in (("%r6", "%r10", "%r14"), ("%r7", "%r11", "%r15"),
                               ("%r8", "%r12", "%r16"), ("%r9", "%r13", "%r17")):
            self.assertEqual(loop.count(f"mad.lo.u32 {register}, {register}, {a}, {c};"), w.UNROLL)
        self.assertEqual(loop.count("mad.lo.u32"), w.STREAMS * w.UNROLL)
        self.assertEqual(w.STEPS_PER_UNIT % w.UNROLL, 0)
        self.assertEqual(w.BLOCKS * w.THREADS_PER_BLOCK, w.THREADS)

    def test_gpu_profiles_pin_the_v100_runtime(self):
        for key in (GPU, GPU_SMOKE):
            manifest = self.profiles[key].manifest
            runtime = self.runtimes[(manifest["runtime"]["id"], manifest["runtime"]["version"])]
            self.assertEqual(runtime["accelerator"]["minimumComputeCapability"], "7.0")
            self.assertEqual(runtime["accelerator"]["ptxTarget"], "sm_70")
            self.assertEqual(manifest["allocation"]["gpus"], 1)

    @unittest.skipIf(sys.platform.startswith("linux") and Path("/dev/nvidiactl").exists(),
                     "this machine has an NVIDIA GPU")
    def test_without_a_gpu_the_run_fails_clearly(self):
        with self.assertRaisesRegex(ValidationError, "libcuda.so.1|no NVIDIA GPU"):
            run(self.profiles[GPU_SMOKE])


if __name__ == "__main__":
    unittest.main()
