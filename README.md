# compute-benchmark

Reference benchmark profiles for **Compute Work Units (CWU)**: the canonical,
versioned definitions, workloads, fixtures and reference outputs that compute
providers in the Data Innovation Lab (DIL) data space run to measure their
FirecREST/Slurm backends.

A **profile version** defines a fixed amount of work in CWU, the exact
workload bytes, their inputs, the runtime they need, the exact allocation and
the outputs a correct run must produce. A provider runs it on a backend, and
the measured CWU per second for that profile version and allocation can be
compared with other backends' measurements for the **same** profile version.
CWU of different profiles, or of different versions of one profile, are not
comparable.

[DIL-Connector-source](https://github.com/Data-Space-Lab/DIL-Connector-source)
integrates pinned releases of these profiles. It runs them through an existing
FirecREST backend and publishes the results in its DCAT compute offerings
(Data-Space-Lab/DIL-Connector-source#189). It never fetches anything from this
repository at run time: a deployment pins a release by commit and digests and
ships its bundles.

## Profiles

| Profile | Version | Purpose | Work | Allocation |
| --- | --- | --- | --- | --- |
| `cpu-hash-chain` | 2 | reference: comparable in catalogues | 256 CWU | 1 node, 8 CPUs, 1024 MiB, 0 GPUs, 900 s |
| `cpu-hash-chain-smoke` | 2 | smoke test only: never compared | 8 CWU | 1 node, 8 CPUs, 1024 MiB, 0 GPUs, 120 s |
| `gpu-int32-lcg` | 1 | reference: comparable in catalogues | 512 CWU | 1 node, 1 CPU, 2048 MiB, 1 GPU, 1800 s |
| `gpu-int32-lcg-smoke` | 1 | smoke test only: never compared | 2 CWU | 1 node, 1 CPU, 2048 MiB, 1 GPU, 300 s |
| `cpu-hash-chain` | 1 | reference, single CPU (superseded by version 2) | 32 CWU | 1 node, 1 CPU, 256 MiB, 0 GPUs, 900 s |
| `cpu-hash-chain-smoke` | 1 | smoke test only, single CPU | 2 CWU | 1 node, 1 CPU, 256 MiB, 0 GPUs, 120 s |

Each smoke profile is too short to measure a backend. It exists for CI and
for operators to check that a backend runs a benchmark from start to finish.

### CPU: `cpu-hash-chain`

One CWU is 2^20 chained SHA-256 digests of a 32-byte state.
- **Version 2** runs 8 worker processes in parallel, one per CPU, each with
  its own chain.
- **Version 1** runs one chain on one CPU. It stays published: a registered
  version never changes, and measurements made with it stay attached to it.

The workload is CPU-bound, with a working set of a few kilobytes, a 4 KiB input
and one small JSON output, so memory bandwidth and I/O play no part.

### GPU: `gpu-int32-lcg`

Measures the 32-bit integer multiply-add throughput of one NVIDIA GPU of
compute capability 7.0 or later: V100 and every newer GPU.
- **Work:** 1,048,576 GPU threads each advance four independent linear
  congruential chains. One CWU is one kernel launch of 2^18 steps per chain,
  2^40 multiply-adds in all.
- **What the node needs:** only the NVIDIA driver, through runtime
  `dil-native-python3-cuda`. The workload loads `libcuda.so.1` with Python's
  `ctypes` and gives the driver a PTX kernel (ISA 6.0, target `sm_70`) to
  compile at run time. No CUDA toolkit or Python package is needed.
- **Deterministic results:** integer arithmetic makes the result exact on every
  GPU. The reference outputs come from an exact CPU model of the kernel
  (`compute_benchmark/gpu_reference.py`), and each run also rechecks a sample
  of threads on the CPU.
- **Compilation check:** CI compiles the kernel with NVIDIA's `ptxas` for
  `sm_70`, `sm_80` and `sm_90`.

`registry.json` lists every published profile version with its manifest
digest. A registered version never changes and is never removed.

## Layout

```
registry.json                         published profile versions and their digests
runtimes/<id>/<version>/runtime.json  runtimes a profile can pin
profiles/<id>/<version>/
  manifest.json                       the profile definition (docs/manifest.md)
  workload/                           the bundle the job runs (flat files)
  fixtures/                           its inputs, redistributable, self-contained
  expected/                           the reference outputs
compute_benchmark/                    offline tooling (Python 3.9+, standard library only)
tests/                                tests of the rules, outputs and releases
```

## Using the tooling

Everything runs offline from a checkout, with Python 3.9 or later and no
dependencies.

```bash
python3 -m compute_benchmark validate
```

Validates every runtime, manifest and fixture, and the registry. It checks
unknown fields, unsafe paths, digests, references, allocations, validation
rules and reference work.

```bash
python3 -m compute_benchmark run cpu-hash-chain-smoke 1
```

Runs a profile locally, with the same layout and environment as a DIL
backend, and checks its outputs byte for byte. The time it prints is
informational only: comparable measurements come from runs on a backend at
the profile's exact allocation.

```bash
PYTHONPATH=. python3 -m unittest discover -s tests
```

Runs the tests. Set `COMPUTE_BENCHMARK_QUICK=1` to skip the long CPU reference
runs. A GPU profile can't run on a machine without an NVIDIA GPU: `run` then
fails with a clear message, and the tests check its reference outputs against
the CPU model instead.

## Verifying a release

Each GitHub release has `release.json` and one reproducible bundle
`<id>-<version>.tar.gz` per profile version. `release.json` records:
- the repository URL, the tag, the release URL and the exact 40-character commit;
- for each profile version: its manifest digest, workload digest, runtime
  reference, reference work, allocation and bundle digest.

Download the assets into one directory, then:

```bash
python3 -m compute_benchmark verify-release path/to/release.json
```

To also check that each manifest at the release's commit has the released
digest, add `--git` with a clone of this repository:

```bash
python3 -m compute_benchmark verify-release path/to/release.json --git path/to/clone
```

Rebuilding a release from its commit gives the same bundles byte for byte.
See [docs/releasing.md](docs/releasing.md).

## Documentation

- [docs/manifest.md](docs/manifest.md): the manifest, runtime and registry formats.
- [docs/compatibility.md](docs/compatibility.md): what a profile version
  guarantees, when a new version is needed, and what may be compared.
- [docs/adding-a-profile.md](docs/adding-a-profile.md): adding a profile or a
  new version, including a production profile.
- [docs/releasing.md](docs/releasing.md): creating and verifying a release.

## Licence

[Apache License 2.0](LICENSE). This covers the workloads, the tooling and the
fixtures, which are generated by code in this repository.
