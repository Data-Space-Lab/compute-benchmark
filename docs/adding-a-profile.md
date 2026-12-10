# Adding a profile or a new version

Read [compatibility.md](compatibility.md) first: a registered version never
changes, so every change below is a new version.

## 1. Lay out the version

```
profiles/<id>/<version>/
  manifest.json
  workload/   the entry point and any other files it needs (flat names)
  fixtures/   its inputs
```

**New profile:** use version `1`. **New version of an existing profile:** copy
the latest version to the next number and make your changes there.

**Writing `manifest.json`:** start from an existing manifest and set:
- the `profile` fields;
- `work.definition`;
- `characteristics`;
- the `runtime` `id` and `version`;
- `workload.entrypoint` and `workload.arguments`;
- each input's `slot`, `name` and `license`;
- the `allocation`.

The `seal` step below fills in the digests, file records and outputs.

**The workload must:**
- start with the runtime's `#!` line (`#!/usr/bin/python3` for `dil-native-python3`);
- read its inputs from `DIL_INPUT_INDEX`;
- write its outputs only below `DIL_OUTPUT_DIR`;
- be fully deterministic: no time, randomness, environment, hostname or
  interpreter version in its outputs;
- define its work in fixed units. `referenceCwu` must equal the units a
  reference run performs, normally through its arguments.

**Fixtures** must be self-contained and redistributable under the repository's
licence:
- Prefer generating them: add a generator to `compute_benchmark/fixtures.py`,
  then run `python3 -c "from compute_benchmark.fixtures import write_all; write_all('.')"`.
- Third-party data needs an explicit licence that allows redistribution, given
  as its `license` (SPDX ID).

## 2. Seal and register

```bash
python3 -m compute_benchmark seal <id> <version> --outputs
```

Runs the workload, stores its outputs in `expected/`, and fills in every file
record, the workload digest and the runtime digest.

```bash
python3 -m compute_benchmark run <id> <version>
```

Run this at least twice. The outputs must match every time.

```bash
python3 -m compute_benchmark register <id> <version>
```

Adds the version to `registry.json`.

```bash
python3 -m compute_benchmark validate
```

Then run the tests and open a pull request. CI checks the outputs on Python
3.9 and on the latest Python. Once the version is registered and merged it is
immutable.

## GPU profiles

- **Runtime and allocation:** pin a runtime with an `accelerator`, such as
  `dil-native-python3-cuda`, and set `allocation.gpus` above 0.
- **Kernel:** PTX for the runtime's `ptxTarget`, launched through the driver
  API with `ctypes`, as `gpu-int32-lcg` does. No CI change is needed: the CI
  `ptx` job finds every `gpu` profile and compiles its kernel with `ptxas` for
  `sm_70`, `sm_80` and `sm_90`.
- **Exact results:**
  - Use integer arithmetic, or floating-point operations that are correctly
    rounded and have a fixed order: no atomics or reductions whose order
    varies.
  - Provide an exact CPU model of the kernel that produces the expected
    outputs, as `compute_benchmark/gpu_reference.py` does, and test the outputs
    against it. `seal --outputs` can't run a GPU workload, so write
    `expected/` from the model, then seal without `--outputs`.
  - Recheck a sample of the GPU's results on the CPU in the workload, so a
    wrong kernel or a faulty GPU fails clearly.
- **Test on a GPU before merging:** run the profile on a real GPU of the
  minimum compute capability before its pull request is merged.

## Production profiles

A `reference` profile is compared between backends, so beyond the rules above:

- **Long enough to measure.** A reference run should last at least a few
  minutes on a typical node, so that start-up and scheduling overhead are
  small against the work. `cpu-hash-chain` version 2 is a minimal example.
  Production profiles should be larger.
- **Exact allocation.** It is what a backend's measurement means. Choose one a
  typical backend can grant, and set `threads` and `peakMemoryMiB` truthfully.
- **One resource pattern per profile:**
  - CPU-bound: `cpu-integer`, `cpu-floating-point`;
  - memory bandwidth: `memory-bandwidth`;
  - I/O: `io-throughput`;
  - GPU: `gpu`, with `gpus` greater than 0.

  Describe it in `characteristics`. Use `mixed` only for a workload that
  deliberately exercises several patterns.
- **Self-contained inputs.** A dataset too large for Git (over 64 MiB per file)
  is not supported in schema version 1. Generate inputs inside the workload
  from a small seed instead.
- **Its own smoke profile.** Give it a short `smoke` companion with the same
  workload, as `cpu-hash-chain-smoke` is for `cpu-hash-chain`, for CI and
  operator checks.
- **Review the work definition.** It is what a CWU of this profile means to
  every provider and consumer that compares it.
