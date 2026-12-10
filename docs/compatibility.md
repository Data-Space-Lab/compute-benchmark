# Compatibility rules

## What a profile version guarantees

A profile version is identified by `id`, `version` and its manifest digest.
The same version always resolves to the same:
- manifest;
- workload bytes, entry point and arguments;
- inputs;
- runtime definition;
- allocation;
- expected outputs.

So two runs of the same version on two backends did the same amount of work.

The rules below are enforced by `validate` and the tests, and in CI on every
push and pull request:

- **Registered versions are immutable.** `registry.json` records each version's
  manifest digest, so any change to a registered manifest, or to the bytes it
  pins, fails validation.
- **Versions are never removed** or renumbered, and are consecutive from 1.
- **Releases pin commits.** A release names its exact Git commit as well as its
  tag. A tag alone is mutable and is not accepted as a reference.
- **Bundles are reproducible.** Building a version's bundle again gives the
  same bytes.

## When a new version is needed

Create the next version, and never edit a registered one, for any change to:

- **What a CWU means:** the work definition, `referenceCwu` or the arguments.
- **The workload:** any byte of a workload file, a file added or removed, or a
  different entry point.
- **The inputs:** any byte of a fixture.
- **The runtime:** the runtime reference, for example a runtime with a
  different minimum version.
- **The allocation:** CPUs, memory, GPUs, nodes or wall time.
- **The expected outputs** or the validation method.
- **The profile's own metadata:** title, description, characteristics, class
  or purpose. These are part of the manifest digest. A wording fix is a new
  version too, so that a published digest always means the same text.

A fix that changes nothing a run depends on still needs a new version. The
old version stays valid, and measurements made with it stay attached to it.

## What may be compared

- **Only `reference` profiles** may be compared in catalogues. `smoke` profiles
  check that a backend runs a benchmark at all; their runs are too short to
  measure anything.
- **CWU/s are comparable only for the same profile version at the same
  allocation.** The allocation is part of the version, so this holds for runs
  that used the version's own allocation.
- **CWU of different profiles,** or of two versions of one profile, are never
  comparable. The work they define differs.
- **A measurement records its version.** Its profile reference, the release it
  came from and the backend environment are recorded with it, so a reader can
  tell what was measured and when (Data-Space-Lab/DIL-Connector-source#191).

## Runtime compatibility

A `native` runtime runs the bundle directly on the execution node. The
workload must not depend on anything its runtime definition doesn't promise:
- only the standard library;
- no network;
- only the listed environment variables;
- no other files than its own code, its inputs and its working directory.

A GPU runtime also lets the workload use the GPU device files and the driver
library. Its kernels must be PTX for the runtime's `ptxTarget`, compiled by
the driver at run time, so one kernel runs on the minimum GPU and every later
one.

Its outputs must not depend on the interpreter version, the machine, the GPU
model, the time or randomness. `exact-sha256` validation fails any run whose outputs differ
from the reference by a single byte.
