# Manifest format (schema version 1)

`python3 -m compute_benchmark validate` checks everything described here, and
the validator in `compute_benchmark/manifest.py` is the normative definition.

## General rules

The following apply to every JSON file in this repository.

**JSON and digests**
- JSON is parsed strictly: duplicate keys, `NaN`/`Infinity` and floating-point
  numbers are refused. Keys are ASCII.
- **Digests** are lowercase hex SHA-256.
- A document's digest is the SHA-256 of its canonical JSON form: keys sorted,
  no whitespace, UTF-8. For the values allowed here this is exactly
  [RFC 8785](https://www.rfc-editor.org/rfc/rfc8785) (JCS), so any JCS
  implementation, including DIL-Connector-source's `content_digest`, gives the
  same digest. File formatting doesn't affect it.

**Fields and references**
- **Unknown fields fail** at every level, and every listed field is required.
- **References are immutable.** A reference is `{"id", "version", "sha256"}`. A
  reference without its digest is a mutable reference and fails.
- **IDs** are lowercase slugs (`^[a-z][a-z0-9-]{1,62}[a-z0-9]$`).
- **Versions** are positive integer strings (`"1"`, `"2"`, …), consecutive from 1.

**Files**
- **File names are flat and safe:** `^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$`, with
  no directories, no `..`, no absolute paths and no hidden files. These are the
  names the DIL FirecREST execution helper accepts for workload bundle files.
- Directories hold only regular files: symbolic links and subdirectories fail,
  and a file may not exceed 64 MiB.

## Profile manifest

The profile manifest lives at `profiles/<id>/<version>/manifest.json`.

| Field | Content |
| --- | --- |
| `schemaVersion` | `1` |
| `profile` | `id`, `version` (both must match the directory), `workloadClass`, `purpose`, `title`, `description` |
| `work` | `referenceCwu`: a positive integer, the work one reference run performs, in CWU. `definition`: what one CWU is, in words that pin its interpretation |
| `characteristics` | `boundBy`, `threads`, `peakMemoryMiB`, `readBytes`, `writeBytes`, `summary`: the workload's CPU, memory and I/O profile |
| `runtime` | Immutable reference to `runtimes/<id>/<version>/runtime.json`; `sha256` is its digest |
| `workload` | `entrypoint` (one of `files`), `arguments` (at most 64 strings), `files` (`name`, `bytes`, `sha256` of each file in `workload/`), `sha256` (the digest of the file set; see below) |
| `inputs` | One record per fixture in `fixtures/`: `slot`, `name`, `bytes`, `sha256`, `license`, `redistributable` (must be `true`) |
| `allocation` | `nodes` (must be `1`), `cpus`, `memoryMiB`, `gpus`, `walltimeSeconds` (60 s to 7 days): the exact shape a reference run gets |
| `outputs` | One record (`name`, `bytes`, `sha256`) per file in `expected/`: what a correct run writes to its output directory, nothing more |
| `validation` | `method`: `exact-sha256`. `outputs`: every expected output, once |

Field values:
- **`workloadClass`:** `cpu-integer`, `cpu-floating-point`, `memory-bandwidth`,
  `io-throughput`, `mixed` or `gpu`.
- **`purpose`:** `reference` (comparable in catalogues) or `smoke` (CI and
  operator checks only; never compared).
- **`boundBy`:** `cpu`, `memory`, `io` or `gpu`.
- **Input `slot`:** `^[A-Za-z][A-Za-z0-9_-]{0,63}$`.

### Cross-checks

- `threads` must not exceed `allocation.cpus`, and `peakMemoryMiB` must not
  exceed `allocation.memoryMiB`.
- `allocation.gpus` is greater than 0 exactly for the `gpu` class.
- The files in `workload/`, `fixtures/` and `expected/` match their records
  exactly: none missing, none extra, same size and digest.
- The pinned runtime exists, and its digest matches.
- A `gpu` profile pins a runtime with an `accelerator`, and no other profile does.
- A profile version directory has only `manifest.json`, `workload/`,
  `fixtures/` and `expected/`.

### Workload digest

`workload.sha256` is the digest of the canonical JSON array of the workload
file records `{"name", "bytes", "sha256"}`, sorted by name. It identifies the
workload bytes independently of how they are packaged.

### Manifest digest

The profile version's identity is its reference
`{"id": <profile.id>, "version": <profile.version>, "sha256": <manifest digest>}`.

## Runtime definition

The runtime definition lives at `runtimes/<id>/<version>/runtime.json`.

| Field | Content |
| --- | --- |
| `schemaVersion` | `1` |
| `id`, `version` | Must match the directory |
| `kind` | `native`: the bundle runs directly on the execution node, as DIL runs workload bundles |
| `description` | What the job may rely on |
| `interpreter` | Absolute path of the interpreter on the node (`#!` line of the entry point) |
| `minimumVersion` | Lowest interpreter version the workload supports |
| `modules` | `standard-library` |
| `network` | `none` |
| `environment` | The variables the job receives |
| `accelerator` | Optional; required for, and only for, `gpu` profiles. See below |

`accelerator` describes the GPU a runtime needs:
- `vendor`: `nvidia`.
- `driverLibrary`: the driver library the workload loads, such as `libcuda.so.1`.
- `minimumComputeCapability`: for example `7.0`, which is V100.
- `ptxIsa`: the PTX ISA version its kernels use.
- `ptxTarget`: must be the minimum compute capability's target, `sm_70` for `7.0`.

Unknown fields fail.

`dil-native-python3-cuda` version 1 is the same, on a node with an NVIDIA GPU
allocated to the job. It also passes `CUDA_VISIBLE_DEVICES` and
`GPU_DEVICE_ORDINAL`, and the workload may use the GPU device files and the
driver library.

`dil-native-python3` version 1 matches the DIL FirecREST execution helper:
- the entry point starts with `#!/usr/bin/python3`;
- the job runs with `PATH=/usr/bin:/bin`, `LC_ALL=C`, `HOME`, and
  `DIL_WORK_DIR`, `DIL_CODE_DIR`, `DIL_INPUTS_DIR`, `DIL_INPUT_INDEX` and
  `DIL_OUTPUT_DIR`, and with no network;
- `DIL_INPUT_INDEX` is a JSON file listing each input slot's files with their
  `path`, `bytes` and `sha256`;
- every file written below `DIL_OUTPUT_DIR` is an output.

## Registry

`registry.json` has these fields:
- `schemaVersion`: `1`.
- `repository`: the repository's https URL.
- `profiles`: one `{"id", "version", "purpose", "sha256"}` entry per published
  profile version.

Every profile version in `profiles/` must be listed, with its current
manifest digest. A listed version must exist.
