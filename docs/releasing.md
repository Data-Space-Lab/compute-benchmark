# Releasing

A release publishes every registered profile version, pinned to one commit.
Releases are made by the `release` workflow when a tag `v<major>[.<minor>[.<patch>]]`
is pushed. Tags are never moved or reused.

## Create a release

1. Merge the change to `main` and wait for CI to pass.
2. Tag the merge commit and push the tag:

   ```bash
   git tag -a v2 -m "compute-benchmark v2"
   ```

   ```bash
   git push origin v2
   ```

3. The workflow then:
   1. validates the repository and runs the tests;
   2. builds the bundles and `release.json` for the tag's commit:
      `python3 -m compute_benchmark release --tag v2 --commit <sha> --out dist`;
   3. verifies them against the checkout (`verify-release --git .`);
   4. creates the GitHub release with `release.json` and the bundles as assets.

To build the same assets locally, for example to check a release, run on a
clean checkout of the tag:

```bash
python3 -m compute_benchmark release --tag v2 --commit "$(git rev-parse HEAD)" --out dist
```

The bundles are byte for byte the ones attached to the release.

## What `release.json` records

| Field | Content |
| --- | --- |
| `repository` | `https://github.com/Data-Space-Lab/compute-benchmark` |
| `tag`, `releaseUrl` | The tag and its release page |
| `commit` | The exact 40-character commit the release was built from |
| `profiles[]` | Per profile version: see below |

Each `profiles[]` entry records:
- `id`, `version` and `sha256` (the manifest digest);
- `purpose` and `catalogueComparable`;
- `workloadSha256`, `referenceCwu`, `allocation` and the `runtime` reference;
- `path`: the manifest in the repository;
- `bundle`: its `name`, `bytes` and `sha256`.

A profile version keeps the same digests in every release that contains it.

## Verify a release

Download `release.json` and the bundles into one directory, then:

```bash
python3 -m compute_benchmark verify-release release.json
```

This checks each bundle's digest, unpacks it safely and validates its
manifest and runtime. It also checks every file against the manifest, and
every digest, the reference work and the allocation against `release.json`.

With a clone of this repository, also check the manifests at the release's
commit:

```bash
python3 -m compute_benchmark verify-release release.json --git path/to/clone
```

Neither command needs DIL-Connector-source or network access.

## Using a release from DIL

A DIL deployment pins:
- a profile version by its reference `{id, version, sha256}`;
- the release by its commit and bundle digest.

It ships the verified bundle with the deployment. It never downloads profiles
or code from GitHub at run time.
