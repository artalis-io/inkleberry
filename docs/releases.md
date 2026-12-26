# Release contents

Release creation is local and does not publish artifacts or start services.
The inference ABI remains major version 1; minor 1 adds optional typed extensions.
The baseline v1.0 layout is regression-tested without retaining pre-release symbol aliases.

| Artifact | Contents | Excludes |
| --- | --- | --- |
| Source | Explicitly allowlisted maintained C/CUDA, headers, schema, tools, tests, docs and generated embedding files | Reference implementations, experiments, model files, build outputs and private state |
| Embedding | `dist/ifn.h`, `dist/ifn.c`, C examples and notices | Python/Zig, source tree, generators and test fixtures |
| Host runtime/SDK | Host executable, shared library, public headers and dependency manifest | Development tools, sources, reference files and models |
| Linux serving | GPU runtime plus native HTTP host, service template, configuration, activation/rollback and source identity | Models, credentials, host provisioning and proprietary driver/SDK libraries |
| GPU runtime/SDK | Host runtime plus native generation command, provider and CUDA implementation archive | Proprietary driver/SDK libraries and model files |

```sh
make packages
make runtime-gpu-package
make release-check
```

Artifacts are written under `.build/releases/`. `config/package.json` is an explicit
source/header allowlist; unrelated local files cannot enter an archive by directory
scanning. Inputs must be regular files, not symlinks to external data. Only controlled, local versioned host/provider links are created.

The Linux binaries ship Mini. Building Small requires a full checkout
with `experimental/small/`. Use that checkout for the pilot runbook,
model boundary notes and other linked material outside the allowlist.

Every archive includes LICENSE, NOTICE, THIRD_PARTY.md and a checksum manifest.
Ordering, ownership, modes and compression timestamps are deterministic. Set
`SOURCE_DATE_EPOCH` to control timestamps (default zero). The same source inputs
and version produce the same source archive. Native artifacts differ by build
architecture/toolchain; architecture is recorded in the runtime manifest.

Runtime packages contain no Python or Zig. Compatible NVIDIA driver/CUDA/cuBLAS
libraries are supplied separately by the deployment host and declared in
`DEPENDENCIES.json`. The package does not install a toolkit, modify system services
or distribute an entire SDK. Model data, credentials and customer state are never
release inputs.

`make release-check` creates and verifies archives in a temporary directory,
rebuilds and tests the extracted production sources with the reference tree absent,
compiles/runs C and C++ consumers from the two-file embedding distribution and
executes the packaged host command. GPU qualification separately runs extracted
GPU artifacts on a reserved device. Packaging alone does not establish numerical
GPU correctness.


`VERSION` is the version source for headers, binaries, package names and pkg-config.
Host libraries carry ABI-major-1 SONAME/install names and versioned real files.
The GPU SDK includes modular static archives and `inkleberry-static-infer.pc`;
`pkg-config --static --libs inkleberry-static-infer` supplies native dependencies.
See [library integration](library-integration.md) for contracts and native release gates.

GPU runtime archives now include `CUDA-PROFILE.json` and a `-sm120a`, `-sm121a`
or `-sm86-experimental` suffix. Packaging requires the profile emitted by the
GPU build; metadata describes build identity, not runtime qualification.

See [supervised Linux serving](serving-package.md) for opt-in serving artifacts and lifecycle operations.

Source-pinned serving artifacts and their acceptance records are described in
[release candidates](release-candidates.md). The single-stream RTX baseline is
recorded in [the dated candidate report](validation/rtx-release-candidate-2026-12-02.md).

## Publication scope

The [v0.6.0 notes](release-notes-v060.md), [changelog](../CHANGELOG.md) and
[qualification matrix](release-readiness.md) distinguish current build/package
checks from older native receipts. Publication includes real source, embedding,
Linux host and CUDA/serving artifacts where built. A CUDA archive's successful
build/link/configuration checks are not a native-model execution result.
Fresh native HS deployment qualification stays in the HS workstream; no production
service is paused or updated to create this release. Never publish the CPU-double
archives used by gateway protocol tests.

Tag the exact accepted revision, attach `qualification.json` and external
`SHA256SUMS`, verify uploaded SHA256 values, and preserve earlier tags/releases.
The qualification asset records toolchain/source identity, archive/manifests,
checks run, explicit skips and historical receipt pins. Package hashes are
integrity checks, not signatures. No source or binary asset is silently replaced
after publication.
