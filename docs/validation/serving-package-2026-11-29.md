# Linux serving package validation — 29 November 2026

Scope: native serving composition, configuration, release packaging and supervision.
Inference kernels, numerical goldens, provider mathematics and generation defaults
are unchanged. Keel remains pinned to 3.6.0 and selected only at the composition
root; generic lifecycle/HTTP code has no systemd or concrete transport dependency.

## Executed

Controller: macOS ARM64, Apple C compiler, Python 3.14; focused sanitizer/fuzzer
checks use LLVM 22. Linux CPU checks ran in an isolated ARM64 Docker container
using the existing `keel-ci26` development image, no GPU or systemd manager.

- `make -j4 check install-check install-contract-check`: passed on macOS and Linux.
- Linux `make -j4 service-package-check`: seven tests passed, none skipped.
  These exercise malformed configuration/private credentials, Unix notifications,
  actual native CLI readiness/watchdog/poisoned-provider withdrawal with a CPU
  provider double, package integrity/exclusions, and activation failure/rollback
  using mocked service-manager commands.
- macOS service checks skip the three explicitly Linux-only cases; credential,
  configuration, notification and package tests pass.
- Full `make sanitize` with LLVM 22: passed.
- `make serving-http-sanitize SAN_CC=/opt/homebrew/opt/llvm/bin/clang`: passed.
- `make serving-http-thread-sanitize SAN_CC=/opt/homebrew/opt/llvm/bin/clang`: passed.
- `make fuzz-smoke amalgamation-fuzz-smoke` with LLVM 22 and 1,000 executions per
  target: passed.
- `make lint` with clang-format 18 and `make audit-check`: passed.
- `make reference-free-check release-check`: passed, including rebuilding and
  testing extracted sources, C/C++ embedding consumers and runtime contents.

The existing HTTP suite also passes: 22 socket cases, three persistent-client
oracle tests, alternative-transport behavior, and 20 startup allocation-failure
boundaries. CPU provider doubles establish host behavior only.

## Native user-systemd qualification — passed

Machine: `ssh core` / `rtx-85b4`, Pop!_OS 24.04 Linux AMD64, systemd 255.4,
GCC 13.3.0, CUDA 13.5.37, driver 620.70.10, RTX PRO 6000 Blackwell Max-Q.
Only approved idle GPU `GPU-5a215cb3-57b0-0a6e-d511-e90bb05c0e05` was used,
through the existing idle-device guard. No unrelated service or workload stopped.
The default PATH exposes CUDA 12.0; the build explicitly uses `/usr/local/cuda-13.5`.

Tested artifact source: `17cfd3b64fe7b5a5faa00074951a9115e3f192ba`. A separately
captured source manifest and controller-verified archive pin the extracted input;
the standard native Make/package graph builds the release from scratch.
The archive association is operator-attested, not a signed build attestation.
See [machine-readable evidence](serving-package-2026-11-29.json) for full archive,
executable/provider hashes, process IDs and resource snapshots.

Executed build (inside the isolated extracted source):

```sh
make -j4 CUDA_ROOT=/usr/local/cuda-13.5 CUDA_ARCH=120a \
  serving-package service-package-check \
  SERVING_SOURCE_REVISION=17cfd3b64fe7b5a5faa00074951a9115e3f192ba \
  SERVING_SOURCE_MANIFEST=/data/scratch/ifn-service-20261129-17cfd3b-input/ifn-service-user-manifest.json
```

The source manifest used here was stored under the isolated workspace
`/data/scratch/ifn-service-20261129-17cfd3b-input/`.
The recovery command is the documented `run_cuda_smoke.py /usr/local/cuda/lib64`
invocation in [the operator guide](../serving-package.md), with a 1,200-second
supervisor timeout, verified release/sums/model hashes and an external report path.

All seven recovery events passed in **303.18 seconds**:

1. Real AR generation with the packaged provider.
2. SIGKILL of only the owned worker, automatic replacement (`NRestarts=1`), and
   the same deterministic response from a different process.
3. Incorrect candidate checksum rejected without replacing the live process.
4. Deliberately invalid provider rejected at startup; automatic rollback restores
   the old release and generation.
5. Valid release-directory switch and generation.
6. Explicit rollback and generation.
7. Clean idle stop/start and generation.

Every generation probe has the same message hash. This is a lifecycle/determinism
check, not a new semantic-quality or throughput benchmark. Cold startup takes
about 50 seconds, including full model checksum verification. The one-second GPU
sampler observed **16,204 MiB** maximum device memory. Cgroup memory snapshots in
the JSON are charged memory, not the full file-backed model mapping's RSS.

Three host-only integration defects were discovered before native startup and
fixed: transient `%d` expansion, reset of an unloaded unit, and capability bounding
without a user namespace. Regression coverage includes credential-directory
fallback and unloaded-unit activation. Capability bounding now belongs to the
optional `PrivateUsers` hardening drop-in; the tested base service remains
unprivileged with `NoNewPrivileges`. Every failed attempt cleaned up its test unit.

Postflight: no Inkleberry test units/timers, credential files or private release
root remain. The selected GPU returned to 2 MiB, the other GPU remained at 26 MiB,
and the pre-existing listening ports are unchanged. Bulk logs and samples are
retained outside Git under `data/inkleberry-service-2026-11-29/` on the controller.

## Remaining qualification boundaries

No actual host reboot, optional namespace-hardening drop-in, supervised fixed or
adaptive profile, or active-generation systemd stop was exercised in this drill.
The existing HTTP cancellation tests remain separate evidence. No recovery from
an unkillable GPU driver is claimed. **User lingering is disabled on core-1**;
boot activation without login requires separate host-administrator configuration.
This test did not enable lingering or install a persistent inference service.
