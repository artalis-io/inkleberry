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
- Linux `make -j4 service-package-check`: six tests passed, none skipped.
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

## Pending hardware/manager evidence

The initial `ssh core` attempt required Cloudflare Access sign-in and expired
before any remote command executed. No core-1 service, GPU workload, configuration
or model was modified. The isolated `tools/qualify_service.py` drill is supplied
but has **not** been executed against systemd or a native GPU provider.

Required before declaring the service qualified on core-1:

1. Refresh controller SSH authentication; inspect the user manager, installed
   systemd/CUDA dependencies, free disk and explicitly approved idle GPU.
2. Build the serving artifact from its exact recorded source revision using the
   existing native build graph; retain archive and executable checksums.
3. Run the isolated drill through the idle-GPU guard. Verify real generation after
   crash/restart, failed candidate rollback, release switch and explicit rollback.
4. Inspect resource/restart evidence and cleanup of only the unique test unit.

Actual host reboot, optional namespace-hardening drop-in and recovery from a
blocked/unrecoverable GPU driver are not tested here. No boot-recovery claim is
made. User lingering is an existing host prerequisite, never changed by this work.
