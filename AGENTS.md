# Inkleberry Finn — agent engineering guide

Inkleberry Finn is a C11 inference library and native CUDA server.
Inkling-2-Mini ships in the Linux packages. Inkling-2-Small is an
experimental provider for an isolated dual-GPU pilot. Paired text and
singleton vision use separate source builds. Both models implement the
versioned C inference ABI. Preserve explicit ownership, small typed
interfaces, generated amalgamation and installed
consumer tests. Keep the two models’ resource budgets independent.

## Read first

- `README.md`, `docs/build.md`, `docs/inference-abi.md` and `docs/embedding.md`.
- `UPSTREAM.json` and `THIRD_PARTY.md` before touching retained dependencies.

`main` is the integration/release branch. Use focused feature branches based on
`main` and require Linux CI before merging. Dependency provenance remains recorded in `UPSTREAM.json`.
Never replace maintained inference code with unqualified upstream changes.

## Architecture and naming

Use [the project map](docs/project-structure.md) and [documentation index](docs/README.md)
for ownership. [Release readiness](docs/release-readiness.md) separates build,
runtime, quality and operational evidence; historical results never qualify a
new configuration automatically. Qualification/diagnostic Make rules live in
`mk/qualification.mk`; production source membership remains in `config/sources.mk`.

| Path | Responsibility |
| --- | --- |
| `include/ifn*.h` | Public API, types and ownership contracts |
| `include/serving/`, `src/serving/` | Optional lifecycle/protocol/transport/model-tool boundaries |
| `src/core/`, `src/platform/`, `src/model/` | Shared host mechanisms, OS adapters and model/input policy |
| `src/cpu/` | CPU primitives and reference decoder assembly |
| `src/engine/`, `src/infer/` | Native execution and versioned provider implementation |
| `src/cuda/` | Checked adapters around the retained native implementation |
| `cuda/` | Namespace-adapted CUDA C++20 kernels and bridge |
| `abi/cuda.json` | Internal bridge schema; generated declarations/layout checks |
| `config/sources.mk` | Canonical source groups for modular/amalgamated builds |
| `mk/` | Shared Make policy and qualification/diagnostic recipes |
| `dist/ifn.h`, `dist/ifn.c` | Generated embedding distribution |
| `cli/`, `examples/` | Thin clients of the library |
| `apps/serve/` | Production server composition, configuration and log sink |
| `test/`, `fuzz/` | Public consumers, regression tests and malformed-input checks |
| `tools/` | Maintained Python standard-library build/validation helpers |
| `eval/` | Optional independent installed-ABI task assessment; excluded from runtime/source packages |
| `reference/` | Historical designs and recorded qualification evidence only |

Public functions/types use `ifn_`, macros/constants `IFN_`, environment controls
`INKLEBERRY_`. The CLI is `inkleberry`; library names begin with `libinkleberry`.
The Mini backend identity is `artalis.inkleberry`. There are no pre-release `sq_` API
aliases. All project-owned native symbols, including internal helpers, CUDA
namespaces, kernel functions and bridge records, use `ifn_` / `IFN_`. Local
variables/members and identifiers required by CUDA, the standard library, `main`
and libFuzzer retain their external conventions.

## Library contract

- Use opaque owned handles, typed requests, explicit status returns and initialized
  error outputs. Document borrowed spans, allocator lifetime and thread safety.
- No process termination, assertions on external input, hidden process-global
  device ownership, shell commands or hidden allocation in new library code.
- Route owned allocations through the injected allocator. Check all size, offset,
  shape, narrowing and allocation arithmetic before use; bound parser work.
- Validate checkpoint tensor roles/shapes before device upload. Keep mapped files
  immutable for the full mapping lifetime. mmap is not zero-copy GPU upload.
- Keep cancellation request-owned, cleanup complete and terminal callbacks unique.
  Callbacks borrow spans and must return promptly. Do not silently change sampling,
  KV precision, graph semantics, speculative acceptance or prefix-cache isolation.
- One process owns one prepared GPU session and one execution owner.
  Mini defaults to singleton latency serving. A throughput cohort can
  serve two independent requests. Query capabilities for fixed membership,
  ticketed refill and caller-driven slices. Keep admission, CLI policy and
  HTTP transport separate from numerical execution.
  Do not add frameworks or dependencies for routine library changes.

## Inkling-2-Small pilot contract

Read the [runbook](docs/performance/small-decode/small-pilot.md),
[provider lifecycle](docs/performance/small-decode/provider-refill.md)
and [gateway evidence](docs/performance/small-decode/provider-gateway.md)
before changing Small. Scheduling and kernel optimization are frozen
unless a concrete defect is demonstrated. Preserve Mini defaults and
test both models when shared primitives or serving code change.

- `src/model/small/` owns the pinned checkpoint and immutable mappings.
  `src/engine/small/` owns planning, greedy selection and cohort state.
  `src/infer/small/` implements the provider. The experimental worker,
  CUDA sources and pilot build live in `experimental/small/`. Keep the
  qualification harness in `test/small_persistent/`.
  Keep test-only failure injection and timing builds out of deployments.
- The provider ID is `artalis.inkleberry.small.experimental`. Load
  `libinkleberry-small.so` and its three companion libraries together.
  A prepared worker keeps weights and expert caches across requests.
  Isolate KV, convolution history and request state. Charge shared storage
  once, both histories separately and pinned staging against host and pin
  budgets. Reserve both GPUs before loading.
- The `throughput` and `interactive` text builds expose batch and ticketed
  refill (extensions 3 and 6). Validate ticket generation and slot on
  retirement. An initial peer may emit before
  begin returns in the opt-in build. Hold callback contexts and attachments
  through cleanup. A terminal device failure poisons the worker. Stop
  admission, reap the process and verify both devices before replacement.
- Build [Small vision](docs/design/small-vision-contract.md#s-v3-singleton-provider)
  in a separate prefix. It exposes extension 8 and omits batch and refill.
  Use the [`small-vision` startup contract](docs/serving-vision.md#small-singleton-pilot)
  with its own fingerprint and one image up to 512 cells. Preserve the
  singleton latency policy. Keep [retention experiments](docs/design/small-vision-retention.md#s-v8-result)
  in the qualification harness.
- Keep the original NVFP4/MXFP8 checkpoint, FP32 fallback, goldens and
  [accelerated contract](docs/performance/small-decode/accelerated-numerical-contract.md).
  `small-bf16-nvfp4x4-review-v1` requires both independent arithmetic
  fidelity and FP64 error bounds on the qualified SM120a fixtures.
  Near ties can change expert selection or greedy output.
- The [same source-built host](README.md#switch-models-at-startup) selects
  the provider at startup. Drain and replace the process to switch models.
  Keep the Small text pilot on two-layer throughput by default. Initial
  interleaving is opt-in. Preserve the private namespace for gateway mode.
  [Fleet registration and recovery](docs/performance/small-decode/hs-integration-handover.md)
  belong to Herding Sparks.

## Generated and pinned files

Edit canonical modules and regenerate with `make amalgamation`. Do not hand-edit
`dist/`. Update `config/sources.mk` when source membership changes.
Generate the internal CUDA contract with `tools/generate_cuda_abi.py` from
`abi/cuda.json`; never hand-edit generated declarations or layout assertions.
`make generated-check` verifies retained dependency pins and schema output.
CUDA files carry a modification notice; `tools/native_namespace.py` reverses
`config/native-namespace.json` and the exact reviewed host-only error adapters in
`config/native-host-adaptations.json` plus the explicit host launch/resource hooks
in `config/native-platform-adaptations.json` to reproduce the original pinned bytes.
Platform hooks must not transform device numerical bodies. Experimental Ampere
requires `CUDA_ARCH=86 EXPERIMENTAL_AMPERE=1`; a successful build is not GPU
qualification. CPU `cuda-policy-check` uses fake host API calls only.
Do not expand the map to hide algorithm changes. A dependency update requires
an explicit reviewed change, never a silent hash refresh.
Preserve Apache-2.0 LICENSE, NOTICE and translation attribution.

## Validation

For host/API/build changes run:

```sh
make -j4 check install-check install-contract-check
make lint                       # clang-format 18, configurable CLANG_FORMAT
make reference-free-check
make release-check
make sanitize
make fuzz-smoke amalgamation-fuzz-smoke
```

For Small, also run the Linux CPU checks used by hosted CI. These build
the checkpoint preflight tool and exercise resource admission, the mock
provider protocol and HTTP evidence checks without model weights.

```sh
make -j2 small-preflight small-admission-check
CC=gcc bash test/small_persistent/protocol.sh
CC=clang bash test/small_persistent/protocol.sh
python3 test/small_persistent/recovery.py --check
python3 -B -m unittest discover -s test/small_persistent -p 'test_http*.py'
```

Native Windows host/build changes also require both `CC=cl` and `CC=clang-cl`
with `check install-check install-contract-check windows-sdk-check`, through
`scripts/msvc-env.sh` and the same Make/source graph. The explicit
`windows-cuda-build-check` verifies CUDA compilation/linking and ABI layout; it
cannot establish inference correctness or qualify another GPU architecture.
Keep Linux gates mandatory; do not substitute Windows compilation for them.

Tests must exercise behavior and failure boundaries: allocation faults, malformed
inputs, ownership, concurrency, cancellation, mapping lifetime, symbol visibility
and extracted C/C++ consumers. Keep existing regression coverage. Add focused
regressions for meaningful bugs; avoid tests that merely mirror implementation.
Changes to inference, kernels or GPU lifetime also require model-backed native
qualification. CPU tests and compilation cannot establish numerical equivalence,
GPU resource safety, output quality or speed. Report executed and pending checks
separately, including toolchain/model/device/configuration used.

GPU tests require `INKLEBERRY_TEST_GPU_UUID` identifying an explicitly approved
idle GPU and `tools/run_cuda_smoke.py`'s guard. For Small, hold the exclusive
reservation across the run and check each UUID separately. Verify both
devices and service state at teardown, including on failure. Native Windows desktop tests may
use only an operator-reviewed, expiring `INKLEBERRY_TEST_WINDOWS_RESERVATION`
process snapshot; never auto-admit unknown processes or disable the default guard.
See `docs/experimental-ampere.md`. Never stop unrelated workloads,
change clocks/power limits, install global toolchains or modify inference services.
Use isolated workspaces and external model inputs. If no idle device is available,
complete independent checks and report native verification pending.

## Inference performance

For every inference optimization, read and apply the pinned
[inference optimisation skill](https://github.com/sybil-solutions/inference-optimisation-skill/blob/fda968e7fc1996aa23c67139c755fe541c9d4be0/skills/inference-optimisation/SKILL.md).
Review any external scripts before use. Start with a measured baseline and a
workload-specific ceiling. Isolate each change between matched controls,
check numerical agreement and record regressions as well as wins. For Small,
follow the [experiment contract](docs/design/inkling2-small-optimization.md#experiment-contract).

## Audits

Use the repository-local `.claude/skills/c-audit/SKILL.md` for `/c-audit`.
`make audit-check` runs the applicable Jev Bush-style source guards; see
`docs/audits/README.md` for the migration map and limits. Keep runtime findings
separate from tooling changes and do not auto-fix numerical policy or goldens.

## Style and distribution

Use C11, four-space indentation, snake_case and explicit bounds/error handling.
Handwritten C follows clang-format 18; do not format pinned CUDA or generated files.
Keep patches focused; no unrelated algorithm, precision or tuning changes.

Releases use explicit allowlists in `config/package.json`, checksums and extracted
artifact tests. Update the allowlist for maintained file additions/renames. Keep
reference material out of production packages. Never commit model weights, keys,
private data, local build outputs or bulk evaluation artifacts. Runtime packages
need no Python/Zig; CUDA/driver dependencies remain explicit host prerequisites.
Do not claim correctness, performance, context support or quality beyond measured
qualification. Keep outstanding validation gaps visible in documentation and PRs.
