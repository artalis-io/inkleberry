# Inkleberry Finn

<p align="center">
  <img src="logo.png" alt="Inkleberry Finn" width="520">
</p>

**A C11 inference runtime and HTTP serving stack for Inkling-2-Mini.**

Current release: [**v0.3.0**](https://github.com/artalis-io/inkleberry/releases/tag/v0.3.0).
Opt-in B=2 autoregressive or one-proposal speculative serving complements the
singleton fast path. Canonical token counting and explicit HS gateway-managed
loopback mode support integration without coupling inference to a network stack.
Latency serving and AR remain the defaults; numerical profiles stay explicit.
[Release notes](docs/release-notes-v030.md) · [Changelog](CHANGELOG.md) · [Qualification record](https://github.com/artalis-io/inkleberry/releases/download/v0.3.0/qualification.json).

The source-pinned [MTP1 eight-hour run](docs/validation/mtp-fixed-soak-2026-12-08.md)
passed with **11,007 admitted/retired**, **579 active cancellations**, **579 deadlines**
and **zero dropped observations**. Its exact recorded revision, rather than every
subsequent release build, is qualified by that campaign. Native HS deployment
qualification remains in the HS workstream.

Embed a versioned C provider in your application, or run the optional
OpenAI-compatible HTTP/SSE server. Inkleberry owns checkpoint loading,
tokenization, native CUDA execution and request lifecycle management, with
explicit ownership, bounded resources and recoverable errors.

[Build](#quickstart) · [Serve](#run-the-http-server) ·
[C API](#embed-in-your-application) · [Performance](#measured-performance) ·
[Verification](#verification) · [Documentation](docs/README.md)

## What you get

- **Native inference:** memory-mapped safetensors input, BPE tokenization,
  conversation formatting, streaming output and CUDA graphs.
- **Execution profiles:** NVFP4 weights; optional FP8/BF16 dense-weight profiles;
  BF16, FP8 or Q4 KV caches; ordinary autoregressive decoding and opt-in
  fixed/adaptive speculative decoding with prompt lookup.
- **An embeddable C interface:** opaque handles, injected allocators, explicit
  limits, request-owned cancellation and a versioned provider v-table.
- **A serving layer:** collected JSON and streaming SSE, bounded admission and
  output buffering, deadlines, cancellation, health/readiness and metrics.
- **Tool-call support:** an Inkling-specific framing adapter, independent of HTTP
  and scheduling. The caller executes tools; the server does not.
- **Optional prefix reuse:** explicit native cache scopes and authenticated HTTP
  policy. HTTP reuse is off by default.
- **Deployable artifacts:** generated C amalgamation, installed C/C++ consumers,
  checksummed source/SDK/runtime packages and an optional Linux systemd package
  with activation, readiness checks and rollback.

Current model support is **Inkling-2-Mini**. This is a model-specific engine, with
one prepared GPU session and **one GPU execution owner per provider process**.
Default HTTP serving remains singleton. The optional [provider cohort](docs/provider-batching.md)
can advance two independent requests under that owner. Opt-in
[throughput HTTP serving](docs/fixed-cohort-serving.md) dispatches B=2 cohorts, with optional [FIFO lane refill](docs/design/http-lane-refill.md);
default latency serving keeps the singleton fast path. Concurrent GPU prefill, CPU
model generation and multimodal inference are not implemented.

## Architecture

```text
HTTP/SSE server                 Embedded application
       │                                │
       ▼                                │
Serving lifecycle                       │
(admission, cancellation, output)       │
       │                                │
       └──────────────┬─────────────────┘
                      ▼
             Public C provider ABI
                      │
             Native C runtime
                      │
              CUDA execution
```

HTTP uses a separate transport v-table. The supplied adapter pins **Keel 3.6.0**;
Keel types and event-loop concepts stay inside that adapter. The provider and
runtime remain network-independent. Model-specific tool framing has its own
adapter boundary. See [project ownership](docs/project-structure.md),
[the inference ABI](docs/inference-abi.md) and
[the transport contract](docs/serving-transport.md).

## Quickstart

### Build the host library

Requires a C11 compiler and `libm`. Development builds also use Make, Python 3
standard library and a C++ compiler for header-consumer checks. The runtime and
embedding distribution require neither Python nor Zig.

```sh
git clone https://github.com/artalis-io/inkleberry.git
cd inkleberry
make -j8
make check install-check
```

### Run native GPU inference

Install a compatible NVIDIA driver, CUDA toolkit and cuBLAS independently.
Use an available, reserved GPU and keep model assets outside the checkout.
The model directory must contain the compatible Inkling-2-Mini
`model-00001-of-00001.safetensors` and `tokenizer.json`; arbitrary GGUF files or
other model architectures are not interchangeable inputs.

```sh
# RTX PRO 6000 Blackwell; use CUDA_ARCH=121a for DGX Spark GB10.
make -j8 CUDA_ARCH=120a inkleberry-generate infer-shared
CUDA_VISIBLE_DEVICES=GPU-APPROVED-ID \
  ./inkleberry-generate /absolute/inkling-2-mini \
  'What is 2 + 2?' 128 nvfp4 fp8 graph
```

The example selects NVFP4 weights, FP8 KV and CUDA graphs. Autoregressive decoding
is the conservative default; speculation is an explicit, workload-dependent
choice. Model files must remain immutable while mapped. See the
[build guide](docs/build.md) for toolchains, installation, Windows builds and
experimental Ampere configuration.

## Run the HTTP server

The optional server binds **loopback**. Supply external model assets and their
independently verified SHA-256 hashes. The example uses one operator-provided
bearer credential; it is one trust domain, not a multi-tenant identity system.

```sh
make -j4 CUDA_ARCH=120a serving-native install-infer-backend \
  PREFIX="$PWD/.build/sdk"

export CUDA_VISIBLE_DEVICES=GPU-APPROVED-ID
export INKLEBERRY_TOKENIZER_SHA256='<verified tokenizer.json SHA-256>'
export INKLEBERRY_WEIGHTS_SHA256='<verified safetensors SHA-256>'
export INKLEBERRY_API_KEY='<operator-provided credential>'

.build/inkleberry-serve /absolute/inkling-2-mini \
  "$PWD/.build/sdk/lib/libinkleberry_backend.so.1" 8080 ar
```

From another shell with the same credential configured:

```sh
curl -fsS http://127.0.0.1:8080/health/ready
curl --fail-with-body http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $INKLEBERRY_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-mini","messages":[{"role":"user","content":"Hello"}],"max_tokens":128,"stream":true}'
```

Health checks are unauthenticated; application and metrics endpoints use the
configured authorization policy. External access requires a separately managed
TLS/access layer. The API implements a documented OpenAI-compatible text/tool
subset, not every OpenAI endpoint or option. Interrupted/error streams must be
treated as failures, rather than successful partial answers.

[Public Python HTTP/SSE examples](examples/http/) cover streaming, disconnect
cancellation and bounded overload retries. `POST /tokenize` returns canonical
prompt counts without a generation job; `GET /health` aliases readiness for
backend gateways. Counting follows the same authentication policy as chat.
See [gateway integration](docs/design/client-gateway-integration.md) and
[operator recipes](docs/serving-operations.md#workload-recipes).

See [HTTP options, limits and API behavior](docs/serving-transport.md),
[operator quick guide](docs/serving-operations.md),
[metrics](docs/serving-qualification.md), [prefix-cache policy](docs/http-prefix-cache.md)
and [tool calls](docs/long-context-tools.md). For supervised operation, the
[Linux serving package](docs/serving-package.md) includes isolated instance
configuration, termination/restart handling and release activation/rollback.
Models, credentials, CUDA and host provisioning remain external.
Standalone packaged serving requires a private API key. Colocated HS deployments
can explicitly select [gateway-managed loopback serving](docs/gateway-managed-serving.md);
other processes in the same network namespace can bypass gateway policy.

### Choose a serving policy

| Policy | Execution | Intended use |
| --- | --- | --- |
| `latency` (default) | One singleton request; optional `fixed`/`adaptive` speculation | Interactive clients preserving the legacy numerical profile. |
| `throughput` (opt-in) | Up to two grouped-MMA requests, greedy AR | Concurrent clients; explicit refill enables admission into vacated lanes. |
| `throughput`, `PROFILE=mtp1` (opt-in) | Up to two grouped-MMA requests, one learned proposal each | Fixed cohorts with independent retirement; no refill or sliced prefill. |

For throughput, set `INKLEBERRY_SERVE_POLICY=throughput` before startup. Add
`INKLEBERRY_SERVE_REFILL=1` for lane reuse; bounded prompt slices then default on.
Omit `REFILL` when disabled. Prefix reuse must be disabled and the decode profile
must be `ar`. A solo throughput request keeps grouped arithmetic; peer arrival
never changes its numerical profile. Native B=4/B=8 and batched speculation are
not exposed by this HTTP policy. See [policy and limits](docs/serving-operations.md).

## Embed in your application

Use modular public headers and libraries, or the generated **`dist/ifn.h` +
`dist/ifn.c`** amalgamation. Public symbols use `ifn_` / `IFN_`.

```sh
# Checkpoint inspection using only the host amalgamation and system libraries.
cc -O2 -std=c11 -Idist dist/ifn.c examples/inspect.c -lm -o inspect
./inspect /absolute/inkling-2-mini/model-00001-of-00001.safetensors
```

GPU embedding additionally links the separately compiled CUDA archive and NVIDIA
libraries. The provider ABI supports capability discovery, owned sessions,
request streams and cancellation without importing HTTP or Keel. Close children
before parents; callback spans are borrowed and callbacks must return promptly.
See [embedding](docs/embedding.md), [the ABI contract](docs/inference-abi.md) and
[library integration](docs/library-integration.md).

## Platforms and qualification

| Target | Current evidence |
| --- | --- |
| Linux AMD64 · RTX PRO 6000 Blackwell Max-Q · `sm_120a` | Native and HTTP execution; strongest serving qualification, including a pinned eight-hour run. |
| Linux ARM64 · DGX Spark GB10 · `sm_121a` | Native and HTTP execution; separate numerical and operational qualification. |
| Windows x64 · MSVC / clang-cl · RTX 3090 Ti `sm_86` | Native host/build checks and experimental Ampere inference. POSIX HTTP serving is not qualified on Windows. |
| macOS ARM64 | Portable host library and consumer checks; no CUDA inference backend. |

The recorded RTX configuration uses CUDA 13.5; GB10 serving uses CUDA 13.0.
Build support, numerical behavior and serving qualification are separate claims.
Cross-device token sequences can differ. The
[release-readiness matrix](docs/release-readiness.md) records exact configurations,
known differences, model/task diagnostics and remaining gaps. Historical results
apply to their pinned inputs, not automatically to every later commit.

The **single-user, single-stream RTX milestone** has a
[source-pinned release candidate](docs/validation/rtx-release-candidate-2026-12-02.md).
Its installed artifact, HTTP/SSE behavior, recovery and version-to-version rollback
are qualified together. See [candidate reproduction](docs/release-candidates.md).
Fixed-cohort native execution and its optional provider extension are now
[qualified](docs/validation/provider-batch-2026-12-05.md). The opt-in HTTP path has
[RTX lifecycle and long-output evidence](docs/validation/fixed-cohort-http-2026-12-05.md)
and [independent HTTP completion with safe job-slot reuse](docs/validation/http-independent-completion-2026-12-05.md);
default latency serving still runs one generation at a time.
[Native lane refill](docs/validation/native-lane-refill-2026-12-05.md) is qualified
behind the private executor. The optional
[provider refill table](docs/validation/provider-lane-refill-2026-12-05.md) now
exposes it with generation-scoped ownership. HTTP scheduler refill is explicit
(`INKLEBERRY_SERVE_REFILL=1`); [RTX HTTP qualification](docs/validation/http-lane-refill-2026-12-05.md)
covers live-peer admission, long outputs and recovery. Fixed membership remains the default.

[Bounded native prefill](docs/validation/prefill-fairness-2026-12-06.md) is now
qualified behind private entry points. Optional provider ID7 now exposes explicit
bounded prompt slices and deferred admission. [HTTP integration within opt-in throughput/refill](docs/validation/http-prefill-2026-12-06.md)
reduces the measured 16K newcomer interruption from 1.553 s to 0.212 s, with about
40 ms higher newcomer TTFT. It is enabled by default with throughput/refill;
`INKLEBERRY_SERVE_PREFILL_SLICES=0` explicitly restores synchronous admission.
Default singleton/latency serving remains unchanged.

## Measured performance

Inkling-2-Mini, NVFP4 weights, FP8 KV, CUDA graphs; **8,199 actual prompt tokens**
and 897 output tokens on an exact-copy workload. Medians of five measured runs
following one warmup, with request cache reuse disabled:

| GPU | AR prefill, tokens/s | AR decode, tokens/s | Adaptive + lookup decode, tokens/s |
| --- | ---: | ---: | ---: |
| RTX PRO 6000 Blackwell Max-Q | 10,474 | 218.5 | 835.6 |
| DGX Spark GB10 | 2,695.5 | 64.2 | 174.0 |

Copying is particularly favorable to prompt lookup. These rates are **not general
prose/code throughput** or HTTP concurrency measurements. Prefill is a synchronized
native phase; decode includes post-prefill delivery/drain. The full long-output
quality matrix does not pass, so failed cases are not advertised as qualified
throughput. See [methods](docs/phase-benchmarks.md) and the
[full measurements](docs/validation/sustained-phases-2026-12-01.md) for 32K inputs,
fixed speculation, variability, quality results and exact source/model identities.

### Current batching release status

RTX receipts cover B=2 HTTP cohorts, independent completion, FIFO lane refill,
bounded prompt slices, disconnects and recovery. AR throughput uses the explicit
`grouped-mma-v1` numerical profile; it does not silently replace legacy singleton
arithmetic. Native wider-cohort results do not establish additional HTTP widths. Fixed B2
MTP1 has its own explicit serving profile and qualification below.

The first mixed-cohort endurance run stopped early on dropped observations. A
logger-fix rerun completed eight hours with zero drops but failed independent
grading on 37 deadline/cancellation cases. The corrected run
[passed its scoped endurance gate](docs/validation/cohort-endurance-2026-12-07.md):
7,146 admitted/retired, all 340 intentional deadline expiries correctly classified,
and zero dropped observations. Both prior failures remain preserved.
See the [campaign timeline](docs/mini-release-checklist.md#endurance-and-revision-reconciliation)
and [timer regression evidence](docs/validation/deadline-timer-ordering-2026-12-07.json).
Current archive identities and build/package checks are recorded in the release
qualification asset. The measured v0.2.0 load/recovery envelope retains its older
source/configuration scope. See the [evidence matrix](docs/release-readiness.md).

The opt-in fixed-cohort `grouped-mma-mtp1-v1` profile also
[passed a source-pinned eight-hour HTTP soak](docs/validation/mtp-fixed-soak-2026-12-08.md):
11,007 admitted/retired, 579 active cancellations, 579 deadline expirations and
zero dropped observations. A fresh independent regrade passed and vLLM was
restored. This covers the recorded fixed B2 configuration; MTP refill/sliced
prefill, broader model quality and later runtime changes are separate gates.

### Historical singleton persistent serving evidence

A pinned RTX HTTP/cache qualification completed **8 h 00 min 07 s**, with 34,940
ordinary validated checks, 8,735 intentional cancellations and zero unexpected
serving errors. Settled host-memory growth was 0.53 MiB; sampled GPU memory stayed
at 16.78 GiB. Separate packaged-process crash/restart and activation/rollback drills
also passed. This measured revision predates the later notification fix and source
reorganization; it is historical evidence, not a new endurance run of current
`main`. [Report and machine-readable results](docs/validation/serving-endurance-2026-12-01.md).

## Verification

**The planned formal-verification milestone is complete and adequate for the
current host/runtime/serving lifecycle scope.** It is maintained alongside
regressions and real-device qualification.

| Evidence | Coverage |
| --- | --- |
| Original closeout: TLA+ / TLC | 16 source-pinned protocol scopes; 200 configurations: 87 positive, 54 deliberate faults and 59 reachability witnesses. |
| Original closeout: Lean | 105 theorems covering independent policy and coverage propositions over actual C observations. |
| C regressions and fault injection | Real entry points, ownership/error paths and compiled mutations checked against named failure oracles. |
| Required Linux CI | GCC, Clang, ASan/UBSan with fuzzing, TSan, lint and lifecycle TLC/Lean checks. |

The scopes cover cancellation, retirement, notifications, HTTP flow, shutdown,
startup, admission, cache isolation, handles, preparation, output rings, allocator
budgets, streaming, artifact extents, tool framing and deadline settlement.

These are bounded models with explicit caller, provider and fairness assumptions.
They do not constitute a whole-program C/compiler proof or verify CUDA arithmetic
and model quality. Changes to an owning boundary require reviewing its model/source
mapping and regressions. Further formal work starts from a concrete risk or changed
contract, rather than adding models indefinitely.

The [diagnostics logger](docs/formal-logger.md) has a separate follow-up protocol
for modular counters, wake hints and write/discard shutdown dispositions. It does
not inherit the serving output-ring proof or establish durable log persistence.

See [verification coverage](docs/formal-verification.md),
[the closeout](docs/formal-closeout.md) and
[resolved maintenance findings](docs/formal-maintenance.md).

## Project layout

```text
include/          Public C APIs; separate serving/transport contracts
src/              C runtime, model, provider, platform and serving modules
cuda/             Native CUDA C++20 kernels and bridge
apps/serve/       HTTP server composition, configuration and logging
cli/ · examples/  Command-line tools and public API consumers
dist/             Generated C header/source amalgamation
config/ · mk/     Source inventory, dependency pins, packaging and build policy
abi/              Internal CUDA bridge schema
deploy/           Optional Linux service configuration and release activation
formal/           TLA+ models and Lean proofs
test/ · fuzz/     Contracts, regressions, fault injection and fuzz harnesses
tools/            Development, packaging and qualification helpers
eval/             Optional independent task assessment; not runtime code
docs/             Current contracts, designs and dated validation receipts
vendor/           Pinned dependencies
reference/        Historical design/evidence, outside production packages
```

The [project map](docs/project-structure.md) details ownership and dependency
boundaries. Canonical modular sources drive the generated distribution; edit
sources, then regenerate with `make amalgamation`.

## Development and distribution

```sh
make lint                         # clang-format 18
make sanitize
make thread-sanitize
make fuzz-smoke amalgamation-fuzz-smoke
make generated-check amalgamation-check
make source-package
```

Linux checks are required for merging. macOS portability is an optional manual
workflow. Model-backed tests require external assets and an explicitly reserved
GPU; CPU CI does not qualify native execution. Packages use explicit allowlists,
checksums and extracted-consumer checks. See [build and CI](docs/build.md),
[releases](docs/releases.md) and [engineering guidance](AGENTS.md).

## Documentation

| Task | Start here |
| --- | --- |
| Build, install or embed | [Build](docs/build.md) · [Embedding](docs/embedding.md) · [C ABI](docs/inference-abi.md) |
| Serve and operate | [Serving contract](docs/serving-contract.md) · [HTTP](docs/serving-transport.md) · [Linux package](docs/serving-package.md) |
| Understand qualification | [Release readiness](docs/release-readiness.md) · [Verification](docs/formal-verification.md) · [Validation receipts](docs/validation/) |
| Measure or diagnose | [Phase benchmarks](docs/phase-benchmarks.md) · [Precision trade-off](docs/precision-tradeoff.md) · [Metrics](docs/serving-qualification.md) |
| Navigate the implementation | [Project map](docs/project-structure.md) · [Full documentation index](docs/README.md) |

## License

Code is licensed under [Apache-2.0](LICENSE). Retain [NOTICE](NOTICE) and the
applicable [third-party notices](THIRD_PARTY.md); dependency provenance is recorded
in [UPSTREAM.json](UPSTREAM.json). Model weights and tokenizer assets are external
and remain subject to their own licenses.

## Batching contracts

The additive [provider batch extension](docs/provider-batching.md) exposes a
fixed B=2 cohort with independent requests, streams and cancellation, explicit
`grouped-mma-v1` arithmetic and retained cleanup ownership. A solo member keeps
the same MMA profile. The base ABI and legacy singleton fast path are unchanged.
[Opt-in throughput serving](docs/fixed-cohort-serving.md) uses this extension for
fixed HTTP cohorts by default, or bounded FIFO lane refill when explicitly enabled.
Bounded prompt slices default on with refill; concurrent GPU prefill and batched HTTP speculation are deferred.
