# Inkleberry Finn

<p align="center">
  <img src="logo.png" alt="Inkleberry Finn" width="520">
</p>

**A C11 inference runtime and HTTP serving stack for Inkling-2-Mini.**

Current release: [v0.1.0](https://github.com/artalis-io/inkleberry/releases/tag/v0.1.0).

Embed a versioned C provider in your application, or run the optional
OpenAI-compatible HTTP/SSE server. Inkleberry owns checkpoint loading,
tokenization, native CUDA execution and request lifecycle management, with
explicit ownership, bounded resources and recoverable errors.

[Build](#quickstart) · [Serve](#run-the-http-server) ·
[C API](#embed-in-your-application) · [Performance](#measured-performance) ·
[Verification](#verification) · [Roadmap](#roadmap) · [Documentation](docs/README.md)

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
one prepared GPU session and **one active generation per provider process**.
Independent request streams and queued HTTP clients do not imply parallel GPU
execution or continuous batching. CPU model generation and multimodal inference
are not implemented. Independent-request batching has separately qualified native
prototypes; it is not exposed by the provider or HTTP server yet. See the
[batching results](#native-batching-evidence) and [roadmap](#roadmap).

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

See [HTTP options, limits and API behavior](docs/serving-transport.md),
[metrics](docs/serving-qualification.md), [prefix-cache policy](docs/http-prefix-cache.md)
and [tool calls](docs/long-context-tools.md). For supervised operation, the
[Linux serving package](docs/serving-package.md) includes isolated instance
configuration, termination/restart handling and release activation/rollback.
Models, credentials, CUDA and host provisioning remain external.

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
Native fixed-cohort batching now has separate RTX qualification, including grouped
matrix/expert execution and forward CUDA graphs. Promotion into the public provider
and HTTP scheduler remains future work; the current execution limit is still one
active generation per provider process. These developments are on `main`; they do
not change the scope of the published v0.1.0 artifacts.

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

### Native batching evidence

Independent sequence histories and activations now share one loaded model and one
GPU executor in private qualification clients. Dense projections, controllers,
LM head and MoE expert work are grouped; stateful attention and recurrent histories
remain lane-owned. The legacy singleton path, CUDA kernel mathematics, public ABI
and production defaults remain unchanged.

On RTX PRO 6000 Blackwell Max-Q, the latest **forward-graph** qualification measured:

| Fixed cohort | Aggregate native decode | Median per-request steady p95 | Gain over matched eager grouped execution |
| --- | ---: | ---: | ---: |
| B=2 | 291.0–291.4 tokens/s | ~6.68 ms | 1.0–1.1% |
| B=4 | ~339.3 tokens/s | ~10.82 ms | ~1.0% |

Two monitored campaigns per width used the same eight-request queue, NVFP4 weights,
FP8 KV, greedy autoregressive decoding and teacher-forced continuations. Each warm
summary includes seven or nine measured queue samples and bracketed eager controls.
Cold capture costs are retained separately. These are aggregate native decode
measurements, not HTTP throughput, prefill rates or per-request tokens/s. Short-run
p95/p99 measurements are estimates, not serving SLOs.

Earlier expert grouping added approximately **5.5% at B=2 and 6.8% at B=4** over the
matched dense/controller/head MMA path. An earlier B=8 study reached ~346 tokens/s
with ~22.9 ms per-request p95, but did not include grouped experts or cohort graphs.
The newer expert/graph path is qualified at B=2/B=4 only; B=4 is a provisional
interactive research target, not a hard-coded scheduling policy.

The grouped MMA profile has a distinct numerical contract from legacy singleton
arithmetic. Independent higher-precision comparisons found lower projection error
on the captured operators; that is not a claim of universal model-quality superiority.
Once selected, a request's arithmetic must remain stable as peers join or leave.
Qualification includes scored arithmetic/JSON/code/retrieval tasks and exact
profile-local token agreement across widths, physical rows and occupancy changes.

The graph milestone passed **147 native short/long trials plus 114 reviewed-build
rechecks**, including cancellations, survivor lanes and legacy replays. Complete
natural outputs reached **3,411 / 5,247 / 2,720 / 3,733 tokens**, with frozen sequences
preserved. These counts describe the graph milestone, not an HTTP batching soak or
full reserved-context qualification.

See [numerical references](docs/validation/batch2-dense-reference-2026-12-03.md),
[scaling and tasks](docs/validation/mma-scaling-2026-12-03.md),
[long-output qualification](docs/validation/mma-long-output-2026-12-03.md),
[grouped experts](docs/validation/grouped-moe-2026-12-03.md) and
[cohort graphs and machine-readable receipts](docs/validation/cohort-graphs-2026-12-03.md).

### Persistent serving evidence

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
| TLA+ / TLC | 16 source-pinned protocol scopes; 200 configurations: 87 positive, 54 deliberate faults and 59 reachability witnesses. |
| Lean | 105 theorems covering independent policy and coverage propositions over actual C observations. |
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

See [verification coverage](docs/formal-verification.md),
[the closeout](docs/formal-closeout.md) and
[resolved maintenance findings](docs/formal-maintenance.md).

## Roadmap

The goal is a production-grade, bounded multi-request inference engine: qualified
model execution, predictable admission and latency, safe cancellation and resource
retirement, and reproducible deployment. Work below is planned unless explicitly
marked as native evidence above. There are no promised throughput figures or dates.
**Batched speculative decoding awaits a separate command; this roadmap does not
start its implementation.**

### 1. Bring qualified Mini batching into the serving stack

The [batching design](docs/design/batched-decode.md) owns the detailed contracts.
The proposed delivery sequence is:

| Stage | Deliverable | Gate before promotion |
| --- | --- | --- |
| Batched speculative decoding | Private per-sequence draft, verification, acceptance and commit state; independent EOS/cancellation; compatible graph execution. | Teacher-forced numerical checks and task correctness; greedy agreement within the selected profile, sampled-distribution checks where supported, accepted tokens per verification, matched AR/speculative throughput and p95/p99 latency. Keep AR independently usable if speculation has no benefit. |
| Public fixed-cohort provider | Additive, discoverable C batch interface with explicit plan/prepare/run/close, per-lane outputs and charged resource budgets. | Installed C/C++ consumers, capability/version checks, partial-preparation failures, allocation faults, cancellation and CUDA-completion-before-retirement tests. Preserve the existing singleton fast path and ABI. |
| Bounded HTTP cohort dispatch | Connect the provider to the existing serving lifecycle; independent streams, deadlines, backpressure and usage accounting. | Real concurrent HTTP clients, disconnect/cancel races, slow consumers, queue saturation, overload responses and cross-request/prefix-scope isolation. Measure admission delay, TTFT and end-to-end latency as well as native decode. |
| Continuous batching | Admit new work and retire completed lanes independently, with safe slot generations and reuse. | Mixed lengths, cancellations, stale handles/completions, starvation checks and prolonged churn. Select cohort width/dwell from latency budgets and memory, not a fixed preference for wider batches. |
| Chunked/concurrent prefill | Bounded prefill chunks interleaved with decode; independent sequence state under one GPU execution owner. | Cold/warm and short/long mixtures, decode-latency non-regression, fairness and actual full-context retrieval. Overlap must be measured; several streams alone do not prove useful concurrency. |
| Production batching release | Pinned artifacts, supported profiles, operator limits, metrics and recovery runbooks. | Repeatable mixed-workload HTTP soak; stable settled memory, bounded queue/output/KV/graph usage, shutdown/drain/restart and compatible-version rollback drills. Requalify supported devices separately. |

Track aggregate and per-request throughput, TTFT, p50/p95/p99 token intervals,
queue time, errors/cancellations, memory high-water marks and energy per output
token. Preserve replayable workload seeds and request histories when a gate fails.
Update existing TLA+/Lean models and C regressions when lifecycle contracts change;
formal checks supplement native numerical and serving qualification.

### 2. Add Inkling-2-Small with explicit memory tiers

**Inkling-2-Small is not supported today.** Start with text inference and treat
vision as a separate model-adapter milestone. The official
[Small checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Small) and
[MXFP8 variant](https://huggingface.co/thinkingmachines/Inkling-2-Small-MXFP8)
are separate inputs to audit and pin, not interchangeable with Mini's NVFP4 assets.

| Stage | Deliverable | Evidence required |
| --- | --- | --- |
| Architecture and capacity audit | Pin checkpoint/config/tokenizer revisions and licenses; inventory attention/recurrent state, routing, tensor layouts, quantization and sharded safetensors. Reuse kernels only where their contracts match. | Independent reference outputs/logits and format-decoder tests; a byte budget for weights, scales, KV, workspace, cache and staging. Check CPU ISA, host RAM, PCIe/NUMA topology and SSD capacity/bandwidth on each target. Do not select hardware from parameter count alone. |
| Correct Small execution | Narrow Small model adapter and validated shard/tensor lookup, with an explicit numerical profile and reference path. | Compare represented weights, operator results and end-to-end tasks against a trusted implementation before optimizing residency. Establish a resident GPU reference where it fits, or a separately validated slower reference; never call an unqualified offload path its own oracle. |
| GPU MoE expert cache | Keep hot immutable experts in bounded VRAM slots, initially using a simple measured replacement policy; keep suitable dense/shared tensors resident. | Exact all-selected-expert execution on hits and misses; model/layer/expert/format/device cache identity, concurrent readers, cold start, eviction pressure and cancellation tests. Pin in-flight entries until CUDA completion; protect graph pointers from slot eviction/reuse. Report hit rate and bytes transferred, not just tokens/s. |
| Host-RAM backing and transfers | Bounded host weight cache, pinned staging buffers and asynchronous host-to-device expert loading, with measured prefetch/compute overlap. | Budget page cache, pageable/pinned RAM and VRAM separately; test low-locality routing, cache thrash, copy failures and slow transfers. Measure demand bytes/token, achieved PCIe bandwidth, miss latency and host RSS. An mmap alone does not establish residency or a transfer-speed improvement. |
| CPU expert execution | Optional CPU compute for selected misses or deliberately assigned experts, separate from RAM-to-GPU loading. | Validate packing/quantization and CPU arithmetic independently; account for activation/result transfers and combine outputs in the specified expert order. Bound CPU threads and queues, qualify NUMA placement, and compare against GPU loading before choosing a policy. Report any distinct numerical profile explicitly. |
| SSD-backed streaming | Read immutable shard ranges into the bounded RAM/staging tier; prefetch only when useful and retain a demand-load correctness path. | Cold/warm storage runs, random versus sequential reads, page faults and read amplification, truncated/corrupt files, I/O errors, cancellation and bounded outstanding reads. Track SSD bytes/token, bandwidth and tail latency; keep model files immutable while referenced. |
| Joint serving qualification | Exercise Small batching and its residency policy under real mixed requests and memory pressure. | Long-context/task correctness, tenant/cache-scope isolation, CPU/I/O/GPU backpressure, graph safety and sustained HTTP soak. Publish separate capacity, quality and latency envelopes for each hardware/format/residency profile. |

The intended data path is **immutable SSD checkpoint → bounded host RAM/staging →
GPU expert cache**, with **CPU expert execution as a separate optional compute
path**. Weight-cache sharing is safe only for identical immutable model assets;
KV, recurrent state, drafts and output ownership remain request-local.

CPU execution remains opt-in. Before mixed execution, qualify CPU/GPU arithmetic
and placement invariance. If they cannot satisfy the selected numerical contract,
pin execution placement for the request instead of switching it under cache
pressure from other requests.

A cache miss must load every selected expert or use an explicitly qualified CPU
path. It must never silently drop an expert, change routing/top-k, substitute
weights or lower precision to meet a latency target. Cancellation stops new work
and publication; buffers still retire only after their CPU/I/O/CUDA users finish.

For each target, measure expert working-set locality and storage/transfer/compute
ceilings before committing to a placement policy. Demand bytes per emitted token
and measured bandwidth set an optimistic transfer-time floor; routing dependencies,
I/O latency and contention add cost, and overlap must be demonstrated. More RAM or
SSD capacity can make the model runnable without making it interactive. Do not
promise that Small fits, or performs acceptably, on one GPU or Spark before those
budgets and measurements pass.

### Architectural boundaries

- **Model adapter:** geometry, tensor roles, routing and supported numerical formats.
- **Residency/transfer layer:** immutable weight references, cache leases, budgets,
  storage reads and transfer completion; no HTTP or scheduling policy.
- **GPU/CPU executor:** numerical operations and completion fences; one explicit
  execution owner, with no implicit switch of arithmetic profile due to occupancy.
- **Provider/serving:** capabilities, request lifecycle, admission, fairness and
  backpressure. Keel remains a replaceable transport adapter; its types stay out of
  model, cache, execution and provider contracts.

Keep these interfaces narrow and driven by measured needs. Do not introduce a
second runtime, general distributed scheduler or new storage platform merely to
support expert caching. Begin with a correct demand-loaded reference, then retain
only optimizations that survive correctness, latency and resource-pressure gates.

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
