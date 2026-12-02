# Inkleberry Finn

![Inkleberry Finn logo](logo.png)

Inkleberry Finn is a C11 inference library for Inkling-2-Mini, with checkpoint
loading, tokenization and native Blackwell GPU execution.
It provides explicit resource ownership, recoverable errors, streaming generation
and a versioned C interface for embedding in applications and serving layers.
See [library integration and qualification](docs/library-integration.md) for ABI,
diagnostics, artifact verification and model-backed release checks.

Current model support is Inkling-2-Mini. Native CUDA execution is tested on Linux
AMD64/RTX PRO 6000 Blackwell, Linux ARM64/GB10 and experimental Windows/Ampere.
Qualification remains device-, profile- and workload-specific. Host/SDK checks
cover Linux, macOS and native MSVC/clang-cl Windows. GPU kernels use CUDA C++20;
the C runtime needs neither Python nor Zig.

See the [documentation index](docs/README.md), [project structure](docs/project-structure.md)
and [release-readiness matrix](docs/release-readiness.md) for ownership, tested
configurations and remaining qualification gaps.

## Eight-hour serving qualification

**Passed** on the RTX PRO 6000 Blackwell Max-Q: one persistent worker, correct
scripted responses and cache reuse, bounded resources, cancellation cleanup and
consistent job accounting. The final result was independently regraded.

| Measure | Result |
| --- | ---: |
| Measured runtime | 8 h 00 min 07 s |
| Validated responses | 34,940 |
| Intentional cancellations | 8,735 |
| Settled host-memory growth | 0.53 MiB |
| GPU memory | 16.78 GiB, flat |
| Unexpected serving errors | 0 |

Warm-request median latency temporarily rose from 0.460 s to 0.952 s and returned
to 0.460 s. See the [full results and assessment](docs/validation/serving-endurance-2026-12-01.md)
for timings, workload coverage and exact source/artifact identities, or the
[machine-readable results](docs/validation/serving-endurance-2026-12-01.json).

## Build

```sh
git clone https://github.com/artalis-io/inkleberry.git
cd inkleberry
make -j8
make check install-check
make lint                         # clang-format 18
```

Development checks and generators use Python's standard library. CUDA builds
require the NVIDIA toolkit; the tested configuration is CUDA 13.5, `sm_120a`.

```sh
make -j8 inkleberry-generate infer-shared
./inkleberry inspect /external/model.safetensors
./inkleberry-generate /external/model-directory 'What is 2 + 2?' 128 nvfp4 fp8 graph
```

Use a reserved GPU when running inference. The public namespace is `ifn_*` / `IFN_*`, with `inkleberry` executables
and `libinkleberry` libraries. This replaces the pre-release names; no compatibility aliases are provided. Build, installation and validation
commands are in [the build guide](docs/build.md).

## Embed

Use the modular headers under `include/`, or the generated two-file distribution:

```sh
cc -O2 -std=c11 -Idist dist/ifn.c examples/inspect.c -lm -o inspect
./inspect /external/model.safetensors
```

`dist/ifn.h` and `dist/ifn.c` are generated from the canonical modules. Host input
APIs work with a C compiler alone; GPU inference additionally links the separately
compiled CUDA implementation. See [embedding](docs/embedding.md) and the
[versioned inference interface](docs/inference-abi.md).

## Project structure

The layout separates the inference library, production application and developer
qualification tooling. The remaining directories have distinct roles; generated,
optional and historical content is identified below. Build outputs are omitted.

```text
inkleberry/
├── include/                 Public C headers and versioned provider ABI
│   └── serving/             Optional lifecycle, HTTP and transport interfaces
├── src/                     Canonical library implementation
│   ├── core/                Allocation/errors, JSON and SHA-256
│   ├── platform/            POSIX/Windows clocks and file mapping
│   ├── model/               Checkpoints, tokenizer/chat, geometry and weight policy
│   ├── engine/              Execution, sampling, lookup and prefix state
│   ├── infer/               Provider implementation and export maps
│   ├── cuda/                Checked native adapters and host execution policy
│   ├── serving/             Lifecycle, protocol, model-tool and transport adapters
│   └── cuda_abi.h           Generated internal C/CUDA bridge declarations
├── cuda/                    Pinned CUDA C++ kernels and implementation bridge
├── abi/                     Internal bridge schema and generation contract
├── apps/
│   └── serve/               Production server entry point, options and log sink
├── cli/                     Inspection and native generation commands
├── examples/                Small public-library embedding examples
├── deploy/                  Opt-in service, configuration and activation/rollback
├── dist/                    Generated two-file embedding SDK: ifn.h and ifn.c
├── config/                  Source/package inventories and dependency policies
├── mk/                      Shared compiler, CUDA-profile and qualification rules
├── scripts/                 Toolchain environment entry points (MSVC)
├── tools/                   Build, audit, benchmark and qualification automation
│   └── pi/                  Optional real-client integration and isolated harness
├── test/                    Contract/fault tests, native clients and receipt graders
├── fuzz/                    Malformed-input fuzzing entry points
├── eval/                    Optional independent installed-ABI task assessment
│   ├── diagnostics/         Task/reference investigation
│   ├── sandbox/             Bounded generated-code execution
│   ├── tool_use/            Separate fixed tool-use regression harness
│   └── records/             Versioned assessment evidence; bulk data stays external
├── docs/                    Current contracts, guides and evidence indexes
│   ├── design/              Architecture proposals and design decisions
│   ├── audits/              Engineering audits and their scope
│   └── validation/          Dated, source-specific qualification receipts
├── reference/               Historical designs, benchmarks and reports
├── vendor/                  Reviewed, pinned third-party dependencies
├── .github/                 CI workflows and branch-protection policy
├── .claude/skills/          Repository-local engineering audit instructions
├── Makefile                 Main build/install/check entry point
└── VERSION                  Library/package version source
```

`cuda/` owns retained kernel mathematics; `src/cuda/` owns checked adapters around
it. Likewise, developer `tools/`, the model-tool adapter in `src/serving/tools/`
and the optional `eval/tool_use/` harness serve different purposes.

`dist/` is generated from canonical modules and checked in for embedding; edit
`src/` and regenerate with `make amalgamation`. `eval/` and `reference/` are excluded
from production source/runtime packages. Historical receipts remain useful for
provenance, but are not current API or operational instructions. Obsolete demo
media has been removed; previous versions remain available in Git history.

`tools/` and `test/` retain their existing command paths and named test families;
another broad relocation is unnecessary. See the [tool index](tools/README.md)
and [ownership map](docs/project-structure.md). `.build/`, root binaries/libraries,
compiler caches and optional client dependencies are ignored generated outputs.
Models, credentials and bulk experiment/customer data stay outside the source tree.

## Capabilities

- Read-only memory-mapped safetensors, checked tensor layouts and borrowed payloads.
- BPE tokenization and typed text conversations, with bounded UTF-8/stop filtering.
- Autoregressive and fixed/adaptive speculative generation; deterministic sampling.
- BF16/FP8/Q4 KV, CUDA graphs and explicit prefix reuse with isolation scopes.
- Request-owned cancellation, terminal results, capability discovery and budgets.

The current backend supports one prepared GPU session and one active generation
per process. Independent streams have separate state; scheduling belongs to the
caller. CPU generation and multimodal input are not implemented. An optional experimental
POSIX HTTP/SSE serving stack is available with a replaceable network transport.

HTTP [prefix reuse](docs/http-prefix-cache.md) is available as an explicit
credential-scoped opt-in with a provider-owned host-allocation budget. It remains
off by default; transport and inference mathematics are unchanged.

## Measured performance

### Sustained native phases

Directly observed synchronized prefill and sustained decode, with one warmup and
five measured repetitions per case. Inkling-2-Mini NVFP4, FP8 KV and CUDA graphs;
fixed uses four drafts, adaptive seven drafts plus prompt lookup. Kernels and
runtime defaults are unchanged.

Observed prefill throughput for the exact-copy prompts:

| GPU / actual prompt tokens | AR | Fixed | Adaptive |
|---|---:|---:|---:|
| RTX PRO 6000 Blackwell Max-Q / 8199 | 10,474 tok/s | 9,697 tok/s | 9,647 tok/s |
| RTX PRO 6000 Blackwell Max-Q / 32773 | 9,629 tok/s | 8,888 tok/s | 9,009 tok/s |
| DGX Spark GB10 / 8199 | 2,696 tok/s | 2,547 tok/s | 2,541 tok/s |
| DGX Spark GB10 / 32773 | 2,562 tok/s | 2,423 tok/s | 2,416 tok/s |

Qualified exact-copy decode, **897 generated tokens**, ending naturally at EOS:

| GPU / actual prompt tokens | AR | Fixed | Adaptive |
|---|---:|---:|---:|
| RTX PRO 6000 Blackwell Max-Q / 8199 | 218 tok/s | 607 tok/s | 836 tok/s |
| RTX PRO 6000 Blackwell Max-Q / 32773 | 198 tok/s | 569 tok/s | 807 tok/s |
| DGX Spark GB10 / 8199 | 64 tok/s | 136 tok/s | 174 tok/s |
| DGX Spark GB10 / 32773 | 56 tok/s | 127 tok/s | 166 tok/s |

Copy is particularly lookup-friendly; these are not general prose/code rates.
The frozen long-code tasks fail correctness/instruction-following, and some prose
cases also fail qualification. Failed cells have no qualified decode rate. The
full matrix therefore **does not pass quality qualification**. AR remains the
conservative default. See [phase results, failures and provenance](docs/validation/sustained-phases-2026-12-01.md)
and the [reproduction guide](docs/phase-benchmarks.md). The [RTX HF comparison](docs/validation/phase-hf-reference-2026-12-01.md)
reproduces several failures independently; two 8K native/reference discrepancies
remain under investigation. [RTX precision controls](docs/validation/rtx-precision-controls-2026-12-01.md) and
[frozen-state head replay](docs/validation/rtx-head-cross-replay-2026-12-01.md)
localize the code discrepancy to the weight/execution profile; its kernel-level
cause remains unproven. [Aligned layer traces](docs/validation/rtx-layer-traces-2026-12-01.md)
locate the first observed difference at the initial Q/R/G/S projection.
The [prepared-operand reference](docs/validation/rtx-projection-reference-2026-12-01.md)
finds its arithmetic residual small relative to the represented-weight delta.

### RTX precision trade-off (AR)

Matched 8K retrieval, 361 identical generated tokens, FP8 KV, graphs on, MTP off;
one warm-up and five measurements per case. Existing profiles retain mixed
experts; `exact` is BF16 dense, not an all-BF16 model.

| Profile | Held-out gates | Decode tok/s | Sampled device GiB |
| --- | ---: | ---: | ---: |
| NVFP4 | 10/12 | 218.5 | 16.78 |
| FP8 dense | 10/12 | 176.1 | 19.06 |
| BF16 dense (`exact`) | 11/12 | 141.3 | 20.09 |

All profiles passed all JSON, retrieval and compiled-C cases; failures were prose
word bounds. A cooled reverse-order check reproduced decode rates. **Keep NVFP4
as the default** on this evidence. See [full results, latency/prefill data and
limitations](docs/validation/rtx-precision-tradeoff-2026-12-01.md) and
[reproduction](docs/precision-tradeoff.md). This is not an HTTP or speculative benchmark.

### Persistent HTTP/SSE qualification

On the RTX, one loaded NVFP4 worker served **144 frozen task requests** with
exact native content/usage parity over collected HTTP and SSE, plus twelve
cancellation/recovery cycles. All 170 jobs reconciled and shutdown was clean.
Quality remained **10/12**: JSON, retrieval and compiled C passed at every tested
context; two existing prose word-bound failures persisted. Device memory stayed
at 16.78 GiB, with no descriptor/thread growth. Only Linux epoll was used.
See [results and limits](docs/validation/heldout-http-2026-12-01.md) and
[reproduction](docs/heldout-http-qualification.md).

### Earlier short-completion measurements

Inkling-2-Mini NVFP4, single GPU, FP8 KV and CUDA graphs; measured on
1 December 2026. Each case used one warmup and five measured runs. Fixed uses
four drafts; adaptive uses seven drafts with prompt lookup.

Median effective decode rates after the first native token:

| GPU / workload | AR | Fixed | Adaptive |
|---|---:|---:|---:|
| RTX PRO 6000 Blackwell Max-Q — prose | 241 tok/s | 237 tok/s | 255 tok/s |
| RTX PRO 6000 Blackwell Max-Q — code | 239 tok/s | 524 tok/s | 616 tok/s |
| DGX Spark GB10 — prose | 71 tok/s | 57 tok/s | 66 tok/s |
| DGX Spark GB10 — code | 71 tok/s | 123 tok/s | 137 tok/s |

These short completions contain 75 prose or 93 code tokens. Rates include
callback/verification/drain overhead; speculative bursts can favor the
post-first-token measurement. They are not sustained maximum throughput.

For the 8,846-token retrieval prompt, prompt tokens divided by median time to
first native token gives this **prefill approximation**:

| GPU | AR | Fixed | Adaptive |
|---|---:|---:|---:|
| RTX PRO 6000 Blackwell Max-Q | 10,294 tok/s | 9,506 tok/s | 9,516 tok/s |
| DGX Spark GB10 | 2,687 tok/s | 2,531 tok/s | 2,538 tok/s |

This includes first-token generation overhead; pure prefill time was not isolated.
Speculation benefits the measured coding/tool workloads, while AR remains the
conservative general-purpose default. See the [full results and methodology](docs/validation/serving-profiles-2026-12-01.md)
for HTTP latency, acceptance, memory, variability, quality checks and artifact identities.

## Distribution

```sh
make packages                    # source, embedding and host runtime archives
make runtime-gpu-package         # architecture-specific GPU runtime/SDK
make release-check               # build and exercise extracted artifacts
```

Packages use explicit file allowlists and checksum manifests. Model files,
reference material, experiments and private state are excluded. Runtime archives
contain no Python/Zig code. GPU packages declare their required driver/CUDA/cuBLAS
libraries; proprietary SDK/driver binaries are supplied by the deployment host.
See [release contents](docs/releases.md).

## Documentation

- [Contributor and agent guide](AGENTS.md) · [Claude Code guide](CLAUDE.md)
- [Naming and pre-release API transition](docs/naming.md)
- [Single-GPU RTX Blackwell / GB10 measurements](docs/validation/blackwell-gb10-2026-11-26.md)
- [Build and testing](docs/build.md)
- [Task-level semantic acceptance](docs/semantic-acceptance.md)
- [Repeatable C/architecture/model audits](docs/audits/README.md)
- [Experimental Ampere build profile](docs/experimental-ampere.md) — GPU qualification pending
- [Embedding and amalgamation](docs/embedding.md)
- [Checkpoint storage and memory mapping](docs/storage.md)
- [Inference API](docs/inference-abi.md)
- [Serving contract design](docs/serving-contract.md)
- [Experimental POSIX serving lifecycle core](docs/serving-lifecycle.md)
- [HTTP/SSE server and replaceable Keel transport (v3.6.0)](docs/serving-transport.md)
- [Serving metrics and persistent HTTP qualification](docs/serving-qualification.md)
- [Mixed long-prefill, tool and cancellation qualification](docs/mixed-http-qualification.md)
- [Fixed/adaptive HTTP qualification on RTX and GB10](docs/validation/speculative-serving-2026-11-30.md)
- [Observed prefill and sustained native decode](docs/validation/sustained-phases-2026-12-01.md)
- [AR/fixed/adaptive serving performance](docs/validation/serving-profiles-2026-12-01.md)
- [DGX Spark GB10 serving results](docs/validation/gb10-serving-2026-11-30.md)
- [Supervised Linux serving package](docs/serving-package.md)
- [Conversations and streaming](docs/conversation-streaming.md)
- [Native ABI schema](abi/README.md)

Historical designs and qualification receipts live
under `reference/`, outside the production distribution. Attribution and source
provenance are retained in [LICENSE](LICENSE), [NOTICE](NOTICE),
[THIRD_PARTY.md](THIRD_PARTY.md) and `UPSTREAM.json`.

Native Windows x64 MSVC/clang-cl build instructions are in [docs/build.md](docs/build.md#native-windows-x64). GPU architecture qualification remains separate from host portability.

Function tool calls: [serving adapter contract and opt-in configuration](docs/design/streaming-tool-calls.md).

Real coding-agent client: [Pi qualification and reproducible workflow](docs/pi-qualification.md).

Multi-turn coding reliability: [fixed Pi tasks, independent grading and loop budgets](docs/pi-reliability.md).
