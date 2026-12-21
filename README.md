# Inkleberry Finn

<p align="center">
  <img src="logo.png" alt="Inkleberry Finn" width="520">
</p>

**A native CUDA inference engine with OpenAI- and Anthropic-compatible serving for Inkling-2-Mini.**
Run an interactive coding agent on the fast single-stream path, serve two
concurrent requests with batched decoding, or send a screenshot and ask the
model what it sees. Use the Linux server or embed the C11 provider in your own
application.

[Download v0.5.0](https://github.com/artalis-io/inkleberry/releases/tag/v0.5.0) ·
[Quickstart](#quickstart) · [Vision](#ask-about-a-screenshot) ·
[Benchmarks](#measured-performance) · [Small research](#inkling-2-small--experimental-text-inference) · [C SDK](#embed-in-your-application)

## Choose how to serve

| Workload | Mode |
| --- | --- |
| **Interactive chat and coding** | The default latency policy runs one request at a time. Text execution supports CUDA graphs and optional fixed or adaptive speculative decoding. |
| **Concurrent text clients** | The opt-in throughput policy batches up to two independent requests. Choose grouped autoregressive decoding with optional FIFO lane refill and bounded prompt slices, or fixed-cohort MTP1 speculative decoding. Each request streams and can be cancelled independently. |
| **Screenshots and visual tool results** | Enable the FP32 vision encoder to send inline PNG or JPEG alongside a prompt and receive text. The 512-cell default suits crops. Opt into 5,184 cells for a full 3840 × 2160 frame. Pi integration supports screenshot tool results, history compaction, and labeled before-and-after comparisons. |

The OpenAI Chat Completions and Anthropic Messages APIs provide streamed and collected responses, tool calls,
canonical token counting, readiness, and metrics. It supports standalone API-key
authentication and an explicit gateway-managed loopback mode for colocated
Herding Sparks deployments. [HTTP API and limits](docs/serving-transport.md) ·
[Anthropic Messages](docs/anthropic-messages.md) ·
[Serving profiles](docs/fixed-cohort-serving.md) ·
[Gateway mode](docs/gateway-managed-serving.md)

## Quickstart

Pick the packaged CUDA server for your hardware from the
[v0.5.0 release](https://github.com/artalis-io/inkleberry/releases/tag/v0.5.0).

| Hardware | Linux serving archive |
| --- | --- |
| RTX PRO 6000 Blackwell Max-Q | `x86_64-cuda-sm120a-serving` |
| DGX Spark GB10 | `aarch64-cuda-sm121a-serving` |

Verify the archive against the published `SHA256SUMS`. You’ll need a compatible
NVIDIA driver, CUDA runtime and cuBLAS, plus an external Inkling-2-Mini
safetensors checkpoint and tokenizer. From the extracted archive directory:

```sh
export CUDA_VISIBLE_DEVICES=GPU-APPROVED-ID
export INKLEBERRY_SERVE_MODEL=/absolute/inkling-2-mini
export INKLEBERRY_TOKENIZER_SHA256='<verified tokenizer.json SHA-256>'
export INKLEBERRY_WEIGHTS_SHA256='<verified safetensors SHA-256>'
export INKLEBERRY_API_KEY_FILE=/absolute/inkleberry.key

bin/inkleberry-serve --check-config
bin/inkleberry-serve --serve
```

Use a private credential file with mode `0600`. The server binds to loopback
on port 8080 by default. From another shell, with the credential path set there
too:

```sh
curl -fsS http://127.0.0.1:8080/health/ready
curl --fail-with-body http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $(cat "$INKLEBERRY_API_KEY_FILE")" \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-mini","messages":[{"role":"user","content":"Hello"}],"max_tokens":128,"stream":true}'
```

For B=2 serving, set `INKLEBERRY_SERVE_POLICY=throughput` before launch. The
[serving policy guide](docs/serving-operations.md#workload-recipes) covers
greedy AR, lane refill, and the additional verified artifact setting for
MTP1. For a supervised installation, see the
[Linux service guide](docs/serving-package.md).

### Ask about a screenshot

Add these settings before starting the packaged server. The checkpoint must
include its pinned vision metadata.

```sh
export INKLEBERRY_SERVE_POLICY=latency
export INKLEBERRY_SERVE_PROFILE=ar
export INKLEBERRY_SERVE_VISION=1
# Optional for one native 4K frame on a dedicated vision worker:
# export INKLEBERRY_SERVE_VISION_CELLS=5184
```

Send an inline `image_url` part and a text prompt to
`POST /v1/chat/completions`. The same messages work with `POST /tokenize`,
which counts image cells and chat framing. For shared interactive servers,
crop to the region that matters. Run full-frame UHD on a dedicated GPU if
text users need low latency. [Vision request examples, limits, and Pi setup](docs/serving-vision.md)

## Measured performance

### Inkling-2-Mini · text generation

Native single-stream measurements used NVFP4 weights, FP8 KV, and CUDA graphs.
The exact-copy workload used **8,199 prompt tokens** and **897 generated tokens**.
Figures are medians of five measured runs after warm-up.

| GPU | AR prefill | AR decode | Adaptive speculation with lookup |
| --- | ---: | ---: | ---: |
| RTX PRO 6000 Blackwell Max-Q | 10,474 tok/s | 218.5 tok/s | 835.6 tok/s |
| DGX Spark GB10 | 2,695.5 tok/s | 64.2 tok/s | 174.0 tok/s |

Exact copying favors prompt lookup. For prose or code generation, use the
autoregressive column as a reference for this workload and benchmark your actual
prompts. [Methodology and full results](docs/validation/sustained-phases-2026-12-01.md)

### Vision on RTX and DGX Spark

| GPU | Exact-answer screenshot suite | Native 4K cases |
| --- | ---: | ---: |
| RTX PRO 6000 Blackwell Max-Q | 20/21 | 6/6 |
| DGX Spark GB10 | 21/21 | 6/6 |

Both packaged runs used revision `ab865f7` with a 512-token answer budget.
The RTX miss was a 1080p answer that reached that limit. On DGX Spark, a
separate text GPU reduced median response time during UHD requests from
**20.51 s to 0.23 s**. The image response took about 21 s in both configurations.
[Vision qualification and shared-worker measurements](docs/serving-vision.md#keep-interactive-text-responsive)

### Inkling-2-Small · experimental text inference

The Small research driver runs the original checkpoint on a dual-GPU
workstation. Its 363 GiB of weights exceed the 192 GB of installed VRAM,
so the driver keeps frequently used experts on the GPUs and fetches
missing experts from host memory. The packaged server and public C SDK
still serve **Inkling-2-Mini**.

The experimental Small provider also runs two independent text streams
through a private Herding Sparks gateway. In an eight-hour run the
opt-in interactive profile retired all 6,810 requests, including 1,196
intentional disconnects. Its p95 maximum stream gap was **277 ms**,
above the 250 ms target. The two-layer throughput profile remains
the pilot default. See the [pilot runbook](docs/performance/small-decode/small-pilot.md)
and [gateway measurements](docs/performance/small-decode/provider-gateway.md)
for the isolated deployment and its limits.

On two RTX PRO 6000 Blackwell Max-Q cards with 512 GB of host RAM,
we measured one request at a time with 8,192 input tokens and 512
generated tokens. Each rate pools six warm requests with prefix reuse
disabled and excludes the first token produced during prefill.

| Small workload | Ordinary decode | Speculative decode |
| --- | ---: | ---: |
| Held-out agent templates | 40.25 tok/s | 60.75 tok/s |
| Repository code and documentation | 29.54 tok/s | 32.40 tok/s |

Repeated passages give the suffix predictor more chances to propose
several correct tokens at once. The GPU verifies those positions within
one request. [Independent request benchmarks](docs/performance/inkling2-small-results.md#decode-qualification--18-december-2026)
measure concurrent users separately.

A [separate prefill experiment](docs/performance/inkling2-small-competitive-assessment.md#matched-native-nvfp4x4-rotation-after-prompt-scan-changes)
processed fresh 21,800-token prompts at **2,344 tok/s** with a median
9.29 seconds to first token on an initialized engine.
[Decode measurements and reproduction](docs/performance/small-decode/frame-mix.md) ·
[Checkpoint and memory layout](docs/design/inkling2-small.md#checkpoint-and-hardware-evidence)

## What has been qualified

- **RTX text serving.** The pinned fixed-cohort MTP1 run completed eight hours
  with 11,007 admitted and retired requests, 579 active cancellations, 579
  deadlines, and zero dropped observations. Separate runs cover AR lane refill
  and bounded prompt slicing. [MTP1 soak](docs/validation/mtp-fixed-soak-2026-12-08.md) ·
  [AR serving qualification](docs/validation/http-prefill-2026-12-06.md)
- **Release artifacts.** v0.5.0 packages target Linux AMD64 and ARM64. The
  release qualification records native CUDA build, linkage, extracted package,
  and configuration checks. The dated model-backed results identify their own
  builds and profiles.
  [Release qualification](https://github.com/artalis-io/inkleberry/releases/download/v0.5.0/qualification.json)
- **Host and lifecycle.** Linux CI covers GCC, Clang, sanitizers, fuzzing,
  and TLA+/Lean lifecycle checks. Windows MSVC and clang-cl have host/SDK checks,
  with experimental Ampere inference on RTX 3090 Ti. macOS ARM64 has host-library
  and C/C++ consumer coverage.
  [Platform matrix](docs/release-readiness.md) · [Formal verification](docs/formal-verification.md)

## Embed in your application

The versioned C provider API exposes model and session ownership, capability
discovery, streaming callbacks, and request cancellation. Link the native
provider and CUDA dependencies for generation. The host SDK also ships as
`dist/ifn.h` and `dist/ifn.c` for direct C integration.

```sh
git clone https://github.com/artalis-io/inkleberry.git
cd inkleberry
make -j4
make check install-check
# NVIDIA build: use 121a for DGX Spark and 120a for RTX PRO 6000.
make -j4 CUDA_ARCH=120a inkleberry-generate infer-shared
```

The scheduler owns admission and batch membership. The native provider owns
execution and keeps each request’s numerical profile explicit. The HTTP server
uses a replaceable transport interface with a bundled Keel adapter.
[Build guide](docs/build.md) · [C ABI](docs/inference-abi.md) ·
[Embedding](docs/embedding.md) · [Architecture](docs/project-structure.md)

<details>
<summary>Project layout</summary>

```text
include/          Public C ABI, SDK and serving contracts
src/              Model, engine, provider, platform and serving code
cuda/             CUDA kernels and native bridge
apps/serve/       Server configuration and composition
cli/ · examples/  Native tools and C/HTTP examples
deploy/           Linux service configuration and release activation
dist/             Generated two-file C SDK
abi/ · config/    Bridge schema, source inventory and package allowlists
mk/ · scripts/    Build policy and toolchain entry points
formal/           TLA+ models and Lean proofs
test/ · fuzz/     Tests, fault injection and fuzz harnesses
tools/ · eval/   Package, benchmark and task qualification tools
docs/             Guides, contracts and dated validation records
vendor/           Pinned dependencies
reference/        Historical design and evidence
```

</details>

[Documentation](docs/README.md) · [Changelog](CHANGELOG.md) ·
[Engineering guide](AGENTS.md) · [Release notes](docs/release-notes-v050.md)

## License

[Apache-2.0](LICENSE). See [NOTICE](NOTICE) and
[third-party notices](THIRD_PARTY.md). Model and tokenizer assets are
distributed separately under their own licenses.
