# Inkleberry Finn — Claude Code

Read [AGENTS.md](AGENTS.md) for the shared engineering contract. Check the
working tree and current branch, preserve existing work, and inspect the
canonical headers and build rules before editing.

## Choose the model first

The [source-built server](README.md#switch-models-at-startup) loads one
provider per process. Mini ships in v0.5.0. Small is available as an
experimental source build. Change models by draining, reclaiming GPU
resources and restarting with the matching checkpoint, provider and
profile. An HTTP request cannot switch weights.

## Inkling-2-Mini

- **Singleton text.** The default HTTP `latency` policy runs one request at a
  time through the native provider. Preserve the fast path, graph behavior,
  explicit arithmetic, and existing text goldens. AR is the default.
  Fixed/adaptive speculative profiles are opt-in.
- **Batched text.** The opt-in `throughput` policy serves up to two independent
  requests under one GPU execution owner. AR uses `grouped-mma-v1` with optional
  FIFO lane refill and bounded prompt slices. MTP1 uses
  `grouped-mma-mtp1-v1` with fixed cohort membership. The request keeps its
  numerical profile regardless of peer arrival. Preserve each member's
  history, cancellation, output backpressure, terminal result, and retirement.
  [Batching contract](docs/provider-batching.md) · [HTTP policy](docs/fixed-cohort-serving.md)
- **Vision.** Image requests use the explicit FP32 vision encoder and
  eager decoder profile on a latency/AR worker. The provider makes an owned
  canonical copy of the input pixels and spans during request creation. Serving
  owns PNG/JPEG decoding and HTTP token counting. The 512-cell default is suitable
  for crops. The 5,184-cell opt-in fits one native 4K UHD frame and shares its
  budget across the request. Image responses are text. Keep vision admission
  separate from text batching, speculative execution, and prefix reuse.
  [Vision provider API](include/ifn_infer_vision.h) · [Serving limits](docs/serving-vision.md)

## Inkling-2-Small

- **Hardware and scope.** The accepted internal pilot uses Linux x86-64,
  two RTX PRO 6000 Blackwell Max-Q GPUs and 512 GB of host RAM. The original
  NVFP4/MXFP8 checkpoint spans 363 GiB. Keep GPU expert caches warm across
  requests and histories private. Preserve the FP32 controls and
  [accelerated arithmetic contract](docs/performance/small-decode/accelerated-numerical-contract.md).
- **Serving.** The positional `small` profile serves `inkling-small` as
  greedy text with streaming, cancellation and ticketed slot refill.
  Default context is 8,192, configurable to 8,704 with separate 8,192
  input and 512 output caps. Vision, tools, prefix reuse and caller-driven
  prefill slicing are disabled. Single-request speculative benchmarks
  describe the research driver.
- **Schedules.** Select `pair-interleave 2` explicitly for the pilot default
  or `pair-interleave-start` for interactive use. Both require HTTP
  `throughput`, refill enabled and `INKLEBERRY_SERVE_PREFILL_SLICES=0`.
  The provider interleaves work at joined layer boundaries. The interactive
  build can emit peer tokens during initial admission. Keep scheduling
  and kernels frozen unless a reproducible defect requires a change.
- **Operations.** Follow the [pilot runbook](docs/performance/small-decode/small-pilot.md).
  Reserve and check both GPUs. Replace a poisoned worker before serving
  again. Gateway-managed mode requires a trusted private network namespace.
  Keep [HS fleet integration](docs/performance/small-decode/hs-integration-handover.md)
  separate from the isolated pilot.

## Ownership and changes

- The scheduler owns admission and cohort membership. The provider and native
  executor own numerical execution and GPU retirement. Keep model geometry,
  quantization, CUDA kernels, and transport orthogonal.
- Use the generic transport v-table. The supplied Keel backend is pinned at
  3.6.9 and concrete network types belong in its adapter. Model-specific tool
  framing stays in its own adapter. OpenAI and Anthropic wire formatting share
  the same serving lifecycle. [Project map](docs/project-structure.md)
- Use the `ifn_` / `IFN_` namespace for project-owned native symbols. Use
  injected allocators, checked arithmetic, and recoverable errors.
- Edit modular sources. Regenerate `dist/ifn.h` and `dist/ifn.c` with
  `make amalgamation`. Preserve CUDA pins, reversible namespace/host
  adaptations, and legal notices. Review formal source maps when editing a
  verified boundary and run the matching C and model checks.

## Qualification

Use dated evidence with the exact source revision, checkpoint, numerical
profile, platform, and package. The [Small gateway runs](docs/performance/small-decode/provider-gateway.md)
retired all 6,844 throughput and 6,810 interactive admissions in separate
eight-hour tests. Both missed the 250 ms p95 maximum stream gap objective
at 495 and 277 ms respectively. Report those separately from native decode
rates and Mini results.

For Mini, Linux AMD64 RTX PRO 6000 (`sm_120a`) has
singleton and B=2 serving evidence, including a fixed-cohort MTP1 eight-hour
soak. AMD64 RTX and Linux ARM64 DGX Spark GB10 (`sm_121a`) both passed all six
native 4K screenshot cases on the pinned vision run. The two-Spark isolated
vision/text trial is evidence for separate GPUs. The v0.5.0 archives have
separate build, linkage, and extracted-configuration checks.
[Release evidence](docs/release-notes-v050.md) · [Readiness matrix](docs/release-readiness.md)

Run relevant checks from AGENTS.md, including installed C/C++ consumers when
changing public contracts. Host tests and compiler checks cover their stated
scope. Native generation requires an approved idle GPU, the UUID guard
(`INKLEBERRY_TEST_GPU_UUID`), and external pinned artifacts. Keep checkpoints,
credentials, binaries, and bulk run logs outside Git.
