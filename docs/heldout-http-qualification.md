# Frozen held-out tasks over persistent HTTP/SSE

`tools/qualify_heldout_http.py` reuses the twelve frozen tasks and graders from
[the native precision study](precision-tradeoff.md). It starts an isolated
loopback server, loads NVFP4 once, and compares the ordinary HTTP and SSE paths
against the saved native NVFP4 capture. It never targets an existing service.
Keel source, dependency pins, inference, kernels, defaults and goldens are unchanged.
Only the native Linux epoll archive is admitted; no completion backend is used.

## Workload and acceptance

- JSON transformation, exact retrieval, compiled C and prose at natural short,
  approximately 8K and approximately 32K real prompt lengths.
- Identical input files, tokenizer/checkpoint, greedy AR, seed zero, top-p .95,
  FP8 KV, graphs, 65,536-token session capacity and 1,536-token output budget.
  No MTP weights, speculation, tools or prefix-cache reuse.
- One warmup and five measured requests per task **and** protocol: 144 requests.
  Seeded ordering changes task and protocol order without omitting repetitions.
- Two initial ALPHA/BETA baselines, twelve active-request cancellations (before
  output and after visible SSE content), and twelve recovery probes: 170 admitted
  jobs in the same worker. Before-output can include native request preparation;
  only after-output guarantees entry into generation. Native phase is not inferred
  from an HTTP gauge, and cancellation cannot preempt an in-flight kernel.
- Require exact native/HTTP content hashes, finish reasons and token usage;
  complete SSE terminals; distinct request/completion IDs; reconciled lifecycle
  observations; clean native cleanup and server exit. Ordinary errors fail the run.
  No worker recreation, retry-until-pass or changed prompts/goldens are permitted.
- Evaluate the original quality checks separately. A completed parity/recovery
  campaign can retain the native study's prose word-bound failures; it must not
  present these as passing quality. Generated C uses the same pinned offline,
  resource-bounded compiler sandbox and bounded controller capture.

The runner re-reads recorded requests, wire responses and lifecycle records.
Baseline/recovery responses are retained too, rather than trusting summary flags.
Before/after source, executable, provider, model and input identities are checked.
The epoll archive is checked and hashed; recorded build provenance associates it
with the server, not a cryptographically signed link attestation.

RSS, device memory, descriptors, threads, CPU time, utilization, temperature and
power are sampled nominally every 0.5 seconds plus query overhead, starting
after readiness; model-loading peaks are not measured. After a full
warmup block, identical-workload checkpoints allow at most 256 MiB RSS / 64 MiB
VRAM growth, four transient descriptors and no thread growth. These are explicit
qualification tolerances, not imposed production quotas or a memory-leak proof.
Report sampled peaks and HTTP wall latency; this is not isolated kernel throughput.

## Reproduce

Use a clean checkout or attested source archive, existing CUDA/compiler tools,
the approved local model, the native study's external `cases/` and NVFP4
`capture.json`, and an already-installed offline compiler image. No model or
bulk input/response/telemetry files belong in Git.

```sh
BACKEND=epoll make -j4 CUDA_ARCH=120a serving-native .build/context-tokens \
  install-infer-backend PREFIX="$PWD/.build/sdk"
python3 tools/qualify_heldout_http.py \
  --server "$PWD/.build/inkleberry-serve" \
  --provider "$PWD/.build/sdk/lib/libinkleberry_backend.so.1" \
  --counter "$PWD/.build/context-tokens" --keel-archive "$PWD/.build/libkeel.a" \
  --model /external/inkling-model \
  --cases /external/native-study/matrix/cases \
  --native-capture /external/native-study/matrix/nvfp4/capture.json \
  --code-image sha256:EXISTING_COMPILER_IMAGE_ID \
  --source-revision FULL_COMMIT_SHA --gpu GPU-APPROVED-UUID \
  --seed 5090 --output /external/new-heldout-http
```

Archives also require `--source-manifest`. The runner invokes the existing idle-GPU
guard and owned-process-tree supervisor, with a bounded 40-minute campaign.
An ephemeral 0600 credential file is removed at cleanup; credentials are not
written to the manifest/history. Source/model paths are external and immutable.
The server is always shut down; failure evidence stays in the new output directory.
Foreign GPU work invalidates the run and is never terminated.

Normal CPU CI runs the receipt-mutation tests without CUDA, Docker or model files:

```sh
make heldout-http-qualification-check
```

This verifies the selected NVFP4 text serving path. It does not qualify prefix-cache
scope isolation (reuse is disabled), tool execution, other precisions/GPUs,
concurrent GPU execution, completion backends, Internet exposure or TLS.

Executed RTX evidence: [1 December 2026](validation/heldout-http-2026-12-01.md).
