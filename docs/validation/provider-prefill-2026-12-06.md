# Bounded provider prefill — RTX qualification, 6 December 2026

ID7 exposes deferred admission and explicit bounded prompt advancement through the
installed provider ABI. HTTP scheduling is not changed. The original ID3/5/6 and
singleton paths remain available; no kernels, quantization, numerical profiles or
Keel files changed.

## Executed native evidence

| Corpus | Deferred cohorts | Frozen member results | Slice calls | Early retirements | Partial cancellations |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short | 24 | 40/40 match | 145 | 16 | 2 |
| Long | 12 | 20/20 match | 50 | 8 | 2 |

Long cases compare complete natural sequences, including 5,247-token generations,
against the existing frozen B2 MMA corpus. Normal/reversed membership, solo
members, independent decode cancellation and independent retirement are retained.
Initial `begin` reports zero prompt/generation progress for both requests. Prompts
advance independently with decode ticks interleaved after another lane becomes
ready. Partial cancellation cases run both prompts past their first slice, cancel
one before generation, retire it, enqueue a fresh generation in the same slot and
reject the stale ticket. Both surviving and replacement 32-token sequences match
the frozen reference. The other lane remains attached throughout.

The shared provider and all harness-manifest source files still match tested
revision `4f75088`; later changes add host fault checks, ABI extent assertions,
formal refinement and documentation. Run source fingerprints were unchanged.
Model/tokenizer hashes, binary identity, raw receipt hashes and exact elapsed run
times are in the [machine-readable report](provider-prefill-2026-12-06.json).
These elapsed times are qualification duration, not a throughput benchmark.

Hardware: RTX PRO 6000 Blackwell Max-Q, GPU0 on `core`, sm_120a, CUDA 13.5.37,
driver 620.70.10, stock 300 W. NVFP4 weights and FP8 KV match the frozen model.

## Reproduction

Build natively on the qualified host, with the external safetensors checkpoint.
The GPU guard must approve an idle explicitly selected GPU. No application server
is force-stopped by these commands.

```sh
PATH=/usr/local/cuda/bin:$PATH make -j8 CUDA_ARCH=120a .build/infer-batch-native-shared
INKLEBERRY_TEST_GPU_UUID="$GPU" INKLEBERRY_TEST_TIMEOUT_SECONDS=1200 \
python3 tools/run_cuda_smoke.py .build python3 tools/run_batch_executor.py \
  "$MODEL" --gpu "$GPU" --baseline "$SHORT_FROZEN" --out "$NEW_SHORT" \
  --provider --sliced-prefill
INKLEBERRY_TEST_GPU_UUID="$GPU" INKLEBERRY_TEST_TIMEOUT_SECONDS=1200 \
INKLEBERRY_TEST_LONG_RUN=1 \
python3 tools/run_cuda_smoke.py .build python3 tools/run_batch_executor.py \
  "$MODEL" --gpu "$GPU" --baseline "$LONG_FROZEN" --out "$NEW_LONG" \
  --provider --sliced-prefill --long-output
```

Frozen source receipts are checked by the runner, not copied into the runtime.
The exact external directories and source provenance are recorded in the JSON.

## Host, ownership and protocol checks

Executed: `make check install-check install-contract-check`, installed C and C++
ID7 consumers, `infer-batch-check`, `batch-executor-check`, clang-format 18 lint,
reference-free/source audits, extracted release packaging, Linux ASan/UBSan and
modular/amalgamated fuzz smoke (3,000 runs per target). Additional final ASan
provider tests cover accepted enqueue failure, immutable result disposition,
pending close, retained attachments and close retry.

The first Linux sanitizer attempt selected an incomplete GCC installation and
failed to locate C++ headers. Selecting the existing GCC 13 toolchain for Clang
fixed the environment; no packages or global dependencies were installed.

`ProviderPrefill.tla` refines the existing native pending-lane model. TLC checks
71,214 bounded states, detects premature publication and reaches two-partial-prompt
and failure-recovery witnesses. Failure publication retains native borrows.
Existing native prefill and provider-refill/TLA+/Lean checks were rerun in their
original scopes. These models do not prove GPU arithmetic or arbitrary C memory
safety; the native and sanitizer checks are separate evidence.

## Limits and operations

The caller owns fairness and slice/decode ordering. A slice is bounded in prompt
tokens (at most 2048), not wall-clock time. No HTTP latency improvement, GPU memory
leak bound, new hardware qualification or throughput improvement is claimed.
HTTP integration and its controlled latency/resource qualification are next.

vLLM was idle before testing and was paused/resumed only through hsctl. Restoration was verified with
HTTP 200, active service and zero restarts; receipts are retained externally and
summarized in the JSON report.
