# RTX persistent held-out HTTP/SSE qualification — 1 December 2026

**Transport, native parity and recovery passed.** One worker served 144 frozen
held-out task requests with byte-identical native content, matching finish reasons
and token usage. All twelve cancellations and recovery probes passed. Quality
remains **10/12**, reproducing the native short/8K prose word-bound failures;
HTTP parity is not a claim that every quality gate passes.

## Source, configuration and execution

- Source: `277235cdc661e633f18822127cac3f44fb4fce8c`; parent `b645d96` (PR #44).
  Source archive/manifest and executable identities were verified before/after.
  Archive association is operator-attested, not a signed build attestation.
- `ssh core` resolves to `rtx-85b4`: RTX PRO 6000 Blackwell Max-Q GPU0,
  UUID `GPU-5a215cb3-57b0-0a6e-d511-e90bb05c0e05`; driver 620.70.10, existing 300 W limit,
  CUDA 13.5.37, GCC 13.3.0, native `sm_120a`. No driver/clock/power changes.
- Native Linux **epoll**, existing Keel 3.6.0 and unchanged dependency pin/source.
  No completion backend was used. The recorded archive contains `event_epoll.o`.
- NVFP4 AR, MTP off, global FP8 KV, graphs, 65,536 context, 1,536 output budget,
  temperature zero, top-p .95, seed zero. Original native `cases/` and capture;
  the pinned tokenizer/checkpoint hashes are unchanged. Tools/cache reuse disabled.
- 12 tasks × 2 protocols × (one warmup + five measured) = **144** task requests.
  Two clean baselines + twelve cancellations + twelve recovery probes = **170**
  admitted jobs. Same PID **11462**, one model load, no recreation/retry.
- Campaign elapsed **564.45 seconds** (about 9 min 24 s), including
  worker loading, post-run identity verification and offline C grading; build and
  initial input/source preflight are outside that duration. Exit status zero.

The compact [JSON report](heldout-http-2026-12-01.json) records artifact hashes, environment,
command, counts, latency distributions and resource evidence. Reproduction and
acceptance rules: [guide](../heldout-http-qualification.md).

## Task results

Each protocol has five measured samples per cell; medians below include HTTP body
transfer, native request creation/tokenization, prefill, generation and response
retirement. They exclude model loading and subsequent offline grading. This is
not a new isolated prefill/decode throughput benchmark.

| Task | Target / actual input tokens | Quality | Collected seconds | SSE seconds |
| --- | --- | --- | ---: | ---: |
| json | Short / 306 | Pass | 2.426 | 2.427 |
| json | 8K / 8206 | Pass | 3.364 | 3.362 |
| json | 32K / 32782 | Pass | 6.349 | 6.345 |
| copy | Short / 450 | Pass | 1.608 | 1.609 |
| copy | 8K / 8194 | Pass | 2.473 | 2.472 |
| copy | 32K / 32770 | Pass | 5.430 | 5.428 |
| code | Short / 176 | Pass | 1.187 | 1.188 |
| code | 8K / 8204 | Pass | 2.215 | 2.216 |
| code | 32K / 32780 | Pass | 5.088 | 5.086 |
| prose | Short / 91 | Word bounds fail | 1.815 | 1.816 |
| prose | 8K / 8199 | Word bounds fail | 3.248 | 3.249 |
| prose | 32K / 32775 | Pass | 6.817 | 6.816 |

All 144 responses match native content hashes and completion-token counts, with
valid complete terminals and unique HTTP/completion identities. JSON, retrieval
and compiled C each pass **3/3** contexts. Prose passes **1/3**: the short and 8K
responses contain six correctly ordered, complete paragraphs without runaway
repetition, but some paragraphs are under 70 words. These are existing native
failures, not new HTTP regressions; no prompt, grader or golden was retuned.
Earlier precision-sensitive code findings remain independent evidence.

Generated C passed the original signature/edge-case harness in the existing
pinned offline compiler image `sha256:179b6f6f2aca9f0dd2709890c4a1de9d7b1ff73d9e0c011ba89be62e9c150161`. A positive oracle was
verified before loading the worker. Sandbox/network/user/resource/output limits
are unchanged; no generated code ran directly on the host. Identical repeated
answers are not independent quality samples.

## Cancellation, accounting and resources

Six interruptions occurred after active admission but before visible output;
six followed the first visible SSE content. All twelve observations report entry into native
`request_run` and `IFN_CANCELLED` (11): zero generated tokens in each
before-output case, 2–3 in the after-output cases. This does not establish an
exact CUDA interruption point. Every clean ALPHA/BETA recovery matches the
initial same-worker content, finish and usage signature. Both input/output
receipts and final lifecycle records were independently re-read.

Final accounting reconciles **158 completed responses + 12 aborted injected
responses**, **158 successful jobs + 12 cancelled jobs**, **170 retirements**
and **170 native run samples**. No unexpected admitted outcome, output-limit,
incomplete-generation, observation drop, active/queued/retained job or retained
HTTP response remains. Ordinary errors would fail qualification; none occurred.

- 869 post-readiness samples, nominal 0.5 s plus query overhead.
  Loading peaks are **not measured**.
- Sampled device memory **17,184 MiB / 16.78 GiB**, unchanged at every checkpoint.
- Sampled host RSS peak **581.109 MiB**; first-to-last
  checkpoint growth **0.003906 MiB**.
- All six checkpoints: **45 descriptors, 8 threads**; no growth.
- GPU0 returned to **2 MiB**, GPU1 remained **26 MiB**, no compute processes;
  the temporary credential file was removed. No unrelated process/service changed.

## Validation and limits

Executed: 13 receipt-mutation tests on macOS and Linux; clean host/install/C++/ABI
checks; lint/reference-free/extracted release checks; ASan/UBSan; modular and
amalgamated fuzz smoke (3,000 runs per target). Raw logs are retained externally.
An initial build command raced the source transfer and found no Make target;
rebuilding after transfer completed passed. No model run occurred in that failed
preparation, and its log is retained separately. The model-backed campaign itself
completed on its first attempt without application retries or restarts.

Only test tooling, package membership and documentation changed. Inference,
serving runtime, Keel, CUDA, defaults, public interfaces and goldens are unchanged.
No new cache-scope, tool/SDK, other-device/precision, completion-backend, TLS or
Internet-exposure claim is made. Prefix reuse is disabled by the HTTP contract.
Bulk wire/source/build evidence remains under
`/data/scratch/ifn-heldout-http-20261201` and
`/Users/mark/artalis.io/data/ifn-heldout-http-20261201`, outside Git.
