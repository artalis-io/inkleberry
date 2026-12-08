# Fixed-cohort MTP1 endurance qualification — 8 December 2026

**Passed:** 28,845.527 measured seconds (8h 00m 45s), independent regrade passed,
and vLLM restoration verified with HTTP 200, active/running and zero restarts.
The private temporary credential was removed. This qualifies the exact pinned
source/configuration below, not every subsequent `main` revision. In particular,
the later serving fixes merged in PR #120 postdate this run.

The harness is pinned at `d0450c943480bb86242e01e085c2e0c0ef7f571e`, based on
runtime `23eecb546a0ae92c0f834abe8b33be0f53e1e98d`. Only qualification tooling,
regressions, documentation and source-package membership changed. Production
runtime, kernels, quantization, numerical defaults and Keel are unchanged.

## Executed short regression

On core-1's RTX PRO 6000 Blackwell, one loaded MTP1 worker completed a seeded
warm-up cycle and a measured cycle. Every cycle covers solo HTTP JSON, concurrent
copy/extraction SSE, tool round-trips with a peer, active cancellation with live
peer continuation, a two-second reader pause, a deliberately long deadline
stream and deterministic recovery probes after every episode.

- 44 admitted / 44 retired requests, including the runner's two initial probes.
- 38 ordinary receipts independently verified, two active cancellations and two
  deadline expirations. Every expected ordinary request completed cleanly.
- Correct tool/result identity, canonical input counts, output/usage, unique
  request/completion IDs and reconciled terminal records.
- Zero dropped diagnostic records, unexpected provider/notification failures,
  incomplete ordinary generations or retained work at the end.
- One measured complete cycle, approximately 49.89 seconds, after warm-up; total
  process duration approximately 193.87 seconds, including startup and regrading.
- Sampled host RSS peak approximately 597 MiB. Resource checkpoints passed the
  existing memory/descriptor/thread growth tolerances. This is not a leak proof
  or an isolated decode-throughput measurement.

The native deadline cases reached visible generation (approximately 5,000 output
tokens before expiry). Cancellation followed observed output on both members and
recorded the peer remaining active. No guessed cancellation delay or arbitrary
provider failure was accepted as an injection.

Local validation: `make check`, lint, 10 new CPU receipt/CLI/sampler regressions,
and all 8 existing AR receipt regressions passed. CPU tests do not establish
native correctness; the short result above was executed on the GPU.

## Long campaign and scope

The run completed **578 measured cycles**, plus warm-up: **3,474 episodes** in one
loaded worker. Independent grading reconciled **11,007 admitted / 11,007 retired**
requests, **9,847 ordinary responses**, **579 active cancellations** with peer
continuation, and **579 deadline expirations**. There were zero dropped diagnostic
records, unexpected provider/notification errors or unretired jobs.

All ordinary outputs, tool-result identities, canonical counts, usage and unique
request/completion IDs passed. A second independent regrade used a separate
output directory, rechecked source/artifact hashes and reconfirmed the pass; it
did not rerun inference or modify the original raw wire/history files.

The 49,503 resource samples showed host RSS 597.797–600.551 MiB and device memory
17,096–18,774 MiB across active/idle work. Equivalent settled checkpoints grew
only 0.230 MiB in RSS, with zero GPU-memory, descriptor or thread growth. Threads
remained at eight; descriptors ranged from 45 to 48. These are sampled stability
observations within the existing qualification tolerances, not a leak proof or
an isolated decode-throughput claim. Per-workload and hourly latency distributions
remain in the machine-readable receipt.

The fixed-mode settings are explicit: greedy MTP1, physical B2, no refill, sliced
prefill or prefix reuse, maximum cohort wait 100ms, request deadline 20s, queue
wait 5s and stalled-writer threshold 5s. No production defaults were changed.
This does not qualify pending-prefill cancellation, dynamic MTP admission, other
GPUs or broad model quality. The earlier shared free-form JSON-compliance failure
remains documented in [the HTTP qualification report](mtp-serving-2026-12-08.md).

The owned controller uses a bounded transient user unit and retained SSH login;
it does not enable lingering or install a persistent service. It admits the GPU
only after a verified idle window and pauses/restores vLLM exclusively through
hsctl. No unrelated process, node provisioning or gateway configuration changed.

Evidence and progress:

- [Short and eight-hour machine-readable report](mtp-fixed-soak-2026-12-08.json).
- Controller: `/Users/mark/artalis.io/data/ifn-mtp-soak-20261208/controller-state.json`.
- Remote raw data: `/data/scratch/ifn-mtp-soak-20261208/`.
- Long-run progress: `eight-hour/soak/progress.json` under that remote directory.

Final grading and service restoration are complete. Raw/private temporary
credentials are never committed. No production gateway configuration changed.
