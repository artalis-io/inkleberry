# Independent HTTP completion — 5 December 2026

The opt-in throughput policy now finishes HTTP cohort members independently.
After a native result seals, the worker retires that provider member and closes
its request before publishing completion. The HTTP coordinator can emit its final
JSON/SSE response and reclaim input storage while the peer continues.

A worker-owned release mask prevents later execution, cleanup and retry from
accessing a reclaimed slot. A fresh request can reuse that storage with a new
generation, but remains queued until the shared cohort owner closes. Active-job
count and dispatch authority are deliberately separate. Dynamic GPU admission,
concurrent prefill and numerical/kernel changes are outside this milestone.

## Executed qualification

Exact source, model and executable identities, run summaries and wire-receipt
hashes are recorded in the [machine-readable receipt](http-independent-completion-2026-12-05.json).

Built cleanly for sm_120a from `5fb55805f2d9278ce11676228d59a26477bf95b6`,
then ran one loaded server on core-1's RTX PRO 6000 Blackwell Max-Q (stock 300 W,
driver 620.70.10, CUDA 13.5.37), with the pinned external Inkling-2-Mini model.

- One warmup plus five measured short pairs: twelve responses matched solo
  content, finish and independently counted usage.
- Six long pairs: copy produced 2,561 tokens, extraction 1,537. Every response
  passed the frozen strict task scorer and matched its solo signature and usage.
- In all six long pairs, extraction finished while copy was still active. Metrics
  showed one active job; a fresh ALPHA probe reused HTTP storage and queued while
  that peer continued. The new probe ran only after shared-owner cleanup and
  matched its solo baseline. No dynamic GPU lane refill occurred.
- Six two-turn tool exchanges, each paired with an ordinary text response, passed
  tool/continuation validation and independent input-token accounting.
- Five accepted disconnects cancelled exactly their own request; peers and later
  recovery probes stayed correct. Invalid sampling returned 400 before execution.
- All 74 admitted jobs retired; 75 terminal observations included the rejected
  request. No dropped observations, retained jobs/responses or queued work remained.
  SIGTERM exited with status 0.

Five measured long-pair end-to-end times:

| Member | Median | Minimum | Maximum |
| --- | ---: | ---: | ---: |
| Extraction | 11.052 s | 11.036 s | 11.061 s |
| Copy | 15.724 s | 15.700 s | 15.730 s |

These times include preparation and HTTP handling, not isolated decode throughput.
Unlike the earlier completion-barrier implementation, extraction no longer waits
for copy's final token. No controlled cross-version speedup is claimed.
Post-warmup observations were 16,664 MiB device memory, 592.87–595.38 MiB RSS,
45 descriptors and eight threads. These samples are not peak-memory measurements
or endurance qualification.

## Host tests and protocol checks

Executed: `make check install-check install-contract-check`,
`make serving-batch-check serving-batch-http-check` (seven socket cases),
`make reference-free-check release-check`, lint, and Linux clang
`make serving-sanitize serving-thread-sanitize SAN_CC=clang`.
The CPU provider double tests both lanes, stale IDs, reused input storage,
zero-live-job owner retention, failed retirement and cleanup retry after input
slots are freed/reused. Truncated or incomplete base/extension tables fail binding
before their unavailable fields are accessed. Unsupported providers fail readiness.

The existing serving TLA+ model now extends ProviderLanes: 39,528 safe states,
three expected failing mutants (early release, stale access, premature dispatch),
and witnesses for early HTTP release/reuse, cleanup recovery, and a shared owner
retained with zero live jobs. This is bounded protocol verification; no new Lean
arithmetic theorem or arbitrary C/CUDA/TCP proof is claimed. Existing formal CI
remains enabled.

## Reproduction, failure receipt and scope

Build: `make -j8 CUDA_ARCH=120a infer-shared .build/inkleberry-serve
.build/context-tokens`. Invoke `tools/qualify_cohort_http.py --help` with the exact
revision/source manifest, model, provider, counter, GPU UUID and a new output
path; use `--tools --long-output --long-cases copy extraction`.

The first launch was rejected before readiness because the operator supplied a
malformed weights checksum. Its failing receipt is retained as `http-01`; the
corrected command passed as `http-02`. No runtime/scorer relaxation was made.
Raw manifests, summaries and wire receipts are kept externally at
`/data/scratch/ifn-http-independent-20261205` and the local directory listed in the
JSON receipt. Credential files are removed by cleanup and omitted from evidence.
The temporarily stopped vLLM service is restored through hsctl after qualification.

This qualifies the listed RTX configuration and workload sequence. Default
singleton execution, provider implementation, numerical profiles, kernels and
Keel are unchanged. Fully dynamic lane admission, concurrent/chunked prefill,
and long-running mixed-cohort endurance remain subsequent work.
