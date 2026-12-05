# HTTP scheduler lane refill — RTX qualification

Native runtime source: `af27503b2011faad842d45e2ec9b557a8e126434`. Later closeout edits
only change tests, proof witnesses and documentation. No engine, provider, CUDA
kernel, quantization or Keel source changed in this milestone.

## Result

One loaded server completed 79 HTTP requests: 73 normal native jobs, five injected
disconnect cancellations and one expected pre-native sampling rejection. All 78
admitted jobs retired, with no unexpected provider, notification, rejection,
deadline or backpressure outcomes. The server exited cleanly.

Fifteen live-peer admissions refilled physical slot 0 six times and slot 1 nine
times. Six paired long-output trials (one warm-up, five measured) reproduced the
solo copy/extraction signatures and token usage exactly, with strict content
checks. Copy generated 2,561 tokens; extraction generated 1,537. Six two-turn
tool round trips and post-cancellation recovery probes passed.

Measured medians: short paired request 75.8 ms; first visible SSE output 31.9 ms;
long extraction 11.12 s and copy 15.46 s. These characterize this correctness
campaign; they are not decode throughput or a new optimization claim.

Warm RSS 592.7 MiB → 595.3 MiB; VRAM 16,664 MiB; descriptors 45 and threads eight.
The existing resource-growth gates passed. Configuration: RTX PRO 6000 Blackwell
Max-Q, greedy `grouped-mma-v1`, 32K reserved context, throughput policy, explicit
refill, no prefix cache, one GPU execution owner.

## Implementation checks

- Public-provider C regressions cover both lanes, HTTP storage generations,
  initial member compaction/solo, current ticket checks, deadline/cancellation,
  shutdown, pre/post-attachment failure, cleanup retry and closed-owner exclusion.
- Eight refill HTTP/SSE socket tests and seven default fixed-cohort socket tests
  pass, including the Prometheus family declaration. Existing singleton, install,
  boundary and configuration suites remain covered.
- Linux ASan/UBSan and TSan pass. Apple ASan hung in runtime initialization before
  `main`; Linux evidence is used.
- `ServingRefill` extends the existing provider model: 168,796 reachable states;
  dropped-mailbox and stale-input mutants fail; active-peer refill and owner-close
  witnesses are reached. This new refinement is TLC-only; existing Lean guard
  proofs retain their own scope. No arbitrary C11, fairness or numerical proof.

CI initially exposed the notification harness treating GCC unsigned atomic
exchanges as booleans. Its type-preserving seam and exact namespace allowlist
were fixed. Review also corrected the metrics family declaration before final
native qualification. A mistyped source revision was rejected by the archive
preflight before model load; the corrected source-pinned run passed.

## Reproduction and evidence

Use `tools/qualify_cohort_http.py` with the existing required server/provider,
model, counter, GPU UUID and source-identity arguments, adding:

```sh
--tools --long-output --long-cases copy extraction --refill --repetitions 5
```

Host checks: `make check install-check serving-http-check service-package-check`;
`make serving-refill-sanitize serving-refill-thread-sanitize` on Linux.
With the existing checksum-pinned proof tools configured, run
`make formal-serving-refill-check`.

[Machine-readable summary](http-lane-refill-2026-12-05.json) records artifact
hashes, source identity, counts and measurements. Full manifests and reports:
`/Users/mark/artalis.io/data/ifn-http-refill-2026-12-05`; remote native evidence:
`/data/scratch/ifn-http-refill-20261205/native-verified`. Credentials, model bytes
and runtime bundles are excluded from Git.

Default fixed cohorts and singleton latency remain unchanged. Sequential prefill
still pauses peers. GB10, Ampere and multi-hour refill endurance were not run.
Chunked prefill, latency-aware scheduling and batched HTTP speculation remain
separate milestones. vLLM was paused through hsctl and restoration is verified
separately before closeout.
