# Bounded prefill cursor and HTTP stall baseline — RTX

Qualified native runtime source: `4dc0e84df8b09e38e5bed867efca5d93a38b64e2`. Subsequent changes only
correct test fixtures/portability diagnostics and record evidence. The singleton
generation loop, provider ID6, kernels, quantization and Keel are unchanged.

## Existing HTTP behavior: measured

A strict exact-copy response is already streaming when a new prompt arrives.
Actual public-adapter input counts, greedy MMA, 32K reserved context, refill enabled,
no prefix cache; one loaded server. One warm-up and five measured panels per size,
with seven interleaved solo controls. Every complete output signature and usage
matches its solo baseline. These are visible SSE content-frame gaps, not necessarily
per-token GPU intervals.

| Incoming prompt tokens | Median maximum peer pause | Observed maximum | Median newcomer TTFT |
| ---: | ---: | ---: | ---: |
| 128 | 45.3 ms | 47.4 ms | 43.3 ms |
| 2,048 | 200.8 ms | 202.1 ms | 199.6 ms |
| 8,192 | 767.4 ms | 768.2 ms | 765.1 ms |
| 16,384 | 1,555.3 ms | 1,556.1 ms | 1,552.8 ms |

The full campaign passed: 91 HTTP requests, 90 admitted/retired jobs, including
five injected disconnect cancellations and one expected pre-native sampling
rejection. Readiness, recovery probes and clean shutdown passed.

All measured shapes are warmed before steady-state sampling. RSS was
570.75 → 570.88 MiB; VRAM stayed 16,664 MiB; descriptors 45 and threads 8 stayed
constant. Existing +256 MiB RSS / +64 MiB VRAM growth gates remain unchanged and
are checked after every fairness trial. The first attempt warmed only short
requests and failed the VRAM-growth gate (+70 MiB after large-shape initialization).
Its successful content/latency panels were retained, but it was not treated as a
passing full qualification.

## Native primitive: implemented and qualified

The private executor now has explicit `enqueue` and `prefill_step(ticket)`
operations. A pending prompt retains its lane/input and remains BUSY to result
and retirement. One step executes one existing <=2,048-token invocation or the
existing <=8-token tail/head, then synchronizes. Only the final head emits a first
token and enables decode. The caller chooses interleaving; no HTTP, queue policy
or timer enters the engine. Private histories bind directly, without per-token
history copies or extra executor device buffers. The cursor adds no per-slice
allocation; existing cuBLAS shape initialization is warmed and measured separately.

Frozen corpus qualification passed:

- Short/mixed: 24 cohorts, **40 exact member results**, four singleton replays,
  16 sliced schedules and 64 slice calls; longest prompt 8,844 tokens.
- Long output: 12 cohorts, **20 exact member results**, two singleton replays,
  eight sliced schedules and 24 slice calls. Complete natural output sequences
  match the existing frozen profile, including cancellations and lane positions.
- Real cancellation after 2,048 prompt tokens on both slots produces no generated
  token and preserves the peer's full frozen output.
- CPU planner tests exhaust lengths 1..65,536 for positive bounded progress and
  exactly one final head. Ownership/fault tests cover pending result/retire, stale
  tickets, cancellation, peer isolation, pending close retry and scope restore.
- Linux ASan/UBSan passes the instrumented owner suite. It first caught a stale
  callback owner pointer in the new test fixture; that fixture was corrected.
- `PrefillSlices` extends the existing lane/refill proof domain: 18,422 reachable
  states; premature terminal marking is rejected, and interleaving/recovery
  witnesses are reached. This is TLC-only and does not prove arithmetic or
  wall-clock fairness. Existing Lean guards retain their original scope.

The native GCC build exposed an unchecked planner-result initialization path;
its return is now validated. MSVC test consumers explicitly initialize output
records and compare matching status types. No numerical golden was changed.

## Reproduction

```sh
make check install-check batch-executor-check prefill-fairness-check
make SAN_CC=clang batch-executor-sanitize
# Existing checksum-pinned proof tools configured:
make formal-prefill-slices-check
```

Use the existing required path/GPU/source options for
`tools/qualify_cohort_http.py`, adding `--refill --prefill-fairness --repetitions 5`.
Native frozen-corpus runner: `tools/run_batch_executor.py --sliced-prefill`,
with the existing frozen B2 baseline, model, GPU and output arguments; repeat with
`--long-output` against the frozen long corpus. Use the existing idle-GPU guard.

[Machine-readable summary](prefill-fairness-2026-12-06.json) records source,
artifact/evidence hashes and measurements. Full evidence is external at
`/Users/mark/artalis.io/data/ifn-prefill-fairness-2026-12-06` and
`/data/scratch/ifn-prefill-fairness-20261206`. Model bytes, credentials and bulk
SSE output are not committed. vLLM pause/restoration uses hsctl; final health is
verified separately before closeout.

## Remaining gate

This milestone does **not** enable sliced prefill in HTTP or claim a measured
HTTP pause reduction. Next: an additive provider contract, then bounded serving
work selection and matched control/candidate/control latency qualification. Keep
ID6 synchronous admission and singleton defaults intact. Two simultaneously
pending prefills, wider cohorts, GB10/Ampere, multi-hour endurance, smaller chunk
geometry and batched HTTP speculation remain unqualified here.

See the [design and promotion gates](../design/chunked-prefill-fairness.md).
