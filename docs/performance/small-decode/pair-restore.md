# Small P4 post-prefill expert restoration

Client `857f6d61316ddb943893a3ca9c95d67085a14590` on top of the
[scan study](pair-scan.md) at `2ce89397f78bbccdcaa1499051597b423cadc771`.
Only the experimental native harness exposes this experiment. The installed
Small provider remains single-request. No Mini, kernel, precision or ABI
changes.

## Question

Can we move enough expert uploads out of the first decode ticks to repay
the cost of restoring experts before returning the second prompt prediction?
A useful candidate should improve early response time **including** that
work, preserve overall time and reduce the decode tail across both orders.

The development trace from [P4](pair-retention.md) showed no absent experts
at the maximum combined prompt score. On those routes, whole-prompt score
alone left little room for restoration. We instead ranked absent experts
used by the last 32 positions of either prompt. Each occurrence adds eight
points to the combined score for selection only. Ties use ascending layer
then expert ID. No future decode routes enter the selection.

The owner keeps 128 candidates per GPU and uses the existing scan upload
and drain operations on the two stripes in parallel. Whole experts must fit
within 2 GiB per GPU. Each NVFP4 expert is 17,915,904 bytes and each MXFP8
expert is 32,845,824 bytes. The cap therefore limits the work before list
length can bind. The 48 × 384 16-bit counters add 36 KiB per stripe on the
host. No extra VRAM pool or pinned staging allocation is required. A failed
upload or drain leaves the worker poisoned and fails admission.

## Replay and ceiling

On the original development pair, replay predicted 3.98 GiB of restoration
to save 1.64 GiB of decode uploads in AB and 1.18 GiB in BA. The first
eight ticks accounted for 1.19 and 0.96 GiB of those savings. A smaller
512 MiB per GPU cap predicted about 0.55 and 0.48 GiB less decode traffic
at a cost of about 0.99 GiB. We chose the larger cap to test whether
improving the critical path could outweigh extra traffic.

At 107.1 GiB/s aggregate, 3.98 GiB alone requires about 37 ms at the
historical pinned-copy rate. For the larger candidate to break even,
the displaced transfers must cost roughly 2.4–3.4 times as much per byte
on the decode critical path as the proactive transfers. These are replay
estimates on different inputs, without a model of overlap.

## Measurement

The three pairs, oracle inputs, two GPUs, serving isolation and definitions
match [the scan study](pair-scan.md). The two isolated controls precede
scan AB/BA, restore AB/BA and scan AB/BA in one persistent worker per
study. Each arm has six observations across three pairs. No prefix reuse.
The scan policy and combined scores stay active throughout paired execution.

Prompt elapsed and upload counters include restoration. The separate restore
timer covers selection, staging and both drains. It excludes collecting route
counts during prefill. Never add that timer again to prompt or total elapsed.
First-eight time sums the first eight paired decode intervals, excluding the
two first predictions. A paired tick produces one token for each request.
Every change is relative to the mean of the same order's neighbouring
controls. All 27 resamples of the three whole pairs preserve both orders.
Cache state carries between panels, so compare the trailing control
separately where the leading control inherits a different working set.

## Decision

Reject proactive restoration for the default path. Keep the experiment
available via `--restore`. The two stripes together uploaded about 3.98 GiB
in 152.3–153.6 ms per pair. Median decode traffic fell by just 1.14 GiB.
The incoming request waited longer in all six comparisons. Measured from
the start of the second prefill through eight decode ticks, the median
penalty was 149.7 ms. Comparing only to the trailing control still gave
a 144.5 ms penalty. No extra copies are enabled in the scan control.

| Metric | Median paired change | Whole-pair resampling range |
|---|---:|---:|
| Decode uploads | −1.13% | −1.35 to −0.37% |
| First eight ticks alone | −3.37% | −4.76 to −1.07% |
| Second prefill through eight ticks | +1.57% | +1.57 to +1.62% |
| Second prefill through completion | +1.19% | +1.00 to +1.45% |
| Both prefills plus decode | +0.66% | −0.03 to +0.66% |
| Aggregate decode tok/s | −0.11% | −1.07 to +0.23% |
| p95 tick time | −0.38% | −1.75 to +0.92% |
| p99 tick time | −2.82% | −4.52 to +7.87% |

| Pair | Decode GiB saved | First eight ticks Δ ms | Incoming through eight ticks Δ ms | Incoming through completion Δ ms |
|---|---:|---:|---:|---:|
| 0 AB | 1.11 | −21.7 | +121.3 | +98.0 |
| 0 BA | 1.17 | −23.1 | +151.9 | +192.2 |
| 1 AB | 0.67 | +0.9 | +146.4 | +250.9 |
| 1 BA | 0.47 | −11.2 | +151.8 | +207.5 |
| 2 AB | 1.46 | −16.1 | +153.4 | +153.5 |
| 2 BA | 1.54 | −9.5 | +147.5 | +152.6 |

Median aggregate decode was 41.73 tok/s (36.53–43.29), half per user.
These three workload pairs do not establish population confidence.
The short independent pairs do not measure rollover into a longer live
request. The next useful test is longer, mixed-length execution with
cancellation and survivor retirement using the existing scan control.
Avoid adding synchronous cache work to that path.

## Qualification

All 24 panels passed on the reserved core-1 pair. All 4,644 paired token
IDs and full logit hashes matched the isolated runs. The first four IDs
also matched each pinned oracle. Post-panel device usage stayed at 91.74
and 93.05 GiB. Final GPU usage returned to 2 and 26 MiB. No service changes.

Local check, admission, install-contract, audit and lint targets passed.
Both previous eight-panel traffic replays still matched. The report reader
rejected missing restoration data, a per-device budget overrun, relabelling
and truncation. An additional lab-only ASan/UBSan host test
(`restore-host.c`) passed 256 schedules with mocked uploads and drains,
including all-resident, ties, injected upload failure and drain failure.
Those tests do not establish recovery from actual device loss. No hosted
CI, continuous admission or serving soak was run.

Use the same [environment](persistent-worker.md) and verified P4 resident
libraries. The lab is `$campaign/p4-restore` on core-1. The input SHA-256
matches the [scan study](pair-scan.md). See `resources.log` and
`study/inputs.sha256`. The results reader includes the separate incoming
times added after building the client.

```bash
python3 -B test/small_persistent/replay.py picks.bin ../p4-retain/keep.log
bash test/small_persistent/build.sh resident pair
bash test/small_persistent/qualify-pair.sh resident study restore
python3 -B test/small_persistent/pair_report.py study/results restore
```

| File | SHA-256 |
|---|---|
| resident/pair | `96e93935204880dc6dec98951a572fd1db338e6121e6f40ba60ab54db38843f5` |
| study/results | `36e7671bbb5f0ce80c642c5ecb438b2918cc30128a5ef64cffbedbc385727794` |

The [mixed-length turnover study](pair-turnover.md) exercises cancellation and slot reuse with restoration disabled.
