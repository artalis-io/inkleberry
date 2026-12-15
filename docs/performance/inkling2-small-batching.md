# Small concurrency decision

See the [independent request panel](inkling2-small-competitive-assessment.md#real-independent-requests).
One layer partition per device can advance different histories at the
same time. That is genuine concurrency. It does not combine requests
into a single expert product. Independent scalar decode, paired
independent rows and temporal speculative verification are separate
paths. Only the first ran in the new overlap panel.

For B=2 and B=4, total output throughput including prompt cost was
almost identical. The B=4 median gap between emissions was 194 ms
and the worst repeat gap exceeded nine seconds. Two things require
separate experiments. Removing the phase barrier may reduce early
lane stalls. Joint routing may amortize weights but introduces shared
launch dependencies. Measure both under fixed cohorts before adding
admission, slot reuse, cancellation or heterogeneous continuous batching.

B=8, legitimate Small KV prefix reuse, long-prompt concurrent decode,
and a production Small scheduler are outside the current probe.
A request's arithmetic, causal state and ownership must survive peer
completion, cancellation and reuse. Keep the existing independent
driver as the oracle. The seven-repeat short panel did not test MTP or
server behavior. See the [earlier MTP checks](../design/inkling2-small.md)
for the distinct 128-position verification limit.

## Matched serial control

`serial1/serial` executes the same two prompts and cache partition as
`fast1/pair`. Independent histories remain attached to separate lanes.
Each phase runs lane 0 then lane 1 without inter-stage overlap. The
first lane must wait through lane 1's prefill. Both modes matched the
same independent control across 7 × 256 predictions and logit digests.

| Two lanes | Warm prefill tok/s | Decode tok/s | Cohort wall s | ITL p50 / p95 / p99 ms |
|---|---:|---:|---:|---|
| Serial | 23.91 [11.97–23.99] | 17.70 [16.24–17.73] | 25.05 [25.00–37.03] | 49 / 94 / 131 |
| Overlap | 29.25 [29.22–29.45] | 23.66 [23.65–23.72] | 19.49 [19.40–19.50] | 82 / 108 / 147 |

Overlap raises median aggregate decode by 33.7% while increasing
median ITL. Six repeat samples each, different processes and no
interleaved reversal. Retain the slow first serial repeat even though
process storage counters read zero. No new scheduling policy selected.

## Short held-out qualification after the prefill changes

On core-1 use the [campaign environment](inkling2-small-results.md#reproduction),
the `62fada8` driver, original layerhost and the existing prefill
candidate `expertch/nv.so` (SHA-256
`606c1f938fcdf0c052610e6217da1404f6cf7fa2d698f940ea0107ac52036a17`).
See `qual1/run.sh` under the raw root. The active cache is LRU on
74/80 GiB of expert VRAM, 352 GiB of RAM and 61,432 MiB pin budget.
Use `a7e1524` or later for first-gap summaries. Commands below run
from `qual1` with the original held prompts linked under `held`.

```bash
CUDA=$PWD/../expertch/nv.so SUITE=held OUT=$PWD/heldfast \
    bash tools/benchmark_small_campaign.sh fast
python3 -B tools/benchmark_small_campaign.py summarize \
    heldfast/solo/generation.json heldfast/{pair,four}/pipeline.json
python3 -B test/inkling2_small_pipeline.py --require-warm-ram \
    heldfast/reference2/generation.json heldfast/pair/pipeline.json
python3 -B test/inkling2_small_pipeline.py --require-warm-ram \
    ../held1/rotation/generation.json heldfast/four/pipeline.json
```

Each lane had 128 prompt and 128 generated tokens. Start with Hungarian,
add math for two, then extraction and legal for four. These are synthetic
continuations. All 13 independent runs (7 + 2 + 4) matched the corresponding
original strict `held1/rotation` tokens and full logit digests. Both
overlapped panels matched every lane on all seven runs, including the
first, with zero warm RAM misses. No speculative execution, shared
expert GEMM across lanes, prefix reuse or dynamic admission.

| Lanes | Warm prefill tok/s | Aggregate decode tok/s [range] | Output tok/s incl. prefill | ITL p50 / p95 / p99 ms | Expert GiB per decode token |
|---|---:|---:|---:|---|---:|
| 1 | 59.68 | 27.89 [25.44–28.26] | 19.12 | 35.8 / 45.4 / 50.7 | 0.113 |
| 2 | 54.21 | 38.56 [38.53–38.61] | 22.63 | 50.3 / 69.6 / 90.7 | 0.258 |
| 4 | 48.71 | 25.17 [25.16–25.23] | 16.68 | 156.7 / 193.5 / 234.1 | 0.649 |

Six repeat medians after one process-first cohort, percentiles pooled
over repeat emissions. Aggregate decode counts 127 tokens per lane
after all prefills finish. Lane rates count the same tokens starting
from each lane's first emission, including its wait for peers.

| Lanes | First cohort TTFT (s) | Repeat TTFT (s) | Repeat gap to second token (ms) | Repeat lane tok/s |
|---|---|---|---|---|
| 1 | 28.88 | 2.15 | 36 | 27.89 |
| 2 | 25.86 / 29.34 | 2.99 / 4.72 | 1805 / 93 | 15.31 / 19.28 |
| 4 | 30.01 / 36.98 / 40.20 / 34.61 | 3.80 / 6.35 / 8.78 / 10.51 | 6858 / 4366 / 1988 / 278 | 4.74 / 5.23 / 5.80 / 6.29 |

A barrier can stall each lane once in 127 intervals, below p99's
resolution. The worst repeat gap was 6.874 s. Removing the barrier
alone cannot fix the decline in **post-barrier** throughput.
Warm decode uploaded 14.39 / 65.45 / 329.69 GiB of experts per cohort.
Process storage reads were zero on repeats. Sampled peaks over the
panel were 86,076 / 89,108 MiB. The added requests change the expert
working set. This comparison cannot isolate the effect of width or
attribute a speedup to the new prefill kernels. Keep the existing
scheduler as the control and evaluate first-gap latency alongside
expert traffic before choosing a serving width.

## Does removing the prompt barrier solve the stall?

**Hypothesis.** Let each request begin decoding immediately after
its own prefill. If the cohort barrier dominates, early lanes should
emit their second tokens sooner. The existing `run_pair` mixed mode
already supports this experiment. Each stage still owns its full
128-row prompt chunk. The same two GPU locks protect the same 24/24
partition in all three arms. Mixed mode excludes `--decode-post`,
so all arms omit it. No other change to the preceding held-out setup.

Use `9da1657` for the timed panel in `sched1`, `89147fc` for analysis
and `cd48b1f` for the separate stage capture in `sched2`. Relative
paths below assume each checkout under the campaign root, original
layerhost, held prompts and GPU reservation as above. See both
`run.sh` files for the exact commands, lock and library paths.

```bash
export CUDA=$PWD/../expertch/nv.so SUITE=held
for n in 2 4; do
    export LANES=$n REFERENCE=$PWD/../qual1/heldfast/reference$n/generation.json
    # In sched1 use schedule, in sched2 use schedule-trace instead.
    OUT=$PWD/b$n bash tools/benchmark_small_campaign.sh schedule
    # Timed panel only, with the analysis revision.
    python3 -B test/inkling2_small_pipeline.py --require-warm-ram \
        "$REFERENCE" b$n/{before,mixed,after}/pipeline.json
    python3 -B tools/benchmark_small_campaign.py compare-schedule \
        b$n/{before,mixed,after}/pipeline.json
done
```

All 42 timed cohorts matched every independent token and full logit
digest. No repeat required an expert file read. Median process storage
reads were zero, maximum 140 KiB. Median expert uploads stayed at
161.00 GiB for B=2 and 568.70 GiB for B=4 across all arms. These
are prompt plus decode totals. Mixed mode has no separate decode phase.

| Requests | Schedule | Output tok/s | Latest TTFT s | Worst first gap s | Pooled p99 gap ms |
|---|---|---:|---:|---:|---:|
| 2 | Barrier before | 22.543 | 4.705 | 1.778 | 90.5 |
| 2 | Mixed | 22.591 | 4.712 | 1.752 | 87.4 |
| 2 | Barrier after | 22.519 | 4.711 | 1.783 | 90.8 |
| 4 | Barrier before | 16.589 | 10.525 | 6.850 | 235.8 |
| 4 | Mixed | 16.567 | 10.572 | 6.848 | 233.3 |
| 4 | Barrier after | 16.571 | 10.516 | 6.859 | 236.0 |

Medians over six repeats after one cold cohort. Output counts all
256 or 512 tokens divided by dispatch-to-last-completion wall time.
Take the maximum across lanes before the median for both delay columns.
Paired bootstrap 95% intervals for the mixed/control throughput ratio
(10,000 resamples of repeat indices) were [1.00013, 1.02947] and
[1.00047, 1.00485] for B=2, [0.99471, 1.00085] and [0.99554, 1.00118]
for B=4. The small B=2 gain leaves a multi-second scheduling issue
at B=4. Keep the current control.

### Stage ownership during the first gap

`first_gap_ownership` intersects the time before acquiring each
decode stage with other lanes' prompt ownership of that same stage.
It reads the existing monotonic spans after the timed region. The
first wait starts at emission of token one and the second starts
after releasing stage zero. The two intervals are disjoint. They
include dispatch, so these intersections measure contention and
cannot be interpreted as GPU busy time or guaranteed time saved.

All six diagnostic cohorts matched the independent outputs and
digests. The two warm replays per width give the following first
lane measurements from `mixed/pipeline.json`. Read the first entry
of `intervals[0]` and the pair in `first_gap_peer_prefill_s[0]`.

| Width | Gap s | Peer prefill on stage 0 s | Peer prefill on stage 1 s | Share |
|---|---:|---:|---:|---:|
| 2 | 1.7461 | 0 | 1.6715 | 95.72% |
| 2 | 1.7562 | 0 | 1.6812 | 95.73% |
| 4 | 6.8004 | 2.7828 | 3.8634 | 97.73% |
| 4 | 6.8045 | 2.7551 | 3.8987 | 97.79% |

Both timed and diagnostic panels peaked at 86,076 / 89,108 MiB
sampled across widths. No new GPU allocations were needed. At B=4
peer prompts occupy both stages in succession while the early lane
tries to advance. The next scheduling experiment should measure a
smaller prefill quantum under the existing stage locks, checking
the cost of lost expert reuse, latest TTFT and full-cohort wall
time alongside the first and worst gaps. Shortening the quantum
does not by itself guarantee fair lock acquisition.

## Split the 128-token prompt into two 64-token chunks

**Hypothesis.** Releasing the stage locks halfway through a prompt
could reduce contention during a peer's first decode. Repeat the
held-out mixed scheduling experiment on core-1 with the same candidate,
prompts, 128 generated tokens, cache budgets and stage locks. Vary only
`--prefill-width`. Count time from dispatch to the second token as well
as the first gap, since a later first emission can hide a stall.

Run from `quantum1` under the campaign root, using `53a997d` for the
driver and `fa5e8cc` for analysis. See `quantum1/run.sh` for guard
and reservation details. All arms use mixed execution. The directory
called `mixed` holds the half-width candidate.

```bash
export CUDA=$PWD/../expertch/nv.so SUITE=held
for n in 4 2; do
    export LANES=$n REFERENCE=$PWD/../qual1/heldfast/reference$n/generation.json
    OUT=$PWD/b$n bash tools/benchmark_small_campaign.sh quantum
    python3 -B test/inkling2_small_pipeline.py --require-warm-ram \
        "$REFERENCE" b$n/{before,mixed,after}/pipeline.json
    python3 -B tools/benchmark_small_campaign.py compare-schedule --quantum \
        b$n/{before,mixed,after}/pipeline.json
done
```

All 42 cohorts matched the independent tokens and complete logit
digests. All six repeats per arm had zero expert file reads and zero
process storage reads. Each value is the median of those six repeats.
For each cohort, measure earliest and latest first emissions, the
longest first gap, and mean time to token two across the lanes.
Throughput includes prompt time and all 256 or 512 generated tokens.

| Lanes | Chunk | Output tok/s | Earliest / latest TTFT s | Worst gap s | Mean token two s | Upload GiB | p99 ITL ms |
|---|---|---:|---|---:|---:|---:|---:|
| 2 | 128 before | 22.570 | 3.005 / 4.729 | 1.761 | 4.778 | 161.00 | 87.4 |
| 2 | 64 | 22.948 | 4.686 / 5.142 | 0.488 | 5.186 | 172.21 | 64.0 |
| 2 | 128 after | 22.568 | 3.001 / 4.726 | 1.761 | 4.775 | 161.00 | 87.6 |
| 4 | 128 before | 16.579 | 3.808 / 10.556 | 6.838 | 10.720 | 568.70 | 232.5 |
| 4 | 64 | 15.703 | 9.580 / 12.625 | 3.131 | 12.767 | 626.06 | 229.3 |
| 4 | 128 after | 16.604 | 3.815 / 10.520 | 6.795 | 10.683 | 568.70 | 233.2 |

The p99 column pools repeat intervals. Paired bootstrap 95% intervals
for throughput ratios against the two controls were [1.008, 1.025]
and [1.009, 1.019] at B=2, [0.946, 0.948] and [0.944, 0.947] at B=4.
Device expert hit rates fell from 95.64% to 95.35% and from 92.40%
to 91.67%. Sampled peak GPU0 / GPU1 MiB at B=2 were 85,844 / 89,108
in each control and 85,842 / 90,854 in the split run. At B=4 peaks
were 86,076 / 89,108 and 86,074 / 89,108. These are device samples,
not allocator attribution.

**Decision.** Reject a blanket reduction in prefill width. The first
two tokens arrive later even where end-to-end throughput improves.
At B=4 the split moved work ahead of the first emission and added
57.36 GiB of expert uploads. Keep the wide path for fresh prompts.
A separate test should distinguish simultaneous arrivals from a new
prompt arriving while another lane is already decoding.

## Do small resident expert groups benefit from two cards?

**Yes in the isolated expert replay.** For the same total work,
even/odd placement saved 30% at one row and 43% at eight. The
experiment uses real Hungarian activations from one sequence.
It measures neither independent request throughput nor the scalar
decoder's specialized fast path.

At `19620b3`, use the [activation capture](inkling2-small-streaming.md#full-model-activation-replay)
and the [campaign reservation](inkling2-small-results.md#reproduction).
Raw `rows2` holds the build script, invocation, CSV and process
receipts. Executable SHA-256
`765ce442fd1af7826af914e4433ced80ea2666f4a1f2c381a6815a4bec4eb654`.

```bash
/usr/local/cuda-13.5/bin/nvcc -DIFN_SMALL_WIDE_PROMPT -DIFN_SMALL_EXPERT_CHANNELS \
    -DIFN_SMALL_PLACEMENT_ROWS -std=c++20 -O3 --Werror all-warnings --fmad=false \
    -gencode arch=compute_120a,code=sm_120a -Itest -Icuda -Isrc \
    test/inkling2_small_placement.cu cuda/kernels_gemv.cu -o placement
python3 -B test/inkling2_small_placement_stream.py "$MODEL" "$VERIFIED" ./placement \
    inputs/held.txt inputs/stripe.map inputs/balanced.map held.csv \
    --capture "$RAW/ep4/capture/long8192/experts.bin"
python3 -B tools/summarize_small_placement.py held.csv
```

For each of 384 windows, first replay and verify the full 1,024-row
window on all three original placements. Then select rows 37 + 128j
for j = 0 through 7. Both maps have all necessary weights resident.
Process the same eight rows as eight singletons, four pairs, two
quartets or one group. Compare layer and stripe at every width. Rotate
width and placement order, discard the warm-up and retain six repeats.
All 21,504 observations matched their saved FP32 expert sums bitwise,
792,723,456 scalar comparisons including warm-up. The timer includes
projection, activation, return of remote pick vectors, synchronization
and ordered reduction. It excludes expert loads, routing, grouping,
control metadata, validation and the rest of the model.

| Rows per call | Repeated picks within group | Layer sweep ms [range] | Stripe sweep ms [range] | Speedup [95%] | Layer / stripe window p99 ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 0% | 508.6 [506.9, 514.1] | 355.2 [354.3, 357.8] | 1.432 [1.423, 1.445] | 2.221 / 1.399 |
| 2 | 10.1% | 468.8 [466.6, 472.6] | 295.9 [295.3, 296.5] | 1.585 [1.579, 1.591] | 2.005 / 1.220 |
| 4 | 21.5% | 439.2 [436.3, 443.9] | 260.0 [259.4, 261.4] | 1.689 [1.683, 1.697] | 1.884 / 1.074 |
| 8 | 36.5% | 391.2 [389.5, 397.0] | 221.6 [221.0, 223.2] | 1.765 [1.761, 1.777] | 1.671 / 0.952 |

Sweep values are medians over six 384-window sums. Resample paired
sums 10,000 times with seed 127 for the percentile interval. The
p99 is over 2,304 eight-row window totals per arm. Count repetitions
as one minus summed distinct expert IDs per group divided by 24,576
total picks. This is potential reuse. The actual kernels pack groups
of four, two and one. At width eight, grouping alone improved the
stripe sweep 1.60× over eight separate striped calls.

**Integration gate.** Test stripe on an opt-in Small executor first.
Measure the [handoff penalty](inkling2-small-streaming.md#the-transition-from-striped-prefill-to-layer-owned-decode)
with the real LRU and retain the layer control. The next comparison
must include first-to-second-token latency, full output digests and
competition for both cards with genuinely independent requests.
Using both GPUs for a single step can interfere with the existing
two-stage pipeline. No scheduler or production path changed here.
