# Small concurrency decision

## Two pairs on the second stage · 18 December

[Overlapping the next pair with expert uploads and releasing GPU 0 after score readback](small-decode/PLAN.md#separate-score-release-from-second-stage-overlap)
raised median aggregate decode for eight requests from **31.03 to
32.71 tok/s** across three processes per configuration. Including
prefill the gain was 2.1%. Median spacing improved by 14 ms, while
p95 increased from 318 to 328 ms. Releasing GPU 0 alone made
little difference. Giving completed bodies priority at the head
did not improve throughput. Keep both changes experimental pending
holdouts and a check without diagnostic hashing.

## Four independent pairs · 18 December

[Releasing the first GPU after the completed handoff](small-decode/PLAN.md#release-gpu-0-after-both-handoff-copies)
raised median aggregate decode from 28.68 to **31.03 tok/s** across
three processes per configuration. Median token spacing increased
from 235 to 251 ms while p99 improved from 569 to 469 ms. All 144
generations matched independent reference outputs. No measured lane
led by more than one token. These are fixed-length experiments with
eight requests and no changes to serving.

## Offline scheduling · 18 December

[One wide prefill followed by two decode waves](small-decode/PLAN.md#can-similar-prompts-and-a-score-reset-improve-offline-waves)
reached **35.27 aggregate decode tok/s** on two bursts of eight requests.
Matching similar prompts and resetting popularity between waves reduced
expert uploads by 12.8% versus FIFO waves. Including prefill, throughput
rose from 16.80–16.88 to 17.62 output tok/s. Half the requests waited
about 15 seconds on average between tokens one and two. The pooled
257 ms p99 hides this delay. Keep fair streaming dispatch unchanged.

## Eight-request checkpoint results · 18 December

[The four-row expert trial](small-decode/PLAN.md#four-row-experts-in-an-eight-request-pipeline)
ran two groups of four independent requests across two RTX PRO 6000
GPUs. Aggregate committed decode reached 29.52–29.53 tok/s, versus
28.69–28.83 with four pairs. P95 improved from 456–458 to 328 ms
while the median rose from 235 to 265 ms. The same schedule using
two pair projections reached 29.12 tok/s and 332 ms p95. The timing
tradeoff comes mostly from scheduling. The experimental driver
keeps separate histories, exact serial logits by digest and fixed
cohorts. No default serving change.

## Earlier scalar overlap panel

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

The [eight-lane turnover screen](#independent-request-turnover-at-two-four-and-eight-lanes)
extends this panel to B=8. The [two-history experiment](#two-long-histories-with-tensor-core-prefill)
tests shared projections after sequential long prompts. Small KV prefix
reuse and a production scheduler remain outside the probe.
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

## Eight independent generated sequences

**Finding.** Even/odd placement improved resident expert execution
across unrelated requests. Reuse was substantially lower than in the
single-prompt experiment. At width eight, 21.13% of all selected
expert IDs repeated within their group, versus 36.47% in the previous
Hungarian sample. This makes cache pressure a first-order issue for
the 120 tok/s objective.

### Independent references and capture

Use `34ce398` for the diagnostic capture and `65b25bb` for the CUDA
replay and traffic analysis. See `decode2` and `decrows1` under the
[raw campaign root](inkling2-small-results.md#reproduction). All
activation dumps stay on core-1 outside Git. Use the same exclusive
reservation, hardware guards and verified checkpoint receipt as the
campaign. From a clean source checkout with the same dev and held
input directories, run

```bash
umask 077
export HOST=$RAW/layerhost.so CUDA=$RAW/expertch/nv.so
for suite in dev held; do
    SUITE=$suite OUT=$PWD/cap-$suite bash tools/benchmark_small_campaign.sh capture-decode
done
python3 -B tools/replay_small_decode.py cap-dev/rotation "$RAW/fast1/reference4" \
    cap-held/rotation "$RAW/held1/rotation" replay
```

All eight independent 128-token inputs produced 128 greedy outputs.
Every output sequence and full logit digest matched its existing
control. The capture enables the separate convolution callback.
The initial `decode1` attempt stopped on a scalar cache miss because
the route callback preceded the final sum. The corrected probe saves
the ordered result at the convolution input, covering both grouped
and fallback execution. The benchmark summarizer rejects decode
captures as timing samples. The native scalar implementation is
unchanged.

Interleave C, Hungarian, English, math, TypeScript, extraction, JSON
and legal prompts. Each replay group contains one position from
each participating independent generation. The 127 steps exclude
the first prediction produced by prefill. Repack by layer and step
without recomputing the original input, router picks or weights.
Replay SHA-256 `6bd3480961030076c5be149d8b61971252c0504d3a8bc8635384bc48e4cd8578`.

### CUDA expert qualification

```bash
/usr/local/cuda-13.5/bin/nvcc -DIFN_SMALL_WIDE_PROMPT -DIFN_SMALL_EXPERT_CHANNELS \
    -DIFN_SMALL_PLACEMENT_ROWS -DIFN_SMALL_PLACEMENT_DECODE \
    -std=c++20 -O3 --Werror all-warnings --fmad=false \
    -gencode arch=compute_120a,code=sm_120a -Itest -Icuda -Isrc \
    test/inkling2_small_placement.cu cuda/kernels_gemv.cu -o placement
python3 -B test/inkling2_small_placement_stream.py "$MODEL" "$VERIFIED" ./placement \
    replay/routes.txt "$RAW/ep1/inputs/stripe.map" "$RAW/ep1/inputs/balanced.map" \
    rows.csv --capture replay/experts.bin
python3 -B tools/summarize_small_placement.py rows.csv
```

Binary SHA-256 `a4a25390d4467a043c4be170ed5cd41991a02c27416db70e5122e46c28db0129`.
All 6,096 groups of eight reproduced the independent expert sums
bitwise on each of layer, striped and balanced placement. That is
224,722,944 FP32 comparisons per placement. Each layer starts from
the verified original weights. First-use destinations are poisoned
before each policy.

Sample positions 0, 16, …, 112 of the 127 decode steps per layer.
After weights become resident, split the same eight rows as in the
preceding experiment. All 21,504 additional observations matched
their individual saved sums. One warm-up, six measured sweeps,
rotated widths and alternating layer/stripe order. Median and range
are in milliseconds for the sum of 384 eight-row windows. Use the
same paired bootstrap and p99 convention as the previous section.

| Width | Repeated picks, all steps | Layer sweep [range] | Stripe sweep [range] | Stripe speedup [95%] | Layer / stripe window p99 ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 0% | 505.6 [504.0, 508.9] | 364.9 [364.6, 365.4] | 1.386 [1.382, 1.392] | 2.127 / 1.415 |
| 2 | 3.93% | 485.9 [484.0, 489.5] | 304.1 [303.6, 304.7] | 1.598 [1.595, 1.603] | 2.067 / 1.249 |
| 4 | 11.48% | 468.5 [466.3, 472.1] | 273.8 [273.2, 274.9] | 1.711 [1.707, 1.715] | 2.055 / 1.186 |
| 8 | 21.13% | 442.5 [440.5, 447.0] | 247.6 [246.8, 248.9] | 1.787 [1.784, 1.793] | 2.012 / 1.068 |

Grouping eight rows saved 32.1% within the stripe arm and 12.5%
within the layer arm. The measured stage includes ordered reduction
and link handoffs. It excludes cache refills, routing, grouping,
attention, dense work and scheduling. These are replayed independent
inputs. No inference server dispatched eight live sequences here.

### Upload budget

`replay/traffic.json` contains per-step byte counts. For each width
partition the same eight requests into consecutive cohorts, each
starting with empty 74/80 GiB expert LRUs. Prefill each cohort in
lane order, then visit all its lanes together per layer and token.
Repeat once without flushing either LRU. The following sums cover
1,016 useful decode tokens per width. The critical byte estimate
sums the larger of the two per-device demands within each layer
and step. It assumes equal independent links and a layer barrier.

| Width | First layer / stripe H2D GiB | Repeat layer / stripe H2D GiB | Stripe repeat GiB/token | Stripe critical GiB | Transfer-only tok/s at 53.55 GiB/s per card |
|---:|---:|---:|---:|---:|---:|
| 1 | 214.84 / 204.65 | 131.91 / 112.54 | 0.111 | 106.88 | 509.0 |
| 2 | 480.82 / 486.94 | 480.82 / 486.94 | 0.479 | 395.94 | 137.4 |
| 4 | 823.71 / 824.77 | 823.71 / 824.77 | 0.812 | 583.23 | 93.3 |
| 8 | 1,034.10 / 1,038.96 | 1,034.10 / 1,038.96 | 1.023 | 659.80 | 82.5 |

This is a payload-only estimate. The real allocator also enforces
free space, retains scratch and reuses size-specific slots. For the
first C and Hungarian requests the cold prefill upload totals matched
exactly. Predicted cold decode uploads were 37.09 and 22.66 GiB,
compared with 41.32 and 22.84 GiB measured. GPU1 reached 78.32 and
76.75 GiB peak cached payload across those rotations versus the
80 GiB cap. Treat the ceilings as conditional estimates.

Even eliminating the layer barrier and perfectly balancing traffic
would give 104.7 tok/s at width eight for the modeled demand.
At 120 tok/s the aggregate link budget is 0.8925 GiB/token, requiring
at least 12.7% fewer bytes under perfect overlap. Keeping the barrier
requires critical demand below 453.39 GiB for these 1,016 tokens, a
31.3% reduction. This excludes computation, peer traffic and real
pageable transfer penalties. Evaluate cache policy against this gap
before drawing conclusions from resident throughput alone.

## Does frequency survive a change of workload?

At d5b3b5043f62e072558897f4f943756ae06509c6 replay the same
independent routes as above. The input directory contains decode2
and decrows1. Keep generated JSONL beside the captures.

```bash
for map in stripe layer; do
    python3 -B tools/replay_small_admission.py "$ROOT" --map "$map" \
        > "$ROOT/decrows1/final-$map.jsonl"
done
python3 -B tools/replay_small_admission.py "$ROOT" --map layer \
    --held-only --policy lru reset mru > "$ROOT/decrows1/held.jsonl"
```

All 528 records across both placements were generated, including
development warmup and cold controls. The LRU cold and repeated
prefill totals, individual decode-step uploads and repeated critical
link sums matched the earlier accounting. The ordered route file
has SHA-256 `d108947638244f94e8eeb75e257985b9f611ea908709dd2b40bc0bf0a2e218f7`.

A scored lookup adds one per expert per 64 prompt rows and four per
decode pick. Scores saturate at 31 and halve every 65,536 touches
per device. MRU breaks ties among the lowest scores by evicting
the newest unprotected expert. Age divides scores by four between
cohorts. Reset forgets scores and keeps the weights and recency order.
Neither uses future picks. The joint replay protects each current
layer union until all lanes have been served. All-miss scalar fallback
and individual scheduling in the live driver can choose other victims.

**Modeled decode uploads in GiB with striped ownership.** Repeat
totals cover eight requests (1,016 useful decode positions). Transitions
warm on development prompts and measure four disjoint prompts (508
positions). Each panel starts empty. No disjoint eight-lane transition
is possible with this trace set.

| Requests | Panel | LRU | MRU ties | Age | Reset |
|---:|---|---:|---:|---:|---:|
| 1 | Repeat | 112.54 | 0 | 0 | 88.12 |
| 2 | Repeat | 486.94 | 165.26 | 193.05 | 325.79 |
| 4 | Repeat | 824.77 | 401.64 | 431.92 | 527.99 |
| 8 | Repeat | 1,038.96 | 671.02 | 683.27 | 719.78 |
| 1 | Transition | 76.90 | 210.25 | 123.09 | 84.00 |
| 2 | Transition | 119.97 | 240.62 | 174.56 | 95.12 |
| 4 | Transition | 299.83 | 259.86 | 200.88 | 179.68 |

The repeat-heavy policy would bring B=8 critical demand to 449.22 GiB,
allowing at most 121.1 tok/s at 53.55 GiB/s per link before compute.
Reset needs 476.52 GiB (114.2 tok/s). Even the better ceiling leaves
almost no margin for the 120 tok/s objective. Both results assume full
overlap of the two links within each layer. The [measured pageable
experiment](inkling2-small-streaming.md#why-bounded-staging-lost)
showed serialized uploads.

At the current 24/24 split, the four unseen prompts needed 302.27 GiB
under LRU versus 177.21 GiB after reset. The same decode totals also
occurred after repeating those four prompts. Repeated prefill added
219.97 versus 210.50 GiB. B=1 transitions regressed from 81.49 to
84.77 GiB. Keep LRU as the general default. These prompts have informed
policy selection and require new workloads for independent qualification.

## Four independent requests on core-1 with cohort-local scoring

**Hypothesis.** Repeated sweeps displace popular experts under LRU.
The replay predicted 41% less decode traffic from rescoring the current
cohort. Test the complete policy against LRU. This comparison does not
isolate the marginal effect of resetting versus retaining scores.

Use b6efda813bd2532fee619a36eb95810250d6bc79 with the campaign
environment. The measured harness and both driver files match the
recorded SHA-256 manifest. The model, 24/24 split, 74/80 GiB expert
budgets, device libraries and greedy settings are unchanged. The only
experimental settings are `--frequency-rows 64 --frequency-mru
--frequency-reset`. Reset occurs after every lane joins and before the
next cohort timer starts. Like lane construction, this metadata work
is outside request timing. No prefix reuse or speculation.

Raw receipts under `admit1` in the core-1 campaign directory include
`run.sh`, `manifest`, `results.log`, command lines, hashes, per-process
resource usage, sampled GPU telemetry and all individual timings.
Use the four independent reference runs from `held1/rotation`.

```bash
export REFERENCE="$ROOT/held1/rotation/generation.json"
export SUITE=held OUT="$PWD/result"
bash tools/benchmark_small_campaign.sh admission
reports=("$OUT"/{before,reset,after}/pipeline.json)
python3 -B test/inkling2_small_pipeline.py --require-warm-ram "$REFERENCE" "${reports[@]}"
python3 -B tools/benchmark_small_campaign.py compare-schedule --admission "${reports[@]}"
python3 -B tools/benchmark_small_campaign.py summarize "${reports[@]}"
```

All 84 requests matched independent greedy predictions and logit
digests (10,752 generated tokens). Hungarian, math, extraction and
legal each contributed 128 prompt and 128 output tokens per cohort.
Prefill accounts for the first prediction per lane. Decode counts
508 useful tokens per cohort. Wall throughput counts 512 outputs.

| Metric | LRU before | Local scores | LRU after |
|---|---:|---:|---:|
| First cohort wall seconds | 76.86 | 74.23 | 64.84 |
| Warm prefill tok/s | 48.60 | 50.02 | 48.36 |
| Warm decode tok/s [range] | 25.10 [22.58–25.25] | 31.35 [30.31–31.54] | 25.08 [24.95–25.14] |
| Warm wall tok/s | 16.64 | 19.35 | 16.61 |
| Warm wall seconds | 30.78 | 26.46 | 30.82 |
| Last lane TTFT seconds | 10.54 | 10.24 | 10.59 |
| Pooled inter-token p50 / p95 / p99 ms | 160 / 205 / 239 | 123 / 175 / 199 | 157 / 194 / 237 |
| Worst observed warm interval seconds | 7.08 | 6.37 | 7.02 |
| Prefill uploads GiB | 239.01 | 219.15 | 239.01 |
| Decode uploads GiB | 329.69 | 194.07 | 329.69 |
| Peak process RSS GiB | 268.3 | 268.0 | 271.6 |

Warm metrics are medians over six repeats unless specified. The
first cohort in each process fills RAM and VRAM with uncontrolled
OS page-cache state. All subsequent expert misses hit host RAM.
Peak pinned payload was 59.97 GiB in each arm. GPU memory sampled
every 500 ms peaked at 86,076 / 89,108 MiB across the session.
Median lane rates from first emission to last were 5.69, 6.37, 7.12
and 7.85 tok/s under scoring. Early lanes wait for other prefills.

The paired bootstrap (10,000 resamples of repeat indices, seed 127)
gave 95% intervals of 1.209–1.300× and 1.211–1.261× for decode
against the two controls. Wall throughput improved 16.3% and 16.5%.
These intervals describe repeat variability on one panel. Measured
uploads exceeded the simplified replay estimates by 9–10% for both
arms. The reduction in decode bytes was 41.1%.

**Decision.** Retain as an opt-in Small qualification experiment.
Keep LRU as the default. Repeat gains do not establish transition
safety. The multi-second stalls and 31.35 tok/s versus the initial
90 tok/s B=4 objective still call for joint expert execution and
independent scheduling experiments. This run used separate histories
and stage overlap, without a shared expert multiplication across lanes.

## Fresh requests with a changing workload on core-1

**Question.** Does the four-lane result above require seeing the same
prompts again? Freeze the policy and replace every lane in every cohort.
Revision `0db91ff8d8f361ff4ad59a23087b197c4a4130e7` generated 28
distinct 128-token inputs with the pinned tokenizer. Each cohort takes
one C, Python and documentation excerpt from that revision and one
numbered task (agent, Hungarian, JSON, legal, math, English, extraction).
Rotate lane positions. The numbered tasks reuse template families with
new values. This is a fixed test of workload transitions, not a random
sample of customer traffic.

The ordered input SHA-256 is
`6d8b38219fb386658f9c61abc4d5934f31f29df1865bee6a03746d7d04f888b8`.
Raw evidence is in `turn1` under the same core-1 campaign directory,
including `manifest`, `run.sh`, `results.log`, `turnover/panel` and
`result/{reference,before,reset,after}`. Use the previous campaign
environment, the pinned tokenizer dependencies for preparation, and
the current analysis tool for comparison.

```bash
PYTHONPATH="$TOKENIZER_DEPS" python3 -B tools/benchmark_small_campaign.py \
    prepare "$MODEL" turnover turnover 128
OUT="$PWD/result" bash tools/benchmark_small_campaign.sh turnover
python3 -B tools/benchmark_small_campaign.py compare-turnover result > summary.json
```

All 84 pipeline requests matched the 28 independent greedy runs on
all 128 outputs and logit digests. The same 24/24 split and payload
budgets applied in all four processes. Each process began with empty
expert caches. Compare cohorts 2–7 (the last 24 requests in solo order).
They use new prompts and retain expert residency. Each arm contributes
3,072 prompt tokens and 3,048 useful decode tokens. Pooled rates divide
total work by total phase time. Wall throughput includes all outputs
and prompt time. As above, timers exclude cohort setup.

| Measurement | Solo LRU | B=4 LRU before | B=4 local scores | B=4 LRU after |
|---|---:|---:|---:|---:|
| Pooled prefill tok/s | 22.44 | 28.65 | 37.93 | 29.96 |
| Pooled decode tok/s | 19.20 | 18.53 | 21.27 | 18.84 |
| Pooled wall tok/s | 10.39 | 11.31 | 13.70 | 11.62 |
| Prefill expert uploads GiB | 2,389 | 2,574 | 1,783 | 2,574 |
| Decode expert uploads GiB | 1,195 | 3,284 | 2,607 | 3,286 |
| Process storage reads GiB | 37.60 | 53.08 | 25.07 | 24.96 |
| Peak process RSS GiB | 345.4 | 341.9 | 348.0 | 348.0 |

| Cohort measurement | LRU before | Local scores | LRU after |
|---|---:|---:|---:|
| First cohort wall seconds | 88.22 | 72.64 | 76.72 |
| Subsequent decode tok/s, median [range] | 19.02 [16.74–19.43] | 21.63 [18.56–23.02] | 19.25 [17.01–19.97] |
| Median last lane TTFT seconds | 18.20 | 13.53 | 16.95 |
| Pooled inter-token p50 / p95 / p99 ms | 210 / 286 / 374 | 183 / 251 / 336 | 208 / 281 / 346 |
| Maximum gap seconds | 12.42 | 7.92 | 12.34 |

Peak sampled GPU memory across the session was 86,076 / 90,856 MiB.
All pipeline arms pinned 59.97 GiB of expert payload. Each requested
52.67 GiB of additional expert reads after the first cohort. OS cache
state varied. The second control had almost identical physical read
volume to the candidate. Against that control the candidate reduced
prefill uploads by 30.7% and decode uploads by 20.7%. All six subsequent
cohorts improved on both controls in both phases. Paired resampling
over those six distinct inputs gives a 95% interval of 1.106–1.155×
for median decode rate versus the second control. This describes
input sensitivity within one ordered panel. Carried cache state makes
adjacent observations dependent.

**Decision.** Keep the candidate available for B=4 qualification.
Its 12.9% pooled decode improvement over the second control falls short
of the 25% repeat-panel gain. Four concurrent lanes provide just 1.11×
the solo decode throughput on this work. They upload 2.18× the solo
decode bytes, or 0.855 GiB per useful token. Of 2,607 GiB uploaded,
only 417 GiB came from pinned backing. At 90 tok/s this demand would
require 77 GiB/s of sustained useful transfers before any contention.
A joint expert path should measure the union across lanes, uploads
per useful token and both links together. Preserve the existing
independent references and review ownership before integration.

## Joint execution on fresh histories

**Decision for review.** Group prompt expert work across requests
first. Keep attention and convolution separate by history. For decode,
evaluate grouped compute and link overlap independently. The same
expert appearing twice does not imply a second transfer. It is often
already cached for the next lane.

Capture `c4c2d7a` reran all 28 solo inputs above with separate
convolution and the ordered expert trace. All 3,584 greedy predictions
and all 28 logit digests matched the original references. Exclude these
timings. Use `db6f2aa` for traffic and `2cc3dff` for the offline bound.
On core-1 with the same guards, environment and original input panel:

```bash
umask 077
ln -s "$RAW/turn1/turnover" turnover
OUT=$PWD/result bash tools/benchmark_small_campaign.sh capture-turnover
ref="$RAW/turn1/result/reference"
python3 -B tools/replay_small_turnover.py result/reference "$ref" >traffic.jsonl
python3 -B tools/bound_small_turnover.py result/reference "$ref" >floor.jsonl
```

Receipts under the campaign root are `turncap1/result/reference`,
`turnreplay1/traffic.jsonl` (SHA-256
`669583181310028254162475cf7d976dcb54a827d56b2d9b5570c3fc136b19a5`)
and `turnfloor1/floor.jsonl` (SHA-256
`3a05f7452ef1d219d2f8882812fe8a648ca717f3031cf0dbe393f530de46ed97`).

### Where grouping helps

Simulate seven cohorts with both caches carried forward, then sum
cohorts 2–7. Keep scores local to each cohort. Width is the number of
requests advancing together through all layers of one prompt pass or
one decode step. The width-one decode control cycles through four
requests at each step. Real stage locks may grant access in a different
order. Each group holds the full set of required experts for its layer.
The 64-row frequency windows stay aligned to each 128-row prompt.
The stripe model assumes that every remote contribution returns to
the state owner for ordered reduction. It adds 12.45 GiB of prompt and
12.30 GiB of decode peer traffic at width four.

| Prompt / decode group | Layer H2D GiB, prompt / decode | Stripe H2D GiB, prompt / decode | Stripe critical GiB, prompt / decode |
|---|---:|---:|---:|
| 1 / 1 | 1,735 / 2,466 | 1,722 / 2,475 | 938 / 2,060 |
| 1 / 2 | 1,732 / 2,464 | 1,719 / 2,473 | 936 / 1,901 |
| 1 / 4 | 1,728 / 2,460 | 1,715 / 2,468 | 935 / 1,741 |
| 2 / 4 | 1,530 / 2,461 | 1,523 / 2,467 | 815 / 1,741 |
| 4 / 4 | 1,244 / 2,462 | 1,252 / 2,468 | 650 / 1,741 |

With layer ownership, going from 1 / 4 to 4 / 4 saves 28% of modeled
prefill uploads. LRU alone drops from 2,387 to 1,314 GiB, but subsequent
decode grows from 3,116 to 3,219 GiB. Keep decode residency in the
acceptance criteria. For scale, the live scored arm moved 1,783 and
2,607 GiB, 2.8% and 5.7% above the 1 / 1 model. These projections
exclude allocator constraints and measured serving time.

Across the four-way decode groups, 997,948 expert selections were
singletons, 73,389 groups had two rows, 8,038 had three and 398 had
four. Unioning saved 8.22% of logical expert bytes but under 0.3%
of modeled uploads at fixed prefill width one. The larger effect is
balancing the links. At 53.55 GiB/s per card, the sum of per-layer
maximum upload bytes gives an optimistic transfer-only ceiling of
93.7 decode tok/s for 4 / 4 striping. The 90 tok/s target would
leave just 1.3 seconds of exposed non-transfer work across 3,048
useful tokens. Pinned bandwidth and simultaneous uploads are strong
assumptions. The live trial served only 16% of decode upload bytes
from pinned sources.

### How much demand is unavoidable?

With fixed ownership and four-lane lockstep decode the six panels
touch 1,561 GiB of distinct payload summed over cohorts, or 260 GiB
per cohort on average. Even a free optimal preload of 154 GiB per
cohort leaves at least 637 GiB of compulsory demand. Reuse distances
force additional transfers.

The offline bound treats each byte as an independently evictable page,
protects the current layer union and evicts bytes whose next use is
farthest away. It uses future routes exclusively for analysis. With
empty decode caches, optimal fractional demand is 1,949.90 GiB on
striped devices. Subtract at most six free initial cache fills to
obtain a lower bound of 1,025.90 GiB, including at least 389 GiB
of reloads beyond compulsory demand. Layer ownership gives 1,025.19
GiB. The 2,468 GiB stripe estimate could therefore fall by **at most
58.4%** through retention alone under these assumptions. Whole-expert
admission, causal prediction and actual prompt residency restrict
the achievable gain further. The byte model matched exhaustive cache
state enumeration on 625 short variable-size schedules.

## Joint prefill on live CUDA histories

**Result.** The upload reduction reproduced on core-1. Neither group
size demonstrated a throughput win. Keep independent prefill as the
control. Retain the joint paths only in the Small qualification driver.

The experiment joins independent rows at the input of the expert
projection for each layer. Every request runs attention on its own
sequence. Once all members release their stage lock, one owner packs
the rows and invokes the existing CUDA route, stage, project and
ordered reduction path. The post callback runs each lane's convolution
on its own slice and history on the producer stream. Workers rendezvous
again on the next layer. A failed lane breaks the barrier. A projection
failure discards the cohort. There is no slot reuse on failure.
Neither the CUDA kernels nor the C decoder changed.

A single four-way group leaves little opportunity to overlap stages.
A second experiment processes two pairs. The trailing pair can enter
GPU 0 once both leading lanes have reached GPU 1. This keeps 24/24
ownership, 74/80 GiB expert budgets, local scoring and independent
decode fixed. The new host packing scratch totals 9 MiB per cohort.
Only the four-request, aligned 128-token prefill case is supported
by this experiment. No continuous admission or prefix reuse.

### Reproduction

Use the [campaign environment](inkling2-small-results.md#reproduction),
original libraries and original turnover inputs under the same reservation.
Raw directories `joint1` (four-way, `fe666b5`) and `joint2` (two pairs,
`f6511a0`) contain exact scripts, manifests, per-process commands, timing,
GPU samples and per-lane results. Analysis with `671a270` checks the
per-device window counts as well as predictions, logit digests, overlap
and traffic. The first leading control is the earlier scored `turn1`
arm. The control between experiments serves both comparisons.

```bash
export HOST="$RAW/layerhost.so" CUDA="$RAW/expertch/nv.so"
export REFERENCE="$RAW/turn1/result/reference/generation.json"
# One command per fresh checkout with turnover linked to $RAW/turn1/turnover.
# fe666b5 in joint1
OUT=$PWD/result bash tools/benchmark_small_campaign.sh joint-turnover
# f6511a0 in joint2
JOINT_WIDTH=2 OUT=$PWD/result bash tools/benchmark_small_campaign.sh joint-turnover
# Analyze both from the current checkout.
python3 -B tools/benchmark_small_campaign.py compare-turnover "$RAW/turn1/result" \
    --joint "$RAW/joint1/result"
python3 -B tools/benchmark_small_campaign.py compare-turnover "$RAW/turn1/result" \
    --leading "$RAW/joint1/result/after" --joint "$RAW/joint2/result"
```

All 112 newly measured generations (14,336 outputs) matched their
independent controls, including first cohorts. Every GPU completed
96 prompt windows per independent cohort, 24 per four-way cohort
and 48 per two-pair cohort. The paired schedule also demonstrated
stage overlap during every prefill. Local tests cover lane order,
partial scatter failure, early failure and waiting-pair release.

### Measurements

Columns follow run order. The first cohort fills caches. Remaining
rows summarize the next six distinct cohorts with 3,072 prompt tokens
and 3,048 useful decode tokens per arm. Rates use pooled work and time.

| Metric | Independent | Four-way | Independent | Two pairs | Independent |
|---|---:|---:|---:|---:|---:|
| First cohort wall s | 72.64 | 73.81 | 74.54 | 69.49 | 71.84 |
| Prefill tok/s | 37.93 | 38.31 | 37.73 | 37.36 | 37.77 |
| Decode tok/s | 21.27 | 21.35 | 21.08 | 21.34 | 21.19 |
| Output tok/s incl. prefill | 13.70 | 13.78 | 13.59 | 13.65 | 13.64 |
| Prefill upload GiB | 1,783 | 1,278 | 1,784 | 1,583 | 1,784 |
| Decode upload GiB | 2,607 | 2,609 | 2,607 | 2,608 | 2,607 |
| Process storage reads GiB | 25.07 | 27.60 | 34.70 | 26.62 | 50.15 |
| Median earliest TTFT s | 6.16 | 13.28 | 6.15 | 10.49 | 6.16 |
| Median latest TTFT s | 13.53 | 13.29 | 13.60 | 13.45 | 13.57 |
| Inter-token p50 ms | 183 | 182 | 185 | 183 | 184 |
| Inter-token p95 ms | 251 | 250 | 254 | 251 | 251 |
| Inter-token p99 ms | 336 | 293 | 336 | 308 | 321 |
| Longest gap s | 7.92 | 0.48 | 8.03 | 4.31 | 8.02 |
| Peak process RSS GiB | 348.0 | 343.6 | 347.9 | 341.0 | 346.4 |

Pinned expert payload peaked at 59.97 GiB. Maximum sampled GPU usage
across the two new sessions was 86,076 / 90,856 MiB. Process storage
reads varied despite equal expert read demand. The OS page cache was
left intact.

Four-way median prefill was 38.53 tok/s [34.48, 41.07]. The 95% paired
bootstrap intervals for the ratio to the preceding and following
controls were [0.941, 1.074] and [0.948, 1.075]. Two pairs gave
38.07 [33.77, 40.52] with ratios [0.942, 1.043] and [0.935, 1.043].
These intervals describe six matched inputs with carried cache state.

| Mean seconds per subsequent cohort | Independent | Four-way | Independent | Two pairs | Independent |
|---|---:|---:|---:|---:|---:|
| Prefill wall | 13.50 | 13.36 | 13.57 | 13.70 | 13.56 |
| Cumulative upload calls | 16.49 | 9.48 | 16.56 | 13.60 | 16.56 |
| Stage ownership overlap lower bound | 7.19 | 0.00 | 7.23 | 4.05 | 7.23 |

Upload calls are host intervals summed across both owners. Overlap is
the positive excess of cumulative stage lock time over phase elapsed
time. These are overlapping diagnostics, not additive latency buckets
or direct DMA measurements. Four-way grouping cut uploads by 28.3%
and cumulative upload time by about seven seconds. It also forfeited
about seven seconds of concurrent stage work. Two pairs recovered
partial concurrency but only saved 11.3% of the upload bytes. The
shorter gaps after the first token came at the expense of later first
emissions. Neither schedule removes the all-prefill completion barrier.

**Next decision.** A wider prompt group alone cannot recover the
lost overlap here. Evaluate concurrent expert ownership on both GPUs
within a layer before changing the runtime. Preserve the independent
pipeline and test first emission as well as total elapsed time.

## Prompt similarity for an existing backlog

**Decision.** Retain this as a throughput benchmark. Keep the current
scheduler unchanged. On the [28-request panel](#fresh-requests-with-a-changing-workload-on-core-1)
on core-1, all three matched sets of eight requests finished sooner
with grouping. Six of the 24 requests had longer
modeled waits for the first token. The worst penalty was 28.28 seconds. An
interactive service needs a queue-delay budget before using this idea.

### Why change membership?

An exploratory replay on the recorded routes found no improvement
from shortening the frequency half-life. At the 24/24 split, resetting
scores between cohorts and aging every 65,536 touches during prefill,
decode aging at 65,536 / 32,768 / 16,384 / 8,192 / 4,096 / 2,048
touches gave 2,466 / 2,475 / 2,531 / 2,710 / 2,927 / 3,621 GiB of
modeled decode uploads. With striped ownership and joint width four
the corresponding values were 2,468 / 2,479 / 2,533 / 2,712 / 2,944 /
3,602 GiB. Changing the scalar increment from four to one, two,
eight or sixteen also increased decode traffic on both layouts.
Reject those variants. The scratch sweeps in `decay1` used source
substitution in the offline replay only. See `trial.py`, `trial2.py`,
`out` and `out2` with `PYTHONPATH=tools`.

Grouping by prompt overlap instead reduced simulated layer-split
decode demand to 1,635 GiB in a preliminary rolling eight-request
lookahead (`decay1/order.py`, `grouping`). The rolling version could
defer requests repeatedly. The hardware test below limits deferral to
one four-request cohort. The panel informed the hypothesis and is now
development data. Qualification needs disjoint inputs.

### What changed on the GPUs?

Only request order. Keep the cold cohort unchanged. Within each
subsequent eight-request block, enumerate the 35 partitions into two
groups of four with the oldest in the first. Maximize the sum of
within-group pairwise multiset intersections of adjacent token pairs.
Use input order to break ties and preserve relative order within
each group. The algorithm sees only prompt tokens, with no route
traces, expected completions or task labels. It forms cohorts ahead
of the timer. No prefix reuse or joint projection. No serving changes.

Inputs include code with shared header text and templated tasks.
The ordered IDs of the three scored blocks follow (zero-based).

```text
 4  7 10 11   |  5  6  8  9
12 15 18 19   | 13 14 16 17
20 21 24 27   | 22 23 25 26
```

All arms use independent strict FP32 histories, 74/80 GiB expert
budgets, per-cohort frequency reset and the same GPU libraries.
All 84 generations matched their independently generated 128-token
sequences and full logit digests. The analyzer recomputes membership
from the original reference and checks the corresponding lane identities.

| Six post-cold cohorts | FIFO before | Similarity | FIFO after |
|---|---:|---:|---:|
| Pooled prefill tok/s | 37.02 | 41.48 | 38.09 |
| Pooled decode tok/s | 21.37 | 25.99 | 21.44 |
| Pooled output tok/s incl. prefill | 13.62 | 16.05 | 13.79 |
| Prefill median [range] tok/s | 37.84 [31.80, 41.34] | 44.71 [34.15, 47.87] | 38.14 [33.58, 41.46] |
| Decode median [range] tok/s | 21.72 [18.64, 23.06] | 27.23 [21.19, 29.99] | 21.82 [18.72, 23.19] |
| Per-request median after first token, tok/s | 4.78 | 5.82 | 4.79 |
| Prefill uploads GiB | 1,783.9 | 1,613.8 | 1,783.8 |
| Decode uploads GiB | 2,607.4 | 1,887.6 | 2,607.3 |
| Process storage reads GiB | 53.77 | 51.19 | 51.12 |
| Inter-token p50 / p95 / p99 ms | 182 / 250 / 321 | 149 / 216 / 266 | 182 / 248 / 318 |
| Maximum inter-token gap s | 8.05 | 8.14 | 8.03 |
| Median TTFT from cohort start s | 10.69 | 9.59 | 10.34 |
| Modeled TTFT from block start p50 / p95 s | 16.10 / 56.39 | 11.51 / 42.42 | 15.25 / 54.30 |
| Modeled completion from block start p50 / p95 s | 43.35 / 80.88 | 31.02 / 68.12 | 42.39 / 78.79 |

Each process also ran the same first four requests. Their wall times
were 74.19 / 73.04 / 70.50 s. Process RSS peaked at 340.7 / 348.0 /
348.0 GiB. Pinned payload peaked at 59.97 GiB per arm and 500 ms GPU
samples peaked at 86,076 / 90,842 MiB over the session.

Pooled decode divides 3,048 post-first tokens by summed decode times.
Pooled end-to-end rates divide 3,072 outputs by summed cohort wall
times. Individual decode rates include the delay after first emission
while other lanes finish prefill. The queue calculation assumes all
eight requests were present when a block started, adding the first
cohort wall duration to the second cohort. No arrival simulation,
HTTP or scheduler overhead. Compare by original request ID. Against
the trailing FIFO control, modeled time to first token changed by
−44.64 to +28.28 s and completion by −49.62 to +27.87 s.

Reordering changes the work of individual cohorts. Only whole
eight-request blocks remain paired. Enumerating all 27 resamples of
the three pairs gives the following pooled ratios and full resampling
ranges. Three distinct blocks cannot establish general confidence.

| Throughput | vs before | vs after |
|---|---:|---:|
| Prefill | 1.121 [1.056, 1.170] | 1.089 [1.049, 1.128] |
| Decode | 1.216 [1.171, 1.286] | 1.212 [1.165, 1.281] |
| End-to-end | 1.179 [1.126, 1.228] | 1.165 [1.119, 1.223] |

### Reproduce

Use the [campaign environment](inkling2-small-results.md#reproduction),
the same idle-device guards and the frozen input file from `turn1`.
The original host and CUDA library hashes begin `05194e55ccd5` and
`606c1f938fcd`. The branch fixture used engine revision `de65e16`
with local benchmark scripts. Raw `affinity1/run.sh`, `manifest` and
`result/` contain the exact commands, hashes, GPU samples and individual
runs. Script hashes for the runner and partitioner respectively are
`932dda84dbaa2036f57040e046f1afd28e2afd103d145c8a53a86528d7536c22`
and `477e6a88ba4e2f9e31a823bdd1ac1bc003630042ca224782f6b0e8bac0860568`.

```bash
export HOST=$RAW/layerhost.so CUDA=$RAW/expertch/nv.so
export REFERENCE=$RAW/turn1/result/reference/generation.json
ln -s "$RAW/turn1/turnover" turnover
OUT=$PWD/result bash tools/benchmark_small_campaign.sh affinity
python3 -B tools/summarize_small_affinity.py "$REFERENCE" result >summary.json
```

### Held-out request order

In `affinity2` use the affinity holdout generator and run
`affinity-reference` into `solo` first. Use its reference in the same
three-arm test above. The shuffled panel contains 28 different 128-token
body excerpts from C, CUDA, Python and Markdown. SHA-256 of the panel
is `6d9afbf0d16e54b1aca276ba2a86f9ceaf989d56b1bb1b40880311db086833e9`.
All three arms passed the independent reference check. Rates over the
last 24 requests, in tokens/s, were as follows.

| Order | Prefill | Decode | Output over wall time | p95 queued TTFT s |
|---|---:|---:|---:|---:|
| FIFO before | 45.17 | 26.62 | 16.83 | 43.82 |
| Grouped | 44.49 | 27.70 | 17.15 | 44.36 |
| FIFO after | 44.79 | 26.42 | 16.70 | 44.08 |

The gain over the first control shrank to 4.1% for decode and 1.9%
over wall time. One request waited an extra 27.74 seconds versus FIFO.
Preserve FIFO. Raw commands and timing records are in `affinity2/run.sh`,
`affinity2/solo` and `affinity2/result` under the campaign directory.

## Independent request turnover at two, four and eight lanes

**Decision.** Keep two lanes as the control for this workload. Giving
more independent histories access to the same two stage locks makes
prefill slightly faster but reduces overall throughput. The extra lanes
share dense weights without sharing matrix operations. Widening this
pipeline cannot substitute for grouping expert work across requests.

On core-1, `lanes8d` ran widths 8, 4 and 2 in that order. Each process
received the first 24 distinct prompts from `turn1/turnover/panel` in
identical order, 128 input and 128 generated tokens each. All 72 output
sequences and full logit digests matched their independent controls,
including the first eight requests per width. The 24/24 split retains
independent attention and convolution state, CPU frame handoff, FP32
reference arithmetic and default LRU. Each worker finishes prefill
before the cohort enters decode. There is no prefix reuse, shared
prompt group, paired kernel, MTP or long-prompt tensor-core profile.

To equalize cache history, discard the first eight **requests** at
each width. Sum counts and elapsed seconds separately over the same
remaining 16 prompts (2,048 prefill tokens, 2,032 decode transitions,
2,048 outputs including first tokens). This differs from the CLI
median that drops one cohort, which warms different numbers of prompts.

| Lanes | Prefill tok/s | Decode tok/s [cohort range] | Output tok/s incl. prefill | Median individual tok/s after first token | ITL p50 / p95 / p99 ms |
|---:|---:|---:|---:|---:|---:|
| 2 | 28.44 | 24.83 [18.99–31.71] | 13.31 | 11.07 | 76 / 125 / 184 |
| 4 | 30.88 | 18.99 [18.10–19.86] | 11.82 | 4.10 | 206 / 278 / 336 |
| 8 | 32.15 | 17.20 [17.18–17.22] | 11.26 | 1.80 | 461 / 566 / 688 |

| Lanes | TTFT p50 / max s | Max first gap s | Decode expert hit % | Uploaded MiB/transition | Peak GPU 0 / 1 MiB | Peak host RSS GiB |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 7.12 / 10.56 | 4.68 | 91.07 | 653 | 85,844 / 90,862 | 346.2 |
| 4 | 11.88 / 17.82 | 12.19 | 85.37 | 1,081 | 86,076 / 90,860 | 346.4 |
| 8 | 19.44 / 32.82 | 26.17 | 83.28 | 1,242 | 86,540 / 89,108 | 340.1 |

Individual rate divides a lane's transitions by its total inter-token
time, including its initial wait. Pool all intervals for nearest-rank
percentiles. Of the 26.167 s worst first gap, 26.019 s elapsed before
the prefill barrier cleared. Excluding first gaps, eight-lane p95
remained 559 ms. The two problems require separate treatment.
[Prior mixed scheduling](#does-removing-the-prompt-barrier-solve-the-stall)
also showed that early release leaves stage contention. The useful
next comparison is same-layer expert reuse across distinct histories
with bounded prefill work between decode opportunities.

The upload counter measures expert payloads only. Across timed decode
phases, process storage reads were 5.21, 4.97 and 4.65 GiB respectively.
GPU peaks are 500 ms samples over whole processes, including warmup.
One ordered run per width and only two measured cohorts at eight lanes
make this a screening result. Cache history by prompt is matched,
but residency varies with scheduling.

### Reproduce the turnover screen

Use the campaign environment and `lanes8d/run.sh` (6423702 plus the
Small test branch changes). Build the regular host using
`../layerhost.sh` and CUDA using `lanes8d/build.sh`. The latter uses
the same defines as `turn1`. Build hashes, exact commands, resource
samples and per-request records are under `lanes8d/w{2,4,8}` in
`hashes`, `lanes.cmd`, `lanes.time`, `gpu.csv` and `lanes/pipeline.json`.
Use a fresh output directory and the original validated reference.

```sh
mkdir turnover
head -24 ../turn1/turnover/panel >turnover/panel
python3 - <<'PY'
import json
a = json.load(open('../turn1/result/reference/generation.json'))
assert len(a['prompts']) == len(a['runs']) == 28
for k in ('prompts', 'runs'):
    a[k] = a[k][:24]
assert a['prompts'] == [list(map(int, line.split())) for line in open('turnover/panel')]
json.dump(a, open('solo.json', 'x'))
PY
for w in 8 4 2; do
    REFERENCE="$PWD/solo.json" LANES="$w" OUT="$PWD/w$w" \
      bash tools/benchmark_small_campaign.sh width-turnover || exit 1
done
```

The long-prompt frame and fixed-GEMM builds were rejected by their
configuration checks (`lanes8a`, `lanes8b`). The earlier CUDA library
rejected a fifth dense bank user (`lanes8c`). Only the test backend's
shared bank reference limit changed. The new eighth lane still owns
its private history. The guard against a ninth attachment remains.

`lanecheck1` used the same `lanes8d/nv.so` for the state test,
including rejecting a ninth user and accepting it after a release.
Both direct and Compute Sanitizer memcheck runs passed (zero errors).

```sh
python3 -B test/inkling2_small_cuda_state.py "$CUDA" --wide-dense --long-prompt
compute-sanitizer --tool memcheck --error-exitcode 40 \
    python3 -B test/inkling2_small_cuda_state.py "$CUDA" --wide-dense --long-prompt
```

## Sharing expert projections within independent decode pairs

**Decision.** Leave this as an opt-in Small experiment. Pairing dense
rows already puts the second request immediately after the first at
each layer. Joint expert projection can save device work, but it saved
zero expert upload bytes in every measured cohort. Widening this
operation alone is unlikely to meet the four-request target.

**Experiment.** The previous [dense pair](../design/inkling2-small.md#sharing-dense-projections-between-independent-small-requests)
shares the attention projections and head. In the middle arm only,
`ifn_small_text_pair_grouped` lends both normalized inputs to the
existing prompt router and grouped expert projector. It then invokes
the correct lane's MLP convolution at its own position. The temporal
post callback would have advanced one history twice. Neither the
released provider nor any CUDA kernel was changed for this comparison.

On core-1 `pairwindow1` uses the 24 prompts, checkpoint, layer split
and CUDA library of `lanes8d`. Each cohort runs dense pairs, joint
expert pairs and dense pairs again, with generation state reset and
expert caches retained. Each arm uses two pairs of independent
requests, 128 input and 128 output tokens per request. Exclude the
first triple from timing. Sum work and elapsed time over the remaining
five cohorts, 2,540 decode transitions per arm. The first control
sees unseen prompts and the trailing control is the closer cache match.
Unlike the width sweep, all arms disable scalar decode postprocessing.
The CLI reports medians of cohort rates instead of these pooled rates.

| Arm | Decode tok/s [range] | Output tok/s incl. prefill | ITL p50 / p95 / p99 ms | Expert MiB per transition |
|---|---:|---:|---:|---:|
| Dense pairs before | 19.41 [17.69–21.03] | 11.96 | 201 / 272 / 337 | 1,111.15 |
| Joint expert pairs | 20.21 [18.95–22.01] | 12.37 | 193 / 262 / 315 | 1,111.15 |
| Dense pairs after | 19.80 [18.62–21.52] | 12.22 | 196 / 266 / 317 | 1,111.15 |

The candidate beat both controls in all five cohorts. Versus the
trailing control the gain was 2.1% for decode and 1.2% over wall time.
Worst first gap was still 12.52 s. Hit rate was 84.94% for each arm.
Peak GPU readings over the full experiment were 86,076 and 89,456 MiB.
Peak host RSS was 346.4 GiB. These peaks cover all three arms together.

**Accounting.** Both stages recorded 6,096 extra joint windows per
candidate cohort (2 pairs × 127 transitions × 24 layers). Subtract
the following control's prompt tile increments from the candidate's
increments on both GPUs. The net two-row tile counts were 3,552,
7,729, 5,539, 4,061 and 7,439. The net quad count was zero. Singles
plus twice the pairs reconcile to 195,072 extra expert picks per
cohort. This estimates a saving of 28,320 weight visits across 975,360
picks (2.9%), assuming the identical prompts pack equally. This is a
dispatch estimate, not a DRAM counter. Actual decode upload counters
matched byte for byte within each measured triple.

All 72 executions matched the independent control's greedy tokens and
full FP32 logit digests. Recheck both the cumulative per-stage window
counts and the outputs with the second command below. The campaign
now runs that check automatically. The original run used the separate
post-run check. No lane reached EOS early in this panel. Synthetic
tests cover unequal retirement and a missing stage window.

```sh
# Same prepared turnover/panel and solo.json as the width screen.
REFERENCE="$PWD/solo.json" OUT="$PWD/trial" bash tools/benchmark_small_campaign.sh pair-turnover
python3 -B test/inkling2_small_pipeline.py --check-pair-windows \
    solo.json trial/pairs/{before,pipeline,after}.json
```

Raw commands, GPU samples and complete reports are in `pairwindow1/run.sh`,
`trial/pairs.cmd`, `trial/gpu.csv` and `trial/pairs/*.json`. Use the
private host build from this branch, rebuilt with the same flags as
`lanes8d`, and the same CUDA binary. This measures neither the
long-prompt tensor-core profile nor speculation.

## Bounding mixed execution with four waiting requests

**Decision.** Keep the two-worker limit available for throughput
experiments. It helped every measured cohort but delayed the first
token for queued users. Keep interactive defaults unchanged.

The [turnover screen](#independent-request-turnover-at-two-four-and-eight-lanes)
suggested 12.6% more output per second with two lanes than with four.
Separate cohorts obscure waiting time. Here all four requests arrive
together. Each worker prefills and decodes one request through EOS or
its token budget, then takes the next queued request. Each of the four
requests retains a private sequence. The limit controls concurrent
work, without recycling or reducing allocated history. Both GPU stages
retain their original locks. Each arm uses the existing mixed path
with no global prefill barrier and no scalar post callback.

On core-1, `mixedbound1` ran four, two and four workers in fresh
processes, using the same 24 distinct prompts in the same order.
All 72 executions (9,216 generated tokens) matched their independent
greedy sequences and full logit digests. Admission timestamps through
final emissions respected the requested worker cap. Exclude the first
cohort from timing in each arm. The other five cohorts contributed
2,560 outputs and 2,540 inter-token intervals per arm. The clock
includes queueing from cohort dispatch, prefill and generation.

| Workers | Pooled output tok/s [cohort range] | TTFT median / max s | Median time to second token s | Median / max completion s | ITL p50 / p95 / p99 ms | Worst gap s |
|---|---:|---:|---:|---:|---:|---:|
| 4 before | 11.83 [10.99–12.54] | 12.05 / 17.78 | 16.33 | 42.19 / 46.60 | 206 / 277 / 327 | 12.18 |
| 2 | 13.14 [11.76–14.55] | 16.47 / 32.61 | 18.50 | 29.33 / 43.55 | 77 / 128 / 175 | 4.67 |
| 4 after | 11.70 [10.87–12.44] | 12.10 / 17.87 | 16.45 | 42.72 / 47.11 | 209 / 283 / 335 | 12.10 |

Two workers raised throughput by 11.1% and 12.2% over the controls.
Total expert uploads fell from 4,854 / 4,854 GiB to 3,782 GiB and
hit rate rose from 86.8% to 89.7%. Queue time reached 23.50 s with
two workers. Every interval exceeding one second followed token one
(15, 10 and 15 occurrences). The p99 alone hides that delay. A
four-request backlog could benefit from two active workers when
completion matters more than time to first output. This experiment
cannot establish an admission policy for live arrival streams.

All arms peaked at 86,076 / 90,860 MiB of sampled GPU memory.
Peak host RSS was 346.4 / 346.4 / 343.5 GiB. Process storage reads
over timed cohorts differed (0.03 / 0.08 / 10.35 GiB). The bounded
arm beat the leading control even with similarly low storage reads.
Five disjoint cohorts in one ordered trial give screening evidence.

Use the turnover screen's input preparation and independent controls,
the host library from `pairwindow1` and CUDA library from `lanes8d`.
The raw `mixedbound1/run.sh`, `trial/hashes`, `trial/*.cmd`,
`trial/*.time`, `trial/gpu.csv` and `trial/*/pipeline.json` preserve
the exact environment, counters and timelines.

```sh
REFERENCE="$PWD/solo.json" OUT="$PWD/trial" bash tools/benchmark_small_campaign.sh mixed-turnover
python3 -B tools/benchmark_small_campaign.py compare-mixed trial solo.json
```

The analysis checks each request against its independent control,
verifies identical settings except worker count, and reports
[median, minimum, maximum] in seconds for request timings. The ITL
array uses nearest-rank p50, p95, p99 and maximum in milliseconds.
Only wall throughput is meaningful when prompt and decode work overlap.

## Two long histories with tensor-core prefill

On 16 December, core-1 ran independent C and English prompts of
N and N−1 tokens on the two RTX PRO 6000 cards. Each arm started a
new process, ran three complete pairs and retained expert caches across
pairs. All three qualify correctness. Rates pool the last two pairs
only. These are warm repeats without KV reuse. The same two prompts
cannot establish performance across workload transitions.

* Serial completes one request before starting the other.
* Alternating prefills both in order, then advances each live sequence
  one token in turn.
* Paired also prefills in order. It shares dense projection and head
  work across two independent sequences. Expert execution remains
  separate. After EOS the surviving sequence advances alone.

One execution owner shares dense banks and expert caches. Each lane
owns its positions, KV, convolution state, scratch and logit digest.
The two rows are independent requests. No draft or verification steps
contribute tokens to these rates.

The old paired path fell through to `ifn_small_attention_state` for
each row even with single-query products enabled. Building the same
probe with `-DIFN_SMALL_PAIR_TILE` runs the existing tiled attention
once per row with that lane's KV, capacity, cursor and scores. The
singleton dispatch stays unchanged.

### Measurement

Prefill includes the first prediction. Aggregate decode counts only the
subsequent transitions over decode time. Output/s includes both first
tokens and both prompts. Serial uses summed prompt and step times,
interleaved uses elapsed time from the first prompt through both
completions. This excludes model initialization and teardown. ITL uses
nearest-rank emission gaps including lane zero's wait for the other
prefill. Uploads count expert bytes during decode per transition.

| 2048 + 2047, 64 outputs each | Prefill tok/s | Aggregate decode tok/s | Output/s | p95 ITL ms | MiB uploaded/step |
|---|---:|---:|---:|---:|---:|
| Serial | 269.03 | 15.63 | 5.50 | 92.59 | 811.47 |
| Alternating | 280.98 | 13.80 | 5.40 | 201.25 | 961.94 |
| Paired, old attention | 271.45 | 10.62 | 4.75 | 244.74 | 961.31 |
| Paired, tiled | 276.33 | 14.61 | 5.46 | 187.92 | 961.31 |

The tiled path recovered 37.6% throughput over the old paired path,
with unchanged expert traffic. It beat alternating by 5.9% but fell
6.5% short of serial. The worst gap was 7.57 seconds. Sampled GPU
peaks were 91,014 / 91,154 MiB for tiled and 91,022 / 91,156 MiB
for serial. Maximum RSS increased from 304.6 to 306.4 GiB.

| 8192 + 8191, 128 outputs each | Prefill tok/s | Aggregate decode tok/s | Output/s | p95 ITL ms | MiB uploaded/step |
|---|---:|---:|---:|---:|---:|
| Serial | 809.35 | 18.53 | 7.54 | 83.11 | 545.40 |
| Alternating | 765.62 | 13.89 | 6.44 | 193.96 | 934.35 |
| Paired, tiled | 809.92 | 14.77 | 6.83 | 185.09 | 932.66 |
| Alternating after | 767.25 | 13.91 | 6.45 | 194.16 | 934.35 |

Aggregate decode in the paired arm improved over alternating. It still
fell 20.3% below serial, with a much longer first gap. The warm paired
runs took 17.197 and 17.207 s to decode 254 transitions each. Both lanes
made about 7.38 tok/s during joint execution. From each lane's first
emission through its last, the first lane achieved only 4.66 tok/s.
It emitted at 10.20 / 10.23 s, waited through the entire second prompt,
then emitted again at 20.63 s. The second lane started at 20.28 s.
A p95 alone misses this problem.

| 8K warm decode | GPU 0 hit rate | GPU 1 hit rate | GPU 0 MiB/transition | GPU 1 MiB/transition |
|---|---:|---:|---:|---:|
| Serial | 96.36% | 89.34% | 119.40 | 426.00 |
| Alternating | 91.54% | 84.04% | 277.61 | 656.73 |
| Paired, tiled | 91.54% | 84.11% | 277.61 | 655.05 |

Hit rates count selections. The shared-projection path reduced upload
volume by only 0.18% versus alternating. Both two-history policies
changed prompt ordering and cache pressure together. The comparison
cannot isolate which caused the extra misses. Serial and paired spent
53.96 and 67.72 ms per useful transition. At an idealized 53.55 GiB/s
on one link, the extra 387.26 MiB would take 7.06 ms, assuming sequential
copies. This is a bandwidth scenario, not measured critical-path time.
Profile refill waits and overlap before attributing the full gap to PCIe.

Sampled memory peaks were 91,558 / 92,132 MiB serial and 91,566 /
92,130 MiB paired. Peak host RSS rose from 326.2 to 331.6 GiB.
Serial reported process storage reads in the excluded first pair
and zero in the timed repeats. The paired process reported zero
filesystem inputs throughout.

**Decision.** Keep paired tiled attention experimental. The paired
and alternating runs matched the independent first and full logit
digests, greedy tokens and per-device prompt selection counts for both
lengths. The 8K test compares tiled against alternating and serial.
Only the 2K test also measured old paired attention. Neither trial
justifies enabling long-context pairing in a server. Measure joint
expert residency and uploads across both requests before widening
the cohort. Give the first lane opportunities to decode during the
second prefill in a separate scheduling experiment.

### Reproduction and numerical checks

Use the [campaign root and reservation procedure](inkling2-small-results.md#reproduction).
These probes used the working tree based on `6423702194ba0ec04fc5b9a15bad6c322f3aba05`.
The raw directories contain the executed sources, `run.sh`, process
commands, timestamps, `gpu.csv`, resource samples and generation JSON.
For N=2048 see `tcd0` (serial), `tcd3` (alternating), `tcd2`
(old paired) and `tcd6` (tiled), each under `trial/pair2048`.
An earlier alternating pilot in `tcd1` predates the mode tag.
For N=8192 see `tc8pair1/{serial,scalar,dense,after}/pair8192`.
The last arm repeats alternating to bracket the paired trial.

Use `wide16/host.sh`, `products2/build.sh` (control) and
`tcd5/build.sh` (same build plus `-DIFN_SMALL_PAIR_TILE`).
Library SHA-256 prefixes in that order are `5fe9eac5e8fa`,
`ecf65e25d3e3` and `7440ed808866`. From a fresh campaign directory,
use the existing model, verified identity, GPU UUIDs and dev token files.
Keep the explicit peer mapping disabled on this host. Run `bash` with
`set -euo pipefail` under the GPU lock and health checks in the raw
script. Select N=2048 and TC_OUTPUTS=64 for the shorter run.

```sh
export HOST="$RAW/wide16/layerhost.so" LENGTH=8192 TC_OUTPUTS=128 REPEAT=3
export MAYA_TC=maya-nvfp4-f16-f32-v1 PROMPT_EP=parallel PROMPT_SCAN=1
export PROMPT_PIN_AFTER_MIB=157696 FLASH=1 DENSE_TC=1 EP_SUM=1 FIXED_GEMM=1
export DENSE_PARTS=1 MX_TC=1 NO_PEER_ACCESS=1 WIDE_LT=0 SCAN_KEEP_ROWS=32
export PREFETCH_YIELD=1 MAPPED_PAGES=1 PROMPT_PREFETCH=1 DECODE_PEER=0 DECODE_LOCAL_LRU=1
for arm in serial scalar dense after; do
    export TC_PAIR=$arm CUDA="$RAW/products2/nv.so" OUT="$PWD/$arm"
    if [[ $arm = dense ]]; then export CUDA="$RAW/tcd5/nv.so"; fi
    if [[ $arm = after ]]; then export TC_PAIR=scalar; fi
    bash tools/benchmark_small_campaign.sh extended
    if [[ $arm != serial ]]; then
        python3 -B test/inkling2_small_tc_pair.py "serial/pair$LENGTH/generation.json" \
            "$arm/pair$LENGTH/interleaved.json"
    fi
done
```

The previous wide FP32 comparison still fails on both experimental
tensor-core builds at start 36, width 16 (0.03955078125 versus
0.03947357088327408). This comparison runs before the paired case.
The non-TC exact build in `tcd6/exact.sh` passed the wide dense and
long-prompt state suite, including private KV across positions 1023
and 1024 and continuing after peer retirement. Compute Sanitizer
memcheck reported zero errors for that suite. This does not qualify
full-model TC execution under memcheck or establish FP32 equivalence.

```sh
compute-sanitizer --tool memcheck --error-exitcode 40 \
    python3 -B test/inkling2_small_cuda_state.py "$RAW/tcd6/nv.so" --wide-dense --long-prompt
```

## Sharing expert execution after long prompts

Two distinct questions follow from the previous paired run. Can we
avoid enough uploads by using experts already on the other card?
Can we avoid reading the same resident weight twice by grouping
both rows on the layer owner? Both trials preserve the original
projection order, FP32 reductions, private convolution state and
the serial logit comparison. Neither changes Mini or the provider.

### Remote hits

The [Maya decode path](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L1880-L1986)
assigns work across cards including misses. First isolate the value
of peer-only hits. Enable the existing mixed-hit path during tiled
paired execution with `DECODE_PEER=1 TC_PAIR=dense`. Compare with
the previous 8K serial control using the same verifier with `--peer`.
Keep the same host and CUDA libraries as the tiled arm above.
See `tc8pairpeer1/run.sh` and `peer/pair8192` under that directory.

Across the two warm trials, the remote cards executed 32,824 rows
in 14,861 calls. Uploads fell from 932.66 to 931.87 MiB per transition.
Decode slowed from 14.77 to 14.12 tok/s (18.027 and 17.946 s).
The p95 gap was 184.79 ms and the worst gap 11.08 s. Output including
the prompts fell from 6.83 to 6.75 tok/s despite 823 tok/s prefill.
Peak sampled GPU use was 91,568 / 92,130 MiB. All six histories
matched serial. Retain the local control. The routing decision changes
subsequent cache contents, so a remote hit count cannot be read as
the number of saved host uploads.

### Joint two-row experts

The two-row probe reuses `ifn_small_text_pair_grouped` and the existing
resident-first split and exact projection kernels. It protects the union
of selected slots through refill, preserves LRU touches in row order
and runs a shared two-row product when both routers select the same
expert. The final reduction still reads each row's original eight slots.
Temporal prefill with a two-token tail keeps its tensor-core arithmetic.
The explicit `ifn_small_cuda_pair_routes` entry selects decode arithmetic
until completion or abort. Compact scratch adds eight activations of
2,304 floats, 72 KiB per device. No additional copy of the model.

At 2K the two routers shared 2,084 picks per pair, only 4.31% of
48,384 selections. The GPU counters across three pairs reported 6,252
shared tiles and 132,648 singles. Even eliminating the duplicate
weight reads leaves the great majority of expert selections intact.

| 2048 + 2047, 64 outputs each | Prefill tok/s | Aggregate decode tok/s | Output/s | p95 ITL ms | MiB uploaded/step |
|---|---:|---:|---:|---:|---:|
| Separate experts | 276.54 | 14.65 | 5.46 | 187.93 | 961.31 |
| Joint experts | 275.57 | 14.92 | 5.49 | 183.45 | 960.86 |

Joint decode took 8.416 / 8.472 s versus 8.561 / 8.644 s.
The worst interval remained 7.56 s. GPU samples peaked at 89,132 /
89,312 MiB joint and 90,876 / 89,314 MiB separate. Sampling and
allocation timing can obscure the small scratch increase.

| 8192 + 8191, 128 outputs each | Prefill tok/s | Aggregate decode tok/s | Output/s | p95 ITL ms | MiB uploaded/step |
|---|---:|---:|---:|---:|---:|
| Separate experts | 809.25 | 14.78 | 6.83 | 185.33 | 932.66 |
| Joint experts | 808.22 | 15.11 | 6.89 | 180.32 | 932.53 |

Joint decode took 16.800 / 16.815 s versus 17.178 / 17.189 s. Each
joint run counted 4,722 two-row products and 88,092 singles, accounting
for every one of the 97,536 picks. No decode pick used prefill
arithmetic. The two lanes each produced 7.56 tok/s during joint steps.
The worst interval remained 10.44 s. Sampled GPU peaks were
89,134 / 89,322 MiB joint and 90,870 / 89,320 MiB separate.
Maximum RSS was 331.6 GiB in both arms. No process filesystem inputs
were reported at 8K. All six histories in each arm at each length
matched the same independent token and logit controls as above.

The 2K and 8K improvements were 1.9% and 2.2% during decode.
Each has only two warm pairs and fixed execution order. With under
1% improvement through completion and nearly identical H2D traffic,
keep the experiment opt-in. The 8K paired result is still 18.5%
behind running both requests serially in the earlier panel.

### Reproducing the joint comparison

The original `wide16` library lacks `ifn_small_text_pair_grouped`.
The first attempt in `tcjoint1` stopped during symbol resolution.
Rebuild the host with the current probe sources. In a fresh campaign
directory use the previous environment and the same CUDA build as
`tcd5` with `-DIFN_SMALL_PAIR_EXPERTS`. Both arms use the same binaries
(sha256 prefixes `0601e7708437` host, `dee2852969e8` CUDA).
See `tcjoint1/build.sh`, `tcjoint2/run.sh` (2K) and
`tcjoint8a/run.sh` (8K). The earlier 2K capture retains device-wide
tile totals only. Current verification requires per-pair tile counts
as collected in the 8K run. Rerun 2K for the newer artifact format.

```sh
ln -s "$RAW/small-avx2.o" small-avx2.o
ln -s "$RAW/wide16/frame.so" frame.so
ORIGIN='$ORIGIN' bash "$RAW/wide16/host.sh"
bash -e "$RAW/tcjoint1/build.sh"
export HOST="$PWD/layerhost.so" CUDA="$PWD/nv.so"
export LENGTH=8192 TC_OUTPUTS=128 REPEAT=3 DECODE_PEER=0
for arm in joint dense; do
    export TC_PAIR=$arm OUT="$PWD/$arm"
    bash tools/benchmark_small_campaign.sh extended
    python3 -B test/inkling2_small_tc_pair.py "$RAW/tc8pair1/serial/pair8192/generation.json" \
        "$arm/pair8192/interleaved.json"
done
```

For 2K set LENGTH=2048, TC_OUTPUTS=64 and use
`$RAW/tcd0/trial/pair2048/generation.json` with `$arm/pair2048/interleaved.json`.

### Where the paired decode time goes

The isolated `tcjointcheck2` test uses synthetic NVFP4 and MXFP8
experts on each GPU. It exercises zero, four and eight common experts,
cold, resident and mixed groups, and an eight-slot limit that forces a
failed refill while resident work is in flight. The next pair on the
same cache must match both scalar reductions byte for byte. Normal
and memcheck runs passed, with zero sanitizer errors. This check covers
the operator and cleanup. Full-model sanitizer qualification remains open.

```sh
python3 -B test/inkling2_small_cuda_ep.py "$CUDA" --check-joint
compute-sanitizer --tool memcheck --error-exitcode 40 \
    python3 -B test/inkling2_small_cuda_ep.py "$CUDA" --check-joint
```

The instrumented 8K repeat in `tcjointtrace1` passed the same six
history comparisons. Warm joint expert calls occupied 12.548 and
12.612 s of roughly 16.8 s per pair. Calls with an upload accounted
for 11.751 and 11.816 s of that time. This includes the router,
cache lookup, projection, copies, synchronization and return to the
host. It does not isolate time blocked on transfers. Shared picks
removed 4.85% of logical expert payload before residency.

Replay the recorded 6,096 layer visits per pair with per-device LRU.
The stripe model fixes ownership to expert ID parity and sums the
larger upload at each layer. It assumes simultaneous, equally fast
links and ignores the cost of peer messages. The first warm pair
actually uploaded 68.76 / 162.44 GiB. Three different model budgets
show why neither post-prompt occupancy nor configured VRAM is a
precise measure of usable capacity.

| Capacity model | Local uploads GiB | Striped uploads GiB | Striped sum of layer maxima GiB |
|---|---:|---:|---:|
| Frozen immediately after prefill | 261.44 | 269.69 | 200.42 |
| Observed process peak payload rounded up to MiB | 229.41 | 248.45 | 186.88 |
| Configured budgets | 198.14 | 198.64 | 155.49 |

The peak model uses 71,870 / 74,102 MiB from `device-tiers.json`.
Local traffic is within 0.8% of both observed warm totals (229.41
versus 231.20 and 229.64 versus 231.43 GiB). This is an in-sample
check on local placement only. With these capacities, striping raises
total traffic by 8.3%. Only 2,411 of 6,096 layer visits have uploads
on both GPUs. Almost every layer needs a remote result. At the
illustrative pinned rate of 53.55 GiB/s per card the transfer-only
difference is 0.79 s per 254 transitions, or 3.13 ms per token.
Even subtracting that difference from 16.8 s gives only 15.9 tok/s.
This calculation excludes any gains from concurrent computation,
pageable staging changes and all communication costs.

```sh
export TC_PAIR=joint INKLEBERRY_SMALL_TRACE_CONTINUATION=1 OUT="$PWD/traced"
bash tools/benchmark_small_campaign.sh extended
python3 -B test/inkling2_small_tc_pair.py "$RAW/tc8pair1/serial/pair8192/generation.json" \
    "$OUT/pair8192/interleaved.json"
python3 -B tools/replay_small_continuation.py --joint "$OUT/pair8192"
python3 -B tools/replay_small_continuation.py --joint --budget-mib 71870 74102 "$OUT/pair8192"
python3 -B tools/replay_small_continuation.py --joint --budget-mib 75776 81920 "$OUT/pair8192"
```

**Architecture decision for review.** Preserve layer ownership as
the fallback. An experiment assigning misses across both cards would
need to run resident projections concurrently with those refills,
return individual rows for the original FP32 sum and measure how much
time both devices actually compute. Pure traffic balancing alone has
a modest modeled benefit. Compare the full path with layer ownership
on the same traces before committing to a placement policy.

## Two-card expert placement during independent decode

**Question.** Does keeping the prefill owner of an expert through
decode reduce the cost of the entire request pair? The previous
traffic replay left two competing effects. The active links can work
together, but the union of misses grows. The live comparison also
measures the next prompt, whose initial cache depends on the preceding
decode. See [Maya's expert overlap](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L1880-L1986).

The probe keeps the router, attention and history on their usual layer
owner. Experiment `stripe` sends both rows and their routes to the
other card. The remote stream starts first. Each device executes its
resident experts while missing experts are loaded in request order.
Each expert stays on the GPU selected by ID parity, even on a miss.
The peer returns packed FP32 rows and their indices. The owner scatters
them into the original slots before the usual reduction. Decode never
uses the two partial sums of the experimental prefill arithmetic.
After one lane retires, the survivor keeps the scalar fallback.

Experiment `parallel` adds a second uploader on visits where both cards
have misses and all selected sources are already in RAM. The existing
prefill pool handles this work. It joins before either cache is lent
out again. Any RAM miss keeps ordered, single-threaded host staging.
Each device retains its local decode LRU and the selection is protected
through refill. The two arms use identical device allocations and the
same Small CUDA library. No peer mapping is enabled.

### Warm repeats at 8K

All three arms matched every serial history for first and full logit
hashes, output tokens and prompt dispatch. All used 88,092 one-row and
4,722 two-row decode products per pair. Both striped arms returned
48,298 remote contributions per pair. The two warm parallel pairs
scheduled concurrent refills at 2,494 and 2,496 of 6,096 layer visits.
These counts show dispatch, not the duration of hardware overlap.

| 8192 + 8191, 128 outputs each | Prefill tok/s | Aggregate decode tok/s | Output/s | ITL p50 / p95 / p99 ms | MiB uploaded/step |
|---|---:|---:|---:|---|---:|
| Layer owner, joint | 810.18 | 15.11 | 6.90 | 126.50 / 180.53 / 236.24 | 932.53 |
| Striped, sequential uploads | 1053.54 | 14.10 | 7.61 | 139.67 / 186.58 / 217.36 | 987.34 |
| Striped, concurrent uploads | 1051.05 | 14.41 | 7.69 | 137.01 / 171.98 / 202.21 | 987.34 |

Warm decode times per pair were 16.809 / 16.820, 18.008 / 18.023
and 17.629 / 17.629 s in table order. Sampled peaks on GPU 0 / 1
were 91,566 / 92,130, 89,134 / 89,322 and 89,134 / 89,316 MiB.
Peak RSS was about 331.6 GiB in each process. No process filesystem
inputs were recorded. The MTP path was off.

All arms needed the same 420.72 GiB of expert uploads for the first
two prompts before decode. The first request took 25.82–25.94 s to
first token. It is the *next* pair that benefits. The layer owner
uploaded about 414 GiB for these prompts and 231 GiB during decode.
Striping reduced the prompt uploads to 295 GiB and increased decode
to 245 GiB. Consequently the 30% warm prefill gain measures cache
continuity. It does not show faster cold prompt kernels.

Concurrent uploads saved roughly 0.39 s per warm pair relative to
sequential uploads, but both striped variants still lost to local
placement in decode. The worst interval between emissions remained
8.21 s for concurrent uploads because the second prefill still blocks
the first request. No serving policy change.

### Where the second card helps and where it waits

Nsight Systems captured the second C/English pair from its first
`ifn_pair_step` start through its last end. Each trace covers 127
steps advancing two independent histories (254 transitions), excluding
prefill and the first prediction. These are profiled seconds.

| Wall-time partition | Layer owner | Striped concurrent |
|---|---:|---:|
| Kernel only | 4.759 | 4.424 |
| Copy only | 6.157 | 7.544 |
| Both | 1.011 | 0.218 |
| Neither | 5.382 | 6.044 |
| Total | 17.308 | 18.230 |

The following measurements intersect that partition. Do not add them
to the totals.

| Within the same interval | Layer owner | Striped concurrent |
|---|---:|---:|
| Both devices active, s | 0 | 3.386 |
| Simultaneous kernels on both devices, s | 0 | 1.163 |
| Simultaneous expert uploads to both devices, s | 0 | 2.138 |
| Expert uploads overlapping any kernel, s | 1.009 | 0.214 |
| Expert uploads with no kernel active, s | 6.076 | 7.396 |
| Joint expert callbacks, s (6,096 calls) | 12.905 | 13.375 |
| No device activity outside CUDA runtime, s | 2.337 | 3.019 |
| Kernel launches | 211,165 | 251,249 |
| Expert misses | 11,869 | 13,096 |
| Expert H2D bytes | 248,281,583,616 | 263,008,456,704 |
| All H2D bytes | 249,093,034,128 | 264,935,998,216 |
| All D2H bytes | 925,074,096 | 2,041,048,024 |

Bank sizes and copy directions match the upload counters independently
on each GPU. The trace includes portable host copies tagged as unified
address transfers. With peer mapping disabled the trace does not isolate
physical peer traffic. The striped return payload alone contains 48,298
FP32 rows of 4,608 elements, plus slot indices. Counting host copies as
additional physical peer traffic would be misleading.

The two links did transfer simultaneously. The striped run also moved
13.72 GiB more expert data and exposed 1.32 s more expert upload time.
[Maya's single-token path](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L1889-L1965)
queues misses on a copy stream before launching hits and gates the
misses with a device event. The remote stream returns rows and signals
completion. Here [ep_begin and ep_join](../../experimental/small/cuda/inkling2_small_cuda_ep.cuh)
launch hits first, wait for both host uploaders before submitting
misses, synchronize the remote stream before returning rows and
synchronize the owner before scratch reuse. This is a concrete difference
in scheduling. The trace does not isolate the cost of each barrier.
The next comparison should hold placement fixed and measure per-device
miss readiness and return dependencies before changing stream ownership.

### Reproducing the pair experiments

Use the campaign model, identity, device, prompt files and idle guards
from the archived run scripts. Build with the flags in
`tcjoint1/build.sh` against the current pair sources. The runs used
`HOST=$RAW/tcjoint2/layerhost.so` and `CUDA=$RAW/stripepaircheck1/nv.so`
(SHA256 `858994eb60728b1508acd1d5e0fc07571fb05898083e8aa89a37cffbf3f3ac87`
for CUDA). Keep peer mapping disabled. Use a fresh directory per arm.

```sh
export MAYA_TC=maya-nvfp4-f16-f32-v1 PROMPT_EP=parallel PROMPT_SCAN=1
export PROMPT_PIN_AFTER_MIB=157696 FLASH=1 DENSE_TC=1 EP_SUM=1 FIXED_GEMM=1
export DENSE_PARTS=1 MX_TC=1 NO_PEER_ACCESS=1 WIDE_LT=0 SCAN_KEEP_ROWS=32
export PREFETCH_YIELD=1 MAPPED_PAGES=1 PROMPT_PREFETCH=1 DECODE_PEER=0
export TC_OUTPUTS=128 DECODE_LOCAL_LRU=1 LENGTH=8192 REPEAT=3
# TC_TURNOVER=0 for repeats or 1 for the six-input sequence
for arm in serial parallel joint stripe; do
  TC_PAIR="$arm" OUT="$dest/$arm" bash tools/benchmark_small_campaign.sh extended || exit 1
  if [ "$arm" != serial ]; then
    python3 -B test/inkling2_small_tc_pair.py "$dest/serial/pair8192/generation.json" \
      "$dest/$arm/pair8192/interleaved.json" || exit 1
  fi
done
# Repeat configuration only. Run for joint and parallel individually.
TC_TURNOVER=0 TC_PAIR="$profile_arm" OUT="$capture" bash tools/benchmark_small_campaign.sh profile-extended
python3 -B tools/analyze_small_campaign.py "$capture/pair8192.sqlite" \
  "$dest/$profile_arm/pair8192" --paired
```

Raw repeats are under `tc8pair1/serial`, `stripepair8a/{stripe,joint}`
and `stripeparallel8a/parallel`. Captures are under `stripeprof1/parallel`
and `stripeprof2/joint`. An initial comparison correctly rejected a
two-pair capture against a three-pair control. The paired analyzer
matches both captured pairs to the corresponding unprofiled pairs.
Separately, calling `qualify` with the first four serial histories
matched all four captured histories in each arm. The original reports
are intact. Both striped schedules passed the synthetic two-card
checks and Compute Sanitizer memcheck.

### Six different prompts in one process

`stripefresh1/run.sh` used `TC_TURNOVER=1`. Each arm first ran C
(8,192) and English (8,191). The table pools the next two pairs,
Hungarian with math and legal with extraction, each 8,192 tokens.
All six prompt ID arrays matched the corresponding files. Each arm
produced 128 tokens per request. Both concurrent arms matched all six
serial histories for first and full logit digests, tokens and prompt
TC dispatch. The four measured requests account for 32,768 prompt
tokens, 508 subsequent predictions and 512 outputs including the four
first predictions. No prefix reuse or MTP.

| Placement | Prefill tok/s | Decode tok/s | Output/s incl. prefill | ITL p50 / p95 / p99 ms | Prompt upload GiB | Decode MiB/transition |
|---|---:|---:|---:|---|---:|---:|
| Serial control | 871.10 | 20.52 | 8.21 | 45.51 / 78.19 / 98.01 | 794.26 | 426.01 |
| Joint layer owner | 914.32 | 19.73 | 8.30 | 93.40 / 161.26 / 215.76 | 801.63 | 537.79 |
| Striped concurrent | 1207.56 | 20.26 | 9.79 | 95.60 / 138.73 / 161.53 | 576.43 | 510.92 |

Compare the two joint schedules directly. Neither process recorded
filesystem inputs or swap. The serial process recorded 13.37 GiB
of storage reads and starts each request after completing the previous
one. Its timing excludes time waiting to start. Sampled GPU peaks
were 91,568 / 92,128 MiB serial, 89,190 / 89,318 MiB joint and
91,566 / 92,126 MiB striped. Peak RSS was about 350.4 GiB per arm.

Striping saved 225.20 GiB of prompt uploads and increased pooled
prefill throughput by 32%. Time to first prediction from pair start
fell from 10.31 / 18.38 to 7.99 / 14.20 s on Hungarian/math and
from 9.19 / 17.56 to 6.57 / 13.04 s on legal/extraction. Aggregate
decode changed from 19.63 to 19.27 and from 19.83 to 21.36 tok/s
respectively. The gain depends on workload. These are two transitions
in one order, with one run per arm. The longest interval between
emissions was still 6.58 s striped and 8.63 s joint. Retain the
experimental switch. This does not qualify interactive scheduling.

## Prompt-ranked eviction and decode-only hit protection

The [traffic replay](inkling2-small-streaming.md#prompt-demand-as-a-decode-eviction-signal--16-december)
found a gap between first-use demand and actual transfers. Test
changing only victim order at the start of decode. All arms use
the same two physical devices, same CUDA and host binaries, same
61,432 MiB pin limit and same expert cache limits. No prefix reuse,
new transfer path or change in numerical profile. MTP is off.

Reproduce with the [existing pair environment](#reproducing-the-pair-experiments).
Use `TC_PAIR=parallel` for LRU, `ranked` for increasing prompt count,
and `protected` for the same initial ranking followed by the two
recency lists. Each timing includes its own ranking work. Keep
`TC_TURNOVER=1` for the workload changes below and use the matching
serial output from `stripefresh1`. Every arm passed serial comparisons
for every token, first and full logit digests and prefill TC picks on
six histories. No process filesystem inputs or process swap. Peak
RSS was about 350.4 GiB. Sampling can miss transient VRAM allocations.

| 8K workload changes | Prefill tok/s | Aggregate decode tok/s | Output/s incl. prefill | Decode uploads GiB | ITL p50 / p95 / p99 ms | GPU peaks MiB |
|---|---:|---:|---:|---:|---|---|
| LRU, earlier | 1207.56 | 20.26 | 9.79 | 253.47 | 95.60 / 138.73 / 161.53 | 91566 / 92126 |
| Prompt rank | 1185.23 | 21.60 | 9.99 | 218.43 | 90.20 / 119.73 / 153.17 | 90926 / 89858 |
| LRU, repeat control | 1208.55 | 20.27 | 9.79 | 253.34 | 95.38 / 136.95 / 156.73 | 89136 / 89318 |
| Prompt rank + protected | 1213.34 | 22.50 | 10.30 | 195.46 | 85.06 / 119.21 / 151.17 | 90870 / 89320 |

Raw paths in order are `stripefresh1/parallel`, `rankdecode1/ranked`,
`rankdecode1/parallel` and `protected1/protected`. The two measured
pairs, Hungarian/math and legal/extraction, advanced 254 transitions
each. Their decode times were 13.160 / 11.906 s in the repeat control
and 11.744 / 10.833 s with hit protection. Time to first prediction
from pair admission changed from 7.98 / 14.17 and 6.57 / 13.05 s to
7.88 / 14.07 and 6.59 / 13.04 s. The longest interval was still
6.58 s because lane one waits for lane two's prompt.

The protected process uploaded 573.98 GiB during those four prefills,
versus 576.49 GiB for the repeat control. It saved most traffic in
decode. Even the excluded initial C/English pair went from 243.88 to
170.74 GiB during decode, with the same prompt warm-up. Two measured
pairs give directional evidence. This panel informed the policy.

### Repeat check

With `TC_TURNOVER=0`, compare against `tc8pair1/serial`. Repeat
C/English with fresh KV three times in each process, then pool the
last two pairs. All six histories in each process matched as above,
with no process filesystem inputs or process swap. Peak RSS about
331.6 GiB per process.

| Repeat policy | Prefill tok/s | Aggregate decode tok/s | Output/s incl. prefill | Decode uploads GiB | ITL p50 / p95 / p99 ms | GPU peaks MiB |
|---|---:|---:|---:|---:|---|---|
| LRU | 1054.73 | 14.42 | 7.71 | 489.82 | 136.81 / 175.76 / 202.14 | 91568 / 89320 |
| Prompt rank | 1026.25 | 15.07 | 7.79 | 455.43 | 132.59 / 168.50 / 201.78 | 91568 / 92132 |
| Prompt rank + protected | 1043.61 | 17.80 | 8.53 | 339.84 | 108.50 / 145.34 / 169.57 | 91556 / 92128 |

Raw paths are `pairreturn8a/control`, `rankdecode2/ranked` and
`protected2/protected`. Warm pair decode times were 17.605 / 17.623,
16.861 / 16.850 and 14.269 / 14.268 s respectively. The protected
arm uploaded 590.98 GiB during warm prefill versus 589.20 GiB for
LRU. Its worst gap increased to 8.31 s. The 23.4% aggregate decode
gain translates to 10.6% more output per second including prefill.
The timing does not cover HTTP admission, cancellation or MTP.

### Repository excerpts outside the policy sweep

Use `TC_TURNOVER=corpus` with the same C/English warm-up followed by
two 8,192-token pairs. The four measured inputs are the first half
of the 16K corpus files prepared by `tools/benchmark_small_campaign.py
prepare "$MODEL" corpus corpus 16384`. The archived input hashes
in `cktim1/input.sha256` matched before launch. The actual six arrays
also matched the expected file slices. These are repository excerpts,
not the repeated-text templates in the earlier panel. They were not
used for the protected fraction sweep. This comparison measures
execution and does not grade the generated code.

Raw `protectedcorpus1/{serial,parallel,protected}` used identical
inputs. The serial reference read 7.37 GiB from storage, so use it
only for the six token, logit digest and TC count comparisons, which
passed in both arms. Neither paired run recorded filesystem inputs
or process swap. Both peaked at about 362.1 GiB RSS.

| C/docs then Python/CUDA | Prefill tok/s | Aggregate decode tok/s | Output/s incl. prefill | Decode uploads GiB | ITL p50 / p95 / p99 ms | GPU peaks MiB |
|---|---:|---:|---:|---:|---|---|
| LRU | 1028.09 | 14.60 | 7.67 | 460.40 | 130.00 / 207.10 / 264.46 | 89134 / 89316 |
| Prompt rank + protected | 1019.73 | 15.24 | 7.81 | 427.49 | 123.39 / 200.51 / 270.89 | 91556 / 92128 |

Both measured pairs improved in decode, 19.617 to 18.517 s and
15.179 to 14.822 s. Prompt uploads rose from 736.39 to 737.52 GiB.
The last lane's TTFT rose from 14.84 to 15.02 s, and the maximum
interval rose from 8.15 to 8.17 s. The aggregate decode gain was
4.4%, with 1.8% higher output per second including prefill and worse
p99. Keep this option in qualification. Retain the LRU control and
avoid a general latency or serving claim.

## Right-size the prefill workspace for two 8K requests

The nominal 74 / 80 GiB expert budgets are ceilings. Neither GPU
reached its ceiling on these requests. A 16K expert window was
reserved even when each prompt fit in 8K. Use the existing 8K
specialization on the host, CUDA frame and CUDA projection builds.
The 32K context limit, 128-row attention tile, weights, 8 GiB reserve
setting and ordered reductions are unchanged. This test makes no
claim about prompts that need additional expert windows.

The compact projection work area alone releases 1,152 MiB of FP32
per-pick outputs per device, plus smaller buffers for input, logits,
gate/up, half inputs, descriptors and indices. The allocator can
reuse this storage for experts, so sampled total VRAM can remain
high. With LRU, peak expert payload grew from 70.31 / 71.93 GiB to
71.73 / 73.58 GiB. With protected eviction it grew from 70.22 /
71.85 GiB to 71.65 / 73.58 GiB. These are independent per-card high
water marks. All four runs reported 144 owned prompt windows per
card across six prompts.

Use `pairwindow8k1/run.sh` for the full build and GPU guards.
Replace `IFN_SMALL_PASS_16K` with `IFN_SMALL_PASS_8K` in
`wide16/{frame,host}.sh` and `tcjoint1/build.sh`, including the
paired grouped host entry point. The SHA256 digests on core-1 are

| Artifact | SHA256 |
|---|---|
| nv.so | `a1b77b09afec42b157821247655d9d16d4503f83a6559c514be9c1862200f87f` |
| layerhost.so | `16b954d935bd4f13d16a73edc3bed2937e5b589980f07d4a004cac26c2495ffb` |
| frame.so | `eb0ad3bbafc622a1882c9eb353d5c30e690907d294c18c21efac3fbf651e2cd9` |

On the pair environment above, use a fresh destination and keep the
same verified inputs. For the corpus panel substitute `TC_TURNOVER=corpus`
and `protectedcorpus1` for `stripefresh1`. The explicit window comparison
accepts only a 16K serial control and an 8K striped candidate with
8K prefill width and all prompts fitting in a single window. The
ordinary comparison still rejects unequal window sizes.

```sh
export HOST="$RAW/pairwindow8k1/layerhost.so" CUDA="$RAW/pairwindow8k1/nv.so"
export TC_TURNOVER=1 LENGTH=8192 REPEAT=3 TC_OUTPUTS=128
for arm in parallel protected; do
  TC_PAIR="$arm" OUT="$dest/$arm" bash tools/benchmark_small_campaign.sh extended || exit 1
  python3 -B test/inkling2_small_tc_pair.py --window8k \
    "$RAW/stripefresh1/serial/pair8192/generation.json" \
    "$dest/$arm/pair8192/interleaved.json" || exit 1
done
```

| Workload changes | Prefill tok/s | Aggregate decode tok/s | Output/s incl. prefill | Decode uploads GiB | ITL p50 / p95 / p99 ms | GPU peaks MiB |
|---|---:|---:|---:|---:|---|---|
| 16K LRU | 1208.55 | 20.27 | 9.79 | 253.34 | 95.38 / 136.95 / 156.73 | 89136 / 89318 |
| 16K protected | 1213.34 | 22.50 | 10.30 | 195.46 | 85.06 / 119.21 / 151.17 | 90870 / 89320 |
| 8K LRU | 1231.88 | 21.58 | 10.19 | 241.01 | 88.28 / 134.46 / 162.04 | 89132 / 89308 |
| 8K protected | 1224.80 | 24.07 | 10.67 | 184.77 | 79.42 / 115.29 / 144.60 | 90872 / 91262 |

Raw 8K paths are `pairwindow8k1/parallel` and `pairwindow8k2/protected`.
The two warm pair decode intervals were 12.461 / 11.082 and 11.019 /
10.086 s respectively. The 8K protected arm still had a 6.50 s
maximum emission gap. Peak RSS was about 350.4 GiB. Both matched all
six serial histories with no process swap or filesystem inputs.
The 8K build also passed synthetic striped comparisons for both
formats and devices and Compute Sanitizer memcheck.

### Isolating launch geometry from memory capacity

The workspace switch changes two variables. In the isolated
`pairwindow8kwide1/run.sh` source copy, force `ifn_wide_picks = true`
in `test/inkling2_small_cuda_projections.cu` before rebuilding the 8K
arm. This puts expert picks on grid X as in the 16K build. The host
library was unchanged. The resulting nv.so SHA256 was
`5920afde824bd66465a6f1be633cf2ceec83c39484271202c16dec968decc994`.

With LRU, this control reached 1223.89 prefill, 20.61 aggregate
decode and 9.94 end-to-end output tok/s. Warm decode took 12.957
and 11.696 s. ITL p50/p95/p99 was 93.17/136.07/167.17 ms.
Decode uploads were 240.99 GiB versus 241.01 GiB with the ordinary
8K grid. Both peaked at 71.734/73.583 GiB of expert payload.
The 8K control beat the 16K baseline by 1.7% in decode. Moving
columns back to grid X added another 4.7% at fixed capacity.
These are single process comparisons. Run-to-run noise could
explain part of the difference. Attributing the entire improvement
to expert residency would overstate the evidence.

All six histories passed the single-window comparison. The forced
grid also passed the synthetic comparisons and memcheck. Keep the
existing grid for unrestricted 16K passes because pick counts
above 65,535 cannot generally fit grid Y.

### Repository excerpts with an 8K workspace

`pairwindow8kcorp1` ran protected first, then LRU. Each used the
ordinary 8K grid in a separate process. The C/docs and Python/CUDA
pairs followed a C/English warm-up. Neither arm recorded filesystem
inputs or swaps. Peak RSS was 362.1 GiB. Both matched all six
independent serial token histories, logit digests and TC dispatch
counts against `protectedcorpus1/serial`.

| C/docs then Python/CUDA | Prefill tok/s | Aggregate decode tok/s | Output/s incl. prefill | Decode uploads GiB | ITL p50 / p95 / p99 ms | GPU peaks MiB |
|---|---:|---:|---:|---:|---|---|
| 8K LRU | 1028.72 | 15.34 | 7.87 | 443.09 | 123.51 / 200.54 / 255.56 | 90688 / 91246 |
| 8K prompt rank + protected | 1020.14 | 16.01 | 8.01 | 410.73 | 118.01 / 191.00 / 251.93 | 90872 / 89312 |

Warm decode times fell from 18.664 / 14.443 s to 17.801 / 13.926 s
at fixed 8K capacity. The policy gained 4.4% aggregate decode while
prompt uploads rose from 725.56 to 728.49 GiB. Relative to the 16K
LRU control, the combined change reduced decode uploads by 10.8%,
improved aggregate decode by 9.7% and improved end-to-end output by
4.4%. This panel falls well short of the synthetic 19% decode gain.
The serial reference recorded storage reads, so these percentages
compare only the striped two-request arms.

The protected 8K TTFTs were 9.23 / 17.06 and 7.85 / 15.16 s.
The longest emission gap was 8.16 s, up from 8.02 s with 8K LRU.
The first request still waits for the second prefill. Keep both
changes experimental. Two measured pairs per process provide little
tail evidence. Preserve LRU and the longer-window build. Evaluate
joint prompt expert execution and bounded interference separately
before adopting a serving policy.

## Do two independent 8K prompts need the same experts?

On core-1, `pairunion1/run.sh` repeats the protected 8K corpus arm
with `INKLEBERRY_SMALL_TRACE_CONTINUATION=1`. Reproduce with the
same verified corpus and library hashes above, one fresh process and
the diagnostic flag. Use the same serial comparison before replay.

```sh
python3 -B test/inkling2_small_tc_pair.py --window8k \
  "$RAW/protectedcorpus1/serial/pair8192/generation.json" \
  "$RAW/pairunion1/protected/pair8192/interleaved.json"
python3 -B tools/replay_small_continuation.py --joint --prompt-union \
  "$RAW/pairunion1/protected/pair8192"
```

All six token histories, logit digests and TC dispatch counts matched.
Peak RSS was 362.1 GiB with zero process filesystem inputs and swaps.
The trace snapshots each GPU's resident keys before each lane, records
actual expert uploads including prefetch, and separates the two demand
histograms. Replay checks per-layer top-eight totals, each card's pick
and upload counters, coverage and the combined demand. Ignore diagnostic
timings. The following numbers count compressed weight payload in GiB.

| Prompt pair | Observed uploads | Uploaded for both and used by both | Distinct demand | Missing at entry | Fixed pool, separate | Fixed pool, joint |
|---|---:|---:|---:|---:|---:|---:|
| C/English warm-up | 418.31 | 108.07 | 310.24 | 310.24 | 531.74 | 310.24 |
| C/docs | 367.97 | 96.76 | 328.62 | 185.95 | 357.12 | 197.33 |
| Python/CUDA | 360.51 | 100.78 | 326.43 | 182.29 | 357.17 | 193.97 |

Only the first two numeric columns describe observed transfers.
Missing at entry assumes perfect retention of future hits. The final
two columns model a bounded schedule. Starting from the actual cache
at each pair boundary, retire oldest entries to make room for 192
maximum-size experts per card (5.873 GiB). Keep every other initial
entry. Reuse that space at every layer. The separate schedule empties
staging between prompts. The joint schedule retains each layer until
both lanes finish it. This requires no routing prediction. Measured
entry payloads were 71.54 / 73.17 and 71.45 / 73.09 GiB. Maximum
per-layer demand was 5.72 GiB on either card for the measured pairs.
The byte model excludes allocator fragmentation, extra activation
storage and any effect on the following decode or next pair.

Joint scheduling alone removes 45.2% of transfers in the fixed-pool
model. Relative to the observed 728.48 GiB, the projected 391.30 GiB
saves 46.3%. Only 197.53 GiB was observed in both upload lists and
both demand sets. Additional savings depend on retention and avoiding
unused uploads. At the historical 107.1 GiB/s aggregate copy rate,
the difference in ideal transfer times is 3.15 s across both pairs.
This is neither a wall-time prediction nor a measured speedup.

**Decision for review.** Test two already queued prompts with private
attention and convolution histories. Advance both through one layer
before releasing its expert slots. Initially issue two unchanged
8K expert calls against the same slots to isolate transfer reuse from
GEMM shape and summation changes. Keep the existing serial control.
Measure time to both first tokens, next decode misses and end-to-end
latency. Deferring the first response can harm interactive use.
Exclude late arrivals and retain the singleton path.

## Layer-alternating prefill feasibility on core-1

The trace prediction justified a scheduling-only experiment in an
isolated copy of the qualification driver. No kernel changes, new
numerical profile or library scheduler. Both 8K prompts were already
available. At each layer, run the left lane then the right lane
through their unchanged complete layer calls. Keep the existing scan
eviction policy and two separate expert GEMMs. An expert already
loaded for the left lane stays available to the right lane. This
tests opportunistic reuse without implementing the replay's fixed pool.

The fixture suspends a synchronous native call at its next layer-load
callback. Two host threads hold the native call stacks. A condition
variable permits one lane at a time to issue work and transfers ownership
96 times including final retirement. Each lane keeps its own frames,
attention and convolution state, and each completes its own head.
The 48 counters per lane telescope over the exclusive intervals.
The shared predictor now sees the other lane of the current layer.
The shorter 8,191-row warm-up disables prediction for that pair.
Both measured lanes have 8,192 rows. Scheduling and the resulting
predictor history change together. CUDA builds, host library, decode
policy, order of inputs and numerical gates are unchanged.

Reproduce on core-1 using a new isolated directory under the same
raw root. Preserve the GPU guards and library settings from
`pairlayers2/run.sh` (corpus) or `pairlayers3/run.sh` (templates).
Those scripts include the transformation. Alternatively apply
`$RAW/pairlayers2/layer-order.patch` once to the `pairunion1` driver
and use the protected 8K commands above with tracing off. The initial
`pairlayers1` fixture lacked a Python executor import and terminated
before any measurements. Both subsequent fixtures used identical code.

| File | SHA256 |
|---|---|
| Input test/inkling2_small_text.py | `555521f41906bbe3c25509b79404ec3aac1f4e4ea462670c84ece88419825411` |
| layer-order.patch | `9376e992960169919a7c5ab43324ae9f6d6bdab86113b6f526f2415d8ef3e4f9` |
| Patched driver | `9d7023a23dc5d57ccb62892d541fdf8a2274063f2f5bfe9c3f9a7ed934e4f80f` |

Prompt throughput uses the sum of exclusive prefill intervals, including
the scheduler handoffs. TTFT uses elapsed wall time from simultaneous
arrival. End-to-end throughput includes all 512 emitted tokens, with
508 transitions in the decode rate. There is one process per arm and
two measured pairs after warm-up. No prefix reuse or speculation.

| Raw arm | Prompt uploads GiB | Prefill tok/s | Decode tok/s | Output/s incl. prefill | ITL p95 / p99 / max ms | GPU peaks MiB |
|---|---:|---:|---:|---:|---|---|
| pairwindow8kcorp1 | 728.49 | 1020.14 | 16.01 | 8.01 | 191 / 252 / 8163 | 90872 / 89312 |
| pairlayers2 | 390.70 | 1290.19 | 15.74 | 8.88 | 197 / 271 / 468 | 90696 / 91256 |
| pairwindow8k2 | 559.12 | 1224.80 | 24.07 | 10.67 | 115 / 145 / 6501 | 90872 / 91262 |
| pairlayers3 | 331.52 | 1459.64 | 24.08 | 11.76 | 113 / 144 / 309 | 90696 / 91256 |

| Pair | Sequential TTFT left / right s | Alternating TTFT left / right s | Wall s before / after |
|---|---|---|---|
| C/docs | 9.23 / 17.06 | 13.37 / 13.48 | 34.86 / 31.72 |
| Python/CUDA | 7.85 / 15.16 | 11.81 / 11.92 | 29.09 / 25.95 |
| Hungarian/math | 7.76 / 13.88 | 11.70 / 11.84 | 24.90 / 22.88 |
| Legal/extraction | 6.60 / 12.98 | 10.48 / 10.61 | 23.06 / 20.67 |

Both trials matched all six independent serial histories per panel
including the shared warm-up, first and full logit digests and TC
dispatch. Peak host RSS was 362.0 and 350.3 GiB respectively.
Both trials reported zero process filesystem inputs and swaps.

On repository excerpts the 390.70 GiB actually uploaded was within
0.2% of the fixed-pool projection. Scheduling improved aggregate
prefill by 26.5% and end-to-end throughput by 10.9%. Decode uploads
rose from 410.73 to 413.59 GiB and aggregate decode fell 1.7%.
Templates improved 19.2% and 10.2% respectively, with essentially
unchanged decode. Prompt upload reduction alone does not predict
the runtime gain. The proof of concept still runs the original
two matrix operations and all attention separately.

**Review before integration.** All four pairs finished earlier.
The first lane waited 3.88–4.14 s longer for its initial token.
The worst emission gap shrank because the second prefill no longer
runs between the first two emissions. Mean TTFT increased. Do not
enable this for interactive traffic by default. Consider a single
native execution owner advancing two explicit layer cursors only
for already queued bulk requests. Keep separate attention and
convolution, one set of expert slots, and an independent prefill
fallback. The two suspended host stacks are an experimental timing
fixture only. No cancellation, fairness under new arrivals, memory
pressure recovery or production scheduling guarantee follows from
these four pairs.

## Combining expert products after sharing layer residency

Hypothesis: each expert used by both lanes can be expanded once,
then projected twice as wide. The existing `ifn_maya_tc_range`
in [the adapted projection path](../../experimental/small/cuda/project_maya/inkling2_small_tc.cuh)
already gathers, expands, runs gate/up, applies SwiGLU, expands
down, runs down and scatters. Only its permutation and range boundaries
change in this diagnostic. The same 16K buffers are used in both arms.

Raw `pairgemms1` on core-1 contains the guarded `run.sh`, build flags,
inputs, per-device outputs and `san.log`. Use a fresh directory
containing a snapshot of the test tree. After the same GPU reservation,
UUID, idle, memory and pressure checks, with CUDA 13.5 on the path:

```sh
set -eu
d="$RAW/pairunion1/protected/pair8192"
sed -e 's/ -shared / /' \
    -e 's@inkling2_small_cuda_projections.cu@inkling2_small_union_replay.cu@' \
    -e 's/-o nv.so/-o replay/' "$RAW/tcjoint1/build.sh" >build.sh
bash build.sh
python3 -B tools/analyze_small_union.py "$d" . --prepare
sed -n '1p;41p' gpu0.in >mini.in
CUDA_VISIBLE_DEVICES="$GPU0" compute-sanitizer --tool memcheck --error-exitcode 8 ./replay <mini.in
CUDA_VISIBLE_DEVICES="$GPU0" ./replay <gpu0.in >gpu0.out &
pid=$!
status=0
CUDA_VISIBLE_DEVICES="$GPU1" ./replay <gpu1.in >gpu1.out || status=1
wait "$pid" || status=1
test "$status" = 0
python3 -B tools/analyze_small_union.py "$d" .
```

Measured 96 layer shapes per GPU from the two repository pairs,
excluding warm-up prompts. Each shape ran one untimed equality pass
then five measured passes in alternating order. GPU 0 group count
fell from 32,571 to 17,319 and GPU 1 from 32,507 to 17,286.
All populated FP32 output slots were finite and bitwise identical on
the equality pass. Memcheck passed layers 0 and 40 on GPU 0.
The fixture uses synthetic packed weights, scales, input values
and row permutations. Only the per-expert counts are measured routes.

| Sweep | Separate ms min / median / max | Combined ms min / median / max |
|---|---:|---:|
| NVFP4 | 4025.96 / 4029.05 / 4039.98 | 3143.07 / 3150.71 / 3154.40 |
| MXFP8 | 856.05 / 856.32 / 858.66 | 671.34 / 672.98 / 673.70 |
| All | 4882.28 / 4885.29 / 4898.64 | 3814.46 / 3823.69 / 3827.94 |

For each repetition sum the slower CUDA event interval per layer
across independently running devices, then summarize those sums.
This models a barrier after each layer. It excludes transfers,
host permutation, final reduction, actual synchronization and overlap
with cache misses. No end-to-end timings or token latency come from
the replay. GPU 0's cumulative median fell from 4683 to 3627 ms
and GPU 1's from 4703 to 3646 ms.

The modeled 21.7% projection time reduction would save 1.06 s if
it transferred completely to the 25.40 s two-pair prefill. That
would increase throughput by roughly 4.4% before extra costs. A
16K output buffer also needs 1152 MiB more per card than 8K.
Keep the replay for qualification. Defer integrating combined
products until a real trace establishes that the saved time can
outweigh lost overlap and extra memory. Prefer investigating the
remaining exposed transfer and attention intervals first.

## Single-row clipping with two independent histories · 16 December

Each lane still has a private attention state. The paired attention
path invokes the [single-query kernel](inkling2-small-results.md#parallel-clipping-for-a-single-attention-row--16-december)
once per lane. No sharing of KV, changes to projections, routing,
prefetch or scheduling. The solo screen saved about 1 ms per row.
At 16 aggregate tok/s that suggests a small effect even if all of
the saved time translates to the two-history schedule.

Raw `clipb2/run.sh` builds the existing `pairwindow8k1` CUDA library
with only `-DIFN_SMALL_DECODE_CLIP` added. Run the existing 8K corpus
turnover command using `TC_PAIR=protected TC_TURNOVER=corpus`,
`TC_OUTPUTS=128` and `REPEAT=3`, first with v2 then v3. This uses
separate prompt passes, followed by striped joint decode. The
alternating-layer scratch patch is absent. Both arms passed the
six-history comparison with `protectedcorpus1/serial` via
`qualify(..., window8k=True)`, allowing only the declared v2 to v3
attention version in the candidate alongside the usual experiment
differences. The initial paired run used 8192 / 8191 tokens and the
next two pairs used distinct 8192-token corpus prompts.

| Two active requests | v2 | v3 |
|---|---:|---:|
| Initial decode s | 13.308 | 13.020 |
| C/docs and Python/CUDA decode s | 17.856 / 13.926 | 17.513 / 13.645 |
| Aggregate prefill tok/s | 1019.33 | 1019.66 |
| Aggregate decode tok/s | 15.98 | 16.30 |
| Per lane during decode tok/s | 7.99 | 8.15 |
| Pooled ITL p50 / p95 / p99 ms | 118.27 / 187.42 / 254.51 | 115.70 / 187.24 / 254.42 |
| Longest ITL including second prompt ms | 8181 | 8121 |
| Output/s including prompts | 8.00 | 8.08 |
| Decode upload MiB per transition | 827.95 | 827.92 |
| Sampled peak GPU 0 / 1 MiB | 90872 / 89308 | 89128 / 89310 |

Rates exclude the initial pair. Each measured pair contributes 127
decode transitions per lane, 508 in all. Both lanes stayed active
throughout. The screen found 2.0% higher aggregate decode and 1.0%
higher end-to-end throughput. One process per arm and two distinct
pairs give insufficient evidence for promotion. Sequential prefill
still stalls the first lane. These results do not qualify a service
latency target or MTP.

## Stage overlap after two independent long prompts

### Hypothesis and scope

The 24/24 split leaves one card waiting during most single-request
decode steps. Two independent requests can use different halves of
the model at the same time. With identical stage durations, negligible
handoff cost and no contention the upper bound is 2× alternating
scalar throughput. This tests the same scheduling idea as the
existing short-prompt [pipeline](../../test/inkling2_small_pipeline.py)
with the TC prompt loader. It uses no joint matrix products or MTP.

On core-1 `stage8k1/run.sh` modifies an isolated copy of the
qualification driver. Its `experiment.patch` SHA-256 is
`801f09e3a18958d9e9947feeadf46a9755fcb07312803cd3416bd5df2f24b2e6`.
The original source is `orig.py` in the same directory. With the
`clipb2` build and corpus settings, use `TC_PAIR=scalar`, unchanged
8K workspace, no explicit peer mapping, local layer-owner eviction,
two sequential prompts and one 128-output budget each. Apply the
patch only in scratch. Run `bash tools/benchmark_small_campaign.sh extended`
with `IFN_STAGE_OVERLAP` unset for control and set to 1 for the
candidate. The tag `stage_trial=two-stage-handoff-v1` is present on
every candidate pair. Retain the same short-lived two-worker setup
inside the measured decode interval.

- Each worker advances a private sequence. It holds stage zero through
  the synchronous frame transfer and acquires stage one before yielding
  stage zero. The head runs back on GPU 0. Release stage one **before**
  acquiring zero for the head, so there is no circular wait.
- Both workers share the same immutable checkpoint, each device's
  exclusive projection workspace and an expert bank sized for all
  host payloads. Serialize host bank lookups and require no RAM
  eviction. This protocol cannot lend evictable backing to a second
  worker without an explicit lifetime guarantee.
- The stage spans include waits and host work. Their overlap measures
  simultaneous ownership. Only a CUDA timeline could quantify SM
  concurrency. Both directions passed the unmapped handoff sentinel.
- Compare each lane to `protectedcorpus1/serial` with the known 16K
  to 8K single-window reservation and v2 to v3 attention version
  differences checked explicitly. The existing scalar checker requires
  exact tokens, both logit digests, TC pick counts, complete expert
  accounting and alternating emission order. A free-running scheduler
  would require a separate ordering contract.

### Repository excerpts

`stage8k1` starts with C/English (8192 / 8191), then C/docs and
Python/CUDA (8192 each). Prefix reuse is off. Pool the latter two
pairs, 508 decode transitions and 512 outputs. Both arms matched all
six reference histories. For each of the three pairs, upload bytes
matched exactly per GPU. Both measured zero filesystem inputs, swap
and host bank evictions.

| Measure | Alternating | Stage overlap |
|---|---:|---:|
| Initial decode s | 18.344 | 12.088 |
| Two measured decode times s | 19.958 / 15.170 | 13.142 / 9.625 |
| Aggregate decode tok/s | 14.46 | 22.31 |
| Mean per lane during decode tok/s | 7.23 | 11.16 |
| Pooled ITL p50 / p95 / p99 ms | 128.42 / 212.81 / 333.16 | 83.32 / 143.40 / 212.21 |
| Worst gap including peer prompt s | 10.505 | 10.542 |
| Prefill tok/s | 773.49 | 772.36 |
| Useful output/s including prefill | 6.60 | 7.84 |
| Upload MiB per transition | 888.97 | 888.97 |
| Sampled peak GPU 0 / 1 MiB | 90872 / 89310 | 90686 / 91254 |
| Peak RSS KiB | 379684924 | 379690980 |

Decode improved 54.3% and end-to-end output 18.8%. Expert cache high
water marks were identical, with 64,413,646,848 pinned bytes in
each process. On C/docs the two stage spans summed to 24.024 s in
13.142 s wall time. Python/CUDA used 17.455 s in 9.625 s. The first
lane still waits for the entire second prompt after its first token.

The [striped v3 screen](#single-row-clipping-with-two-independent-histories--16-december)
on the same prompt IDs gave 16.30 aggregate decode tok/s but 8.08
output/s including prefill. Local eviction across the stage boundary
costs prompt reuse. The overlap experiment wins on decode alone and
still trails that schedule through completion on this output budget.

### Reversed order on mixed prompts

`stage8k2/run.sh` uses the identical scratch driver (both patched files
SHA-256 `d596df547bd554a14ec60ca7e9b3c21356e784dd0fa49375cb51da0ea7c1032c`).
Use `TC_TURNOVER=1`, reference `stripefresh1/serial`, candidate first,
then unset `IFN_STAGE_OVERLAP` for the control. Same initial pair and
budgets. The next pairs are Hungarian/math and legal/extraction.
All six histories per arm matched the independent reference under
the same checks, including original emission order.

| Measure | Alternating | Stage overlap |
|---|---:|---:|
| Initial decode s | 18.371 | 12.369 |
| Two measured decode times s | 13.124 / 12.912 | 8.347 / 8.135 |
| Aggregate decode tok/s | 19.51 | 30.82 |
| Mean per lane during decode tok/s | 9.76 | 15.41 |
| Pooled ITL p50 / p95 / p99 ms | 94.57 / 174.31 / 224.52 | 58.68 / 113.82 / 158.37 |
| Worst gap including peer prompt s | 8.515 | 8.661 |
| Prefill tok/s | 911.23 | 901.70 |
| Useful output/s including prefill | 8.24 | 9.67 |
| Upload MiB per transition | 518.85 | 518.82 |
| Sampled peak GPU 0 / 1 MiB | 90686 / 91250 | 90872 / 91250 |
| Peak RSS KiB | 367447232 | 367456552 |

Decode improved 58.0% and end-to-end output 17.3%. Prefill fell
1.0%. The sole upload difference was 17,915,904 fewer bytes on
GPU 0 in the Hungarian/math decode. Again no filesystem inputs,
observed swap or RAM evictions. Different workloads and two measured
pairs per comparison preclude a release claim. A reversal on the same
inputs and six warm repetitions per arm remain necessary.

**Decision for review.** Preserve this as an isolated feasibility
experiment. The largest observed gain came from executing different
requests concurrently on the two layer owners. The cost is reduced
expert reuse during subsequent prompts and a long wait after lane
zero's first token. Test alternating-layer prompt preparation with
this two-stage decode before deciding on a maintained scheduler.
Require a device trace, bounded admission and lifetime tests for
failure, unequal completion, cancellation and safe retirement.
Keep evictable host storage excluded until outstanding transfers
can retain their backing across evictions. No changes to the public
API, Mini, server or ordinary Small scheduler.

## Combining alternating-layer prefill and concurrent scalar decode

**Decision for review.** On two long requests the combined fixture
improves completion time over the other three layer-owner schedules.
It delays the first request's first token while bringing its second
token forward. The earlier striped experiment is still competitive
on short mixed outputs. Keep the two-stage scheduler isolated until
a longer reversal and a lifecycle review.

### What changed

The earlier two-stage test saved decode time but left the first
stream waiting 8–11 s for the other prompt. Instead, finish both
prompts' layer L before starting layer L+1. Keep the existing
[one-layer lookahead](inkling2-small-profiling.md#use-second-lane-attention-to-fetch-the-next-layer)
while processing the second lane. Once both prompt workers have
drained, switch from striped expert placement to layer ownership.
Two workers can then advance independent scalar steps on different
cards under the [stage locks](#stage-overlap-after-two-independent-long-prompts).
The same weights, unmapped handoff, FP32 history, ordered combination,
v3 attention, local eviction and 8K workspace are used throughout.

This is a two-by-two comparison. Prompt alternation includes the
predictor, so the comparison does not isolate prefetch by itself.
The preceding prefetch experiment measures that increment separately.
Each arm uses a fresh process, an initial 8192 / 8191 C/English pair,
then two different 8192 / 8192 pairs. All six histories in every arm
matched isolated tokens, first and full logit digests and TC counts.
The initial pair is excluded. Each timed arm processes 32,768 prompt
tokens, 508 decode transitions and 512 useful outputs. Decode rates
are aggregate, per-lane means are half these figures. Both requests
start waiting together, including the delay until lane one's prefill.

| Input | Prompt schedule | Decode schedule | Prompt upload GiB | Prefill tok/s | Decode tok/s | Output/s incl. prefill | p95 / max ITL ms |
|---|---|---|---:|---:|---:|---:|---:|
| Repository | Sequential | Alternating | 963.90 | 773.49 | 14.46 | 6.60 | 212.81 / 10505 |
| Repository | Sequential | Overlap | 963.92 | 772.36 | 22.31 | 7.84 | 143.40 / 10542 |
| Repository | Alternating layers | Alternating | 535.14 | 1145.30 | 14.43 | 8.02 | 217.58 / 394 |
| Repository | Alternating layers | Overlap | 535.14 | 1150.09 | 22.14 | 9.95 | 148.59 / 339 |
| Mixed | Sequential | Alternating | 798.30 | 911.23 | 19.51 | 8.24 | 174.31 / 8515 |
| Mixed | Sequential | Overlap | 795.07 | 901.70 | 30.82 | 9.67 | 113.82 / 8661 |
| Mixed | Alternating layers | Alternating | 475.61 | 1341.69 | 19.50 | 10.14 | 167.13 / 292 |
| Mixed | Alternating layers | Overlap | 475.73 | 1348.43 | 30.68 | 12.53 | 109.40 / 298 |

The combined fixture improved useful output/s by 50.9% and 52.0%
relative to alternating steps with sequential prompts. Comparing
against overlap with sequential prompts isolates the scheduling
tradeoff. The next table gives seconds from admission, first lane
then second lane. Finish is the later of the two last emissions.

| Inputs | Sequential first | Combined first | Sequential second | Combined second | Finish before → after |
|---|---|---|---|---|---|
| C/docs | 11.92 / 22.23 | 13.56 / 13.66 | 22.46 / 22.61 | 13.89 / 14.00 | 35.38 → 26.81 |
| Python/CUDA | 10.52 / 20.30 | 14.73 / 14.83 | 20.50 / 20.60 | 15.05 / 15.15 | 29.92 → 24.62 |
| Hungarian/math | 10.38 / 18.87 | 12.11 / 12.24 | 19.04 / 19.10 | 12.40 / 12.47 | 27.22 → 20.66 |
| Legal/extraction | 9.15 / 17.59 | 11.93 / 12.06 | 17.70 / 17.80 | 12.15 / 12.24 | 25.72 → 20.20 |

Both combined runs kept the 8 GiB reserve and sampled zero swap,
zero host expert evictions and zero process filesystem inputs. Peak
pinned payload was 64,407,674,880 bytes. Peak RSS was 379,591,420 /
367,342,876 KiB and sampled GPU 0 / 1 peaks were 90,880 / 91,252 MiB
and 90,688 / 91,254 MiB respectively. No memory-pressure fallback
or shared cache across processes was tested.

### Comparison with the earlier striped option

The separate v2 `pairahead1` and `pairahead2` fixtures used striped
joint decode and protected cache hits. They reached 9.39 / 12.50
output/s with faster prefill (1473 / 1657 tok/s) and slower decode
(15.75 / 23.99 tok/s). The combined fixture improved end-to-end
rates 6.0% / 0.2% over that historical reference. Version, placement,
eviction and concurrency all differ. The mixed result is too close
to call. In particular, the combined approach uploaded 535 / 476 GiB
during measured prefill compared with 401 / 345 GiB striped. Changing
expert ownership between prefill and decode costs cache locality on
the following request. This is worth measuring over longer sequences
before selecting a scheduler.

### Reproduce the four-arm check

Use the `stage8k1` and `stage8k2` directories above and their
`layerstage1` and `layerstage2` counterparts under the same RAW root.
The latter retain the exact transformation (`run.sh`, `orig.py` and
`experiment.patch`). The patched test driver SHA-256 in both is
`21fe824877e7ef1ca07f237be593dd57870b66acbf850c246973a7233776dc28`.
Use a fresh scratch copy of 146a8c6. Only the scratch fixture reuses
`PREFETCH_NEXT_MX=1` to select `pair-next-layer-yield-v1`. The maintained
driver has no combined scheduler. Repository excerpts ran control
first, mixed inputs ran overlap first. This screens two workloads
with different ordering. It does not replace a same-input reversal.

```bash
for i in 1 2; do
    oracle=protectedcorpus1
    if [[ $i = 2 ]]; then oracle=stripefresh1; fi
    python3 -B test/inkling2_small_tc_pair.py \
        "$RAW/$oracle/serial/pair8192/generation.json" \
        "$RAW/layerstage$i/candidate/pair8192/interleaved.json" \
        --stage-controls "$RAW/stage8k$i/control/pair8192/interleaved.json" \
        "$RAW/stage8k$i/candidate/pair8192/interleaved.json" \
        "$RAW/layerstage$i/control/pair8192/interleaved.json" || exit 1
done
```

## Peer residency lookup on independent pairs · 16 December

Repeat the [solo scan experiment](inkling2-small-streaming.md#incremental-expert-residency-for-striped-decode--16-december)
on the protected turnover corpus. Both new arms used the
`clipb2/nv.so` v3 binary and the 7e3deb0 test source with only the
middle arm updating the layer mask on descriptor changes. The
earlier `clipb2` control predates the solo protection option. Its
paired protection fraction was also 90%. Each raw directory's
`run.sh` records the driver and launch. Use `TC_TURNOVER=corpus
TC_PAIR=protected TC_OUTPUTS=128 LENGTH=8192 REPEAT=3` with
`bash tools/benchmark_small_campaign.sh extended` in that guarded
environment. Raw panels are in `candidate/pair8192/interleaved.json`.

Each pair advances two independent histories for 127 steps after
two sequential prefills. Rates use 254 transitions divided by
decode wall time. ITL is nearest-rank p95 over 254 within-lane
emission gaps in milliseconds. There is one observation per pair.

| Arm | Pair 1 tok/s · p95 | Pair 2 tok/s · p95 | Pair 3 tok/s · p95 |
|---|---:|---:|---:|
| clipb2 | 19.51 · 134.91 | 14.50 · 198.36 | 18.62 · 167.44 |
| pairmasktrial1 | 20.09 · 131.25 | 14.81 · 199.20 | 18.99 · 165.59 |
| pairmaskcontrol1 | 19.56 · 134.78 | 14.52 · 197.62 | 18.60 · 166.64 |

The serial qualification passed for both new panels, including
tokens, both logit digests and TC counts for all six requests.
Shared picks, remote picks, parallel refill counts and tile counts
matched. The separate per-GPU traffic equality check **failed**
for both new panels. Compared with clipb2, the mask loaded two
additional experts on GPU 1 for pair 3 (+50,761,728 bytes).
The later scan loaded one additional expert each for pairs 2
and 3 (+17,915,904 bytes each). Prompt upload volumes had
already diverged. The reports do not identify the first different
victim. Peak RSS with the mask was 379,677,604 KiB and sampled
GPU peaks were 90,872 / 91,258 MiB.

Keep this as a screening result. The roughly 2–3% decode gain
does not establish an isolated win on matched transfer schedules.
Capture cache keys at each prefill boundary before attributing
differences in the next continuation to the dispatch change.

### Split direct products with two independent requests · 16 December

Source `4af15f1`, same checkpoint and device guards as the
[direct prompt trace](inkling2-small-prefill.md#split-direct-products-independent-routing-check--16-december).
Raw `dense512pair/{build.sh,host.sh,run.sh,check.log,serial,protected,paired.json}`
in the same campaign. CUDA SHA-256
`dfb688ab2f50312ec724d7abef65e0e6124aa8c1f78b877ae697781736adb112`.
The 8K build retained v3 decode attention, private query tiles and
512/128 attention/direct products. Direct-chunk memcheck passed
with zero reported errors. After the guarded setup in run.sh:

```bash
export TC_OUTPUTS=128 DECODE_LOCAL_LRU=1 LENGTH=8192 REPEAT=3 SUITE=dev
export TC_TURNOVER=corpus DECODE_PEER=0 NO_PEER_ACCESS=1
for mode in serial protected; do
  OUT="$PWD/$mode" TC_PAIR=$mode bash tools/benchmark_small_campaign.sh extended
done
python3 -B test/inkling2_small_tc_pair.py serial/pair8192/generation.json \
  protected/pair8192/interleaved.json
```

All six prompt histories matched in serial versus protected pairs
and against the corresponding archived 128-row pair (`clipb2/candidate`).
Checked every output token, prefill and continuation logit hashes,
and per-GPU TC picks. The six serial results also matched the earlier
`protectedcorpus1/serial` control with 16K expert reservation and v2
decode attention. No speculative verification.

| After the first pair | Prefill tok/s | Aggregate decode tok/s | Output incl. prefill tok/s | Decode MiB/transition | ITL p50/p95/p99 ms |
|---|---:|---:|---:|---:|---|
| Serial 512/128 | 776 | 16.40 | 7.00 | 707 | 54 / 109 / 156 |
| Archived pair 128/128 | 1,020 | 16.30 | 8.08 | 828 | 116 / 187 / 254 |
| Pair 512/128 | 1,043 | 16.23 | 8.15 | 830 | 116 / 189 / 249 |

Each pair emits 256 tokens including two first predictions. Decode
counts 254 subsequent transitions per pair. All three pair rates in
order were 19.55, 14.45 and 18.53 tok/s. The last two pairs average
8.12 tok/s per lane during decode. Each prompt is distinct. The
first pair starts with empty caches. Serial and protected runs have
different placement and eviction policies, so the difference cannot
be assigned to batching alone.

The maximum observed gap after the first pair was 8.163 seconds.
Lane zero's first prediction precedes lane one's prefill. The decode
clock excludes that wait, while the emission timestamps include it.
This still precludes treating the pair as a latency-qualified serving
path. The archived comparison gives directional evidence of better
prefill and no decode gain. Two post-startup pairs do not establish
a performance regression or a release percentile.

| Pair | Shared picks / 97,536 | Hit rate by selection | Decode uploads GiB | Same two serial runs GiB |
|---|---:|---:|---:|---:|
| 1 | 4,722 | 91.21% | 161.9 | 164.9 |
| 2 | 1,481 | 86.23% | 249.4 | 192.4 |
| 3 | 2,405 | 91.10% | 162.3 | 158.3 |

Shared picks count duplicate selections within each two-row dispatch.
Only 1.52% of picks in the slowest pair could share an expert at
the same step. The second pair accounts for about 57 of the 61 GiB
excess traffic after startup. Check which experts survive the second
prefill before tuning grouped kernels. Sampled peaks were 90,878 /
89,314 MiB in the pair process and 89,126 / 89,312 MiB in serial.
The paired runs reported zero swap.

### Prompt frequency with overlapping GPU stages

Does the optional eviction trial in 23394e2 still help when independent
requests overlap at the 24/24 layer cut? The disposable two-stage driver
from `layerstage1` applied the same prompt frequency scores to each
GPU's local layers. Both arms used the same 8K expert window, next-layer
prefetch, FP16 tensor-core prefill, no explicit peer mapping and 8 GiB
reserve per card. Each arm ran three independent pairs with 128 outputs per lane.
The first pair used 8192/8191 inputs, the rest 8192/8192. Rates exclude the startup pair and pool
the remaining two pairs (508 transitions, 512 outputs including first
predictions). The output column includes prefill. Gaps use lane emission
timestamps.

| Panel, execution order | Prefill tok/s | Decode tok/s | Output tok/s | Prompt uploads GiB | Decode MiB/transition | p50/p95/p99/max gap ms |
|---|---:|---:|---:|---:|---:|---|
| Repository, frequency | 1049 | 22.98 | 9.60 | 536.3 | 760 | 80/137/220/388 |
| Repository, LRU | 1153 | 21.64 | 9.87 | 534.1 | 885 | 85/155/207/352 |
| Mixed, LRU | 1109 | 28.96 | 10.88 | 474.2 | 506 | 61/122/160/345 |
| Mixed, frequency | 1193 | 32.07 | 11.82 | 479.4 | 400 | 54/113/163/315 |

All 24 lane outputs and logit digests matched their serial controls
(`protectedcorpus1`, `stripefresh1`) after accounting for the archived
attention tile, prefetch and window configuration differences. Sampled
peaks across the four runs were 90,880 and 91,270 MiB. Process storage
reads during prefill varied from 1.60 to 6.30 GB. Both second arms
prefilled faster, so order and page-cache state confound attribution.
Frequency reduced decode uploads on both panels, but net output changed
by −2.7% and +8.7%. Keep LRU and leave this combination in scratch.

Reproduction on the same host uses `bash run.sh` in fresh copies of
`freqstage1` and `freqstage2` under the campaign RAW root with their
sibling dependencies. Both generated drivers hash to
`5639b3086309911e390c2b52061075080463820cc49eed2755a2d13dd27842bf`.
Each arm retains `pair8192/interleaved.json`, `gpu.csv` and command
receipts. The session logs contain the checks and pooled rates.

### Which stage should own the output head?

The combined two-request experiment normally hands off after layer
23, then reacquires GPU 0 for each vocabulary projection. At 200,058
rows of 4,608 BF16 values the head needs 1,843,734,528 bytes plus
scratch. Moving it to GPU 1 removes the return lock acquisition
but competes with the eight MXFP8 expert layers. Both requests
must still serialize on GPU 1. On the first control the second
stage occupied 19.13 of 24.05 s of warm decode, so even making the
first stage free with no cost on the second could deliver at most
26.6 tok/s on that schedule.

Use the layerstage1 scratch driver under the same core-1 campaign
root. In stagehead1/run.sh, record the elapsed time waiting for
the GPU 1 lock while still holding GPU 0 for each transition.
Remove `--head-on-first` in the candidate only. Retain the GPU 1
lock through projection and token selection and release in the
existing cleanup path. Check two lock intervals per transition
instead of three on the candidate. Keep both controls at three.
Host driver SHA-256 after instrumentation
`f4cbd2a484ecce4ddeee876ab5328df5e8fd640c99d62c983572d9e6e76b079f`.
Same CUDA and host libraries in all arms, hash prefixes
ffbb6c1d366c and 16b954d935bd respectively. No explicit peer mapping.

The first candidate run completed inference and then the original
comparison rejected the different head placement. Use the archived
stagehead1/verify.py to assert the two different placement settings
before comparing all predictions and digests against protectedcorpus1.
The only additional comparison difference from layerstage1 is the
intentional head location. Run from stagehead1 with
`OUT="$PWD/last" PYTHONPATH=test python3 -B verify.py`. The return
control in stagehead2/run.sh checks that candidate again before
launching. No change to the maintained comparator.

All 18 lane histories matched their independent serial controls on
128 output tokens, both logit digests and per-GPU prompt TC counts.
No observed swap. The table excludes the first pair of each fresh
process from rates, waits and latency. Each timed arm processes two
pairs, 32,768 prompt tokens, 508 independent decode transitions and
512 emitted tokens. Gaps are per request. Wait is time blocked on
the stage-one lock across both lanes and can overlap useful work.

| Arm | Prefill tok/s | Aggregate decode tok/s | Output incl. prefill tok/s | Lock wait s | Decode upload MiB/transition | ITL p50/p95/p99 ms |
|---|---:|---:|---:|---:|---:|---|
| stagehead1/first | 1037 | 21.12 | 9.20 | 1.815 | 884.53 | 88/155/208 |
| stagehead1/last | 1136 | 21.20 | 9.70 | 4.420 | 877.79 | 86/160/209 |
| stagehead2/after | 1055 | 21.69 | 9.40 | 1.871 | 885.85 | 85/152/209 |

The candidate shifted 11.96 GiB of expert uploads away from
GPU 0 relative to the first arm, but added 8.62 GiB to GPU 1.
Time holding the stage-one lock rose from 19.13 to 22.20 s
(19.11 s on return). The candidate's two decode durations were
13.406 and 10.552 s versus 13.408 / 10.640 and 13.530 / 9.887 s.
Moving the head did not beat both decode controls. Peak sampled
VRAM reached 90,690 / 91,270 MiB across the trials. The candidate
also had only 2,258 process major page faults versus 12,154 and
7,410, with concurrent checkpoint download activity. The faster
prefill cannot be attributed to placement. Two timed pairs provide
insufficient evidence for a tail-latency claim. Keep the original
GPU 0 head in this fixture and leave the scheduler in scratch.

### Releasing GPU 0 after the logit copy · 16 December 2026

Can one lane use GPU 0 while the other finishes its CPU score
processing? Keep the head on GPU 0 and the same paired workload,
serial oracle and timing boundaries as the placement test. This is
a separate FP16 Tensor Core scheduling experiment. The NVFP4x4
profile and the library remain unchanged.

On core-1, `stagetail1/run.sh` under the same campaign root rebuilds
the scratch driver from stagehead1 and runs control / early / control
with the same two library hashes. Driver SHA-256
`b2b12826a7d02ec0ee1683cff110600f5f7da02c35e78d18617d9a77db281f1f`.
Each arm uses `bash tools/benchmark_small_campaign.sh extended`
with `NO_PEER_ACCESS=1`. Measure from the return of the head callback
through token selection, including lock bookkeeping. The CUDA head
synchronizes the stream after copying logits to lane-private storage.
The candidate releases the lock at that boundary. The control holds
it until token selection finishes. Verify the 0/1/0 ownership order
and the location of each release, and intersect each measured CPU
interval with **the other lane's** GPU 0 lock intervals. Lock ownership
measures scheduling opportunity, not device utilization.

| Arm | Aggregate decode tok/s | CPU interval total s | Other lane overlap s | Upload MiB/transition | ITL p50/p95/p99 ms |
|---|---:|---:|---:|---:|---|
| first | 21.85 | 1.327 | 0 | 884.70 | 84.9/154.1/207.0 |
| early | 21.65 | 1.328 | 0 | 885.62 | 84.9/153.5/207.7 |
| after | 21.79 | 1.328 | 0 | 885.35 | 85.0/150.6/213.7 |

All 18 histories matched the independent predictions, logit digests
and dispatch counts. Peak sampled VRAM was 90,690 / 91,256 MiB.
The candidate reduced total GPU 0 lock time to 22.05 s from 23.17
and 23.23 s. Neither warm pair used the freed intervals. The lane
that just released GPU 0 still needs its own next token, and the
other lane never acquired GPU 0 during that interval. Keep the
existing lock scope. This observation is specific to these two
independent histories at a time. Process major faults varied from
24,495 to 40,652 during concurrent checkpoint downloads. The small
throughput differences alone cannot establish a regression.

### Four-component NVFP4x4 admission and decode scheduling

On 16 December, repeat the earlier alternating-layer and stage
handoff experiments on core-1 with the same Small numerical profile
throughout. The [sequential admission control](inkling2-small-competitive-assessment.md#independent-8k-histories)
used a single GPU owner to complete the first prompt and emit one
prediction, then processed the entire second prompt. Both subsequent
predictions waited for that prefill. The first long gap therefore
belongs in the observed token interval distribution.

All arms share the 02f48d5 driver base, nativeLtpair/nv.so
(e6cab98dece7), dense512pair/layerhost.so (3fbad19eb6ed), original
checkpoint, unmapped peer handoff, 8K expert window, 8 GiB reserve,
61,432 MiB pin cap and the same six corpus inputs. No prefix reuse.
The serial oracle is nativeLtpair/serial/pair8192/generation.json.
The warm-up includes an 8,191-token tail. Exclude only the first pair
from timing. Two warm pairs each emit 2 × 128 tokens. Count 508
post-prompt transitions for aggregate decode and all 512 emissions
for output per wall second. TTFT and time to token two start at
simultaneous arrival. No HTTP, cancellation or speculative decode.

The scratch scripts reside under the same campaign root as the
original layer experiments. Each run.sh takes the deployment lock
and verifies the corpus. The command after native07/env.sh and
the host and CUDA overrides is

```bash
MAYA_TC=native-nvfp4x4-f32-v1 NO_PEER_ACCESS=1 TC_OUTPUTS=128 \
  DECODE_LOCAL_LRU=1 LENGTH=8192 REPEAT=3 SUITE=dev TC_TURNOVER=corpus \
  TC_PAIR=protected OUT="$PWD/protected" bash tools/benchmark_small_campaign.sh extended
```

#### Keeping the striped decode path

mxcountPair8 runs the unmodified driver. nativeLayerPair8b uses
pairlayers2/layer-order.patch (SHA-256 9376e9929601). The first
application failed before GPU use due to changed surrounding lines.
The successful script checks the exact removed block before replacing
it. This alternates two suspended prompt stacks at 48 layer boundaries.
Each layer has one active owner. Both histories reuse resident slots.
nativeAheadPair8 also uses the scale and prefetch patch from
pairahead1/run.sh (0ecdaa8cbcdc) with PREFETCH_NEXT_MX=1. The second
lane can fetch the next layer during attention. Both layers remain
protected, and only RAM-backed views with known scales qualify.
The original prompt stack and these two experimental drivers have
SHA-256 prefixes f93711b1f81d, ad6d06baa810 and 88eac48fdb4e.

```bash
ref=nativeLtpair/serial/pair8192/generation.json
panel=protected/pair8192/interleaved.json
python3 -B test/inkling2_small_tc_pair.py "$ref" "nativeAheadPair8/$panel" \
    --prefetch-control "nativeLayerPair8b/$panel" --sequential-control "mxcountPair8/$panel"
```

| Admission | Prompt GiB | Prefill tok/s | Decode tok/s | Output/s | ITL p50 / p95 / p99 / max ms |
|---|---:|---:|---:|---:|---|
| Sequential | 726.11 | 1,045 | 16.09 | 8.12 | 120 / 183 / 249 / 8,073 |
| Alternating | 390.76 | 1,295 | 15.90 | 8.94 | 122 / 192 / 262 / 459 |
| Alternating + next layer | 399.92 | 1,423 | 15.91 | 9.32 | 121 / 190 / 266 / 454 |

| Pair | Sequential TTFT s | Next-layer TTFT s | Token two before → after s | Both finished before → after s |
|---|---|---|---:|---:|
| C/docs | 8.92 / 16.66 | 12.34 / 12.43 | 17.00 → 12.79 | 34.45 → 30.53 |
| Python/CUDA | 7.88 / 14.86 | 10.50 / 10.59 | 15.19 → 10.89 | 28.63 → 24.40 |

Under both alternating schedules, later initial service on lane zero
buys earlier completion for both requests. Next-layer prefetch
increased prompt traffic 2.3% over plain alternation yet improved
prefill 9.9%. Against sequential prompts it increased output/s by
14.8%. Its p95 and p99 intervals grew slightly while its maximum
fell sharply. Do not select an interactive policy from maxima alone.

#### Changing the decode schedule independently

The four scalar trials use TC_PAIR=scalar instead of protected.
They reuse layerstage1/experiment.patch (309c95e2551d). Each script
checks the patch digest and exact source matches before execution.
The original prompt handoff and 24/24 decode boundaries are unchanged.
Sequential controls use driver 2fb87498514b. Alternating controls
use e489acec366e and PREFETCH_NEXT_MX=1. For each driver switch
IFN_STAGE_OVERLAP from unset to 1. GPU 0 can begin the other
history once GPU 1 owns the completed handoff. Both steps run
their own scalar arithmetic. No joint product or joint sampling.
The combined configuration ran first, followed by alternating
prefill alone, sequential scalar and sequential with overlap.

```bash
python3 -B test/inkling2_small_tc_pair.py "$ref" "nativeStagePair8b/$panel" \
    --stage-controls "nativeSeqScalar8/$panel" "nativeSeqStage8/$panel" \
    "nativeScalarPair8/$panel"
```

| Admission | Overlap | Prompt GiB | Prefill tok/s | Decode tok/s | Output/s | ITL p50 / p95 / p99 / max ms |
|---|---|---:|---:|---:|---:|---|
| Sequential | No | 961.49 | 785 | 14.14 | 6.58 | 134 / 213 / 346 / 10,297 |
| Sequential | Yes | 961.61 | 785 | 21.69 | 7.84 | 86 / 149 / 206 / 10,324 |
| Alternating + next layer | No | 533.54 | 1,231 | 14.15 | 8.19 | 133 / 219 / 289 / 387 |
| Alternating + next layer | Yes | 532.99 | 1,231 | 21.41 | 10.17 | 87 / 155 / 201 / 343 |

Stage overlap raised decode by 53.4% and 51.4% at essentially
unchanged upload volume within each schedule (924 and 918 MiB
per transition). It left the admission stall intact on sequential
prompts. The combined experiment improved end-to-end output/s
by 25.3% over the original protected striped control. Compared
with striped decode using the same alternating prefill policy it
spent more on prefill (533 vs 400 GiB) but both pairs completed
earlier (27.35 vs 30.53 s and 22.99 vs 24.40 s).

For the combined schedule, C/docs received first tokens at
13.50 / 13.59 s and Python/CUDA at 12.93 / 13.02 s. Relative to
the initial striped control, lane zero thus waited about 4.58 and
5.05 seconds longer respectively. Lane one improved by 3.06 and
1.84 seconds, so mean TTFT increased for both pairs. Both pairs received all second
tokens before 14 s.

All seven arms matched the six serial histories on 768 output IDs,
prefill and final logit hashes and per-GPU Tensor Core counts.
The paired validators checked per-phase expert accounting,
timestamps and boundary swap. No measured warm process storage
reads. Sampled GPU peaks across all arms reached 90,870 / 91,266
MiB. The maximum is over two warm pairs per arm. These observations
cannot establish latency percentiles across production requests.

Keep the scheduler changes in scratch for review. The result supports
a throughput option for requests already queued together. Retain
the existing singleton path. Implementing the option would need
explicit native layer cursors and ownership at stage handoff, plus
qualification for cancellation, error unwinding and new arrivals.
The suspended Python stacks do not provide those guarantees.

## NVFP4x4 overlap on independent Hungarian, math, legal and extraction prompts

16 December 2026 on core-1. Does the earlier repository workload's
overlap gain depend on frequent expert misses? Keep the original
checkpoint, native four-component prefill and FP32 decode arithmetic.
The scheduling changes are confined to disposable qualification
drivers. Mini, the public API and serving policy are unchanged.

Each arm starts a fresh process. Warm up on C and English
(8,192 / 8,191 tokens). Then run Hungarian/math and legal/extraction,
all 8,192 tokens, no prefix reuse. Each history has 128 generated
tokens. Rates pool 32,768 measured input tokens, 508 committed decode
transitions and 512 outputs. Arrival time is common to both lanes.
First-token time includes waiting for the other lane. All timings
are internal to the qualification driver.

### Reproduce

Source 014ed53 with checker fd03433. Under the same core-1 raw
root, `tcMixRef1/results/pair8192/generation.json` is the new
independent reference. The per-arm run.sh records the exact
transformation and input hashes. Use fresh directories, the
native07/env.sh reservation and guard, nativeLtpair/nv.so
(e6cab98dece7) and dense512pair/layerhost.so (3fbad19eb6ed).
For scalar arms apply the checked layerstage1/experiment.patch
(309c95e2551d) with the hunk selection in nativeSeqStage8/run.sh
for sequential prompts and nativeStagePair8b/run.sh for alternating
prompts. The next-layer flag requires that scratch transformation.
Use the following settings after sourcing the environment.

```bash
export CUDA=$RAW/nativeLtpair/nv.so HOST=$RAW/dense512pair/layerhost.so
export MAYA_TC=native-nvfp4x4-f32-v1 NO_PEER_ACCESS=1 EXPERT_PINNED_MIB=61432
export OPENBLAS_NUM_THREADS=6 OMP_NUM_THREADS=6 TC_OUTPUTS=128 DECODE_LOCAL_LRU=1
export LENGTH=8192 REPEAT=3 SUITE=dev TC_TURNOVER=1
unset IFN_STAGE_OVERLAP PREFETCH_NEXT_MX
# Use TC_PAIR=serial or protected on the unmodified driver.
# Scalar scratch only, add PREFETCH_NEXT_MX=1 for alternating
# admission and IFN_STAGE_OVERLAP=1 for concurrent decode.
TC_PAIR=scalar OUT="$PWD/results" bash tools/benchmark_small_campaign.sh extended
```

The two overlap drivers record the existing per-lane lock intervals
relative to pair arrival, after stopping the decode timer. For each
transition the checker requires three exclusive intervals in order
(GPU 0 layers, GPU 1 layers, GPU 0 head), between the previous and
next emissions. It checks same-stage exclusion across both requests
and intersects the two interval lists. A capture must cover both
overlap arms including warm-up. Old uninstrumented panels retain
their existing checks. A separate cache trial cannot be used to
attribute a scheduling gain.

```bash
panel=results/pair8192/interleaved.json
python3 -B test/inkling2_small_tc_pair.py \
  "$RAW/tcMixRef1/results/pair8192/generation.json" \
  "$RAW/tcMixAltOverlap1/$panel" --stage-controls \
  "$RAW/tcMixSeqSerial1/$panel" "$RAW/tcMixSeqOverlap1/$panel" \
  "$RAW/tcMixAltSerial1/$panel"
```

### Timing and stage occupancy

Raw comparison output is tcMixRef1/stage_report.json. All four
schedules matched the six serial histories on output IDs, prompt and
committed logit digests and per-GPU Tensor Core counts. Both overlap
schedules also passed all 2,286 stage interval checks each, including
the startup pair. No measured process storage reads or boundary
swaps. Across the four arms the peak GPU samples reached 90,870 /
91,268 MiB and RSS reached 367,989,056 KiB.

| Admission | Overlap | Prompt GiB | Prefill tok/s | Decode tok/s | Decode MiB/transition | Output/s | ITL p50/p95/p99/max ms |
|---|---|---:|---:|---:|---:|---:|---|
| Sequential | No | 789.28 | 945 | 19.64 | 514.78 | 8.44 | 94/169/209/8309 |
| Sequential | Yes | 789.38 | 946 | 31.26 | 514.91 | 10.04 | 58/113/140/8308 |
| Alternating + next layer | No | 474.93 | 1310 | 19.70 | 499.12 | 10.08 | 93/170/197/301 |
| Alternating + next layer | Yes | 474.98 | 1390 | 31.00 | 500.57 | 12.81 | 59/115/151/305 |

Holding prefill policy fixed, overlap improved aggregate decode
by 59.2% and 57.4%. With both requests active that's about 15.6 and
15.5 tokens/s per request. The combined configuration finished both
pairs in 39.97 s versus 60.68 s for sequential scalar execution.
Prefill finishes before overlap starts in each pair. The difference
between 1,310 and 1,390 prefill tokens/s includes a slower second
measured prompt pair in the non-overlap arm. Do not attribute this
difference directly to decode overlap.

| Schedule | Measured decode s | Both stages held s | Neither held s | Head reacquisition s |
|---|---:|---:|---:|---:|
| Sequential + overlap | 16.25 | 15.19 | 0.008 | 0.91 |
| Alternating + overlap | 16.39 | 15.31 | 0.008 | 0.90 |

These are exclusive host reservations for each layer stage. Joint
ownership (93.5% and 93.4%) includes host scheduling and waits.
Head reacquisition measures elapsed time between releasing GPU 1
and obtaining GPU 0 for the head. It overlaps the other request's
work. Do not add it to the wall interval or infer device utilization
from lock ownership.

| Pair | Sequential scalar TTFT s | Combined TTFT s | Combined token two s | Completion before → after s |
|---|---:|---:|---:|---:|
| Hungarian/math | 9.91 / 17.76 | 11.72 / 11.86 | 12.03 / 12.08 | 30.94 → 20.33 |
| Legal/extraction | 8.86 / 17.06 | 11.62 / 11.73 | 11.83 / 11.91 | 29.74 → 19.64 |

Alternating the prompt layers under the same overlap policy moves
the first request's first token later by 1.83 and 2.77 s. The second
request starts receiving output 5.86 and 5.32 s sooner. The first
request no longer waits for a complete second prefill between its
first two tokens. These are simultaneous arrivals only.

### Comparison with protected striped B=2

The existing `TC_PAIR=protected` driver in tcMixProtected1 combines
the two requests' expert work, uses a protected LRU and finishes one
prompt before starting the other. It matched the same serial oracle
and recorded zero measured storage reads. It reached 1,233 prefill,
25.02 aggregate decode and 10.89 end-to-end output tokens/s. The
combined scalar-stage experiment reached 31.00 (+23.9%) and 12.81
(+17.6%) respectively, despite uploading 501 versus 369 MiB per
transition. Its p99 interval increased from 139 to 151 ms while its
maximum dropped from 6,868 to 305 ms. Its first lane paid 4.35 s
and 5.16 s more to start. Mean TTFT over both lanes increased by
1.07 and 2.13 s. This comparison changes placement, cache policy
and execution order together. Only the four-way test above isolates
the decode overlap effect.

### Prompt frequency during overlapped NVFP4x4 continuations

Hold the combined scheduler fixed and repeat the earlier
[local frequency trial](#prompt-frequency-with-overlapping-gpu-stages)
using the four-component profile. The previous FP16 test was sensitive
to storage activity. Here the mixed panel uses LRU first and repository
excerpts use frequency first. The simple policy sums both prompt
histograms, assigns each GPU only its 24 layers and calls the existing
`DeviceExperts.prompt_frequency` context manager during decode.
Each local expert starts with four times the integer square root of
its prompt count divided by four (rounded down before multiplying,
capped at 28). A decode hit contributes four points. Timing includes
initializing scores and restoring LRU at the end of the pair.

Reproduction uses the combined schedule above. Apply frequency.patch
from either candidate to the disposable stage driver with spans
enabled. The driver SHA-256 prefixes after transformation are
f152fb47b8f1 for LRU and 3da5d7898cf7 for frequency. Use
`TC_TURNOVER=1` for tcMixAltOverlap1 and tcMixAltFreq1.
Use `TC_TURNOVER=corpus` and the checked cktim1 excerpts for
tcCodeAltFreq1 and tcCodeAltLru1. Each raw directory records the
exact transformations in run.sh. Compare to tcMixRef1 or nativeLtpair
respectively. The extra `cache_trial=stage-local-sqrt7` tag is
required on every frequency run. Keep these out of the four-way
schedule comparison.

| Pair panel | Policy | Prefill tok/s | Decode tok/s | Output/s | Prompt GiB | Decode MiB/transition | ITL p50/p95/p99/max ms |
|---|---|---:|---:|---:|---:|---:|---|
| Mixed | LRU | 1390 | 31.00 | 12.81 | 474.98 | 500.57 | 59/115/151/305 |
| Mixed | Frequency | 1380 | 34.59 | 13.32 | 477.22 | 394.89 | 51/105/141/304 |
| Repository | LRU | 1244 | 21.57 | 10.26 | 533.02 | 918.36 | 87/154/201/343 |
| Repository | Frequency | 1240 | 23.76 | 10.71 | 536.48 | 787.32 | 78/131/200/346 |

Run `bash verify_cache.sh` in tcMixRef1 to write tcMix-cache-results.json
and tcCode-cache-results.json. The script aligns the serial prefetch
label after checking it, then verifies each run against its own
panel's serial reference. All four arms passed the output, logit
digest and stage checks, including warm-up (3,072 output IDs).
Measured process storage reads were zero. Peak samples across these
arms reached 90,870 / 91,270 MiB GPU and 379,880,396 KiB RSS.

On mixed prompts the frequency policy reduced decode uploads by
21.1% and raised aggregate decode by 11.6%. Repository prompts
showed 14.3% fewer bytes and 10.2% higher decode throughput.
Both paid slightly more for the next prompt. Including prompt time
the gains narrowed to 4.0% and 4.4% respectively. The repository
worst interval rose by 3 ms despite the improved median.

Keep LRU as the default. These are two measured pairs per panel
in one process per arm. The result warrants testing stage-local
retention under longer workload transitions before changing cache
policy. The overlap experiment also requires a decision on the
first lane's extra wait and safe stage handoff before native integration.

### Seven-pair transition test

16 December 2026 on core-1, harness 7e02406. Test whether retention
still helps after consecutive topic changes with a completely different
request in the other lane. Keep one process per configuration, the
same layer schedule and the same two-stage ownership checks. At the
earlier 10–12% decode improvement, even eliminating an additional 10%
of decode time would save only about 4–5% of total time. Measure wall
time as well as decode.

Use the earlier combined settings, with the following overrides
for all three runs. Start with `TC_PAIR=serial` on unmodified
test/inkling2_small_text.py. Then use `TC_PAIR=scalar` on the two
scratch drivers in the preceding section, LRU followed by frequency.
Use the same held and corpus directories as before.

```bash
export TC_TURNOVER=transitions LENGTH=8192 REPEAT=7 TC_OUTPUTS=128 SUITE=dev
# Per arm, after choosing the driver, TC_PAIR, and a fresh OUT
bash tools/benchmark_small_campaign.sh extended

panel=results/pair8192/interleaved.json
python3 -B test/inkling2_small_tc_pair.py \
  "$RAW/tcTransRef1/results/pair8192/generation.json" \
  "$RAW/tcTransFreq1/$panel" --retention-control "$RAW/tcTransLRU1/$panel"
```

Exclude the C/English startup pair. Each timed request prefills
8,192 tokens and emits 128. Pairs 5 and 6 use tokens 8,192–16,383
(zero based) of the first four sources in reversed lanes.
No prefix reuse. Total measured work per arm is 98,304 prompt
tokens, 1,524 decode transitions and 1,536 outputs. The serial
check in tcTransRef1/serial_check.sh verifies each slice and
matches all ten distinct histories shared with the earlier panels
on input IDs, generated IDs, logit digests and dispatch counts.
The serial process reached 859 prefill and 17.92 decode tokens/s.
It recorded 876,400,640 process storage read bytes in warm prefill
and 77,824 in decode. Use this arm for numerical comparison only.

Raw comparison in tcTransRef1/transitions.json. Both policies
matched all 1,792 serial output IDs, prompt and committed logit
digests and per-GPU dispatch counts, including startup. Each arm
passed 5,334 exclusive stage interval checks. No warm process
storage reads or boundary swaps. Each cell below shows LRU → frequency.

| Requests in arrival order | Decode tok/s | Upload MiB/transition | Pair wall s |
|---|---:|---:|---:|
| Hungarian + C | 18.43 → 23.28 | 1177 → 834 | 26.96 → 24.12 |
| Documentation + math | 21.67 → 22.63 | 881 → 800 | 26.18 → 24.33 |
| Legal + CUDA | 23.05 → 25.22 | 832 → 720 | 24.18 → 23.12 |
| Python + extraction | 19.62 → 23.43 | 1046 → 800 | 27.32 → 23.84 |
| C + Hungarian | 18.81 → 22.68 | 1124 → 860 | 26.54 → 24.21 |
| Math + documentation | 21.38 → 23.63 | 917 → 774 | 26.45 → 23.75 |

| Pooled metric | LRU | Frequency |
|---|---:|---:|
| Prefill tok/s | 1187 | 1254 |
| Aggregate decode tok/s | 20.36 | 23.45 |
| Output/s including prompts | 9.74 | 10.71 |
| Wall s | 157.64 | 143.37 |
| Prompt uploads GiB | 1621.39 | 1628.11 |
| Decode uploads MiB/transition | 996.27 | 797.86 |
| ITL p50/p95/p99/max ms | 91/161/213/467 | 77/142/211/543 |
| Peak GPU 0/1 MiB sampled | 90696/91270 | 90694/91258 |
| Peak RSS KiB | 386231324 | 386230816 |

Decode improved on all six pairs (+15.1% pooled) with 19.9% fewer
expert bytes per transition. The largest gap in each arm was the
first lane waiting for token two on the final pair. It grew by 76 ms.
Total throughput rose 9.9%, partly because the LRU arm took longer
to prefill even-numbered pairs despite slightly fewer prompt uploads.
The decode policy starts after prefill and can affect later residency.
One process per arm leaves the cause of the prefill variation unresolved.

Per-device counters from tcTransRef1/balance.sh show GPU 0/1 decode
hit rates of 86.99/86.04% rising to 89.21/89.03%. Frequency uploaded
526.68/660.76 GiB. Even assuming 53.55 GiB/s per link, the larger
transfer takes at least 12.34 s of the 65.00 s decode interval.
GPU 0 stage ownership occupied 99.5% and GPU 1 occupied 84.4%
of that interval. Waiting inside those reservations counts toward
ownership. The timings alone cannot distinguish transfers from
compute or host delays. Before changing the 24/24 split, profile
the first transition and isolate GPU 0 head reacquisition. Retain
frequency as a throughput candidate pending reverse-order repeats
and tail checks. Keep default LRU and the native scheduler unchanged.

The recorded stage spans already localize the worst gap on pair 6.
Subtract the first lane's first emission from wall minus decode time
for the initial wait. Subtract that decode start from the first
ownership interval's start for the pre-acquisition delay.

| First lane, first transition in ms | LRU | Frequency |
|---|---:|---:|
| Remaining prefill and handoff | 183.3 | 181.3 |
| Decode start to first stage acquisition | 2.7 | 82.2 |
| GPU 0 layer reservation | 104.1 | 99.8 |
| GPU 1 layer reservation | 106.4 | 121.8 |
| Head reacquisition | 67.0 | 54.3 |
| Head reservation | 3.7 | 3.7 |

The extra delay occurs before first acquisition. Head reacquisition
actually improved on this transition. The other five frequency
pairs spent 8.3–11.1 ms before first acquisition. Instrument score
construction, worker startup and host scheduling separately before
attributing the outlier to any one of them.

### Reverse order and the first decode pause

16 December 2026 on core-1. Repeat the seven-pair test in reverse
policy order. Keep input order and assignment fixed. The same
`--retention-control` command now takes tcStartFreq1 as the trial
and tcStartLRU1 as the control. Raw report tcTransRef1/reverse.json.
The two drivers add identical startup probes. Their transformed
SHA-256 prefixes are 0ebc6788b331 and b82ee74aab5b respectively.

| Policy | Prefill tok/s | Decode tok/s | Output/s | Decode MiB/transition | ITL p50/p95/p99/max ms |
|---|---:|---:|---:|---:|---|
| Frequency | 1231 | 23.49 | 10.61 | 797.26 | 77/141/212/548 |
| LRU | 1213 | 20.35 | 9.85 | 996.67 | 91/161/214/462 |

Both matched the independent reference with zero measured storage
reads after startup. Frequency improved decode on all six pairs
in both process orders. Pooled decode improved by 15.4% this time,
and output including prompts improved by 7.7%. These repeats use
the same prompts. They test order effects, not generalization.

The probes sample monotonic wall and calling thread CPU time at
decode start, after ownership ordering, after scoring, before and
after thread pool creation and at worker entry. A Python GC callback
records collections from decode start to first acquisition. Its
intervals are already included in the observed setup times. The
first worker entered within 0.22 ms of pool construction on all
measured frequency pairs. In the last pair scoring took 81.61 ms.
A generation-two collection occupied 70.81 ms of that, including
70.80 ms of calling thread CPU time. The first stage started 84.53 ms
after decode began versus at most 2.83 ms with LRU. This reproduces
the earlier outlier and identifies a large pause in the Python
qualification driver. It does not measure native C scheduler latency.

#### Reuse expert identities, keep scores private

The frequency initializer constructed up to 18,432 fresh tuple keys
per pair. Cache one immutable row of 384 identities per layer on
first use. Each request pair still owns a fresh score dictionary
and eviction queues. The rows retain approximately 1.29 MiB on
CPython 3.12.3, counting row and key tuples and expert integers
above 256, excluding the bounded cache metadata. No changes to GC
settings, CUDA execution, numerical profiles or default LRU.

Repeat the frequency trial with reused keys (tcStartKeys1) and then
return to the original constructor (tcStartReturn1). Both add the
same generation-two callback across the entire pair to catch moved
pauses. Transformed driver hashes start e9f366af61d0 and ee2c05a057da.
The raw candidate uses the literal 48 for the bound, the maintained
driver uses the equivalent reference constant LAYERS. Reuse
tcStartLRU1 as the retention control in both comparisons above.
Reports under tcTransRef1 are keytrace.json and returntrace.json.
Run `bash startup_check.sh` there to check intervals and locate
collections relative to token emission.

| Frequency arm | Setup median/max ms | Collections in warm setup | Decode tok/s | ITL p95/p99/max ms |
|---|---:|---:|---:|---:|
| Original | 10.18/84.53 | 142 | 23.49 | 141/212/548 |
| Reused keys | 8.53/8.56 | 0 | 23.46 | 144/212/462 |
| Return | 11.00/85.07 | 142 | 23.44 | 143/211/541 |

Setup runs from decode start through the first stage acquisition.
The return control spent 71.07 ms in a full collection during scoring
on the final pair. Reuse moved a 71.39 ms collection to 4.60 s into
decode, inside gaps of 151 and 143 ms on the two lanes. Excluding
each lane's first gap, p99/max were 184/257 ms with reuse versus
181/257 ms on return. No claim of eliminating GC or improving steady
throughput. The candidate reached 10.49 output/s including prefill
versus 10.61 and 10.70 on the controls. Warm prefill ranged from
1,207 to 1,253 tok/s. This order and sample size cannot resolve
small rate differences.

All four instrumented processes matched the serial reference on
7,168 output IDs including startup, logit digests and routing counts.
No warm process storage reads or boundary swaps. Sampled peaks
across the four runs were 90,696 / 91,270 MiB GPU and 386,234,584
KiB RSS. Retain key reuse to bound setup allocations in the Small
qualification driver. The measured outcome applies to this workload
and interpreter. Keep the two-stage scheduler experimental.
