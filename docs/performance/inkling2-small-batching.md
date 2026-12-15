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
