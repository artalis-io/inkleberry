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
