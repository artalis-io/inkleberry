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
