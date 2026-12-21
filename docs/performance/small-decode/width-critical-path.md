# Small decode wall time by verification width

18 December 2026 · core-1 · two RTX PRO 6000 Blackwell Max-Q · ad32087
plus the held-input profiler selector. The [cost experiment](PLAN.md#18-december--price-width-by-expected-committed-tokens-per-millisecond)
leaves 15/16 as the control. Widths here are consecutive positions
in a **single** request. Plain is the ordinary scalar path. Auto
includes scalar fallback and both widths of draft verification.
A rejected quartet is charged to width four even when one token survives.

## Method and scope

Reproduce under the [raw campaign root](../inkling2-small-results.md#reproduction).
dec18WidthCritical/run.sh and dec18CriticalHeld/run.sh use the same
8f1d2281cc34 host, a1a96541e042 CUDA build and checkpoint as the width
controls. PROFILE_WARM=1 with profile-extended captures CUDA and NVTX
in Nsight Systems only during the second request's decode after one
complete warm-up. No prefix reuse. Long is 21,800 English template
tokens, Code is 8,192 documentation tokens from the repository rotation
and Holdout is 8,192 templated agent tokens. Each input generated 512
tokens, including the first token from prefill. The experiment keeps
the 15/16 decision independent of profiling latency. For example from
the campaign root run

```sh
PYTHONPATH="$REPO/test:$REPO/tools" python3 -B "$REPO/tools/analyze_small_width_trace.py" \
  dec18WidthCritical/Long-auto/long21800.sqlite \
  dec18GainSolo/long/dots/long21800/generation.json
```

Substitute Code and code with long8192 for the repository case.
For Holdout use dec18CriticalHeld/Holdout-auto/long8192.sqlite and
dec18WidthHoldout/scalar/long8192/generation.json. Replace auto with
plain for scalar. The JSON files in dec18CritAnalysis hold per-width
totals. The analyzer checks pinned checkpoint identity, prompts,
tokens, prefill and continuation logit hashes, selection counts,
swap counters, causal proposals, the scalar fallback boundaries,
48 expert callbacks per step, both peer legs by byte count and staged
expert transfer histograms against the driver.

The profiler changes wall time. Compare against the same request
(index 1) from dec18Cost{Code,Holdout,Long}/after for auto and the
scalar files above for plain. All headline throughput uses ordinary
untraced runs. One diagnostic request per panel and path cannot
establish tail percentiles or a universal speedup.

## Wall-clock partition

Mean ms per invocation. Take the union across devices and give
precedence in this order to kernels, expert uploads, peer legs,
other copies, then idle. Both busy is an overlapping diagnostic column.
Idle means no recorded kernel or copy on either device. Each step
includes draft, validation and commit where applicable. Accounting
outside steps appears separately below.

| Panel | Width | Calls | Useful | Wall | Kernel | Expert DMA | Peer | Other copy | Idle | Both busy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Code-auto | 1 | 299 | 299 | 35.96 | 15.17 | 8.75 | 0.30 | 0.32 | 11.42 | 5.17 |
| Code-auto | 2 | 99 | 148 | 62.29 | 20.53 | 22.67 | 0.47 | 0.52 | 18.10 | 12.51 |
| Code-auto | 4 | 19 | 64 | 120.11 | 30.07 | 58.79 | 0.79 | 0.93 | 29.52 | 37.75 |
| Code-plain | 1 | 511 | 511 | 38.84 | 15.25 | 10.83 | 0.30 | 0.32 | 12.13 | 5.65 |
| Holdout-auto | 1 | 80 | 80 | 26.75 | 14.85 | 2.48 | 0.29 | 0.30 | 8.83 | 4.36 |
| Holdout-auto | 2 | 23 | 46 | 43.83 | 20.10 | 8.70 | 0.49 | 0.51 | 14.03 | 8.48 |
| Holdout-auto | 4 | 100 | 385 | 58.84 | 29.06 | 11.17 | 0.82 | 0.89 | 16.91 | 15.44 |
| Holdout-plain | 1 | 511 | 511 | 27.37 | 14.88 | 3.00 | 0.29 | 0.30 | 8.89 | 4.37 |
| Long-auto | 1 | 52 | 52 | 31.14 | 16.96 | 3.93 | 0.29 | 0.30 | 9.65 | 4.45 |
| Long-auto | 2 | 21 | 42 | 44.64 | 22.75 | 7.06 | 0.49 | 0.52 | 13.82 | 8.24 |
| Long-auto | 4 | 114 | 417 | 69.64 | 36.54 | 13.59 | 0.80 | 0.89 | 17.82 | 16.21 |
| Long-plain | 1 | 511 | 511 | 30.01 | 16.92 | 3.33 | 0.29 | 0.30 | 9.17 | 4.36 |

## Dependencies and host waits

Per call, expert and logical peer MiB, launch and owner sync counts,
then ms. Count a staged GPU transfer once by payload. Sync wall
includes time while work is running on either card. The last six
columns partition only the idle column above. First charge idle
while waiting on an already returned submission (queued), then a
submission API in progress (issuing). For the rest classify owner
activity as synchronization, memory management, other CUDA API or
outside CUDA. Outside can include worker waits, Python, C, hash
validation and trace overhead. The trace alone cannot assign it all
to scheduling. Queue time includes dependencies and runtime delay.

| Panel | Width | Expert | Peer | Launches | Syncs | Sync wall | Sync idle | Memory idle | Other API idle | Outside | Issuing | Queued |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Code-auto | 1 | 422.9 | 4.26 | 1335 | 711 | 2.91 | 0.23 | 0.63 | 0.36 | 6.03 | 1.56 | 2.60 |
| Code-auto | 2 | 1145.6 | 8.48 | 1562 | 1329 | 3.98 | 0.29 | 1.13 | 0.59 | 10.39 | 2.51 | 3.19 |
| Code-auto | 4 | 3234.5 | 16.82 | 1774 | 2614 | 6.89 | 0.42 | 1.88 | 0.76 | 18.71 | 3.49 | 4.26 |
| Code-plain | 1 | 531.1 | 4.25 | 1340 | 808 | 3.04 | 0.25 | 0.81 | 0.36 | 6.38 | 1.66 | 2.67 |
| Holdout-auto | 1 | 114.3 | 4.33 | 1318 | 381 | 2.57 | 0.17 | 0.23 | 0.36 | 4.55 | 1.22 | 2.30 |
| Holdout-auto | 2 | 425.3 | 8.55 | 1463 | 687 | 3.64 | 0.19 | 0.77 | 0.58 | 7.96 | 1.92 | 2.61 |
| Holdout-auto | 4 | 599.0 | 17.56 | 1600 | 877 | 6.31 | 0.20 | 0.32 | 0.76 | 10.97 | 1.99 | 2.67 |
| Holdout-plain | 1 | 141.0 | 4.37 | 1319 | 409 | 2.74 | 0.17 | 0.25 | 0.37 | 4.51 | 1.26 | 2.33 |
| Long-auto | 1 | 186.0 | 4.25 | 1323 | 462 | 2.64 | 0.19 | 0.34 | 0.36 | 5.09 | 1.29 | 2.39 |
| Long-auto | 2 | 343.8 | 8.46 | 1462 | 604 | 3.65 | 0.18 | 0.79 | 0.59 | 7.85 | 1.85 | 2.56 |
| Long-auto | 4 | 735.0 | 17.12 | 1600 | 997 | 6.06 | 0.22 | 0.65 | 0.76 | 11.29 | 2.09 | 2.81 |
| Long-plain | 1 | 156.0 | 4.27 | 1320 | 426 | 2.66 | 0.18 | 0.40 | 0.36 | 4.63 | 1.26 | 2.35 |

[Stripe dispatch and join](../../../experimental/small/cuda/inkling2_small_cuda_ep.cuh)
publish routes on the owner, copy inputs to the peer, run separate
expert waves, synchronize the peer before returning remote results,
and restore slot order on the owner before reduction. Local work
can overlap remote work. A separate stage handoff moves five hidden
rows per evaluated position across the 24/24 split. Peer wire time
excludes waits for late experts and cannot price removing the dependency.

## Shared opportunities

The first four times are ms per call during which **only** kernels
of that family ran on the two devices, excluding every copy. Dense
is the BF16 projection kernel. Expert is exact expert linear. Attention
includes score, clipping, state and value kernels. Concurrent families
are omitted. The last three columns partition each call into wall /
idle ms before each expert callback, within it, and from the final
callback to return. The last part includes logits and qualification
work. These phases overlap the preceding kernel categories.

| Panel | Width | Expert | Dense | Attention | Other | Front | Experts | End |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Code-auto | 1 | 5.11 | 6.28 | 2.68 | 0.52 | 12.14 / 3.95 | 21.48 / 6.26 | 2.34 / 1.20 |
| Code-auto | 2 | 8.93 | 6.84 | 3.46 | 0.53 | 14.71 / 5.10 | 44.30 / 10.87 | 3.28 / 2.12 |
| Code-auto | 4 | 13.68 | 7.52 | 5.03 | 0.63 | 18.91 / 7.00 | 96.32 / 18.93 | 4.87 / 3.59 |
| Code-plain | 1 | 5.18 | 6.29 | 2.68 | 0.53 | 12.16 / 3.97 | 24.36 / 6.98 | 2.32 / 1.18 |
| Holdout-auto | 1 | 4.80 | 6.27 | 2.68 | 0.50 | 12.02 / 3.85 | 12.48 / 3.87 | 2.24 / 1.10 |
| Holdout-auto | 2 | 8.58 | 6.83 | 3.46 | 0.52 | 14.43 / 4.82 | 25.98 / 6.94 | 3.42 / 2.26 |
| Holdout-auto | 4 | 14.05 | 7.45 | 5.00 | 0.61 | 17.82 / 6.02 | 35.94 / 7.11 | 5.07 / 3.78 |
| Holdout-plain | 1 | 4.85 | 6.24 | 2.68 | 0.51 | 11.93 / 3.78 | 13.19 / 4.00 | 2.25 / 1.11 |
| Long-auto | 1 | 4.94 | 6.26 | 4.65 | 0.51 | 14.00 / 3.87 | 14.87 / 4.66 | 2.26 / 1.12 |
| Long-auto | 2 | 8.59 | 6.83 | 6.11 | 0.51 | 17.03 / 4.76 | 24.22 / 6.82 | 3.39 / 2.23 |
| Long-auto | 4 | 14.10 | 7.48 | 12.19 | 0.61 | 25.16 / 6.11 | 39.48 / 8.01 | 4.99 / 3.70 |
| Long-plain | 1 | 4.91 | 6.25 | 4.65 | 0.51 | 13.93 / 3.80 | 13.85 / 4.27 | 2.23 / 1.10 |

## What could move the targets?

The six-prompt untraced controls need about 3.38 ms per token to go
from 39.05 to 45 tok/s ordinary and 1.44 ms to go from 59.43 to 65
speculative. Below, divide by 511 useful transitions. Component
exposure comes from one traced prompt each, so avoid adding it to
an untraced control. Outside is total capture time in ms outside step
markers, including capture boundaries and instrumentation. The rest
of the columns are ms per useful token. The control is the same input
and policy without tracing.

| Panel | Control | Trace | Outside total | Dense alone | Expert alone | Attention alone | Exposed expert copies | Exposed peer | Idle outside owner API |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Code-auto | 35.17 | 37.63 | 26.1 | 5.28 | 5.23 | 2.43 | 11.70 | 0.30 | 6.24 |
| Code-plain | 36.26 | 38.89 | 26.1 | 6.29 | 5.18 | 2.68 | 10.83 | 0.30 | 6.38 |
| Holdout-auto | 17.15 | 17.72 | 23.0 | 2.75 | 3.89 | 1.55 | 2.96 | 0.23 | 3.22 |
| Holdout-plain | 26.27 | 27.42 | 25.9 | 6.24 | 4.85 | 2.68 | 3.00 | 0.29 | 4.51 |
| Long-auto | 19.61 | 20.59 | 23.7 | 2.59 | 4.00 | 3.45 | 3.72 | 0.23 | 3.36 |
| Long-plain | 28.24 | 30.06 | 23.5 | 6.25 | 4.91 | 4.65 | 3.33 | 0.29 | 4.63 |

Use these as fixed-schedule opportunity budgets. Removing a component
can reveal other work or move dependencies. Trace overhead is included.
The timings exclude work hidden by concurrent categories from the
individual kernel columns. No forecast here constitutes a measured gain.

1. **Start with the exact BF16 projections and expert products across
   widths.** Together they occupy 6.64 ms per useful Holdout-auto token.
   A 20% time reduction in both exposed portions would save 1.33 ms,
   still short of 1.44. The expert linear family alone needs about 37%
   less exposed time to cover that gap. First benchmark the actual row
   counts and resident layouts at unchanged accumulation order. Reject
   candidates that increase transfer volume or shift work into prefill.
2. **Target exposed expert staging for code.** At fixed trace boundaries
   hiding another quarter of exposed expert transfers could save 2.71 ms
   per Code-plain token and 2.93 ms per Code-auto token. On Holdout-auto
   the same fraction buys only 0.74 ms. Check the first unavailable
   expert and the last-finishing GPU before changing admission or
   prefetch. Retain the current ownership and cache limits.
3. **Investigate uncovered host gaps at the expert join and between
   layers.** Instrument the no-submission portion before changing it.
   GPU inactivity alone does not establish available CPU work, and
   explicit synchronization often coincides with useful work. For
   Holdout-auto, recovering 25% of idle time outside owner CUDA calls
   would save at most 0.80 ms at the observed boundaries.
4. **Defer peer transport changes.** Even eliminating all exposed
   peer-copy time on Holdout-auto would buy only 0.23 ms per useful
   token. Reducing the dependency chain may still help if measured
   separately. Do not credit host sync elapsed time a second time.

## How much can reassignment of whole experts recover?

Reprocess the same six captures with the width analyzer. Raw output
is in dec18BalanceFinal. Each `stripes` record covers one verification
width. Count H2D uploads inside each synchronous expert callback,
including scale tails. Check each GPU's byte count against the layer
format, the number of picks and the independently checked step totals.
For each destination compute its DMA union excluding kernels on
**either** device. Inclusion-exclusion against the joint union gives
simultaneous DMA time. The table divides sums by **511 committed
transitions** throughout, including the cost of rejected proposals.

One, Equal and Unequal partition the exposed time by which experts
were missing in a layer. One means exactly one missing expert. Equal
means equal positive counts on both GPUs. Unequal covers the remaining
layers with uploads, including multiple misses on just one device.
Both is the intersecting part of the same exposed time. Times are ms.

| Panel | Exposed | One | Equal | Unequal | Both | Upload MiB | Movable MiB | Ideal saving ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Code-auto | 11.700 | 3.930 | 1.885 | 5.885 | 2.633 | 589.64 | 66.69 | 1.416 |
| Code-plain | 10.832 | 5.002 | 1.734 | 4.096 | 1.612 | 531.07 | 55.19 | 1.172 |
| Holdout-auto | 2.964 | 1.327 | 0.462 | 1.175 | 0.463 | 154.25 | 16.20 | 0.344 |
| Holdout-plain | 2.995 | 2.121 | 0.317 | 0.558 | 0.122 | 140.98 | 9.15 | 0.194 |
| Long-auto | 3.721 | 1.370 | 0.642 | 1.709 | 0.643 | 197.04 | 23.82 | 0.506 |
| Long-plain | 3.329 | 2.359 | 0.380 | 0.589 | 0.141 | 155.97 | 10.11 | 0.215 |

Movable is the reduction in bytes on the busier link under perfect
whole-expert balance at fixed misses. For counts x and y, move
floor(abs(x − y) / 2) complete experts. Total bytes stay unchanged.
Ideal saving prices that reduction at 46 GiB/s per link from the
[staged replay](PLAN.md#18-december--staging-worker-placement-and-owner-placement),
assuming simultaneous starts, no contention or exchange cost, equal
link rates and no change in routing or future cache state. Actual
staging contends for host bandwidth. This is a fixed-rate model,
not an observed latency reduction.

Whole-expert placement alone cannot close either holdout gap under
these assumptions. The scalar case has just 0.19 ms of modeled relief
against a 3.38 ms target. The much larger repository-code exposure
justifies reducing misses or avoiding serial transfer waits. The
[half-expert replay](PLAN.md#would-splitting-each-missed-expert-evenly-across-the-gpus-help)
already measured slower staged transfers with split payloads.
Keep parity placement for this control.

## Where do both GPUs wait for the next submission?

Run the same six width commands. The `idle_phases_ns` field uses the
first and last kernel in each layer before the expert callback. Before
starts at the previous callback's end or the step start. After ends
at expert callback entry. Inside each expert callback, Hit means no
upload. Lead, Copy and Drain split callbacks with transfers around the
first upload start and last upload end across both devices. Finish runs
from the last callback exit to step end, including output processing,
hashes and any final cache teardown within the step.

These are ms per useful transition when both devices were idle,
nothing was submitted or being submitted, and the step owner was
outside CUDA API calls. Copy therefore measures gaps **between**
uploads. Kernel and copy execution are excluded throughout. The
interval between first and last attention kernels rounded to 0.000
ms on every panel and is omitted. Do not equate any column with time
recoverable by removing a particular operation.

| Panel | Before | After | Hit | Lead | Copy | Drain | Finish | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Code-auto | 1.451 | 0.940 | 0.206 | 0.955 | 0.832 | 0.661 | 1.195 | 6.239 |
| Code-plain | 1.551 | 1.028 | 0.247 | 1.201 | 0.561 | 0.668 | 1.120 | 6.376 |
| Holdout-auto | 0.831 | 0.536 | 0.131 | 0.264 | 0.216 | 0.250 | 0.989 | 3.217 |
| Holdout-plain | 1.405 | 0.972 | 0.317 | 0.442 | 0.123 | 0.202 | 1.048 | 4.508 |
| Long-auto | 0.828 | 0.521 | 0.110 | 0.289 | 0.281 | 0.320 | 1.009 | 3.358 |
| Long-plain | 1.436 | 0.989 | 0.312 | 0.491 | 0.128 | 0.237 | 1.036 | 4.628 |

Raw dec18Phase/summary.py verifies equality of every existing JSON
field against dec18BalanceFinal after removing the new phase detail.
Before plus After cover 2.377 ms on ordinary held templates and
1.367 ms on their speculative counterpart. Even eliminating the entire
resident callback's unissued host portion would save only 0.317 and
0.131 ms respectively. Prioritize frame preparation across both paths.
