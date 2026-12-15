# Small expert working sets

The [control](inkling2-small-results.md) uses lazy RAM backing,
bounded page locking and independent GPU LRUs with a free-space guard.
A RAM miss reads original tensor slices from the checkpoint. Linux
may supply them from page cache. A VRAM miss need not imply storage I/O.
Establish distinct demand from cold RAM misses without evictions,
removing the two extra host scalars for each NVFP4 expert as in
[the prefill analyzer](../../tools/analyze_small_prefill.py).

| Positions | Distinct experts GPU0 / GPU1 | Distinct GiB | Upload GiB per repeat | Optimistic repeat floor GiB |
|---:|---|---:|---:|---:|
| 2,048 | 6,087 / 6,395 | 237.98 | 237.98 | 83.98 |
| 4,096 | 6,481 / 6,892 | 254.57 | 254.57 | 100.57 |
| 8,192 | 6,760 / 7,255 | 266.62 | 266.62 | 112.62 |

The floor subtracts the full 154 GiB budget, assuming perfect protection
and placement and ignoring staging space. LRU scans the whole model in
the same order three times. No extra load within each cold pass is
needed. No net payload is saved on the repeat. A new request cannot
know its future expert set. Even perfect repeat placement could save
at most 154/53.6 = 2.87 s at fully pinned single-link speeds for this
traffic model. The first scan cannot recover that benefit. Avoid the
assumption that a larger cache alone will resolve the prefill gap.

The 350.26 GiB expert set fits a 352 GiB host budget by payload. These
shorter traces have yet to demonstrate full residency. The entire model
cannot reside in 192 GB VRAM at its original precision. The actual host
pin limit is much lower than the checkpoint size. Retain the bounded
SSD fallback and measure page faults and process I/O, including on warm
runs. Any policy change must survive unseen prompts and transitions
without hurting decode residency. LRU remains the default.

## Split expert placement on the captured 8K prompts

Replay all 384 windows per input, 8,192 picks each, with one byte-bounded
LRU per GPU. Each prompt begins with empty expert caches. Use 75,776
and 81,920 MiB caps and the exact device payload per expert. The replay
uses payload budgets only. It cannot predict allocator fragmentation
or reserve-triggered evictions. For the 24/24 control it reproduces the
observed upload bytes exactly on both devices in all three repetitions
of each prompt. The NVFP4 denominators stay on the host.

| Prompt | Policy | Uploaded GiB GPU0 / GPU1 | Sum of larger upload per window GiB | Larger pick count per window, summed / total | Extra peer GiB |
|---|---|---:|---:|---:|---:|
| C | Layer | 112.79 / 153.83 | 266.62 | 100% | 0 |
| C | Stripe | 133.27 / 133.35 | 142.59 | 55.54% | 33.35 |
| C | Balanced | 133.08 / 133.54 | 140.61 | 50.96% | 33.82 |
| Hungarian | Layer | 111.64 / 146.30 | 257.94 | 100% | 0 |
| Hungarian | Stripe | 128.73 / 129.21 | 138.39 | 55.59% | 34.30 |
| Hungarian | Balanced | 128.86 / 129.08 | 138.65 | 54.97% | 33.10 |

Stripe assigns expert ID modulo two. Balanced ranks each layer's
experts by C-prompt pick count and assigns each consecutive pair
to opposite devices, heavier first to the less loaded side. Both use
192 experts per device per layer. Freeze the map before evaluating the
Hungarian input. Development and held-out are generated continuation
prompts from the [campaign tool](../../tools/benchmark_small_campaign.py).
They do not represent a production workload distribution.

The larger upload column gives a hypothetical byte cost with independent
equal-speed links and a barrier per window. It does not measure overlap.
At 53.55 GiB/s per fully pinned link the Hungarian stripe would need
at least 2.58 s versus 4.82 s for the layer control under those assumptions.
Only about 60 GiB may be pinned in this campaign. The earlier profile
found substantial asymmetry in pageable transfers. No policy removes
any bytes of H2D demand in this replay. Peer payload counts the full
FP32 input per split window plus one vector per returned expert pick.
It excludes metadata and the existing trunk handoff. For the isolated
CUDA timings and scope see [profiling](inkling2-small-profiling.md).
