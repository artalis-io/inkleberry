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
