# Small fresh-sequence prefill

[Commands and inputs](inkling2-small-results.md). Run `long1` on
core-1 with the FP32 control. No prefix reuse. C continuation prompts
are nested prefixes of one tokenized file. Each length starts a new
process. Each repetition emits just the first token. Cold and both
repeat results are shown individually because two repeats cannot
support a tail estimate.

| Tokens | Run | Body tok/s | Through first prediction tok/s | TTFT s | Process reads GiB | Expert upload GiB | Host copy calls s |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2,048 | Cold | 40.50 | 40.22 | 50.92 | 124.46 | 237.98 | 18.67 |
| | Repeat 1 | 83.30 | 83.29 | 24.59 | 0 | 237.98 | 9.44 |
| | Repeat 2 | 81.99 | 81.97 | 24.98 | 0 | 237.98 | 9.64 |
| 4,096 | Cold | 53.82 | 53.63 | 76.38 | 85.65 | 254.57 | 22.51 |
| | Repeat 1 | 95.93 | 95.90 | 42.71 | 0.01 | 254.57 | 10.49 |
| | Repeat 2 | 96.69 | 96.66 | 42.38 | 0 | 254.57 | 10.84 |
| 8,192 | Cold | 72.31 | 72.09 | 113.64 | 103.25 | 266.62 | 21.95 |
| | Repeat 1 | 86.56 | 86.55 | 94.65 | 6.99 | 266.62 | 29.09 |
| | Repeat 2 | 105.20 | 105.18 | 77.88 | <0.001 | 266.62 | 10.99 |

All three runs at each length agree on the first token and complete
logit hash. The first 8K repeat has zero explicit expert reads, yet the
kernel charged 7,509,303,296 bytes of storage reads to the process.
Neither their provenance nor causality is established. Keep that sample.
Subtracting the full 10.99 s of copy calls from the fastest 8K repeat
would leave 66.89 s, still four times the entire 500 tok/s budget.
This subtraction is an illustration, since API calls can overlap work.

The body delivered median useful arithmetic of 2.90/3.41/3.44 TFLOP/s
over warm runs from the shape model. A full pass over 8K takes 384
expert windows. The FP32 expert projections process at most four picks
per weight tile. Actual mean fills relative to four picks are 93.47%,
93.68% and 93.77%. These are packed grid counts, not SM occupancy.
The [older MMA trials](../design/inkling2-small-prefill.md) measure
a different instruction path and different expert sets. Do not rank
arithmetic changes on these unmatched samples.
