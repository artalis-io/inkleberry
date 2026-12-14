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

## Candidate 1 · distribute softmax work while preserving arithmetic

[Commit 902a977](https://github.com/artalis-io/inkleberry/commit/902a977b92ed807f56ecde0a8fe214128d3e23b4).
The 8K attention trace costs 23.11 s on both expert profiles. One
thread computed every exponential and all 128 output channels repeated
the same division. Distribute maximum and exponentiation across the
block, keep the sink first and accumulate the denominator in the original
FP32 order, then normalize each score once. This is a Small-only build
flag. No change to scalar decode, Mini, cache or KV representation.
The maximum reduction adds four shared floats. No new persistent buffers.

A 2K trace has 3.27 s in attention out of 25.32 s. Even halving that
kernel suggests only about 7% end-to-end gain. A larger win would call
for a check of transfer conditions.

### Full model A/B/A

Use the [long FP32 build](inkling2-small-results.md). Add
`-DIFN_SMALL_PROMPT_SOFTMAX` to the candidate CUDA command only.
No extended prompt macro here. Reuse the same host for all arms.
Start fresh processes in order, CPU affinity, input, visible devices
and memory caps unchanged. Run each with the guarded script.

```bash
for run in before opt after; do
    export CUDA=$PWD/long-fp-linked.so
    if [[ $run == opt ]]; then export CUDA=$PWD/candidate.so; fi
    LENGTH=2048 REPEAT=7 OUT=$PWD/$run bash tools/benchmark_small_campaign.sh extended
    python3 -B tools/benchmark_small_campaign.py summarize "$run/long2048/generation.json"
done
```

| Arm | Cold tok/s | Warm tok/s median [range] through first prediction |
|---|---:|---:|
| Before | 41.16 | 83.02 [82.23, 83.28] |
| Candidate | 41.39 | 88.88 [86.51, 89.24] |
| After | 42.46 | 82.91 [82.33, 83.05] |

All 21 first predictions and complete logit hashes matched the original
2K reference. Median throughput rose 7.07% and 7.20% against adjacent
controls. Paired bootstrap 95% speed ratios [1.061, 1.075] and
[1.061, 1.076]. Python Random(127), 10,000 resamples of six repeat
indices with replacement, ratio of medians, in control order. Process
order was fixed. No cold gain established. No decode or tail claim.
Host vmstat samples showed up to 351 MiB swap occupied during these
trials. See `attention/{before,opt,after}/long2048` and `attention/run.sh`
under the campaign raw root. The candidate library SHA-256 is
`a2be9618672a1b2bf59e2ccc3bfc4dbf9ce24db2f02735e382f1af0769e37420`.

### Isolated check

Build the [fixture](../../test/inkling2_small_attention_bench.cu)
by substituting that translation unit for the attention source and
removing `-shared` from the long build. The fixture includes the
implementation once. Use the existing idle-device guard with the
approved UUID. Run control, candidate, control and then
`compute-sanitizer --error-exitcode 19 --tool memcheck ./candidate`
under that guard.

All 20 shapes, three warm-ups and twelve timed repeats per shape,
matched separate scalar calls bit for bit. Compute Sanitizer reported
zero errors on the candidate. At 8,192 the global 32-query tile took
8.001 / 4.947 / 7.994 ms. At 21,800 it used global scratch and took
36.567 / 16.643 / 36.612 ms. At 32,768 it took 56.490 / 26.386 / 57.343
ms. These are isolated late-position tiles, not prompt or server rates.
See `attention/{before,opt,after}.csv` and `attention/san.log`.

Retain as opt-in. The remaining major cost on strict FP32 is grouped
expert projection. A previously started, separate dual-MMA softmax
screen (`soft127.8smQtz`) gave 142.51 → 175.01 body tok/s at 8K
with matching first logits but only two repeats per arm and no reversal.
Do not use it to qualify this profile.
