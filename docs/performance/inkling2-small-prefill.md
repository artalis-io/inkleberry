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

## 21,800-token measurement

This is the original FP32 arithmetic with extended scratch. The
qualification run at 2,048 matched all three unextended predictions
and full logits. The new input is 21,800 real tokenizer IDs in one
layer-major span, 22 expert windows per layer. No prefix reuse.
The three hashes at this length agree with one another. We do not have
an independent long-context teacher-forced reference at this length.

| Run | Body tok/s | Through first prediction tok/s | TTFT s | Process reads GiB | Expert upload GiB | Host copy calls s |
|---|---:|---:|---:|---:|---:|---:|
| Cold | 77.92 | 77.82 | 280.13 | 98.16 | 283.32 | 21.43 |
| Repeat 1 | 84.85 | 84.85 | 256.93 | 0.02 | 283.32 | 11.67 |
| Repeat 2 | 85.08 | 85.08 | 256.23 | 0 | 283.32 | 11.67 |

14,905 distinct payloads (7,178 + 7,727) and exactly 14,905 uploads
per pass. Warm expert RAM misses were zero. Across 8,371,200 picks,
99.82% avoided an upload, mostly by reusing weights within a pass.
Aggregate distinct demand exceeds the GPU caches. Peak expert payloads
were 73.98/75.52 GiB VRAM and 283.32 GiB host. Sampled device peaks
90,866/89,302 MiB, mean GPU busy 41.1/42.8%, max RSS 301.38 GiB,
whole-process CPU 137%. The 8 GiB reserve reduces effective capacity.
See `ext1` under the raw root. Cache misses at this prompt length
cannot be inferred from total VRAM alone.

## Reuse keys across prompt rows

The [21,800-token trace](inkling2-small-profiling.md#21800-token-trace-and-architecture-review)
put 129.12 s in attention. Each original query block independently
walked the same key vectors. Reuse those reads without changing the order
of any FP32 dot product, softmax denominator or value accumulation.
This tests the attention component of the long-prompt gap. Even free
attention would leave the original serial execution above 43.6 s, the
budget for 500 tok/s at this length.

The private Small probe at `62e05fb` clips each query once. A block
loads 32 contiguous key vectors into padded shared storage and scores
up to 16 causal queries. The original value path consumes the scores.
Each block needs 16,512 shared bytes for keys. Each device reserves
31 additional score vectors per head in ordinary builds, or
`31 × 48 × capacity × 4` bytes. Extended builds already reserve them.
Only multi-row, single-history, contiguous prefill enters this path.
It adds two launches per tiled call. No change to Mini, the public
interface, precision, checkpoint, layer ownership or decode policy.

### Qualification

Follow the long FP32 build in the [ledger](inkling2-small-results.md).
Keep `-DIFN_SMALL_PROMPT_SOFTMAX` on for both builds and add only
`-DIFN_SMALL_QUERY_TILE` to the candidate. Use the ordinary long build
for prompts through 8K. Use the extended build for larger prompts.
The isolated fixture now forces extended score storage in both arms.
Raw scripts and reports live under `qtile/` in the same campaign root.

The 28 local and global shapes matched independent scalar calls bit for bit.
Three warm-ups, twelve timed repeats per shape. Medians in milliseconds
for a single tile ending at the specified position count.

| Scope | End | Rows | Control | Tiled | Control |
|---|---:|---:|---:|---:|---:|
| Local | 1,024 | 32 | 0.709 | 0.273 | 0.709 |
| Global | 8,192 | 32 | 5.725 | 2.096 | 5.729 |
| Global | 21,800 | 32 | 16.684 | 6.082 | 16.670 |
| Global | 32,768 | 32 | 26.460 | 9.959 | 26.457 |

For two rows ending at 33, the initial tiled path regressed from
16 to 37 µs. Fall back through 32 positions and for two rows through
8K. The measured short case returned to 16 µs. See `q4.before`,
`q4.trial`, `q4.after`. Compute Sanitizer memcheck reported zero
errors on the earlier always-tile tail variant (`san.log`).

### Full-model prefill

Run the same control, candidate and control commands as the softmax
experiment above, with the two new builds. Keep the same host and
disable prefix reuse. For 2K use seven runs per process. For 8K use
three including the first due to runtime. Compare the three raw files
in order with the following command from `492bcdf` or later.

```bash
python3 -B tools/benchmark_small_campaign.py compare-prefill \
    "$RAW"/qtile/{before,opt,after}/long2048/generation.json
python3 -B tools/benchmark_small_campaign.py compare-prefill \
    "$RAW"/qtile/{before8,opt8,after8}/long8192/generation.json
```

| 2,048 | First tok/s | Warm tok/s median [range] | Median warm TTFT s |
|---|---:|---:|---:|
| Control | 42.99 | 88.54 [87.55, 88.80] | 23.130 |
| Tiled | 46.36 | 93.21 [93.04, 93.73] | 21.972 |
| Control | 44.23 | 88.47 [87.88, 88.91] | 23.149 |

All 21 runs matched the original `long1` prediction and full logit digest.
Median ratios were 1.0527 and 1.0535 with paired bootstrap 95% intervals
[1.0504, 1.0598] and [1.0497, 1.0585]. Expert traffic stayed at
237.98 GiB uploaded each pass. Median warm host copy calls took
9.456 / 9.436 / 9.459 s with zero process storage reads on repeats.
First passes read 139.57 / 82.51 / 73.61 GiB, so cold speed remains
unresolved. Candidate sampled peaks were 87,840 and 89,292 MiB on the
GPUs and 249.77 GiB process RSS. All of these rates include the first
prediction. No decode intervals were timed.

The 2K and 8K CUDA library hashes are
`2f300aa723d1da1d80793876bde10e0438ca1859254c8cc055ca5f605246e864`
(control) and
`751a1dd478e47423f039f98a24c65989b803b0b889375a48ce114417a7b3c338`
(tiled). Raw commands in `qtile/{base,tile}.lib.sh` and `qtile/run.sh`.

### 8K reversal and repeatability

The first comparison (`qtile/run8.sh`) produced 121.00 / 122.38 /
120.35 warm tok/s. The two tiled observations were 107.01 and 137.75.
The corresponding host copy calls took 27.275 and 10.918 s despite
equal uploads, zero expert RAM misses and at most 22.4 MB of process
storage reads. This is a timing correlation. The cause of the stall
remains open. Keep both observations and treat this screen as inconclusive.

Repeat the whole experiment with `LENGTH=8192 REPEAT=7` per arm.
See `qtile/run8r.sh`, `qtile/vm8r.log` and the command below.
The first observation in each process includes lazy weight loading.
Each subsequent pass recomputes all 8,192 positions from scratch
with warm expert backing. No KV prefix reuse.

```bash
python3 -B tools/benchmark_small_campaign.py compare-prefill \
    "$RAW"/qtile/{before8r,opt8r,after8r}/long8192/generation.json
```

| 8,192 | First tok/s | Warm tok/s median [range] | Median warm TTFT s | Warm TTFT samples s |
|---|---:|---:|---:|---|
| Control | 88.16 | 120.50 [117.35, 121.74] | 67.986 | 69.809, 68.269, 68.614, 67.703, 67.290, 67.314 |
| Tiled | 96.94 | 137.48 [135.93, 137.64] | 59.588 | 59.547, 59.519, 59.578, 59.709, 60.266, 59.597 |
| Control | 91.31 | 122.10 [110.71, 122.78] | 67.094 | 66.721, 67.109, 67.079, 66.889, 68.804, 73.995 |

Median ratios 1.1409 and 1.1260, paired bootstrap 95% intervals
[1.1230, 1.1619] and [1.1205, 1.1965]. These describe six repeats
within each process on one development prompt. They cannot establish
a production tail latency bound or generalize across prompt families.
All 30 observations across both experiments matched `long1/long8192`
on prompt, first predicted token and full logits SHA-256. No claims
about subsequent decode, speculative acceptance or held-out accuracy.

Expert uploads remained 266.62 GiB per pass. Median warm copy calls
took 10.966 / 10.909 / 10.923 s. First process storage reads varied
from 102.06 to 116.97 GiB. Tiled sampled peaks were 89,028 / 89,108
MiB versus 88,982 / 89,302 MiB in both controls. Peak host RSS was
279.82 / 281.17 / 281.39 GiB. The extra score buffer costs 46.51 MiB
per GPU at capacity 8,193, independent of sampled peaks. Remain opt-in
pending held-out, longer-context and mixed-history qualification.

At 500 tok/s the complete 8K request has a 16.384 s budget. The
original trace spent 28.063 s on expert projections alone. The warm
candidate would have to remove another 43.20 s. Reprofile before
changing ownership or numerical contracts. Reusing keys addresses
only part of the gap.

## Reusing activations during grouped expert projections

The [new profile](inkling2-small-profiling.md#profile-after-ordered-softmax-and-tiled-scoring)
measured 21.284 s in four-row NVFP4 tiles alone on an 8K prompt.
The existing kernel shares weights over four rows, yet warps read
those activations again for each output channel. Try the same principle
as [Small's dense projection](../design/inkling2-small.md) without
increasing the number of input rows, converting inputs to half or
changing the reduction tree. At a hypothetical 1.4× speedup the
21.284 s component could shrink by 6.08 s. The rest of the trace
still exceeds the 500 tok/s budget.

### Screen and rejected variants

An exploratory sweep (`expertch/screen.cu` on core-1, outside Git)
tried one, two, four and eight output channels per warp on four-row
tiles in both formats. At eight input rows with eight-way expert reuse,
four channels was the fastest NVFP4 candidate (372 µs, versus 553
for two and 412 for eight). MXFP8 with four-way reuse regressed to
1,082 µs from 840 / 805 in the controls. Drop the combined change.
Do not infer a production speedup from this single sweep.

The narrowed opt-in `IFN_SMALL_EXPERT_CHANNELS` at `1fef47e` selects
four output channels for four-row NVFP4 prompt groups only. A warp
holds 16 FP32 accumulators per lane and consumes each packed pair in
the original order. X grid size falls from 2,304 to 576. Routing,
one- and two-row tails, MXFP8, accumulation order, persistent
allocations and Mini execution policy stay the same.

### Resident test

Build the original resident control from `f475214` and the candidate
from `1fef47e`. Reuse the guarded CUDA fixture procedure above with
these flags, omitting the new define on the original control.

```bash
nvcc -std=c++20 -O3 --Werror all-warnings --fmad=false \
    -gencode arch=compute_120a,code=sm_120a -Itest -Icuda -Isrc \
    -DIFN_SMALL_EXPERT_CHANNELS test/inkling2_small_resident.cu \
    cuda/kernels_gemv.cu -o testnv
```

The timing panel rotates through 64 resident banks, three warm-ups,
twelve measured samples, 32 steps each. Below are microseconds for
an eight-row group including both projections. Ranges include all
samples. Compare first and second controls separately.

| Expert reuse | Control | NVFP4 candidate | Control |
|---|---:|---:|---:|
| 4 | 627.08 [611.42, 634.52] | 525.13 [523.44, 525.84] | 638.37 [621.39, 644.49] |
| 8 | 590.51 [580.08, 594.30] | 409.78 [394.92, 415.32] | 593.54 [583.44, 597.64] |

The paired bootstrap ratio intervals were [1.189, 1.198] and
[1.200, 1.222] at reuse four, [1.430, 1.483] and [1.438, 1.490]
at reuse eight (same procedure, seed 127 continuing across both).
Raw `expertch/final-{eold-0,nv-1,eold-1}.csv` use the original
resident harness. A separate rebuilt `testnv` run adds varying inputs,
weights and scales before timing. Each of the 64 routed picks has
4,608 channels. Both up and down matched single-channel execution
byte for byte across 589,824 outputs in total. See `testnv.log`
and `final-testnv-0.csv`. The timing panel alone uses constant rows
and could miss a channel permutation.

### Full-model 8K reversal

From `1fef47e`, build both CUDA libraries using the previous tiled
flags. Add only `-DIFN_SMALL_EXPERT_CHANNELS` to the candidate.
Under the same exclusive reservation and environment run

```bash
for run in before8r opt8r after8r; do
    export CUDA=$PWD/standard.so
    if [[ $run == opt8r ]]; then export CUDA=$PWD/nv.so; fi
    LENGTH=8192 REPEAT=7 OUT=$PWD/$run bash tools/benchmark_small_campaign.sh extended
done
python3 -B tools/benchmark_small_campaign.py compare-prefill \
    {before8r,opt8r,after8r}/long8192/generation.json
```

Raw directory `expertch`, including `run8r.sh`, `vm8r.log`,
`standard.lib.sh` and `nv.lib.sh`. SHA-256 for the control
`97576cac37224bba74f93c823784af3f469fa157fa1046b0e0d2c0b4536e7c57`,
candidate `606c1f938fcdf0c052610e6217da1404f6cf7fa2d698f940ea0107ac52036a17`.

| 8,192 tokens | First tok/s | Warm tok/s median [range] | Median warm TTFT s | Warm TTFT samples s |
|---|---:|---:|---:|---|
| Control | 87.70 | 131.15 [111.14, 135.62] | 62.492 | 73.706, 65.642, 63.848, 61.136, 60.443, 60.405 |
| Four channels | 106.94 | 160.05 [156.56, 160.61] | 51.184 | 51.116, 51.130, 51.238, 51.005, 52.325, 51.243 |
| Control | 97.82 | 137.67 [136.31, 138.11] | 59.504 | 59.314, 59.334, 59.447, 59.562, 60.098, 59.690 |

All 21 full-model predictions and entire first-logit hashes matched
the original `long1/long8192` control. Median speed ratios were 1.2204
[1.1673, 1.3583] and 1.1626 [1.1555, 1.1665] by the same bootstrap
procedure. Use the latter for planning. During the first control warm
copy calls fell from 16.25 to 11.29 s. In the candidate and last
control the medians were 10.923 and 10.888 s. Expert uploads were
266.62 GiB per pass. The first runs saw different process reads
(134.91 / 165.36 / 138.78 GiB). No reliable cold gain established.

The candidate and final control both peaked at 89,028 / 89,294 MiB
sampled GPU memory. Peak host RSS was 280.68 / 280.00 / 278.22 GiB.
Retain as opt-in. This one development prompt cannot establish
tail latency, held-out accuracy, long generation, MTP or batch
behavior. No rollout or release change.

## 21,800-token full-model check

Does the 8K result survive the dynamic attention scaling boundary?
Use the original `ext1` 21,800-token C continuation, identical extended
host library, 24/24 split and unchanged cache settings. No KV prefix
reuse. Each fresh sequence ends after the first greedy prediction.
Build the CUDA library at `fa5e8cc` with the three candidate flags
plus the original extended flags. See `longq1/build.sh`, `run.sh`,
`out` and `summary.json` under the [raw root](inkling2-small-results.md).
An initial queued launcher exited before building because its prerequisite
two-lane run was still in progress. The rerun acquired the reservation
after both width panels completed. No GPU trials were discarded.

```bash
# From longq1, with the campaign environment and dev linked to ../extended/dev
/usr/local/cuda-13.5/bin/nvcc -DIFN_SMALL_PROMPT_SOFTMAX -DIFN_SMALL_QUERY_TILE \
    -DIFN_SMALL_EXPERT_CHANNELS -DIFN_SMALL_LONG_PROMPT -DIFN_SMALL_EXTENDED_PROMPT \
    -DIFN_SMALL_WIDE_PROMPT -DIFN_SMALL_WIDE_DENSE -DIFN_SMALL_GROUP_STATE \
    -std=c++20 -O3 --Werror all-warnings --fmad=false -gencode arch=compute_120a,code=sm_120a \
    -Xcompiler=-fPIC -shared -Itest -Icuda -Isrc test/inkling2_small_cuda_attention.cu \
    test/inkling2_small_cuda_projections.cu cuda/kernels_gemv.cu \
    -Xlinker=--no-undefined -o extended-nv.so
HOST=$PWD/../extended/layerhost.so CUDA=$PWD/extended-nv.so SUITE=dev \
    OUT=$PWD/out LENGTH=21800 bash tools/benchmark_small_campaign.sh extended
python3 -B tools/benchmark_small_campaign.py summarize out/long21800/generation.json
```

| Build | First TTFT s | First tok/s | Repeat TTFT s | Repeat tok/s | GPU0 / GPU1 peak MiB | RSS GiB |
|---|---:|---:|---|---|---|---:|
| Original extended | 280.13 | 77.82 | 256.93 / 256.23 | 84.85 / 85.08 | 90,866 / 89,302 | 301.38 |
| Combined candidate | 165.97 | 131.35 | 128.82 / 128.48 | 169.23 / 169.67 | 90,866 / 89,294 | 304.57 |

The two reports match on every top-level field except runs. All six
predictions agree and have the same complete logit SHA-256
`544e6f8562aa8f63a8c7f48dac7d4151217cc72b5a2b3d384461b9534e35b20c`.
Candidate library SHA-256
`8d67220d4c6cc60e88ce20939d3afac62dd1ce73cb9dd653c65bf64cb642c3b8`.
Expert uploads were exactly 304,212,049,920 bytes every pass. Initial
process reads were 98.16 / 100.52 GiB. Repeat reads were below 20 MiB.

Median repeat throughput rose from 84.96 to 169.45 tok/s (1.99×).
This historical comparison has two repeats per build, no interleaved
reversal and no tail estimate. It verifies the first prediction at
this length. Sustained decode at this context remains untested.

The 500 tok/s target requires 43.6 s, leaving 85.05 s to remove.
Even eliminating the ideal serialized upload cost at 53 GiB/s would
save only 5.35 s if the link were saturated. Actual staging can cost
more. Reprofile the combined path before attributing the remaining
time. Maya's published 7.25–7.8 s is 16.5–17.7× shorter than our
128.65 s median. Only the approximate length matches. See the
[checkpoint and precision differences](inkling2-small-competitive-assessment.md).

## Sharing decoded expert weights across warps

The [21.8K execution profile](inkling2-small-profiling.md#how-much-wider-reuse-is-available)
put 33.428 seconds in four-row NVFP4 projections. Four warps could share
one decoded weight tile when an expert has at least 16 picks. Even
eliminating all of those 33.428 seconds would leave 98.82 seconds in
that trace. This experiment tests how much FP32 work can be recovered
within the current arithmetic contract.

At `f1d356c`, build the Small qualification fixture with
`-DIFN_SMALL_SHARED_EXPERT` alongside `-DIFN_SMALL_EXPERT_CHANNELS`.
The original four-channel build remains the control. Each warp
produces one channel in shared memory and consumes four channels over
its own four picks. The same lanes perform the same FP32 FMAs and
warp reductions. The 64-column variant uses 1 KiB of shared memory
per block, 56 registers/thread and no spills on sm_120a. No additional
global workspace or persistent memory is allocated. The host packs
full groups of 16 before the existing 4/2/1 tail in each residency
slice. The original histogram counts logical four-row groups, including
four per 16-pick tile. Use the trace reader at `22fcd8e` for actual
grid counts. No public API, Mini, cache policy or live GPU ownership
changes.

### Full-tile screen

Under the [core-1 reservation](inkling2-small-results.md#reproduction),
see `shmem4/run.sh` for the exact commands, UUIDs and guards.

```bash
CUDA_HOME=/usr/local/cuda-13.5
"$CUDA_HOME/bin/nvcc" -DIFN_SMALL_EXPERT_CHANNELS -DIFN_SMALL_SHARED_SCREEN \
    -DIFN_SMALL_SHARED_EXPERT -std=c++20 -O3 --Werror all-warnings --fmad=false \
    -Xptxas=-v -gencode arch=compute_120a,code=sm_120a -Itest -Icuda -Isrc \
    test/inkling2_small_resident.cu cuda/kernels_gemv.cu -o screen
export INKLEBERRY_TEST_GPU_UUID=$GPU0 INKLEBERRY_TEST_TIMEOUT_SECONDS=300
python3 -B tools/run_cuda_smoke.py "$CUDA_HOME/lib64" ./screen --screen >screen.csv
python3 -B tools/run_cuda_smoke.py "$CUDA_HOME/lib64" \
    "$CUDA_HOME/bin/compute-sanitizer" --tool memcheck --error-exitcode 42 ./screen --check
```

All 3,538,944 randomized FP32 comparisons matched bitwise across up
and down projections and three widths. The host test checks an odd
slice offset with 19 picks followed by 0–63 picks for another expert
in both formats. Compute Sanitizer memcheck reported zero errors.

CUDA event timings in µs per 128 picks, summed across separately
timed up and down projections. Each sample rotates over 64 banks in
32 launches per projection. Three warm-ups precede 12 measurements.
Each trial is divided by the mean of its adjacent controls. The 95%
interval resamples 12 paired ratios with replacement 10,000 times
(seed 127, median statistic). Lower ratios are better.

| Columns | Control median | Trial min / median / max | Median time ratio [95%] |
|---:|---:|---:|---:|
| 64 | 800.94 | 689.42 / 693.45 / 694.66 | 0.866 [0.865, 0.866] |
| 128 | 798.06 | 736.26 / 738.12 / 739.02 | 0.925 [0.924, 0.926] |
| 256 | 799.14 | 751.05 / 754.41 / 756.00 | 0.944 [0.943, 0.945] |

The earlier stand-alone screen (`shmem2/screen.csv`) gave 0.892,
0.948 and 0.974 respectively. Both select the 64-column tile. These
intervals capture within-run variation only.

### Held-out expert replay

`shmem3` repeated the [Hungarian activation replay](inkling2-small-streaming.md#full-model-activation-replay)
with the 64-column kernel. The preliminary packer visited width eight
before four. The final packer skips that redundant scan. Both emit
the same full 16-pick groups and use four-row kernels on the remaining
complete quads. Each placement reproduced all 1,811,939,328 FP32
expert sums bitwise across 384 windows. The following times are sums
of window durations in seconds. Each capture has one pass.

| Placement | Earlier ep4 | Shared shmem3 |
|---|---:|---:|
| 24/24 | 24.110 | 23.617 |
| Stripe | 13.684 | 13.464 |
| Balanced | 13.629 | 13.364 |

The 1.6–2.0% difference includes run-to-run drift. Use this replay
for correctness. It excludes the rest of the model.

### End-to-end 8K reversal

At `f1d356c` run `shmem4/run.sh` under the same reservation. Build
`shmem4/lib.sh` using the previous `expertch/nv.lib.sh` flags plus
`-DIFN_SMALL_SHARED_EXPERT`. Use the original four-channel library
before and after the trial. Under the campaign environment with
`HOST=$RAW/layerhost.so` and the same C prompt in `dev/c`, the loop is

```bash
for run in before trial after; do
    export CUDA=$RAW/expertch/nv.so
    if [[ $run == trial ]]; then export CUDA=$PWD/nv.so; fi
    SUITE=dev LENGTH=8192 REPEAT=7 OUT=$PWD/$run bash tools/benchmark_small_campaign.sh extended
    python3 -B tools/benchmark_small_campaign.py summarize "$run/long8192/generation.json" >"$run.summary"
done
```

All 21 first predictions matched `long1` on token ID and full logit digest
`15a74e626cb64f3253e28d25976cd6d2674decdd6971e13073837c5298ef9a31`.
The candidate library SHA-256 was
`dcf39d2bf7672872b6c71ef149da54425e20527509a2bf5a31e0d7a26dada679`.
Each pass uploaded exactly 286,281,216,000 expert bytes. Every pass
recomputed the prompt. No prefix reuse or subsequent decode.

| Arm | First TTFT s / reads GiB | Warm TTFT min / median / max s | Warm tok/s | Peak MiB GPU0 / GPU1 | RSS GiB |
|---|---:|---:|---:|---:|---:|
| Before | 97.78 / 78.54 | 50.90 / 50.96 / 51.83 | 160.76 | 89,028 / 89,294 | 280.64 |
| Shared | 78.31 / 138.28 | 50.02 / 50.16 / 50.35 | 163.32 | 89,028 / 89,300 | 279.16 |
| After | 77.44 / 124.82 | 50.79 / 50.87 / 50.98 | 161.04 | 89,028 / 89,296 | 281.39 |

Each warm control observation is the mean of the same repeat index
before and after. The ratio of median control TTFT to median trial
TTFT was 1.0153×, saving 0.767 seconds. A percentile bootstrap
resampling each six-value set independently 10,000 times (Python
Random seed 127) gave 1.0132–1.0239×. This measures within-panel
variability on one prompt. First passes differ in storage reads.
Six repeats cannot establish p99. Keep the candidate opt-in. The
gain is measurable but too small to justify further tile tuning in
isolation.

## Strata scheduling experiments on Small

Studied the MIT-licensed Strata checkout at
[`a88dd186889428aff77f9c1d2ad24974d06e2957`](https://github.com/Niko1221/Strata/tree/a88dd186889428aff77f9c1d2ad24974d06e2957/engine/src/inkling2/cuda).
The [Inkling runner](https://github.com/Niko1221/Strata/blob/a88dd186889428aff77f9c1d2ad24974d06e2957/engine/src/inkling2/cuda/ink_runner.cuh#L1)
targets Mini. Its throughput figures cannot serve as Small controls.
These experiments independently implement two scheduling ideas in
the Small qualification harness. No upstream code or dependencies enter
the library.

* [Hybrid dispatch](https://github.com/Niko1221/Strata/blob/a88dd186889428aff77f9c1d2ad24974d06e2957/engine/src/inkling2/cuda/ink_hybrid.cuh#L3221-L3242)
  runs the resident group while the first upload progresses, then alternates
  between two staging buffers guarded by events. Small already launched
  resident work but held every miss until the last refill. With
  `-DIFN_SMALL_PROMPT_WAVES=32` the existing cache slots supply the
  stable backing. Each 32 newly published descriptors trigger a projection
  on the nonblocking compute stream. Each wave owns disjoint order and
  output slices. Eviction drains outstanding readers before recycling a
  projected slot. The final partial group precedes the original rank-ordered
  reduction. Eligibility requires four-row reuse, at least 128 input rows
  and at least two groups of misses. No second expert copy or new transfer
  stream is required. The hypothesis is shorter exposed transfer time
  during early cold windows. Upload byte counts should stay constant.
* [Macro prefill](https://github.com/Niko1221/Strata/blob/a88dd186889428aff77f9c1d2ad24974d06e2957/engine/src/inkling2/cuda/ink_runner.cuh#L6686-L6713)
  separates attention microbatches from much larger expert sweeps.
  `-DIFN_SMALL_MACRO_PROMPT` on both host and CUDA doubles the expert
  window from 1,024 to 2,048 while retaining 32-row attention submissions.
  The baseline already retains a layer across windows. Larger groups could
  reduce partial tiles and launch counts even when no transfers disappear.
* Strata's [SM120 dispatch](https://github.com/Niko1221/Strata/blob/a88dd186889428aff77f9c1d2ad24974d06e2957/engine/src/inkling2/cuda/ink_moe_cuda.cuh#L4442-L4456)
  quantizes activations. Its [macro down projection](https://github.com/Niko1221/Strata/blob/a88dd186889428aff77f9c1d2ad24974d06e2957/engine/src/inkling2/cuda/ink_runner.cuh#L6872)
  can use atomic reduction. Neither is equivalent to our ordered FP32
  reference. Both experiments retain the existing NVFP4 and MXFP8
  projections, unmodified model checkpoint and arithmetic.

### 2,048-token reversal on core-1

`wave1/ab.sh` built from `45b4235` plus the Small experiment.
The build script set the wide row constant directly to 2,048, equivalent
to defining `IFN_SMALL_MACRO_PROMPT` on both compilations. Use the same
host and GPU commands as `$RAW/layerhost.sh` and
`$RAW/expertch/nv.lib.sh` above, adding the waves define only to CUDA.
The C prompt, 24/24 split and expert budgets are fixed. Each process
starts empty, then repeats the prefill six times with no prefix reuse.

```bash
# From the campaign root, for each arm with its matching HOST and CUDA
LENGTH=2048 REPEAT=7 OUT=$PWD/$run bash tools/benchmark_small_campaign.sh extended
# After all five runs
for arm in waves macro both; do
    python3 -B tools/benchmark_small_campaign.py compare-prefill \
        {before,"$arm",after}/long2048/generation.json
done
```

| Arm | First tok/s | Warm tok/s median [range] through first prediction | Warm TTFT s | GPU peak MiB 0 / 1 |
|---|---:|---:|---:|---:|
| Control | 48.94 | 103.02 [102.26, 103.33] | 19.879 | 87840 / 89108 |
| Waves | 52.25 | 110.67 [110.07, 110.79] | 18.506 | 87840 / 89302 |
| Macro | 47.23 | 101.76 [101.39, 102.14] | 20.126 | 88220 / 89284 |
| Both | 51.82 | 115.33 [115.11, 115.59] | 17.757 | 88220 / 89294 |
| Control | 50.87 | 103.68 [103.51, 103.94] | 19.752 | 87840 / 89302 |

All 35 first predictions and complete logit hashes matched `long1`
(`be2798719c2590bf9c6ec548b339b2eb998074a23ac52b99dfdf101f3522a820`).
The combined paired bootstrap intervals for the speed ratio were
[1.115, 1.126] and [1.111, 1.113]. In every arm the median expert
upload was 237.98 GiB, with 12,482 misses. The median time in final
projection calls fell from 3.217 to 0.188 s while staging rose from
12.601 to 13.593 s. Those are host intervals with overlapping GPU
execution. Keep both switches experimental. The large window in
isolation regressed and six repeats cannot establish p99. This measures
one prompt through its first token only. No sustained decode claim.

## Project Maya expert scheduling and CUDA port

Ported the [per-expert prefill loop](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ik2/ik2_main.cu#L3021-L3033)
and adapted its gather, unpack, activation and scatter kernels under the
[upstream MIT terms](../../experimental/small/cuda/project_maya/LICENSE). See
[the standalone Small fixture](../../experimental/small/cuda/project_maya/inkling2_small_prefill.cuh).
Source revision `58ad9406b09306780e809c23f8ec70463f398b73`.
No Qwen4, third-party quantization tables or engine runtime included.

The hypothesis was that routing enough rows to one expert makes
expanding a matrix once cheaper than decoding its weights in every
four-row tile. The host groups picks by expert and releases work in
batches of 24 refills, as in Maya's `Work::kMissBatch`. The current
cache publishes completed transfers synchronously. Maya's separate
event-driven copy ring and next-layer prediction remain outside this
experiment. Both controls use identical refill scheduling.

NVFP4 groups of 32 or more dispatch whole octets to a contiguous matrix
product. Short remainders and MXFP8 retain the previous path. Each
expert gets at most one row per input token. The gather buffer doubles
as down output and the original projection scratch is reused. Extra
scratch is 81 MiB for one expanded matrix and 36 MiB for 2,048 input
rows per GPU. Outputs scatter to original pick slots before reduction.
The split safetensors scales, interleaved gate/up, FP32 inputs, FP32
weights after expansion and warp sum order differ from Maya's GGUF
and FP16 execution. This does not reproduce Maya's published profile.

### 8K full-model reversal

Revision `0179227` with the campaign environment. Raw scripts
`maya1/{host,build,control,run,compare,check}.sh`, per-arm
`long8192/generation.json`, `gpu.csv` and `comparison.json` on core-1.
Host compiler flags from `layerhost.sh` with `IFN_SMALL_MACRO_PROMPT`
instead of `IFN_SMALL_WIDE_PROMPT`. Use the CUDA flags from
`expertch/nv.lib.sh` plus `-DIFN_SMALL_MACRO_PROMPT -DIFN_SMALL_PROMPT_WAVES=24`
on both arms and `-DIFN_SMALL_MAYA_ROWS=32` on the trial only.

```bash
export HOST=$PWD/layerhost.so
for run in before trial after; do
    export CUDA=$PWD/control.so
    if [[ $run == trial ]]; then export CUDA=$PWD/nv.so; fi
    LENGTH=8192 REPEAT=7 OUT=$PWD/$run bash tools/benchmark_small_campaign.sh extended
done
python3 -B tools/benchmark_small_campaign.py compare-prefill {before,trial,after}/long8192/generation.json
```

| Arm | First tok/s | Warm tok/s median [range] through first prediction | Warm TTFT s | Peak MiB 0 / 1 |
|---|---:|---:|---:|---:|
| Scheduling control | 117.50 | 170.63 [166.98, 170.78] | 48.010 | 89408 / 89292 |
| Port | 116.64 | 175.46 [175.38, 175.60] | 46.688 | 89526 / 89298 |
| Scheduling control | 114.02 | 170.56 [170.30, 171.09] | 48.031 | 89408 / 89228 |

All 21 full logit digests matched `long1`
(`15a74e626cb64f3253e28d25976cd6d2674decdd6971e13073837c5298ef9a31`).
Warm speed ratios were 1.0283 and 1.0288, paired bootstrap 95%
intervals [1.0274, 1.0411] and [1.0271, 1.0306]. No clear cold win.
Median expert uploads remained 266.62 GiB and misses 14,015.
This saves 1.32–1.34 s on the tested input. Keep the port opt-in.
The 500 tok/s target would require 16.38 s. Doubling throughput by
perfectly splitting all remaining work would still fall short.
No claim for additional workloads, p99 latency or decode speed.

The route fixture on the trial passed with `--overlap --reuse 4 --rows 1023`
on both layer formats. Earlier `wave1/check.sh` ran four scheduling
variants at 128 rows and Compute Sanitizer memcheck on the waves
variant with zero errors. Controls use the same test and precision.

### Numerical decision for review

In `maya2/run.sh` the same trial also defines
`-DIFN_SMALL_MAYA_SHADOW` and links `-lcublas`. Run with
`LENGTH=2048 REPEAT=3`. The [diagnostic](../../experimental/small/cuda/project_maya/inkling2_small_shadow.cuh)
mirrors [Maya's gemm16 orientation](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ik2/ik2_main.cu#L548-L562)
with identical expanded weights and inputs, all operands FP32,
`CUBLAS_COMPUTE_32F_PEDANTIC`. Only the exact path feeds the next
operation. Synchronizations and diagnostic reads invalidate throughput
comparisons. All three original logit digests matched.

`maya2/shadow.csv` contains the first eligible group in each of 40
NVFP4 layers for each projection. Columns are marker, layer, expert,
input width, group rows, values, bit differences, maximum absolute
difference and relative L2 distance from the reference.

| Projection | Different FP32 values / total | Max absolute | Worst group relative L2 |
|---|---:|---:|---:|
| Gate/up | 22,680,585 / 24,588,288 | 5.24521e-6 | 6.18473e-7 |
| Down | 22,458,705 / 24,588,288 | 3.45707e-6 | 5.08962e-7 |

The first sample (layer 0, expert 1, 96 rows) already differs in
404,129 of 442,368 gate/up elements, max absolute 5.96046e-7.
These differences establish an arithmetic change before any FP16
conversion. They do not measure free-running model quality or imply
that either implementation is more accurate. Keep this path
diagnostic-only. A production change would need review of the
reduction contract and independent router, state and logit checks.

## Experimental Maya tensor-core profiles

Implemented in `a49db7d` with window checks and a held-out panel in
`3f186af`. The [MIT-derived qualification path](../../experimental/small/cuda/project_maya/inkling2_small_tc.cuh)
uses [Maya's gemm16 orientation](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ik2/ik2_main.cu#L548-L562)
and cuBLAS on the executor's own CUDA stream. The FP32 reference is
unchanged and remains the default. Neither test profile is a serving mode.

* `maya-nvfp4-f16-f32-v1` expands packed NVFP4 times the per-block
  scale to FP16. Gathered inputs and the capped SwiGLU result round to
  FP16. Matrix products accumulate in FP32. Global scales are applied
  after each product. The output scatters to the original rank for the
  existing ordered FP32 sum. Every selected group in multi-row NVFP4
  prefill takes the same path, including short tails.
* `maya-nvfp4-residual-f32-v1` also passes the FP16 rounding residual
  of each input and SwiGLU value as a second row. The two products
  share weights, and their FP32 outputs are added before scaling.
  This reduces rounding at the operand boundaries. It changes the GEMM
  shape and preserves neither exact products nor the original sum order.
* The final eight MXFP8 layers, dense projections, attention, KV state,
  single-token decode and Mini are outside the experiment. No original
  checkpoint bytes are changed. There is no new library ABI.

### Reproduce

Use the [campaign environment](inkling2-small-results.md) and a reserved
pair of RTX PRO 6000 GPUs. Raw directories under `$RAW` are `tc1`
(initial plain build), `tc2` (residual), `tc3` (instrumented plain),
`tc4` (4K window), `tc5` (window guard) and `tchold` (held-out).
Each has a `run.sh`. Also see `tc{1,2}/trial.sh` for the 8K timing
panels. The initial screening flag was replaced by named profiles.
For a fresh build from the Small fixture root use these substitutions
on the existing host and CUDA commands from the previous section.

```bash
# Choose one matching pair. Exact control uses maya1/nv.so and unset MAYA_TC.
export MAYA_TC=maya-nvfp4-residual-f32-v1
extra=-DIFN_SMALL_MAYA_RESIDUAL
# For plain instead use MAYA_TC=maya-nvfp4-f16-f32-v1 and extra=''
window=-DIFN_SMALL_MACRO_PROMPT
ln -s "$RAW/small-avx2.o" small-avx2.o
sed "s/-DIFN_SMALL_WIDE_PROMPT/$window/" "$RAW/layerhost.sh" | bash
sed "s@/nvcc @/nvcc $window -DIFN_SMALL_MAYA_TC $extra -DIFN_SMALL_PROMPT_WAVES=24 @;s/-o nv.so/-lcublas -o nv.so/" \
    "$RAW/expertch/nv.lib.sh" | bash
export HOST=$PWD/layerhost.so CUDA=$PWD/nv.so
LENGTH=8192 REPEAT=7 OUT=$PWD/trial bash tools/benchmark_small_campaign.sh extended
python3 -B tools/benchmark_small_campaign.py summarize trial/long8192/generation.json
SUITE=held OUT=$PWD/candidate bash tools/benchmark_small_campaign.sh tc-panel
SUITE=held MAYA_TC= CUDA=$RAW/maya1/nv.so OUT=$PWD/reference bash tools/benchmark_small_campaign.sh tc-panel
python3 -B tools/compare_small_tc.py reference/panel candidate/panel
```

The driver checks the loaded library, limb count, host/device sweep
width and the expected 40 × 8 expert picks per prompt token.
Keep the same sweep geometry for comparisons. Earlier captures have
the window in build scripts and observed per-device window counts.
Current TC results include `expert_window_rows` explicitly. Trace
capture writes raw logits and routing in the private run directory.
Exclude trace and profiler runs from rates.

### 8,192-token C prefill on core-1

Full prompt to first prediction, one initial run then six fresh
prefills reusing only expert residency. Medians and warm ranges below.
Independent campaigns, without an interleaved speedup confidence
interval across numerical profiles. Model loading is excluded.

| Profile, 2,048-row window | First tok/s | Warm tok/s [range] | Median warm TTFT s | Peak MiB 0 / 1 | Median expert upload GiB |
|---|---:|---:|---:|---:|---:|
| Exact Maya port | 116.64 | 175.46 [175.38, 175.60] | 46.688 | 89526 / 89298 | 266.62 |
| Plain | 113.78 | 194.81 [192.26, 195.20] | 42.052 | 89534 / 89290 | 266.67 |
| Residual | 115.03 | 192.92 [189.75, 193.49] | 42.462 | 89552 / 89298 | 266.98 |

Each profile repeated its own full logit digest and predicted token 9.
The digests differ across profiles. Plain with `IFN_SMALL_PASS_4K`
on both builds took 74.37 s initially, then 41.12 and 40.43 s
(199.22 and 202.63 tok/s). Its hash changed again. The 4K run is a
screen only. No tail latency or generation quality inference.

### What changed on the GPU

Warm Nsight Systems replays, `maya1/ns.json` and `tc3/ns.json`.
Both match their respective uninstrumented full logit hashes.

| Seconds in mutually exclusive intervals | Exact | Plain |
|---|---:|---:|
| Kernel only | 27.513 | 21.930 |
| Copy only | 8.087 | 8.753 |
| Both | 1.852 | 0.789 |
| Neither | 10.678 | 11.631 |

The plain build dispatched 1,572,864 and 1,048,576 NVFP4 selections
on GPU 0 and GPU 1. Of 77,896 projection calls, 77,888 SM120 MMA
launches accounted for 1.167 s. Unpacking took 3.712 s, MXFP8
projections 5.545 s, dense tiles 4.844 s. These are cumulative
durations already included in the table. Both devices had zero
simultaneous activity. No hardware tensor utilization percentage
is inferred. The 20.38 s of copy-only and neither intervals alone
exceed the 16.38 s budget for 500 tok/s. Removing GEMMs cannot close
this gap. Prioritize asynchronous transfer and scheduling across
both devices before further GEMM tuning.

### Numerical evidence and disposition

One next-token distribution after each actual prefill. Reference and
both profiles repeated the 2K input three times and the 512-token
held-out inputs twice. Captures had stable route and logit hashes
within each configuration. All first predictions agreed. Count a
changed pick as a reference expert absent from the candidate's top
eight at the same layer and input position. KL is computed over the
full next-token vocabulary in nats, reference to trial.

| Input | Plain pick overlap | Residual pick overlap | Plain KL | Residual KL |
|---|---:|---:|---:|---:|
| C, 2,048 | 83.3022% | 96.9694% | 1.34e-7 | 3.65e-8 |
| Hungarian, 512 | 94.2017% | 99.9934% | 1.19e-6 | 6.76e-11 |
| Math, 512 | 92.9749% | 100% | 5.21e-7 | 2.04e-14 |
| Extraction, 512 | 85.6410% | 100% | 1.44e-5 | 1.19e-12 |
| Legal, 512 | 88.7792% | 99.9873% | 2.82e-4 | 4.83e-10 |

On the four held-out templates, residual changed 38 of 786,432
selections versus 75,504 for plain. The worst absolute logit difference
was 0.02056 for residual and 2.48809 for plain. On the 2K C input the
first route difference moved from layer 2 to layer 20, zero-based.
The residual profile still differed by up to 0.60224 on an individual
logit there. The low KL on a confident prediction does not establish
long-generation quality. The 8K C input was checked for top-1 and
repeatability only. Keep the residual variant as the experimental
candidate. The 0.41 s warm median cost on 8K is small relative to
the improvement in routing agreement on these inputs. Do not select
either profile implicitly. End-to-end continuation, longer held-out
contexts, batched and speculative execution remain unqualified.

## Striped expert prefill across both RTX GPUs

**Question.** Does the overlap in the [isolated placement replay](inkling2-small-streaming.md#split-expert-placement-on-the-captured-8k-prompts)
survive in a real forward pass? The earlier residual tensor-core
profile still serialized the two cards. Inspired by the per-layer
expert split in [Maya's Small implementation](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f398b73/src/ik2/ik2_main.cu),
this trial assigns even IDs to GPU 0 and odd IDs to GPU 1. No upstream
source was copied for this scheduling experiment.

The [fixture](../../experimental/small/cuda/inkling2_small_cuda_ep.cuh) keeps attention,
convolution, routing and sequence state on the original 24/24 split.
The peer receives the normalized rows and route packets once per
window. Each device launches independent refill waves. After projection
the peer packs its contributions into retired gate/up scratch. The owner
reuses its own scratch to receive them, scatters into the original slots
and performs the usual rank-ordered FP32 reduction. No partial sums
cross devices. Stream drains protect the lifetime of the borrowed
buffers. The fixture reserves both devices for a single request.

Serial staging issues both GPUs' uploads from the calling thread.
Parallel staging adds one upload worker only when **every** expert in
the current window is already backed by host RAM. The loader serializes
view resolution, both workers join before eviction of host backing,
and the host LRU follows the original pick order. A RAM miss falls
back to the ordered reader. The device caches still use LRU by default.
The driver only admits this experiment for one long prefill ending
with the first prediction. No change to Mini, the installed ABI,
decode placement, MTP or serving.

### FP32 placement check

The 2,048-token C input in `$RAW/stripe{1,2}/screen` produced the same
prediction and complete logit SHA-256 as the FP32 control
`be2798719c2590bf9c6ec548b339b2eb998074a23ac52b99dfdf101f3522a820`
on all six requests. Each process paid for 237.98 GiB of expert
uploads per request. Warm throughput includes the head and first
prediction. Two repeats per process make these screening data only.

| Placement | First request tok/s | Warm tok/s | Median warm TTFT |
|---|---:|---:|---:|
| Layer split, earlier maya1 | 51.44 | 115.49 | 17.735 s |
| Striped, serial uploads | 47.16 | 106.27 | 19.272 s |
| Striped, parallel warm uploads | 47.43 | 133.79 | 15.309 s |

The serial variant regressed. Splitting compute alone does not
justify the peer copies. The parallel variant warrants a longer test.
The cold process here has empty application caches. Linux may serve
the checkpoint from page cache.

### Residual profile trace

On core-1, `$RAW/stripe3/ns.json` covers an 8,192-token C prompt.
The warm Nsight Systems replay took 37.792 s. GPU 0 was active for
17.721 s and GPU 1 for 18.495 s. Both were active for 9.017 s,
counting kernels and copies. The disjoint intervals were 17.295 s
kernel only, 8.445 s copy only, 1.460 s overlapping kernels and copies,
and 10.592 s neither. Of the latter, 8.115 s was outside traced CUDA
runtime calls. This does not identify a CPU function.

CUPTI recorded 304,344,073,344 bytes H2D, 15,278,028,264 D2H and
36,594,393,480 peer. The two devices projected 1,314,886 and 1,306,554
NVFP4 picks. They received 133.484 and 133.492 GiB of expert payload.
The aggregate MXFP8 linear, dense tile and NVFP4 unpack kernel durations
were 5.340, 4.844 and 3.776 s. They overlap other work. No hardware
tensor utilization percentage is inferred. Even with free kernels the
copy-only and inactive intervals in this schedule total 19.04 s, above
the 16.384 s budget for 500 tok/s. The trace is diagnostic and excluded
from the uninstrumented timing panel.

### Placement reversal

`d877bf3` supplies the placement fixture. `408e3fc` checks matching
controls. Build the residual profile as above with the additional
NVCC define `-DIFN_SMALL_PROMPT_EP` in **all** arms. Use the same
host library, 2,048-row expert windows, 24-expert refill threshold,
unaltered weights and FP32 KV. Each process starts with empty
application caches and runs one 8,192-token C prompt seven times.
Every request uses fresh sequence state. No prefix reuse. The table
shows cold throughput followed by the median and range of six warm
runs. Rates divide input length by time through the first prediction.
VRAM is the maximum sampled device usage in MiB at 500 ms intervals.

| Placement | Cold tok/s | Warm tok/s [min, max] | Warm median TTFT | GPU0 / GPU1 MiB |
|---|---:|---:|---:|---:|
| Layer split | 109.27 | 192.86 [190.49, 193.03] | 42.477 s | 89552 / 89298 |
| Striped parallel | 121.65 | 228.23 [226.61, 228.83] | 35.893 s | 89116 / 89296 |
| Layer split | 117.02 | 193.27 [192.78, 193.35] | 42.386 s | 89552 / 89298 |

Relative to each control, warm speed ratios were 1.1834 and 1.1809.
Paired bootstrap 95% intervals over repetition positions were
[1.1779, 1.1925] and [1.1777, 1.1822]. They describe timing noise
on this input only. These runs do not establish p99 or decode
performance. All 21 next-token predictions were 9 and all full
logit digests matched the earlier residual control
`99be695e5f6d621c90c2482a95b4f731e870bf96e8e3ee7a2eb99bd015a7d1a8`.
This agreement is within the experimental profile. Its differences
from FP32 remain as recorded above.

Raw data in `$RAW/stripe4/{before,trial,after}` includes generation
records, commands, binary hashes and GPU telemetry. The dual-device
[synthetic projection test](../../test/inkling2_small_cuda_ep.py)
from `4ef0440` exercised both layer formats, both owners, all-local,
all-remote and mixed inputs, 129 rows, repeat use and recovery from
an injected refill error. The initial single-device wrapper hid GPU 1
and failed setup. The corrected `stripe4/memcheck.sh` preflighted
each UUID and ran the test with both devices visible. Compute Sanitizer
memcheck reported zero errors for each of the exact and residual
libraries. This covers the synthetic fixture, not a full checkpoint
under memcheck.

```bash
unset PROMPT_EP PROMPT_SCAN
for arm in before trial after; do
    unset PROMPT_EP
    if [[ $arm = trial ]]; then export PROMPT_EP=parallel; fi
    LENGTH=8192 REPEAT=7 OUT="$PWD/$arm" bash tools/benchmark_small_campaign.sh extended
done
python3 -B tools/benchmark_small_campaign.py compare-prefill --prompt-ep parallel \
    {before,trial,after}/long8192/generation.json
compute-sanitizer --tool memcheck --error-exitcode 7 python3 -B test/inkling2_small_cuda_ep.py "$CUDA"
```

## Depth and normalization shadow

The [callback trace](inkling2-small-profiling.md#where-the-striped-8k-pass-stalls)
placed 5.94 seconds of GPU idle time before attention and expert callbacks.
Test whether their frame inputs can be prepared in CUDA without changing
the reference reductions. Commit `6192fcd` adds a qualification-only
[CUDA probe](../../experimental/small/cuda/inkling2_small_cuda_frame.cu) and
[bitwise comparator](../../test/inkling2_small_frame_shadow.h).
The original CPU preparation still feeds every forward pass.

The probe transposes 32 rows at a time. Adjacent threads handle
independent rows while each thread sums all 4,608 channels in the
original order, with multiply-add contraction disabled. Float scores
for at most nine depth entries per row and branch return to host libm
for softmax. This preserves the CPU exponential and reduction order.
The CUDA probe then mixes depth entries and applies the final RMS
normalization and BF16 gain. Only the small softmax travels off device
within that timed segment. A native CUDA exponential would require a
new comparison.

For each window compare 64 attention input vectors per token across
the 48 layers (three inputs at each of eight dynamic layers), 48 MLP
input vectors, 48 outgoing attention residuals and eight newly archived
normalized vectors. Every output uses byte comparison against the same
C functions as the reference. Each 2,048-token pass therefore checks
1,585,446,912 float values. Incoming history is reloaded from the
reference at every window. These checks cover arithmetic on real
inputs. They do not prove a persistent device history implementation.

### Reproduce the shadow

Use the same reserved devices and campaign environment as the
[striped run](#placement-reversal). Prepare a private fixture directory
with the same checkout and prepared inputs. Use an absolute library
search path for the probe. The CUDA library selected by `CUDA` remains
the existing expert and attention fixture.

```bash
ln -s "$RAW/small-avx2.o" small-avx2.o
nvcc -DIFN_SMALL_MACRO_PROMPT -std=c++20 -O3 --Werror all-warnings \
    --fmad=false -arch=sm_120a -Xcompiler=-fPIC -shared -Itest \
    test/inkling2_small_cuda_frame.cu -o frame.so
sed "s/^cc /cc -DIFN_SMALL_FRAME_SHADOW /;s|-lm -o|-L. -l:frame.so -Wl,-rpath,$PWD -lm -o|" \
    "$RAW/stripe4/host.sh" | bash
export HOST=$PWD/layerhost.so
compute-sanitizer --tool memcheck --error-exitcode 7 \
    python3 -B test/inkling2_small_cuda_frame.py "$HOST"
export PROMPT_EP=parallel PROMPT_SCAN=1 PROMPT_PIN_AFTER_MIB=157696
# Exact expert arithmetic
unset MAYA_TC
CUDA="$RAW/stripe2/nv.so" LENGTH=2048 REPEAT=3 OUT=$PWD/exact \
    bash tools/benchmark_small_campaign.sh extended >exact.log 2>&1
# Experimental residual arithmetic
export MAYA_TC=maya-nvfp4-residual-f32-v1 CUDA="$RAW/stripe4/nv.so"
LENGTH=8192 REPEAT=3 OUT=$PWD/residual \
    bash tools/benchmark_small_campaign.sh extended >residual.log 2>&1
```

The diagnostic log records layer, MLP flag, row count, depth query
branches and seconds per call. Check every layer and phase in order.
Each log line precedes the comparison, so also require a successful
process exit and the matching complete generation report. Only
`frame2` and later contain the explicit `frame_shadow` report flag.
The campaign analyzer refuses timing summaries of marked runs.

### Frame qualification on core-1

Each row below represents three independent prefills of the same C
input with a fresh sequence. Every layer comparison passed and the
first predicted token was 9 each time. The complete logit SHA-256
matched its corresponding unmodified reference on each repetition.
The two numerical profiles retain distinct logits.

| Raw directory | Expert profile | Prompt | Comparisons per pass | Timed segment per pass, ms |
|---|---|---:|---:|---|
| frame1 | Residual | 2,048 | 96 | 100.64, 99.55, 99.47 |
| frame2 | Exact | 2,048 | 96 | 100.54, 99.51, 99.40 |
| frame3 | Residual | 8,192 | 384 | 401.13, 400.12, 398.56 |

Under `$RAW`, each directory contains `run.sh`, `screen.log` and
`screen/long<N>/generation.json`. The control reports are
`tc5/tc/long2048`, `stripe2/screen/long2048` and
`pinstripe1/trial/long8192`, respectively. The 8K run exercised four
windows per layer. Across nine passes, 28,538,044,416 FP32 values
matched bit for bit. These are repeated elements, not independent
samples of accuracy. The initial frame1 run preceded the diagnostic
report tag and synthetic harness. The comparison arithmetic was the same.
The [synthetic test](../../test/inkling2_small_cuda_frame.py) also
passed with 33 rows across all layers, an invalid gain followed by
recovery and zero Compute Sanitizer memcheck errors (`frame2/check.log`).

Timing starts after uploading source frames, weights and post-attention
rows. It includes the transpose, RMS and dot products, host softmax
round trip, depth mixing, final normalization and output layout.
Allocation, source uploads, validation-only exports, result download,
CPU comparison and integration with attention and experts are excluded.
The 0.40 s at 8K cannot be subtracted from the earlier 5.94 s gap to
predict a speedup. Shadow execution deliberately adds copies and runs
both implementations.

**Architecture decision for review.** The next experiment would keep
live hidden and archived normalized rows on the GPU owning each stage,
with no device frame sharing across requests. At the 24/24 handoff
transfer only the hidden row and four completed blocks. A full nine-row
FP32 frame costs 162 KiB per position, 1,296 MiB at 8K and 5,184 MiB
at 32K before scratch. Charge the allocation against the existing
reserve and preserve the host path when capacity is insufficient.
Replace diagnostic allocations with bounded stage scratch. Keep the
host softmax until an alternative passes exact arithmetic checks.
Require whole-stage equivalence across the handoff, final head, odd
tails and MTP taps before testing any serving changes.

### Resident frame fixture

Commit `938a977` tests whether keeping the depth history on the owning
device reduces the gaps [seen in the striped profile](inkling2-small-profiling.md#where-the-striped-8k-pass-stalls).
Only the Small long-prompt test host opts in. Mini, decode, MTP and the
public provider are unchanged. The FP32 expert control and the opt-in
Maya-style residual expert profile each retain their own logit baseline.

The [host adapter](../../experimental/small/host/inkling2_small_resident.h) feeds the same
attention tiles and expert windows as the reference. [Device storage](../../experimental/small/cuda/inkling2_small_resident.cuh)
is private to one predicting prompt. It holds normalized blocks and
one raw hidden row in channel-major order per window. At layer 24 one
peer copy per window moves four archived blocks plus the hidden row.
At 8,192 positions this requests 720 MiB in four copies. The old host
handoff visited each position separately. The physical PCIe path is
not inferred from the CUDA copy API.

The first GPU reserves 720 MiB of history and the second 1,296 MiB at
8K. Each has another 216.36 MiB of scratch for the 2,048-row build.
The host retains the existing scratch and adds up to 108 MiB of
attention staging. The allocation is per prediction and included in
TTFT. Allocation failure fails the experimental request. The original
host implementation remains selectable by using the control build.

The current adapter still sends attention inputs, convolution outputs
and expert inputs through the host callbacks. It also retains host
libm for the small depth softmax. This isolates persistent frame
ownership from changes to the projection kernels or their numerics.

#### Reproduce the resident trials

Use the [striped environment](#placement-reversal), the same prepared
development prompt and a separate directory for each host build.
The host and CUDA frame fixture must agree on the window and context
limits. For the oracle build set `CHECK=-DIFN_SMALL_FRAME_CHECK`.
For timing set `CHECK=`. The benchmark summarizer rejects oracle runs.

```bash
ln -s "$RAW/small-avx2.o" small-avx2.o
nvcc -DIFN_SMALL_LONG_PROMPT -DIFN_SMALL_RESIDENT_FRAMES -DIFN_SMALL_MACRO_PROMPT \
    -std=c++20 -O3 --Werror all-warnings --fmad=false -arch=sm_120a \
    -Xcompiler=-fPIC -shared -Itest test/inkling2_small_cuda_frame.cu -o frame.so
sed "s/^cc /cc -DIFN_SMALL_RESIDENT_FRAMES $CHECK /;s|-lm -o|-L. -l:frame.so -Wl,-rpath,$PWD -lm -o|" \
    "$RAW/stripe4/host.sh" | bash
export HOST=$PWD/layerhost.so
export PROMPT_EP=parallel PROMPT_SCAN=1 PROMPT_PIN_AFTER_MIB=157696
# Checked build only
unset MAYA_TC
CUDA="$RAW/stripe2/nv.so" LENGTH=2048 REPEAT=3 OUT=$PWD/exact \
    bash tools/benchmark_small_campaign.sh extended
export MAYA_TC=maya-nvfp4-residual-f32-v1 CUDA="$RAW/stripe4/nv.so"
LENGTH=2048 REPEAT=3 OUT=$PWD/checked bash tools/benchmark_small_campaign.sh extended
# Timing build in its own directory with the same environment
for arm in before trial after; do
    export HOST="$RAW/stripe4/layerhost.so"
    if [[ $arm = trial ]]; then export HOST=$PWD/layerhost.so; fi
    LENGTH=8192 REPEAT=7 OUT=$PWD/$arm bash tools/benchmark_small_campaign.sh extended
done
python3 -B tools/benchmark_small_campaign.py compare-prefill --resident-frames \
    {before,trial,after}/long8192/generation.json
```

The checked build independently maintains the CPU frame for every
position. It compares all attention inputs, all expert inputs, and
the outgoing hidden and archived vectors at every layer byte for byte.
On core-1 all three 2,048-token exact runs matched the full logit digest
from `stripe2/screen`. All three experimental residual runs matched
`tc5/tc`. Both ran without host handoff callbacks. The raw artifacts
are in `resident1/{exact,checked}`. The actual run used an origin-relative
linker path. An earlier setup attempt used an unsupported repeat count
and produced no samples.

#### Resident frame results on core-1

`resident2/{before,trial,after}` contains the 8,192-token C prompt
reversal. Prefix reuse was disabled. The first prediction starts with
empty expert caches. Report the other six as the warm distribution.

| Frame owner | First tok/s | Warm median [min, max] tok/s | Warm TTFT median s | Peak MiB GPU0 / GPU1 | Warm expert uploads GiB |
|---|---:|---:|---:|---:|---:|
| Host before | 125.28 | 277.06 [270.12, 278.87] | 29.568 | 89394 / 89300 | 117.302 |
| Device | 132.52 | 315.80 [308.37, 320.82] | 25.941 | 90332 / 89296 | 119.207 |
| Host after | 119.89 | 274.12 [270.34, 277.85] | 29.884 | 89394 / 89294 | 117.302 |

Warm throughput ratios were 1.140 and 1.152 with paired bootstrap
95% intervals of [1.123, 1.163] and [1.129, 1.168]. The trial transferred
1.905 GiB more expert weights per warm request at the same configured
budgets. The gain includes changed cache pressure, CPU work, transfers
and synchronization. Process storage reads varied substantially on the
first request. One first request per arm is insufficient for cold or
tail claims. All 21 predictions returned token 9 and full logit SHA-256
`99be695e5f6d621c90c2482a95b4f731e870bf96e8e3ee7a2eb99bd015a7d1a8`.
This establishes agreement within the experimental residual profile.

Under the dual-GPU reservation, guard each UUID individually with
`tools/run_cuda_smoke.py` and `/bin/true`, then with both visible run
`compute-sanitizer --tool memcheck --error-exitcode 7 python3 -B test/inkling2_small_cuda_frame.py ./frame.so --resident`.
An initial single-device wrapper hid GPU1 and failed at allocation.
The dual-device retry in `resident2/resident-pair.log` matched all
synthetic projections and the final frame across 33 versus 31+2 rows
and reported zero errors. This check covers the frame kernels only.

Retain the opt-in fixture for profiling. The host callback boundaries
still move full activation matrices. Measure these costs and the
expert critical path on a longer prompt before changing interfaces.

### Extended resident frame screen

Use `f36ad09` in a fresh directory with the [campaign environment](inkling2-small-results.md#reproduction).
The [8K fixture](#reproduce-the-resident-trials) needs
`-DIFN_SMALL_EXTENDED_PROMPT` on all three builds. Keep the 2,048-row
expert window and 32-row attention tile. Link `dev` to
`$RAW/extended/dev`. The control and experimental hosts use the same
attention and expert library. The exact build scripts are in
`$RAW/resident3/{run,build,control,host}.sh`.

```bash
export CUDA=$PWD/nv.so MAYA_TC=maya-nvfp4-residual-f32-v1
export PROMPT_EP=parallel PROMPT_SCAN=1 PROMPT_PIN_AFTER_MIB=157696
export HOST=$PWD/control.so
LENGTH=21800 REPEAT=3 OUT=$PWD/before bash tools/benchmark_small_campaign.sh extended
export HOST=$PWD/layerhost.so
LENGTH=21800 REPEAT=3 OUT=$PWD/trial bash tools/benchmark_small_campaign.sh extended
```

All six requests used the exact 21,800 C token IDs in `longq1/out`
with new sequence state, no prefix reuse, and one greedy output.
The first request includes an empty expert cache. The other two
retain weights. Process and checkpoint initialization precede TTFT.

| Host | First TTFT s | Repeat TTFT s | First tok/s | Repeat tok/s | Peak GPU0 / GPU1 MiB |
|---|---:|---|---:|---|---|
| Host history | 127.389 | 87.150 / 86.966 | 171.13 | 250.14 / 250.67 | 90,878 / 89,298 |
| GPU history | 116.389 | 76.646 / 76.445 | 187.30 | 284.42 / 285.17 | 90,870 / 89,292 |

All predictions returned token 150497 and SHA-256
`a7a0fe6a9b1690775b4ac0e65cb391995d7f7eb43468d41c49eab869a53875ab`
over the full logits. The original FP32 profile picked the same token
with a different digest. This exercise covers the dynamic attention
transition beyond 8,192 positions, ten full windows and a 1,320-row
tail. It does not qualify subsequent decode.

Warm throughput improved 13.7% in this two-arm screen. It is supporting
evidence for the 8K reversal, with too few observations for tail claims.
Warm expert uploads rose from 138.19 to 143.57 GiB as history competed
for VRAM. Pinned host memory peaked at 59.98 GiB in both arms. First
process storage reads were 145,978,740,736 and 187,049,869,312 bytes.
Repeat reads stayed below 8 MiB. The persistent gap against
[Maya §6.1](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/docs/INKLING2.md#61-measured)
cannot be explained by cold storage reads alone. Maya uses UD-Q4_K_XL,
FP16 KV and pinned experts. Its exact input IDs and cache state are unknown.

## Reusing values across query heads

The [21.8K resident trace](inkling2-small-profiling.md#21800-positions-with-resident-frames)
put 17.943 cumulative seconds in attention state alone. Small has six
query heads per KV head. For a fixed position, all six share a causal
interval. The opt-in fixture at `f1e0ad5` materializes the same normalized
scores in existing scratch and gives one thread the independent sums
for the same channel of multiple heads. This reuses each value load.
Every sum still visits keys in causal order with FP32 KV and separate
multiply and add. The extra kernel launch allows a different grid
from softmax. This path requires contiguous multi-row prompt KV and
never handles scalar decode or independent paired requests.

Run the [attention fixture](../../test/inkling2_small_attention_bench.cu)
as in [the tiled score experiment](#reuse-keys-across-prompt-rows).
See `$RAW/value1/run.sh` and the generated `v*.sh` compile commands.
Use `qtile/tile4.sh` for the control. Add
`-DIFN_SMALL_VALUE_HEADS=N` for the trial, with N in 1, 2, 3, 6.
N=1 isolates the separate pass without cross-head reuse. All builds
used the same reserved RTX GPU. Three warm-ups, twelve samples per
shape. Median CUDA event milliseconds per 32 positions below.

| Scope and end | Control | 1 | 2 | 3 | 6 | Control |
|---|---:|---:|---:|---:|---:|---:|
| Local 1,024 | 0.2750 | 0.2130 | 0.1935 | 0.2140 | 0.2345 | 0.2745 |
| Global 8,192 | 2.0639 | 1.4822 | 1.3230 | 1.4664 | 1.6364 | 2.0690 |
| Global 21,800 | 5.9448 | 5.4180 | 5.2746 | 6.5556 | 6.6371 | 5.9648 |
| Global 32,768 | 9.7536 | 8.5955 | 8.3840 | 10.3352 | 10.5252 | 9.7751 |

Every timed and warm-up call matched the scalar output bytes across
28 shapes per build. The separate pass accounts for much of the gain.
Two heads improved every full tile that entered the new path. Three
and six regressed long global tiles. Discard both wider variants for
the full-model trial. The seven-row local tail favored one head by
0.0016 ms over two. Keep a single setting for now.

### Two-head full-model reversal

At `f1e0ad5`, use the same `resident2` host, devices, dev input and
[resident timing environment](#reproduce-the-resident-trials).
The Small attention fixture was the only source change. See
`$RAW/value2/{run,build}.sh` and `mem.log`. Under the reservation,
the single-device scalar-comparison fixture `value1/v2` passed
Compute Sanitizer memcheck with zero errors.

```bash
sed 's@/nvcc @/nvcc -DIFN_SMALL_VALUE_HEADS=2 @' "$RAW/stripe4/build.sh" >build.sh
bash build.sh
export HOST="$RAW/resident2/layerhost.so" MAYA_TC=maya-nvfp4-residual-f32-v1
export PROMPT_EP=parallel PROMPT_SCAN=1 PROMPT_PIN_AFTER_MIB=157696
for arm in before trial after; do
    export CUDA="$RAW/stripe4/nv.so"
    if [[ $arm = trial ]]; then export CUDA=$PWD/nv.so; fi
    LENGTH=8192 REPEAT=7 OUT=$PWD/$arm bash tools/benchmark_small_campaign.sh extended
done
python3 -B tools/benchmark_small_campaign.py compare-prefill {before,trial,after}/long8192/generation.json
```

| Arm | First tok/s | Warm median [min, max] tok/s | Warm TTFT median s | Peak MiB GPU0 / GPU1 |
|---|---:|---:|---:|---:|
| Original | 129.06 | 317.71 [310.57, 322.94] | 25.785 | 90,332 / 89,298 |
| Two heads | 133.23 | 325.04 [316.40, 328.44] | 25.203 | 90,332 / 89,296 |
| Original | 136.46 | 315.01 [308.46, 317.39] | 26.005 | 90,332 / 89,284 |

The 21 first predictions and complete logit hashes matched the
[resident control](#resident-frame-results-on-core-1). Each arm
uploaded a median 119.207 GiB of expert weights per warm request.
Warm throughput improved 2.31% and 3.18% against neighboring controls,
with paired bootstrap 95% intervals of 1.92–2.77% and 2.30–4.89%.
There is no clear cold gain. The six warm samples per arm establish
no tail latency bound. Retain the two-head option for further evaluation
without changing defaults. Dense projections and expert execution still
dominate enough time to preclude the target from this change alone.

## Split-K dense tensor-core profile

The [21.8K trace](inkling2-small-profiling.md#21800-positions-with-resident-frames)
spent 12.99 cumulative device seconds in the dense tile kernel and
3.62 s in smaller BF16 projections. A large reduction in that work
would help, though even eliminating all of it cannot reach 500 tok/s
alone. Test whether a wider GEMM can share weight reads without rounding
every FP32 activation to a single BF16 value.

At `f4d29d0` the [experimental dense helper](../../experimental/small/cuda/inkling2_small_dense_tc.cuh)
takes the same checkpoint BF16 matrices. For each FP32 activation it
extracts a BF16 value by rounding toward zero, subtracts it and repeats
twice. This covers the 24 significand bits when all three pieces are
representable. Very small residuals may underflow. One strided batched
GEMM computes 32 independent K slices with three times the original
token columns and FP32 accumulation. The join adds small components
first, then reduces the 32 partial results in a balanced tree.
This is a different numerical profile. It uses no copied model code.

Only projections with at least 768 output rows and 16 prompt positions
use the experiment. Dense tiles remain 32 positions wide, or 96 GEMM
columns. The small tap and sink projections, short tails, scalar decode
and paired decode use their original math. The private fixture allocates
one cuBLAS handle on each sequence stream and 73.125 MiB per device
for operands and partial products, excluding cuBLAS workspace. Neither
the default Small fixture nor Mini needs this allocation.

### Operator screen

See `dense1` through `dense3` under the raw root. An initial one-product
version and shorter split sweeps showed elevated error. A repeat check
failed on the initial 16-part build. The synthetic harness had launched
copies on the default stream before a nonblocking compute stream.
The rerun enqueues both uploads on the compute stream. Exclude the
early timings. The corrected 16-part screen still gave 3.00e-7
relative L2 for 6,144 input columns and 32 positions, above the
2.44e-7 control. Retain the 32-part variant for full-model tests.

Build the [fixture](../../test/inkling2_small_dense_bench.cu) on a reserved
RTX with `qtile/tile4.sh` as follows. Its historical `dense3` build
selected 32 using a define, now fixed in the profile. Run under the
single-device smoke wrapper from the campaign. CUDA events include
operand splitting, GEMM and reduction. Three warm-ups precede twelve
samples per arm. Each output must repeat, and control outputs must agree
before and after the trial. A host FP64 dot checks 32 evenly spaced
output channels at every position. The screen rejects nonfinite or
relative L2 errors at or above 1e-5. This is a new synthetic diagnostic
only. Existing model checks and thresholds are unchanged.

```bash
sed 's@/nvcc @/nvcc -DIFN_SMALL_DENSE_TC @;s/tile4/dense/;s/attention_bench/dense_bench/;s/-o dense/-lcublas -o dense/' \
    "$RAW/qtile/tile4.sh" >build.sh
bash build.sh
guard ./dense
guard compute-sanitizer --tool memcheck --error-exitcode 7 ./dense
```

Median microseconds and relative L2 against the sampled FP64 reference.
The 32-part fixture passed Compute Sanitizer memcheck (`dense4/mem.log`).

| Tokens | Output × input | Control | Trial | Control | Control L2 | Trial L2 |
|---:|---|---:|---:|---:|---:|---:|
| 16 | 768 × 4608 | 26.98 | 16.38 | 27.54 | 2.38e-7 | 1.28e-7 |
| 16 | 1024 × 4608 | 27.74 | 18.90 | 27.09 | 2.22e-7 | 1.26e-7 |
| 16 | 6144 × 4608 | 42.46 | 44.58 | 42.46 | 2.20e-7 | 1.29e-7 |
| 16 | 4608 × 6144 | 44.94 | 36.32 | 44.80 | 2.44e-7 | 1.52e-7 |
| 32 | 768 × 4608 | 27.73 | 20.00 | 27.92 | 2.38e-7 | 1.30e-7 |
| 32 | 1024 × 4608 | 28.05 | 21.46 | 28.16 | 2.29e-7 | 1.26e-7 |
| 32 | 6144 × 4608 | 85.42 | 76.46 | 85.44 | 2.23e-7 | 1.25e-7 |
| 32 | 4608 × 6144 | 92.26 | 57.57 | 92.27 | 2.44e-7 | 1.54e-7 |

### Full-model numerical comparison

Use the [grouped value environment](#two-head-full-model-reversal)
and `$RAW/dense4/run.sh`. Both arms retain two-head attention and
residual expert execution. They differ in dense math only. The profile
requires both the named CLI opt-in and a matching CUDA library.
The report records `dense_profile=bf16x3-k32-f32-v1`. The unmodified
exact comparison command still rejects different profiles.

```bash
sed 's@/nvcc @/nvcc -DIFN_SMALL_DENSE_TC @' "$RAW/value2/build.sh" >build.sh
bash build.sh
ln -s "$RAW/ep4/held" held
SUITE=held CUDA="$RAW/value2/nv.so" OUT=$PWD/control bash tools/benchmark_small_campaign.sh tc-panel
SUITE=held CUDA=$PWD/nv.so DENSE_TC=1 OUT=$PWD/trial bash tools/benchmark_small_campaign.sh tc-panel
python3 -B tools/compare_small_tc.py control/panel trial/panel
```

Each of the four 512-token inputs ran twice from new sequence state.
All repeated logit hashes and route packets were stable within profile.
Across profiles, every selected expert set matched (786,432 selections)
and the five leading token IDs per prompt had the same order. Maximum
absolute logit changes were 4.30e-5 for Hungarian, 1.41e-5 for math,
1.53e-5 for extraction and 1.14e-5 for legal retrieval. The trace
contains expert IDs, not routing coefficients. This checks only the
first prediction. It does not establish generation quality.

For the original FP32 comparison run `dense4/exact.sh` with
`MAYA_TC=`, `DENSE_TC=0`, `CUDA=$RAW/stripe2/nv.so`, `SUITE=held` and
`OUT=$PWD/exact`. Compare each profile to `exact/panel` using the same
trace tool. Across all three builds the five highest-scoring tokens
per prompt retained their order. Both residual variants differ from
FP32 on the same 13 Hungarian and 25 legal expert selections. Math and
extraction had identical expert sets across all three profiles.
Maximum absolute logit drift against FP32 was 0.02056 with standard
dense projections and 0.02057 with split-K. The route differences are
already present before changing dense execution.

### Split-K timing reversal

Use `$RAW/dense4/timing.sh` under the same reservation. With the
environment above run these uninstrumented builds on the development C
prompt. They use the same original checkpoint and identical cache budgets.

```bash
export MAYA_TC=maya-nvfp4-residual-f32-v1
for arm in pre dense post; do
    export CUDA="$RAW/value2/nv.so" DENSE_TC=0
    if [[ $arm = dense ]]; then export CUDA=$PWD/nv.so DENSE_TC=1; fi
    LENGTH=8192 REPEAT=7 OUT=$PWD/$arm bash tools/benchmark_small_campaign.sh extended
done
```

All 21 requests predicted token 9. Both controls reproduced the full
`99be695e…` digest. All seven experimental hashes were
`dbb6f8820080ea86aa3255f6b016331b7553bc88452f195bf0a59eb160d6e4d4`.
The launcher compares identical configuration except the declared dense
profile, checks the same prediction across arms and uses `summarize`
to require identical hashes within each arm. It then uses `reversal`
on throughput only. This experiment does not pass the cross-profile
exact logit gate.

| Arm | First tok/s | Warm median [min, max] tok/s | Warm TTFT median s | Peak MiB GPU0 / GPU1 | Warm uploads GiB |
|---|---:|---:|---:|---:|---:|
| Original dense | 124.96 | 323.65 [315.89, 325.15] | 25.311 | 90,332 / 89,300 | 119.207 |
| Split-K | 125.64 | 335.06 [326.34, 337.41] | 24.449 | 90,458 / 89,302 | 119.602 |
| Original dense | 130.76 | 324.31 [316.67, 328.40] | 25.260 | 90,332 / 89,304 | 119.207 |

The six warm observations per arm give 3.52% and 3.32% gains over the
neighboring controls. Paired bootstrap 95% intervals are 1.99–5.29%
and 1.66–4.90%. First-request results do not establish an improvement.
This is insufficient evidence for tail latency or multi-request claims.

### Long-prompt routing drift

The trial required 25 additional median expert misses. Replay all
three profiles at the same 8,192 input IDs under
`INKLEBERRY_SMALL_TRACE_PROMPT=1 LENGTH=8192 REPEAT=3` using
`$RAW/dense4/{capture,exact-long}.sh`. Each replay starts new sequence
state. Exclude all trace timings. Use the analyzer at `3e68876` to
compare `capture-{exact,pre,dense}` with the following commands.

```bash
for pair in exact-pre exact-dense pre-dense; do
    python3 -B tools/compare_small_tc.py "capture-${pair%-*}/long8192" \
        "capture-${pair#*-}/long8192" >"positions-$pair.json"
done
```

All nine requests agreed on the top five token IDs in order. Each
profile reproduced its own complete logit and route hashes. Both timed
variants matched their timing digests. The original FP32 profile
uses `stripe2/nv.so`. The two experimental variants retain residual
NVFP4 projection math, two-head value sharing and the original FP32 KV.
There are 3,145,728 selections per prompt. First switch means the first
difference in layer-major order with zero-based layer and position.

| Comparison | First switch | Changed selections | Overlap | Maximum absolute logit difference | Total variation of next-token probabilities |
|---|---|---:|---:|---:|---:|
| FP32 to residual | L1 position 7648, 222 → 359 | 427,824 | 86.3998% | 1.1624 | 7.22e-6 |
| FP32 to residual plus split-K | L1 position 7648, 222 → 359 | 427,815 | 86.4001% | 0.9993 | 1.92e-6 |
| Residual to residual plus split-K | L14 position 5600, 4 → 100 | 64,037 | 97.9643% | 0.5884 | 5.87e-6 |

The final comparison changed 1,572 selections in the first 5,120
positions and 62,465 in the remaining 3,072. Counting route changes
does not directly predict cache misses. Residency and expert union per
window also matter. The common winning token already had probability
above 0.99997 in both experimental runs. That makes this one prediction
a weak quality test even with small total variation.

**Decision.** Keep split-K diagnostic only. The 3% gain at 8K does
not justify default activation. A separate numerical investigation
should replay the earliest differing router inputs, compare margins
and expert outputs on identical hidden states and test more ambiguous
continuations. The large long-prompt drift already present in the
residual control remains unresolved. Wider tiles must also be compared
under the original arithmetic to isolate scheduling gains.

### Router replay at the first two switches

Use the diagnostic at `4b3ed88` on core-1 with the same three builds
and the 8,192-token C input above. The probe reads the actual FP32
router input immediately after device selection and before the
in-place expert step. It expands each of the 384 BF16 checkpoint
rows exactly, computes a dot product with Python double products and
`math.fsum`, then applies sigmoid and the FP32 correction bias in
double precision. These are replay margins between ranks eight and
nine. They are **not** device FP32 scores.

```bash
export INKLEBERRY_SMALL_TRACE_PROMPT=1
export INKLEBERRY_SMALL_ROUTE_PROBE=0:7648,1:7648,13:5600,14:5600
# Run each profile as in $RAW/router1/run.sh with LENGTH=8192 REPEAT=3.
for pair in exact-pre pre-dense; do
    python3 -B tools/compare_small_tc.py "${pair%-*}/long8192" \
        "${pair#*-}/long8192" >"$pair.json"
done
```

| First switch | Earlier profile, ranks 8/9 | Later profile, ranks 8/9 | Input RMS difference | Largest input difference |
|---|---|---|---:|---:|
| FP32 → residual, L1 at 7648 | 222/359, gap 2.875e-7 | 359/222, gap 2.367e-7 | 1.371e-6 | 7.212e-6 |
| Residual → split-K, L14 at 5600 | 4/100, gap 1.242e-9 | 100/4, gap 6.150e-8 | 4.959e-7 | 1.892e-6 |

The FP64 top eight agree with the device for each side of both
switches. FP32 and residual inputs at L0 position 7648 were identical.
Residual and split-K already differed at L13 position 5600 (RMS
4.455e-7) while selecting the same experts. The inputs alone suffice
to reverse both decisions. This explains the two first switches without
requiring an error in the selector. It does not establish that all
later changes are benign or isolate the first arithmetic difference.
Keep the FP32 oracle and exclude all probe runs from timing.

Each profile reproduced its previous route packets and logits byte
for byte across all three runs. The comparison also checks repeated
probe records, including IDs and coefficients, at the switch.
Raw files are under `$RAW/router1/{pre,dense,exact}/long8192`.

### Wider committed attention tiles

At `409b5a1`, add `-DIFN_SMALL_ATTENTION_TILE=128` to **both** the
host long-prefill fixture and its CUDA attention library. The driver
rejects mismatched builds and records the explicit tile size. The
2,048-row expert window, striped placement, FP32 history, causal mask
and head count stay fixed. A wider tile cuts the number of attention
callbacks for 8,192 rows from 12,288 to 3,072 across 48 layers. It also
widens the split-K GEMM. The score scratch grows by 144 MiB at 8,193
positions per sequence (rounded). The split-K build additionally
grows projection scratch by about 219 MiB. No change to Mini, the
default Small build or public API.

Reproduce on core-1 with `$RAW/width4/run.sh`. It builds the candidate
using `host.sh` and `build.sh` and uses `resident2/layerhost.so` and
`dense4/nv.so` for the two controls. The 8K C input, 24/24 split and
expert settings match the split-K trial above. Each request starts
new sequence history. Warm refers to the expert cache only.

- `width1/capture` reproduced the split-K control and `width3/capture`
  reproduced the FP32 control. All three route traces and complete
  logit arrays matched byte for byte per profile. The exploratory
  split-K build predates the tile metadata check.
- `width2/att.sh` and `width2/att.out` cover 28 local and global shapes
  through 32K with scalar byte comparisons, including partial tiles.
  These are attention tests. Full-model comparisons here only cover 8K.
- Exclude traces and the preliminary `width1/trial` from the reversal.
  The latter reached 361.47 warm tok/s with the same prediction hash.

| Attention rows | Cold tok/s | Warm tok/s median [range] | Warm median TTFT s | Peak MiB GPU 0 / 1 |
|---|---:|---:|---:|---:|
| 32 before | 132.62 | 333.24 [317.46, 334.54] | 24.583 | 90,458 / 89,302 |
| 128 | 138.42 | 361.03 [352.94, 362.04] | 22.691 | 90,834 / 89,300 |
| 32 after | 132.78 | 334.05 [331.34, 335.84] | 24.524 | 90,458 / 89,304 |

All 21 first predictions and complete logit hashes matched the prior
split-K run. Six warm observations per arm give 8.34% and 8.08%
gains. Paired bootstrap 95% intervals are 7.86–11.93% and 7.18–8.14%
respectively. Individual samples are in `width4/{pre,dense,post}`.
Keep 128 as an opt-in experimental tile for longer-prompt profiling.
The test cannot establish tail latency, decode speed or gains on
independent requests. The FP32 checks establish preservation on this
prompt only. The numerical gap between profiles remains.

### Wide tiles at 21,800 positions

On core-1, `$RAW/width5/run.sh` used the split-K residual profile from
`67eee67` with `IFN_SMALL_EXTENDED_PROMPT` on host and device. The
first 128-row trial **failed** the logit check. All three predictions
were token 150497, yet all three hashes started with `1c464a0a`
instead of `a4bf16ad`. Stop that reversal and exclude its 334.98 and
335.38 warm tok/s results. Unlike 8K, this input ends with 40 rows
after full tiles. The control calls the dense path on 32 and then
the short path on 8. The initial wider implementation submitted 40
together, changing the numerical dispatch.

`24b205e` schedules full wide tiles followed by the original 32-row
tail schedule in both host paths. Run `$RAW/width6/run.sh` to reuse
the identical CUDA binaries and opening control, rebuild just the
wide host driver and repeat the trial, closing control and profile.
All nine timed predictions and full logit digests now agree across
tile widths. This is a within-profile comparison, independent of
the outstanding FP32 versus tensor-core differences.

| Rows | First tok/s | Warm tok/s | Median warm TTFT s | Peak expert MiB 0 / 1 |
|---|---:|---|---:|---:|
| 32 before | 200.52 | 300.08, 306.39 | 71.90 | 72,533 / 74,512 |
| 128 corrected | 204.32 | 318.49, 332.05 | 67.05 | 71,952 / 73,931 |
| 32 after | 198.90 | 302.07, 306.28 | 71.67 | 72,533 / 74,512 |

Wide tiles improved the median of two warm observations by about
7% against both controls. This is a screen with insufficient samples
for a confidence interval or tail estimate. The free-space reserve
reduced expert residency by 581 MiB per device. Warm misses rose by
34 on each device per run, adding 1.135 GiB of expert uploads. No
prefix reuse. Timing runs generated one prediction and establish
neither decode performance nor full routing agreement at this length.

### Separate 4K expert staging screen

In `$RAW/pairw1`, apply `partition.patch` to `67eee67` and use
`run.sh`. With `IFN_SMALL_PASS_4K` on all three builds and
`IFN_SMALL_TC_PAIRED_WINDOWS` on the projection library, the fixture
gathered each NVFP4 expert once across 4,096 positions, retaining two
2,048-position GEMM partitions. This targets repeated weight expansion
without changing the original checkpoint. The three 8K runs matched
all route selections and logits against `width1/capture`. The 21,800
trial reproduced the **uncorrected** wide control's digest, so it
cannot qualify against the corrected control. Warm rates were 340.22
and 340.62 versus 334.98 and 335.38, a 1.6% screen gain. Warm expert
uploads rose from 144.69 / 146.00 to 146.59 / 147.86 GiB. Keep
2,048 rows. The larger scratch, additional code and inconclusive
speedup do not justify retaining this patch in the fixture.

### Share full-attention values across adjacent queries

The [wide trace](inkling2-small-profiling.md#split-k-and-wide-attention-at-21800-positions)
spent 7.301 cumulative seconds on grouped values. At `69bbb93`,
`-DIFN_SMALL_VALUE_ROWS=4` with `-DIFN_SMALL_VALUE_HEADS=2` assigns
four consecutive queries and two heads to each channel thread. All
four queries share the first query's entire prefix. Finish each
query's causal suffix separately. Keep the existing ordered FP32
multiply and add, one-row handling of sliding windows and fallback
when the tile does not divide evenly. No additional device buffers.
Only the opt-in Small prompt fixture uses this path.

Core-1 isolated screen in `$RAW/rowv1/run.sh`. Compare the 128-row
control in `width2/v2` with two and four queries in `q2.sh` and
`q4.sh`. Three warmups then twelve CUDA event samples per shape.
All 28 shapes in every arm matched scalar output bytes. Global
attention median milliseconds per 128 positions, including score
and normalization work, follow.

| End | Control | Two queries | Four queries | Control |
|---|---:|---:|---:|---:|
| 8,192 | 5.345 | 4.705 | 4.578 | 5.334 |
| 21,800 | 17.291 | 15.567 | 15.259 | 17.230 |
| 32,768 | 26.179 | 23.541 | 22.762 | 26.106 |

`$RAW/rowv2/run.sh` rebuilds the scalar comparison plus tail test,
then uses the corrected host from `width6` and adds only the four-row
define to `width5/build.sh`. The unprofiled 21,800-token full-model
run took 218.15 tok/s initially and 342.98 / 342.92 warm. Median
warm TTFT fell to 63.566 s from 67.050 s for the corrected 128-row
control. Expert uploads were unchanged, with peaks of 90,880 /
89,300 MiB total GPU usage. Each prediction and logit digest matched
the original 32-row split-K control. Keep the option for further
qualification. Two warm samples on one input do not establish tails,
other workload performance, routing agreement or generation quality.

### Replaying the same experts across four windows

Hypothesis from the [Maya comparison](inkling2-small-competitive-assessment.md).
If a compressed expert is already resident, expanding it into FP16 again
still costs device traffic. Hold the arithmetic fixed while moving that
expansion outside four consecutive 2,048-row matrix partitions.

Isolated core-1 screen based on `37171cd` using the corrected 128-row
attention fixture, four-query values, striped EP, residual NVFP4,
split-K dense and 24-miss waves. No MXFP8 arithmetic changes. The
reference is the experimental 2K residual profile, not the FP32 oracle.
Use `$RAW/{union8a,union8b,union8ctrl}/run.sh` in that order. Each script
runs `INKLEBERRY_SMALL_TRACE_PROMPT=1 LENGTH=8192 REPEAT=3` in extended
mode, new history on each run. These rates include trace capture.
The first request starts with empty expert caches. Two repeats are a
screen only. Reproduce the comparison from `$RAW` with
`python3 union8a/review.py union8ctrl union8b union8a`.

| Expert window / GEMM partition | First tok/s | Warm tok/s | Peak MiB GPU 0 / 1 | Changed selections | Final logits |
|---|---:|---:|---:|---:|---|
| 2K / 2K control | 124.51 | 348.63, 365.15 | 90,834 / 89,302 | 0 | reference |
| 8K / 8K | 141.19 | 412.44, 394.73 | 90,864 / 89,302 | 490,752 | relative L2 0.0811 |
| 8K / 2K | 146.87 | 394.63, 388.71 | 90,866 / 89,298 | 0 | byte identical |

Changed selections count missing expert IDs per position and layer
out of 3,145,728. Sorting the IDs and counting unequal array positions
would overcount substitutions. The first 8K / 8K difference replaces
320 with 325 at layer 1, position 2,491, zero-based. All three profiles
predicted token 9. Reject unpartitioned execution for this contract.

In the 8K / 2K arm the stable gather, weight expansion, activation and
scatter run across the union. Only the two GEMMs split by original
token position. This restores all 48 layers' selections and all 200,058
final logits for all three runs. NVFP4 groups fall from 38,963 to
11,658. The warm screen improves 9.7%. Group count does not measure
expert uploads. Near-equal peak allocations reflect the fixed overall
budget, which also pays for larger temporary buffers.

The source deltas remain isolated in `union8{a,b}/window.patch`.
The partitioned patch SHA-256 is
`6299d9163237e7fc243160204e5bbc6c211122bc159c72a52082afbe93bcef82`.
The prototype reuses the 4K build switch in a scratch checkout. It
does not qualify an unrestricted 8K launch. In particular 8,192 rows
times eight picks can exceed CUDA grid Y in a single unsplit activation
launch. A retained implementation must bound such launches and test
irregular tails and alternate placements.

At 21,800 positions use `$RAW/union8long/run.sh` (8K / 2K, no capture)
and compare to the earlier `rowv2/trial`. Three requests per arm, one
prediction each. All six final logit hashes match `a4bf16ad…`.
There is no full-length route comparison at 21.8K.

| Window | First s | Warm s | Warm tok/s | Expert uploads GiB first / warm | Peak MiB GPU 0 / 1 |
|---|---:|---|---|---|---|
| 2K | 99.929 | 63.560, 63.571 | 342.98, 342.92 | 283.72 / 144.69, 146.00 | 90,880 / 89,300 |
| 8K | 100.040 | 62.100, 60.758 | 351.05, 358.80 | 283.72 / 150.33, 151.64 | 90,872 / 89,300 |

Expert callbacks fell from 528 to 144. The larger scratch displaced
cache capacity and both warm requests uploaded 5.64 GiB more. Warm
throughput improved 3.5% against the historical control, with no
first-request improvement. No tail latency inference from two repeats.
Leave the 2K control intact. This experiment rules out repeated unpack
alone as a sufficient explanation of the gap on this workload.

### MXFP8 final eight layers on tensor cores

The 21.8K trace attributed 14.748 cumulative device seconds to the
MXFP8 linear kernel. A prior 16-row SIMT tile improved synthetic
projection times but failed the model screen. In `$RAW/mx2` the
`mx16.patch` experiment on `9f672a6` passed six byte comparisons
(15/16/17/23/32/63 rows) and memcheck, then delivered 333.86 and
341.71 warm tok/s against 342.98 / 342.92 before and 337.90 /
342.62 after. All final hashes matched. Discarded.

The alternative extends the [Maya per-expert GEMM approach](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L1493-L1502)
to our checkpoint's final eight layers. Enable only in the Small
qualification fixture with `-DIFN_SMALL_MX_TC` alongside the residual
profile, `MX_TC=1` in the campaign or `--mx-tc` in the Python driver.
The CLI requires a matching binary and a striped single prediction.
Keep the existing two-component FP16 activation encoding and FP32 GEMM
accumulation. For each matrix validate exponent bytes 111–119 before
upload. Multiply E4M3 weights by the scale shifted up by 12 bits during
expansion and undo the shift after the dot product. This makes the
finite weights exactly representable in FP16. Activation residual
rounding and reduction order still matter.

Reproduce with `$RAW/mxt1/{operator,build,run}.sh` on core-1. The
operator fixture passed all 254 finite codes at all nine exponents
in each bank and all 256 exponent admission decisions. Compute
Sanitizer memcheck reported zero errors for the operator fixture.
For the 8K C prompt, same traced extended-mode settings as above,
compare the three fresh histories from `$RAW/mxt1` with

```sh
python3 -B tools/compare_small_tc.py ../union8ctrl/capture/long8192 capture/long8192
```

| 2K window | First tok/s | Warm tok/s | Peak MiB GPU 0 / 1 |
|---|---:|---|---|
| Residual control | 124.51 | 348.63, 365.15 | 90,834 / 89,302 |
| Plus MXFP8 TC | 123.13 | 361.71, 394.53 | 90,834 / 89,296 |

The model executed all 3,145,728 picks on the candidate path.
Two selections differed from control, one each in layers 45 and 47.
The first at zero-based position 271 replaced expert 334 with 219.
Every repeat reproduced its own routes and logits. Both predicted 9.
Maximum absolute logit difference was 0.00025219, relative L2
0.000009877, final-token total variation 2.00e-10. This one prediction
does not qualify generation. The 5.9% warm screen gain has high
dispersion and no cold benefit. Keep this as a separate experiment,
outside the exact profile. No change to Mini, decode or serving.

### Fused attention with FP32 history

At `36769c7`, the Small qualification fixture can run the Blackwell
[Project Maya attention algorithm](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_kernels.cu#L818-L1211).
The [adaptation](../../experimental/small/cuda/project_maya/inkling2_small_flash.cuh)
retains the MIT notices and [license](../../experimental/small/cuda/project_maya/LICENSE).
It omits Hopper-specific code. This is a separate numerical experiment.
The FP32 path remains the default. No Mini, serving, checkpoint or
persistent history format changes.

#### Hypothesis and implementation

The 21.8K trace measured 16.7 cumulative device seconds for score,
state and value kernels. Combine those operations in 64 × 64 query/key
tiles using tensor-core products, FP32 accumulation and online softmax.
Clip the same queries and relative projections first. Form FP32 relative
bias for the last 1,024 distances. Pack temporary half operands into
the existing score allocation, converting only the visible KV range.
Merge the partial results with the learned sink and apply the gate.
Only full multiples of 64 queries ending at or beyond position count
2,048 enter this path. Use four splits globally, two locally. Keep the
original short and tail path. No speculative verification or decode
dispatch changes.

Build the `rowv2/build.sh` profile with the additional flag
`-DIFN_SMALL_FLASH`. Require a matching explicit `--flash` and
`--dense-tc`, striped EP, residual experts, no MX TC and one output.
The campaign wrapper accepts `FLASH=1`. Reproduce with
`$RAW/flash2/run.sh` using the existing `rowv2/layerhost.so`.
The raw 8K capture uses `INKLEBERRY_SMALL_TRACE_PROMPT=1`, the 21.8K
screen omits it. Compare from `$RAW/flash2` with

```sh
python3 -B tools/compare_small_tc.py ../union8ctrl/capture/long8192 capture/long8192
```

#### CUDA event screen

`$RAW/flash3` built the separate operator diagnostic with
`build.sh` and the unmodified byte-comparison test with
`../rowv1/q4.sh`. Use the idle guard and run `./q4`, `./flash`,
`./q4` in order. The screen includes clipping, transient packing,
bias projection, attention and gating. Median milliseconds per 128
queries after three warmups and twelve measured samples per shape.

| Attention | End | FP32 before | Fused | FP32 after |
|---|---:|---:|---:|---:|
| Local | 8,192 | 0.651 | 0.114 | 0.653 |
| Local | 21,800 | 0.651 | 0.114 | 0.651 |
| Local | 32,768 | 0.651 | 0.114 | 0.653 |
| Global | 8,192 | 4.592 | 0.312 | 4.584 |
| Global | 21,800 | 15.277 | 0.726 | 15.282 |
| Global | 32,768 | 22.849 | 1.064 | 22.808 |

Both FP32 controls passed all 28 cases. The final diagnostic in
`flash4/run.sh` adds a causal test to the 24 local/global cases.
For each eligible case, zero the final 29 K/V rows. Require an actual
change in the suffix and identical output bytes in the prefix.
This passed. Ineligible cases still require byte agreement against
scalar attention. The fused error measurements are diagnostic only.

#### Full-model screen

| Prompt / attention | First tok/s | Warm tok/s | Peak MiB GPU 0 / 1 |
|---|---:|---|---|
| 8K control | 124.51 | 348.63, 365.15 | 90,834 / 89,302 |
| 8K fused | 144.64 | 394.56, 397.45 | 90,848 / 89,242 |
| 21.8K control | 218.15 | 342.98, 342.92 | 90,880 / 89,300 |
| 21.8K fused | 244.34 | 424.25, 427.47 | 90,878 / 89,294 |

The 21.8K candidate took 89.221, 51.385 and 50.998 seconds.
It uploaded 282.69, 143.67 and 144.99 GiB of experts. Warm throughput
rose 24.2% against the earlier control. Only two warm observations,
no tail latency conclusion. All three final predictions matched
150497 with a repeatable, changed logit digest `ce30d8ee…`.

At 8K the control and candidate both predicted 9, yet 548,065 of
3,145,728 expert selections differed. The first layer changed four
selections, starting at position 5,372 (225 to 376). Final relative
L2 error was 0.07844, maximum absolute logit difference 0.97548,
total variation 1.027e-6 and KL 1.873e-7. The control here is the
2K residual profile with FP32 attention. It is not the whole-model
FP32 oracle. Do not promote based on these first predictions.

A later discrepancy also affects positions preceding the first
eligible attention tile. Layer 19 changed a selection at position
1,218. Inspecting the first 2,048-row window shows changed expert
group sizes beginning in layer 2. This warrants separate investigation
of the matrix reduction and of whole-model prefix invariance.

Across the final 24 operator cases the maximum relative L2 was
0.000291 and the maximum absolute difference was 0.001499. The first
Compute Sanitizer command used invalid filter syntax and did not run.
The corrected `flash4/mem.sh` used `--kernel-name 'regex=.*flash.*'`
with `--launch-count 60`. It completed with zero reported errors
(`flash4/mem.out`). This was a targeted check, not model memcheck.

### Why selections changed before the first fused tile

For each of three 8K repeats compare positions 0–1,919 in every
layer. At each position count reference expert IDs missing from the
candidate's eight selections. These queries precede the fused tile,
yet the two profiles differed in 14,441 selections in that prefix
on every run. Positions 1,920–2,047 share the same expert window and
already use the new attention path. At layer 5, for example, expert
71 serves position 572 and grows from eight rows to nine.

The [shape probe](../../test/inkling2_small_gemm_shape.cu) tests
`cublasGemmEx` with the same FP16 operands and FP32 accumulation as
the residual expert profile. Two operand columns per token. Append
one token at a time, keeping common inputs identical and comparing
the first two output columns. Synthetic data, one fixed seed. Run
`$RAW/flashshape5/run.sh` or use the campaign guard after building with

```sh
/usr/local/cuda-13.5/bin/nvcc -std=c++20 -O3 --Werror all-warnings --fmad=false \
  -arch=sm_120a -lcublas test/inkling2_small_gemm_shape.cu -o sweep
guard ./sweep >sweep.out
```

| Workspace | K | Changed first row over 2,047 increments | Last change at group size | Max absolute change 8 → 9 |
|---|---:|---:|---:|---:|
| Default | 4,608 | 16 | 189 | 6.10e-5 |
| Default | 2,304 | 14 | 97 | 2.29e-5 |
| Zero | 4,608 | 8 | 41 | 8.58e-5 |
| Zero | 2,304 | 7 | 41 | 3.05e-5 |

In `$RAW/flashshape4` use the build and patch from `run.sh` and the
corrected launch from `retry.sh` (the first launch lacked the two
output parents and exited before inference). Both arms set the
expert cuBLAS workspace to zero after assigning the stream, zero-pad
to at least 48 tokens before each projection and discard padding.
The threshold comes from this device sweep only.

| 8K, padded | First tok/s | Warm tok/s | Peak MiB GPU 0 / 1 |
|---|---:|---|---|
| FP32 attention | 137.93 | 361.51, 364.00 | 90,836 / 89,298 |
| Fused attention | 146.84 | 381.06, 385.40 | 90,836 / 89,298 |

The 1,920-position prefix had **zero** selection differences in all
three repeats. Together with the K/V perturbation check, this supports
expert GEMM shape dependence as the source of the backward drift.
It does not prove arbitrary suffix independence. Across the complete
prompt 530,771 selections still differed between arms. Padding and
workspace changes alone changed 490,464 selections against the original
control. Both padded arms predicted 9. Reject this as a drop-in fix.
The evidence calls for a stable, explicitly qualified reduction policy
before using this experimental profile for reusable prefixes or
independent batched requests.

### Fixed expert arithmetic and larger routing windows

At `57f19f4`, build the Small residual projection fixture with
`-DIFN_SMALL_FIXED_GEMM -lcublasLt` and request `FIXED_GEMM=1`.
The experiment fixes the two projection algorithms per device using a
128-column heuristic query with zero workspace and no split-K above one.
Both GPUs selected algorithm 67 for both projections on this toolkit.
A different toolkit or device needs its own checks.

* `$RAW/lt1/run.sh` built the shape sweep with the same flags. For
  K=4,608 and K=2,304, every output of each shorter group (1 through
  2,047 tokens) matched the corresponding part of the 2,048-token
  result byte for byte. One synthetic seed.
* `$RAW/ltprefix/run.sh` alternated two 2,048-token prompts twice,
  resetting history each time. Both shared 2,019 C tokens. The final
  29 tokens were either the continuation or an English prefix. The
  dynamic control changed 688 earlier expert selections, first at
  layer 16, position 2,018. Fixed selection changed **zero**. The
  suffix itself changed 10,592 and 10,598 selections respectively.
  The control intentionally fails the prefix check. This compares
  selected sets, not intermediate hidden states or router weights.

```bash
# From an isolated run directory with the campaign environment and
# matching CUDA library for each arm. Use a new OUT for every run.
OUT="$PWD/fixed" FIXED_GEMM=1 DENSE_TC=1 FLASH=1 bash tools/benchmark_small_campaign.sh tc-prefix
python3 -B tools/compare_small_tc.py --prefix fixed/prefix
```

In `$RAW/lt2`, switching from FP32 to fused attention at fixed expert
arithmetic still changed 530,771 of 3,145,728 selections on 8K C.
The first changed set in layer order was at layer 0, position 5,372.
Relative L2 difference in final logits was 0.118. Both predicted 9.
The fixed arms matched their respective padded controls above.
Stabilizing expert arithmetic does not resolve attention drift.

For the scheduling comparison hold fused attention, the residual
profile, fixed GEMM and token IDs constant. `$RAW/lt8/run.sh` changes
only the scratch checkout's 4K row constant to 8,192 and builds the
frame, host and CUDA libraries together. The 8K run is a capacity
experiment. Do not expose it as a general configuration. In the
worst case 8,192 × 8 picks can all route to one GPU, exceeding the
65,535 grid-Y limit for the activation and peer movement launches.

| 8,192 C tokens | First tok/s | Warm tok/s | NVFP4 / MXFP8 groups | Peak MiB GPU 0 / 1 |
|---|---:|---|---:|---:|
| 2,048-row windows | 144.55 | 388.29, 394.58 | 38,936 / 8,014 | 90,770 / 89,290 |
| 8,192-row windows | 147.30 | 435.93, 434.97 | 11,671 / 2,365 | 90,856 / 89,304 |

The wider pass removed 70% of projection groups. Median warm rate
increased 11.2%. All 3,145,728 selections and 200,058 final logits
matched across arms and repeats. Reproduce with
`python3 union8a/review.py lt2/trial lt8` from the raw root. Both arms
trace routing. Each generates one prediction with fresh sequence
state. Two repeats suffice for screening only.

### 8K launch boundary and dense projection study

At `32d522d` compile the frame, host and CUDA fixtures together with
`-DIFN_SMALL_PASS_8K` instead of the temporary constant override.
Keep striped prompt execution, residual expert operands, fixed GEMM
and the 24-miss waves. In the extreme case of all 65,536 picks on
one device, a two-plane launch covers the range exactly. Smaller
grids still use one plane. Use `$RAW/gridlong/{frame,host,build}.sh`
for the matching compiler commands and `$RAW/pick8/grid.sh` for the
indexing test. Compile the latter from the projection source via
`test/inkling2_small_pick_grid.cu` in place of the two Small CUDA
translation units, as an executable. Normal and CUDA 13.5 Compute
Sanitizer memcheck runs passed seven boundary sizes, including 65,535
and 65,536. The first run with the system sanitizer failed to load
its injection library. See `pick8/retry.sh` for the working toolkit
path. This tests indexing, not every combination of expert placement.

The preceding [dense traffic calculation](inkling2-small-profiling.md#where-maya-avoids-intermediate-traffic)
suggested that eliminating split-K partials could save several
seconds on 21,800 positions. The 4.121 device seconds in the join
alone would not close the gap with Maya. We tested the arithmetic
cost separately before full-prompt timing.

1. `$RAW/dbf1/run.sh` used one rounded BF16 activation, unchanged BF16
   weights and FP32 GEMM output. At 128 positions, 6,144 × 4,608,
   its median was 42.56 µs against the scalar-order tile control's
   253.49 / 252.50 µs. Relative L2 against the sampled FP64 reference
   was 0.00149037 versus 2.24e-7. The existing 1e-5 check failed.
   Reject. This uses BF16 to preserve weight storage and is not a
   reproduction of Maya's FP16 arithmetic.
2. `$RAW/dbf2/run.sh` retained all three BF16 activation pieces and
   changed only the number of partial sums. The same operator fixture
   measured 16, 32, 64 and 128 positions across four shapes, three
   warm-ups and twelve timed samples each. Every variant passed all
   16 cases. For the six-projection estimate sum the medians for Q,
   gate, K, V, relative and output. Multiply by 170 full tiles and
   48 layers. Exclude tails, taps, sink and scheduling. The estimate
   assumes sequential execution and is not a wall-clock measurement.

| Partial sums | Worst sampled relative L2 | Six projections at 128 rows | Estimated full-tile time |
|---:|---:|---:|---:|
| 32 | 1.55e-7 | 1.313 ms | 10.71 s |
| 8 | 6.34e-7 | 0.447 ms | 3.65 s |
| 4 | 1.39e-6 | 0.399 ms | 3.25 s |
| 2 | 3.01e-6 | 0.426 ms | 3.47 s |

Eight parts retain over 94% of the estimated time saving of four
with less than half the worst sampled error. At 128 rows, temporary
products fall from 288 to 72 MiB per device. The operand buffer
remains 4.5 MiB. Over the long prompt each direction of logical
partial traffic falls from 7.918 to 1.979 TB.

At `628fb4a` build the CUDA experiment with `-DIFN_SMALL_DENSE_K8`
and select `DENSE_PARTS=8` or `--dense-parts 8`. The control stays
at 32. Require matching CUDA and CLI settings and the fixed expert
and fused attention flags. No change to the original FP32 path.

The exploratory 8K C run in `$RAW/dbf3` used the equivalent scratch
substitution and the same input IDs as `$RAW/lt8`. First request
148.70 vs 147.30 tok/s. Warm 504.77 and 490.80 vs 435.93 and 434.97.
Both predicted 9, but 494,617 of 3,145,728 selections differed.
The first changed set in layer order was layer 1, position 2,533.
Compare with `python3 -B tools/compare_small_tc.py ../lt8/capture/long8192 capture/long8192`
from the candidate directory using the updated tool.

| 8K C vs archived FP32 (`dense4/capture-exact`) | Selections changed | Final logit relative L2 | Final total variation |
|---|---:|---:|---:|
| 32 parts | 583,348 | 0.1049 | 5.48e-6 |
| 8 parts | 584,309 | 0.0937 | 2.48e-6 |

The exact winner already had probability 0.999986. Agreement on that
single prediction says little about harder continuations. The two
experimental arms also share other arithmetic changes versus FP32,
including fused attention and residual expert GEMMs.

## GPU-resident row handoff

The [tiled router replay](inkling2-small-profiling.md#router-replay-and-remaining-activation-transfers)
identified 83.58 GB of activation traffic in each direction during
a 21,800-token request. At 31.762 s profiled wall and 11.744 s with
copies alone, eliminating **all** exposed copy time would give 1.59×
at fixed kernel and idle time. Expert uploads and peer copies remain
necessary in this implementation. The experiment isolates one change
inspired by [Maya's layer loop](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L2341-L2401).

At 5a60b73 compile the resident host fixture with the extra
`-DIFN_SMALL_DEVICE_ROWS`. Rebuild its frame library and both CUDA
fixtures at the same revision. No change to serving, Mini or the
installed ABI. The qualification driver records `frame_mode=device_rows`
and requires the striped expert path. Host activation captures and
route probes must use the original transport. Compact route traces
remain available.

The [frame owner](../../experimental/small/cuda/inkling2_small_resident.cuh) lends its
existing result tile to one layer window at a time. Each attention
chunk consumes Q/K/V inputs before replacing its own slice of the
first branch. The frame update consumes that result before projecting
the next input. The expert router copies that input into its private
device scratch before expert staging. Only the completed, convolved
sum is written back. The callbacks synchronize their own streams
before returning, and frame projection synchronizes before lending.
This preserves the existing accumulation order and needs no new GPU
allocation. The CPU still owns frame softmax, expert grouping and
cache admission. The device-local copies and callback barriers remain
measurable costs.

On core-1 see `$RAW/drows1/{frame,host,build,run,san2}.sh`. The first
sanitizer launcher exposed only GPU 0 and failed at device selection.
The corrected launcher checked each device independently, then ran
Compute Sanitizer memcheck on the pair. All 48 layers matched across
host and borrowed rows, whole 33-row windows and 31+2 splits, with
zero errors. The test hashes each phase's projections and the final
frame. The three 8,192-token C traces in `drows1/capture` matched
`rtile/capture` byte for byte for all 3,145,728 expert IDs per run
and the entire next-token logit vector. These checks isolate the
transport change within the experimental profile.

For the held-out panel, `$RAW/dhold/retry.sh` used the same device
libraries and `SUITE=held` with `tc-panel`. Four distinct 512-token
inputs ran twice. All eight routing traces and logit vectors matched
`mxhold/capture/panel` byte for byte. This compares the combined tile
and handoff against the previous experimental host dispatcher.
See [throughput](inkling2-small-results.md#device-row-transport)
and [device activity](inkling2-small-profiling.md#measured-effect-of-device-rows).

## 16K expert window experiment

Maya's [layer loop](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L3054-L3064)
can process 16,384 rows per layer with enough scratch. Our 21,800-token
8K configuration spent 3.30 cumulative device seconds expanding NVFP4
weights. A 16K window can combine the first two groups of rows per
layer, keeping the final 5,416 rows separate. This may remove repeated
expansion and GEMM launches. However, the first window already accounted
for 2.897 of 2.922 exposed upload seconds. Larger scratch also takes
space from expert residency.

Replace `-DIFN_SMALL_PASS_8K` with `-DIFN_SMALL_PASS_16K` across
frame, host and CUDA builds. Use the same device-row transport, fixed
GEMM, even/odd expert placement, 128-row attention tiles,
24-miss waves and original delayed pin placement. The wider fixture
uses CUDA grid X for picks and Y for column tiles. This covers any
split through 131,072 picks, including prime counts over 65,535.
The 8K fixture retains its existing two-plane special case.

Reproduce from the raw root on core-1 with the compile flags recorded
in `wide16/{host,frame,build,grid8,grid,operator}.sh`. Normal runs and
Compute Sanitizer memcheck passed both pick grids with three columns
and the 16K router comparison. The first 21,800-token C screen in
`wide16/screen` returned token 150497 and the same logit SHA-256 as
the 8K control on all three runs. Warm upload volumes rose to 156.35
and 157.64 GiB. Peak expert residency fell from 67.72 / 69.81 GiB
to 63.96 / 66.24 GiB.

The separate `wideheld/run.sh` concatenated 8,192 Hungarian and 8,192
extraction token IDs in that order. Both widths ran each of the 48
layers three times with fresh sequence state. Each request matched all
6,291,456 selected IDs after aligning packet boundaries and all 200,058
final logits byte for byte. Token 149894 won, with logit SHA-256
`9b02e7b472b4c76d97409d8dd346e181e2117af4f5e4d2723f796ec9e59ee853`.
Trace writes are included in these runs, so exclude them from timing
comparisons. Verify using

```bash
python3 -B tools/compare_small_tc.py --windows \
  "$RAW/wideheld/drows1/long16384" "$RAW/wideheld/wide16/long16384"
```

### Isolating activation arithmetic

These diagnostic builds change one axis each. Start from the 8K
device-row build with fixed expert GEMMs, MXFP8, fused attention and
eight dense parts. Retain the same host library and weights. See
`$RAW/drows1/build.sh`, `$RAW/singleexp1/build.sh` and
`$RAW/directbf1/build.sh` for the CUDA commands.

| Build | Change to control build | Runtime override |
|---|---|---|
| drows1 | None | None |
| singleexp1 | Omit `-DIFN_SMALL_MAYA_RESIDUAL` | `MAYA_TC=maya-nvfp4-f16-f32-v1` |
| directbf1 | Replace `-DIFN_SMALL_DENSE_K8` with `-DIFN_SMALL_DENSE_DIRECT` | `DENSE_PARTS=1` |

The first variant uses one rounded FP16 activation per expert GEMM
input at both projections across all 48 layers. It keeps expansion,
outer scaling, FP32 accumulation and ranked reduction. Halving
matrix rows preserves the number of GEMM launches for a fixed set
of groups. The layer-0 router must agree with the control.

The second variant preserves both expert components. It rounds
dense activations once to BF16, retains BF16 checkpoint matrices
and writes FP32 output directly. This tests the cost of the
three-component split and join together. Maya uses FP16. Using
BF16 here avoids converting resident weights. The first routing
decision can change because attention precedes routing.

Keep both experiments confined to one next-token prediction.
The driver checks loaded library settings and records separate
MXFP8 and dense profile identifiers. Compare each to the control
with the same prompts, algorithm IDs, layer coverage and windows.
Independently check the archived FP32 reference. The oracle report
allows execution settings to differ and cannot validate speedups.

```bash
export HOST="$RAW/drows1/layerhost.so" CUDA="$RAW/$arm/nv.so"
export PROMPT_EP=parallel PROMPT_SCAN=1 PROMPT_PIN_AFTER_MIB=157696
export MX_TC=1 FLASH=1 FIXED_GEMM=1 DENSE_TC=1 DENSE_PARTS=8
export MAYA_TC=maya-nvfp4-residual-f32-v1
case "$arm" in
  singleexp1) export MAYA_TC=maya-nvfp4-f16-f32-v1 ;;
  directbf1) export DENSE_PARTS=1 ;;
esac
INKLEBERRY_SMALL_TRACE_PROMPT=1 LENGTH=8192 REPEAT=3 OUT="$PWD/$arm" \
  bash tools/benchmark_small_campaign.sh extended
SUITE=held OUT="$PWD/held-$arm" bash tools/benchmark_small_campaign.sh tc-panel
# After running the control and a variant
python3 -B tools/compare_small_tc.py drows1/long8192 "$arm/long8192"
python3 -B tools/compare_small_tc.py --oracle "$RAW/dense4/capture-exact/long8192" "$arm/long8192"
python3 -B tools/compare_small_tc.py --oracle "$RAW/dense4/exact/panel" "held-$arm/panel"
```

For throughput, omit tracing and use `LENGTH=21800 REPEAT=7` with
a new output directory. Routing is live. A change in the number
or size of expert groups affects timings alongside arithmetic.

### Reuse native route selections

The qualification controller previously unpacked eight IDs per
token through ctypes, validated order and uniqueness, and built a
Python list before starting either resident expert wave. The native
selector already copies every ID into a contiguous host array for
refill. It now checks strict order alongside bounds in the same pass.
The striped controller starts both waves, borrows the array for the
current layer and row count, then snapshots the IDs before touching
any cache entry. The GPU kernels and reduction order are unchanged.

The optional symbol belongs to the private CUDA test library. Older
builds and unstriped callers keep the checked Python path. On failure
both owners drain before the next request. The callback preserves
every token-ordered cache access, including repeated hits. This
addresses the [measured handoff gap](inkling2-small-profiling.md#route-handoff-and-peer-returns)
in the Small qualification driver. A future native serving worker
would not need the intermediate Python snapshot.

Rebuild the 8K residual device-row CUDA fixture with the unchanged
`$RAW/drows1/build.sh` recipe. See `bulkep1/run.sh` for dual-device
memcheck and the traced 8K replay, `bulkep2/run.sh` for untraced
and Nsight 21.8K launches, and `bulkep3/run.sh` for the return arm.
For the profiler compare cache counts with `dns/ns` as described
above. The raw launch script's original cross-class counter assertion
stopped after capture. Both SQLite files were analyzed separately.

### Optional per-GPU sums

The [Maya comparison](inkling2-small-competitive-assessment.md#what-still-separates-the-two-218k-runs)
suggested returning one weighted row from the peer. The isolated
`stripe-f32-v1` experiment retains the original per-pick scratch
and projection kernels. Each device multiplies and adds its own
contributions in ascending expert ID order with FP32 arithmetic.
The peer writes its partial sum into dead gate/up scratch. The owner
reuses the same scratch after its projections, receives the partial
and adds it once after summing local contributions. No scratch is
read for experts on the other device. A completely local window keeps
the original sum. Stream retirement precedes reuse and abort clears
the partial-sum flag.

This changes the floating-point tree. Keep it confined to diagnostic
prefill and require both the build flag and explicit runtime selection.
The control remains globally ordered by expert ID. The SDK, Mini,
decode, MTP and checkpoint storage are unchanged.

Use the 8K device-row build recipe at `c5b3303`
and add `-DIFN_SMALL_EP_SUM` to the CUDA command. See `$RAW/sum1/build.sh`.
Use the same model, verification receipt and device variables as the
[activation experiments](#isolating-activation-arithmetic). Set the
following variables in the reserved environment with the benchmark
prompt directories present.

```bash
export HOST="$RAW/drows1/layerhost.so" CUDA="$RAW/sum1/nv.so"
export PROMPT_EP=parallel PROMPT_SCAN=1 PROMPT_PIN_AFTER_MIB=157696
export MX_TC=1 FLASH=1 FIXED_GEMM=1 DENSE_TC=1 DENSE_PARTS=8
export MAYA_TC=maya-nvfp4-residual-f32-v1 EP_SUM=1
INKLEBERRY_SMALL_TRACE_PROMPT=1 LENGTH=8192 REPEAT=3 OUT="$PWD/capture" \
  bash tools/benchmark_small_campaign.sh extended
python3 -B tools/compare_small_tc.py "$RAW/bulkep1/capture/long8192" capture/long8192
LENGTH=21800 REPEAT=7 OUT="$PWD/trial" bash tools/benchmark_small_campaign.sh extended
LENGTH=21800 OUT="$PWD/ns" bash tools/benchmark_small_campaign.sh profile-extended
python3 -B tools/analyze_small_campaign.py --striped ns/long21800.sqlite trial/long21800
SUITE=held OUT="$PWD/check" bash tools/benchmark_small_campaign.sh tc-panel
python3 -B tools/compare_small_tc.py --oracle "$RAW/dense4/exact/panel" check/panel
OUT="$PWD/perturb" bash tools/benchmark_small_campaign.sh tc-prefix
python3 -B tools/compare_small_tc.py --prefix perturb/prefix
```

### Wide projections with bounded attention scratch

Maya uses a [512-row attention subchunk](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L3585-L3597).
The Small experiment keeps the 8K expert pass and widens dense
projections, KV preparation and short convolution together. Query
scoring stays in 128-row slices. This preserves the first fused
attention call ending at 2,048 and its local and global split
boundaries. Short projections use the same 128, 32 and final tail
partition as the control. At 21,800 positions this schedules
42 × 512 + 2 × 128 + 32 + 8 per layer, or 2,208 attention callbacks.
Maya's last subchunk can take all 296 remaining positions at once.

Use the `bulkep1` CUDA and `drows1` host flags with
`-DIFN_SMALL_ATTENTION_TILE=512` replacing 128 in both. The device
score allocation remains 128 × 48 floats per reserved position.
The K8 projection workspace grows by 229.5 MiB per sequence stage
(384 × 6144 × (3 × 2 + 24 × 4) bytes). Other per-row state grows
separately. The device frame library and checkpoint are unchanged.

On core-1 see `$RAW/tile512b/{host,build}.sh` for builds (set
`ORIGIN='$ORIGIN'` for the host script), `tile512c/run.sh` for
memcheck and the 8K trace, and `tile512op/operator.sh` for the
standalone dense comparison. Run under the campaign GPU reservation.

```bash
compute-sanitizer --tool memcheck --error-exitcode 7 python3 -B \
  test/inkling2_small_cuda_state.py ./nv.so --wide-dense --long-prompt
```

The test compares both widths on one device at layers 0 and 5,
including window rollover, the flash transition and a scalar tail.
The oversized probe uses a context large enough to reject on the
actual tile limit. The earlier test assumed a 32-row limit even
when a wider library was loaded.

#### Bounded dense workspace

Reproduce the uniform trial at `ee841b9`. With the same flags, the
bounded variant reserves partial output for at most 128 × 6144
elements per component per split. Products beyond that limit advance
128 rows at a time with the original leading dimensions. The
three-component BF16 input remains wide. At K8 this saves 216 MiB
per stage relative to uniform 512. The 128-row and smaller builds
keep their original workspace dimensions. The single-component
BF16 experiment has no partials and uses its original dispatch.
See `tilebound1/{operator,build,run}.sh` for the individual commands.

### Combined one-component trial

This private one-prediction profile tests the joint cost of dense
and expert activation precision at 128 projection rows. It reuses
the [single-component experiments](#isolating-activation-arithmetic)
and [per-GPU reduction](#optional-per-gpu-sums). Both GPUs still read
the pinned original checkpoint. The expert GEMMs each take a single
FP16 activation per assignment, including the shifted MXFP8 path.
The dense path rounds activations to BF16 and retains the original
BF16 matrices. Each GPU returns one FP32 sum per token. This differs
from Maya's GGUF checkpoint, FP16 dense inputs and FP16 KV history.

Rebuild the `sum1` CUDA library from the same Small sources with
`-DIFN_SMALL_DENSE_DIRECT` replacing `-DIFN_SMALL_DENSE_K8` and
remove `-DIFN_SMALL_MAYA_RESIDUAL`. Keep `-DIFN_SMALL_EP_SUM`.
Use the campaign reservation, receipt and model environment in
[reproduction](inkling2-small-results.md#reproduction). Raw scripts
are `combo1/run.sh`, `comboheld/run.sh` and `combolong/run.sh` under
that root. The CUDA library SHA-256 on core-1 was
`b9c5552d547d365178355ef81a6538215d9e6d90dffc35c3f12186755cfd4d2d`.

```bash
export HOST="$RAW/drows1/layerhost.so" CUDA="$RAW/combo1/nv.so"
export PROMPT_EP=parallel PROMPT_SCAN=1 PROMPT_PIN_AFTER_MIB=157696
export MX_TC=1 FLASH=1 FIXED_GEMM=1 DENSE_TC=1 DENSE_PARTS=1
export MAYA_TC=maya-nvfp4-f16-f32-v1 EP_SUM=1
bench=tools/benchmark_small_campaign.sh
INKLEBERRY_SMALL_TRACE_PROMPT=1 LENGTH=8192 REPEAT=3 OUT="$PWD/capture" bash "$bench" extended
python3 -B tools/compare_small_tc.py "$RAW/directbf1/capture/long8192" capture/long8192
python3 -B tools/compare_small_tc.py --oracle "$RAW/dense4/capture-exact/long8192" capture/long8192
SUITE=held OUT="$PWD/check" bash "$bench" tc-panel
python3 -B tools/compare_small_tc.py "$RAW/singlehold1/directbf1/panel" check/panel
python3 -B tools/compare_small_tc.py --oracle "$RAW/dense4/exact/panel" check/panel
OUT="$PWD/perturb" bash "$bench" tc-prefix
python3 -B tools/compare_small_tc.py --prefix perturb/prefix
```

Compare routing first with direct BF16 dense inputs, two expert
components and globally ordered sums. Layer zero must match before
the first changed expert operation. The comparator rejects a split
dense control, mismatched expert formats, incomplete dispatch or
different fixed algorithms. The separate FP32 check measures drift
including the dense change. Neither check promotes the profile.

### Previous-window RAM prefetch

Hypothesis: use the attention interval to stage striped experts before
the actual routing callback, without touching the model or kernels.
[Maya](inkling2-small-competitive-assessment.md#when-does-each-engine-move-experts)
issues transfers for the following layer while expert work is queued.
The private Small experiment starts later, on the first attention tile
of the target window, after the previous layer has retired. It predicts
the distinct picks of the previous window in the same layer, in first
occurrence order. No future picks or prompt identity enter the predictor.

`PromptPrefetch` in `test/inkling2_small_text.py` borrows both device
caches until the stage owner joins before routing. It uses the existing
two uploaders, with a separate executor for their coordinator. Repeating
attention tiles cannot resubmit the same window. The full RAM budget
must prevent eviction and only already loaded host entries are eligible.
An upload failure stops the forward. The coordinator drains before
checkpoint mappings, RAM and device caches are released. Actual
selection still runs normally. Scan eviction protects the active layer.

This diagnostic defaults off. The first implementation speculated on
short prompts too. After the transition test below, prompts shorter
than 8192 clear history and neither train nor invoke the predictor.
This threshold is the smallest long case tested here, not a measured
crossover. It does not bound waste on transitions between long prompts.

Using the [combined trial environment](#combined-one-component-trial),
hold the host and CUDA binaries fixed. Use fresh output directories.
The warm runs reset histories and never reuse a prompt prefix.

```bash
export PROMPT_PREFETCH=1
INKLEBERRY_SMALL_TRACE_PROMPT=1 LENGTH=8192 REPEAT=3 OUT="$PWD/routes" bash "$bench" extended
SUITE=held OUT="$PWD/panel" bash "$bench" tc-panel
for arm in before trial after; do
    on=0
    if [ "$arm" = trial ]; then on=1; fi
    PROMPT_PREFETCH=$on LENGTH=21800 REPEAT=7 OUT="$PWD/$arm" bash "$bench" extended
done
python3 -B tools/benchmark_small_campaign.py compare-prefill --prompt-prefetch \
    {before,trial,after}/long21800/generation.json
LENGTH=21800 OUT="$PWD/ns" bash "$bench" profile-extended
python3 -B tools/analyze_small_campaign.py --striped ns/long21800.sqlite trial/long21800
```

Compare every `prompt-N.jsonl` and `logits-N.f32` byte for byte with
the same captures using `PROMPT_PREFETCH=0`. Never time those captures.
The comparison rejects sampled process swap, changed configuration or
logits, traced inputs, and a trial without speculative uploads. Demand
hit counts and hit bytes credit completed prefetch. Physical transfer
bytes include all speculative traffic. Unused bytes refer to the
immediately following selection only. A later window may use them.

### Compact projection scratch for all-layer tensor cores

The [Maya comparison](inkling2-small-competitive-assessment.md#what-is-still-materially-different-after-single-component-gemms)
suggests shrinking temporary matrices to the maximum rows for one
expert. In the Small qualification build, add `-DIFN_SMALL_COMPACT_TC`
to the combined single-component build. It requires fixed GEMMs,
tensor cores on MXFP8 layers too, and per-GPU sums. No changes to the
CPU driver, numerical profile, Mini, decode kernels or provider.

Each expert receives at most one assignment per position. The
existing range check bounds the matrix row count before the gather.
Gate/up and down already reuse one allocation in stream order.
After projection, the same allocation holds one partial sum per
position. Only a singleton fallback uses the FP32 activation array
and needs eight rows. At 8,192 positions with one operand per row,
up goes from 1,152 to 144 MiB and activation from 576 MiB to 72 KiB.
The combined reduction is 1,583.93 MiB per device.

Keep the per-pick output. The cache-resident set executes first,
followed by groups of misses. Their arrival order depends on residency.
Immediate addition in that order would make the floating-point
reduction depend on the cache. Maya's immediate addition depends on
its ordered expert execution. Our delayed reduction preserves the
existing order across refill waves and under peer-only execution.

On core-1, `compact1/run.sh` builds from `combo1/build.sh`, adds
only the compact flag, and runs the following checks after acquisition.

```bash
compute-sanitizer --tool memcheck --error-exitcode 7 python3 -B test/inkling2_small_cuda_ep.py "$CUDA"
MAPPED_PAGES=1 LENGTH=8192 REPEAT=3 OUT=$PWD/capture INKLEBERRY_SMALL_TRACE_PROMPT=1 bash tools/benchmark_small_campaign.sh extended
for i in 0 1 2; do
    for f in prompt-$i.jsonl logits-$i.f32; do
        cmp "$RAW/combo1/capture/long8192/$f" "capture/long8192/$f"
    done
done
```

Memcheck reported zero errors for both synthetic layer formats,
including injected refill failure, local, remote and mixed routing.
All three full prompt traces and logits matched byte for byte.
Each request selected token 9 and sampled zero swap.

The extended fixture in `compactdecode1` also forces one resident and
seven missing experts on a singleton before replaying it fully resident.
Both control and compact builds produced bit-identical split and hot
outputs on layers 0 and 40, with zero memcheck errors.

### Yield speculative transfers when attention finishes

Maya [fences groups of predicted uploads](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L1484-L1515)
on the compute stream. The previous-window predictor in our Small
qualification driver waits for every predicted upload before routing.
The earlier `pfatt2` first warm repeat waited 1.972 s on this join.
Eliminating that entire wait on a 15.4 s prompt would yield about
1,623 tok/s if the deferred work were entirely hidden. Actual demand
may still need most of those bytes.

Test an earlier handoff to the existing refill waves. With both
`PROMPT_PREFETCH=1` and `PREFETCH_YIELD=1`, each stripe checks a
stop event before starting another predicted expert. When attention
finishes, the owner sets the event and drains both workers. At most
one upload per device can still be in progress or past its last check.
No descriptor becomes eligible for routing until the worker has
finished the upload and published that descriptor. No cache mutation
runs concurrently with the router. A worker error fails the request.

The candidate list contains only distinct misses from non-evicting
RAM. The current layer is protected from eviction throughout staging.
After both workers finish, intersect the predictions with resident
slots in the original order. Only these completed uploads count as
prefetch, replay host recency or adjust demand miss counters. Count
the remaining predictions as deferred. Routing can pick any of them
for ordinary wave refill. The cutoff depends on relative CPU and GPU
timing, so traffic can vary even when logits agree exactly.

The CPU regression in `test/inkling2_small_refill.py` uses a barrier
to put both uploaders inside an access before the owner calls join.
It checks that two in-flight transfers complete and the other two
are deferred. One completed transfer goes unused. Run the existing
8K route capture with private mapped pages and both flags before
timing any candidate.

### Stage the next MXFP8 layer in later attention windows

[The transfer breakdown](inkling2-small-profiling.md#router-cutoff-and-layer-locality)
shows that the first window at each MXFP8 layer accounts for
1.896 s of exposed transfers in the 15.761 s cutoff trace. Hiding
every one at no cost would yield about 1,572 tok/s. That upper
estimate assumes fixed execution elsewhere. The opportunity exists
because Small finishes every window of a layer before advancing.
[Maya's prefetch loop](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L2337-L2398)
also looks one layer ahead.

In the Small qualification driver, add `PREFETCH_NEXT_MX=1` to
the router cutoff. Only consecutive windows of layers 39 through 46
change. Their attention callbacks predict misses for the next layer
from that layer's previous picks. No prediction is made without
history. The first window still fetches for the current layer. Each
stripe may finish one in-flight upload after attention. Both workers
must finish before routing. This keeps the GPU ownership model intact.

The loader accepts only the adjacent MXFP8 layer and requires an
existing non-evicting RAM entry. It resolves views directly from that
entry. Existing demand lookup still rejects cross-layer requests.
No host staging buffer or extra GPU allocation is required. Protect
both source and destination layers from scan eviction during staging
and subsequent demand refills. If no eligible victim remains, the
experiment fails closed. On reaching the next layer, charge each
completed transfer once and check usage against its actual first
window. Deferred predictions can recur across windows. Their count
measures scheduling decisions, not unique misses.

The 16,384-token C capture compares `mxcap0` with `mxcap1`. Set
`MAPPED_PAGES=1 PROMPT_PREFETCH=1 PREFETCH_YIELD=1` for both with
the combined scalar library, then vary only `PREFETCH_NEXT_MX`.

```bash
for i in 0 1; do
    PREFETCH_NEXT_MX=$i INKLEBERRY_SMALL_TRACE_PROMPT=1 LENGTH=16384 REPEAT=3 \
        OUT="$RAW/mxcap$i/capture" bash tools/benchmark_small_campaign.sh extended
done
for i in 0 1 2; do
    for f in prompt-$i.jsonl logits-$i.f32; do
        cmp "$RAW"/mxcap{0,1}/capture/long16384/"$f"
    done
done
```

All three pairs of traces and full logit files matched byte for byte.
All six requests chose 197036 and sampled zero swap. The two warm
candidate requests moved 781 and 655 uploads earlier (23.89 and
20.04 GiB). The first request had no predictions to advance.

### Parallel convolution over prompt positions

The grouped convolution had only eight 128-thread blocks for K or V
and 36 for a hidden vector. Each channel walked every row, including
up to 8,192 rows in the MLP step. In the first warm 21,800-token trace
in `pfyns1/ns1`, these kernels consumed 1.097 cumulative GPU seconds
in 24,912 launches. Even with perfect serialization on the critical
path, removing that entire cost from 15.761 s would give at most
7.5% more throughput with all other timing fixed.

`-DIFN_SMALL_TILE_CONV` with `-DIFN_SMALL_GROUP_STATE` splits a
single history into tiles of eight positions along grid Y. The input
must stay immutable and distinct from output. This holds for projected
K/V into the cache, attention results into dead input scratch and
MLP sums into dead output scratch. Each noninitial tile reads its
three preceding samples directly from that input. Only tile zero
reads the previous ring and writes the six final samples needed to
roll back three positions. A multi-tile call always has at least nine
rows, so all six samples come from this call. One-tile launches
retain the original short-history update. Paired attention still
launches separate one-row groups. Dynamic and static taps keep their
original multiply and add order. The grid change adds no allocation,
cross-block barrier or kernel launch.

The FP32 state test compares scalar replay after three rejections
with grouped histories at widths 9, 17 and 32. The two odd widths
put the rollback boundary in the preceding tile. Use the existing
`--wide-dense --long-prompt` options on the exact build. Test the
experimental tensor-core arithmetic separately with a matched
untiled tensor-core build and identical prompts.

### Short-window frame reductions · 16 December

The [scalar timer](inkling2-small-profiling.md#inside-the-scalar-frame-and-token-gaps--16-december)
puts the host cost of preparing attention and MLP inputs at 3.31 ms
per transition. Could we already move this to the existing resident
CUDA path? At small widths only a few lanes of the warp participate
in each 4,608-channel reduction. In the [frame fixture](../../experimental/small/cuda/inkling2_small_cuda_frame.cu),
`-DIFN_SMALL_SHORT_FRAME` instead gives each row and depth a
256-thread block. Threads form the products in parallel. After one
barrier, thread zero sums all products in the same FP32 order as
the host. This costs 18 KiB shared memory per block and no additional
persistent allocation. The softmax remains on the host. Rows above
128 retain the existing kernel. The flag is off by default.

Under the [raw root](inkling2-small-streaming.md#reproduction-and-integrity),
`framemin2` timed frame projections across all 48 layers after packing,
including host softmax, excluding staging, export and comparison.
The one-row median was 25.38 ms. Unrolling by 64 (`framemin64`)
regressed to 30.56 ms. Shared products (`frameminshare1`) cut that
to 5.51 ms. Seven sweeps per width, first excluded. All rows matched
the CPU shadow bytewise. The first attempt (`framemin1`) exposed
only one GPU to the dual-device check and failed at layer 24.
Even the improved one-row kernel costs more than today's scalar
host work. Keep scalar decode on its existing path.

Build both libraries with `pairwindow8k1/frame.sh` (CUDA 13.5,
sm_120a, 8K windows, FMA contraction disabled), adding only the
short-frame define to the candidate. `shortcheck2` linked the
shadow host with the candidate. CPU comparisons and malformed
gain recovery passed at 1, 2, 4, 7, 8, 31, 32, 33, 64, 127 and
128 rows. Resident host and device transports matched across
33 vs 31+2, 129 vs 127+2 and 130 vs 128+2. Compute Sanitizer
memcheck reported zero errors on the 130-row split.

#### Reproduce the frame comparison

Use the frame-only shared libraries on two reserved cards. From
the raw root, `framerangefinal` has the default build and
`shortcheck2` the candidate. `shortpanel1/measure.log` records
six warm samples per arm in ns, after one warm-up per arm.

```sh
for rows in 2 4 7 8 32 64 128 129 130; do
    python3 -B test/inkling2_small_cuda_frame.py shortcheck2/frame.so \
        --benchmark-against framerangefinal/frame.so --rows "$rows"
done
```

The [comparison](../../test/inkling2_small_cuda_frame.py) sums
synchronous resident stage calls across 48 layers. It includes
constant uploads and the half-way handoff. Allocation, hashing
and diagnostic readbacks stay outside the timer. Every layer's
synthetic projections and the final frame matched the control's
host-transport digest on all 189 sweeps. These are frame rows.
They do not represent independent generation requests.

| Rows | Default ms | Short enabled ms | Default again ms |
|---:|---:|---:|---:|
| 2 | 27.125 | 6.744 | 27.112 |
| 4 | 27.737 | 6.835 | 27.719 |
| 7 | 27.908 | 6.962 | 27.911 |
| 8 | 28.038 | 7.100 | 28.036 |
| 32 | 29.143 | 9.284 | 29.133 |
| 64 | 30.192 | 11.164 | 30.168 |
| 128 | 31.711 | 14.472 | 31.677 |
| 129 | 32.137 | 32.141 | 32.143 |
| 130 | 32.267 | 31.879 | 31.927 |

#### One short window in a full request

Use each raw `run.sh` for the campaign environment. For this
isolated test, allow 8,199 input IDs in the extended launcher and
set `--prefill-width 16384` so they reach the host in one call.
The 8K compiled window yields 8,192 + 7 rows per layer.
`frametailbase1` tried an unsupported width of 8,199 and stopped
at argument validation. Run `SUITE=held LENGTH=8199 TC_OUTPUTS=8
REPEAT=7 bash tools/benchmark_small_campaign.sh extended` in the
modified scratch launcher with Hungarian input, no prefix reuse,
and unchanged head, attention, expert and host binaries. The first
control used the earlier frame library. The second rebuilt the
default from the same source as the short candidate.

| Arm | First TTFT s | Warm TTFT s | Warm prefill tok/s | Warm ITL p95 / p99 ms |
|---|---:|---:|---:|---:|
| frametailbase2 | 25.490 | 7.293 | 1124.2 | 134.5 / 154.8 |
| frametailshort1 | 25.498 | 7.247 | 1131.4 | 133.0 / 154.5 |
| frametailafter1 | 25.520 | 7.292 | 1124.4 | 133.4 / 154.7 |

All 56 tokens per arm, both logit digests, tensor-core pick counts
and per-card prompt and decode bytes matched across arms. No swap
or process storage reads. Candidate RSS peaked at 292,270,548 KiB,
sampled GPU memory at 90,702 / 91,268 MiB, equal to the first
control's device peaks. Median warm throughput rose 0.63% and
0.62% (paired 95% bootstrap intervals +0.16 to +0.67% and +0.44
to +0.67%, six repeats, 10,000 resamples). Timing noise and work
outside the frame kernels contribute to TTFT differences. No
decode gain established from 42 warm intervals per arm. Retain the
fast path for opt-in experiments with short windows. This screen
does not qualify a default switch or a change to Mini.

### Preserve first-window demand across requests · 16 December

The seven-row tail exposed a scheduling issue larger than the kernel
gain. The last window replaces the per-layer demand history, so a
handful of rows seeds the next 8K scan. The experimental
`--prefetch-first-window` keeps each first window's distinct expert
IDs in order for the next prompt. Further windows within a request
still use the most recent window. A short prompt clears both histories.
The extra state is bounded by 48 × 384 expert IDs and tuple overhead.
It pins no additional weights, adds no CUDA allocations and leaves
victim selection and numerical order alone.

The qualification driver requires same-layer yielding prefetch.
For the [campaign launcher](../../tools/benchmark_small_campaign.sh),
set `PROMPT_PREFETCH=1 PREFETCH_YIELD=1 PREFETCH_FIRST_WINDOW=1`
alongside the normal parallel scan settings. Do not combine with
`PREFETCH_NEXT_MX`. Reports add `prefetch_seed=previous-first-window-v1`
only for this option. With no flag the prior policy remains active.

The first exploratory run, `frametailhistory1`, used the preceding
8,199-token Hungarian comparison with the default CUDA frame build.
It changed only the history seed in scratch. The output metadata
there predates the new seed field. All 56 tokens, both digests, TC
counts and per-card upload bytes matched `frametailafter1`.
Prefetch completed 23,180 uploads on the six repeats (zero unused)
versus 3,805 (three unused). Median warm TTFT fell from 7.292 to
6.263 s. Median prefill rose from 1,124 to 1,309 tok/s (+16.4%).
First use stayed near 322 tok/s. This compares one control and one
trial. Both use a process with initialized weights and fresh VRAM
expert caches on request one, with no prefix reuse. Peak candidate
RSS was 292,266,628 KiB and sampled GPU peaks 90,702 / 91,272 MiB.

#### Reproduction and C-source confirmation

Use the same reserved two-card environment and 8K host build
as the preceding tail run, with the original frame kernels.
The launcher now accepts 8,199 IDs and selects a 16,384 input
limit. Prepare the 32K dev and held inputs first. From the
isolated campaign directory with separate empty output paths,
run each arm with `PREFETCH_FIRST_WINDOW` set to 0 and 1.

```sh
export PROMPT_PREFETCH=1 PREFETCH_YIELD=1 LENGTH=8199 TC_OUTPUTS=8 REPEAT=7
export SUITE=dev NO_PEER_ACCESS=1
OUT="$PWD/repeat" bash tools/benchmark_small_campaign.sh extended
TC_TURNOVER=solo OUT="$PWD/unique" bash tools/benchmark_small_campaign.sh extended
python3 -B tools/benchmark_small_campaign.py summarize repeat/long8199/generation.json
python3 -B tools/benchmark_small_campaign.py summarize --solo-turnover unique/long8199/generation.json
```

With the opt-in driver, `devtailctrl1` and `devtailfirst1` matched
all 56 outputs, both hashes, TC counts, sampled swap (zero) and
each GPU's prompt and decode bytes. No measured storage reads.
Warm prompt transfers totaled 826.505 GiB in each arm. The number
of completed early transfers rose from 4,158 to 22,232 across
six replays. Both had zero unused. Peak GPU samples 90,702 /
91,266 MiB in both arms. Peak RSS 303,288,112 / 303,291,408 KiB.

| Repeated C | First TTFT s | Warm prefill tok/s median [range] | Warm decode tok/s | ITL p95 / p99 ms |
|---|---:|---:|---:|---:|
| Last window | 26.010 | 1099 [1077–1199] | 10.21 | 151.7 / 160.8 |
| First window | 25.947 | 1280 [1235–1342] | 10.20 | 151.9 / 159.5 |

The 16.5% increase is for **warm prefill**. Only seven decode
transitions per request contribute to the median and 42 to each
arm's latency percentiles. Neither table estimates long decode
performance. No claim of a cold-start improvement.

#### Changing input on every request

`TC_TURNOVER=solo` supplies seven distinct 8,199-token inputs in
order. Exclude the initial C request from pooled throughput. Divide
49,194 input positions by the sum of the next six TTFTs. Each
transition occurs once per process. The arms reuse no prefix state.

The initial launch scripts in `turntailctrl1` and `turntailfirst1`
completed inference, then exited unsuccessfully when the fixed-input
summarizer rejected turnover. Both saved reports were subsequently
validated using the explicit `summarize --solo-turnover` option.
It rejects duplicates and requires exactly one input per run.
It produces individual timings and no repeat estimate. Use
`python3 -B ../devtailfirst1/compare.py turntailctrl1 turntailfirst1`
in the archived trial directory for the separate cross-arm checks.

The first-window trial and initial control matched on all 56 output
tokens, both hashes, TC counts and zero swap. Prompt and decode
transfer bytes differed. Of 21,774 early uploads, 3,310 went unused
(60.03 GiB), up from 459 of 5,428 (8.92 GiB). Total prompt traffic
rose from 1,018.49 to 1,070.08 GiB across the six transitions.
The legal prompt took 9.205 s versus 8.963 s. Candidate peak RSS
375,709,816 KiB, GPU peaks 90,852 / 91,268 MiB. Process storage
reads were 344.13 MiB on the initial control and zero on the
candidate, so storage conditions also differed.

The final control `turntailafter1` used the maintained launcher.
It matched all 56 candidate outputs, both hashes and TC counts,
with zero process storage reads on both sides. Both controls had
identical prompt and decode bytes. Decode uploads rose from 106.95
to 107.25 GiB with the candidate. Times below are TTFT in seconds.

| Input | Control | First window | Control again |
|---|---:|---:|---:|
| C, initial | 26.009 | 26.014 | 25.971 |
| English | 8.570 | 7.579 | 8.568 |
| TypeScript | 8.274 | 7.637 | 8.233 |
| JSON | 8.872 | 8.005 | 8.849 |
| Math | 8.207 | 7.727 | 8.217 |
| Legal | 8.963 | 9.205 | 8.951 |
| Extraction | 9.345 | 8.758 | 9.347 |
| Pooled fresh prefill after C, tok/s | 941.87 | 1005.79 | 943.07 |
| Pooled decode after C, tok/s | 6.54 | 6.55 | 6.55 |
| Decode p95 / p99 ITL, ms | 236 / 257 | 235 / 243 | 236 / 257 |

**Decision.** Keep first-window prediction opt-in. The 6.65% pooled
gain against the final control came with 5.1% more prompt traffic
and a regression on one transition. Keep the existing eviction
policy. Before expanding prediction, measure whether limiting
first-window selection to frequently used experts recovers most
of the gain with less speculative traffic. Recheck multi-window
prompts with substantial tails and different transition orders.

### Which experts should be predicted across fresh prompts? · 16 December

On core-1 at `b50346e`, repeat the preceding seven-prompt rotation
with three scratch changes to the first-window predictor. Keep
the previous 8,192-row routing history for each layer, the same
seven-row tail, both GPUs, mapped backing, cache replacement and
yield-on-demand. Use the same numerical profile and fetch all
unpredicted router selections on demand. No prefix reuse.

* `firstrank1` sorts candidates by descending pick count, breaking
  ties by first occurrence.
* `firstboth1` retains first-occurrence order from the last prompt
  and requires membership in the preceding prompt too, once available.
* `firsteightclean1` requires at least eight picks and preserves order.
  This and the ranking trial reuse the pick histogram for validation.
  Exclude `firsteight1` from timing because it logs histograms inline.

Raw trials in the same campaign directory each contain the exact
scratch patch in `run.sh`. From each trial, run
`python3 -B check.py turntailafter1 "${PWD##*/}"` and
`python3 -B tools/benchmark_small_campaign.py summarize --solo-turnover trial/long8199/generation.json`.
The maintained summarizer reports prefill upload bytes independently
of decode and checks that used and unused uploads can each be composed
of whole NVFP4 and MXFP8 payloads.

Pool six fresh requests after the initial C request. Traffic is summed
over those six prefills and both GPUs. Unused means staged but absent
from that window's demand. These bytes are already included in H2D.

| Prediction | Prefill tok/s | Expert H2D GiB | Unused GiB | JSON TTFT s | Legal TTFT s | Decode p95 / p99 ms |
|---|---:|---:|---:|---:|---:|---:|
| Last window | 943.07 | 1018.49 | 8.92 | 8.849 | 8.951 | 236 / 257 |
| First window | 1005.79 | 1070.08 | 60.03 | 8.005 | 9.205 | 235 / 243 |
| Rank | 1020.64 | 1055.48 | 45.00 | 8.964 | 8.165 | 232 / 243 |
| Both | 1034.30 | 1054.69 | 44.95 | 7.935 | 8.222 | 238 / 244 |
| Eight picks | 1023.23 | 1049.55 | 39.51 | 7.949 | 8.221 | 235 / 242 |

All three timed candidates matched both controls on the 56 generated
tokens, prefill and continuation logit hashes and per-GPU selection
counts. Zero swap and zero measured process storage reads. Initial
TTFT ranged from 25.928 to 25.963 s. Across candidates the highest
sampled GPU memory was 90,852 / 91,270 MiB and peak RSS was
375,709,396 KiB. Decode rates of 6.53–6.56 tok/s cover just seven
post-prefill transitions per request under turnover.

**Decision.** Leave defaults unchanged. Both-history selection improved
all six transitions over the last-window control (+9.7% pooled,
+3.6% traffic). Eight picks saved 34% of unused bytes relative to
unfiltered first-window prediction and improved throughput by 1.7%.
Neither removes the first-use wait. One observation per transition
in a fixed order cannot resolve the 1.1% spread between these two
candidates. Do not extrapolate this short-tail case to Maya's 21.8K
result. Prioritize a fresh 21.8K trace separating first-use backing
and staging from the GPU work shared with replays.

### Can the first experts start sooner? · 16 December

The [21.8K control trace](inkling2-small-results.md#first-use-allocation-versus-gpu-work-at-21800-positions--16-december)
isolates the opportunity. Sum `exposed_s` in
`fresh218b/ns2.json` over `expert_uploads` by `window`. The first
16,384 rows of each layer account for 8.384 of 8.421 s of expert
copies without a concurrent kernel on the first request. The remaining
5,416 rows account for 0.037 s. Replay gives 1.257 and 0.002 s.
The corresponding expert volumes are 279.31 / 4.02 GiB on first use
and 148.30 / 1.52 GiB on replay. Faster tail staging has little scope
to improve this workload.

Classify each nonempty kernel interval in `kernel_partition` by how
many GPU labels contain an `nvfp4_` or `mxfp8_` operation. The
first request spent 4.954 / 1.370 / 1.856 s with zero, one or two
GPUs running expert kernels. Replay spent 5.017 / 0.680 / 2.245 s.
The zero category includes other GPU work only. This explains why
speeding up the expert math alone has limited upside on a replay.

The existing [striped path](../../experimental/small/cuda/inkling2_small_cuda_ep.cuh)
launches resident work during route preparation. As misses arrive,
`ifn_small_flush_wave` waits on the upload stream's event and schedules
the next group on that GPU. Final reduction stays in route order.
Test three independent changes at `a733539` in scratch on core-1
with the preceding control's 61,432 MiB pin budget.

* `freshready1` replaces the full-window host read barrier for wholly
  unseen layers with per-expert futures. One producer resolves
  non-evicting RAM views in route order. Each uploader waits for its
  next view. Drain both workers and the producer before recency replay.
* `freshwork1` keeps the barrier and stages in descending order of
  current token count per expert, retaining first-use order for ties.
* `freshwave8` keeps host scheduling unchanged and rebuilds the exact
  archived `np32a` sources with `IFN_SMALL_PROMPT_WAVES=8` instead
  of 24. This also reduces the outstanding upload limit. The effect
  of launch timing alone cannot be inferred.

Use each directory's `run.sh` under the same campaign root. These
are single-factor scratch variants of the same `extended` benchmark.
The controls are the last unmodified 60 GiB trial before the variants
and a fresh return to it. Windows and quantization remain fixed.

| Trial | First s | Pin allocator s | Replay 1 / 2 s | Peak MiB GPU 0 / 1 |
|---|---:|---:|---|---|
| fresh218ret | 31.680 | 11.007 | 10.565 / 10.504 | 90868 / 89314 |
| freshready1 | 31.025 | 11.310 | 10.547 / 10.465 | 90868 / 89298 |
| freshwork1 | 31.518 | 10.952 | 10.552 / 10.469 | 90868 / 89314 |
| freshwave8 | 31.652 | 10.971 | 10.549 / 10.452 | 90868 / 89312 |
| freshreadyret | 31.577 | 10.952 | 10.570 / 10.467 | 90868 / 89312 |

All 15 first predictions, full logit digests and per-GPU pick counts
matched. Per-device total and pinned expert upload bytes were identical
at corresponding positions. Zero measured process storage reads and
zero prompt boundary swap. Peak RSS across all arms was 323,408,952 KiB.

**Decision.** Reject all three for promotion. Per-expert publication
saved 0.55–0.66 s on one first-use observation, under 2.1% of elapsed
time. That evidence does not justify another concurrent ownership
path. No variant saved even 0.06 s at either replay position against
either control. Keep the 24-expert threshold. The trace's expert
callback wall time drops from 25.849 to 5.410 s between first use
and replay. Establish how much persists on unseen 21.8K prompts
in an initialized worker before changing the lifetime of pinned RAM.
These observations do not cover sustained decode or batch throughput.

### Fresh 21,800-token inputs in a loaded worker · 16 December

The first-use control measured a process with no expert history.
To separate that cost from processing new text in a running worker,
start each process with the same C prompt and then run English,
TypeScript, JSON, math, legal and extraction prompts. All seven are
distinct fixed-length token sequences from the existing synthetic
campaign. Each gets a new sequence state, no prefix reuse and one
prediction. Retain the model and expert caches. These fixtures were
already used at shorter lengths, so this is a development comparison.

Use the same settings as [the first-use control](inkling2-small-results.md#first-use-allocation-versus-gpu-work-at-21800-positions--16-december)
on core-1 with the 61,432 MiB pin limit. The only benchmark launcher
change needed on top of `8bcd6c8` was to admit 21,800 positions for
the solo rotation. Under `campaign-1797288641400`, each trial retains
its guarded `run.sh`, commands, hashes, GPU samples and generation
report. The launcher consumes seven pretokenized input files.

```bash
export TC_TURNOVER=solo SUITE=dev LENGTH=21800 REPEAT=7 TC_OUTPUTS=1
# Set PREFETCH_FIRST_WINDOW to 0, 1, 0 in separate processes with unique OUT.
bash tools/benchmark_small_campaign.sh extended
python3 -B tools/benchmark_small_campaign.py compare-prefetch-turnover \
    "$RAW"/{turn218a,turn218first,turn218ret}/extended/long21800/generation.json
```

At the start of a new request the controls predict from the last
5,416 rows of the preceding prompt. The middle arm uses its first
16,384 rows. All three retain the normal within-request prediction,
striped assignment and on-demand miss handling. Pool throughput as
130,800 divided by the sum of the six post-startup TTFTs. The H2D
column covers expert payloads on both GPUs, including unused predictions.

| Arm | First C, s | Fresh tok/s | Expert H2D GiB | Unused GiB | Process reads MiB | Peak GPU MiB |
|---|---:|---:|---:|---:|---:|---|
| turn218a | 31.600 | 1890.90 | 1015.62 | 62.35 | 239.78 | 89128 / 89312 |
| turn218first | 31.602 | 1933.22 | 1055.22 | 100.45 | 0 | 90868 / 89312 |
| turn218ret | 31.587 | 1944.89 | 1015.14 | 61.42 | 0 | 90868 / 89312 |

| TTFT, seconds | Last window | First window | Last window again |
|---|---:|---:|---:|
| English | 11.633 | 11.674 | 11.559 |
| TypeScript | 11.199 | 11.277 | 11.190 |
| JSON | 11.166 | 11.509 | 11.128 |
| Math | 10.685 | 10.648 | 10.645 |
| Legal | 12.637 | 10.896 | 10.960 |
| Extraction | 11.854 | 11.655 | 11.772 |

The candidate gained 2.24% against the initial control and lost
0.60% against the return. The legal transition alone accounts for
more than the initial total gain. Process reads differed between
controls and the cause of the outlier is unresolved. Against the
zero-read return, 39.03 of 40.08 extra GiB came from unused uploads.
Keep first-window prediction opt-in. The 8,199-row gain depends on
a seven-row tail and does not generalize to this sequence.

All 21 first predictions, full logit digests and per-GPU expert
pick counts agreed across corresponding inputs. No sampled process
swap. Peak RSS including mappings reached 381,427,612 KiB. The
initial request spent 10.96 s allocating pinned sources. Across
the next six, only English added measurable pin time (3 ms).
This is one transition order, with no decode after the prediction.

#### Trace of the loaded worker

Use `turn218ns/run.sh` with `profile-extended`, last-window seed,
and the same seven inputs. The updated analyzer checks the entire
rotation against the unprofiled control, including every prompt's
physical upload counters and both legs of each unmapped peer transfer.
The saved `ns.json` and reanalysis `ns-final.json` were identical.

```bash
cd "$RAW/turn218ns"
python3 -B "$SRC/tools/analyze_small_long.py" --tc extended/long21800.sqlite ../turn218a/extended/long21800 >ns-final.json
python3 -B "$SRC/tools/analyze_small_submit.py" extended/long21800.sqlite >submit.json
```

Mean seconds per unseen request after C, excluding profiler export.
The first five rows partition the union timeline across both GPUs.
Classify each active kernel interval by the number of devices running
an NVFP4 or MXFP8 expert operation, as in the scheduling study above.

| Activity | Seconds |
|---|---:|
| Kernels active, no expert kernel | 5.024 |
| Expert kernels on one device | 0.770 |
| Expert kernels on both devices | 2.183 |
| Copies with no concurrent kernel | 1.852 |
| Neither copies nor kernels | 1.750 |
| Total | 11.579 |

Of the 1.852 s with only copies, 1.742 s were exposed expert transfers.
Only 3 ms of this was in the second window. The trace showed no
pending kernel launch during 1.507 s of exposed expert transfers.
Even eliminating all copy-only and idle intervals at this kernel
schedule leaves 7.977 s, about 2,733 tok/s. This is a fixed-schedule
estimate from an instrumented run. The attention callback, which
includes dense projections and other work, averaged 4.302 s.

### Isolating the 512-row direct BF16 path · 16 December

The earlier [wide projection trial](#wide-projections-with-bounded-attention-scratch)
used split components. Recheck the [Maya tile size](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L3585-L3597)
on the current direct BF16 experimental profile. The 21.8K fresh
trace attributes 0.670, 0.346 and 0.160 s on average to three
SM120 TSS MMA kernel names, plus 0.168 s to split-K reduction.
Those are exclusive wall intervals with only that kernel name
active, classified by Nsight short name. They motivate testing
dense product geometry but do not identify a math error.

Use the 21,800-token C control `fresh218b/extended` (128 rows,
one initial prompt followed by two replays). On core-1 under the
same campaign root, see `dense512screen3/run.sh` for builds,
reservation and comparison. Host sources come from `wide16` with
the 512-capable handoff header from `np32a`, whose text driver
was checked byte-identical. Use `np32a`'s CUDA sources and build
flags, changing `IFN_SMALL_ATTENTION_TILE` to 512 on both sides.
Earlier attempts `dense512screen` and `dense512screen2` stopped
before inference due to the older host header and an unresolved
relative AVX2 object symlink respectively.

**Reject the uniform change.** All three first tokens matched, but
all three logit hashes changed from `600d8bb3…` to `e7add5ef…`.
The GPU selection totals changed from 4,164,709 / 4,206,491 to
4,165,485 / 4,205,715. This net shift cannot count how many individual
routing decisions changed. Observed times were 30.723, 10.317 and
11.247 s. They do not qualify a speedup. Peak GPU memory was
90,880 / 89,314 MiB. No sampled swap or measured process disk reads.

**Isolation.** Keep 512 rows everywhere except the direct BF16 path
in `ifn_dense_product`. In `dense512split/run.sh` each full 512-row
call uses four consecutive 128-row products on the same stream and
advances contiguous input and output offsets. Retain the wide
attention scratch, frame library, 128-row score tiles and tail logic.
This restored all three reference first tokens, full logit digests
and per-GPU selection totals. Times were 31.057, 10.162 and 10.353 s.
The split retained the wider path's scheduling outside those products.
The result implicates the direct dense product geometry on this
fixture. It does not identify a specific cuBLAS accumulation order
or establish which numerical result is closer to an FP32 oracle.

#### Changing-input check and opt-in reproduction

Run the same seven-prompt rotation as above. `dense512turn` reused
the scratch split. `dense512ret` returned to unmodified 128 rows.
The maintained variant instead advances the direct product input
and output pointers in the attention dispatcher. The existing
stream owns the operand scratch throughout. Neither the FP32
reference nor Mini uses this switch.

Build the current Small CUDA probe using `dense512real/build.sh`
(the 512 build flags above plus `-DIFN_SMALL_DIRECT_128`).
Use `dense512split/tilehost/layerhost.so` as before. The CUDA library
reports a product chunk size of 128 and generation reports carry
`dense_chunk=128` separately from `attention_tile=512`. The latter
alone cannot identify compatible arithmetic. Use the same
`NO_PEER_ACCESS=1` and GPU guards as the baseline. From the
checkout root on the reserved device:

```bash
compute-sanitizer --tool memcheck --error-exitcode 7 python3 -B \
  test/inkling2_small_cuda_state.py "$CUDA" --direct-chunk
TC_TURNOVER=solo SUITE=dev LENGTH=21800 REPEAT=7 TC_OUTPUTS=1 \
  bash tools/benchmark_small_campaign.sh extended
```

The focused memcheck in `dense512real2/check.log` reported zero errors.
For two opposite last values, all 512 projected rows and the following
scalar row matched four 128-row calls byte for byte. Perturbing row 512
left the previous 511 outputs unchanged and changed both row 512 and
its continuation. This tests causality at fixed arithmetic separately
from equivalence to the scalar implementation.

**Open scalar comparison.** The original `--wide-dense --long-prompt`
fixture failed its exact scalar comparison on both `np32a` and
`dense512real` (see `dense512check`). Both memcheck logs contain
zero memory errors. The test stops at that assertion, so later
checks in that invocation did not run. In `dense512why` the first
failing group starts at zero-based position 36, the first 16-row
group eligible for direct BF16. Its first scalar result was
0.03947357088327408 versus 0.03955078125 grouped. All 16 differences
were identical between libraries. Every grouped value matched
round-to-nearest-even BF16 of the corresponding scalar result.
This explains this fixture's first mismatch. Preserve the existing
assertion and keep the direct profile experimental.

| Trial | Attention / direct rows | First s | Fresh tok/s | Expert H2D GiB | Peak GPU MiB |
|---|---|---:|---:|---:|---|
| turn218ret | 128 / 128 | 31.587 | 1944.89 | 1015.14 | 90868 / 89312 |
| dense512turn | 512 / 128 scratch | 30.966 | 2033.86 | 1011.41 | 89124 / 89316 |
| dense512ret | 128 / 128 | 31.568 | 1942.99 | 1015.29 | 89128 / 89314 |
| dense512real2 | 512 / 128 maintained | 30.951 | 2030.67 | 1011.43 | 89126 / 89314 |

The maintained CUDA SHA-256 was
`a103b8ca7fe0d68a1728d9a935c7884153fd192274ad12dd1555c0150f00ac22`.
All four arms matched on seven corresponding first tokens, full
logit hashes and per-GPU pick counts. Only the tile and chunk
identifiers differed in generation configuration. Peak RSS was
381,427,612 KiB. Zero measured process storage reads and sampled swap.
The maintained path's slowest post-startup TTFT was 11.552 s versus
11.559 and 11.574 s. One observation per transition cannot establish
a latency percentile.

**Decision.** Retain the opt-in split for further testing. Pooled
throughput improved 4.4–4.5% over both controls. Traffic also decreased
slightly, so this is a whole-path measurement. Require independent
route traces, long continuations, MTP and multi-request qualification
before considering promotion. No default, ABI or Mini changes.

### Split direct products, independent routing check · 16 December

Source `4af15f1`, host `rtx-85b4`, checkpoint
`885d78bfca61a7e9a498e33cfa7ad35850533b8c`. Raw files below
`/data/scratch/ifn-small-cuda-expert.w5A5zpgX/profile-src/campaign-1797288641400/dense512routes`.
The archived run.sh supplies the guarded environment and paths.
Repeat once per build with separate output directories and the
same suite, GPU order, 16K expert windows and no peer mapping.

```bash
INKLEBERRY_SMALL_TRACE_PROMPT=1 NO_PEER_ACCESS=1 EXPERT_PINNED_MIB=61432 \
  TC_TURNOVER=solo SUITE=dev LENGTH=21800 REPEAT=7 TC_OUTPUTS=1 \
  bash tools/benchmark_small_campaign.sh extended
python3 -B tools/compare_small_tc.py --direct \
  control/long21800 candidate/long21800
```

All 58,598,400 expert IDs (seven prompts × 21,800 rows × 48 layers
× eight picks) matched byte for byte including packet boundaries.
All seven first predictions and complete FP32 logit files matched.
The comparator validates the reference IDs and finite logits before
checking candidate file equality. It checks ordered prompt identity,
profile configuration, GPU counts, predictions and SHA-256 metadata.
The trace records sorted selections, so this cannot establish equality
of router coefficients or rankings before sorting.

Each arm also matched its untraced control (`turn218ret` and
`dense512real2`) in configuration, tokens, logit digests and pick
counts, with zero prompt swap recorded. Exclude these new trace
runs from timing because they write JSONL within TTFT. This is
agreement inside the experimental profile. The scalar discrepancy
above remains open.

### Native block-scaled NVFP4 operator experiment · 16 December 2026

**Decision.** Carry four activation components forward to a routed
layer replay. Reject single-component FP4 for now. Keep this experiment
in test code, separate from the FP32 reference, the existing FP16
Tensor Core experiment, Mini and the serving ABI. No end-to-end speed
or generation quality claim follows from these operator measurements.

Small layers 0–39 already store E2M1 expert weights with E4M3 scales
per 16 values. The control expands weights to FP16 and casts inputs to
FP16 for fixed cuBLASLt algorithm 67. The candidate keeps the original
weight bytes, reorders scales into [cuBLASLt tiles](https://docs.nvidia.com/cuda/cublas/index.html#d-block-scaling)
and packs FP32 activations into E2M1 with the same block size.
For component j starting at zero, multiply the residual block peak by
16 × 8^j / 6 and round the scale to E4M3. Encode, reconstruct, subtract
and repeat. Concatenate components as rows of a single GEMM, pad to
16 rows, accumulate into FP32 and fold in fixed order with factors
1, 1/8, 1/64 and 1/512 after GEMM alpha 1/16. This trades more arithmetic
and output scratch for lower activation error. At 512 routed rows the
four-component projection reserves 36 MiB for output versus 9 MiB for
one, while avoiding a 40.5 MiB expanded gate/up matrix in a future
implementation. The probe allocates both arms. The fixed gain is
experimental. The driver rejects nonfinite inputs and magnitudes
above 168. Broader activation ranges and residual saturation need review.

On core-1 GPU 0 (RTX PRO 6000 Blackwell Max-Q, CUDA 13.5), Nsight
Systems recorded 1,059 invocations of
`nvjet_sm120_oosss_mma_64x64x256_4_32x32x256_tmaAB_alignCD4_bz_vec16_ue4m3_TNNN`
across three native arms and 353 FP16 control GEMMs at 128 rows.
Compute Sanitizer memcheck with full leak checking reported zero
errors on the 17-row four-component down projection.

#### Projection timings and accuracy

Microseconds for gate/up plus down, median across three layers of
the sum of per-projection medians. Each arm ran once for validation
then 11 CUDA event samples of 32 repeated calls, same device pointers
and fixed arm order. Weights can be hot in L2. Control includes expansion
and casting. Native includes scale reordering, activation packing, GEMM
and any component fold. Pretiled excludes weight scale reordering.
These are matched local products. Excluded costs include staging,
routing, gather, nonlinearity, scatter, communication and scheduling.

| Rows | Components | FP16 µs | Native µs | Speedup | Pretiled µs | Worst native expert relative L2 |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1 | 68.56 | 30.16 | 2.27× | 23.89 | 0.157724 |
| 128 | 2 | 68.52 | 40.88 | 1.68× | 34.76 | 0.014572 |
| 128 | 3 | 69.67 | 52.55 | 1.33× | 46.32 | 0.001345 |
| 128 | 4 | 68.59 | 57.44 | 1.19× | 51.47 | 0.000122 |
| 512 | 1 | 228.15 | 51.88 | 4.40× | 46.05 | 0.161868 |
| 512 | 2 | 228.25 | 92.84 | 2.46× | 87.20 | 0.014977 |
| 512 | 3 | 228.22 | 142.60 | 1.60× | 136.53 | 0.001374 |
| 512 | 4 | 228.46 | 182.07 | 1.25× | 177.24 | 0.000126 |

The main sweep used the busiest expert in each of layers 0, 19 and
39 from one 8,192-token C prompt, at 1, 17, 128 and 512 rows.
The second sweep used frequency rank 16 in layers 5, 22 and 36.
At 31, 64, 129 and 256 rows the four-component speedups were 1.85×,
1.58×, 2.01× and 1.39×. Shape sensitivity matters. A single row here
still uses the prefill GEMM control and cannot predict decode speed.

Across 60 cases, both same-input projections agreed within 4.44e-8
relative L2 with independently rounded components reconstructed and
multiplied in FP64. The driver now enforces 1e-6 for this arithmetic
check. Separately, propagate each arm through the CPU FP64 gated
activation with the checkpoint outer scale, cast to FP32 and rerun
down. Compare with the unrounded FP64 expert using the same checkpoint
weights. The common final down multiplier cancels in relative error.
Four components reduced error in all 24 comparisons (0.000077–0.000126
versus FP16 0.000248–0.000362). One component produced 10–16.4% error
despite exact agreement with its quantized reference. These tests
exclude the real CUDA activation, router and later layers. The sampled
rows overlap within a prompt. Qualify routing, logits, memory pressure
and free generation separately before considering promotion.

#### Reproduction

Base 57d6542 plus the two operator fixtures in this change. CUDA
source SHA-256 `1da2d246fd748ff21caa8f7f6736802e0cef0a59507748086c9dd19164078abd`.
Raw root on rtx-85b4 is
`/data/scratch/ifn-small-cuda-expert.w5A5zpgX/profile-src/campaign-1797288641400`.
Use the recorded GPU guard and environment in each run.sh.
fp4probe04 contains the primary sweep, fp4probe06 contains check.log,
down.out and fp4.sqlite, fp4probe07 contains the second sweep.
The initial build required explicit architecture-specific code generation.
The first sanitizer wrapper searched stderr for the summary printed on
stdout. The corrected run also checks leaks.

```bash
MODEL=/data/models/safetensors/inkling-2-small-885d78bfca61
capture=$PWD/../ep4/capture/long8192
export OPENBLAS_NUM_THREADS=6 OMP_NUM_THREADS=6 INKLEBERRY_TEST_GUARD_STDERR=1
/usr/local/cuda-13.5/bin/nvcc -std=c++20 -O3 --Werror all-warnings --fmad=false \
  -gencode arch=compute_120a,code=sm_120a -Itest -Icuda -Isrc \
  test/inkling2_small_nvfp4.cu -lcublasLt -o probe
probe_rows() {
  python3 -B tools/run_cuda_smoke.py /usr/local/cuda-13.5/lib64 \
    python3 -B test/inkling2_small_nvfp4.py "$MODEL" "$capture" ./probe "$@"
}
for layer in 0 19 39; do
  for parts in 1 2 3 4; do
    probe_rows --layer "$layer" --parts "$parts" --rows 1 17 128 512
  done
done
for layer in 5 22 36; do
  probe_rows --layer "$layer" --parts 4 --rank 16 --rows 31 64 129 256
done
```

See the [earlier timing bound](inkling2-small-competitive-assessment.md)
before estimating model impact. The earlier 2.375 s union includes
overlapped work within an 11.579 s instrumented prompt. Even a free
replacement could only remove that union under a fixed schedule.

### Routed four-component native prefill · 16 December 2026

**Keep experimental.** The faster isolated products did not improve
whole-prompt throughput on this rotation. In two opposite run orders
the existing FP16 expert arm averaged 1,959 tok/s, versus 1,861 tok/s
for NVFP4x4. Native trailed by 5.0%. The result includes cache turnover
and unequal process disk reads. It cannot isolate kernel speed.

Integration in `ec61fc3` on top of `d59a629`. The control expands
original NVFP4 expert weights to FP16. Opt in with both
`-DIFN_SMALL_NVFP4X4` and `--maya-tc native-nvfp4x4-f32-v1` on the
Small test driver. Library and command line must agree. Keep the
unmapped peer handoff. No new public mode or ABI. The profile only
changes multi-row prefill experts in layers 0–39. MXFP8 layers retain
the fixed FP16 product, and scalar and joint decode keep their arithmetic.
A one-row temporal tail follows the existing scalar dispatch.

Each device mirrors its successfully published descriptors so cuBLASLt
can address the original resident weights directly. Eviction clears
the mirror with the descriptor. Gather in the activation packer using
the sorted assignment permutation. Retile checkpoint scales on device.
Choose a zero-workspace nonsplit GEMM once per projection at 128 columns,
then vary N. Fold the four FP32 products inside gated activation and
scatter. The normal ordered expert reduction still owns coefficients.
The stream reuses the inactive half-precision buffers for the packed
operand, scales and FP32 hidden rows. A 16K window admits up to 4,096
routed rows per tile, an 8K window up to 2,048. Pad the final product
to 16 columns. The descriptor mirror costs 720 KiB per device on this
host. A sticky range flag rejects nonfinite inputs and magnitudes over
168 at the next counter read. Only the test driver uses this path.

#### Dual RTX fresh prompts

Host rtx-85b4, same pinned original checkpoint as above. Each arm
started a new process. No prefix reuse. C first, then six distinct
21,800-token prompts per process. Report first-token wall time including
the final prediction, excluding model initialization. First request
separate. Fresh rate is 130,800 divided by the six elapsed seconds.
Each row covers single-request prefill.

| Run | Profile | First s | Next six TTFTs in order (s) | Fresh tok/s |
|---|---|---:|---|---:|
| native03 first | NVFP4x4 | 38.45 | 13.84, 11.27, 11.08, 10.49, 10.85, 10.94 | 1,910 |
| native03 second | FP16 | 31.36 | 12.04, 11.60, 11.41, 10.56, 11.09, 11.05 | 1,931 |
| native06 first | FP16 | 31.39 | 12.59, 10.86, 10.80, 10.22, 10.61, 10.71 | 1,988 |
| native06 second | NVFP4x4 | 31.31 | 14.76, 11.63, 11.94, 10.94, 11.15, 11.68 | 1,814 |

Across the twelve fresh requests per profile, median TTFT was 11.21 s
native and 10.95 s control. Mean expert uploads were 168.03 and
168.45 GiB respectively. Aggregate measured process storage reads on
those requests were 13.30 and 11.40 GiB. The upstream checkpoint
download remained active on the host. Peak sampled GPU usage across
both orders reached 90,866 / 89,314 MiB native and 90,864 / 89,312 MiB
control. All 28 timed requests reproduced their own traced prediction,
logit SHA-256 and per-device pick counts, with zero prompt swap recorded.

Across prompts 2–7, count occurrences per expert within each traced
NVFP4 layer packet. Of 41,856,000 assignments in the native trace,
75.96% fell in groups larger than 512. The 131,591 nonempty groups
require 132,821 tiles. At 2 × 4,608 × (4,608 + 2,304) operations per
row, useful GEMM work is 444.38 TFLOP per prompt. Four components
rounded to 16 columns require 1,786.51 TFLOP. The two FP32 output
matrices together rise from 239.5 GiB to roughly 963 GiB of logical
stores before folding per prompt. These are counts from matrix shapes,
not hardware counters. The extra rows preserve activation accuracy at a
substantial cost even though weight bytes are unchanged.

#### Numerical checks

* In native02 versus dense512routes/candidate, all seven first
  predictions agreed. Layer 0 had identical selections. Across the
  network 13,582,047 of 58,598,400 selected IDs changed (23.18%,
  counting set replacements within a row). Maximum next-token total
  variation was 0.0000276 and maximum absolute logit difference was
  6.12. The prompts strongly favor their top token. No exact route
  or logit equivalence claim.
* native04 replayed four held-out 512-token prompts twice. Full logits
  and route packets repeated exactly within the profile, and all four
  predictions matched the archived FP32 oracle. Worst total variation
  from that oracle was 0.003871 versus 0.001832 in the earlier combined
  FP16 experiment. The oracle comparison includes dense and attention
  differences. Changing only the last 29 tokens of 2,048 changed
  10,581 suffix picks and zero prefix picks.
* native05 uses actual checkpoint tensors and 17 captured inputs with
  controlled routing to isolate the GPU projection, activation and
  scatter. Identical results across early and late residency, slot
  replacement and a 4,097-row repetition crossing the scratch boundary.
  Expert relative L2 against FP64 was 0.0000775, 0.0000989 and 0.0001161
  in layers 0, 19 and 39. Compute Sanitizer memcheck on the 17-row
  cases reported zero errors and zero leaks. This is separate from
  memory checking a full-model run.

#### Reproducing the integrated checks

Under the same raw root as the operator experiment, native01/build.sh
produced `4b6209a5fd86a76e432fdc1696296dfbcaff52a743dd334af0d8e3479dcdad7a`.
The original integration only enabled the 16K build. The checked-in
version derives the tile limit from the build window and additionally
accepts the 8K paired build. Use the same host window and attention
tile as CUDA. Each raw directory contains a run.sh, log and source
snapshot. The driver now explicitly requires unmapped peers for this
profile. All integrated tests already used that setting.

On a reserved host with the pinned checkpoint, verified manifest,
device UUIDs, token fixtures and campaign host libraries prepared,
the equivalent 16K build is:

```bash
defs=(NVFP4X4 DIRECT_128 SCAN_DMA VECTOR_UNPACK TILE_CONV EP_SUM
      ROUTER_TILE MX_TC DENSE_DIRECT COMPACT_TC PASS_16K FIXED_GEMM
      FLASH VALUE_ROWS=4 ATTENTION_TILE=512 EXTENDED_PROMPT DENSE_TC
      VALUE_HEADS=2 MACRO_PROMPT PROMPT_EP MAYA_TC PROMPT_WAVES=24
      PROMPT_SOFTMAX QUERY_TILE EXPERT_CHANNELS LONG_PROMPT WIDE_PROMPT
      WIDE_DENSE GROUP_STATE)
/usr/local/cuda-13.5/bin/nvcc "${defs[@]/#/-DIFN_SMALL_}" -std=c++20 -O3 \
  --Werror all-warnings --fmad=false -gencode arch=compute_120a,code=sm_120a \
  -Xcompiler=-fPIC -shared -Itest -Icuda -Isrc test/inkling2_small_cuda_attention.cu \
  test/inkling2_small_cuda_projections.cu cuda/kernels_gemv.cu \
  -Xlinker=--no-undefined -lcublas -lcublasLt -o nv.so
export CUDA=$PWD/nv.so HOST=$PWD/../dense512split/tilehost/layerhost.so
export MAYA_TC=native-nvfp4x4-f32-v1 NO_PEER_ACCESS=1 PROMPT_EP=parallel
export FLASH=1 DENSE_TC=1 EP_SUM=1 FIXED_GEMM=1 DENSE_PARTS=1 MX_TC=1
export PROMPT_SCAN=1 PROMPT_PIN_AFTER_MIB=157696 SCAN_KEEP_ROWS=32
export PREFETCH_YIELD=1 MAPPED_PAGES=1 PROMPT_PREFETCH=1 EXPERT_PINNED_MIB=61432
for arm in trace timed; do
  OUT=$PWD/$arm INKLEBERRY_SMALL_TRACE_PROMPT=$([[ $arm == trace ]] && echo 1 || echo 0) \
    TC_TURNOVER=solo SUITE=dev LENGTH=21800 REPEAT=7 TC_OUTPUTS=1 \
    bash tools/benchmark_small_campaign.sh extended
done
python3 -B tools/compare_small_tc.py --native \
  ../dense512routes/candidate/long21800 trace/long21800
python3 -B tools/benchmark_small_campaign.py summarize --solo-turnover \
  timed/long21800/generation.json
SUITE=held OUT=$PWD/capture bash tools/benchmark_small_campaign.sh tc-panel
python3 -B tools/compare_small_tc.py --oracle ../dense4/exact/panel capture/panel
OUT=$PWD/perturb bash tools/benchmark_small_campaign.sh tc-prefix
python3 -B tools/compare_small_tc.py --prefix perturb/prefix
python3 -B test/inkling2_small_nvfp4_route.py "$CUDA" "$MODEL" \
  ../ep4/capture/long8192 --large
```

For the 16K control omit NVFP4X4 and select
`MAYA_TC=maya-nvfp4-f16-f32-v1`. The two timing directories use
`native/long21800` and `control/long21800` and the matching raw captures
are native02/candidate and dense512routes/candidate. In each arm require
equal generation metadata except runs and exact agreement of tokens,
logits_sha256 and tc_picks at every index with its own trace. Reject
timings containing prompt traces or nonzero prompt_swap_bytes.

#### Longer continuations

native07 uses the 8K paired build (dense512pair/build.sh with
`-DIFN_SMALL_NVFP4X4`) and dense512pair/layerhost.so. Reuse the
pinned corpus hashes in cktim1/input.sha256. The serial comparison
with dense512pair/serial used identical token IDs and settings apart
from the declared arithmetic. All six first tokens matched. Three
of six 128-token continuations matched throughout. The documentation,
Python and CUDA continuations first differed at generated tokens 3,
105 and 6 respectively (one-based). For example, the CUDA completions
continued a numeric type differently. Free generation after the first
difference no longer has a shared history. This does not establish
which continuation is correct. The profile fails an exact cross-profile
token requirement even when the first token agrees.

```bash
export TC_OUTPUTS=128 DECODE_LOCAL_LRU=1 LENGTH=8192 REPEAT=3 SUITE=dev TC_TURNOVER=corpus
for arm in serial protected; do
  TC_PAIR=$arm OUT=$PWD/$arm bash tools/benchmark_small_campaign.sh extended
done
python3 -B test/inkling2_small_tc_pair.py serial/pair8192/generation.json \
  protected/pair8192/interleaved.json
```

Within NVFP4x4, all three independent pairs matched the corresponding
serial runs on every token (768 total), prefill and continuation logit
digests, and tensor-core dispatch counts. Use native07/paired.json for
the raw summary. The established comparator excludes the first pair.
The remaining four inputs were distinct 8,192-token code and documentation
prompts. The 8,191-token input was in the excluded first pair. Every
request generated 128 tokens. Each warm arm therefore measured 508
decode transitions after its four first tokens.

| Within-profile execution | Prefill tok/s | Aggregate decode tok/s | Output tok/s including prefill | ITL p50 / p95 / p99 ms |
|---|---:|---:|---:|---:|
| Serial | 762 | 16.05 | 6.86 | 55.5 / 111.7 / 163.6 |
| Protected pair | 1,030 | 16.06 | 8.05 | 120.1 / 185.1 / 248.6 |

The maximum paired inter-token gap was 8.18 s because one lane waits
while the other prompt prefills. This is a fixed two-history scheduling
check, with serial prompt admission and different cache policies.
Neither interactive fairness nor MTP integration follows from it.
The earlier release decode numbers used different prompt and cache
conditions. Do not substitute these rates for those measurements.

native08 rebuilt both 16K arms after enabling the 8K qualification
variant. The native build passed the controlled routed check and the
refactored shared cuBLASLt wrapper reproduced the original layer 19
operator errors and payload hashes for 1, 17, 128 and 512 rows.

#### Why the isolated speedup did not carry over

The original probe chose its native GEMM at the actual padded product
shape. The routed implementation pins one algorithm per projection at
128 columns. Those are different experiments. Recheck on the same
8,192-token source with the probe's `--fixed-128` or `--fixed-1024`
switch. These refer to the number of columns supplied to the heuristic,
not the number of prompt rows or the GPU tile size. Execution still
uses four times the actual rows, padded to a multiple of 16.

Median gate/up plus down microseconds including expansion or packing.
native09 covers the busiest experts in layers 0, 13 and 38. native10
isolates the alternative plan in layer 0. Keep its FP16 control separate.

| Routed rows | FP16, 3 layers | Native 128, 3 layers | FP16, layer 0 | Native 1024, layer 0 |
|---:|---:|---:|---:|---:|
| 128 | 69.29 | 86.93 | 69.52 | 78.09 |
| 512 | 228.41 | 270.01 | 229.12 | 175.62 |
| 1,024 | 405.42 | 576.73 | 406.97 | 374.99 |
| 2,048 | 793.11 | 1,273.19 | 798.28 | 788.91 |
| 4,096 | 1,652.22 | 2,730.25 | 1,664.17 | 1,750.07 |

At 4,096 rows the 128-column plan takes 65% longer than FP16 and
delivers 61% of its throughput. Packing alone cannot explain this.
The arm with already packed inputs and scales still takes 2,625 µs
including fold. The 1,024-column plan recovered much of the loss.
Layer 0 input digests and projection and propagated error statistics
matched between the native plans on all five shared sizes.

```bash
for layer in 0 13 38; do
  probe_rows --layer "$layer" --parts 4 --fixed-128 --rows 128 512 1024 2048 4096
done
probe_rows --layer 0 --parts 4 --fixed-1024 --rows 17 128 512 1024 2048 4096
```

**Integrated plan check.** native11/run.sh builds a disposable 16K
variant of de2a90e. Change both native `prepare` calls' 128 columns to
1,024 and label the GEMM `lt-e2m1x4-1024col-nosplit-v1`. Its binary
SHA-256 was `a68f836f805be7b5a7fc93887d10731eace3ffdf52cb7feb01f1453e17958d4a`.
The controlled routing check passed. Compared with native02, all seven
prompt route files (58,598,400 selections), logit files, predictions and
dispatch totals matched byte for byte. The timed rerun matched its
own trace with no swap. TTFTs were 33.72 s first, then 14.17, 11.22,
11.12, 10.43, 10.76 and 11.19 s. The six fresh requests averaged
1,899 tok/s, 168.11 GiB of expert uploads each. Peak GPU usage was
90,866 / 89,310 MiB. This single run falls inside the 128-column
between-run range and below both FP16 runs. Keep 1,024 as a reproducible
operator option. There is insufficient evidence to change the integrated
default or add another runtime switch. Neither plan demonstrates the
speed or cross-profile compatibility needed to replace FP16.

#### Can routing drift explain the throughput gap?

Replay the two diagnostic traces separately. Each starts empty. Both
windows of a layer protect its resident experts, so take their union.
Give each GPU its measured peak expert payload throughout the run.
Allow byte-level eviction and perfect knowledge of future routes using
`tools/bound_small_turnover.py`. Cold uploads exactly matched the first
prompt's compulsory bytes on both cards. Subtract those bytes from the
seven-prompt floor and divide by six.

| Trace | Peak payload GPU 0 / 1 (GiB) | Actual warm uploads (GiB/prompt) | Optimistic floor | Maximum avoidable |
|---|---:|---:|---:|---:|
| native02 | 67.45 / 69.16 | 168.10 | 138.74 | 29.37 |
| dense512routes | 67.46 / 69.16 | 168.58 | 138.44 | 30.13 |

Values are rounded independently. Despite 23% route turnover between
profiles, the native path moved slightly fewer expert bytes. Extra
upload volume cannot explain its lower throughput. Transfer timing,
overlap and disk faults can still differ. Even an oracle could remove
at most 17.5% of native uploads at this capacity and layer order.
That percentage bounds bytes only. No latency gain follows directly.

Run from each arm's `candidate/long21800` with `PYTHONPATH=../../tools`.
The printed values per card are peak payload, compulsory cold bytes,
warm mean, floor and difference in GiB.

```python
import json
from bound_small_turnover import floor, resident_bytes
runs = json.load(open("generation.json"))["runs"]
cards = json.load(open("device-tiers.json"))["experts"]
assert len(runs) == 7 and len(cards) == 2
streams = [[], []]
for i, run in enumerate(runs):
    picks = [0, 0]
    with open(f"prompt-{i}.jsonl") as trace:
        for layer in range(48):
            union = set()
            for length in (16384, 5416):
                index, ids = json.loads(next(trace))
                assert index == layer and len(ids) == length * 8
                union.update(ids)
                odd = sum(x & 1 for x in ids)
                picks[0] += len(ids) - odd
                picks[1] += odd
            for g in range(2):
                streams[g].append({(layer, e) for e in union if e % 2 == g})
        assert not trace.read()
    for g, t in enumerate(run["prefill_expert_tiers"]):
        assert g == t["gpu"] and picks[g] == t["hits"] + t["misses"]
weight = lambda k: resident_bytes(k[0])
for g, card in enumerate(cards):
    actual = [r["prefill_expert_tiers"][g]["expert_upload_bytes"] for r in runs]
    assert actual[0] == sum(sum(map(weight, s)) for s in streams[g][:48])
    b = card["peak_bytes"]
    best = floor(streams[g], b, weight)["empty"]
    print(g, [round(x/2**30, 3) for x in (b, actual[0], sum(actual[1:])/6,
          (best-actual[0])/6, (sum(actual)-best)/6)])
```

### In-place accumulation of the four NVFP4 components · 16 December

The native path keeps four weight products live until activation or
scatter. Test a smaller working set with the same four residuals and
the same fold order. For each projection, pack once, issue four
cuBLASLt products into the same FP32 matrix with alpha starting at
1/16 and decreasing eightfold each time. Use beta zero then one.
At 4,096 rows this addresses 72 MiB of output instead of 288 MiB.
It still writes four results and reads three partial sums. It also
issues three more GEMMs per projection. Neither a fourfold reduction
in HBM traffic nor a reduction in reserved VRAM follows.

Reproduce with the operator build above and the same 8K capture.
The optional fifth timing includes retile, pack and all four products.
Require complete FP32 value equality against the ordinary native
product plus fold before accepting timing. Retain the independent
FP64 check. Only complete 128-row scale tiles are valid in this probe.

```bash
for layer in 0 13 38; do
  probe_rows --layer "$layer" --parts 4 --fixed-1024 --accumulate \
    --rows 128 512 1024 2048 4096
done
```

Raw native12 selected a descriptor per plane. Native14 reuses one
descriptor and updates the scale pointer, as in the integrated trial.
Use the median across layers of the sum of median gate/up and down
times, in microseconds. Each projection records 11 samples of 32 calls.

| Rows | FP16 | Wide native | In-place native |
|---:|---:|---:|---:|
| 128 | 69.39 | 78.12 | 257.52 |
| 512 | 228.49 | 175.46 | 265.12 |
| 1,024 | 405.68 | 376.17 | 336.20 |
| 2,048 | 793.91 | 786.50 | 662.51 |
| 4,096 | 1,651.61 | 1,747.93 | 1,506.73 |

Native14 passed all 15 cases including propagated down projections.
The largest relative L2 error against the FP64 quantized product
on the same-input projections was 4.38e-8 rounded up. Separate
descriptors gave the same crossover in native12. Keep short products
together. The last three sizes benefit from in-place accumulation.

#### Whole-prompt check

Native13/run.sh applies the variant only in scratch to the native11
build. On each expert tile of at least 1,024 rows, round its row count
up to a multiple of 128, zero the extra FP4 values and scales on each
plane, then call `accumulate` for gate/up and down. Activation and
scatter read just the single result matrix and ignore padded rows.
Retain the original fold on smaller tiles. This changes 11,271 of
132,821 tiles covering 23,733,743 of 41,856,000 routed rows in the
six fresh prompts. Rounded plane sizes add at most 1.52% to aggregate
native GEMM work. The binary SHA-256 was
`6ba5a5340c6101c66671db71ffbba508da1b74cb3fa3eed536c84673c867885d`.

Tested the boundary at 1,023/1,024/1,025 rows and the tile limit
at 4,095 and 4,097 rows, including eviction and reinstallation in
the controlled fixture. The three layers matched the 17-row baseline.
The seven complete trace files and logit files matched native02
byte for byte. This preserves the experimental profile's results on
these inputs, including its previously observed drift from FP16.

Native16 ran Compute Sanitizer memcheck with full leak checking on
the 128-row layer 19 down projection using the new fifth arm. Zero
errors. The unchanged four-arm probe on gate/up reproduced the
native10 output file. The CUDA probe rejected both an unaligned
17-row input and a three-component request with exit code 2.

Run native11 and native13 in separate fresh processes with the same
host library, command and 21,800-token rotation as above. Use the
matching arithmetic label from each build. No request reused a
prefix. Raw timings in `$RAW/<run>/long21800/generation.json`.
Fresh throughput excludes C. Storage counts are process reads across
the following six requests. The upstream download was active.

| Run | Variant | First s | Fresh tok/s | Median fresh TTFT s | Reads GiB |
|---|---|---:|---:|---:|---:|
| native11/timed | Wide | 33.72 | 1,899 | 11.15 | 2.82 |
| native13/timed | In-place ≥1,024 | 31.94 | 1,924 | 11.05 | 3.17 |
| native15/native11 | Wide | 31.64 | 1,747 | 12.10 | 19.45 |
| native15/native13 | In-place ≥1,024 | 32.46 | 1,932 | 10.93 | 3.22 |
| native17/native13 | In-place ≥1,024 | 31.53 | 1,913 | 11.00 | 3.90 |
| native17/native11 | Wide | 31.22 | 1,961 | 10.92 | 1.86 |

Across all six rotations, each corresponding request matched the
wide control on prompt IDs, first prediction, logit hash and per-GPU
TC picks. Zero recorded prompt swap. Peak sampled GPU usage across
rotations reached 90,866 / 89,314 MiB under either policy. Mean fresh
uploads ranged from 167.79 to 168.36 GiB per prompt.

**Decision.** Retain the optional operator measurement in `4d23382`.
Leave the threshold dispatch in scratch. The projection gains at
large aligned sizes did not give a reproducible whole-prompt gain.
The candidate gained 10.6% in native15 with a 16.23 GiB storage
imbalance, then lost 2.5% in reversed order in native17. Both
second processes read fewer bytes. The earlier separate runs differed
by 1.3%. These rotations cannot isolate a small dispatch effect.
No decode, MTP or concurrent request speedup measured here.

### All-layer lookahead on fresh prompts

The [loaded worker trace](#trace-of-the-loaded-worker) exposed
1.742 s of expert transfers in 11.579 s, almost entirely in first
windows. Eliminating that interval at fixed surrounding costs could
save at most 15% of elapsed time. Test whether the second attention
window can preload the following layer across both expert formats.
This extends the earlier MXFP8 trial using the two-lane experiment's
stored NVFP4 denominators. Only previous demand with stable RAM views
is eligible. Protect both layers during the copy, yield at the router
and retain the same on-demand path.

On core-1, `nextall1/run.sh` under the campaign raw root builds the
scratch driver from 3e28c25 and the archived layerstage1 loader.
Driver SHA-256 after substitution is
`b476f32ea9ca3149d989a008fe3a560c55e427935f85ad2d666a265949b28bff`.
Use the dense512real2 guarded environment, 512-row attention,
128-row direct dense chunks, FP16 expert products and unmapped
transfers. Run `bash tools/benchmark_small_campaign.sh extended` in
three fresh processes with PREFETCH_NEXT_MX set to 0, 1, 0. Only
this scratch version expands that flag to all layers and records
`next-all-yield-trial`. The maintained flag still targets MXFP8.

The same seven 21,800-token development prompts ran in each process.
Each request used new sequence state. Exclude the first C prompt
from every column except first TTFT and sampled memory. Traffic is
summed across the other six prompts. Storage reads use per-prompt
process counters. Early transfers are included in expert H2D.

| Arm | First TTFT s | Fresh tok/s | Worst fresh TTFT s | H2D GiB | Early GiB | Unused GiB | Storage GiB | Peak GPU MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| control | 55.07 | 1707 | 16.64 | 1007.02 | 0 | 51.58 | 35.32 | 90864 / 89314 |
| early | 35.16 | 1889 | 13.19 | 1020.99 | 249.56 | 64.93 | 6.81 | 90864 / 89312 |
| after | 33.82 | 1941 | 13.48 | 1010.94 | 0 | 56.03 | 6.09 | 89126 / 89314 |

All 21 predictions, logit digests and expert dispatch counts matched
dense512real2. No boundary swap was observed. The first process read
107.43 GiB during startup alone and is a poor speed reference.
Compared with the return control, early staging lost 2.6%, increased
unused traffic by 8.90 GiB and took longer on five of six fresh
prompts. The router's prefetch join cost 72–108 ms per fresh request
versus 29–44 ms on return. A concurrent checkpoint download was
active throughout. Reject promotion. Moving more bytes early did
not demonstrate a shorter critical path.

### Preserving direct BF16 reductions at 512 rows · 16 December

The current [attention trace](inkling2-small-profiling.md#split-dense-prefill-on-six-changing-21800-token-inputs--16-december)
spent 3.745 s in the attention callback including dense projections.
An unconstrained 512-row GEMM changed the final logits in the
[earlier comparison](#isolating-the-512-row-direct-bf16-path--16-december).
Test each shape separately before changing the full model.

Under the campaign raw root, `dense512shapes1/run.sh` uses the
deterministic inputs of inkling2_small_dense_bench.cu and compares
four consecutive 128-row direct products with the ordinary wide
cuBLAS product. Separate scratch code records differences without
changing the existing split-residual qualification test. The next
experiment, `dense512lt1/run.sh`, asks cuBLASLt for up to 32 plans
at 128 and 512 rows, checks validity at 512 and compares every
output byte with the four-product result. Only exact candidates
get timing results. The first suggestion at 128 reproduced all
outputs across all three runs for each shape. The default 512
product changed the following counts on each run.

| Output × input | Changed / total | 128 plan tile | Split K | Workspace MiB | 4 × 128 µs | Wide exact µs | 4 × 128 return µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 768 × 4608 | 368580 / 393216 | 135 | 16 | 24 | 51.84 | 37.50 | 51.65 |
| 1024 × 4608 | 505312 / 524288 | 27 | 8 | 16 | 56.85 | 42.75 | 57.34 |
| 6144 × 4608 | 3130685 / 3145728 | 31 | 5 | 60 | 159.06 | 145.66 | 158.75 |
| 4608 × 6144 | 2351380 / 2359296 | 406 | 5 | 45 | 153.01 | 137.94 | 150.56 |

CUDA event times include input rounding and exclude plan selection.
Each entry takes the median of three process medians, each with
three warmups and twelve samples. In dense512lt1 the two 128
measurements bracket the default wide call before the plan search.
Use the shape frequencies 1, 2, 2 and 1 per full tile. For 42 full
tiles per layer over 48 layers, the projected saving is about 0.17 s
if all of it lies on the critical path. This is roughly 1.5% of
an 11 s prefill. The retained controls already use the 512-row
attention scratch.

The scratch candidate uses the first 128-row plan with algorithm
67, stage 35, the listed tiles and split counts. It allocates a
64 MiB workspace per device, shared by all shapes on one stream.
It changes only full 512-row direct products. Keep the existing
128-row decomposition for tails. The focused direct-chunk fixture
passed Compute Sanitizer memcheck including causality and scalar
continuation. No changes to the FP32 reference or Mini.

Run `bash tools/benchmark_small_campaign.sh extended` in the
dense512real2 environment on core-1 with the same model, host
library, pinned budget and seven-request rotation as ns512a.
See the following raw directories' run.sh files. The candidate
CUDA library SHA-256 starts with 98e06d71638b, control 728d1ead6366.
Each arm starts in a fresh process. Times are seconds. Exclude the
first prompt from warm throughput, TTFT and GiB totals.

| Run | Variant | First | Warm tok/s | Median TTFT [range] | Upload GiB | Storage GiB | Peak GPU MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| dense512lt2 | Wide exact | 33.08 | 1881 | 11.53 [10.69, 12.71] | 1003.28 | 1.55 | 90874 / 89316 |
| dense512lt3 | Control | 34.08 | 1884 | 11.09 [10.70, 13.95] | 1007.24 | 2.86 | 89124 / 89312 |
| dense512lt4 | Wide exact | 34.07 | 1840 | 11.69 [10.91, 13.50] | 1003.27 | 3.96 | 90874 / 89316 |

All 21 inputs reproduced the dense512real2 first predictions, final
logit hashes and per-GPU pick totals with no observed prompt swap.
The two candidate/control throughput ratios were 0.998 [0.939, 1.049]
and 0.976 [0.934, 1.012]. Intervals are empirical 2.5/97.5 percentiles
of the ratio of summed times over all 46,656 paired resamples of
the six warm prompts. These describe fixture sensitivity only.
Both candidates reused fewer slots (47,691 and 48,149 versus 52,496)
and spent more summed worker time in eviction (4.78 and 4.57 versus
2.83 seconds). The concurrent checkpoint download and variation in
process storage reads further limit attribution. Keep the candidate
in scratch. Reusing the narrow plan preserved arithmetic here but
did not establish an end-to-end speedup. No decode or batch claim.

### One expert window for 21,800 positions · 16 December 2026

The [Maya layer loop](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L3054-L3064)
motivated testing how far we should extend the routing window.
A 16,384-row bound leaves 5,416 rows for a second dispatch per
layer. One window can expand each selected expert once per layer,
but increases scratch space and changes the previous-window demand
used to prefetch the next request.

Run the archived `win22a/run.sh` then `win22b/run.sh` from their
respective directories on core-1. The source fixture is dense512real2
with the dense512split/tilehost driver. In scratch only, change
`IFN_SMALL_PROMPT_ROWS` under the 16K flag to 22,016 (43 × 512)
in both copies of inkling2_small_handoff.h and rebuild host, frame
and CUDA libraries. Require that the libraries agree on this limit.
Use the 512-row attention tile, direct 128-row dense products and
FP16 expert profile throughout. The 22,016-row CUDA and host hashes
start with 733e30018f89 and f000a95988b5. Controls start with
728d1ead6366 and d8155a32048a. Explicit peer mapping stays disabled.

The extra 5,632 positions cost about 1,643 MiB per device before
allocator rounding. The resident frame scratch adds 594.69 MiB
(six width-4,608 rows and 32 floats per position). The prompt
workspace adds 1,048.29 MiB including the eight ordered expert
outputs per row. The total GPU peak also reflects cache evictions.

Use `TC_TURNOVER=solo SUITE=dev LENGTH=21800 REPEAT=7 TC_OUTPUTS=1`
and `EXPERT_PINNED_MIB=61432` with the dense512real2 settings.
Run `bash tools/benchmark_small_campaign.sh extended` in win22a,
then the identical command with tools/reserve.sh in win22b
(only the reserve changes to 4,096 MiB). Each process recomputes
seven different prompts through the first token. Exclude the
first from throughput, latency, traffic and storage. H2D and unused
prefetch are per-prompt means across both GPUs, in GiB. Unused
bytes are a subset of H2D. Reads are process storage GiB summed
over the six warm prompts. Rows follow execution order.

| Run / window | Cold s | Fresh tok/s | TTFT median / max s | H2D | Unused | Reads | Peak MiB per GPU |
|---|---:|---:|---:|---:|---:|---:|---|
| win22a / one | 38.10 | 1,905 | 11.51 / 13.66 | 178.72 | 17.65 | 9.29 | 90,872 / 89,312 |
| win22a / control | 37.89 | 1,713 | 12.34 / 15.72 | 167.41 | 8.13 | 7.52 | 90,864 / 89,312 |
| win22b / control | 40.70 | 1,768 | 11.84 / 16.41 | 161.73 | 8.22 | 10.23 | 94,968 / 93,410 |
| win22b / one | 32.40 | 2,034 | 10.28 / 13.72 | 172.89 | 18.27 | 5.50 | 93,222 / 93,406 |

All 28 predictions, full logit digests and per-GPU Tensor Core
selection counts matched dense512real2. No boundary swap was observed.
The candidate/control throughput ratios were 1.112 [1.008, 1.246]
and 1.150 [1.094, 1.215] across the 46,656 paired bootstrap
resamples of six prompt indices per reserve. These intervals describe
the observed inputs. They cannot correct for cache history, concurrent
Maya downloads or the changing process storage reads. For example,
the earlier 8 GiB dense512real2 control reached 2,031 tok/s with
zero warm storage reads. Repeat under quiet conditions before any
default change. Reserve and execution order changed together.

With one window, prefetched data rose from 83.76 to 117.28 GiB
per prompt at 8 GiB reserve and from 84.98 to 117.45 GiB at 4 GiB.
The last-window predictor now sees all 21,800 rows of previous
demand. Subtracting unused prefetch from H2D leaves just 1.80 and
1.11 GiB more traffic respectively for the wider window. This makes
the choice of *which* experts to stage a useful follow-up.

The separate win22cap capture uses the C input three times per
build. All 8,371,200 selected IDs matched after aligning packet
boundaries. All 200,058 logits matched byte for byte (SHA-256
`600d8bb3bddb6e217718df0e4c9a8c51439637f5a2d891345487d2f2674a4bf3`).
Distinct expert groups summed across layers and windows fell from
22,884 to 12,441 for NVFP4 and 4,636 to 2,476 for MXFP8. That
removes 45.8% of groups while retaining every routed row. Each
group needs two projections. This does not halve the arithmetic.

To repeat with the maintained experimental option, replace
`-DIFN_SMALL_PASS_16K` with `-DIFN_SMALL_PASS_22016` in the host,
frame and CUDA builds. Use the same compact direct FP16 configuration
as win22a. Keep the 16K control. Collect separate trace directories
with the same inputs and settings for both widths.

```bash
TC_TURNOVER=0 REPEAT=3 LENGTH=21800 TC_OUTPUTS=1 INKLEBERRY_SMALL_TRACE_PROMPT=1 \
    bash tools/benchmark_small_campaign.sh extended
python3 -B tools/compare_small_tc.py --single-pass \
    control/long21800 one/long21800
```

The maintained rebuild in win22build used CUDA, host and frame
library SHA-256 prefixes 43d8bbaeb303, 2c1ac6dc7d38 and 159c8b944b0c.
Its three new captures against win22cap/control reproduced trace.json
byte for byte. Compute Sanitizer memcheck covered the scratch build's
direct dense chunk, causal prefix and scalar continuation test only.
The full-model comparisons ran outside the sanitizer.

Keep this as a qualification option. It establishes a smaller
number of expert groups on the measured prompt and exact routing
and logits for that capture. The timing table measures the scratch
build. It does not measure native NVFP4x4, decode, MTP or batching.

### Selecting uploads with a single 22,016-row expert window

The last-window predictor sees every expert selected by the previous
21,800-token request. In win22a the resulting unused uploads averaged
17.65 GiB per prompt. At 107.1 GiB/s aggregate the payload occupies
0.165 seconds of two-link capacity under ideal balance. Eliminating
it can also prevent evictions and reduce waits, but can leave useful
weights to fetch on demand.

Use the win22build binaries and unmodified 8 GiB reserve. Both
experiments run on core-1 with the same seven fresh prompts,
explicit peer mappings disabled and the same no-prefix command
as win22a. Only experts with stable RAM backing and no resident
GPU copy qualify for prefetch. Both trials yield to the router.
The host policies are scratch patches to 1ca31af. Run from each
trial directory with `bash run.sh` in a fresh copy. The scripts
apply the patches, enforce the two-GPU reservation and check each
run against win22a/one with turnover_identity and the solo summarizer.

* winpred1 compares the last window with two consecutive windows
  and returns to the last-window control. After one observation use
  its selections. Thereafter use the intersection of the last two
  sets for each layer, preserving most recent first-use order.
  Keep raw demand history separate from the filtered predictions.
  Patched driver SHA-256 starts with 7e24b180f95a.
* winpred2 tests the
  [Maya prefetch probability rule](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L1376-L1394)
  with the Inkleberry cache and scheduling. For each expert use
  p = (cumulative picks + 0.5) / (all layer picks + 192), then
  require 1 − (1 − p)^(21,800 × 8) ≥ 0.999. Candidates follow
  expert ID order. Only past prompts contribute. Both this trial
  and its last-window control reuse the pick histogram for validation.
  Driver hash starts with 4a306a49b789. No external engine runs here.

Upload columns are GiB per prompt, summed across devices. Unused
is included in predicted. Demand is total H2D less all prefetch
bytes. Reads are process storage GiB across the six timed prompts.
The first request is excluded except in the cold column.

| Arm | Cold s | tok/s | TTFT median / max s | H2D | Predicted | Unused | Demand | Reads |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| winpred1 first | 31.31 | 1,896 | 10.47 / 16.28 | 179.30 | 121.03 | 18.26 | 58.27 | 14.59 |
| winpred1 both | 31.67 | 2,036 | 10.56 / 11.60 | 173.33 | 108.77 | 12.37 | 64.56 | 9.38 |
| winpred1 after | 31.72 | 1,831 | 11.76 / 12.61 | 176.91 | 107.14 | 15.86 | 69.77 | 8.53 |
| winpred2 cumulative | 42.65 | 1,995 | 10.76 / 11.82 | 177.92 | 111.35 | 16.96 | 66.58 | 3.30 |
| winpred2 last | 32.05 | 2,099 | 10.19 / 11.88 | 179.62 | 18.53 | 56.44 | 2.35 |

All 35 initial predictions, logit digests and per-device TC counts
matched win22a/one with zero observed prompt swap. Peak sampled
VRAM stayed within 90,872 / 89,314 MiB. The two-prompt policy
needs at most two ordered sets per layer of 384 IDs each. The
cumulative variant stores per-layer counts and eligibility for
the same keys. Neither changes GPU allocation.

* Both versus first and after returned 1.074 [0.945, 1.274]
  and 1.112 [1.061, 1.168] pooled throughput ratios using the
  same paired resampling as win22a. Both reduced unused bytes,
  but the first control read 12.44 GiB from storage on one warm
  request alone versus 0.012 GiB for the candidate at that position.
  Its median TTFT also narrowly beat the candidate.
* Cumulative versus its own control returned 0.950 [0.884, 1.010].
  It reduced unused prefetch by 1.58 GiB per prompt but added
  10.14 GiB of demand traffic. This measures a transfer policy in
  Inkleberry, not the upstream engine.

The Maya download remained active. Keep last-window prediction
unchanged. Retest the two-prompt candidate without download pressure
on held-out transitions before adopting it. The fixed rotation
cannot establish a general tail benefit or steady-state hit rate.

### Four-component native NVFP4 in one expert window · 16 December 2026

Keep this combination opt-in. The original FP32 oracle, Mini, decode,
MTP, checkpoint bytes and the public API are unchanged. The native
control is the 16,384-row experimental NVFP4x4 profile. It has its own
numerical contract, distinct from the direct FP16 and FP32 paths.

The 22,016-row window can hold the four product planes for 5,504
routed rows per expert tile using the existing scratch layout.
A compile-time check covers 128-column scale alignment. Use the
win22build configuration with `-DIFN_SMALL_NVFP4X4` added to CUDA,
the corresponding host and frame window, and unmapped peer copies.
Repeat once per build with separate output roots, keeping the
16,384-row host, frame and native CUDA builds together in the control.

```bash
MAYA_TC=native-nvfp4x4-f32-v1 NO_PEER_ACCESS=1 TC_TURNOVER=0 REPEAT=3 \
    LENGTH=21800 TC_OUTPUTS=1 INKLEBERRY_SMALL_TRACE_PROMPT=1 \
    bash tools/benchmark_small_campaign.sh extended
python3 -B tools/compare_small_tc.py --native-single-pass \
    control/long21800 candidate/long21800
```

On core-1, native22trace and native22check/trace.json matched all
8,371,200 selected expert IDs by layer and token and every final
FP32 logit byte over three repetitions on each side. The output digest
was e7c0a0348f6606cb4215a3fe2203d7c59b014a17deede2026b34d1781ac849ae.
Of the 12,436 NVFP4 layer/expert groups, 156 exceeded 5,504 rows.
The largest had 20,294. Counts below describe logical groups, which
can each require several GEMMs.

| Window | Native groups | MXFP8 groups | Total |
|---|---:|---:|---:|
| 16,384 | 22,862 | 4,579 | 27,441 |
| 22,016 | 12,436 | 2,461 | 14,897 |

The scratch build (226638074a45) and rebuilt qualification library
(3aa9f80b9f0a) emitted identical cuobjdump instruction lines. A
separate trace-free pilot, native22probe/native against native03/native,
matched all seven first predictions, logit digests and per-GPU
selection counts with zero sampled swap. The first request took
35.06 s. The next six distinct prompts pooled 1,878 tok/s with
10.67 s median and 14.46 s worst TTFT, 178.98 GiB of expert uploads
per prompt and 8.43 GiB of total process storage reads. Peak samples
were 90,850 / 89,310 MiB. A concurrent GGUF download and unmatched
cache conditions preclude a performance claim from this pilot.

### Grouping four Small attention tiles · 16 December 2026

The [matched timeline](inkling2-small-profiling.md#matched-prefill-timelines-against-maya--16-december-2026)
showed substantially more launches than Maya. In the 512-row direct
attention configuration, four consecutive 128-row flash calls packed
overlapping K/V regions. Use one launch per 512-row group while keeping
the same 64-query CTA boundaries, causal key limits, split count,
FP32 history, dense projections and scalar tail. Enable only in the
Small test library with `-DIFN_SMALL_FLASH_512` alongside
`-DIFN_SMALL_ATTENTION_TILE=512 -DIFN_SMALL_FLASH`. The output
records `flash_group=512`. The ungrouped build remains the control.

The first grouping starts at position 2,048. Require a full 512
queries and capacity at least 8,192. The compile-time bound reserves
one float per two packed Q elements, one per K/V pair per channel,
1,024 bias entries per query and head and at most four split
partials of 130 floats. At minimum capacity, 47,906,816 floats
fit within 50,331,648. K/V storage grows more slowly than the
existing 128-row score scratch. No new allocation in the forward.

Use the win22build CUDA configuration, substituting the above flag
in the grouped arm. For the standalone fixture use the same defines,
include paths and arithmetic flags as the library, compiling
`test/inkling2_small_flash_group.cu cuda/kernels_gemv.cu` as an
executable with cuBLAS and cuBLASLt. See flash512qual/check.sh and
build.sh on core-1. Under a reserved GPU run

```bash
compute-sanitizer --tool memcheck --error-exitcode 77 ./flash
```

All 12 comparisons against four 128-row calls passed under memcheck
with zero reported errors. Both local and global layers used capacities
8,192 and 32,768 and positions 2,048, 2,177 and capacity minus 512.
Perturbing the final value changed the last output and left earlier
outputs byte-identical. The full-model pilots ran outside memcheck.

With `TC_TURNOVER=0 REPEAT=3 LENGTH=21800 TC_OUTPUTS=1` and
`INKLEBERRY_SMALL_TRACE_PROMPT=1`, flash512test/capture matched
win22build/one byte for byte for every prompt route file and FP32 logit
file. Switch off capture, set `TC_TURNOVER=solo REPEAT=7` and use
`bash tools/benchmark_small_campaign.sh extended` in each fresh process.
All 21 initial predictions, logit digests and per-device selection
counts matched win22a/one with zero sampled swap. Same 61,432 MiB
pin budget, 22,016 expert rows and unmapped peer handoff.

| flash512aba arm | First s | Six fresh tok/s | Median / worst s | Storage GiB over six | Peak MiB by GPU |
|---|---:|---:|---:|---:|---:|
| Original before | 30.27 | 1,832 | 10.74 / 18.32 | 53.12 | 90,872 / 89,310 |
| Grouped | 29.95 | 2,262 | 9.71 / 10.09 | 0 | 90,872 / 89,310 |
| Original after | 30.23 | 2,216 | 9.89 / 10.30 | 0 | 89,124 / 89,314 |

Exclude the storage-heavy first control from speedup claims.
Grouped won all six comparisons with the return control, a pooled
2.1% gain. That comparison has one quiet process per arm.
Under Nsight Systems, flash512ns versus win22ns, the mean number
of flash launches fell from 7,440 to 1,968. Across flash, bias,
packing, combine and query clipping, cumulative device time fell
from 1.325 s to 1.051 s. These overlapping device costs are separate
from wall time. The pilot build was c78348320a4c. Retain the change
as a test-only option pending further independent workloads.

The guarded rebuild in flash512qual (8a7850d4c107) passed the same
seven full-model comparisons and recorded the group size in the
report. Its first request took 30.01 s. The remaining six pooled
2,255 tok/s with median / worst 9.67 / 10.30 s, zero process storage
reads and sampled GPU peaks of 89,124 / 89,312 MiB. This checks only
the Small direct FP16 expert arm. No NVFP4x4, decode, or independent
batch speedup is inferred.

### Native NVFP4x4 with grouped attention · 16 December 2026

The four-component CUDA arm now has a separate integration check for
512-row flash launches. Start from the native22check 22,016-row build
and add `-DIFN_SMALL_FLASH_512` for the candidate. Keep the 128-row
dense products, the native expert plan with 5,504 logical rows per
tile, 61,432 MiB pin budget and unmapped transfers. The launch group
is the only allowed report configuration difference. Both sides use
the same numerical profile. Neither is the FP32 oracle.

Repeat the trace command from the native window check for each
build. On core-1 under the campaign raw root the control and candidate
directories are native22trace/candidate and native512scale/capture.

```bash
python3 -B tools/compare_small_tc.py --flash-group \
    "$CONTROL/long21800" "$CANDIDATE/long21800"
```

All three repeats per build preserved all 8,371,200 selections
and the entire next-token FP32 vector on the 21,800-token C prompt.
Route file SHA-256 starts with 2ac2a37a6cbb and logits with
e7c0a0348f66. No claim of identical arithmetic across profiles.

For timing, disable trace capture and use `TC_TURNOVER=solo REPEAT=7`
with `MAYA_TC=native-nvfp4x4-f32-v1` and the extended command.
The script native512scale/run.sh alternates CUDA libraries
3aa9f80b9f0a, a6624cac2b21 and 3aa9f80b9f0a on host 2c1ac6dc7d38.
Each fresh process sees C followed by English, TypeScript, JSON,
math, legal and extraction. No prefix reuse. The six-request rate
excludes C and includes the first prediction on each prompt.

| Native arm | First s | Six fresh tok/s | Median / worst s | Mean upload GiB | GPU peaks MiB |
|---|---:|---:|---:|---:|---:|
| 128 before | 30.46 | 2,046 | 10.22 / 12.30 | 180.12 | 90,850 / 89,312 |
| 512 | 30.17 | 2,096 | 10.02 / 12.00 | 179.58 | 89,124 / 89,312 |
| 128 after | 30.42 | 2,053 | 10.20 / 12.23 | 180.16 | 90,850 / 89,312 |

All 21 first predictions, final logit digests and per-GPU selection
counts matched native22probe/native. Zero sampled swap. The first
control read 0.72 GiB from storage on the six changing prompts.
The other two read zero. Grouping won all six comparisons against
the return control, with a pooled 2.1% gain. One process per arm.
Keep grouping as an option for the native experiment. The comparable
grouped-attention FP16 control with fixed matrix plans achieved
2,249–2,264 tok/s on the same input IDs in wide22scale. Native still
trails by roughly 7%. No change to decode, MTP, Mini or serving.

### Choosing native NVFP4x4 plans by routed rows · 16 December 2026

The [native timeline](inkling2-small-profiling.md#where-the-four-component-profile-spends-time--16-december-2026)
identified the products as the largest contributor to the four-plane
penalty. Can larger cuBLASLt tiles reduce that cost without changing
the way activations are split, rounded or recombined?

On core-1 use native512ns/extended/long21800.sqlite, second
`ifn_prompt` range (English, development). Count launches of
`ifn_native_scatter` by gridX across both GPUs, sorting numerically
by gridX. Unlike an expert histogram, this counts multiple tiles
of one expert separately. Input columns are logical rows and frequency.
See nativeLt1/run.sh, sizes SHA-256
`66a443c4cfce35abcec6628558608cbe3f7392f8eee5ecd7614ee322b3378017`.
Exactly 6,033 of 12,437 tiles exceeded 128 rows, accounting for
6,789,516 of 6,976,000 assignments. Only layers 0–39 enter this replay.

```bash
/usr/local/cuda-13.5/bin/nvcc -std=c++20 -O3 --Werror all-warnings --fmad=false \
    -arch=sm_120a -lcublasLt test/inkling2_small_native_replay.cu -o replay
INKLEBERRY_TEST_GPU_UUID=$GPU1 python3 -B tools/run_cuda_smoke.py \
    /usr/local/cuda-13.5/lib64 ./replay --check < sizes > check1.log
INKLEBERRY_TEST_GPU_UUID=$GPU0 python3 -B tools/run_cuda_smoke.py \
    /usr/local/cuda-13.5/lib64 ./replay < sizes > timing.log
```

All seven plans matched the fixed 128-column product bitwise for
both K dimensions at all 2,237 observed logical sizes on each device.
Synthetic packed bytes and finite scales use seed 8543. Each shape
has its own reference call. Use nativeLt1 for timing. After sharing
the parser, comparator and CUDA event loop, nativeLttest repeated
the native checks on GPU 1 and both FP16 replay widths on GPU 0.

Sum of five-pass median event milliseconds per bucket and projection
on GPU 0. Plan selection width is in **physical columns**, while the
cutoff counts **logical rows** before four-plane packing and padding.

| Plan selection width | Up to 128 rows | Above 128 |
|---:|---:|---:|
| 128 | 173 | 3,741 |
| 512 | 209 | 2,351 |
| 1,024 | 362 | 2,178 |
| 2,048 | 219 | 2,283 |
| 4,096 | 219 | 2,295 |
| 8,192 | 220 | 2,306 |
| 16,384 | 313 | 2,243 |

Choosing 1,024 columns only above 128 rows saves 39.9% of isolated
product time in this replay. The 1.56 s saving on one device would
translate to about 0.78 s per request with perfectly balanced work
and no overlap. Transfers, packing, state updates and folding remain.

The opt-in `-DIFN_SMALL_NVFP4X4_WIDE` requires `-DIFN_SMALL_NVFP4X4`.
It prepares two extra descriptors per executor, reuses all device
scratch and checks algorithm 67, no split-K and zero workspace. The
short plans must have tiles 15 and 16 with stage ID 37. Both wider
plans require tile 24 and stage ID 36. Unexpected settings fail the
first native preparation. The test driver records the profile as
`lt-e2m1x4-128-1024col-cut128-nosplit-v1`. MXFP8 plans stay fixed.

For the integrated trace use the grouped flash recipe above, with
and without the wide flag. Under the raw root, compare native512scale
and nativeLtfull. The new library is e42261697537. The same 21,800
token C prompt produced byte-identical route files and final FP32
vectors for all three repeats with each plan.

```bash
python3 -B tools/compare_small_tc.py --native-wide \
    "$CONTROL/capture/long21800" "$CANDIDATE/capture/long21800"
```

Use the same untraced rotation as native512scale. Raw directory
nativeLtfull contains run.sh, first, wide and after. The reported
first request excludes model setup. Each rate pools the next six
distinct 21,800-token inputs with one predicted token each.

| Plan | First s | Fresh tok/s | Median / worst TTFT s | Upload GiB per prompt | GPU peaks MiB |
|---|---:|---:|---:|---:|---:|
| Fixed before | 30.15 | 2,100 | 9.99 / 11.95 | 179.57 | 89,126 / 89,310 |
| Adaptive | 29.94 | 2,208 | 9.51 / 11.24 | 179.46 | 90,850 / 89,310 |
| Fixed after | 30.14 | 2,098 | 9.99 / 11.97 | 179.54 | 89,124 / 89,310 |

All 21 matched the native512scale grouped build on first token,
final logit digest and per-device assignment counts. No sampled swap,
major faults or process storage reads on the six changing requests.
The candidate won all six comparisons against both controls, 5.2%
and 5.3% pooled. One process per arm limits generalization. GPU 0
showed a higher peak than in either adjacent control. The original
grouped build also reached 90,850 MiB in other runs. The new plans
request zero workspace. A measured peak is not an allocation bound.

Retain the switch for further qualification. The fastest separate
FP16 run (2,292 tok/s) was still 3.8% faster. Do not select either
arithmetic profile based on prompt length or the number of users.

#### Independent histories and boundary checks

In nativeLtpair, repeat native07 with the wide flag added, using
the same 8,192-row reservation, original attention grouping and
unchanged host 3fbad19eb6ed. Library e6cab98dece7. The six inputs
include an 8,191-token tail. Follow the earlier serial / protected
commands with `TC_TURNOVER=corpus`. The pair comparator matched
all 768 generated tokens, prefill and continuation logit digests
and tensor-core counts against isolated runs. The isolated runs
also matched native07/serial on those fields, with the plan tag
as the sole configuration change.

| Four warm requests | Prefill tok/s | Aggregate decode tok/s | ITL p50 / p95 / p99 ms | Worst gap s |
|---|---:|---:|---:|---:|
| Serial | 749 | 16.00 | 55.5 / 116.6 / 163.1 | 0.21 |
| Protected pair | 1,033 | 16.10 | 120.3 / 184.3 / 246.4 | 8.11 |

Each arm measures 508 transitions after first predictions.
Serial prefill incurred 6.75 GiB of process reads, paired prefill
zero. These are correctness and scheduling checks. No decode speedup
claim. The cohort still pauses the first lane for prompt admission.

See nativeLtmem/run.sh for the guarded command on both wide builds.
With the pinned model and existing ep4/capture/long8192 inputs run

```bash
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 7 \
    python3 -B test/inkling2_small_nvfp4_route.py "$CUDA" "$MODEL" "$CAPTURE"
```

Both runs reported zero errors and zero leaked allocations on
layers 0, 19 and 39. The controlled expert test checks 17 rows,
128 and 129 against the same repeated 17 inputs, including a
missing active slot. Both sides of the crossover matched the
original rows exactly and passed the existing FP64 relative L2
gate of 0.0002. The 8K build also passed 4,097 rows with
`--large` outside memcheck. Full prompts ran outside memcheck.
