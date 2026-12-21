# Small CUDA decode on core-1

Start from 37bfc9c on 17 December 2026, Europe/Budapest. Use the
[experiment contract](../../design/inkling2-small-optimization.md#experiment-contract)
and the [raw campaign root](../inkling2-small-results.md#reproduction).
The pinned skill is fda968e7fc1996aa23c67139c755fe541c9d4be0.
Keep the safetensors checkpoint at 885d78bfca61, FP32 reference,
Mini, API and ABI unchanged. Gate any new arithmetic separately.
Use the existing host, pin and VRAM budgets. Preserve the 2,344 tok/s
[fresh rotation](../inkling2-small-competitive-assessment.md#matched-native-nvfp4x4-rotation-after-prompt-scan-changes).

| Committed decode tok/s | Minimum | Strong | Stretch |
|---|---:|---:|---:|
| Single | 40 | 50 | 60 |
| Single with speculation | 50 | 65 | 80 |
| Two independent histories combined | 65 | 80 | 100 |
| Four independent histories combined | 90 | 130 | 180 |

1. Establish resident throughput, complete scalar traces and roofline.
   Compare scheduling and cache mechanisms with the external engines.
2. Prioritize avoidable stalls and repeated host round trips on the critical path.
3. Recheck resident compute, narrow products, attention, head and graph opportunities.
4. Measure expert placement, overlap and the cost of each tier.
5. Qualify speculation and independent requests separately, including B=8.
   Keep the [existing MTP controls](../inkling2-small-results.md#four-component-native-prefill-into-mtp1-16-december-2026).

Use the nine workload families in the campaign, 128 through 32,768
input tokens and 128, 512 and 2,048 outputs where supported. Separate
cold from warm, changing prompts from repeated prompts and traces from
timings. Use paired control / candidate / control runs with six or more
warm observations. Check tokens, logit digests, routing, rollback and
state before accepting speed. Include tail latency, memory, traffic,
power and energy in qualification. Require regression and soak evidence
before recommending a configuration.

## 17 December · 00:08 CET · Resident expert ceiling

Run dec17resident1/run.sh with the [matched-shape recipe](../../design/inkling2-small.md#matched-resident-experts)
and `-DIFN_SMALL_EXPERT_CHANNELS` on both builds under the GPU UUID
guard. CUDA 13.5, sm_120a, driver 620.70.10. Both 300 W Max-Q cards
were idle and inference was inactive. Serialize devices and run native
shapes, matched shapes, native shapes again. Binary SHA-256 prefixes
527df0217748 and fbbcdabf279a. Each CSV has 12 paired samples per cell
after three warm-ups, 32 invocations per sample, rotating 64 banks.
All fixture checks passed. The table covers one token and eight experts.
Times are medians in microseconds. Efficiency is median paired Mini time
divided by Small time, multiplied by four only at native sizes.

| GPU | Format | Mini | Small | Small return | Native efficiency | Matched width Small | Matched efficiency |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | NVFP4 | 23.45 | 138.09 | 138.77 | 67.9% | 41.59 | 56.1% |
| 0 | MXFP8 | 44.27 | 274.89 | 277.25 | 64.3% | 71.94 | 61.6% |
| 1 | NVFP4 | 23.46 | 138.81 | 139.17 | 67.6% | 41.70 | 55.9% |
| 1 | MXFP8 | 44.48 | 276.28 | 277.72 | 64.3% | 72.26 | 61.3% |

Small's exact scalar projections, activation and ordered sum cost an
estimated 7.72–7.79 ms for 40 NVFP4 and 8 MXFP8 layers. Matching
Mini's work rate would put those operations near 5.2 ms. The potential
saving is about 2.6 ms per step, far short of the entire gap to a 25 ms
step. Mini uses different intermediate precision and fused kernels.
Synthetic resident banks exclude the router, refill, attention and
state. Use this estimate to prioritize full-request profiling. It
does not qualify changing scalar arithmetic.

## 17 December · 00:11 CET · Decode strategies checked in source

- [Maya](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ik2/ik2_main.cu#L11858-L11915)
  splits expert ownership, dispatches uploads on two streams, starts
  resident work before waiting on each copy event, then joins the peer.
  Compare time from router completion to first upload and concurrent
  work against the existing split decoder. This topology keeps attention
  and KV on GPU 0. Account for the resulting unequal free space.
- [Basalt](https://github.com/jesdga95/basalt/blob/2e7dafa63abc662e74090e994f3b85f041bdbbf3/src/models/inkling2/session_forward.cpp#L145-L164)
  estimates next-visit routes and defers speculative L2 traffic on
  long full attention. [Strata](https://github.com/Niko1221/Strata/blob/a88dd186889428aff77f9c1d2ad24974d06e2957/engine/src/inkling2/cuda/ink_rtx5090_kernels.cuh#L2750-L2789)
  starts down-weight prefetch from gate/up blocks. A resident cache
  line and a missing 17–31 MiB expert have very different costs.
  Check prediction precision and useful lead time before spending PCIe
  bytes. Neither source establishes a Small speed on this machine.
- [2fast2inkling](https://github.com/thepiglab/2fast2inkling/blob/15202d56414d0bc84ef1c755672d3a6f4d6af9a7/patches/sm120/srt_models_inkling2.diff)
  replicates the LM head to avoid a logits gather. The existing scalar
  path has a single head owner. Replication would consume cache space
  without removing a gather. Revisit only if the partition changes.

Independent analysis only. No external code imported.

## 17 December · 00:09–00:16 CET · Unmodified 8K scalar decode

Run dec17solo1/run.sh from the campaign root. Host 3fbad19eb6ed,
CUDA e6cab98dece7 and text driver fb1491a78e44. Use native07/env.sh
under the serial reservation, then

```bash
export CUDA=$PWD/../nativeLtpair/nv.so HOST=$PWD/../dense512pair/layerhost.so
export MAYA_TC=native-nvfp4x4-f32-v1 EXPERT_PINNED_MIB=61432 NO_PEER_ACCESS=1
export INKLEBERRY_TEST_GUARD_STDERR=1 OPENBLAS_NUM_THREADS=6 OMP_NUM_THREADS=6
unset SCAN_KEEP_ROWS PREFETCH_YIELD PROMPT_PREFETCH
export TC_OUTPUTS=512 DECODE_LOCAL_LRU=ranked LENGTH=8192 REPEAT=7 SUITE=dev TC_TURNOVER=0 OUT=$PWD/trial
bash tools/benchmark_small_campaign.sh extended
python3 -B tools/benchmark_small_campaign.py summarize trial/long8192/generation.json
```

The generated C workload is deliberately repetitive. All seven
generations agreed on 512 output IDs (62 distinct) and prompt and
committed logit hashes. This diagnoses the engine under a fixed
routing pattern. Use repository source separately to test generality.

| Sample | TTFT s | Decode tok/s | End-to-end output/s | GPU 0 / 1 decode uploads GiB |
|---|---:|---:|---:|---:|
| First | 25.58 | 20.75 | 10.20 | 43.85 / 169.10 |
| Six warm, median | 11.33 | 21.57 | 14.71 | 35.21 / 143.13 |

TTFT excludes initialization. Warm decode counts 511 transitions per
generation and ranged from 20.12 to 21.98 tok/s. Pooled token intervals
were 41.58 / 78.61 / 126.66 ms at p50 / p95 / p99. Peak GPU samples
90,700 / 91,244 MiB, maximum RSS 297,861,160 KiB. No reported swaps.
Repeat five included 4.72 GiB of process reads in prefill and 1.99 GiB
during decode. Retain the slow repeat. This is not a storage-free
performance control. Each warm transition required 357.38 MiB on
average. GPU 1 took 80% of these bytes. At the historical single-link
53.6 GiB/s pinned rate that costs 6.51 ms if serialized. Only 122.33
MiB arrived from pinned memory per transition.

### Warm Nsight Systems attribution

In dec17ns1 use the same environment, a new OUT directory and
`PROFILE_WARM=1 bash tools/benchmark_small_campaign.sh profile-extended`.
The trace covers the second generation. Analyze with

```bash
python3 -B tools/analyze_small_campaign.py --warm-refills \
    trial/long8192.sqlite ../dec17solo1/trial/long8192 >layers.json
```

Both requests matched IDs, logit digests and per-GPU prefill pick
counts. Trace bytes reconciled with its own process. GPU 1 uploaded
101,523,456 bytes more than in the untraced repeat. GPU 0 matched.
Use this trace for attribution only. The 511 steps include 24,528
post callbacks. On one full miss the driver used eight scalar expert
calls and one convolution after the post callback. Include that path
in the layer interval. Reject malformed fallback groups, transfers
outside their layer and disagreement with per-device cache counters.

| Disjoint wall time | ms/step |
|---|---:|
| Kernels only | 19.852 |
| Copies only | 11.896 |
| Copies and kernels | 0.002 |
| Neither | 15.052 |
| Total | 46.802 |

The two GPUs recorded zero simultaneous kernel or copy time.
Per step there were 1,110 launches and 192 stream synchronizations.
BF16 projection kernels took 8.40 ms, exact expert products 7.00 ms,
value products 1.94 ms and attention scores 0.94 ms. These are parts
of kernel time. Idle intervals outside CUDA runtime calls accounted
for 7.78 ms. Another 4.45 ms of idle time fell inside copy calls
and 1.54 ms inside allocation and free. These figures exclude device
activity during those calls.

| Layers | Upload GiB | Minimum hit-only visits per layer | Estimated excess ms/step | Copy without kernels ms/step |
|---|---:|---:|---:|---:|
| 0–23 | 35.21 | 404 | 4.93 | 3.46 |
| 24–39 | 85.05 | 256 | 7.11 | 4.59 |
| 40–47 | 58.18 | 296 | 5.15 | 3.55 |

Subtract each layer's median hit-only visit from each visit with
uploads. The signed difference includes transfer, scheduling and
changed work. Replacing all such visits with their hit medians would
leave about 29.6 ms per step (33.8 tok/s). Removing all idle time
alone leaves 31.75 ms (31.5 tok/s). These scenarios overlap. Holding
the traced kernel union fixed, 40 tok/s leaves only 5.15 ms for all
uncovered movement and gaps. Reaching 60 tok/s also requires less
serialized device work. Prioritize a shorter device-resident path
and concurrent transfers before changing the resident arithmetic.

## 17 December · 00:16–00:24 CET · Repository C source and link limits

Repeat the 8K commands with `SUITE=corpus`. Link
`../cktim1/corpus` as `corpus` and check `sha256sum -c ../cktim1/input.sha256`
first. Raw dec17real1 and dec17realNs1, shell SHA-256 prefix
fc4cbed67144. The source combines weight recipes, tokenizer,
stream and Inkling code. All seven generations agreed on 512 output
tokens (87 distinct) and prompt and committed logit digests.

| Sample | TTFT s | Decode tok/s | End-to-end output/s | GPU 0 / 1 decode uploads GiB |
|---|---:|---:|---:|---:|
| First | 39.67 | 16.49 | 7.25 | 118.00 / 143.73 |
| Six warm, median | 12.09 | 19.95 | 13.60 | 117.67 / 116.21 |

Warm decode range 17.83–20.01, pooled intervals 45.18 / 83.81 /
136.60 ms at p50 / p95 / p99. Median warm prefill 678 tok/s on
this repeated prompt with ranking and decode enabled. The distinct
21,800-token scan is a separate prefill regression gate.
Sampled peaks 90,702 / 91,270 MiB, 333,638,748 KiB maximum RSS and no
reported swap. First request read 75.58 GiB. First repeat read 0.85
GiB. Last five reported zero storage reads. Traffic split changed
from 20/80 to 50/50 across prompts at the same layer cut.

Trace matched predictions, logits, picks and its own byte counters.
Compared with untraced repeat two, additional GPU uploads were
35,831,808 and 50,761,728 bytes. Disjoint wall components in ms
per transition were kernel only 19.910, copy only 16.080, both
0.003 and neither 16.673. The two devices had zero simultaneous
kernel or copy activity. About 1,123 launches and 210 stream
synchronizations per step. Of the 16.673 ms idle, 8.18 ms fell
outside the CUDA runtime, 5.60 inside copy calls, 1.46 inside
allocation/free. Replacing miss times by the layer hit medians
leaves 29.98 ms, or 33.4 tok/s. That result is close to the
synthetic estimate despite the very different traffic split.

### Can whole experts use both PCIe links?

Use `--warm-refills` with the two traces above. The analyzer groups
the eight selected slots by layer and step, checks device ownership,
matches every layer visit to the enclosing step and reconciles payloads,
misses and route misses with the corresponding cache. Files layers.json
in each trace directory. Recompute the timer from the trace, never
from nominal occupancy. The following **modeled** service times use
the observed miss histograms and assume pinned sources, no overhead
and no inter-layer prefetch.

| Prompt | Visits with misses | One miss | One link ms/step | Ideal whole experts | Ideal split weights |
|---|---:|---:|---:|---:|---:|
| Generated C | 6,286 | 4,356 | 6.52 | 4.99 | 3.26 |
| Repository C | 8,441 | 5,737 | 8.54 | 6.46 | 4.27 |

For k misses within one layer, count k units at 53.6 GiB/s on one
link, ceil(k/2) at the same rate when independently balancing whole
experts on each visit, or k at 107.1 GiB/s for ideal half weights.
Units are 17,915,904 bytes before layer 40 and 32,845,824 after.
There is no allowance here for rebalancing, registration cost or
communication. Copy time can overlap with resident work. Only 18%
of actual repository C decode payload came from pinned memory.
Whole-expert placement alone can save at most about 2.08 ms of the
modeled pinned transfer time at this miss pattern. Avoid assuming a
twofold transfer speedup for a balanced total across the request.

The [logical weights](../../design/inkling2-small-optimization.md#resident-speed-targets)
cost approximately 13.1 ms per step at the earlier measured 1,470 GB/s
device copy rate, before KV, intermediate reads and cache effects.
Logical bandwidth differs from hardware DRAM traffic. The current
driver restricts profiler counters to administrators and noninteractive
sudo was unavailable. No tensor-pipe or DRAM counter claim.

## 17 December · 00:23–00:26 CET · Energy counter qualification

Raw dec17hu1. Keep the scalar recipe and set `SUITE=held`,
`TC_OUTPUTS=128` and `INKLEBERRY_SMALL_ENERGY=1`. The test-only meter
opens NVML by the two UUIDs in CUDA_VISIBLE_DEVICES. It reads cumulative
millijoules before and after each phase outside the throughput timers.
The first prediction belongs to prefill. Both boards count even while
waiting. No subtraction for idle power. These are board readings,
excluding CPU, RAM, SSD and conversion losses at the wall.

Warm Hungarian 8,192-token prompt, six repeats after startup. Median
TTFT 9.41 s, median decode 21.36 tok/s (18.18–21.60), p50/p95/p99
38.18/97.46/156.92 ms. Median combined decode power 284.63 W and
13.41 J per committed transition (13.12–14.48), using the sum of
`decode_board_mj` divided by 127,000. First request 35.56 s TTFT,
12.70 tok/s and 18.76 J per decode transition. First repeat read
0.95 GiB across both phases. All seven 128-token generations matched
each other on ID sequence and digests. Energy collection was disabled
on the two preceding panels. No cross-panel speed comparison.
Both cards returned to idle. The pre-existing inference service stayed
inactive and host metrics remained active.

## 17 December · Pageable expert refill

The scalar trace above leaves 235 MiB per transition in pageable
memory on generated C. At 23 versus 45 GiB/s that difference alone
could save about 4.9 ms per step, assuming no additional host stalls.
A 25 ms step still requires work beyond staging.

### CPU placement screen

Raw directories dec17dma1, dec17dmaSpread and dec17dmaWC under the
campaign root. Each run.sh contains the standalone probe, build and
UUID guard. The first two use the same probe.c (SHA-256 b7275e00efed).
Run each GPU separately. Use eight OpenMP threads, active waiting and
32 payloads with four discontiguous extents per sample. Rotate five
chunk sizes from 256 KiB through 4 MiB and two store policies between
synchronous controls. Compare the last payload of each sample byte
for byte. Drop one warm-up and take eight sample medians. Each cell
shows microseconds per expert on GPU 0 / GPU 1.

| Upload | NVFP4 17,915,904 B | MXFP8 32,845,824 B |
|---|---:|---:|
| Synchronous, spread, first control | 740 / 734 | 1,278 / 1,276 |
| 1 MiB chunks, cores 16–23 | 687 / 685 | 1,256 / 1,258 |
| 1 MiB chunks, cores 4,12,20,28,36,44,52,60 | 372 / 363 | 655 / 654 |
| Spread, non-temporal stores | 499 / 500 | 915 / 913 |
| Spread, write-combined buffers, ordinary stores | 495 / 494 | 914 / 912 |
| Synchronous, spread, return control | 744 / 736 | 1,283 / 1,279 |

The fastest setup used ordinary memcpy and one thread per L3 group.
Each of three pinned slots waits for its own copy event before reuse.
This screen reads anonymous memory and keeps workers active. The
decoder reads mapped weights and can incur faults and worker wakeups.

### Scalar integration

Use the generated C scalar command above with `TC_OUTPUTS=128`,
`EXPERT_PINNED_MIB=61424` and `INKLEBERRY_SMALL_ENERGY=1` for every
arm. In the middle process only, build the test helper and export
the two staging variables before launching the campaign.

```bash
c=/usr/local/cuda-13.5
gcc -O3 -std=c11 -Wall -Wextra -Werror -fPIC -shared -pthread \
  -I"$c/include" test/inkling2_small_decode_stage.c -L"$c/lib64" \
  -Wl,-rpath,"$c/lib64" -lcudart -o stage.so
export INKLEBERRY_SMALL_DECODE_STAGE=$PWD/stage.so
export INKLEBERRY_SMALL_STAGE_CPUS=4,12,28,36,44,52,60
```

Reserve the seven additional cores explicitly on core-1. These
workers bind outside the owner's 16–23 CPU mask. The owner copies
one eighth of each chunk. Workers wait briefly between chunks and
sleep between bursts. Each device owns three 1 MiB pinned buffers
and one nonblocking stream. This brings combined explicit expert
pins to 61,430 MiB within the previous 61,432 MiB limit. Existing
pinned experts bypass staging. The owner retires any old reader
before reuse and drains the stream before publishing the replacement.
Only the CPU copy and DMA of different chunks overlap within one
expert. No next-expert prediction, cache policy or arithmetic change.

Scratch screen dec17Control1 / dec17Chunk1 / dec17Control2 used a
temporary copy team. Warm medians 18.33 / 22.46 / 18.55 tok/s.
The first control incurred 12.92 GiB of process reads across warm
requests. The second control had zero. Exclude dec17ChunkB (three
pilot requests) and dec17ChunkA (scratch compilation error).

The maintained implementation is 9cda18f. Launch under the same
two-device lock after separately checking each UUID with the idle
guard. The first sanitizer wrapper (dec17StageCheck1) masked GPU 1
and failed on invalid device ordinal. dec17StageCheck2 preserved
both devices and reported zero CUDA memcheck errors.

```bash
gcc -O3 -std=c11 -Wall -Wextra -Werror -pthread -I"$c/include" \
  test/inkling2_small_decode_stage_test.c -L"$c/lib64" \
  -Wl,-rpath,"$c/lib64" -lcudart -o stage-test
"$c/bin/compute-sanitizer" --tool memcheck --error-exitcode 99 \
  ./stage-test 4 12 28 36 44 52 60
```

The test exercises partial worker creation failure, a rejected size
mismatch and 32 byte-checked uploads per GPU with fresh and reused
slots. Inputs include sub-stripe, exact chunk and nonaligned tails.

### Matched results

Run from the campaign root with the comparison tool at 9cda18f.
The first control uses the prior scalar driver at 6921478. The
return control uses the updated driver with staging off.

```bash
python3 -B tools/benchmark_small_campaign.py compare-decode-stage \
  {dec17Control2,dec17Stage1,dec17Control3}/trial/long8192/generation.json
```

All three arms used the same loaded host and CUDA libraries
(3fbad19eb6ed and e6cab98dece7). Each process served seven requests,
each with a fresh 8,192-token prefill and 127 committed decode
transitions. The first output is charged to TTFT. Warm figures use
six request medians and pooled nearest-rank token intervals. Board
energy excludes the extra CPU work. CPU is whole-process including
startup, with 100% representing one core.

| Generated C | First tok/s | Warm tok/s | TTFT s | p50 / p95 / p99 ms | J/transition | CPU |
|---|---:|---:|---:|---:|---:|---:|
| Before | 14.58 | 18.55 | 9.56 | 46.58 / 101.39 / 153.08 | 14.92 | 126% |
| Staged | 18.56 | 22.59 | 9.53 | 40.09 / 73.39 / 109.73 | 13.26 | 182% |
| After | 14.72 | 18.57 | 9.55 | 46.54 / 101.34 / 153.42 | 14.90 | 126% |

Warm decode improved 21.75% and 21.61% against the two controls.
Paired bootstrap 95% intervals were +21.40–21.94% and +21.19–22.07%.
These quantify repeatability on one prompt. All warm arms recorded
zero process storage reads and median 566.08 MiB per transition,
170.08 MiB already pinned. The candidate staged all 399,763,537,920
pageable decode bytes across seven requests. Tokens, both logit hashes,
prompt pick counts, hits, misses and per-device upload bytes matched.
Peak sampled VRAM was 89,198 / 89,316 MiB versus 90,692 / 91,254 MiB
in controls. Sampling can miss transient peaks. Peak RSS was
296,848,060 KiB versus 296,810,104 / 296,808,624 KiB.

### Held-out Hungarian

Same recipe with `SUITE=held` throughout and no tuning. Raw directory
dec17HuStage1 includes run.sh, comparison.json and dev-comparison.json.
From that directory run the following command.

```bash
python3 -B tools/benchmark_small_campaign.py compare-decode-stage \
  {before,staged,after}/long8192/generation.json
```

| Hungarian | First tok/s | Warm tok/s | TTFT s | p50 / p95 / p99 ms | J/transition | CPU |
|---|---:|---:|---:|---:|---:|---:|
| Before | 14.14 | 21.32 | 9.45 | 37.84 / 93.79 / 122.97 | 13.60 | 118% |
| Staged | 18.95 | 25.30 | 9.43 | 34.53 / 70.69 / 79.54 | 12.44 | 170% |
| After | 12.05 | 21.06 | 9.45 | 40.61 / 96.34 / 148.22 | 13.71 | 126% |

Both comparisons passed the same output, traffic and slot accounting
checks. Warm throughput improved 18.66% and 20.14%. Paired bootstrap
95% intervals were +16.31–23.12% and +17.55–35.13%. Warm median
397.89 MiB per transition included 114.36 MiB already pinned. The
first control recorded 0.734 GiB process reads across warm requests.
The candidate and return control recorded zero. Peak sampled candidate
VRAM 90,854 / 91,264 MiB and RSS 287,014,668 KiB. Both GPUs returned
to idle, metrics stayed active and inference remained inactive.

Retain as an opt-in scalar experiment. The additional CPU demand and
core reservation matter on a shared host. The main gain comes from
moving the same bytes faster. There is still no overlap between
separate misses in this uploader. At 25.30 tok/s the Hungarian run
takes 39.5 ms per step and needs another 14.5 ms reduction to reach
40 tok/s. Measure the remaining critical path with staging active
before changing expert scheduling. Longer continuations, the 21,800
fresh rotation, MTP and independent requests remain separate gates.

## 17 December · 00:55 CET · Warm staged scalar trace

Raw dec17StageNs1. Reuse the staged generated C recipe above, replacing
the launch and analysis with

```bash
PROFILE_WARM=1 bash tools/benchmark_small_campaign.sh profile-extended
python3 -B tools/analyze_small_campaign.py --warm-refills \
  trial/long8192.sqlite ../dec17Stage1/trial/long8192 >summary.json
```

The second generation matched its control on IDs, prompt and full
logit hashes and prompt pick counts. It uploaded one more NVFP4
expert on each GPU. The trace matched the profiled process's byte and
miss counters, including the per-device count at every DMA size. The
staged portions of NVFP4 / MXFP8 use 16 / 30 complete chunks plus
four tails each. Direct uploads still have four banks. Both kinds
now appear as pinned memory in CUPTI. Count 76,190,367,744 bytes in
127 steps. Of that, 53,541,679,104 bytes passed through the ring.

| Disjoint wall components | ms/step |
|---|---:|
| Kernel only | 19.854 |
| Copy only | 12.163 |
| Both | 0.006 |
| Neither | 17.741 |

Total traced 49.76 ms/step versus 44.44 ms untraced for this repeat.
The timeline has 1,126 kernel launches, 238 stream waits and 461
event synchronize calls per step. Avoid extrapolating profiler
overhead into the product. BF16 projections used 8.40 ms, FP32
expert products 7.04 ms and attention values and scores 2.86 ms.
Neither GPU worked simultaneously with the other. Expert copies
exposed 11.84 ms per step. With these observed routes, 53.6 GiB/s
would require 10.42 ms. The two-link lower bound is 7.45 ms with
ideally balanced whole experts per layer or 5.22 ms with freely
divisible payloads at 107.1 GiB/s. Those assume no extra coordination,
no changed residency and no overlap with compute.

A staging-only improvement to single-link saturation could recover
roughly 1.4 ms here. The post callbacks contain 10.42 ms of inactivity
per step including host work and profiling cost. They must be assessed
together with computation and transfer. Using the earlier layer
hit-median method leaves 29.31 ms/step even if every miss were free.
Keep measuring the resident path as well as transfer policy.

## 17 December · 00:59–01:12 CET · Longer scalar continuation

Raw dec17C512Stage1 at ba1cef3 with the profile guard in 72a2c4b.
Use dec17HuStage1's three-arm recipe with SUITE=dev and TC_OUTPUTS=512.
The launch used extended mode without profiling. The comparison command
in the held-out section works from this directory too. Each phase has
one startup request and six warm requests. Decode counts 511 intervals
per request after the first token.

| Generated C | First tok/s | Warm tok/s | TTFT s | p50 / p95 / p99 ms | J/transition | CPU |
|---|---:|---:|---:|---:|---:|---:|
| Before | 18.07 | 22.38 | 9.65 | 40.85 / 73.04 / 110.17 | 13.05 | 115% |
| Staged | 23.75 | 25.97 | 9.57 | 36.12 / 54.96 / 77.15 | 12.39 | 188% |
| After | 19.87 | 22.52 | 9.65 | 40.73 / 75.58 / 122.82 | 13.25 | 114% |

All 21 generations matched IDs, logit digests and prompt pick counts.
Hits, misses and per-device traffic matched between arms. No sampled
swap. Warm median 357.38 MiB per transition including 122.33 MiB pinned.
Warm total storage reads were 0.144 / 0 / 0.022 GiB. Staged warm range
25.94–25.99 tok/s. Median gains +16.03% and +15.28%, paired bootstrap
95% intervals +15.04–20.75% and +14.99–22.79%. Peak GPU samples
90,700 / 91,244 MiB throughout. RSS peaks 297,072,356 / 296,656,244 /
297,525,508 KiB. Retain the option for longer tests. No evidence here
for an automatic placement policy or lower whole-system power.

## 17 December · 01:12 CET · Scalar NVFP4 output channels

Would sharing one input load across adjacent output channels help
the exact scalar projection as it did for four-row prompt work?
Scratch dec17Channel2/run.sh builds a test variant of
ifn_small_exact_expert_linear with one row and one, two or four
outputs per warp using the resident fixture. The first build in
dec17Channel1 failed on two unused fixture helpers. Reference those
explicitly and keep warnings fatal. CUDA 13.5, sm_120a, fmad disabled.
Source SHA-256 prefix 09806e2b653e. Each cell gives GPU 0 / 1 medians
in microseconds. Rotate variants, three warm-ups and twelve samples,
32 launches per sample rotating groups of eight of 64 banks. Compare
the final output of each sample bytewise to the one-channel kernel on
randomized weights, scales and inputs. All sampled comparisons passed.

| Picks | Up x1 | Up x2 | Up x4 | Down x1 | Down x2 | Down x4 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 11.65 / 11.71 | 13.84 / 13.76 | 19.58 / 19.49 | 7.07 / 7.07 | 8.35 / 8.32 | 10.85 / 10.77 |
| 2 | 30.98 / 30.94 | 35.62 / 35.61 | 45.58 / 45.55 | 12.74 / 12.70 | 11.68 / 11.65 | 12.96 / 12.89 |
| 4 | 54.13 / 53.70 | 75.49 / 75.75 | 79.13 / 80.17 | 31.04 / 30.89 | 34.93 / 35.09 | 32.64 / 32.73 |
| 6 | 94.08 / 92.53 | 95.81 / 96.34 | 119.04 / 120.69 | 48.13 / 47.80 | 44.45 / 44.40 | 52.04 / 51.96 |
| 8 | 123.33 / 122.32 | 130.01 / 130.37 | 165.87 / 167.75 | 64.05 / 63.67 | 61.41 / 61.34 | 76.69 / 76.60 |

Reject wider scalar dispatch. Up regressed at every tested width.
Two-channel down improved selectively, but the eight-pick gain across
40 visits would total only about 0.1 ms per step. No changes to the
checked-in kernels. Both GPUs returned to idle and inference stayed
inactive. The next architectural question is how much refill latency
can be hidden across layers without changing route order or evicting
useful weights.

## 17 December · 01:14–01:17 CET · Reusing opposite-device hits

Could the GPU that prefills half the experts serve its remaining
hits while the layer owner computes local picks? Raw dec17RankPeer1
enables the existing mixed peer path in the staged C 8192 / 128
recipe (DECODE_PEER=1). Its temporary driver 4a0ff7057921 accepts
this combination of CLI options. No kernel changes or peer mappings.
Use the same CUDA binary as dec17Stage1, with individual remote row
returns. Compare only after removing the peer tag and matching every
other setting. All seven requests matched output IDs, both digests,
prefill counts and zero swap. The owner still adds rows in route order.

| Request | Peer calls | Delegated rows | GPU 0 / 1 decode upload GiB | Decode tok/s |
|---|---:|---:|---:|---:|
| First | 3,589 | 11,035 | 19.97 / 86.51 | 18.45 |
| First repeat | 131 | 188 | 26.28 / 57.12 | 19.77 |
| Last repeat | 121 | 184 | 20.11 / 49.86 | 22.59 |

The last repeat delegated only 184 of 48,768 selections. The cache
order deliberately evicts off-stage weights first. The peer helper
also waits for the return before starting refills. Warm medians were
22.40 vs 22.59 tok/s on the earlier staged control, with p95/p99
78.28/122.87 vs 73.39/109.73 ms. Median traffic changed only from
566.08 to 564.77 MiB per transition. The candidate read 0.061 GiB
across warm requests. Peak samples 90,866 / 91,254 MiB and RSS
296,856,076 KiB. No meaningful improvement. Reject this combination
at screening. These results concern opportunistic hits under local
ownership. They do not measure simultaneous refills on two GPUs.

## 17 December · Two independent histories with staged decode refills

Hypothesis: parallel striped refill can overlap the two host copies
without sharing a staging ring between concurrent owners. Use 654955e
on top of the original scalar helper. Each GPU has a dedicated team
of seven additional CPU workers. Each team allocates both rings for
compatibility with the scalar helper, so charge 12 MiB even though
only six slots are used. Prompt scans keep the previous upload path.
The two histories share weights and joint expert work. Their prefills
run sequentially, then both emit together until one retires. There is
no draft or temporal verification in this test.

Use the scalar build command above and the same native07 environment,
host and CUDA libraries as dec17solo1, with the verified corpus linked
from ../cktim1/corpus. Set a fresh OUT per arm. Run serial once per
pin setting, then protected with and without the two staging variables.

```bash
export EXPERT_PINNED_MIB=61416 PROMPT_PIN_AFTER_MIB=157696 NO_PEER_ACCESS=1
# For the mapped comparison instead use
# export EXPERT_PINNED_MIB=0
# unset PROMPT_PIN_AFTER_MIB
export TC_OUTPUTS=128 DECODE_LOCAL_LRU=1 LENGTH=8192 REPEAT=3 SUITE=dev TC_TURNOVER=corpus
export TC_PAIR=protected  # serial for the six isolated controls
# Staged process only
export INKLEBERRY_SMALL_DECODE_STAGE=$PWD/stage.so
export INKLEBERRY_SMALL_STAGE_CPUS=4,12,28,36,44,52,60,5,13,29,37,45,53,61
bash tools/benchmark_small_campaign.sh extended
python3 -B test/inkling2_small_tc_pair.py "$SERIAL/pair8192/generation.json" \
  "$OUT/pair8192/interleaved.json"
```

Raw directories below use prefix dec17B2. The helper SHA-256 starts
with f8145faad052. The initial pinned experiment ran ctl, trial,
return. Mapped pilot mapped came next, then the integrated pinned
run live. Both pilots used scratch bindings without the final
provenance tag. The integrated comparison also checks the tag, both
GPUs' staged bytes and the absence of prompt staging.

The first pair uses 8,192 and 8,191 tokens, followed by C/docs and
Python/CUDA pairs of 8,192 each. Include the first pair. Decode is
762 useful transitions divided by total decode seconds. End to end
uses 768 outputs divided by summed pair wall time, excluding startup.
ITL pools 762 consecutive per-lane intervals including the first
lane's wait for the other prefill. Reads are process storage reads
during decode only. GPU peaks use 500 ms sampling. CPU and maximum
RSS cover the process, including prompt work and mapped pages.

| Run | Decode tok/s | End to end tok/s | ITL p50 / p95 / p99 ms | Reads GiB | GPU peaks MiB | RSS GiB | CPU |
|---|---:|---:|---|---:|---|---:|---:|
| ctl | 12.66 | 4.34 | 147 / 267 / 365 | 18.12 | 90870 / 89316 | 354.6 | 144% |
| trial | 19.82 | 6.39 | 96 / 144 / 187 | 3.10 | 90872 / 89320 | 360.8 | 221% |
| return | 11.21 | 4.17 | 159 / 337 / 442 | 16.86 | 90870 / 89314 | 343.3 | 116% |
| mapped | 20.82 | 6.39 | 90 / 141 / 193 | 0.84 | 90690 / 91260 | 361.6 | 235% |
| live | 17.41 | 5.11 | 100 / 199 / 254 | 6.48 | 89124 / 89316 | 350.7 | 205% |
| mapCtl | 15.36 | 6.64 | 122 / 205 / 288 | 0.026 | 90876 / 91258 | 362.0 | 146% |
| mapLive | 21.75 | 7.88 | 87 / 132 / 170 | 0 | 89116 / 89290 | 362.1 | 276% |
| mapReturn | 15.54 | 6.86 | 118 / 208 / 284 | <0.001 | 90876 / 89282 | 362.0 | 149% |

Use the last three rows to assess the change. The earlier pinned
runs saw substantial differences in storage traffic and memory
pressure. The mapped control / candidate / control ran with no
persistent pinned expert cache. Both serial references agreed across
all six prompts on generated tokens, prefill and continuation logit
digests and prompt dispatch counts. Each integrated pair run matched
its corresponding serial results. No swap was observed in the timed
intervals. Both GPUs returned to idle and the inference service stayed
inactive.

| Pair | Control tok/s | Staged tok/s | Return tok/s | Staged second lane TTFT (s) | Staged decode H2D experts (GiB) |
|---|---:|---:|---:|---:|---:|
| First | 17.86 | 23.87 | 17.98 | 26.73 | 151.45 |
| C + docs | 12.88 | 18.96 | 12.79 | 18.83 | 257.97 |
| Python + CUDA | 16.20 | 23.12 | 16.88 | 16.88 | 164.71 |

Staging raised aggregate decode 40–42% at the cost of roughly 1.3
additional host cores on average. Each lane delivered 10.88 tok/s
during paired decode. Serial mapped execution delivered 15.37 tok/s
across the six isolated runs. The combined improvement comes with
higher per-request latency. The mapped candidate and return each
uploaded 574.123 GiB with an 89.62% hit rate by selection. One miss
moved between devices on each of the last two pairs. The candidate
staged every byte on both devices, read zero storage bytes during
decode and took 35.03 s versus 49.03 s on return.

Keep this opt-in. Three distinct pairs cannot establish sustained
performance, energy efficiency or a default policy. The 65 tok/s
goal requires 49 GiB/s of expert traffic alone at 0.753 GiB per
useful transition. The candidate averaged 16.39 GiB/s over decode
including computation. Measure concurrent transfer and resident
expert work on this path before changing placement. Preserve the
unstaged control and repeat on longer workload rotations.

## 17 December · 01:46 CET · Striped B=2 overlap trace

Raw dec17PairStageNs. Use the mapLive recipe above with 196f47d,
replace extended with profile-extended and keep the three-pair
serial comparison. Analyze the second pair against mapLive.

```bash
python3 -B tools/analyze_small_campaign.py --paired \
  protected/pair8192.sqlite ../dec17B2mapLive/protected/pair8192 >summary.json
```

All six lanes matched tokens, both logit digests and prompt dispatch
counts. The trace reconciled each device's DMA size histogram,
including bank tails. Of 6,096 joint callbacks, 5,161 uploaded weights
and 2,643 uploaded to both devices. Total expert uploads were
277,182,922,752 bytes. Use the 14.013 seconds between first and last
paired step boundaries for attribution. The 24.293 seconds reported
by the profiled caller include profiler overhead. Use unprofiled
processes for throughput.

| Activity across both cards | Wall seconds | ms per paired step |
|---|---:|---:|
| Kernel only | 3.404 | 26.81 |
| Copy only | 5.166 | 40.67 |
| Both | 0.008 | 0.07 |
| Neither | 5.434 | 42.79 |

Expert uploads overlapped kernels for 5.04 ms in 5.021 seconds of
DMA activity. Both cards uploaded simultaneously for 1.166 seconds.
The paired path already calls ifn_small_cuda_ep_begin to launch
resident projections before refilling. The first expert DMA began a
median 314 microseconds into a callback with misses. Within those
callbacks the union of expert projection kernels was 777 ms before
the first DMA, 5 ms between first DMA start and last DMA finish,
and 254 ms afterwards. Callbacks with no uploads added 175 ms.
The DMA window includes gaps. Even hiding every projection currently
before the first DMA could save at most 5.5% of traced time at fixed
costs. Moving launches earlier alone has little room to help.

The joint callbacks accounted for 9.462 seconds, including 3.030
seconds without recorded device work. Across the trace, 18,576
cudaMemGetInfo, 5,075 cudaMalloc and 4,673 cudaFree calls accounted
for 344, 304 and 257 ms of exclusive idle attribution respectively.
Do not add those intervals to the wall totals. The next experiment
tests whether the segmented eviction policy can recycle more slots
without adding enough weight traffic to negate the savings.

## 17 December · 01:49–01:54 CET · Decode slot matching

Use the staged mapLive command with PAIR_MATCH_SLOTS=1 for the
candidate only. This applies Maya's size-specific reuse idea
[discussed in the prefill experiments](../inkling2-small-profiling.md#experiment-with-size-specific-slots)
to the first 32 probation entries. Skip every expert held by the
active pair. Never search the protected segment. If there is no
match, keep the old victim selection and reserve checks. Keep the
prompt policy unchanged. No new CUDA code or memory pool is needed.

Raw directories use the prefix dec17. PairSlot32 is the scratch
pilot (driver 4c41f65085da), with the old policy tag. PairSlotLive
is the integrated run (driver b895ada002da), with explicit policy
stripe-prompt-count-slru90-match32-v1. Checks used the six original
B2mapCtl serial requests, all 768 output IDs, both logit digests,
prompt picks, expert dispatch and per-GPU staged byte counts.
All passed. The two candidate runs each beat both controls in
each of the three pairs.

| Run | Aggregate decode tok/s | End to end tok/s | ITL p95 / p99 ms | New slots | Released slots | Upload GiB |
|---|---:|---:|---|---:|---:|---:|
| B2mapLive | 21.75 | 7.88 | 132 / 170 | 11,704 | 11,029 | 574.123 |
| PairSlot32 | 23.22 | 8.09 | 121 / 157 | 1,848 | 1,198 | 574.173 |
| PairSlotReturn | 22.09 | 7.99 | 129 / 166 | 11,707 | 11,032 | 574.045 |
| PairSlotLive | 23.39 | 8.12 | 121 / 156 | 1,848 | 1,198 | 574.123 |

Compute new and released slots from misses and evictions respectively
minus reused slots, summed over decode tiers. These are inferred counts.
All four runs had zero process storage reads in decode. Live and return
sampled the same GPU peaks of 90,878 / 89,282 MiB and RSS of 362.07 GiB.
CPU rose from 275% to 279%. The live run delivered 11.70 tok/s per
lane in decode. Relative to return it gained 5.9% aggregate decode
and 1.6% end to end. Hits by selection slipped from 89.62% to 89.56%.
Keep this experimental. The unaddressed cost is still moving roughly
0.75 GiB per useful token. Test longer continuations before trading
more cache locality for allocation savings.

Integrated revision a035549.

## 17 December · 01:55–02:10 CET · 512 outputs per history

Retest bounded slot matching after the initial burst of misses.
Use the mapped 8K staged recipe above at b9596f8 with TC_OUTPUTS=512
for all processes. Run the serial oracle without the staging variables.
Under the raw campaign root use dec17LongSerial, dec17LongCtl,
dec17LongSlots and dec17LongAfter in that order. Enable
PAIR_MATCH_SLOTS=1 only in Slots. The latter two runs used the
driver with optional fill tracing (2b4e2dc318a8). Tracing was off for
all timings. The same host, CUDA and staging binaries served both
controls and the candidate. Keep the 8 GiB reserve and 12 MiB of
explicit staging buffers. No persistent pinned expert cache.

The six isolated histories delivered 19.41 decode tok/s. All three
paired runs matched every generated token (3,072), both logit digests
and prompt dispatch counts for each request. No timed swap. As in
the earlier 128-output comparison, include startup and use 3,066
decode transitions. Count all outputs in the end-to-end rate. New
slots are decode misses minus recycled slots.

| Run | Aggregate decode tok/s | End to end tok/s | ITL p50 / p95 / p99 ms | New slots | Expert GiB | Decode storage MiB | CPU |
|---|---:|---:|---|---:|---:|---:|---:|
| Ctl | 23.42 | 15.93 | 82 / 116 / 135 | 38,868 | 1,995.55 | 0 | 357% |
| Slots | 24.86 | 16.60 | 77 / 108 / 127 | 2,863 | 1,997.26 | 0 | 370% |
| After | 23.45 | 15.91 | 82 / 117 / 133 | 38,872 | 1,995.58 | 7.41 | 356% |

The three pairs delivered 26.88, 22.12 and 26.12 aggregate tok/s
with matching enabled. They beat both controls individually. Excluding
the first pair yields 22.52 / 23.96 / 22.54 tok/s. Sampled GPU peaks
were 90,878 MiB on GPU 0 and 91,252 / 89,286 / 91,240 MiB on GPU 1.
Peak RSS was 362.3 GiB throughout. The 6.0–6.1% decode gain survived
longer output despite slightly more uploads. The candidate averaged
12.43 tok/s per lane and the first lane still waited up to 9.20 s
between emissions during the second prefill. The experiment provides
no evidence of interactive fairness or a benefit to scalar decode.
Keep matching opt-in pending more workloads and repetitions.

## 17 December · 02:10 CET · Why the same experts travel again

Raw dec17LongTrace. Repeat LongSlots with
INKLEBERRY_SMALL_TRACE_CONTINUATION=1. Never use these timings to
rank candidates. Record actual fills separately on the two devices
after the uploaders join. With SERIAL pointing at dec17LongSerial/serial
and PAIR at dec17LongTrace/protected/pair8192, run

```bash
python3 -B tools/analyze_small_pair_uploads.py --causes \
  "$SERIAL/pair8192" "$PAIR" >causes_v2.jsonl
python3 -B tools/replay_small_continuation.py --joint --residency-floor \
  --budget-mib 75776 81920 "$PAIR" >floors.jsonl
```

All serial checks passed. The analyzer reconciled every layer's bytes,
each GPU's misses and transfers and the count of picks shared across
lanes. A reload is a miss after at least one previous decode use in
this pair. A lost prompt entry was resident at the decode boundary
but absent on its first decode use. Compulsory bytes were absent at
that boundary and needed for the first time.

| Pair | Total GiB | Compulsory | Lost prompt | Reload | Optimistic striped floor |
|---|---:|---:|---:|---:|---:|
| C / English | 535.95 | 101.02 | 44.09 | 390.84 | 225.71 |
| C / docs | 883.58 | 145.39 | 81.87 | 656.32 | 356.26 |
| Python / CUDA | 577.68 | 123.34 | 72.13 | 382.21 | 226.72 |
| Total | 1,997.22 | 369.75 | 198.09 | 1,429.38 | 808.69 |

Reloads account for 71.6% of bytes. By distance since previous use,
1–8 paired steps cost 5.84 GiB, 9–32 cost 325.21 GiB, 33–128 cost
866.37 GiB and longer gaps cost 231.97 GiB. In the last 127 steps
reloads account for 471.85 of 501.52 GiB. The floor assumes knowledge
of future routes, byte-level eviction, the actual starting contents
and the entire configured expert capacity. Even then 438.95 GiB
beyond compulsory first fills remain. No future information reaches
inference.

Of 73,584 layer visits, 21,784 needed no refill, 32,561 needed one
GPU and 19,239 needed both. GPU 0 received 1,031.41 GiB and GPU 1
965.81 GiB. Despite balanced totals, summing the larger stripe at
each join gives 1,562.13 GiB. At 53.6 GiB/s per card that requires
at least 29.14 s under this bandwidth model. A perfectly divisible
stream at 107.1 GiB/s would take 18.65 s. The difference is only
10.49 s versus 123.35 s of unprofiled decode. These are isolated
transfer bounds. Neither includes compute, CPU staging or stalls.

### Online policy screen

Raw retention.py (SHA-256 prefix 1ba34f526eb7) and screen.txt in
dec17LongTrace. Run PYTHONPATH=test:tools python3 -B retention.py
there. Replay the same picks with the starting payload as a fixed
capacity, demand ranking, held picks and up to 32 slots per queue
for size matching. This excludes real allocator slack and cache
growth. The 90% protected model estimated 2,106.8 GiB versus
1,997.2 measured. Compare policies only within the model.

Raising protection from 90% to 99% reduced the first pair from
565.7 to 525.4 GiB but increased C/docs from 927.1 to 1,408.1 GiB.
Reject that change. Prompt-seeded WindowFrequency with aging modeled
1,983.1 GiB total, down 5.9% from modeled 90% protection, at 9,502
new allocations versus 2,181. This is too little evidence to switch
policies. Prioritize a retention experiment that accounts for
medium-distance reuse while preserving cheap slot recycling.

## 17 December · Frequency-aware slot matching at B=2

The replay above suggested that transferring fewer bytes could cost
more allocations. Cross score buckets in eviction order to find a
same-size slot. Search the first unheld candidate and at most 31
more entries. Fall back to the first unheld candidate. Each GPU
seeds scores from both prompts with 4 × min(7, floor(sqrt(count)/4)).
Decode adds four points per touch up to 31, halving scores after
65,536 touches. Scores survive eviction within the pair.

Raw dec17LongTrace/age2.py (b58a96f438d9) screens five score settings
and four aging intervals. Run as for retention.py above. age3.py
(62e9e05a0a1a) retained the existing seed and predicted 1,982.9 GiB
and 1,330 new slots with cross-bucket matching. The fixed-capacity
simulation ranks candidates. Use the actual allocator for decisions.

### 512 outputs on three pairs

Repeat the 512-output recipe with PAIR_MATCH_SLOTS=1 throughout.
Compare dec17LongSlots against dec17FreqMatch (TC_PAIR=frequency)
and dec17FreqReturn (TC_PAIR=protected). Both new drivers have SHA-256
prefix 3e248938a831. The same dec17LongSerial oracle matched all
3,072 tokens, logit digests and prompt dispatch per arm.

| Policy | Decode tok/s | Warm only | End to end tok/s | ITL p50 / p95 / p99 ms | New slots | Expert GiB | Hit % by count |
|---|---:|---:|---:|---|---:|---:|---:|
| Protected | 24.86 | 23.96 | 16.60 | 77 / 108 / 127 | 2,863 | 1,997.26 | 90.93 |
| Frequency | 25.30 | 24.09 | 16.78 | 76 / 106 / 127 | 1,890 | 1,870.41 | 91.54 |
| Protected return | 24.58 | 23.69 | 16.47 | 78 / 110 / 127 | 2,845 | 1,997.21 | 90.93 |

Only the warm column excludes the first pair. The first pair accounts for 80.5
of the 126.8 GiB avoided versus the first control. Decode gained
1.8–3.0% overall and 0.6–1.7% warm. C/docs delivered 22.12 tok/s
under both initial arms. Peak RSS stayed at 362.3 GiB. Sampled peaks
were 90,878 MiB on GPU 0 and 89,286 / 89,108 / 91,252 MiB on GPU 1.
No process storage reads during decode. Maximum ITL remained 9.2 s.

### 128 outputs with topic and lane changes · 02:24–02:40 CET

Use the same 8K staged recipe. Set the following for all runs.

```sh
export TC_TURNOVER=transitions TC_OUTPUTS=128 LENGTH=8192 REPEAT=7 SUITE=dev
export INKLEBERRY_SMALL_ENERGY=1 NO_PEER_ACCESS=1 DECODE_LOCAL_LRU=1
```

Run dec17ShiftSerial (TC_PAIR=serial, no staging or matching).
Then enable staging and PAIR_MATCH_SLOTS=1 for dec17ShiftCtl,
dec17ShiftFreq and dec17ShiftReturn, setting TC_PAIR to protected,
frequency and protected respectively. Each raw directory contains
run.sh and session.log. The serial driver was 3e248938a831. Paired
drivers match 6dfe0d4 (af560d66b473), with stage.so f8145faad052.
The measured shell wrapper 4575490003bd predates an argument guard
clarification for profiling. All timings used extended without tracing.
From each paired directory run

```sh
python3 -B test/inkling2_small_tc_pair.py \
  ../dec17ShiftSerial/serial/pair8192/generation.json \
  protected/pair8192/interleaved.json
```

All seven pairs per arm matched the serial oracle on 1,792 output
tokens, logit digests and prompt dispatch. Exclude startup from the
table. Six warm pairs contribute 98,304 prompt tokens, 1,536 outputs
and 1,524 decode transitions. Board energy sums both NVML counters
per transition and excludes host power. The serial row provides
context only. The policy comparison is between paired rows.

| Execution | Prefill tok/s | Decode tok/s | End to end tok/s | ITL p50 / p95 / p99 ms | Expert MiB/transition | Decode J/transition |
|---|---:|---:|---:|---|---:|---:|
| Serial | 753 | 17.51 | 7.06 | 50 / 105 / 148 | 546.5 | 15.42 |
| Protected | 967 | 22.31 | 9.02 | 85 / 120 / 162 | 846.0 | 12.91 |
| Frequency | 960 | 22.99 | 9.09 | 83 / 119 / 168 | 775.5 | 12.69 |
| Protected return | 965 | 22.14 | 8.98 | 86 / 121 / 171 | 846.0 | 13.00 |

Frequency won all six warm pairs against both controls. For each
arm pass the seven 254/decode_seconds rates to benchmark_small_campaign.reversal.
Warm median ratios were 1.037 and 1.044 with paired bootstrap 95%
intervals [1.015, 1.051] and [1.025, 1.060]. These resample six
development workloads in a shared cache trajectory. They cannot
establish repeatability across independent runs or fresh holdouts.

Hit rate by count rose from 88.39% to 89.38%. New slots fell from
3,249 / 3,251 to 2,923. All paired arms recorded 577,536 process
storage read bytes in warm decode, peak RSS 368.12 GiB and sampled
GPU peaks at most 90,878 / 91,270 MiB. CPU was 304 / 292 / 306%.

Keep frequency matching experimental. Upload traffic fell 8.3%
but aggregate decode improved only 3.0–3.8% and end-to-end output
0.8–1.2%. P99 remained inside the control range. Lane zero still
waited up to 9.64 s during the second prefill. At 11.49 tok/s per
lane this is far from the 65 aggregate target. Prioritize measuring
the resident execution and scheduling cost with the same picks
before spending more time tuning eviction.

## 17 December · 02:43–02:54 CET · What if every expert hit?

At B=2 the 65 aggregate target allows 30.77 ms per step. In the
512-output dec17LongTrace capture, summing column four of each
continuation's routes gives 21.72 / 29.95 / 22.75 s inside the
joint callbacks. Subtracting these non-overlapping spans from each
pair's decode time leaves 33.87 / 34.40 / 34.09 ms per step. That
residual includes tracing and eviction policy setup. Measure again
with the real selections resident before each step.

### Diagnostic recipe

Use 5648f33 with the dec17LongSlots 512-output recipe and the
qualified dec17LongTrace recordings. Keep the 8 GiB reserve and
the host and device caches unchanged. From the campaign root set
ROOT to its absolute path. From the checkout run the following
after setting the ordinary protected staging variables and OUT.

```sh
export INKLEBERRY_SMALL_RESIDENT_REPLAY="$ROOT/dec17LongTrace/protected/pair8192"
unset INKLEBERRY_SMALL_ENERGY INKLEBERRY_SMALL_TRACE_CONTINUATION
export TC_PAIR=protected PAIR_MATCH_SLOTS=1 TC_TURNOVER=corpus
export NO_PEER_ACCESS=1 LENGTH=8192 REPEAT=3 SUITE=dev TC_OUTPUTS=512
bash tools/benchmark_small_campaign.sh extended
python3 -B test/inkling2_small_resident_pair.py \
  "$ROOT/dec17LongSerial/serial/pair8192/generation.json" \
  "$INKLEBERRY_SMALL_RESIDENT_REPLAY/interleaved.json" \
  "$OUT/pair8192/resident-diagnostic.json"
```

This experiment knows the future. Before each step protect all
selected keys, load missing experts in route order into their
normal parity stripes, then time the actual two-history forward
through logit hashing and token selection. The router runs normally.
Check all 16 picks per layer against the recording, 768 hits and
zero misses per step, both output streams, logit digests, dispatch
counts, remote selections and no swap. Report preparation separately.
It changes cache order and device activity and cannot be subtracted
from a normal decode run to estimate speedup. Ordinary warm-rate
analysis rejects this diagnostic.

### Measured cost

Raw dec17ResidentPair was the temporary prototype. dec17ResidentCheck
repeated it with a separate diagnostic artifact. Both timed whole
steps. dec17ResidentSplit used the committed driver (edfe6a675a4d)
and helper (0451ba20ec09) and also timed the 48 joint callbacks.
All three runs matched on the six histories. The split run verified
1,177,344 resident accesses in 1,533 two-token steps. Peak RSS was
362.34 GiB and sampled peaks were 90,878 / 89,292 MiB on the GPUs.

| Pair | Preparation s | Mean step ms | Step p50 / p95 / p99 ms | Joint callbacks ms/step | Remaining ms/step |
|---|---:|---:|---|---:|---:|
| C / English | 24.47 | 45.46 | 45.43 / 46.05 / 46.51 | 14.46 | 31.01 |
| C / docs | 29.00 | 45.75 | 45.69 / 46.29 / 46.94 | 14.49 | 31.26 |
| Python / CUDA | 17.93 | 45.75 | 45.55 / 46.06 / 47.02 | 14.60 | 31.15 |

The two earlier mean step series were 45.43 / 45.73 / 45.63 and
45.41 / 45.74 / 45.68 ms. These are elapsed host intervals around
synchronous forward calls. The joint interval includes routing,
resident dispatch, the peer join and combination. GPU work can
cross host callback boundaries. No assumption of exact kernel
attribution is necessary for the whole-step result.

At 45.65 ms per step, even free preparation gives only 43.8
aggregate tok/s for this path. Including setup and real staging,
the diagnostic actually spent 141.72 seconds in decode. It is
unsuitable as a serving policy. Retain the measurement and reject
cache-only tuning as a route to 65. Meeting that target would
require cutting at least 14.88 ms from the measured resident step
even with zero exposed refill cost. Everything outside the joint
call alone averages 31.14 ms. Next separate attention, dense
products, convolution, host frame work and synchronization within
that residual. Require equal picks and logit hashes in subsequent
controlled experiments.

## 17 December · 02:55 CET · Paired stage attribution

Repeat the resident recipe in dec17ResidentStages. On the owner
thread time the seven additional synchronous callback types only
during each forward. Require the exact call counts on every step.
The diagnostic still reproduces all 3,072 output tokens and both
logit hashes per request. Average step time increased from 45.65
to 45.71 ms across three pairs. This difference includes run noise.

| Interval | Calls per paired step | Mean ms |
|---|---:|---:|
| Attention including projections and K/V and attention convolutions | 48 | 16.70 |
| Joint expert dispatch through combination | 48 | 14.54 |
| Post-MLP convolution | 96 | 1.36 |
| Output projection and logit transfer | 1 | 1.24 |
| Greedy selection | 1 | 1.20 |
| Layer views, handoff, embedding lookup | 48, 2, 1 | 0.13 |
| Other including frame preparation, residuals, hashing and callback overhead | | 10.55 |

The CPU residual category is a subtraction. To separate kernel time
from exposed runtime waits, re-run the dec17PairStageNs --paired
command above. See dec17ResidentStages/pair-trace.json. The
pair_attention_windows partition covers 6,096 intervals between the
end of layer lookup and the start of joint expert dispatch in the
original 127-step trace. It includes host-side row preparation on
both sides of attention. It requires disjoint device work inside
these windows. Runtime waits count only while neither card is busy.

| Measured activity | ms per paired step |
|---|---:|
| BF16 projections | 7.355 |
| Value products | 3.826 |
| Score tiles | 1.836 |
| Attention state | 1.324 |
| Clip | 0.138 |
| K/V preparation and state convolutions | 0.811 |
| DMA | 0.147 |
| Idle in async copy API | 0.817 |
| Idle in launches and kernel lookup | 0.288 |
| Idle in stream synchronization | 0.029 |
| Idle outside recorded CUDA runtime | 8.605 |
| Total | 25.177 |

These intervals belong to a separate profiled process with real
misses. Do not add them to the resident callback table. The explicit
synchronization call overlaps device execution. Eliminating its
exposed wait alone has little upside. The large gap outside runtime
motivates an experiment with independent host rows. The two
single-query value-product launches per layer also warrant a
separate test of parallel execution across private histories.

## 17 December · Two private host rows

Hypothesis. During a grouped step the attention inputs and MLP
inputs of one history do not depend on the other history. Sharing
the prompt path's two row-private preparation loops could reduce
the host residual without touching model arithmetic. Preserve each
row's dot-product and residual order. Leave projection, scheduling,
convolution, peer and CUDA calls on the existing execution owner.

Implementation. Compile the Small qualification host with
-DIFN_SMALL_PAIR_ROWS and -DIFN_SMALL_PARALLEL_ROWS -fopenmp.
In ifn_small_layer_window this selects only a peer pair with grouped
expert work and attention post-processing enabled. Cap the team at
two and honor the existing row limit. Each worker writes only its
own status and row slices. Both barriers precede the corresponding
device operation. Single-history, verification and prompt paths
retain their original threading criteria. No new GPU allocations.

The initial feasibility run dec17PairRowProbe used the resident
recipe above and a prototype host (4dfefdb39817). The three means
were 43.17, 43.51 and 43.40 ms versus 45.56, 45.79 and 45.77.
Unclassified host time dropped from 10.55 to 8.13 ms. Attention
remained at 16.71 ms. The prototype matched the recorded router,
both logit digests and complete sequences. This comparison included
a rebuild of the host, so use the following controlled measurement
to judge the change.

### Real misses, six warm pairs

Repeat the 128-output transitions recipe at 8da1bb6 plus the paired
host change (test/inkling2_small_text.c SHA-256 prefix 69232d66bb4f).
Use TC_PAIR=frequency and PAIR_MATCH_SLOTS=1 in every arm.
Run dec17RowCtrl, dec17RowLive and dec17RowReturn in order.
Each raw directory contains run.sh, host.sh, session.log, paired.json,
protected/pair8192.time and protected/pair8192/interleaved.json.
The control uses dense512pair/host.sh (49ba7e5a4155) unmodified,
with frame.so eb0ad3bbafc6 and small-avx2.o b0533c0560ae.
Build with ORIGIN='$ORIGIN' bash host.sh. Add only
-DIFN_SMALL_PAIR_ROWS to the cc command in Live. Reuse the initial
control binary on return. Host hashes are 1fd3ce7eeccb and
00ea580dc5fa for control and candidate. All use the identical
CUDA library e6cab98dece7 and stage.so f8145faad052.

| Arm | Aggregate decode tok/s | End to end tok/s | Prefill tok/s | ITL p50 / p95 / p99 ms | GPU J/transition | CPU |
|---|---:|---:|---:|---|---:|---:|
| Control | 22.86 | 9.18 | 979 | 83 / 119 / 169 | 12.76 | 296% |
| Pair rows | 23.75 | 9.31 | 979 | 80 / 117 / 163 | 12.49 | 301% |
| Return | 22.92 | 9.22 | 986 | 83 / 118 / 168 | 12.76 | 297% |

All seven pairs in each arm matched dec17ShiftSerial on 1,792
generated tokens, prefill and continuation logit hashes and prompt
dispatch. Exclude startup from rates and ITL. CPU percentage and
peaks cover the process. Peak RSS stayed at 368.13 GiB. Maximum
sampled GPU memory across all arms was 90,700 / 91,266 MiB.
Warm decode read zero storage bytes. Expert transfers were
775.50 / 775.65 / 775.54 MiB per transition.

The candidate won all six warm pairs against both controls.
Aggregate decode gained 3.6–3.9%. With the earlier paired bootstrap
recipe the median ratios were 1.038 [1.036, 1.042] and 1.036
[1.035, 1.037]. The same development sample limitations apply.
GPU energy excludes increased CPU work. End-to-end gains were
1.0–1.5% and maximum ITL remained 9.43 seconds in the candidate.
Keep the build flag opt-in. The 8K experiment does not qualify
other widths, prefix handling, MTP or long-prompt throughput.

## 17 December · Concurrent value products for two histories

The original 8K trace attributed 3.826 ms per pair to attention
value products. Halving that time would save about 1.91 ms on
a roughly 83 ms live step. This limits the likely aggregate gain
to about 2.4% at unchanged clocks and refill costs.

Build with IFN_SMALL_PAIR_VALUES on top of IFN_SMALL_PAIR_TILE.
At positions 1023 and above in **both** histories, issue each
query's clip, score and normalization kernels in the original order,
then issue a single value grid with two z planes. The descriptor
for each plane supplies private scores, value bank, stride and
position. Gates and output rows stay disjoint. Both launch paths
use the same 64-position product tile and ordered FP32 sum. Shorter
histories keep the original dispatch until both rows are eligible.
Single requests, temporal verification, prefill and Mini retain their
existing execution choices. The two-grid control records
private-query-v1 and the shared grid records private-query-v2.

### Builds and correctness

Raw dec17ValuesBuild/single.sh and dec17ValuesQual/pair.sh rebuild
the nativeLtpair recipe against the same source (attention SHA-256
prefix 6c69201412a3). Only the candidate defines IFN_SMALL_PAIR_VALUES.
Both use CUDA 13.5, sm_120a and --fmad=false. The shared libraries
are bc0166217847 and 98a1d4af17a9. For the FP32 state qualification
use dec17ValuesQual/exact.sh, adding the same flag to tcd6/exact.sh
(d773c2480918 library). Run inside the existing reservation with
the GPU guard on each command. ROOT denotes the raw campaign root.

```sh
STATE=test/inkling2_small_cuda_state.py
EXACT="$ROOT/dec17ValuesQual/exact.so"
guard python3 -B "$STATE" "$EXACT" --wide-dense --long-prompt
guard /usr/local/cuda-13.5/bin/compute-sanitizer --tool memcheck \
    --error-exitcode 40 --kernel-name kns=ifn_small_pair_values \
    python3 -B "$STATE" "$EXACT" --wide-dense --long-prompt
for lib in "$ROOT/dec17ValuesBuild/single.so" "$ROOT/dec17ValuesQual/pair.so"; do
    guard python3 -B "$STATE" "$lib" --long-prompt
done
```

All four commands passed (dec17ValuesQual and dec17ValuesTests).
The local window case now crosses from a mixed tiled/untiled pair
into two eligible queries, reverses lane order and continues after
the second history retires. Targeted memcheck reported zero errors.
The first sanitizer attempt used /usr/bin/compute-sanitizer 2022.4.1
and failed on the filter before launching the test. The toolkit
binary accepted it. This check covers the selected kernel only.

The separate --wide-dense --long-prompt comparison on the tensor-core
libraries still **fails** before reaching paired decode. In
dec17ValuesWide the first differing tile on both builds starts at
position 36, width 16, with 0.03955078125 versus 0.03947357088327408
in its first coordinate. This reproduces the previous profile-specific
discrepancy. Keep the assertion. Serial comparisons below are within
the experimental numerical profile.

### Ordered value operator

Raw dec17ValuesOp. Its build.sh uses the candidate flags with
test/inkling2_small_pair_value_bench.cu and cuda/kernels_gemv.cu
as an executable. Run guard ./bench then guard
/usr/local/cuda-13.5/bin/compute-sanitizer --tool memcheck
--error-exitcode 40 ./bench. All 12 shape and attention combinations
matched byte-for-byte on all 12,288 output coordinates, with zero
memcheck errors. Each alternates launch order over 3 warm-ups and
12 measured repetitions. Median CUDA-event intervals in microseconds
from times.txt exclude host copies and checks.

| Histories | Window | Separate | Shared |
|---|---|---:|---:|
| 1,024 / 1,024 | Local | 29.70 | 18.43 |
| 8,192 / 8,191 | Local | 29.70 | 18.43 |
| 8,192 / 8,191 | Global | 189.44 | 123.92 |
| 21,800 / 1,025 | Global | 261.12 | 243.71 |
| 32,768 / 32,767 | Global | 1,130.50 | 606.19 |

The 8K medians imply about 0.975 ms saved per step over 40 local
and eight global layers. Timing the isolated operator uses repeated
random buffers. A substantial length imbalance leaves less work
to overlap. The 32K row is a kernel test only.

### Two real 8K requests on both RTX cards

Repeat the 128-output transitions recipe with the dec17RowLive
host, frequency policy, PAIR_MATCH_SLOTS=1 and board energy on.
Use dec17ValCtrl, dec17ValLive and dec17ValReturn in that order.
The CUDA paths are dec17ValuesBuild/single.so, dec17ValuesQual/pair.so
and the original single.so again. The 14 serial controls are in
dec17ShiftSerial. Check each arm using inkling2_small_tc_pair.py.
All 1,792 output tokens per arm, prompt dispatch and both logit
digests per lane matched. Compare the six warm pairs with the
earlier reversal recipe. No prefix reuse or oracle preparation.

| Arm | Aggregate decode tok/s | End to end tok/s | Prefill tok/s | ITL p50 / p95 / p99 ms | GPU J/transition | CPU |
|---|---:|---:|---:|---|---:|---:|
| Separate | 24.17 | 9.38 | 980 | 79 / 114 / 157 | 11.93 | 297% |
| Shared | 24.69 | 9.47 | 982 | 77 / 113 / 156 | 12.07 | 298% |
| Return | 23.79 | 9.32 | 980 | 80 / 116 / 161 | 12.42 | 301% |

The shared launch was faster on all six pairs against both controls.
Warm median ratios were 1.023 [1.020, 1.024] and 1.039 [1.036, 1.041]
under paired bootstrap resampling. Aggregate gains were 2.1–3.8%.
The 1.74–3.08 ms wall difference per step exceeds the isolated
estimate. Control drift and cache conditions prevent attributing the
full difference to the kernel. Energy falls between controls. No
steady decode storage reads. The candidate recorded 274,317,312
process storage read bytes in warm prefill versus zero in controls.
Uploads were 775.58 / 775.51 / 775.71 MiB per transition. Peak RSS
was at most 368.13 GiB, with sampled GPU peaks of 90,688 and 91,266
MiB. The longest candidate ITL was 9.43 s. Keep the opt-in flag.

### Longer continuation check

Raw dec17Val512/run.sh uses the same candidate with LENGTH=8192,
TC_OUTPUTS=512, REPEAT=3, SUITE=dev and TC_TURNOVER=corpus.
Compare protected/pair8192/interleaved.json against the existing
dec17LongSerial/serial/pair8192/generation.json with
test/inkling2_small_tc_pair.py. All 3,072 generated tokens, prefill
and decode logit digests and TC choices matched across six requests.

The pairs sustained 29.85, 22.99 and 27.88 aggregate decode tok/s.
The two warm pairs delivered 2,044 transitions in 81.11 s, or 25.20
tok/s combined, with 17.57 output tok/s including prefill. Warm ITL
p50/p95/p99 was 76/109/126 ms with an 8.78 s maximum. Warm expert
hits were 90.36% by count, uploads 708.89 MiB per transition, and
GPU energy 11.89 J per transition. No warm process storage reads.
Peak RSS was 362.34 GiB, CPU 376%, sampled GPU peaks 89,116 and
89,292 MiB. Both cards returned to idle. This checks longer output
consistency only. There was no matched 512-output launch reversal.

## 17 December · Where striped refills spend time

For this screen use the candidate CUDA and host libraries from the
shared value experiment, with the three C/English, C/docs and
Python/CUDA pairs of dec17B2mapCtl, LENGTH=8192, REPEAT=3,
TC_TURNOVER=corpus, TC_OUTPUTS=128, TC_PAIR=frequency,
PAIR_MATCH_SLOTS=1 and INKLEBERRY_SMALL_ENERGY=1. Use mapped backing,
zero persistent expert pins and the same two independent copy teams.
Keep NO_PEER_ACCESS=1. Run each raw directory's run.sh from that
directory. Each arm checks 768 tokens, both logit digests and TC
dispatch against dec17B2mapCtl/serial/pair8192/generation.json.

### Copy worker waiting policy · rejected

The scratch dec17FillTime probe timed each cache access loop, after
routing and before the device join. On C/docs it measured 50.52 ms
per 91.13 ms paired step, including at least 38.58 ms in upload calls
based on the larger device total in each loop. At 53.6 GiB/s per card
the larger stripe at each layer requires 26.52 ms per step. Test
whether workers sleeping between bursts account for much of the gap.

Change only the C helper's 8,000 pause iterations to 150,000 in
the middle process, then return to 8,000. Raw dec17SpinBase,
dec17SpinLive and dec17SpinBack. The staging library hashes start
with f8145faad052, f1fb22b6a416 and f8145faad052. Python driver
hashes a7e697d696b7, fe0b97771f40 and 5f374ff1c4fb include successive
trace hooks. Tracing was disabled throughout the timing screen.
Warm rates cover two pairs and 508 transitions. CPU and maximum
RSS cover each whole process.

| Pauses | Decode tok/s | End to end tok/s | ITL p95 ms | Board J/transition | CPU |
|---|---:|---:|---:|---:|---:|
| 8,000 | 23.88 | 9.07 | 122.6 | 11.90 | 280% |
| 150,000 | 24.14 | 9.11 | 121.0 | 12.09 | 459% |
| 8,000 | 23.90 | 9.07 | 121.6 | 12.18 | 279% |

Each arm used 362.11 GiB maximum RSS and recorded zero warm
process storage reads. Uploads stayed within 797.15–797.20 MiB per
transition. About 1% faster decode costs 1.8 additional cores on
average. Board energy excludes those cores. The small pilot does
not justify broader testing. Keep the existing worker sleep policy.

### Concurrent upload accounting

Reproduce dec17FillUnion at 141fdc0 with the unmodified copy team,
adding INKLEBERRY_SMALL_TRACE_CONTINUATION=1 to the recipe above.

```sh
python3 -B tools/analyze_small_pair_uploads.py --causes \
  ../dec17B2mapCtl/serial/pair8192 protected/pair8192 >causes.jsonl
```

All serial checks passed, with zero process storage reads in decode.
For each layer sum resident, single and dual counters, then divide the
48-layer totals by 127 steps. All values below are ms per paired step.
The refill interval includes lookup through worker join, before the
device join. Upload is the union of host upload calls on either card.
Overlap is the intersection already included in that union. Calls
can include allocation, CPU copies, DMA, descheduling and waiting.
Link floor divides the sum of larger stripe bytes by 53.6 GiB/s.
Trace overhead is included. Use untraced controls for speed.

| Pair | Step | Refill | Upload | Overlap | Refill outside uploads | Link floor | Outside refill |
|---|---:|---:|---:|---:|---:|---:|---:|
| C / English | 72.77 | 32.70 | 24.68 | 6.29 | 8.02 | 15.83 | 40.06 |
| C / docs | 98.05 | 57.47 | 46.94 | 15.52 | 10.53 | 26.52 | 40.58 |
| Python / CUDA | 75.92 | 35.64 | 27.28 | 7.99 | 8.36 | 17.63 | 40.28 |

The analyzer reconciled 18,288 layer visits and both device counters.
Of 5,021 visits with two uploading devices, 5,017 used parallel refill.
The original serial fallback is necessary when a RAM view may be evicted.

At 65 aggregate tok/s the two-token step budget is 30.77 ms. Even
subtracting every refill interval leaves about 40 ms on each pair.
This subtraction is optimistic since resident projections can already
run during refill. The result agrees with the earlier resident replay.
Reaching the target requires shortening the resident path as well as
hiding transfers. Prioritize measuring concurrent work across layers
or independent histories before changing another copy parameter.

## 17 December · Overlap two layer owners with staged scalar uploads

The striped schedule above makes both devices join at every layer.
The earlier [two-stage experiment](../inkling2-small-batching.md#seven-pair-transition-test)
only joins at the layer cut and output head. It retained the roughly
800 MiB of uploads per transition but lacked the new CPU copy teams.
Test whether staging helps when both devices already run independently.
A 65 tok/s result would require less than 15.39 ms per transition on
each stage, including time on GPU 0 for the head.

### Experiment boundary

Small qualification only. No public scheduler or runtime changes.
The frozen raw driver SHA-256 is
2aed72c7f1661a002618f523e65ada0e27ab844dc94a400f27b06fc2198b9780.
Each run.sh starts from 1baffcc, reuses the scheduling blocks from
tcTransFreq1 (verified hash 3da5d7898cf7), and saves orig.py and
experiment.patch. The driver requires two single-window inputs,
full host expert capacity, no bank eviction and no peer mapping.
The copy teams own separate rings. They run only in decode. In
prefill the two histories alternate layer by layer and predict uploads
for the next layer. After both prompts, seed each device's frequency
table from local layers only. Decode with separate scalar histories.
Stage 0 holds the forward handoff until stage 1 is acquired. Release
stage 1 before reacquiring stage 0 for the output head. Charge worker
creation, cache ranking and all waits to decode.

Use the same CUDA and host libraries as dec17ValLive. The scripts use
TC_PAIR=scalar, PREFETCH_NEXT_MX=1 and IFN_STAGE_OVERLAP=1 only in
the experimental driver. Keep mapped backing with zero persistent
expert pins, 352 GiB host budget, 74/80 GiB expert VRAM, 8 GiB
reserve on each device, unmapped handoff and 14 fixed extra CPU IDs
in the staged arm. The two teams reserve 12 MiB of pinned memory.
Every process runs the dual-device guard, verifies input hashes and
checks the transfer sentinel. No prefix reuse or draft execution.

Raw dec17StageScreen uses the three-pair corpus panel. Both warm
pairs combined reached 32.15 decode tok/s and 11.14 output/s including
prefill. Warm p95/max ITL was 95/254 ms. This pilot motivated the
longer comparison. Use the same seven transitions as dec17ValLive
for dec17OverlapCtl, dec17OverlapLive and dec17OverlapBack. Toggle
only the two staging environment variables. All arms use the same
driver. Use the committed comparison at 6f39602 for final checks.

From a checkout with RAW set to the existing campaign root, verify
the staged output twice. The original scratch scripts each check
against the serial run in isolation. This comparison additionally
requires matching stage and cache policy, per-device request counts,
exclusive device intervals, no host bank eviction, fourteen distinct
copy worker CPUs and complete staged upload accounting.

```bash
panel=protected/pair8192/interleaved.json
for d in dec17OverlapCtl dec17OverlapBack; do
  python3 -B test/inkling2_small_tc_pair.py \
    "$RAW/dec17ShiftSerial/serial/pair8192/generation.json" \
    "$RAW/dec17OverlapLive/$panel" \
    --stage-refill-control "$RAW/$d/$panel"
done
```

All timing summaries exclude the initial pair. Six warm pairs each
emitted 128 tokens per lane. Aggregate decode uses 1,524 transitions
over the six decode intervals. Output rate uses 1,536 emissions over
the six admission-to-completion intervals. The per-lane mean is half
the decode rate. There is no speculation. Board energy excludes CPU.

| Arm | Prefill tok/s | Decode tok/s | End to end tok/s | ITL p50 / p95 / p99 / max ms | GPU J/transition | CPU |
|---|---:|---:|---:|---:|---:|---:|
| Control | 1094 | 21.15 | 9.49 | 85 / 161 / 243 / 517 | 14.02 | 165% |
| Copy teams | 1114 | 31.47 | 11.24 | 58 / 101 / 147 / 379 | 11.44 | 326% |
| Return | 1098 | 21.22 | 9.52 | 85 / 162 / 243 / 519 | 14.09 | 165% |

| Warm pair | Control | Copy teams | Return |
|---|---:|---:|---:|
| Hungarian + C | 20.87 | 31.63 | 21.06 |
| Documentation + math | 20.49 | 30.32 | 20.55 |
| Legal + CUDA | 22.57 | 32.88 | 22.57 |
| Python + extraction | 21.17 | 31.38 | 21.13 |
| C + Hungarian | 20.26 | 30.57 | 20.38 |
| Math + documentation | 21.73 | 32.17 | 21.80 |

All three processes matched all 1,792 output IDs per arm, both
logit digests and prompt selection counts. Each arm checked 5,334
ownership intervals, including startup. No host expert evictions,
boundary swaps or warm decode process storage reads. Warm prefill
read 285,442,048 bytes on the first control and zero on the other
arms. Peak RSS was 368.11 / 368.15 / 368.11 GiB. Sampled GPU peaks
were 90,692 / 91,254 MiB, 90,698 / 91,270 MiB and 90,880 / 91,270 MiB.
The candidate used 782.03 MiB of uploads per transition versus 782.00
and 782.15. Staging sped up the same volume of expert traffic.

Pooled decode improved by 48.3–48.8% with 1.61 more CPU cores on
average. Useful end-to-end throughput improved 18.1–18.5%. Pass the
three vectors of 254/decode_seconds including startup to
benchmark_small_campaign.reversal. Warm median paired ratios were
1.499 [1.468, 1.516] and 1.494 [1.466, 1.502]. Bootstrap resampling
covers six workload pairs in one cache trajectory per process.
These are development data. No independent release qualification.

Compared separately with dec17ValLive on the same input IDs, staged
overlap reached 31.47 versus 24.69 aggregate decode tok/s and 11.24
versus 9.47 output/s. This also changes the prompt and decode
schedules and placement. Lane zero waited longer for its first
token (mean 14.56 versus 8.25 s) but received its second sooner
(14.90 versus 16.97 s). Lane one improved from 16.75 to 14.71 s
for its first token. Max warm ITL fell from 9.43 s to 379 ms. The
staged mean of 15.73 decode tok/s per request is less than half
the target of 32.5. The decision concerns concurrent service only.

### Device overlap and outstanding cost

Across the six warm dec17OverlapLive pairs, the ownership intervals
sum to 27.78 ms for stage zero, 28.10 ms for stage one and 3.87 ms
for the output head per transition. The head reacquired GPU 0 after
3.34 ms on average, which overlaps other work. Both locks were held
for 88.2% of decode. A worker holding a lock can be waiting on RAM,
CUDA or the peer. The rate exceeded the previous striped result but
left open whether device operations actually ran concurrently.

Capture a separate three-pair corpus replay in dec17OverlapNs.
Its run.sh uses profile-extended and selects the scalar three-pair
panel in the isolated benchmark shell. Only the first warm C/docs
decode is captured. Run the analyzer at 255e532 from that directory.

```sh
python3 -B tools/analyze_small_campaign.py --stages \
  protected/pair8192.sqlite ../dec17StageScreen/protected/pair8192
```

All serial checks and both device DMA histograms passed. Count the
ordered gate/up and down banks and their scale tails as one expert.
The analyzer recovered 7,230 / 5,557 expert misses. The interval
between the outer NVTX callback boundaries was 9.249 seconds. The
instrumented caller recorded 19.243 seconds, including profiler
overhead, and 745,472 process storage read bytes. Do not use this
process for a wall-speed comparison.

| Nsight interval | Seconds |
|---|---:|
| At least one kernel, no copy | 2.902 |
| At least one copy, no kernel | 3.475 |
| Both | 1.359 |
| Neither | 1.512 |

GPU 0 and GPU 1 had kernels or copies in flight for 5.546 and
5.258 seconds respectively. Both devices were active together
for 3.067 s (33.2%). Both ran kernels together for 0.804 s (8.7%).
These are intersections of activity intervals, not SM occupancy.
Expert uploads totaled 256,083,959,808 bytes. Of the 4.765 s union
of expert transfers, 1.331 s overlapped a kernel on either device.
Only 26 microseconds on GPU 0 and zero on GPU 1 coincided with a
kernel on the destination. The other card provided nearly all the
overlap. The median delay from resident completion to first upload
on a mixed route was 51 / 139 microseconds.

The trace counted 3,257 cudaMalloc and 2,597 cudaFree calls in
CUPTI_ACTIVITY_KIND_RUNTIME. Their summed host durations were
318 and 230 ms across both threads. These can overlap. GPU 1
made 2,679 fresh allocations on 5,557 misses versus 578 on 7,230
for GPU 0. Only the second stage mixes MXFP8 and NVFP4 layers.
Test the previous bounded same-size search on stage-local scores.

### Same-size slot matching on the layer owners

Repeat the staged arm with match_slots=True in both local frequency
queues. Use the existing first 32 candidate search and exclude the
held route. Keep the 24/24 split and all numerical work unchanged.
Raw order dec17OverlapLive, dec17OverlapSlots, dec17OverlapReset.
The unstaged return and profiler ran between Live and Slots. The
matched driver SHA-256 starts 1003f4f82e59. The only driver changes
are the match flag and the stage-local-sqrt7-match32 trial tag.
The verifier at 15621b6 requires identical copy settings on both arms.

```bash
panel=protected/pair8192/interleaved.json
for d in dec17OverlapLive dec17OverlapReset; do
  python3 -B test/inkling2_small_tc_pair.py \
    "$RAW/dec17ShiftSerial/serial/pair8192/generation.json" \
    "$RAW/dec17OverlapSlots/$panel" \
    --stage-slot-control "$RAW/$d/$panel"
done
```

| Warm metric | Staged | Staged + matching | Staged return |
|---|---:|---:|---:|
| GPU 0 fresh slots | 3,437 | 3,386 | 3,434 |
| GPU 1 fresh slots | 13,979 | 3,426 | 13,981 |
| Upload MiB/transition | 782.03 | 789.97 | 781.88 |
| Aggregate decode tok/s | 31.47 | 32.53 | 31.73 |
| Prefill tok/s | 1,114 | 1,142 | 1,126 |
| Output/s with prefill | 11.24 | 11.55 | 11.35 |
| ITL p50 / p95 / p99 / max ms | 58 / 101 / 147 / 379 | 56 / 97 / 141 / 387 | 58 / 99 / 143 / 373 |
| Board J/transition | 11.44 | 11.13 | 11.40 |
| Process CPU | 326% | 330% | 326% |

All histories and dispatch checks passed. No warm process storage
reads. Candidate peak RSS was 368.14 GiB and sampled GPU peaks
were 90,700 / 91,266 MiB. Fresh slots count misses without a recycled
allocation. GPU 1 made 75.5% fewer fresh allocations. Upload volume
increased about 1%. Matched decode won all six warm pairs, gaining
2.5–3.4% aggregate. Median paired ratios were 1.032 [1.023, 1.038]
and 1.023 [1.015, 1.028] by the same bootstrap. Maximum ITL
increased slightly. Mean TTFT was 14.20 / 14.35 s by lane. GPU 0
ownership per transition fell to 26.73 ms plus 3.89 ms for the
head, GPU 1 to 26.28 ms. Do not attribute changes in prompt speed
directly to decode. Cache contents persist across pairs.

### Longer output check

Run dec17OverlapS512/run.sh then dec17OverlapC512/run.sh with the
same two driver hashes as Slots and Live. Use LENGTH=8192,
TC_OUTPUTS=512, REPEAT=3, SUITE=dev and TC_TURNOVER=corpus.
Both matched the serial oracle across all 3,072 generated tokens,
prefill and decode logit digests and TC choices. The first pair
warms the caches. The two warm pairs contribute 2,044 decode
transitions per arm. Each first token comes from prefill.

```bash
panel=protected/pair8192/interleaved.json
python3 -B test/inkling2_small_tc_pair.py \
  "$RAW/dec17LongSerial/serial/pair8192/generation.json" \
  "$RAW/dec17OverlapS512/$panel" \
  --stage-slot-control "$RAW/dec17OverlapC512/$panel"
```

| Warm metric | Staged + matching | Staged control |
|---|---:|---:|
| Aggregate decode tok/s | 34.55 | 34.27 |
| Output/s with prefill | 23.30 | 22.83 |
| Prefill tok/s | 1,140 | 1,090 |
| Mean first token s | 14.32 | 14.98 |
| ITL p50 / p95 / p99 / max ms | 55 / 80 / 100 / 259 | 56 / 83 / 102 / 259 |
| Fresh slots GPU 0 / GPU 1 | 1,085 / 1,258 | 1,086 / 13,365 |
| Upload MiB/transition | 717.13 | 706.81 |
| Board J/transition | 11.02 | 11.05 |

Aggregate decode by pair including warm-up was 39.51, 31.31,
38.54 versus 38.15, 30.97, 38.36 tok/s. The observed warm
difference of 0.8% is inconclusive with two pairs and no return
control. Matching avoided 90.6% of GPU 1 fresh slots but moved
more bytes. Both arms peaked at 362.36 GiB RSS, with no warm
process storage reads. Sampled GPU peaks were 89,116 / 89,296 MiB
and 89,116 / 89,300 MiB respectively. Both GPUs returned to idle.

The earlier dec17Val512 schedule delivered 25.20 decode tok/s on
the same panel. The staged control already reaches 34.27. Prioritize
concurrent execution across stages over further slot tuning. Keep
the schedule experimental pending review of the first-token cost,
per-device memory headroom and the gap to 65 aggregate tok/s.
This experiment does not measure singleton speed or serving latency.

## 17 December · Limits of the two-stage schedule

### Handoff wait and service time

Run dec17WaitCtl/run.sh with the matched stage driver, three corpus
pairs and 128 outputs. Compare against dec17B2mapCtl. Add one
monotonic timestamp per transition after the synchronous 90 KiB
handoff returns, before acquiring stage one. The verifier at 307618f
checks this timestamp lies inside the first stage span. All six
requests passed the isolated reference checks. For each of the
two warm pairs sum the following over both lanes. Divide totals
by the 508 transitions across both pairs.

| Interval | ms/transition |
|---|---:|
| GPU 0 ownership through copy completion | 25.22 |
| Further GPU 0 retention awaiting GPU 1 | 1.77 |
| GPU 1 ownership | 26.03 |
| Waiting to reacquire GPU 0 for head | 4.82 |
| GPU 0 head through emission preparation | 3.98 |

The waits can coincide with other work. At unchanged service costs,
even perfect overlap and zero wait give at most
1,000 / max(25.22 + 3.98, 26.03) = 34.25 aggregate tok/s.
Measured 32.15. Reordering locks alone has little room. The 65
target requires a stage budget of 15.38 ms. For scale, in the
earlier dec17OverlapNs C/docs trace the two destination upload
durations alone were 11.41 / 10.81 ms per transition. Kernels
occupied 10.22 / 9.72 ms on the same cards with almost no local
copy overlap. That traced pair differs from the two-pair mean.
Investigate movement and weight reuse within a stage.

### Incremental history memory on both cards

Run dec17LaneMemLimit/run.sh separately under the dual idle checks
using dec17ValuesQual/pair.so (SHA-256 prefix 98a1d4af17a9).
For each device warm up one CudaAttention.lane with attention post,
then open eight at once for its 24-layer range. Read cudaMemGetInfo
after synchronization at every width, before and after releasing
the stack. Both cards produced identical deltas in memory.jsonl.
This measures additional sequence allocations alone, excluding
weights, expert cache, prefill workspaces outside the sequence and
other model allocations. It proves no context or serving capability.

| Reserved positions | B=1 MiB | B=2 MiB | B=4 MiB | B=8 MiB |
|---:|---:|---:|---:|---:|
| 8,320 | 1,946 | 3,892 | 7,784 | 15,570 |
| 8,704 | 2,026 | 4,052 | 8,104 | 16,208 |
| 10,240 | 2,350 | 4,700 | 9,400 | 18,800 |
| 21,928 | 4,816 | 9,632 | 19,264 | 38,528 |
| 32,769 | 7,104 | 14,208 | 28,416 | 56,832 |

The first 8,320 trial retained 2 MiB per device. All later deltas
after close were zero. First attempt dec17LaneMem stopped at
32,896 with cudaErrorInvalidValue. The extended fixture limit in
inkling2_small_handoff.h is 32,769 total positions, so 32,768
input plus 128 outputs is unsupported. Keep the guard. In
ifn_small_cuda_sequence_create_range long prompt builds allocate
the entire FP32 K/V range per layer, even for local attention,
to protect earlier queries during whole-tile writes. At 8,320,
K/V alone occupies 1,560 MiB per card per lane. Moving from two
to eight histories consumes another 11,678 MiB on each device.
The existing free-space reserve forces the expert cache to shrink.

## 17 December · Four and eight independent histories

### Scope and controls

Measure the concurrency limit of the two-owner schedule before
changing its kernels. This is a fixed pipeline of independent
scalar forwards. The two owners overlap different histories.
There is no grouped expert computation across requests in this
experiment. No serving changes. Hold the 24/24 split, 74/80 GiB
expert limits, 8 GiB admission reserve, private FP32 sequences,
unmapped copy, staged upload teams and bounded matching constant.

Use dec17FourStages/run.sh with the first 12 dec17ShiftSerial
prompts. The driver creates four independent loaders and four pairs
of sequence handles with ifn_small_cuda_sequence_share_dense.
Alternate all lanes in order through each prompt layer and check
each history's prefill pick count. During decode each worker
requests stage zero, stage one, then the head on zero. The same
per-device lock protects the stage and its cache. Each output
crosses the host through the original handoff. The three groups
each produce 512 tokens, including four prefill predictions.
Exclude group zero from warm statistics. No prefix reuse.

The first driver (a4e2c9bf97c4) uses plain locks with no fairness
contract. Warm throughput was 26.56 tok/s. Individual token gaps
reached 9.71 and 13.97 seconds in lane one, both at the second
token. The aggregate p99 of 204 ms obscured this. The additional
histories also raised expert traffic to 1,048 MiB per transition.
Check worst gaps per request before interpreting a throughput gain.

### FIFO on each device

The dec17FourFifo driver generation failed syntax checking before
inference. Use the corrected dec17FourFifo2/run.sh (driver hash
prefix 01a48e65fc9d). Replace each device mutex with a FIFO wait
queue on a condition variable. Only the front ticket may acquire a
free resource. Withdraw a ticket on timeout. Hold intervals, head
reacquisition and CUDA operations follow the same protocol as before.

| Warm metric | Mutex | FIFO |
|---|---:|---:|
| Aggregate decode tok/s | 26.56 | 25.12 |
| Aggregate prefill tok/s | 1,635 | 1,693 |
| Output/s with prefill | 13.07 | 12.94 |
| Mean first token s | 19.91 | 19.22 |
| ITL p50 / p95 / p99 / max ms | 97 / 134 / 204 / 13,968 | 131 / 255 / 373 / 674 |
| Largest emitted token lead by group | 81, 127 | 1, 1 |
| GPU 0 / 1 upload MiB per transition | 465 / 583 | 556 / 678 |
| GPU 0 / 1 hit rate by count % | 85.82 / 85.83 | 83.06 / 83.68 |
| GPU 0 / 1 sampled peak MiB | 90,696 / 91,266 | 90,870 / 91,268 |
| CPU / peak RSS GiB | 385% / 377.60 | 439% / 377.61 |
| GPU J per transition | 12.38 | 13.07 |

Decode by group including warmup was 26.06, 28.05, 25.23 versus
25.92, 25.67, 24.60 tok/s. All 1,536 tokens per arm, both logit
digests per lane, prefill selection counts, traffic totals and
exclusive stage intervals passed. Process storage reads in warm
decode were zero. FIFO warm prefill read 11,976,704 bytes. No swap.
The two samples cover a single cache trajectory in each arm.

With mutexes one worker completed every decode transition while
another still waited for its first. This makes the apparently
faster result unacceptable. FIFO reduced starvation in this screen,
with higher median and p99 latency and 17.6% more bytes uploaded.
No guarantee of scheduling fairness outside this experiment.

At 53.6 GiB/s per card the FIFO GPU 1 traffic alone caps this
mix at 81.0 aggregate tok/s, before computation. Even an ideal
107.1 GiB/s balanced split yields only 88.9. The 90 target
requires less traffic at these rates. Stronger progress than
reordering per-token work requires changes to the execution path.

### What could a grouped expert product reuse?

Replay the three dec17LongTrace striped continuation recordings.
At each decode position pair two different traces to make a virtual
four-request group. All three combinations are estimates. These
are other prompts than the measured FIFO panel. Count full expert
weight bytes once per distinct ID in each layer with
inkling2_small_blocks.resident_bytes. Each input record contains
two ordered eight-expert routes. This estimates repeated weight
operands only. It cannot predict PCIe misses or kernel speed.

```sh
PYTHONPATH=tools python3 -B - "$RAW/dec17LongTrace/protected/pair8192" <<'PY'
import json, sys
from itertools import combinations
from pathlib import Path
from inkling2_small_blocks import resident_bytes
traces = [json.loads((Path(sys.argv[1]) / f"continuation-{i}.json").read_text())["routes"]
          for i in range(3)]
assert all(len(rows) == 511 * 48 for rows in traces)
for a, b in combinations(traces, 2):
    for lo, hi in [(0, 127), (127, 511)]:
        total = unique = 0
        for j in range(48 * lo, 48 * hi):
            assert a[j][0] == b[j][0] == j % 48
            ids = a[j][1] + b[j][1]
            assert len(ids) == 32 and all(len(set(ids[k:k+8])) == 8 for k in range(0, 32, 8))
            size = resident_bytes(j % 48)
            total += size * len(ids)
            unique += size * len(set(ids))
        print(lo, hi, round(100 * (1 - unique / total), 2))
PY
```

Repeated bytes were 6.45%, 7.04%, 8.74% over the first 127
steps and 6.57%, 7.18%, 8.82% over the remaining 384. A grouped
path needs additional gains from shared dense work, fewer launches
and overlapping resident computation with refills. Same-step expert
deduplication alone has limited leverage on these prompts.

### Eight-request FIFO screen

Run dec17WideOracle/run.sh after dec17ShiftSerial. It verifies
the same serial settings and appends ten 8,192-token inputs to the
fourteen original references, including TypeScript, JSON, agent
text and disjoint slices of existing sources. Save the ten new
prompt arrays alone in dec17WideOracle/prompts.json. The worker
receives only prompt IDs. The post-run verifier reads combined.json
(SHA-256 prefix 564d4c5b00ed). Use dec17EightFifo/run.sh, driver
7b1ed0b01d0b. The run scripts and experiment.patch in the campaign
directories reproduce these isolated Python schedules. No new
scheduler was installed or enabled in the library.

Recheck all panels with the verifier at 0de5fa6 from the checkout.
The raw dec17WideFinal directory contains the regenerated summaries.

```bash
panel=protected/pair8192/interleaved.json
python3 -B - "$RAW/dec17ShiftSerial/serial/pair8192/generation.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
for key in ("runs", "prompts"):
    s[key] = s[key][:12]
json.dump(s, open("serial12.json", "x"))
PY
for d in dec17FourStages dec17FourFifo2; do
  python3 -B test/inkling2_small_tc_pair.py serial12.json \
    "$RAW/$d/$panel" --pipeline-width 4
done
python3 -B test/inkling2_small_tc_pair.py "$RAW/dec17WideOracle/combined.json" \
  "$RAW/dec17EightFifo/$panel" --pipeline-width 8
```

All 3,072 tokens and all per-request prefill and continuation
logit digests matched, with complete dispatch and ownership checks.
Decode groups including warm-up reached 20.20, 19.23 and 22.10
aggregate tok/s. Warm figures cover 16 requests and 2,032 decode
transitions. These inputs differ from the B=4 warm sample.

| Warm metric | B=8 FIFO |
|---|---:|
| Aggregate prefill / decode tok/s | 2,144 / 20.56 |
| Mean decode per history over common window | 2.57 tok/s |
| Aggregate output/s including prefill | 12.80 |
| Mean first / last token s | 30.25 / 79.94 |
| ITL p50 / p95 / p99 / max ms | 365 / 589 / 756 / 1,527 |
| Maximum lead in each group | 1, 1 tokens |
| GPU 0 / 1 upload MiB per transition | 695 / 931 |
| GPU 0 / 1 hit rate by count % | 78.82 / 77.70 |
| GPU 0 / 1 sampled peak MiB | 90,694 / 91,264 |
| Process CPU / peak RSS GiB | 568% / 400.79 |
| GPU J per transition | 14.90 |

No warm process storage reads in decode. Warm prefill read
92,102,656 bytes. Both cards returned to idle. The second card
alone limits this traffic mix to 59.0 tok/s at 53.6 GiB/s even
if all computation were hidden. The 120 target at 107.1 GiB/s
requires at most 914 MiB per transition across both devices,
44% below the observed 1,626 MiB. This bound applies to the measured
mix and placement. It does not predict grouped throughput.

**Decision for review.** Retain FIFO as the fairness control.
Reject widening this scalar pipeline as the throughput solution.
Before promoting a scheduler, measure true layer-wise independent
rows with a single dispatch per expert union, shared dense products,
and concurrent resident work during transfers. Compare the same
prompt IDs and cache order against these references. Measure the
effect of reclaiming local K/V capacity separately. Keep the
whole-tile prefill history until its last query finishes and prove
sliding-window equivalence before considering any reclamation.
No singleton, MTP or production performance claim follows from
these experimental schedules.

## 17 December · Grouped pairs on the two-owner pipeline

Test the same real inputs as dec17FourFifo2 and dec17EightFifo.
Pair adjacent histories and give each pair one FIFO worker. Two
or four such workers cross the same two device owners. Reuse
ifn_small_text_pair_grouped with private-query-v2, the existing
two-row head and the layer owner's ifn_small_cuda_pair_routes.
On a mixed route, begin the resident portion, hold the union of
both selections through cache refill and consume the remaining
products before ordered reduction. Use the existing callbacks
for each independent convolution. Hand off both 90 KiB frames
before transferring ownership. Reacquire GPU 0 once for the head.
Each partner receives its own greedy ID and logit digest. The
first tokens still come from independent alternating prompts.
The pair has a common emission instant after both results are ready.

Raw dec17PairPipeline and dec17PairEight retain run.sh, orig.py and
experiment.patch. The driver tags the specific stage-pairs path
separately from scalar and striped dispatch. The original host,
device and copy libraries are unchanged from the FIFO control.
No new model kernels. Check the original and grouped arms with
the same verifier (9747a98 or later). It reconciles the 48 × 8
picks per transition, duplicate selections with pair tiles, two
useful transitions per worker step and one exclusive interval
sequence per worker. Mismatched partners, timelines, profile
tags and incomplete groups fail the comparison.

```bash
panel=protected/pair8192/interleaved.json
for d in dec17FourFifo2 dec17PairPipeline; do
  python3 -B test/inkling2_small_tc_pair.py "$RAW/dec17WideFinal/serial12.json" \
    "$RAW/$d/$panel" --pipeline-width 4
done
for d in dec17EightFifo dec17PairEight; do
  python3 -B test/inkling2_small_tc_pair.py "$RAW/dec17WideOracle/combined.json" \
    "$RAW/$d/$panel" --pipeline-width 8
done
```

### Matched initial screen

| Warm metric | Four scalar | Two pairs | Eight scalar | Four pairs |
|---|---:|---:|---:|---:|
| Aggregate decode tok/s | 25.12 | 30.74 | 20.56 | 24.15 |
| Aggregate prefill tok/s | 1,693 | 1,739 | 2,144 | 2,190 |
| Mean first token s | 19.22 | 18.71 | 30.25 | 29.61 |
| Output/s with prefill | 12.94 | 14.47 | 12.80 | 14.22 |
| ITL p50 / p95 / p99 / max ms | 131 / 255 / 373 / 674 | 125 / 165 / 248 / 609 | 365 / 589 / 756 / 1,527 | 277 / 547 / 627 / 1,422 |
| GPU 0 / 1 upload MiB per transition | 556 / 678 | 555 / 677 | 695 / 931 | 693 / 931 |
| GPU J per transition | 13.07 | 10.49 | 14.90 | 12.47 |
| Process CPU / peak RSS GiB | 439% / 377.61 | 465% / 368.30 | 568% / 400.79 | 602% / 380.05 |
| GPU 0 / 1 peak sampled MiB | 90,870 / 91,268 | 90,870 / 91,260 | 90,694 / 91,264 | 90,700 / 91,268 |

New drivers 96d7951cb91b and c5a7ec65ee25 matched all 1,536 and
3,072 tokens respectively and all prefill and continuation logit
digests. Each warm group reported a maximum lead of one token.
No warm process storage reads on the grouped arms. Decode by group
including warmup was 31.51, 31.55, 29.98 and 23.27, 22.29, 26.35.
Each width uses different prompts, identical between arms at that
width. Count both rows toward throughput. The groups represent
independent requests, never speculative tokens.

Grouped workers improved aggregate decode 22.4% and 17.4% across
two warm observations per width. The warm shared tiles removed
3,942 of 390,144 and 20,598 of 780,288 separate expert products.
Actual upload bytes barely changed. At B=4 mean ownership time
per transition before the handoff wait fell from 30.53 to 25.93 ms,
second-stage time from 34.82 to 30.18 ms, and head time from
4.09 to 3.40 ms. Waiting to reacquire the head fell from 46.31 to
2.06 ms per transition, overlapping other work. These experiments
change both worker count and grouping. They do not measure an
isolated GEMM speedup.

### Four requests · six warm cohorts and a return control

Extend the serial panel with dec17FourExtend/run.sh. Append the
third 8K slices of dev/c and dev/english and the second slices of
dev/typescript and dev/json. Verify 28 unique prompts. The combined
serial JSON hash starts f33002140f6a. Decoding uses prompt arrays
alone. Match dec17FourLongA, dec17FourLongB, dec17FourLongC in that
order. A and C use the same scalar FIFO driver (8382e3219dad).
B uses the grouped FIFO driver (c8da8c2884ac). All use the same
host library, CUDA binary, checkpoint, copy teams and 128 output
tokens per request. No prefix reuse. The SSH session observing C
dropped. The original process finished all seven groups with its
usual checks. No restart.

```bash
panel=protected/pair8192/interleaved.json
for d in dec17FourLong{A,B,C}; do
  python3 -B test/inkling2_small_tc_pair.py "$RAW/dec17FourExtend/combined.json" \
    "$RAW/$d/$panel" --pipeline-width 4
done
PYTHONPATH=tools python3 -B - "$RAW" <<'PY'
import json, sys
from pathlib import Path
from benchmark_small_campaign import reversal
def rates(arm):
    path = Path(sys.argv[1]) / ("dec17FourLong" + arm) / "protected/pair8192/interleaved.json"
    return [508 / r["decode_seconds"] for r in json.loads(path.read_text())["runs"]]
print(reversal([rates(arm) for arm in "ABC"]))
PY
```

| Warm metric | A | B | C |
|---|---:|---:|---:|
| Pooled aggregate decode tok/s | 28.10 | 34.34 | 28.01 |
| Median group tok/s | 27.30 | 33.21 | 27.27 |
| Group min–max tok/s | 25.23–32.74 | 29.76–42.12 | 25.05–32.53 |
| Output/s with prefill | 13.75 | 15.09 | 13.82 |
| Aggregate prefill tok/s | 1,712 | 1,713 | 1,733 |
| Mean first / last token s | 19.00 / 37.21 | 18.99 / 33.90 | 18.77 / 37.04 |
| ITL p50 / p95 / p99 / max ms | 121 / 238 / 339 / 727 | 112 / 159 / 253 / 690 | 121 / 239 / 342 / 725 |
| Upload MiB per transition | 1,028.42 | 1,028.08 | 1,028.38 |
| GPU J per transition | 12.35 | 10.04 | 12.39 |
| Process CPU / peak RSS GiB | 428% / 379.77 | 459% / 369.22 | 430% / 379.77 |
| GPU 0 / 1 peak sampled MiB | 90,702 / 91,268 | 90,870 / 91,266 | 90,870 / 91,262 |

The first cold-process groups reached 26.38, 31.56 and 26.39 tok/s.
All 3,584 tokens per arm, prefill and continuation logit digests,
dispatch and stage checks passed. Each arm had 3,048 warm transitions,
no warm process storage reads and a maximum one-token lead in each
warm cohort. B won each warm comparison. Median ratios were 1.217
[1.188, 1.272] and 1.218 [1.193, 1.281] with paired bootstrap
resampling of the six groups. This describes one development mix
with persistent cache state. Keep grouped pairs as a qualified
experimental control. Additional production qualification and a
different transfer strategy remain necessary.

### Bounded FP32 local history on the grouped pipeline

Experiment f1d9f8b adds `-DIFN_SMALL_LOCAL_KV` to the Small paired
tile build. Each card owns 20 local and four global layers. Global
K/V stays at full context. Local layers reserve at most 2,560 rows.
Before a tile would overflow, copy the last 1,024 rows to the
beginning of each bank on its stream. The spare 512 rows guarantee
disjoint source and destination even for a full incoming tile.
Keep attention dispatch thresholds and convolution positions absolute.
The current rewind boundary is before the first move.

Eight live lane allocations on **each** card, MiB from cudaMemGetInfo
after a warm allocation, without the model or expert pool. Compare
dec17LaneMemLimit/memory.jsonl with dec17CompactEight4/memory.jsonl.

| Reserved positions | Full | Compact | Released |
|---:|---:|---:|---:|
| 8,320 | 15,570 | 8,370 | 7,200 |
| 8,704 | 16,208 | 8,528 | 7,680 |
| 10,240 | 18,800 | 9,200 | 9,600 |
| 21,928 | 38,528 | 14,320 | 24,208 |
| 32,769 | 56,832 | 19,072 | 37,760 |

These are allocation probes only. The integrated comparison uses
8,192 prompt tokens and 128 generated tokens per lane.

- dec17KvSan ran the host address test across 66 combinations under
  Linux ASan and UBSan. Local macOS ordinary C passed. Its sanitizer
  build stalled during startup before main.
- dec17LocalQual3/{full,compact}.sh both passed the exact CUDA state
  suite with `--wide-dense --long-prompt`, including asymmetric moves
  and swapped paired lanes. dec17LocalQual4/run.sh used CUDA 13.5
  Compute Sanitizer on ifn_small_pair_values with zero errors.
- The scalar equality assertion in the exact suite fails on the
  direct tensor-core configuration, including the previous binary
  (dec17BaseCheck). dec17CausalProbe/test/probe.py compared 101 rows.
  Previous, full and compact profiles all first differed from scalar
  at zero-based row 36, the first 16-row tile. Maximum absolute
  difference was 0.00011937. Perturbing suffixes at eight offsets
  preserved earlier outputs exactly. Both full and compact passed
  the dedicated `--direct-chunk` test. Keep exact checks unchanged
  and compare real requests against the same arithmetic profile.

#### Matched integrated screen

Run dec17CompactEight4/run.sh with dec17LocalQual4/native.so.
The driver matches dec17PairEight byte for byte (c5a7ec65ee25).
Keep configured expert limits of 74 and 80 GiB and the 8 GiB
reserve. Both GPUs passed idle checks. Verify each arm from the
campaign root using the repository checker.

```sh
for d in dec17PairEight dec17CompactEight4; do
  python3 -B test/inkling2_small_tc_pair.py "$RAW/dec17WideOracle/combined.json" \
    "$RAW/$d/protected/pair8192/interleaved.json" --pipeline-width 8
done
```

| Warm metric | Full | Compact |
|---|---:|---:|
| Aggregate committed decode tok/s | 24.15 | 27.50 |
| Group 2 / group 3 tok/s | 22.29 / 26.35 | 25.28 / 30.16 |
| Aggregate prefill tok/s | 2,190 | 2,195 |
| Mean first token s | 29.61 | 29.54 |
| Output/s with prefill | 14.22 | 15.33 |
| ITL p50 / p95 / p99 / max ms | 277 / 547 / 627 / 1,422 | 245 / 476 / 559 / 1,381 |
| GPU 0 / 1 expert hit % | 78.87 / 77.71 | 82.58 / 81.27 |
| Upload MiB per transition | 1,624 | 1,351 |
| GPU J per transition | 12.47 | 11.38 |
| Process CPU / peak RSS GiB | 602% / 380.05 | 550% / 380.06 |
| Peak GPU 0 / 1 MiB across run | 90,700 / 91,268 | 90,694 / 91,264 |

All 24 requests matched serial predictions (3,072 tokens), prefill
and continuation logit hashes and prompt routing counts. Warm skew
remained at most one token and process storage reads stayed at zero.
The warm denominator covers 2,032 transitions. Smaller histories
left more space for experts under the same reserve. Sampled model
peak barely moved while uploads fell 16.8% and decode rose 13.9%.
Keep this opt-in for a return control and longer mixed contexts.
Two warm development groups cannot establish a release performance
claim. Expert traffic still exceeds 1.3 GiB per useful transition.

#### Full-history return control · 05:14–05:18 CET

dec17KvReturn used dec17LocalQual/full.so built from the same
source as compact with IFN_SMALL_LOCAL_KV off. The driver digest
remained c5a7ec65ee25. Verify as above with d=dec17KvReturn.
All 3,072 tokens and both logit digests per lane matched. Warm
aggregate decode returned to 24.14 tok/s with groups at 22.30
and 26.31. Compact won both matched comparisons by 13.3–14.7%.
The control returned to 1,623 MiB uploaded per transition, 548 ms
p95, 29.63 s mean first token, 2,189 prompt tok/s, 14.21 output
tok/s including prefill, and 12.42 GPU J per transition. Peak
VRAM was 90,700 / 91,268 MiB. No warm process storage reads.
Both full-history arms had essentially the same performance.
Use compact as an experimental B=8 control. The wider production
qualification and longer mixed-context checks remain open.

### Which transfers can a replacement policy prevent?

dec17WideDemand/run.sh instruments the compact pipeline from
dec17CompactEight4. The driver digest starts 530981bbc050.
Capture the two ordered resident key sets and payload sizes
immediately after local frequency setup. For every paired layer
record layer, 16 routed IDs in selection order and absent IDs
deduplicated in first-use order, before either row accesses its
weights. Save final payload sizes and the actual prompt histograms.
The three routes files have SHA-256 prefixes a34d4cfe5bab,
53f792eb9f0b and fee2c18d1d01. This run includes recording overhead.
Use separate arms for wall time.

```sh
d="$RAW/dec17WideDemand"
python3 -B test/inkling2_small_tc_pair.py "$RAW/dec17WideOracle/combined.json" \
  "$d/protected/pair8192/interleaved.json" --pipeline-width 8
python3 -B tools/replay_small_stages.py "$d/protected/pair8192/interleaved.json" "$d"
```

All serial checks passed. Replay reconciles the actual miss count,
total bytes and MXFP8 bytes per card in all three groups. Normalize
the two warm groups by 2,032 committed transitions. First-use
misses are compulsory only given the observed initial placement.
A reload follows a previous visit in this decode.

| MiB per transition | GPU 0 | GPU 1 | Combined |
|---|---:|---:|---:|
| First use, absent at start | 92.71 | 112.98 | 205.69 |
| Initially resident, evicted before first use | 13.32 | 23.71 | 37.03 |
| Reload | 465.33 | 643.14 | 1,108.48 |
| Measured total | 571.36 | 779.83 | 1,351.19 |
| Of which MXFP8 | 0 | 364.04 | 364.04 |
| Modeled current scores | 571.47 | 779.50 | 1,350.97 |
| Modeled half demand | 546.48 | 749.01 | 1,295.49 |
| Modeled quarter demand | 534.26 | 731.23 | 1,265.48 |
| Modeled mean across eight prompts | 531.02 | 724.62 | 1,255.64 |
| Modeled zero initial scores | 541.97 | 739.67 | 1,281.64 |
| Offline byte eviction floor | 276.42 | 393.67 | 670.09 |

The initial imbalance was transient. GPU 1 began with 13% local
payload in warmup, then 96% and 97%. Reloads accounted for 82%
of warm traffic. The model grants each stage its observed final
payload capacity immediately. It holds each active pair, uses
the existing 32-slot victim search and ignores allocator behavior.
The floor additionally assumes perfect future knowledge and
partial byte eviction. At 53.6 GiB/s per GPU, GPU 1 alone limits
this schedule to about 70 aggregate tok/s at measured traffic,
76 with the proposed mean, or 139 at the offline floor before
computation. Reaching 120 with this prompt mix would require
fewer than 458 MiB per GPU per useful transition at that bandwidth.

The current score saturates at 784 prompt selections. Summing
eight prompts saturates 9,099 and 8,104 of 18,432 initial scores
in the two warm groups. Integer mean demand reduces those counts
to 532 and 653. Test this single change on the real pipeline.

### Mean prompt demand · 05:23–05:27 CET

Raw dec17WideMean/mean.patch changes only the seed input and the
trial tag relative to dec17CompactEight4. The driver digest starts
8c16e96760b1. Before calling prompt_frequency, replace each local
layer histogram with `{e: n // len(prompts) for e, n in row.items()}`.
The remote layers still receive empty histograms. Keep the 65,536
touch aging interval, 32-slot search, paired stage locks, original
weights and 8 GiB reserve setting. Check the candidate separately.

```sh
python3 -B test/inkling2_small_tc_pair.py "$RAW/dec17WideOracle/combined.json" \
  "$RAW/dec17WideMean/protected/pair8192/interleaved.json" --pipeline-width 8 --mean-demand
```

| Warm metric | Sum | Mean |
|---|---:|---:|
| Aggregate committed decode tok/s | 27.50 | 28.71 |
| Group 2 / group 3 tok/s | 25.28 / 30.16 | 26.30 / 31.61 |
| Upload MiB per transition | 1,351.13 | 1,255.53 |
| GPU 0 / 1 MiB per transition | 571.36 / 779.77 | 530.92 / 724.61 |
| Aggregate prefill tok/s | 2,195 | 2,134 |
| Mean first token s | 29.54 | 30.40 |
| Output/s with prefill | 15.33 | 15.49 |
| ITL p50 / p95 / p99 / max ms | 245 / 476 / 559 / 1,381 | 235 / 459 / 564 / 1,401 |
| GPU J per transition | 11.38 | 11.18 |
| Process CPU / peak RSS GiB | 550% / 380.06 | 531% / 380.05 |
| Peak GPU 0 / 1 MiB across run | 90,694 / 91,264 | 90,694 / 93,424 |

All 3,072 tokens and prefill and continuation logit hashes matched.
Warm lead stayed within one token. Process storage reads stayed
at zero in warm prefill and decode. Replay predicted 1,255.64
MiB per transition. The candidate reduced upload traffic by 7.1%
and improved decode by 4.4%. Prefill fell 2.8% and p99 rose 5 ms.
One GPU 1 sample reached 93,424 MiB. The instrumented sum control
also had one such sample at 93,420 MiB. The reserve limits expert
admission and does not guarantee that much free memory throughout.
Keep mean seeding experimental. Two warm groups and a 1% end-to-end
gain do not justify promotion. Prioritize a schedule that reduces
reload demand across workers and check transient memory at cohort
transitions before increasing residency.

### Would wider layer groups prevent B=8 reloads?

Use the dec17WideDemand replay command above with `--grouping`.
The capture records 24 ordered layers per owner visit. Sort each
owner's exclusive intervals by time to identify the pair and token
ordinal of each visit. Then group only pairs at the same ordinal.
Hold the union through all accesses, retaining the original eight
picks per row, layer-local mean prompt seed and 32-slot victim search.
The two-row reference follows pair index within each ordinal. Its
modeled uploads match the original visitation order in this capture.

| Rows sharing one layer visit | 2 | 4 | 8 |
|---|---:|---:|---:|
| Selections per transition | 384 | 384 | 384 |
| Distinct experts per transition | 373.86 | 350.31 | 316.90 |
| Unique weight MiB per transition | 7,272 | 6,815 | 6,164 |
| Modeled H2D MiB per transition | 1,255.64 | 1,250.74 | 1,244.76 |
| GPU 1 H2D MiB per transition | 724.62 | 722.71 | 721.36 |
| Fresh slots across 2,032 transitions | 5,427 | 6,028 | 8,723 |

Unique weight bytes assume perfect sharing within each visit. Both
rows still need their own products even when they share a matrix.
These estimates exclude register pressure, actual VRAM reads,
allocator timing and the cost of waiting for other workers.
Eight rows cut the potential weight reads by 15.2%, yet reduce
modeled uploads by just 0.87%. GPU 1 alone improves by 0.45%.
Defer a lockstep eight-row scheduler for this purpose. It would
also put current pipeline overlap at risk. Consider larger shared
products separately if device arithmetic becomes the limiting cost.

### Four requests with compact local history · 05:28–05:37 CET

Keep the grouped-pair FIFO driver c8da8c2884ac and the same 28
development requests used in dec17FourLongB. Replace only the
CUDA library with dec17LocalQual4/native.so in dec17BoundFour
and revert to dec17LocalQual/full.so in dec17BoundReturn. The
first control predates the compact build. The return is built
from the same source as compact with the new option disabled.

```sh
for d in dec17FourLongB dec17BoundFour dec17BoundReturn; do
  python3 -B test/inkling2_small_tc_pair.py "$RAW/dec17FourExtend/combined.json" \
    "$RAW/$d/protected/pair8192/interleaved.json" --pipeline-width 4
done
```

| Warm metric | Full | Compact | Full return |
|---|---:|---:|---:|
| Aggregate committed decode tok/s | 34.34 | 35.95 | 34.31 |
| Aggregate prefill tok/s | 1,713 | 1,774 | 1,758 |
| Mean first token s | 18.99 | 18.32 | 18.49 |
| Output/s with prefill | 15.09 | 15.70 | 15.31 |
| ITL p50 / p95 / p99 / max ms | 112 / 159 / 253 / 690 | 106 / 153 / 257 / 694 | 112 / 159 / 252 / 702 |
| GPU 0 / 1 upload MiB per transition | 435 / 594 | 388 / 535 | 435 / 594 |
| GPU J per transition | 10.04 | 9.72 | 10.08 |
| Process CPU / peak RSS GiB | 459% / 369.22 | 448% / 369.22 | 465% / 369.22 |
| Sampled peak GPU 0 / 1 MiB | 90,870 / 91,266 | 90,870 / 91,268 | 90,700 / 91,260 |

Each arm matched all 3,584 tokens, prefill and continuation logit
hashes and routing counts against isolated execution. No warm
process storage reads, no reported swap and at most one token
of lead. Compute reversal on 508 divided by each decode interval.
Compact won all six warm groups against both controls. Paired
bootstrap median ratios were 1.047 [1.043, 1.053] and 1.051
[1.043, 1.055] on this shared cache trajectory. The grouped
pipeline now reaches 40% of the 90 aggregate target. Keep the
compact build for experiments. P99 remained slightly higher and
the prefill difference narrowed against the return.

### Can the grouped cache policy help one user?

Use the staged scalar C recipe at 8,192 input and 128 generated
tokens. One process repeats the same source prompt seven times
from fresh sequence state. Exclude the first generation for warm
medians. Keep the 24/24 split, six MiB staging ring across both
cards, unchanged host and CUDA libraries (3fbad19eb6ed and
e6cab98dece7), original FP32 history and greedy arithmetic.
There is no speculation, grouping or prefix caching here.

dec17SoloSeed/trial.patch changes only the test driver. After
rank_prompt and prefer_decode_layers, enter prompt_frequency
with match_slots=True for each owner. Pass loader.prompt_demand
for that owner's layers and empty dictionaries elsewhere. Charge
setup and teardown to the first and last token intervals. Label
the report local-prompt-sqrt-lfu7-match32-v1. The ordinary driver
uses local-prompt-count-lru-v1. Both keep expert slots across
requests while resetting decode rankings.

**Pinned trial excluded from timing decisions.** dec17SoloSeed
and dec17SoloSeedBack used EXPERT_PINNED_MIB=61424 and the
existing delayed pinning. They agreed with the earlier dec17Stage1
on tokens, logit digests and prompt selection counts. The frequency
arm moved 539.17 MiB per transition versus 566.08 for ranked LRU.
Yet the two processes incurred 196,053 and 274,012 major page
faults and 5.74 and 12.24 GiB of warm process storage reads.
Warm rates ranged from 18.29 to 22.09 and 10.69 to 22.56 tok/s.
Host memory pressure and SSH stalls coincided with these tests.
No swap delta was reported. Neither the origin of system-wide
pressure nor a causal link to the pin policy is established.
Avoid further large pin experiments under this host load.

#### Mapped backing without duplicate expert pins · 05:45–05:52 CET

To isolate retention from storage faults, compare dec17SoloMapCtl,
dec17SoloMapSeed and dec17SoloMapBack. Use the same staged scalar
recipe with `unset PROMPT_PIN_AFTER_MIB`, `EXPERT_PINNED_MIB=0`
and a fresh OUT for each run. Keep the two small DMA rings.
Run `bash tools/benchmark_small_campaign.sh extended` with
`DECODE_LOCAL_LRU=ranked` for controls and
`DECODE_LOCAL_LRU=frequency` for the candidate. The original
middle arm uses the isolated driver patch (c21f2da2ec79).
The repository option selects the same experiment explicitly.

| Warm metric | Ranked | Frequency | Ranked return |
|---|---:|---:|---:|
| Median useful decode tok/s | 22.29 | 23.08 | 22.31 |
| Median prefill tok/s | 752 | 757 | 753 |
| Median output/s with prefill | 7.72 | 7.84 | 7.72 |
| ITL p50 / p95 / p99 ms | 40.09 / 74.50 / 111.17 | 38.55 / 74.19 / 112.89 | 40.05 / 74.31 / 109.90 |
| Median upload MiB per transition | 564.46 | 537.06 | 564.46 |
| Median misses / reused slots per request | 3,604 / 1,968 | 3,459.5 / 2,713.5 | 3,604 / 1,966 |
| Median GPU J per transition | 13.28 | 13.06 | 13.29 |
| Process CPU / peak RSS GiB | 199% / 282.95 | 206% / 282.96 | 207% / 282.95 |
| Sampled peak GPU 0 / 1 MiB | 90,880 / 91,254 | 90,880 / 91,264 | 90,880 / 91,254 |

All 21 requests matched on 128 tokens, prefill and continuation
logit hashes and prompt routing counts. Settings matched apart
from decode_eviction. Each GPU accounted for 192 selections per
transition and all uploaded bytes went through staging. No warm
process storage reads or sampled swap. The first control read
6.51 GiB on its initial generation. Exclude cold starts. Using
benchmark_small_campaign.scalar_reversal on the three generation
files gives paired median decode ratios 1.0354 [1.0218, 1.0394]
and 1.0347 [1.0200, 1.0394]. Resampling six repeats of one C
prompt measures repeatability on this workload only. P99 rose
slightly. Keep the policy opt-in pending fresh workloads. Even
with frequency scoring, 23.08 tok/s is 58% of the solo target.

dec17SoloMapCheck repeated the candidate through the repository
switch (driver f296921628c4, campaign a6ca892789e1). All seven
generations matched the prototype including digests, counts
and configuration. Median warm decode was 23.12 tok/s, 537.06
MiB uploaded per transition, p95/p99 74.44/112.41 ms, no process
storage reads or major page faults. Both cards returned to idle.

## 17 December · 05:56–06:02 CET · How late does the first expert transfer start?

Use 8a6e79a and the dec17SoloMapCheck frequency recipe above. Compare
the control with a qualification-only change that reused the route's
free-memory reading through leading cache hits and the first local
miss. All subsequent misses and post-free checks still queried live
capacity. No peer access or extra host pins. The experiment is
rejected. Raw directories under the same campaign root include
run.sh, the tested driver, command, summary and generation records.
The experimental driver hash starts with 9e097b44d122.

| 8,192 C input, 128 generated | Control | Reuse first sample |
|---|---:|---:|
| Untraced directory | dec17SoloMapCheck | dec17MapQuery |
| Warm decode tok/s, median of six | 23.119 | 23.224 |
| Warm range | 22.96–23.14 | 23.18–23.28 |
| Pooled ITL p50/p95/p99 ms | 38.45/74.44/112.41 | 38.29/73.66/112.01 |
| Median MiB uploaded per transition | 537.06 | 537.06 |
| Peak GPU 0/1 MiB | 90,880/91,262 | 90,880/91,268 |
| Peak RSS GiB | 282.95 | 282.96 |

Both arms matched on all seven generations including tokens, prompt
and continuation logit hashes and prompt pick counts. Neither arm
reported storage reads, major faults or swap. A 0.45% difference on
one prompt without a return run is insufficient to retain the change.

Capture each arm separately with PROFILE_WARM=1 and profile-extended
instead of extended. Analyze from the repository with the campaign
root in RAW.

```sh
for pair in dec17MapProfile/dec17SoloMapCheck dec17MapQueryTrace/dec17MapQuery
do
  python3 -B tools/analyze_small_campaign.py --warm-refills \
    "$RAW/${pair%/*}/trial/long8192.sqlite" "$RAW/${pair#*/}/trial/long8192"
done
```

The second generation in each trace matched the corresponding untraced
output. Both recorded 72,296,644,608 expert bytes over 127 transitions.
For each layer reconcile mixed routes with the miss histogram, then
measure the first payload start minus the end of the resident down
projection. A negative gap means DMA began before completion. Use the
intersection of actual kernel and copy intervals for simultaneous work.

| Nsight observation | Control | Experiment |
|---|---:|---:|
| cudaMemGetInfo calls | 6,069 | 3,899 |
| NVFP4 median gap µs | 37.52 | 16.00 |
| MXFP8 median gap µs | 68.77 | 46.82 |
| NVFP4 early starts / mixed visits | 0/1,782 | 212/1,782 |
| MXFP8 early starts / mixed visits | 0/388 | 0/388 |
| Expert DMA overlapping kernels ms/transition | 0 | 0.00595 |

The control's resident gate/up through down intervals totaled
253.75 ms, including activation and gaps. That gives the current split
at most 2.00 ms per transition to hide 11.59 ms of traced expert DMA.
Removing all of that window alone cannot close the 18.25 ms gap
between 23.119 and 40 tok/s. This bound applies to same-route overlap
only. Profile the resident dense path and host synchronization before
considering a schedule that starts transfers across layer boundaries.

## 17 December · Scalar dense traffic and inter-layer gaps

Revisit dec17MapProfile at 8,192 input and 127 subsequent transitions.
The library hashes start with 3fbad19eb6ed (device) and e6cab98dece7
(host). Identify the one-row BF16 path using
[cuda/kernels_gemv.cu](../../../cuda/kernels_gemv.cu) and the
[attention launches](../../../experimental/small/cuda/inkling2_small_cuda_attention.cu).
A 128-thread block produces four outputs. The head has two padded
lanes on the last block. Charge only actual checkpoint elements.

```sql
SELECT gridX, count(*), sum(end-start)
FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
WHERE s.value='ifn_cuda_linear_bf16_nosmem_t_kernel'
  AND blockX=128 AND gridY=1
GROUP BY gridX ORDER BY 3 DESC;
```

| Operation | N × K | Grid X | Calls/step | ms/step | Effective GB/s |
|---|---:|---:|---:|---:|---:|
| Query and gate | 6144 × 4608 | 1536 | 96 | 3.529 | 1541 |
| Attention output | 4608 × 6144 | 1152 | 48 | 1.799 | 1511 |
| Head | 200058 × 4608 | 50015 | 1 | 1.121 | 1645 |
| Key and value | 1024 × 4608 | 256 | 96 | 0.812 | 1116 |
| Relative | 768 × 4608 | 192 | 48 | 0.376 | 904 |
| Router | 384 × 4608 | 96 | 48 | 0.329 | 517 |
| Sink | 48 × 4608 | 12 | 48 | 0.320 | 66 |
| Dynamic taps | 32 × 4608 | 8 | 16 | 0.107 | 44 |

All 50,927 launches reconcile. Effective bandwidth divides logical
weight bytes by kernel duration. Measuring physical DRAM traffic
would require hardware counters. Streaming 11,438,991,360 bytes once
at the nominal 1,792 GB/s on one active GPU would take 6.38 ms
versus the observed 8.39 ms. Even eliminating the narrow sink and
tap launches entirely saves only 0.43 ms. Leave shared kernels alone.

The trace's idle gaps before device attention and post sum to
3.33 ms per step. The median head-end to next layer-zero callback
is 2.50 ms. These include work outside CUDA. See the separate
[host timers](../inkling2-small-profiling.md#inside-the-scalar-frame-and-token-gaps--16-december)
for the breakdown on Hungarian. The 30,747 stream synchronizations
in this trace account for just 0.28 ms/step of idle time. Counting
every wait as recoverable would confuse concurrent work with stalls.

### Host preparation · ordered independent scores

Use the dec17SoloMapCheck recipe and control hashes, including the
same CUDA library. Test the existing parallel softcap with the eight
OpenMP threads set by the extended runner. Before scoring each
residual mixture, compute four independent state dots together so
the CPU can overlap their separate FP32 accumulation chains. Each
state still consumes channels 0 through 4607 in order. Preserve
the scalar tail, softmax, mixture order, finite checks, full logit
hash and greedy selection.

Use a separate qualification directory per arm. The [experiment
patch](depth4.patch) generates a private translation unit for the
Small test executable only. Leave the shared CPU sources in place.
Start from the same raw root's dense512pair build inputs and a
checkout of f98e0d9 with the patch available at PATCH.

```bash
cp "$RAW/dense512pair/"{frame.so,small-avx2.o} .
sed 's/^cc /cc -DIFN_SMALL_PARALLEL_SOFTCAP /' "$RAW/dense512pair/host.sh" >host.sh
if [ "$ARM" = four ]; then
  patch -s -o decoder_exp.c src/cpu/decoder_math.c <"$PATCH"
  sed -i 's|src/cpu/decoder_math.c|-Isrc/cpu decoder_exp.c|' host.sh
fi
ORIGIN='$ORIGIN' bash host.sh
export HOST="$PWD/layerhost.so"
```

The first dec17HostCap script stopped before launch on an unset
ORIGIN. The corrected builds use GCC 13.3, O2, LTO, no fast math and
FP contraction off. Frame library eb0ad3bbafc6, AVX2 object
b0533c0560ae, host f2f8e5d2ca4c for controls and 66e46e46d1d5
for the candidate. The generated source starts with 48cff1625223.
In dec17DepthMicro on logical CPU 16, nine state counts from 1
through 9 gave about 16.25 vs 11.73 µs per depth operation after
warm-up. This diagnostic ran during the first control, so use the
return control as well.

| 8K generated C / 128 outputs | dec17HostCap1 | dec17HostDepth1 | dec17HostCap2 |
|---|---:|---:|---:|
| First decode tok/s | 18.76 | 19.02 | 18.78 |
| Median warm decode tok/s | 23.697 | 24.133 | 23.697 |
| Range | 23.58–23.75 | 23.85–24.20 | 23.62–23.77 |
| Median warm TTFT s | 10.82 | 10.82 | 10.82 |
| Pooled p50/p95/p99 ms | 37.56/72.52/110.82 | 36.82/71.77/110.09 | 37.66/72.67/111.12 |
| GPU peak MiB | 90880/91264 | 90880/91262 | 90880/91262 |
| Median GPU J/transition | 12.27 | 12.64 | 12.75 |

All 21 matched on 128 IDs, prompt and continuation logit hashes,
prompt pick counts, and configuration. Median warm upload was
537.06 MiB per transition in every arm. RSS peaked at 282.95 GiB,
CPU at 206–207% by process averages. No major faults, process
storage reads or swap reported. Both GPUs returned to idle. The
six warm repeats give +1.84% versus each control with paired
bootstrap 95% ranges of +1.54–2.27% and +1.23–2.04% using
scalar_reversal. This measures variation within one repeated prompt.
The earlier serial softcap control at 23.119 tok/s was a separate run.

dec17DepthQA/run.sh checked 32 host fixtures including a tied case
at each of nine depths under AddressSanitizer and UndefinedBehaviorSanitizer.
All 288 score and mixture outputs were byte-identical (combined SHA-256
17cb783339a79836ba049dd1e3264fabc12d4e9b09976e6a74009200525c7307).
Both implementations also rejected a final NaN query component.
Keep the isolated experiment for follow-up across workloads. No change
to the common CPU library or default profile. No fresh prefill rotation,
MTP, multi-request or endurance qualification for this variant yet.

### Budget for the next experiment

At this prompt's miss rate, 537.06 MiB over one measured 53.6 GiB/s
link costs 9.78 ms. Charge one read of the dense matrices plus eight
experts per layer (40 × 17,915,904 and 8 × 32,845,824 bytes per
selected rank). The resulting 19,274,213,376 logical bytes take
10.76 ms at nominal single-card bandwidth. Score, value, attention
state, KV preparation and convolution took another 4.01 ms in the
control trace. With these simplifying assumptions and serialized
work, only 0.45 ms of a 25 ms step remains for everything else.
This is a scenario, not a physical bound. Cache reuse, concurrent
transfers and simultaneous work on two cards change it. Prioritize
a measured two-link scheduling experiment over additional tweaks
to scalar host loops. Preserve ordered reduction and the current
no-peer-access guard.

### 17 December • Single-request expert striping and prompt retention

Can a single request use both links and both GPUs without changing
the scalar reduction? The qualification driver now accepts
`SOLO_STRIPE=1` with staged frequency decode. Dense work and FP32
state stay with the 24/24 layer owners. Split each real row's eight
expert picks across the existing prompt owners. Reuse the paired
expert path, return individual FP32 contributions to their original
slots, then sum in rank order on the layer owner. There is no second
request, padding, speculation or partial sum per GPU.

A per-device occupancy bitmap mirrors successful descriptor updates.
Two seven-core teams can refill concurrently when both sides need
RAM-backed misses. The teams use 12 MiB of pinned staging in total,
versus 6 MiB local. Peer mapping stays disabled. CUDA stages the
cross-device payload. The option affects the Small qualification
driver only. Existing defaults, checkpoint, Mini and ABI stay unchanged.

Same core-1 reservation, two 300 W boards, zero pinned expert backing,
native four-component NVFP4 prompt and scalar FP32 continuation.
Each process prefills 8,192 tokens from scratch seven times. Decode
counts 127 transitions after the first prediction. Warm columns use
the median of runs 2–7, except pooled inter-token percentiles. Wall
includes prefill and decode, excluding startup. Retention uses the
existing SCAN_KEEP_ROWS=32 prompt eviction preference. The decode
policy uses prompt frequencies and matched slots throughout.

| Generated C, 128 outputs | First decode tok/s | Warm tok/s | Warm upload MiB/step | TTFT s | Wall s | p99 ms |
|---|---:|---:|---:|---:|---:|---:|
| Local, dec17HostDepth1 | 19.02 | 24.13 | 537.06 | 10.814 | 16.083 | 110.09 |
| Striped prototype, dec17SoloStripe | 22.44 | 19.52 | 902.98 | 7.501 | 14.001 | 135.22 |
| Striped prototype + retention, dec17SoloKeep32 | 28.17 | 27.83 | 294.09 | 7.455 | 12.020 | 56.14 |
| Local + retention, dec17LocalKeep32 | 20.65 | 28.86 | 275.15 | 10.774 | 15.175 | 58.66 |
| Integrated stripes + retention, dec17StripeKeepReturn | 28.11 | 27.69 | 294.09 | 7.450 | 12.039 | 56.46 |

Retention alone improved warm local decode by 19.6%. Without it,
striping increased transfers by 68% and slowed warm decode. With
retention, integrated striping lost 4.1% of local decode speed but
finished 20.7% sooner. The placement at the end of one continuation
affects the next prompt's residency even with prefix reuse disabled.
Do not attribute that TTFT difference to a faster prefill kernel.
These C runs are separate screens across builds. The integrated run
used 90,692/91,268 MiB peak GPU memory, 282.95 GiB peak RSS, 196%
process CPU and 11.85 GPU J/transition versus 11.48 local with
retention. Zero reported process storage reads in the C runs.

Reproduction from the campaign workspace after the standard GPU checks
and paired expert build (dec17SoloBuild1, nativeLtpair/build.sh).
Use the depth-four host experiment above. SHA-256 prefixes for CUDA,
host, stage and Python driver are a3fae834b56f, 66e46e46d1d5,
f8145faad052 and fb96eaab454f. Each arm requires a new OUT directory.

```sh
unset PROMPT_PIN_AFTER_MIB PREFETCH_YIELD PROMPT_PREFETCH
export CUDA=$PWD/../dec17SoloBuild1/nv.so HOST=$PWD/../dec17HostDepth1/layerhost.so
export MAYA_TC=native-nvfp4x4-f32-v1 EXPERT_PINNED_MIB=0 NO_PEER_ACCESS=1
export OPENBLAS_NUM_THREADS=6 OMP_NUM_THREADS=6 INKLEBERRY_SMALL_ENERGY=1
export SCAN_KEEP_ROWS=32 TC_OUTPUTS=128 DECODE_LOCAL_LRU=frequency
export LENGTH=8192 REPEAT=7 SUITE=dev TC_TURNOVER=0 OUT=$PWD/trial
export INKLEBERRY_SMALL_DECODE_STAGE=$PWD/stage.so SOLO_STRIPE=1
export INKLEBERRY_SMALL_STAGE_CPUS=4,12,28,36,44,52,60,5,13,29,37,45,53,61
bash tools/benchmark_small_campaign.sh extended
python3 -B tools/benchmark_small_campaign.py summarize "$OUT/long8192/generation.json"
```

For local controls set SOLO_STRIPE=0 and use only the first seven
CPUs. Omit SCAN_KEEP_ROWS for the unprotected screen. The prototype
used dec17StripeBuild's temporary single-row adapter. Keep the integrated
entry point for future comparisons.

#### Matched reversal • held-out Hungarian

dec17HeldSolo/run.sh uses SUITE=held with the same integrated binaries
in local, stripe, back order. Run the following in that workspace using
the current analysis tool.

```sh
python3 -B tools/benchmark_small_campaign.py compare-solo-stripe \
  {local,stripe,back}/long8192/generation.json
```

| Warm metric | Local | Stripe | Local return |
|---|---:|---:|---:|
| Decode tok/s | 31.744 | 31.051 | 31.749 |
| Range | 31.71–31.82 | 30.96–31.51 | 31.70–31.76 |
| ITL p50/p95/p99 ms | 30.28/39.47/50.21 | 30.99/39.88/47.59 | 30.25/39.69/51.48 |
| Decode upload MiB/transition | 154.96 | 163.93 | 154.96 |
| Prefill upload GiB/request | 179.82 | 114.13 | 179.82 |
| TTFT s | 10.312 | 7.107 | 10.327 |
| Wall s | 14.310 | 11.196 | 14.326 |
| GPU J/transition | 10.75 | 11.35 | 10.79 |
| Peak GPU MiB over process | 90690/91268 | 90690/91260 | 90868/91268 |
| Process CPU | 158% | 173% | 167% |

All 21 matched dec17HuStage1/before on prompt IDs, predictions,
prefill and decode logits digests and prompt pick counts. No swap.
Peak RSS 273.89 GiB. First decode rates were 21.80/32.36/22.41.
Use caution with cold comparisons. Only the initial local request
reported storage reads (14,696,509,440 bytes). First prefill uploaded
257.27 GiB in every arm. Warm striping saved 65.7 GiB of prompt uploads
here and 69.4 GiB on C. The Hungarian striped/control ratios for warm
decode were 0.978 and 0.978 (paired bootstrap 95% intervals
0.974–0.987 and 0.976–0.987). Wall throughput ratios were 1.278 and
1.280. These intervals describe six repeats of one prompt per arm.

#### Refill overlap and disposition

dec17StripeTraceQA/run.sh exercised both owner directions on layers
0 and 40, including all-local, all-remote, mixed, injected refill failure
and retry, plus paired regressions. Both normal and Compute Sanitizer
memcheck runs passed. The local Small suites passed 350 checks
including audit-check. Reproduce in a separate workspace with the
striped development environment above.

```sh
python3 -B test/inkling2_small_cuda_ep.py "$CUDA" --check-parallel
compute-sanitizer --tool memcheck --error-exitcode 55 \
  python3 -B test/inkling2_small_cuda_ep.py "$CUDA" --check-parallel
PROFILE_WARM=1 bash tools/benchmark_small_campaign.sh profile-extended
python3 -B tools/analyze_small_campaign.py --warm-continuation \
  trial/long8192.sqlite ../dec17StripeKeepReturn/trial/long8192
```

The warm capture matched tokens, logit digests, prompt picks and 24,181
remote selections out of 48,768. CUDA reported exactly 570,281,236
bytes on each staged peer leg. Expert uploads were 38,877,511,680 bytes,
+17,915,904 and +14,929,920 bytes by GPU versus the corresponding
unprofiled repeat. The cause of the small residency difference is
unresolved. matched_upload_bytes is false. Use this trace for overlap
only and keep it outside the timing comparison.

Of 4.821 s captured over 127 transitions, kernels alone occupied
2.275 s, copies alone 0.825 s, both 0.002 s and neither 1.719 s.
Concurrent kernels across the boards covered 309 ms. Simultaneous
expert uploads covered only 54 ms, with 741 ms of expert transfer
exposed and no observed overlap with kernels. These are subsets of
the preceding times. The decode post callback accounted for 883 ms
of the idle intervals. Both GPUs returned to idle and hs-metrics
remained active.

Keep striping experimental. Local retention won warm decode on both
inputs. The faster repeated-request completion merits a separate
fresh-prompt rotation and longer continuation test before considering
a scheduling change. Neither result clears 40 tok/s or requalifies
the 21,800-token fresh prefill target. No new MTP or serving claim.

## 17 December · Changing long prompts followed by scalar decode

Hypothesis from the repeated 8K screen: retaining the prompt layout
during decode saves the next prefill some traffic. The open question
was whether it still helps on a different request. Run three processes
in local / stripe / local order under the same reservation, using
the integrated recipe above with the following overrides.

```sh
export TC_TURNOVER=solo SUITE=dev LENGTH=21800 REPEAT=7 TC_OUTPUTS=128
for arm in local stripe back
do
    export OUT=$PWD/$arm SOLO_STRIPE=0
    export INKLEBERRY_SMALL_STAGE_CPUS=4,12,28,36,44,52,60
    if [ "$arm" = stripe ]; then
        export SOLO_STRIPE=1 INKLEBERRY_SMALL_STAGE_CPUS=$INKLEBERRY_SMALL_STAGE_CPUS,5,13,29,37,45,53,61
    fi
    bash tools/benchmark_small_campaign.sh extended || exit 1
done
python3 -B tools/benchmark_small_campaign.py compare-solo-stripe \
    {local,stripe,back}/long21800/generation.json
```

The C prompt starts each process. Pool the following six unseen
prompts by total tokens over total seconds per phase. English,
TypeScript, JSON, math, legal and extraction contribute 130,800
input tokens and 762 decode transitions per arm. Each first prediction
is charged to TTFT. No repeated prefix or reused history. Each input
has one observation per process. p99 pools individual decode intervals.
All arms use 74/80 GiB expert budgets, zero permanently pinned experts,
mapped backing and 32-row scan retention. See each run.sh for builds,
GPU guards and the initial environment. Commands below use the current
analysis tool against the raw campaign root.

### 8,192-row expert window

dec17FreshFull at 353fcad. The common CUDA, host and frame window splits
each prompt into three passes (144 layer windows). All 21 complete
generations matched across arms, including prompt and decode logit
hashes and per-GPU prompt selection counts. The first predictions
and prompt digests agreed with mxcountRotation22. No sampled swap.

| Fresh metric | Local | Stripe | Local return |
|---|---:|---:|---:|
| Prefill tok/s | 1,257 | 1,545 | 1,330 |
| Decode tok/s | 24.75 | 28.44 | 24.92 |
| Mean TTFT s | 17.35 | 14.11 | 16.39 |
| Mean wall s | 22.48 | 18.57 | 21.49 |
| Upload GiB/prompt | 205.78 | 149.25 | 205.78 |
| Upload MiB/transition | 338.80 | 152.08 | 338.80 |
| p50/p95/p99 ms | 37.02/60.70/77.42 | 33.80/42.94/53.50 | 36.98/60.08/76.08 |
| GPU J/transition | 13.07 | 12.60 | 13.19 |
| Process storage reads GB | 8.67 | 1.27 | 0.0075 |

First-request decode was 18.90 / 26.10 / 18.69 tok/s. GPU peaks
were 91,898 / 93,420 MiB across the three processes and RSS peaked
at 363.12 GiB. Storage reads varied substantially, especially in the
first arm. Against the faster return control, striping won all six
decode comparisons, raised pooled decode by 14.1% and reduced mean
wall time by 13.6%. This reverses the warm decode result on identical
8K prompts. Both workload and length changed.

### 22,016-row expert window

Build dec17WideSoloBuild with IFN_SMALL_PASS_22016 in place of
IFN_SMALL_PASS_8K in all three libraries. Use the same scalar host
experiment and dec17SoloBuild1/build.sh with that substitution.
dec17WideSoloBuild/run.sh records the commands. SHA-256 prefixes
e937565d939e CUDA, fc322a34e7aa host and 13cfc148c31d frame.
The NVFP4x4 plan derives its expert tile as one quarter of the
window. This changes 2,048 to 5,504 rows while keeping the same
plan family. There is one pass (48 layer windows). The prompt
scan ranks residency once using the whole prompt. The previous
build ranked after each of three windows, ending with 5,416 rows.
The same 32-pick cutoff selects different sets across these builds.

Run dec17FreshWide with the larger build. Check all three arms
against their smaller counterparts and the fixed prefill evidence
in mxcountRotation22. Every prompt matched the first prediction,
logit digest and per-device selection counts. All 21 complete
generations matched dec17FreshFull. No fresh storage reads.

```sh
for arm in local stripe back
do
    python3 -B tools/benchmark_small_campaign.py compare-solo-window \
        "$RAW"/{dec17FreshFull,dec17FreshWide}/"$arm"/long21800/generation.json
done
```

| Fresh metric | Local | Stripe | Local return |
|---|---:|---:|---:|
| Prefill tok/s | 1,389 | 1,700 | 1,371 |
| Decode tok/s | 23.25 | 21.46 | 23.46 |
| Mean TTFT s | 15.69 | 12.82 | 15.90 |
| Mean wall s | 21.15 | 18.74 | 21.32 |
| Upload GiB/prompt | 212.93 | 156.40 | 212.93 |
| Upload MiB/transition | 414.21 | 451.07 | 414.21 |
| p50/p95/p99 ms | 37.94/71.52/100.68 | 40.59/76.58/126.02 | 37.46/72.04/99.76 |
| GPU J/transition | 13.91 | 15.49 | 13.84 |

First-request decode was 17.01 / 19.93 / 17.49 tok/s. GPU peaks
were 93,358 / 94,880 MiB and RSS peaked at 363.13 GiB. Against the
8,192-row striped run, the wider build saved 1.29 s of prefill
but required 299 MiB more per decode step. At the historical 53.6
GiB/s single-link rate, that increment alone would take 5.45 ms
if serialized. Even a perfectly balanced 107.1 GiB/s split costs
2.73 ms before staging. Observed mean transition time increased
by 11.43 ms. Reject the wider build with these settings as a decode
optimization. Isolate prefetch and retention before choosing a window.

### Yielding prompt prefetch with scalar DMA teams

dec17FreshOverlap uses the larger build and the new qualification
driver (13e4358f742f). Set PROMPT_PREFETCH=1 and PREFETCH_YIELD=1.
Use prior prompt demand from stable RAM while the next prompt runs
attention. The router requests a stop, joins outstanding uploads and
charges all traffic including unused predictions. Require all pending
accounting to finish before publishing the decode rings. Drain the
prefetch executor before closing either mapped weights or staging
resources on failure. No CPU cores or pinned buffers were added.
The scheduled uploads can interrupt the cold slot ordering.

```sh
for arm in local stripe back
do
    python3 -B tools/benchmark_small_campaign.py compare-solo-window --prefetch \
        "$RAW"/{dec17FreshWide,dec17FreshOverlap}/"$arm"/long21800/generation.json
done
```

| Fresh metric | Local | Stripe | Local return |
|---|---:|---:|---:|
| Prefill tok/s | 1,716 | 2,041 | 1,672 |
| Decode tok/s | 23.24 | 20.86 | 23.04 |
| Mean TTFT s | 12.70 | 10.68 | 13.04 |
| Mean wall s | 18.17 | 16.77 | 18.55 |
| Upload GiB/prompt | 227.80 | 172.19 | 227.35 |
| Prefetched GiB/prompt | 95.30 | 90.12 | 92.95 |
| Unused subset GiB/prompt | 14.79 | 15.48 | 14.34 |
| Upload MiB/transition | 416.15 | 457.32 | 416.11 |
| p50/p95/p99 ms | 37.39/73.56/108.38 | 41.74/79.47/130.11 | 37.94/71.88/103.29 |
| GPU J/transition | 13.95 | 15.79 | 14.00 |

All 21 matched the same reference IDs, logit digests and pick counts.
First decode speeds were 17.52 / 19.90 / 14.87 tok/s. GPU peaks
93,358 / 94,880 MiB, peak RSS 363.13 GiB, zero fresh process storage
reads. Prefetch helped all three prefill arms. Striping with prefetch
cut mean request time by 1.97 s versus the same placement without
prefetch but increased decode p99. Keep opt-in for the next screen.

### Protect fewer experts in the large scan

The 32-pick cutoff represents 0.59% of the smaller build's final
window, but just 0.15% of a 21,800-row scan. Use the existing
SCAN_KEEP_ROWS=256 option (1.17%) with wide striped prefetch to
evict less frequent experts first.
Use the striped arm from dec17FreshOverlap, dec17FreshKeep256, then
dec17FreshKeepBack. Each runs in a separate process. Keep all other
settings fixed, including pinned memory, resident expert budget and
prefetch yielding. Check both controls against the same candidate.

```sh
for control in dec17FreshOverlap dec17FreshKeepBack
do
    python3 -B tools/benchmark_small_campaign.py compare-solo-window --retention \
        "$RAW/$control/stripe/long21800/generation.json" \
        "$RAW/dec17FreshKeep256/stripe/long21800/generation.json"
done
```

| Fresh metric | 32 | 256 | 32 return |
|---|---:|---:|---:|
| Prefill tok/s | 2,041 | 2,043 | 2,107 |
| Decode tok/s | 20.86 | 23.84 | 21.23 |
| Mean wall s | 16.77 | 16.00 | 16.32 |
| Upload MiB/transition | 457.32 | 235.55 | 457.64 |
| p99 ms | 130.11 | 63.75 | 126.24 |
| GPU J/transition | 15.79 | 14.61 | 15.48 |

All 21 matched. Every fresh decode was faster at 256. Versus the
faster control that is +12.3% pooled decode, −3.1% prefill and
−2.0% wall time. First request decode was 19.90 / 22.79 / 19.94.
Zero fresh storage reads, same sampled GPU and host peaks as the
previous panel. This test establishes sensitivity to the cutoff.
It cannot establish an optimal value across contexts or workloads.

### Smaller window with prefetch and 32-pick cutoff

dec17FreshSmallOverlap repeated just the striped dec17FreshFull
arm with yielding prefetch and driver 13e4358f742f. Recheck using
compare-solo-window --prefetch with those two stripe reports in
control / trial order. First TTFT 23.61 s, first decode 25.73 tok/s.
Fresh prefill improved from 1,545 to 1,717 tok/s. Mean TTFT
12.69 s and wall 17.19 s. Fresh decode 28.27 tok/s (27.23–29.57),
ITL 34.01/44.21/51.85 ms, 12.55 GPU J/transition. Uploads averaged
153.31 GiB per prompt (38.49 prefetched, 5.79 unused) and 152.10 MiB
per transition. Sampled peaks 91,882 / 93,416 MiB, 363.12 GiB RSS.
No fresh process storage reads. One screen, no separate return arm.

Across all twelve processes, 84/84 generations matched on all 128
IDs, prompt and continuation logit hashes and prompt pick counts.
No sampled swap. Seven distinct prompts are represented. The counts
do not establish full per-token routing equivalence. The local Small
checks passed (231 discovered tests, 85 refill, 24 expert RAM and
11 audit tests). No changes to Mini, inference ABI or defaults.

Keep the smaller striped configuration as the long-input decode
control. The larger prefetched window at 256 gave the shortest mean
wall for 128 outputs. At the observed rates the smaller prefetched
window recovers its 2.02 s TTFT disadvantage after roughly 308
transitions if rates hold. Test at least 512 outputs on changing
prompts before treating this extrapolation as a scheduling rule.
The 40 tok/s solo objective remains open. These integrated tests
include scalar staging and a different memory policy from the
2,344 tok/s prefill-only rotation. They do not requalify that gate.

## 17 December · When does faster decode recover the prefill delay?

In dec17LongRev/run.sh at 018b337, use the same seven fresh inputs,
PREFETCH_YIELD=1, PROMPT_PREFETCH=1, SOLO_STRIPE=1 and TC_OUTPUTS=512.
Use the smaller build with SCAN_KEEP_ROWS=32, wider build with 256,
then return to the smaller build with 32. This compares two complete
recipes. Both retain native NVFP4x4 prefill, exact scalar expert math
and FP32 state. The earlier threshold screen isolated one change at
a time. No prefix reuse. Summaries exclude the C startup request.

```sh
python3 -B tools/benchmark_small_campaign.py compare-solo-crossover \
    "$RAW"/dec17LongRev/{small,wide,back}/long21800/generation.json
```

All 21 matched on the 512 tokens, both logit digests and per-GPU
prompt picks. Each also matched the earlier 128-token prefix and
first logit digest. The first process read 1,060,864 bytes from
storage on the six fresh requests, the other two zero. No sampled
swap. First-request decode rates 27.06 / 23.94 / 26.94 tok/s.

| Fresh, six requests | Small window | Wide window | Small return |
|---|---:|---:|---:|
| Prefill tok/s | 1,721 | 2,102 | 1,719 |
| Decode tok/s | 29.31 | 25.58 | 29.35 |
| Time to output 1 s | 12.67 | 10.37 | 12.68 |
| Output 128 s | 17.16 | 15.68 | 17.18 |
| Output 256 s | 21.54 | 20.65 | 21.53 |
| Output 384 s | 25.84 | 25.51 | 25.81 |
| Output 512 s | 30.10 | 30.35 | 30.09 |
| Decode upload MiB/transition | 126.26 | 162.72 | 126.29 |
| ITL p50/p95/p99 ms | 33.03/41.74/48.12 | 37.84/47.95/55.07 | 33.04/41.34/47.62 |
| GPU J/transition | 12.38 | 14.16 | 12.45 |
| Peak GPU MiB | 91894/93414 | 93354/94880 | 91898/93420 |
| Peak RSS GiB | 363.12 | 363.13 | 363.12 |

For each output count average elapsed seconds over six requests,
starting with TTFT, then accumulating every measured interval.
The smaller window took a sustained lead from output 459 and 452
respectively. Individual crossovers in request order were 421, 435,
510, 396, none, 428 and 417, 395, none, 392, none, 438. The previous
308-transition extrapolation missed changing rates. Wide decode
progressed from 23.94 to 26.45 tok/s between the first 127 and last
128 transitions. Small progressed from 28.25 to 30.02. The difference
in mean completion time at 512 was below 1%. Keep scheduling flexible.

### Transfer screen • separate from the crossover

dec17MoveBuild/run.sh applied move.patch in scratch to 4c4e967's
unchanged CUDA sources. Supply the scalar peer's input, selected
route and return order directly from the existing host copies.
Keep the packed FP32 result transfer unchanged. This replaces three
peer copies per communicating layer. The earlier dec17StripeTraceQA
sample recorded 24,332 peer copy calls in 127 transitions, totaling
1.21 ms/transition of runtime call duration including concurrent work.
That limits the potential from call overhead alone.

dec17MoveQA used CUDA ba4f73888a8a with the small-window arm above.
Both --check-parallel and Compute Sanitizer memcheck passed on the
synthetic cases. All seven generations matched tokens, both digests
and pick counts. Fresh prefill 1,720 tok/s, decode 29.79 tok/s,
ITL 32.53/40.96/46.67 ms, mean wall 29.83 s and 12.35 GPU J/step.
126.26 MiB uploaded per transition, peak 91,898/93,420 MiB on the
devices and 363.12 GiB RSS. Zero fresh process reads. The 1.5% decode
gain versus the faster control lacks a separate reversal. Leave the
transport experiment in scratch. No change to peer mapping.

### Separate prefill geometry from decode residency

Use the larger native window, keep the full prompt projection and
rank expert slots for retention on a suffix only. The suffix contains
the 5,416 rows of the final small-window pass on this fixture. This
is a controlled probe, not a recommended constant for other lengths.
All token rows still participate in attention, convolution, routing,
upload accounting, ordered touches, prompt predictions and the
frequency prior used by decode. No second prefill, KV conversion or
second set of weights. The only extra host work is counting the
suffix picks once per layer. SCAN_RANK_TAIL is off by default.

dec17Tail/run.sh uses dec17LongRev/wide settings, host fc322a34e7aa,
device e937565d939e and driver bed86d747372. Set SCAN_KEEP_ROWS=32
in both arms. Set SCAN_RANK_TAIL=5416 for tail, unset for full.
Run tail first, then full. Recheck with

```sh
python3 -B tools/benchmark_small_campaign.py compare-solo-window --rank-tail \
    "$RAW"/dec17Tail/{full,tail}/long21800/generation.json
```

| Fresh, six requests | Whole window | Recent rows |
|---|---:|---:|
| Prefill tok/s | 2,104 | 2,101 |
| Decode tok/s | 24.65 | 26.03 |
| Mean TTFT s | 10.36 | 10.38 |
| Mean wall s | 31.09 | 30.00 |
| Upload MiB/transition | 216.08 | 147.16 |
| ITL p50/p95/p99 ms | 37.90/55.23/83.90 | 37.36/45.96/53.36 |
| GPU J/transition | 14.39 | 14.04 |

All 14 matched dec17LongRev/wide on predictions, logit digests and
prompt pick counts. First decode 23.04 and 23.96 tok/s respectively.
No fresh process reads or sampled swap. Peak RSS 363.13 GiB, GPU
peaks 93,358/94,878 MiB. All six fresh requests decoded faster with
the shorter ranking window. The narrower signal reduced uploads by
31.9% and p99 by 36.4%. Its 5.6% decode improvement is versus the
matched 32-pick arm. Versus the previous 256-pick wide recipe, the
gain was 1.8%. Keep this option isolated for broader qualification.

### Give exact decode its own launch geometry

Long prompts can exceed the 65,535 grid Y limit for picks. Their
grid puts picks on X. The [paired geometry screen](../inkling2-small-batching.md#isolating-launch-geometry-from-memory-capacity)
suggested the same choice could hurt decode. For compact NVFP4x4
only, add -DIFN_SMALL_DECODE_COLUMNS to dec17WideSoloBuild/build.sh.
The exact expert gate/up and down projection kernels now place
output columns on X and at most sixteen decode picks on Y. Retain
the prompt grid for wide products, activation and scatter. Same
FP32 reduction order and memory layout. No runtime switch, second
model, handoff conversion or change to Mini.

Reproduce with dec17Tail/tail as the initial control, dec17ColumnsQA/tail
as candidate and dec17ColumnsQA/back as return. Same large window,
prefetch and recent ranking above in all three. dec17ColumnsBuild/run.sh
records the compile. CUDA SHA-256 prefixes e937565d939e, 1c3d5fc14c5a,
e937565d939e. Check binary hashes separately because generation metadata
is identical. The initial control preceded the full-ranking screen.
The candidate and return ran consecutively in the same reservation.

| Fresh, six requests | Picks X | Columns X | Picks X return |
|---|---:|---:|---:|
| Prefill tok/s | 2,101 | 2,101 | 2,094 |
| Decode tok/s | 26.03 | 28.39 | 25.95 |
| Mean TTFT s | 10.38 | 10.38 | 10.41 |
| Mean wall s | 30.00 | 28.37 | 30.10 |
| Upload MiB/transition | 147.16 | 147.16 | 147.14 |
| ITL p50/p95/p99 ms | 37.36/45.96/53.36 | 34.06/43.41/51.53 | 37.39/46.38/54.37 |
| GPU J/transition | 14.04 | 12.69 | 14.04 |

All six fresh requests decoded faster versus both controls (+9.1%
and +9.4% pooled). First decode was 23.96 / 25.81 / 23.76 tok/s.
No fresh process storage reads or sampled swap. Peak GPU 93,352 /
94,880 MiB and RSS 363.13 GiB. Remote selection counts agreed.
The synthetic single and paired CUDA fixture and Compute Sanitizer
memcheck passed. Across dec17LongRev, dec17MoveQA, dec17Tail and
dec17ColumnsQA, 56/56 generations on seven distinct prompts matched
all 512 token IDs, prompt and decode logit digests and prompt pick
counts. Local regression suites passed 354 checks.

Keep the split layout opt-in. It combines the wide profile's TTFT
with 97% of the smaller profile's decode rate. It finished 512 outputs
in 5.7% less time than the smaller return control. The historical
prefill-only rotation and 40 tok/s solo target remain separate gates.
Test on real repository prompts and longer outputs before promotion.

### Split layout on repository code and long continuations

Does the column-first launch still help as expert traffic rises? Keep
the preceding wide-window configuration and numerics at 483c054.
Change only the CUDA library between picks X, columns X and picks X
again. Verify the four frozen 16,384-token files against
`cktim1/input.sha256`. Each arm starts a new process. No prefix reuse.
The following commands assume the reservation and stage settings above,
including SOLO_STRIPE=1, SCAN_KEEP_ROWS=32 and SCAN_RANK_TAIL=5416.
Use a separate OUT per invocation. The raw directories below include
run.sh, binary hashes, GPU samples and long8192/generation.json per arm.

```sh
export SUITE=corpus LENGTH=8192
# dec17ColumnsCode — same C input three times
REPEAT=3 TC_OUTPUTS=2048 TC_TURNOVER=0 bash tools/benchmark_small_campaign.sh extended
# dec17ColumnsFreshCode — first halves of C, docs, Python, CUDA,
# then second halves of C, docs and Python
REPEAT=7 TC_OUTPUTS=512 TC_TURNOVER=solo bash tools/benchmark_small_campaign.sh extended
```

Exclude the first request in each process. Divide total prompt tokens
by prefill time and subsequent tokens by their summed decode intervals.
The first prediction belongs to prefill. Pool intervals for percentiles.

| Repeated C, two warm requests | Picks X | Columns X | Picks X return |
|---|---:|---:|---:|
| Prefill tok/s | 1,003 | 1,001 | 1,003 |
| Decode tok/s | 24.24 | 26.12 | 24.19 |
| Mean wall s | 92.60 | 86.57 | 92.79 |
| Upload MiB/transition | 356.99 | 356.99 | 356.99 |
| ITL p50/p95/p99 ms | 40.05/51.63/61.28 | 37.10/49.34/59.22 | 40.23/51.69/62.01 |
| GPU J/transition | 13.96 | 12.78 | 14.11 |

All nine requests reached 2,048 outputs. Warm throughput improved
7.7–8.0% at unchanged expert traffic. Each warm prefill uploaded
167.92 GiB even on repeated C. This stresses weight movement at short
prompt lengths. It cannot establish performance on diverse inputs.

| Six fresh passages | Picks X | Columns X | Picks X return |
|---|---:|---:|---:|
| Prefill tok/s | 896 | 912 | 912 |
| Decode tok/s | 21.75 | 23.73 | 22.09 |
| Mean wall s | 32.63 | 30.52 | 32.12 |
| Upload MiB/transition | 507.49 | 507.46 | 507.48 |
| ITL p50/p95/p99 ms | 42.98/65.95/89.51 | 39.26/61.17/82.05 | 42.37/63.98/85.88 |
| GPU J/transition | 14.76 | 13.40 | 14.71 |
| Process storage reads MiB | 641 | 0 | 0 |

Use the return as the warm filesystem comparison. Decode gained
7.4% pooled, winning on each fresh passage. Across the two experiments
all 30 generations matched their corresponding control on token IDs,
prompt and decode logit digests and prompt pick counts. No observed
swap. Peak sampled GPU memory 92,160 / 92,726 MiB, peak RSS 357.43 GiB.
Keep the split launch as the experimental candidate. This is one
bracket per workload and the code panel reuses development material.

### Warm decode trace on C

In dec17ColumnsTraceCode use the columns library and same corpus
environment with TC_TURNOVER=0, REPEAT=3 and TC_OUTPUTS=128.
Run extended with OUT ending in plain, then PROFILE_WARM=1
profile-extended with OUT ending in trial. Replay with
`python3 -B tools/analyze_small_campaign.py --warm-continuation trial/long8192.sqlite plain/long8192`.
The second generation matched on token IDs, both logit digests and
route counts. The profiler changed prefetch timing. Each GPU uploaded
17,915,904 additional bytes over 127 transitions, so exclude this
capture from equal-traffic speed comparisons.

The 6.046 s traced interval averaged 47.61 ms per transition.
Partition across both devices, counting overlapping work once.

| GPU timeline | ms/transition |
|---|---:|
| Kernel only | 18.19 |
| Copy only | 13.29 |
| Both | 0.02 |
| Neither | 16.11 |

Both GPUs were active simultaneously for 4.11 ms/transition,
including 1.84 ms of concurrent pinned uploads. No pinned expert
upload overlapped compute. The decode post callback accounts for
9.43 ms of the idle bucket. Outside profiling the second decode
took 44.87 ms/transition. This short trace sees 605 MiB of pinned
uploads per transition, substantially more than the full C run.
To reach 25 ms, investigate staging misses while resident experts
execute and account for host gaps in the same callback. Keep
combination order fixed. Launch geometry alone cannot close this gap.

### Scalar stripe refill scheduling screen

Reused the warm C trace recipe above on the same reservation settings.
Three processes, each with a startup generation and two warm repetitions
of 128 outputs. Compare only the unprofiled warm rates. Separately
capture the second decode under Nsight for each arm. All three captures
moved exactly 80,546,918,400 pinned expert bytes over 127 transitions.

| Strategy | Launch immediately | One wave | Launch after first DMA submission |
|---|---:|---:|---:|
| Raw directory | dec17ColumnsTraceCode | dec17OneWaveQA | dec17DelayQA |
| CUDA SHA-256 prefix | 1c3d5fc14c5a | 24aaedb55a45 | f0e4b3ae9699 |
| Warm decode tok/s | 22.33 | 22.06 | 22.72 |
| Exact expert projection launches | 29,946 | 24,300 | 30,118 |
| Expert DMA overlapping kernels ms/step | 0 | 0 | 1.22 |
| Post callback GPU idle ms/step | 9.43 | 9.81 | 9.65 |

The one-wave variant delays hits on a mixed stripe until join. Fully
resident stripes start immediately. This cuts launch count by 19%
but costs throughput. The second probe issues the hits from the
staging owner just after enqueueing its first chunk. Both preserve
the original ordered scatter. Both stay in scratch. The 1.8% gain
from delayed launch has no independent reversal and adds coupling
between a copy team and the projector. The build scripts and modified
sources are in dec17OneWaveBuild and dec17DelayBuild.

The delayed variant's cross-build check initially rejected the
changed staging binary. Verified each recorded decode_stage.sha256
against its own stage.so (f8145faad052 vs 92aecb557291), then
required all other configuration fields to agree. All nine unprofiled
requests agreed on tokens, both logit digests, prompt picks and remote
counts. Each capture matched its own untraced repeat numerically.
Compute Sanitizer covered the synthetic projection fixture only.
dec17MixedRetry additionally checked a retained slot on each GPU
across a failed refill and retry on the baseline and one-wave builds,
including memcheck. Neither scheduling probe changes the default.

The warm continuation analyzer now divides post callbacks into
time before the first expert copy, first copy start through last
copy end, time after that, and visits without copies. Intersect
these intervals with the union of both GPUs' activity to measure
idle time. In dec17PostReplay all previous metrics reproduced
exactly. Each trace has 2,417 visits with copies out of 6,096.

| Neither GPU active, ms/step | Immediate | One wave | Delayed |
|---|---:|---:|---:|
| Before first upload | 3.345 | 3.636 | 3.675 |
| Between first start and last end | 1.677 | 1.729 | 1.583 |
| After final upload | 1.778 | 1.814 | 1.759 |
| Visits without uploads | 2.628 | 2.628 | 2.634 |

The extra overlap coincided with more idle time before DMA.
Even eliminating every idle gap inside the upload window would
save under 1.7 ms/step on the baseline. Prioritize fewer compulsory
transfers and measure time to first upload separately from bandwidth.

### Ranking horizon on the 8K repository corpus

Hypothesis. A shorter retention history with the same 32-pick cutoff
makes it harder for stale prompt experts to displace likely decode
hits. No change to the full prompt, attention context or decode
frequency initialization. Use the dec17ColumnsCode columns build
and recipe with TC_OUTPUTS=128. dec17RankShort/run.sh sets
SCAN_RANK_TAIL in the order below. Two warm repetitions per row.

| Suffix tokens | Prefill tok/s | Decode tok/s | MiB uploaded/step | p99 ms |
|---:|---:|---:|---:|---:|
| 2,048 | 955 | 24.20 | 438.91 | 71.78 |
| 1,024 | 1,022 | 22.61 | 561.53 | 82.93 |
| 512 | 976 | 21.58 | 658.32 | 89.84 |
| 5,416 | 916 | 20.81 | 604.00 | 156.06 |

The 5,416 control ran slower than the previous 22.33 tok/s. Treat
this as a screen only. Repeat using the dec17ColumnsFreshCode
recipe at 512 outputs and the columns build throughout. Raw
dec17RankFreshCode/{before,after,back}, with the first C passage
reported separately from the six fresh transitions.

| Metric | 5,416 | 2,048 | 5,416 return |
|---|---:|---:|---:|
| First decode tok/s | 24.02 | 25.48 | 24.24 |
| Fresh prefill tok/s | 911 | 892 | 910 |
| Fresh decode tok/s | 23.70 | 24.41 | 23.55 |
| Mean wall s | 30.56 | 30.12 | 30.69 |
| Upload MiB/transition | 507.50 | 456.31 | 507.46 |
| ITL p50/p95/p99 ms | 39.24/61.63/83.69 | 38.81/58.04/71.52 | 39.48/61.62/84.60 |
| GPU J/transition | 13.33 | 13.17 | 13.46 |

All six fresh passages improved decode versus both controls.
The pooled 3.0–3.6% decode improvement cost 2.1% prefill, saving
0.44–0.57 s per request. Peak sampled GPU 92,162 / 92,728 MiB and
RSS 357.43 GiB. Zero warm process storage reads and no observed
swap. Across both tests, 33/33 generations matched the corresponding
control on IDs, prompt and decode logit digests, prompt picks and
remote pick totals. These are development inputs. Keep the 2,048
setting experimental. Changing the horizon at a fixed absolute
cutoff changes both recency and selectivity. Isolate those effects
before choosing a policy across prompt lengths.

### Separate horizon from minimum selection density

dec17RankFactor uses the same repeated C recipe, 128 outputs and
three generations per row, in table order. Match SCAN_KEEP_ROWS
divided by SCAN_RANK_TAIL to within rounding. This ratio measures
expert selections per prompt token required for protection.

| History | Cutoff | Density | Warm prefill tok/s | Decode tok/s | MiB/step | p99 ms |
|---:|---:|---:|---:|---:|---:|---:|
| 5,416 | 32 | 0.59% | 1,014 | 22.26 | 604 | 129.51 |
| 2,048 | 32 | 1.56% | 965 | 24.39 | 439 | 67.13 |
| 2,048 | 12 | 0.59% | 999 | 22.89 | 560 | 118.58 |
| 5,416 | 85 | 1.57% | 1,014 | 24.70 | 423 | 70.41 |
| 5,416 | 32 | 0.59% | 1,009 | 22.28 | 604 | 131.29 |

For this passage, tightening the cutoff reduced transfer volume on
both histories. Shortening history alone at comparable density had
a smaller, inconsistent effect. Keeping 5,416 rows and raising the
cutoff reduced traffic 30% and increased throughput 10.9% versus
the return control. No warm storage reads or sampled swap. All 15
generations passed the same identity checks. Test this configuration
on workload transitions and the long prefill rotation before making
any policy decision. A single repeated prompt cannot select a default.

dec17DensityFresh repeats the fresh repository panel with history
fixed at 5,416 and only SCAN_KEEP_ROWS changed. Use the same
512-output protocol as dec17RankFreshCode.

| Six fresh passages | 32 | 85 | 32 return |
|---|---:|---:|---:|
| Prefill tok/s | 908 | 911 | 912 |
| Decode tok/s | 23.76 | 24.35 | 23.68 |
| Mean wall s | 30.53 | 29.98 | 30.56 |
| Upload MiB/transition | 507.47 | 460.67 | 507.48 |
| ITL p50/p95/p99 ms | 39.23/61.65/82.76 | 38.84/58.69/72.14 | 39.37/61.73/84.28 |
| GPU J/transition | 13.26 | 13.20 | 13.39 |

Every fresh passage decoded faster against both controls. Across
workloads the 10.9% gain narrowed to 2.5–2.8%. Traffic fell by 9.2%.
No fresh process storage reads or sampled swap. Peak sampled GPU
92,162 / 92,728 MiB and RSS 357.43 GiB. All 21 generations matched
on IDs, both logit digests, prompt picks and remote counts.
The long-prompt gate remains open. Do not select one global cutoff
from the repository corpus.

### Higher retention cutoff on the long rotation

dec17DensityLong repeats the dec17ColumnsQA columns recipe with
TC_OUTPUTS=512 and seven 21,800-token inputs. Change only
SCAN_KEEP_ROWS, holding SCAN_RANK_TAIL=5416. Startup C followed
by six fresh requests. Validate the first control against
dec17ColumnsQA/tail, then both other arms against the first.

| Six fresh requests | 32 | 85 | 32 return |
|---|---:|---:|---:|
| Prefill tok/s | 2,103 | 2,068 | 2,081 |
| Decode tok/s | 28.61 | 27.66 | 28.24 |
| Mean wall s | 28.23 | 29.01 | 28.57 |
| Upload MiB/transition | 147.18 | 175.02 | 147.17 |
| ITL p50/p95/p99 ms | 33.80/43.24/50.82 | 34.58/46.89/56.03 | 34.27/43.63/52.12 |
| GPU J/transition | 12.57 | 12.89 | 12.71 |

Reject a global increase. The higher cutoff increased decode
uploads by 18.9% and slowed every fresh decode against both controls.
All 21 generations matched tokens, both logit digests, prefill
pick counts and remote decode totals. No fresh process storage reads
or sampled swap. Peak sampled GPU 93,356 / 94,880 MiB and RSS
363.15 GiB. This checks prompt plus decode and does not qualify
the separate prefill-only rotation.

### Where striped solo decode traffic comes from

The qualification driver can now use INKLEBERRY_SMALL_TRACE_CONTINUATION=1
with SOLO_STRIPE=1. The capture records post-prompt slot order, prompt
demand, ordered selections, per-device fill identities and upload-call
intervals. Pair and solo capture share the same per-stripe instrumentation.
Measured timings always come from separate uninstrumented runs.

Repeat the **before** arms with OUT ending in capture in dec17StripeCaptureCode
and dec17StripeCaptureLong. The controls are dec17DensityFresh and
dec17DensityLong respectively. For example, with RAW pointing at the
campaign root, run from the source checkout:

```sh
d="$RAW/dec17StripeCaptureCode/capture/long8192"
python3 -B tools/analyze_small_pair_uploads.py --causes --solo \
  "$RAW/dec17DensityFresh/before/long8192" "$d"
python3 -B tools/replay_small_continuation.py --residency-floor "$d"
```

All 14 captured generations matched the untraced controls on tokens,
logit digests, prompt picks and remote counts. Checked all 48 layers
per step, prompt demand by device, misses, hits, total expert bytes
and MXFP8 bytes per device. dec17StripeRecheck also confirms timing
summaries reject both captures. dec17StripeAnalyzeCode and
dec17StripeAnalyzeLong contain causes.jsonl and floor.jsonl.

| MiB per transition, six fresh requests × 511 | Repository 8K | Rotation 21.8K |
|---|---:|---:|
| Absent at start, first use | 197.31 | 102.32 |
| Resident at start, evicted before first use | 98.01 | 12.99 |
| Reload after earlier use | 212.17 | 31.84 |
| Measured total | 507.49 | 147.15 |
| Sum of larger stripe at each barrier | 434.91 | 134.71 |
| Offline stripe floor at starting payload | 281.09 | 117.92 |

Upload categories use each capture's own counters. The last two
rows are separate analyses. The larger stripe assumes balanced
links, perfect concurrent launches and the measured per-layer
barriers. The floor grants future knowledge and byte-granular
eviction but fixes capacity at each observed starting payload.
Live allocations can grow. The configured 74/80 GiB limits do not
establish actual residency. Fresh repository requests started near
68/69 GiB. Granting the full configured limits from the outset
predicted 430 MiB/transition against 507 measured on code and 116
against 147 on the rotation. Do not rank policies on that simulation.

Code reloads grew from 31 MiB/step in the first 128 steps to 384 in
the last 127. The long rotation went from 2 to 63. These workloads
also differ in content. The data alone cannot attribute the gap
to prompt length. Test additional capacity without shrinking the
reserve, changing KV precision or reducing the supported context.

### Compact local K/V on the scalar columns build

dec17CompactSoloBuild/build.sh adds only -DIFN_SMALL_LOCAL_KV to
dec17ColumnsBuild. CUDA SHA-256 prefix abe4af2db8b8. Same original
checkpoint, global K/V, FP32 local window and reserve. The compact
copy keeps 1,024 previous rows when the next tile would overflow.
At 22,312 positions the nominal local K/V saving on each GPU is
20 × 2 × (22,312 − 2,560) × 1,024 × 4 bytes, or 3,086.25 MiB.
At 8,704 positions it is 960 MiB. Cache growth can use that space.

dec17CompactSoloLong and dec17CompactSoloCode use the two preceding
rotation recipes with SCAN_KEEP_ROWS=32 and SCAN_RANK_TAIL=5416.
The before controls come from dec17DensityLong and dec17DensityFresh,
respectively. Each compact process was followed immediately by a
new full-history return. Compare binary hashes independently of JSON.
The first request is excluded from all rows.

| 21,800 prompt, 512 outputs | Full | Compact | Full return |
|---|---:|---:|---:|
| Prefill tok/s | 2,103 | 2,046 | 2,095 |
| Decode tok/s | 28.61 | 29.15 | 28.50 |
| Mean wall s | 28.23 | 28.18 | 28.33 |
| Upload MiB/transition | 147.18 | 126.04 | 147.16 |
| ITL p50/p95/p99 ms | 33.80/43.24/50.82 | 33.23/41.70/48.66 | 33.88/43.83/51.50 |
| GPU J/transition | 12.57 | 12.49 | 12.67 |

| Repository 8,192 prompt, 512 outputs | Full | Compact | Full return |
|---|---:|---:|---:|
| Prefill tok/s | 908 | 931 | 913 |
| Decode tok/s | 23.76 | 23.97 | 23.66 |
| Mean wall s | 30.53 | 30.11 | 30.57 |
| Upload MiB/transition | 507.47 | 491.46 | 507.46 |
| ITL p50/p95/p99 ms | 39.23/61.65/82.76 | 38.86/60.53/81.15 | 39.33/61.11/83.39 |
| GPU J/transition | 13.26 | 13.15 | 13.38 |

All 28 new generations matched their corresponding controls on
512 token IDs, both logit digests, prompt picks and remote counts.
The direct chunk and compact rewind boundary probes passed. No warm
storage reads or sampled swap. Compact sampled maxima were 93,354 /
94,876 MiB and RSS 363.15 GiB on long prompts, 90,180 / 89,300 MiB
and 357.43 GiB on code. Sampling does not establish allocator peaks.

Keep compact history optional. It improved decode on all twelve
fresh requests, but the long-prompt TTFT penalty consumed most of
the benefit. Neither panel establishes a new default or clears the
40 tok/s target. The separate historical 2,344 tok/s prefill-only
recipe uses a different pin budget and was not repeated here.

### Prompt ranking at actual starting payload

Before allocating any extra VRAM, test whether better starting
placement could reduce demand. Replay the two preceding captures
with the same decode frequency queues, 32-slot victim search and
per-device byte limit fixed at **observed prompt-end payload**.
The candidate assigns experts by descending full prompt selection
count within each stripe, skipping any expert that would not fit.
Only prompt counts inform placement. Future routes measure its cost.
This idealization ignores the work to establish placement, growth,
allocator timing and the effect on the next prefill.

```sh
python3 -B tools/analyze_small_pair_uploads.py --causes --solo --rank-start \
  "$RAW/dec17DensityFresh/before/long8192" \
  "$RAW/dec17StripeCaptureCode/capture/long8192"
python3 -B tools/analyze_small_pair_uploads.py --causes --solo --rank-start \
  "$RAW/dec17DensityLong/before/long21800" \
  "$RAW/dec17StripeCaptureLong/capture/long21800"
```

dec17RankRecheck reproduced the original fill classifications on
14 captures. Average over six fresh inputs per workload, MiB/step.

| Workload | Observed first-use | Ranked first-use | Simulated original | Simulated ranked | Real original |
|---|---:|---:|---:|---:|---:|
| Code | 197.31 | 182.69 | 558.53 | 510.08 | 507.49 |
| Long | 102.32 | 89.39 | 184.30 | 177.43 | 147.15 |

The fixed budget overestimates actual traffic. Compare simulated
columns only to each other. First-use demand fell on all twelve
inputs. Total modeled demand fell on eleven. An independent
sensitivity screen (dec17FreqAge/replay.py) halved the 65,536-touch
aging period, reducing code traffic to 550.6 but raising long traffic
to 188.8. Halving decode increments alone moved the same numbers
to 572.9 and 178.5. Keep the existing frequency policy.

### Prompt eviction bands against scalar decode

Can the placement gain from the fixed-budget replay survive the actual
allocator? In dec17BandsCode and dec17BandsLong, replace the binary
scan retention queue with eight FIFO priority buckets, keyed by
min(7, suffix picks divided by 32, rounded down). Refresh membership
at layer boundaries, evict lowest first and preserve active layer
protection. No pinned expert backing. Keep the 5,416-row suffix,
full prompt arithmetic, scalar frequency initialization and columns
binary 1c3d5fc14c5a. The scratch driver 262710af9612 is generated by
each run.sh. Reuse the respective dec17DensityFresh and dec17DensityLong
32-pick controls, then repeat those controls after the trial.

| Six fresh inputs per arm | Original | Bands | Return |
|---|---:|---:|---:|
| Code prefill tok/s | 908 | 922 | 914 |
| Code decode tok/s | 23.76 | 24.41 | 23.62 |
| Code upload MiB/decode step | 507.47 | 455.65 | 507.47 |
| Code ITL p50/p95/p99 ms | 39.23/61.65/82.76 | 38.67/58.47/71.30 | 39.39/61.50/85.88 |
| Code mean wall s | 30.53 | 29.82 | 30.60 |
| Long prefill tok/s | 2,103 | 1,945 | 2,098 |
| Long decode tok/s | 28.61 | 28.20 | 28.57 |
| Long upload MiB/decode step | 147.18 | 142.11 | 147.16 |
| Long ITL p50/p95/p99 ms | 33.80/43.24/50.82 | 34.29/44.05/51.71 | 33.88/43.05/51.29 |
| Long mean wall s | 28.23 | 29.33 | 28.28 |

Each arm also ran one startup request. All 28 new generations
matched their controls on all 512 tokens, both logit digests, prompt
picks and remote counts. No fresh process storage reads or sampled
swap. Peak sampled GPU 93,352/94,882 MiB and RSS 363.15 GiB.

Reject the policy as a general replacement. Code uploads fell 10.2%
and all six fresh decodes improved. Long uploads fell 3.4% but both
phases slowed. Prompt evictions without slot reuse went from 8,142
to 4,657 on Code and 5,054 to 9,603 on Long. Summed host eviction
time on Long rose from 2.54 to 5.39 seconds across the six inputs.
This overlaps other work. Test the allocation guard independently.

### Separate prompt reuse guard during a complete request

The Small qualification path already combines a wide four-component
NVFP4 prompt pass with scalar decode and a separate launch geometry.
The two phases share the checkpoint, convolution history, FP32 KV and
resident experts. Even a prompt-only policy can change later decode
latency through its choice of surviving experts. Compare both phases
on one request, including the first prediction at the handoff.

In b6a7472, allow the prefill-only SCAN_RECYCLE=1 experiment during
striped solo continuation. Only identical-size retired slots can
bypass the extra 2 MiB growth margin during prompt scan. The reserve,
payload budget, new allocations and decode guard are unchanged. Keep
the original binary retention queues and 32-pick cutoff for all arms.
Reuse the same initial controls as the bands experiment. In each
dec17RecycleSolo directory run bash run.sh on the reserved pair.
Recheck both controls using the checkout's comparator.

```sh
for item in Code:8192 Long:21800; do
  d="$RAW/dec17RecycleSolo${item%:*}"
  f="long${item#*:}/generation.json"
  for arm in before back; do
    python3 -B tools/benchmark_small_campaign.py compare-solo-window \
      --recycle "$d/$arm/$f" "$d/after/$f"
  done
done
```

| Six fresh inputs per arm | Original | Prompt reuse | Return |
|---|---:|---:|---:|
| Code prefill tok/s | 908 | 924 | 910 |
| Code decode tok/s | 23.76 | 23.68 | 23.74 |
| Code evictions without reuse in prefill | 8,142 | 4,286 | 8,142 |
| Code ITL p50/p95/p99 ms | 39.23/61.65/82.76 | 39.27/61.64/83.62 | 39.14/61.27/83.43 |
| Code mean wall s | 30.53 | 30.44 | 30.52 |
| Long prefill tok/s | 2,103 | 2,102 | 2,089 |
| Long decode tok/s | 28.61 | 28.57 | 28.41 |
| Long evictions without reuse in prefill | 5,054 | 5,059 | 5,055 |
| Long ITL p50/p95/p99 ms | 33.80/43.24/50.82 | 33.87/43.11/50.44 | 34.05/43.07/51.55 |
| Long mean wall s | 28.23 | 28.26 | 28.42 |

All 28 new generations including startup matched all 512 token IDs,
prompt and decode logit digests, prompt picks and remote counts.
Each fresh panel measured 3,066 useful decode transitions. No fresh
process storage reads or sampled swap. Peak sampled GPU 93,352/94,880
MiB and RSS 363.15 GiB. Local checks passed 236 Small tests, 86
refill, 24 RAM and 11 audit checks plus lint.

Keep the switch opt-in. The code panel saved 0.14–0.16 s to first
token but less than 0.1 s overall. Long was inside control variation.
Decode uploads stayed within 0.03 MiB/transition of both controls
on both workloads, near 507.47 on Code and 147.17 on Long. The
handoff is numerically stable in these cases. No case for promoting
a new decode policy on the strength of the prefill result.

### What precedes a striped decode upload?

In dec17PrepDiagCode run.sh, start from b6a7472, the dec17DensityFresh
32-pick configuration and columns library. Patch only the scratch
driver (f4cbffbdfaf1). Record monotonic timestamps in DeviceExperts.access
on each decode miss. Use bash replay.sh on prep.json (77f6fda2fef9).
Its count matches all 91,602 misses across seven requests including
startup, 3,577 transitions. All tokens, both logit digests, prompt picks
and remote counts matched the untraced control. Fresh rate 23.69 tok/s
versus 23.76 uninstrumented. Use the trace for attribution only.

| Host interval | Union ms/step | Exclusive ms/step |
|---|---:|---:|
| Lookup through route publication | 14.166 | 14.166 |
| Preparation through copy start | 2.640 | 2.272 |
| ↳ Load the two bank views | 0.603 | 0.451 |
| ↳ Collect addresses, sizes and validate MX scales | 0.536 | 0.430 |
| ↳ Sum sizes and query free memory | 1.041 | 0.713 |
| ↳ Eviction loop | 0.613 | 0.409 |
| Staged upload including any allocation and drain | 11.541 | 11.109 |
| After drain through publication | 0.430 | 0.340 |

Union merges both device owners' intervals for that row. Exclusive
subtracts the union of all other portions of the recorded miss calls
from the full miss union. For the memory query add ('info',2,3) to
the interval list in replay.sh. Subrows omit bookkeeping and overlap
across owners. These CPU intervals can coincide with GPU execution.
They exclude the router, queue submission and leading cache hits.

Among the 73,275 NVFP4 and 13,080 MXFP8 recycled misses, median
upload calls were 414 and 727 µs. Median address and scale work was
1.4 and 126.6 µs respectively. Even removing every exclusive
preparation interval with unchanged overlap elsewhere would save
only 2.27 ms against a roughly 42 ms code step. Keep source validation
and live capacity checks. Investigate how many uploads can be avoided
by retiring prompt allocations earlier.

### Retire GPU 0 prompt frames at the last handoff

The layer owner traverses windows in order. Layer 24 phase zero
copies the last GPU 0 frame to GPU 1. Test releasing GPU 0's base
and scratch after synchronizing that last copy, before either stripe
processes the remaining experts. The existing path releases both
devices' frames at the end of prefill. This tests *when* occupancy
becomes available. It adds no decode capacity. Preserve the 8 GiB
allocation reserve, 74/80 GiB expert caps, striped ranking, CUDA
columns and fixed model binaries.

Raw dec17EarlyFrameCode stopped at an overly literal shared library
path check before inference. Use dec17EarlyFrameCode2/run.sh to patch
the scratch copy of inkling2_small_resident.cuh, compile using
dec17WideSoloBuild/frame.sh and check the absolute library path.
The candidate frame library da6758f517bf ran with host fc322a34e7aa.
dec17EarlyFrameLong reused that binary. Both scripts compare against
the respective 32-pick density controls and repeat with the original
frame library. Using 22,016 scratch rows and actual input lengths,
3,045 and 4,241 MiB respectively retire early on GPU 0.

| Six fresh inputs per arm | Original | Retire early | Return |
|---|---:|---:|---:|
| Code prefill tok/s | 908 | 910 | 910 |
| Code decode tok/s | 23.76 | 23.78 | 23.78 |
| Code upload MiB/transition | 507.47 | 503.65 | 507.47 |
| Code mean wall s | 30.529 | 30.490 | 30.488 |
| Code p95/p99 ms | 61.65/82.76 | 61.42/80.11 | 60.79/82.72 |
| Long prefill tok/s | 2,103 | 2,098 | 2,097 |
| Long decode tok/s | 28.61 | 28.65 | 28.70 |
| Long upload MiB/transition | 147.18 | 144.43 | 147.18 |
| Long mean wall s | 28.226 | 28.223 | 28.202 |
| Long p95/p99 ms | 43.24/50.82 | 42.66/49.49 | 42.82/50.86 |

The 48-layer frame test agreed bytewise across 130 and 128+2 rows,
host and borrowed outputs. All 28 new requests matched 512 tokens,
both logit digests, prompt picks and remote counts. Zero process
storage reads or sampled swap on fresh requests. Peak sampled GPU
93,360/94,880 MiB, peak RSS 363.15 GiB. Sampling can miss transient
peaks. Reject the extra lifetime transition. The release saved 0.75%
and 1.87% of upload traffic respectively. Neither request panel
finished faster than the return control.

## 17 December · Staged verification with the 2,048-position MTP build

Can the same two independent refill teams used in solo decode also
accelerate the existing two-position speculative target? This test
uses **one history**. An accepted draft can commit two positions.
A correction discards a row. Do not compare these numbers directly to
the 8K or 21.8K solo columns runs. These are the earlier tcRewindBuild1
binaries, different prompts, memory placement and output length.

### Reproduction

Use 0744150 on the reserved pair. Start with dec17MtpFresh/run.sh
under the campaign root. Host 7f003558215c, CUDA f9350f090921, draft
1e137e320e8c. Keep the 8 GiB reserve and 74/80 GiB expert caps.
Use its verified checkpoint and corpus links and GPU UUIDs.
Set OUT to a fresh directory. Build the staging helper as in
[scalar integration](#scalar-integration) and run:

```sh
export MAYA_TC=native-nvfp4x4-f32-v1 NO_PEER_ACCESS=1 EXPERT_PINNED_MIB=0
export TC_OUTPUTS=128 DECODE_LOCAL_LRU=1 LENGTH=1920 SUITE=corpus
export TC_TURNOVER=0 TC_VERIFY=1 MTP_GROUPED=1 MTP_STRIPED=1
unset SCAN_KEEP_ROWS PREFETCH_YIELD PROMPT_PREFETCH PROMPT_PIN_AFTER_MIB
export INKLEBERRY_SMALL_DECODE_STAGE=$PWD/stage.so
export INKLEBERRY_SMALL_STAGE_CPUS=4,12,28,36,44,52,60,5,13,29,37,45,53,61
bash tools/benchmark_small_campaign.sh extended
python3 -B tools/benchmark_small_campaign.py compare-mtp \
    "$OUT/greedy/generation.json" "$OUT/mtp_striped/verification.json" \
    --separate "$OUT/mtp_token/verification.json"
```

Unset both staging variables for the direct control. With staging
enabled, only the striped verifier takes the two teams (12 MiB of
pinned rings total, 1 MiB chunks). The other three processes keep
their independent settings. Each uploader drains before publishing a
slot. The report records the helper hash, CPU IDs, ring budget and both
devices' staged bytes separately from the greedy numerical settings.

Raw arms, in order:

1. dec17MtpFresh/verify ran greedy, separate, grouped and striped with
   no pinned experts. Greedy also matched all tcRewindCorpus1 greedy
   tokens, logit digests and prompt picks despite different pinning.
2. dec17MtpStage/after used the scratch staging prototype 016c9c84aa61.
   dec17MtpStage/back restored the direct path. SSH disconnected during
   the return arm. The same remote process completed and passed.
3. dec17MtpStagedQA/after ran the integrated switch (driver 6220fc6d379f,
   verifier 0c80c9c72993 and helper f8145faad052). Both later directories
   symlink the first three controls from dec17MtpFresh. Each runs the
   actual fourth process. Use run.sh in each for the exact receipts.

### Measurements

Alternate repository C and documentation seven times each. Drop the
first encounter of each from rates. Median of six for each prompt.
Each decode has 127 useful transitions. End-to-end counts all 128
outputs including prefill. Block p95 pools draft, target and commit
times and can cover two outputs. It is not client inter-token latency.

| Mode | C decode tok/s | Docs decode tok/s | C / Docs end-to-end tok/s | C / Docs block p95 ms |
|---|---:|---:|---:|---:|
| Greedy, layer owner | 13.36 | 14.18 | 6.74 / 6.83 | — |
| Separate MTP | 10.53 | 9.51 | 5.84 / 5.50 | 251 / 243 |
| Grouped MTP, layer owner | 11.09 | 10.07 | 6.00 / 5.67 | 314 / 235 |
| Grouped MTP, striped | 11.40 | 10.24 | 7.11 / 6.60 | 218 / 261 |
| Striped, staged prototype | 15.03 | 12.94 | 8.40 / 7.65 | 143 / 152 |
| Striped, direct return | 11.16 | 9.93 | 7.05 / 6.50 | 217 / 239 |
| Striped, staged integrated | 14.65 | 12.79 | 8.28 / 7.56 | 172 / 167 |

The prototype improved median striped decode by 31.9% and 26.4%
versus the initial direct runs. Integrated medians gained 28.5%
and 25.0%. The same two prompts produced 45/82 and 21/105 accepted
proposals. Across 14 requests per arm all 1,792 committed token IDs,
prefill and committed logit digests and prompt pick counts matched
greedy. Proposal IDs, corrections, acceptance and rejection matched
separate verification including 847 discarded positions. Both staged
arms transferred 927,858,696,192 and 899,545,595,904 bytes on GPU 0
and 1. Warm uploads averaged 988.65 and 996.52 MiB per transition
for C and docs, versus 988.79 and 996.52 direct. Staging accelerated
the transfer path without materially changing upload volume.

Peak sampled GPU 90,146/90,862 MiB across all processes. Integrated
89,648/89,694 MiB, RSS 326.22 GiB, zero process swaps. Preserve the
outliers. Direct grouped C dipped to 7.17 and direct striped docs to
7.00 tok/s despite stable bytes. Integrated ranges were 10.31–15.05
and 9.32–12.92, with both lows in the final two requests. That process
recorded 10,233 major faults and 788,344 filesystem input units. GPU
utilization fell late. Available RAM subsequently dropped below the
guard while independent jobs were running. No causal attribution from
whole-process counters. No claim of isolated tail qualification.

### Time budget at fixed proposal outcomes

For each request, divide elapsed decode time minus the sum of target
intervals by verification steps to get non-target cost. Subtract this
from 1,000 × committed transitions per step / desired tok/s. That is
the available **mean** target time including both accepted and rejected
rows. Use the actual greedy time for break-even. Medians in milliseconds.

| Integrated | Commits/step | Non-target | Target | Target to tie greedy | Target at 50 tok/s |
|---|---:|---:|---:|---:|---:|
| C | 1.549 | 13.13 | 92.58 | 102.79 | 17.84 |
| Docs | 1.198 | 12.64 | 81.04 | 71.83 | 11.32 |

Keep bounded staging opt-in for qualification. The comparison against
greedy changes placement and staging as well as speculation. It cannot
establish an MTP gain over equally staged scalar stripes. Use that
matched control next. The existing 50 tok/s objective requires much
lower target costs and motivates reducing speculative expert traffic.
No change to the default engine, Mini, provider, or numerical contract.

## 17 December · Phase-specific profiles and matched decode controls

Keep one checkpoint and one sequence. Select a qualified pair of
profiles at request admission. The [existing handoff](../inkling2-small-results.md#four-component-native-prefill-into-mtp1-16-december-2026)
already runs four-component NVFP4 on prompt rows and uses the
existing decode math for scalar continuation and MTP verification.
Tune prompt chunking, expert grouping and scan admission separately
from decode placement, staging and proposal width. Preserve KV layout,
positions, ordered convolution history and MTP taps across the boundary.
A change in arithmetic needs its own qualification, including the first
prediction, teacher-forced continuation, rejected proposals and rollback.
Keep the pair fixed when other requests arrive. No new public selector.

Commit 8d7316a adds `MTP_MATCHED=1` to the staged extended campaign.
It brackets the striped verifier with scalar stripes using the same two
staging teams, four-pick retention and LRU. A one-row MTP tail still
uses the local verifier. The comparison checks prompt and decode
digests, committed tokens, selection counts and transfer accounting.
`matched.json` reports both phases and aligns scalar intervals with
accepted, rejected and tail steps. Use both scalar controls to detect
drift. Only report a speedup after both controls pass.

First attempt in `dec17MatchedCorpus/run.sh` used the preceding staged
recipe plus `MTP_MATCHED=1` and `dec17MatchedBuild/nv.so` (SHA-256
`b968d1ae2d434a36126792cbb6bb1c1a65b87283f7ba25895dbf7374d5796846`).
The phase labels and aligned scalar timing fields were added to the
offline comparator during the run. All 14 layer-owner greedy records
matched `tcRewindCorpus1` on both digests, tokens and selection counts.
The separate-row MTP control passed comparison. Warm C/docs medians
were 10.29/11.10 greedy and 10.25/9.27 separate-row MTP tok/s on a
shared host. See `verify/mtp_token.json`, `trial.log` and `activity.csv`.
Available memory fell below the 432 GiB launch guard before grouped
verification. Neither staged scalar arm ran. Exclude these controls
from placement and speculation speedup claims.

## 17 December · B=8 layer ownership replay

Would moving layers off GPU 1 fix the reload bottleneck? Replay
dec17WideDemand with 762b685. Use the same three routes files as the
[reload breakdown](#which-transfers-can-a-replacement-policy-prevent)
and interleaved.json SHA-256 prefix 0e4aa8310e25.

```sh
d="$RAW/dec17WideDemand"
python3 -B tools/replay_small_stages.py "$d/protected/pair8192/interleaved.json" "$d" \
    --cuts 23 24 25 26 27
```

Check physical device counters first. Join the two layer halves
by pair and token ordinal, then replay each device's own order.
Keep the original prompt-end resident sets, mean prompt seeding,
32-slot search and final expert payload capacity per device.
Charge misses after moving a layer. No free slot migration. At cut
24 all six modeled upload totals and fresh-slot counts match the
existing mean-demand replay exactly.

| Layers on GPU 0 / 1 | GPU 0 MiB | GPU 1 MiB | Total MiB |
|---|---:|---:|---:|
| 23 / 25 | 471.62 | 795.67 | 1,267.29 |
| 24 / 24 | 531.02 | 724.62 | 1,255.64 |
| 25 / 23 | 582.06 | 673.73 | 1,255.78 |
| 26 / 22 | 645.16 | 610.09 | 1,255.25 |
| 27 / 21 | 711.03 | 547.94 | 1,258.97 |

MiB uploaded per committed transition across two warm groups
(2,032 transitions). At 26/22 the larger device total fell 11%,
while overall uploads fell only 0.03%. This isolates demand. Real
placement would also change available payload, KV and dense weight
allocations, prompt admission and scheduling.

For the recorded 24/24 schedule, subtract time retaining the first
owner while waiting for handoff. First-stage work plus head versus
second-stage work consumed 35.28 / 38.07 and 28.75 / 31.40 seconds.
At fixed total service cost, perfect balance raises the ideal pipeline
ceiling by 2 × max(A,B) / (A+B) − 1, or 3.8% and 4.4% respectively.
These are host ownership intervals in the instrumented sum-seeded
capture. No GPU throughput, tail or memory improvement was measured
for alternate cuts. Retain 24/24. Reducing total service cost has
more potential than redistributing the existing transfers.

## 17 December · Matched scalar versus MTP1 on rtx-85b4

Resume dec17MatchedCorpus with dec17MatchedResume/run.sh at 1aa2e18.
The script verifies the staging library and both driver files against
the partial run and links only the completed greedy and separate-row
controls. It runs grouped verification followed by scalar, MTP1,
scalar in fresh processes. No change to CUDA or the model. The same
native NVFP4x4 prompt feeds both paths. Both use striped dual-device
uploads, 12 MiB of staged buffers and the same CPU assignments. The
docs tail still has one single-row local step per request.

Reproduce the timing analysis with the updated comparator.

```sh
v="$RAW/dec17MatchedResume/verify"
python3 -B tools/benchmark_small_campaign.py compare-mtp \
    "$v/greedy/generation.json" "$v/mtp_striped/verification.json" \
    --separate "$v/mtp_token/verification.json" \
    --matched "$v"/{scalar_before,scalar_after}/generation.json
```

All six arms passed on 14 requests each, alternating the same C and
documentation inputs. All 42 staged generations matched the independent
reference on 128 tokens, both logit digests and prompt pick counts.
The paired verifier retained the separate-row proposal dispositions.
Exclude the first request per input per arm. Each rate counts 127
committed transitions. No prefix reuse. These are medians, with
uploads averaged per transition. The final column includes TTFT.

| Input | Arm | Decode tok/s | Upload MiB | TTFT s | Output/s incl. prefill |
|---|---|---:|---:|---:|---:|
| C | Scalar before | 16.22 | 827.19 | 9.18 | 7.52 |
| C | MTP1 | 14.25 | 988.65 | 7.53 | 7.79 |
| C | Scalar after | 17.75 | 827.19 | 7.41 | 8.79 |
| Docs | Scalar before | 16.89 | 764.76 | 10.52 | 7.07 |
| Docs | MTP1 | 12.42 | 996.52 | 7.64 | 7.17 |
| Docs | Scalar after | 18.51 | 764.76 | 8.22 | 8.52 |

MTP1 lost every warm decode comparison against both controls.
On C, 45 of 82 proposals were accepted. On docs, 21 of 105 were
accepted. Match each verification interval to the exact scalar
positions committed by that step. Sum times by disposition within a
request before taking medians. Negative deltas mean faster verification.

| Input | Scalar reference | Accepted Δ ms | Rejected Δ ms | Tail Δ ms | Target budget ms/step | Actual target ms/step |
|---|---|---:|---:|---:|---:|---:|
| C | Before | −553 | +1,620 | 0 | 82.46 | 95.59 |
| C | After | −181 | +1,837 | 0 | 74.38 | 95.59 |
| Docs | Before | −416 | +2,964 | +103 | 58.34 | 83.89 |
| Docs | After | −164 | +3,397 | +110 | 52.36 | 83.89 |

Target budget is the mean time per verification step available to tie
that scalar request after measured non-target work. dec17MatchedBudget
initially rejected negative deltas. dec17MatchedBudget2/run.sh verifies
every previous metric and reconciles each signed breakdown plus the
unattributed remainder to the full decode delta for all 28 comparisons.
Original matched.json SHA-256 prefix 35e4c2df0b81, extended 87da06a8dbbb.

Scalar p95/p99 gaps in ms were 112/160 then 98/148 (C) and 105/161
then 100/162 (docs). MTP block durations were 160/386 and 163/267.
A block can emit two tokens. These durations do not measure client ITL.
Peak RSS was 320.41 GiB scalar and 326.22 GiB MTP. Device samples
peaked at 90,146/90,266 MiB across the session. No process swaps.
Independent host workloads varied (activity.csv). Scalar return rates
were about 10% higher. End-to-end rankings changed with the control.

Keep scalar as the decode baseline. The additional 19.5% and 30.3%
expert traffic is repeatable. Timing by outcome does not prove which
uploads were uniquely due to discarded rows. Trace first-row and
proposal-only misses before changing admission. Do not select MTP
from the older layer-owner comparison.

## 17 December · Which MTP1 uploads does a rejection cause?

Capture at 9fc53df on rtx-85b4. Use dec17MtpRoutes2/run.sh with the
dec17MatchedResume recipe. Reuse its independent oracles, add
`--trace-mtp` to the staged striped verifier and stop after that
arm. Never use these timings. The first dec17MtpRoutes diagnostic
incorrectly let local one-row callbacks accumulate into the previous
two-row record. Replay rejected that capture. The second keeps the
temporal accumulator separate, and the timing comparator rejects
the diagnostic even if its file is renamed.

```sh
python3 -B tools/analyze_small_mtp_uploads.py \
    "$RAW/dec17MatchedResume/verify/mtp_striped" \
    "$RAW/dec17MtpRoutes2/verify/mtp_striped"
```

All 14 inputs matched the untraced target on tokens, both digests,
prompt picks, remote picks and every draft disposition. The trace
reconciles all 48 layers per pair, every two-row upload per GPU
and total traffic including tails. dec17MtpAttribution2/attribution.jsonl
SHA-256 starts c4c57a11cb93. Averages over 762 committed transitions
per input after excluding the first pair of requests.

| MiB per transition | C | Docs |
|---|---:|---:|
| First row only | 489.71 | 493.99 |
| Shared by both rows | 57.83 | 73.28 |
| Accepted proposal only | 246.02 | 97.11 |
| Rejected proposal only | 195.10 | 298.91 |
| Local final row | 0 | 33.23 |
| Total | 988.65 | 996.52 |
| Of rejected-only, later hit by a retained row | 119.98 | 168.73 |

A retained hit counts once per fill, before any reload, within
the remaining paired blocks. The tail has no recorded route IDs.
61.5% and 56.4% of rejected-only bytes served later useful rows.
Blindly evicting those slots on rollback risks extra transfers.
Even knowing the rejection in advance would remove only 134.74
and 211.22 MiB from the sum of the larger per-layer stripe loads
at fixed future hit decisions. This is a byte sensitivity estimate,
not an achievable latency reduction.

One local tail can leave duplicate weights on the layer owner.
The following warm C requests began with 32 and 47 off-stripe
slots on GPUs 0 and 1. Bound those copies by the preceding local
tail's uploads. Exclude both their keys and bytes from the usable
starting capacity. Keep that effective capacity fixed for both
policies. Modeled LRU and prompt-seeded frequency with a 32-slot
victim search respectively required 1,021.10 and 869.97 MiB on C,
979.46 and 833.11 MiB on docs, excluding local tails. The actual
allocator can grow. Test the predicted 15% reduction on hardware.

## 17 December · Prompt-frequency eviction for staged MTP1

Test the fixed-capacity replay prediction with the real allocator
at 703fb55. Reuse the scalar prompt-frequency queues, LRU tie
order, four-pick scan retention and 32-slot victim search. Charge
seed counting to prefill and ranking and cleanup to decode. Each
completed request leaves its slots available to the next prompt.
No use of future picks or speculative acceptance in eviction.

Use dec17MtpFrequency/run.sh on rtx-85b4 with the same staged
dec17MatchedResume environment. The script reuses the three earlier
numerical controls and adds LRU MTP runs immediately outside the
following three-process comparison. To repeat with fresh controls
in an empty OUT, use the staged settings above and run

```sh
MTP_MATCHED=1 MTP_FREQUENCY=1 MTP_GROUPED=1 MTP_STRIPED=1 TC_VERIFY=1 \
    SUITE=corpus LENGTH=1920 TC_OUTPUTS=128 TC_TURNOVER=0 DECODE_LOCAL_LRU=1 \
    bash tools/benchmark_small_campaign.sh extended
```

All 70 new requests matched the reference tokens, prefill and decode
logit hashes and prompt selection counts. All three MTP arms matched
the independent proposal and rollback dispositions. Warm medians
exclude the first C and docs requests per process. MiB averages cover
762 transitions per prompt per arm. Gaps are p95/p99 in milliseconds
per scalar token or **verification block**. End rates include prefill.

| Input | Run order | Decode tok/s | Upload MiB | Gap ms | End tok/s |
|---|---|---:|---:|---:|---:|
| C | LRU MTP | 11.77 | 988.65 | 196/463 | 6.07 |
| C | Frequency scalar | 20.48 | 718.74 | 82/131 | 9.91 |
| C | Frequency MTP | 16.29 | 862.93 | 131/350 | 8.48 |
| C | Frequency scalar return | 20.78 | 718.74 | 81/120 | 10.15 |
| C | LRU MTP return | 15.01 | 988.65 | 146/365 | 8.41 |
| Docs | LRU MTP | 10.69 | 996.52 | 197/340 | 5.42 |
| Docs | Frequency scalar | 21.42 | 633.92 | 81/122 | 9.74 |
| Docs | Frequency MTP | 13.77 | 857.53 | 138/224 | 7.89 |
| Docs | Frequency scalar return | 21.61 | 633.92 | 81/118 | 10.17 |
| Docs | LRU MTP return | 12.91 | 996.52 | 153/218 | 7.64 |

LRU traffic reproduced exactly at the displayed precision. Its first
arm overlapped heavier host activity (activity.csv). Against the faster
return, frequency MTP cut uploads 12.7% / 13.9% and raised median
decode 8.5% / 6.7%. Docs p99 block duration rose 7 ms. The two
scalar controls won all 24 warm decode comparisons. Sampled GPU
peaks were 90,150/90,274 MiB, peak process RSS 320.41 GiB scalar
and 326.22 GiB MTP. No process filesystem inputs or swaps in the
five runs. Matched report SHA-256 prefix 1858b166a43c.

### Can perfect rejection prediction recover the loss?

Keep measured accepted steps including draft cost, substitute the
return scalar intervals for rejected and tail steps, and retain the
remaining verifier overhead. For each warm row of verify/matched.json
compute 127000 / (hit_mtp_ms + after_miss_scalar_ms +
after_tail_scalar_ms + other_ms). The median is 20.88 tok/s for C
and 21.79 for docs. This hindsight estimate assumes zero decision
cost and unchanged future timings. It is not a runnable policy.
Accepted steps saved only 43 and 52 ms per request versus the
return scalar, while rejected steps cost 1,715 and 3,310 ms extra.

Keep frequency as an opt-in comparison and retain scalar decode.
Even the accepted path needs cheaper execution. At fixed proposals
and observed non-target overhead, mean verification target time must
fall from 81.93 to 61.24 ms on C and 74.32 to 42.59 ms on docs
just to match the scalar return. Prioritize shared target costs and
scalar latency before investing in proposal gating. No promotion
from these two short inputs. No Mini, public API or ABI changes.

### Fresh 21,800-token handoff into scalar decode

Can the earlier repeated 8K C trace predict where to optimize a fresh
long request? On core-1 (`rtx-85b4`), replay the columns QA tail recipe
with the same checkpoint and libraries, four-component native NVFP4
prefill and existing scalar striped arithmetic. The first request warms
the worker with C. The second uses unseen English prose with prefix
reuse off. The profiler captures only its 511 transitions after the
first prediction. This is one development trace, not a throughput trial.

Raw root `/data/scratch/ifn-small-cuda-expert.w5A5zpgX/profile-src/campaign-1797288641400`.
Use the environment in `dec17FreshLongTrace/run.sh` (CUDA 1c3d5fc14c5a,
host fc322a34e7aa, stage f8145faad052) with a fresh OUT. Retain the
seven-request untraced control. The trace stops after its first two
prompts. The final runner additionally checks REPEAT=7 before capture.

```bash
export TC_OUTPUTS=512 DECODE_LOCAL_LRU=frequency LENGTH=21800 REPEAT=7 SUITE=dev
export TC_TURNOVER=solo SOLO_STRIPE=1 OUT=$PWD/trial
PROFILE_WARM=1 bash tools/benchmark_small_campaign.sh profile-extended
python3 -B tools/analyze_small_campaign.py --warm-continuation \
  trial/long21800.sqlite ../dec17ColumnsQA/tail/long21800 >summary.json
```

Reanalysis reproduced summary SHA-256 prefix f57140907a89. Both requests
matched tokens, prefill and continuation logit hashes, selection counts
and remote pick counts. English logit digest prefix 5ce1ea455494.
Untraced English reached 28.17 tok/s with median/p95/p99 intervals
34.56/42.43/50.81 ms (sorted samples at indices 255/485/505).
Under tracing it reached 26.84 tok/s and uploaded an additional
14,929,920 and 38,817,792 expert bytes on GPU 0 and 1 respectively.
Exclude the trace from equal-traffic A/B comparisons.

Use ordered `ifn_scalar_step` NVTX ranges from first start to last end
of each slice, call `analyze(db, interval)` and sum the byte field of
`expert_events(db, interval, True)` for non-null source kinds. Times
are ms per transition, partitioned across both GPUs without overlap.

| Transitions | Wall | Kernel only | Copy only | Both | Neither | Pinned expert MiB/transition |
|---|---:|---:|---:|---:|---:|---:|
| 1–63 | 41.79 | 21.23 | 6.24 | 0.02 | 14.31 | 263.30 |
| 64–127 | 37.03 | 21.10 | 4.12 | 0.02 | 11.79 | 160.85 |
| 128–511 | 36.51 | 21.14 | 3.74 | 0.02 | 11.63 | 143.39 |

In the last slice 5.48 ms of the neither bucket fell inside decode
post callbacks and 4.93 ms in the gaps preceding layer, attention
and post callbacks. These include required CPU work and tracing.
Across all steps, 21,068 of 24,528 post callbacks had no expert
upload yet contributed 1.845 s of idle time. Even removing all copy-only
time from the last slice leaves 32.78 ms per transition (~30.5 tok/s)
at fixed other costs. The repeated C trace overstated the benefit
available from faster copies for this workload.

Next isolate resident dispatch and host residual preparation against
the same control. Preserve the prefill profile and state handoff.
Changing only decode arithmetic would require an independent numerical
check. No production kernel, runtime or Mini changes in this trace.

### Isolating the gaps around resident expert execution

Re-run the same warm-continuation analysis on dec17FreshLongTrace.
The new `resident_phases` field uses observed kernel boundaries for
each of 21,068 post callbacks without an expert upload. Its wall and
idle totals must reconcile independently with the existing no-upload
window. The earlier summary matched exactly after removing this field.
The intervals below are normalized over **all 511 transitions**.

| Callback interval | Wall ms/transition | Neither kernel nor copy ms/transition |
|---|---:|---:|
| Entry to resident selection end | 1.005 | 0.507 |
| Selection end to first expert linear start | 1.331 | 1.170 |
| First expert linear start to last linear end on either device | 4.316 | 0.015 |
| Last linear end to ordered accumulation start | 1.736 | 1.495 |
| Accumulation start to callback exit | 0.550 | 0.424 |

This bounds the opportunity for cheaper dispatch and peer returns.
Even eliminating the whole idle part of the return on this trace
would save only 4.0% of step time. Both routing and reduction still
have to finish in the specified order. No-upload timing excludes
callbacks with a refill on either device.

The gap labelled before layer also includes the transition between
tokens. Sort stage ranges by start, then subtract adjacent end/start
timestamps. The mean gap from decode post to layer was 3.45 µs
(23,506 pairs). Head to next layer averaged 1.677 ms (510 pairs).
This includes logit processing, validation and token selection.

### Host input preparation and greedy token selection

**Rejected normalization experiment.** dec17RmsCheck2/run.sh retained
the ordered square sum in an isolated copy of forward.c, vectorized
the output loop and combined validity flags. On CPU 16 the 4,608-wide
operation alternating gain/no gain took 4.86 vs 5.08 µs over six
alternating samples of 10,000 calls. The small expected reduction
(~0.05 ms across 230 calls) does not justify duplicating weight
validation. Retain the original. The first test executable failed to
link due to duplicate symbols. The corrected ASan/UBSan and O2 checks
matched statuses and valid outputs for widths 0–4,608 and all 65,536
BF16 gain patterns. Raw patch in that directory under
docs/performance/small-decode/rms.patch, SHA-256 prefix 5e007cdce8ee.

**Independent maxima.** Keep full logit hashing and reject nonfinite
values anywhere in the vocabulary. In the Small qualification driver
only, build with `-DIFN_SMALL_GREEDY_LANES` to scan eight independent
strides, combine ties by lowest token ID and scan the final two entries
in order. This removes the indexed load dependency on the previous
winner. The previous scan is the default.

Use dec17GreedyCheck/run.sh with the dec17WideSoloBuild host recipe.
On logical CPU 16, eight rounds of 100 calls alternating arm order
gave medians of 730.5 and 113.7 µs for 200,058 scores. Compare
against the original host and Python first-maximum on randomized
rows, check cross-lane ties, and run `check_greedy` from
test/inkling2_small_prefill_test.py on both hosts. Both passed.
The local macOS ASan test stalled during startup with Homebrew LLVM
and timed out with Apple Clang. On core-1 both GCC ASan+UBSan builds
passed the standalone check.c sweep (one winner then NaN every 397
positions). No CUDA arithmetic, prompt policy or model changes.

For end-to-end testing, dec17GreedyQA/run.sh uses the preceding
long trace settings with `bash tools/benchmark_small_campaign.sh extended`,
no profiler, new OUT per arm. Keep CUDA 1c3d5fc14c5a, frame
13cfc148c31d and stage f8145faad052. Switch HOST from fc322a34e7aa
to 18be31e86bab and back. Check all seven prompts against
dec17ColumnsQA/tail. Compute pooled rates via `solo_rotation` on
the three generation.json files. Separate initial C from the next
six distinct requests (3,066 useful decode transitions per arm).

| 21,800 inputs / 512 outputs | Before | Lanes | After |
|---|---:|---:|---:|
| Initial decode tok/s | 25.82 | 26.46 | 25.67 |
| Fresh decode tok/s | 28.44 | 29.14 | 28.46 |
| Fresh prefill tok/s | 2,044 | 2,092 | 2,092 |
| Fresh median TTFT s | 10.697 | 10.330 | 10.333 |
| Pooled p50/p95/p99 ms | 34.06/43.04/50.88 | 33.17/42.35/50.25 | 34.02/43.28/51.30 |
| Expert MiB/transition | 147.169 | 147.144 | 147.155 |
| GPU J/transition | 12.21 | 12.54 | 12.69 |
| Sampled peak GPU MiB | 93348/94878 | 93352/94880 | 93352/94880 |
| Process peak RSS KiB | 380775332 | 380777680 | 380774592 |
| Process CPU % | 192 | 194 | 192 |

All 21 requests matched IDs, both logit digests, prompt selection
counts and remote decode picks. No swap during any request. First
control recorded 5,331,640,320 bytes of process reads during fresh
prefill and 196,608 during decode. Neither subsequent arm recorded
any. Other CPU-only checks ran on separate logical CPUs during the
first two arms. Treat small differences in prefill and power as
inconclusive. Each of six fresh requests decoded faster than both
controls. Median paired savings were 0.875 and 0.764 ms/transition.
Keep the opt-in selector for subsequent trials. A single bracket
(+2.43%/+2.36% pooled) cannot establish wider gains. The isolated
scan predicts ~0.62 ms savings, so avoid attributing the entire
difference to it. The 40 tok/s target still needs ~9.3 ms more
per transition at this input length.

### Return striped expert rows and their destination slots together

In dec17FreshLongTrace the no-upload return interval alone had
1.495 ms/transition with both devices idle. The sender already
gathers projected vectors into dead gate/up scratch. In the baseline
the owner requests the slot ID array first, then the payload in a
second peer copy. On this unmapped pair each copy has two staged
legs. Eliminate a submission by writing the IDs as bit-preserving
32-bit words immediately after the packed rows, then reading them
during the original scatter. Byte volume, expert math, final sum
order, synchronization and device allocations stay fixed. Preserve
the prefill partial-sum path. A compile-time scratch bound and
a two-row limit protect the extra words.

Build with dec17PackBuild/build.sh (dec17ColumnsBuild plus
`-DIFN_SMALL_PACKED_RETURN`). CUDA SHA-256 prefixes 1c3d5fc14c5a
and 28b3eff7f918. For each device as layer owner test NVFP4 layer
0 and MXFP8 layer 40. Compare outputs with the single-device
fixture and check failed refills and subsequent reuse. In
dec17PackQual/run.sh run `python3 -B test/inkling2_small_cuda_ep.py
"$CUDA" --check-parallel` directly and under Compute Sanitizer
memcheck and initcheck. Both reported zero errors. Then use
`--time-parallel` on CPU 16. Time the entire resident decode_rows
call with 20 warm-ups, 200 samples, four remote picks per row,
no expert upload and full or zero pair overlap. Check output bytes
outside the timer. One-row results use just the first input in each
pair fixture.

| Resident callback µs, median across eight cases | Before | Combined | After |
|---|---:|---:|---:|
| One row p50 | 172.92 | 159.51 | 171.13 |
| One row p95 | 177.74 | 169.64 | 174.72 |
| Two rows p50 | 245.06 | 227.75 | 238.16 |
| Two rows p95 | 253.55 | 234.98 | 244.07 |

All 16 case medians improved against both controls in the first
run. These hot projection fixtures omit the live model's attention,
post-convolution and cache churn. They provide no end-to-end batching
rate. The two-row fixture also omits speculation and rollback.

dec17PackQA/run.sh repeats the greedy QA environment with the lanes
host 18be31e86bab fixed. Switch only CUDA between the columns
control and the new build. Use `before`, `lanes` (packed), `after`
in that order. Pool the six fresh prompts per arm as above.

| 21,800 inputs / 512 outputs | Before | Combined | After |
|---|---:|---:|---:|
| Initial decode tok/s | 26.32 | 26.77 | 26.50 |
| Fresh decode tok/s | 28.90 | 29.45 | 29.11 |
| Fresh prefill tok/s | 2,091 | 2,097 | 2,107 |
| Fresh median TTFT s | 10.376 | 10.337 | 10.236 |
| Pooled p50/p95/p99 ms | 33.44/42.71/50.04 | 32.73/42.50/50.14 | 33.23/42.54/50.25 |
| Expert MiB/transition | 147.160 | 147.163 | 147.191 |
| GPU J/transition | 12.53 | 12.48 | 12.58 |
| Sampled peak GPU MiB | 93352/94880 | 93352/94880 | 93346/94878 |
| Process peak RSS KiB | 380775368 | 380775704 | 380777196 |
| Process CPU % | 194 | 195 | 194 |

All 21 matched token IDs, both logit digests, prompt selection
counts and remote decode picks. No swap or process storage reads.
The packed arm was faster on all six fresh inputs than both controls,
by median 0.641 and 0.485 ms/transition respectively. Pooled gains
were 1.91% and 1.16%. p99 fell between the controls. Keep the
experiment available without changing defaults. The greedy and packed
experiments used separate brackets, so do not sum their gains.

dec17PackQualEdge repeated the fixture with poisoned output buffers
before each timed call and explicit two-row all-local/all-remote
checks (0 or 16 returned slots). Both sanitizers again reported
zero errors. All eight one-row and six of eight two-row p50s beat
both controls. Two layer-0 cases on owner 1 lost to the return
control by 0.14 and 1.40 µs. No universal pair speedup claim.

**Check the mechanism.** dec17PackProf repeats the fresh English
trace with the greedy lanes host and packed CUDA build, checking
against dec17PackQA/lanes/long21800. Compare with the earlier
dec17FreshLongTrace. Group CUPTI_ACTIVITY_KIND_MEMCPY by copyKind
1 and 2 where srcKind and dstKind are both 2. Each staged leg
carried exactly 2,289,282,812 bytes in both captures. Copies fell
from 98,503 to 74,035 per leg, removing one small transfer in
24,468 of 24,528 layer visits. Both traces had 21,068 no-upload
post callbacks. On those callbacks, normalized over all 511 steps,
the return interval fell from 1.736 to 1.295 ms and its idle
component from 1.495 to 1.085 ms. Selection-to-first-projection
idle now exceeds return idle (1.196 vs 1.085 ms). Test the two
outbound messages next. The traces also differ in selector and
prefetch timing. The new trace uploaded 17,915,904 and 23,887,872
more expert bytes than its untraced control. Use only the matched
untraced bracket above for the performance comparison.

dec17PackFallback rebuilt the original columns flags against the
updated source with packed return disabled. The expanded
`--check-parallel` fixture passed on both owners and formats.

### Combine the outbound input and route records

The matched return trace left 1.196 ms per transition idle between
selection and first projection for no-upload posts. Small already
has a synchronized route and FP32 input on the owner. During striped
decode, place the active one or two rows at the end of the input
allocation immediately before the route records. A static assertion
checks physical adjacency. Both devices use the active input pointer
through all refill waves. Completion and abort clear it. Ordinary
prefill and the non-striped path keep the original input address.
The payload stays 18,500 bytes per row with no packing kernel, new
device buffer, peer mapping, or change in arithmetic.

Use dec17SendBuild/build.sh (add `-DIFN_SMALL_PACKED_DISPATCH`
to dec17PackBuild, keeping `-DIFN_SMALL_PACKED_RETURN`).
Build SHA-256 prefix fc147ebc70e5, control 28b3eff7f918.
dec17SendQual/run.sh repeats the resident protocol from
dec17PackQualEdge on both owners. Scalar and independent pair
comparisons, all-local, all-remote, mixed and failure recovery
passed. Compute Sanitizer memcheck and initcheck reported zero
errors. Each timed case used 20 warm-ups and 200 measured calls.

| Resident callback µs, median across eight cases | Before | Combined dispatch | After |
|---|---:|---:|---:|
| One row p50 | 161.72 | 154.78 | 159.87 |
| One row p95 | 171.52 | 161.35 | 170.64 |
| Two rows p50 | 237.89 | 221.17 | 231.15 |
| Two rows p95 | 242.74 | 227.89 | 233.44 |

Seven of eight solo medians and six of eight paired medians beat
both controls. Layer 0 had all three exceptions, including a
two-row case with full overlap on owner 1 that lost to both
controls (189.45 vs 188.19 and 179.45 µs).

dec17SendQA/run.sh repeated the dec17PackQA rotation with the same
host and staging builds. Only the middle CUDA build adds combined
dispatch. Each arm started a process with one initial prompt followed
by six fresh prompts. Decode counts 511 transitions per request.

| 21,800 inputs / 512 outputs | Before | Combined dispatch | After |
|---|---:|---:|---:|
| Initial decode tok/s | 26.86 | 27.10 | 26.77 |
| Fresh decode tok/s | 29.61 | 29.83 | 29.59 |
| Fresh prefill tok/s | 2,099 | 2,106 | 2,105 |
| Fresh median TTFT s | 10.322 | 10.261 | 10.270 |
| Pooled p50/p95/p99 ms | 32.64/41.84/49.87 | 32.36/41.50/48.89 | 32.69/41.96/49.36 |
| Expert MiB/transition | 147.153 | 147.180 | 147.145 |
| GPU J/transition | 12.30 | 12.38 | 12.44 |
| Sampled peak GPU MiB | 93352/94880 | 93348/94876 | 93346/94868 |
| Process peak RSS KiB | 380775316 | 380776704 | 380774420 |
| Process CPU % | 195 | 196 | 195 |

All 21 matched dec17ColumnsQA/tail for tokens, prefill and decode
logit hashes, prompt picks and remote counts. No swap or process
storage reads. Pooled gains were 0.75% and 0.83%. Five fresh inputs
beat both controls, including one by only 2 µs per step. JSON lost
149 µs to the first control. Retain the option for qualification.

dec17SendProf and dec17PackProf used the same staged-copy query.
Each leg still carried 2,289,282,812 bytes. Copies fell from 74,035
to 49,507 per leg, exactly one fewer per layer visit. For the 21,068
no-upload callbacks, submit time per step fell from 1.355 to 1.075 ms
and its idle component from 1.196 to 0.946 ms. Return idle remained
1.085–1.088 ms. The candidate trace uploaded 2,985,984 and 38,817,792
extra expert bytes relative to its untraced control. Use the traces
for attribution and the untraced bracket for throughput.

## 17 December · Single-query attention after combined dispatch

The dec17SendProf capture attributes 3.773 ms per step to value
products, 1.765 ms to scores and 1.284 ms to attention state
(cumulative kernel time divided by 511). The campaign already uses
different prompt and continuation policies. The long rotation reports
`native-nvfp4x4-f32-v1` for prefill, `scalar-stripe-v1` for continuation
and `contiguous-query-tile-v3` for decode attention. FP32 KV persists
across the boundary. Keep this combination fixed while changing key
loads. The JSON names identify the arithmetic and state contract.
Use the CUDA build digest to distinguish launch variants.

**Rejected value pipeline.** dec17ValPipeBuild and dec17ValPipeQual
tested eight loading warps preparing the next 64 × 32 FP32 products
in an additional 8 KiB tile while a ninth warp summed the current tile
in causal order. At 21,800 positions the complete global call took
740 µs versus 670 µs for the original and 671 µs for the single-buffer
rebuild. At 32,768 it took 1,716 versus 1,612 µs. Scalar attention
outputs and 144 pair samples passed. Memcheck and a focused racecheck
passed. Retire this experiment before model timing. Its source and
`-DIFN_SMALL_VALUE_PIPE` recipe remain in the raw build directory.

**Share keys across query heads.** With one available query position,
the previous score block loaded the same 32 × 128 FP32 keys for each
of six heads. Only one warp produced scores. With
`-DIFN_SMALL_DECODE_GQA` the six warps in a block share a padded tile,
each computing its own head's scores with the original FP32 function.
This divides logical key loads by six. Physical DRAM traffic was not
measured. The tile still occupies 16,512 bytes. Multi-row execution,
clipping, normalization and value accumulation retain their original
paths. Single-row tails and any independent lanes that invoke this
routine can use the same launch.

dec17GqaBuild/{control,gqa}.sh and dec17GqaQual/run.sh used the
products2 operator configuration with decode clipping enabled.
Each arm ran three times in A/B/A/B/B/A order. Medians below are
medians of three per-run medians after three warm-ups and twelve
timed calls. All 28 cases per run matched scalar attention outputs
bitwise. Compute Sanitizer memcheck passed and racecheck reported
zero hazards on one score launch (skip 15, count 1).

| Complete attention, µs | Control | Shared keys |
|---|---:|---:|
| Sliding at 8,192 | 34.8 | 32.8 |
| Sliding at 21,800 | 34.8 | 32.8 |
| Sliding at 32,768 | 34.8 | 32.8 |
| Global at 8,192 | 200.7 | 171.0 |
| Global at 21,800 | 669.7 | 601.6 |
| Global at 32,768 | 1,611.8 | 1,501.7 |

dec17GqaFull/build.sh adds only `-DIFN_SMALL_DECODE_GQA` to
dec17SendBuild/build.sh (CUDA SHA-256 prefix 8581221d7b2a versus
fc147ebc70e5). dec17GqaQA/run.sh uses the same host 18be31e86bab,
staging and fresh rotation as dec17SendQA. The three arms are
`before`, `lanes` (shared keys), `after`. Run each with
`bash tools/benchmark_small_campaign.sh extended` and summarize with
`python3 -B tools/benchmark_small_campaign.py summarize --solo-turnover "$arm/long21800/generation.json"`.

| 21,800 inputs / 512 outputs | Before | Shared keys | After |
|---|---:|---:|---:|
| Initial decode tok/s | 27.11 | 27.56 | 27.09 |
| Fresh decode tok/s | 29.68 | 30.33 | 29.98 |
| Fresh prefill tok/s | 2,096 | 2,107 | 2,106 |
| Fresh median TTFT s | 10.340 | 10.266 | 10.268 |
| Pooled p50/p95/p99 ms | 32.52/41.65/50.22 | 31.87/40.94/48.97 | 32.21/41.45/48.81 |
| Expert MiB/transition | 147.155 | 147.164 | 147.170 |
| GPU J/transition | 12.34 | 12.10 | 12.36 |
| Sampled peak GPU MiB | 93352/94880 | 93352/94880 | 93348/94878 |
| Process peak RSS KiB | 380775812 | 380773312 | 380775288 |
| Process CPU % | 195 | 196 | 196 |

All 21 matched the earlier dec17ColumnsQA/tail tokens, logit
hashes for both phases, prompt pick counts and remote counts.
No swap or process storage reads. Every fresh input beat both
controls, saving medians of 0.716 and 0.382 ms per transition.
Pooled decode improved 2.16% and 1.16%. p99 fell between the
controls. Retain the option. These development runs qualify the
single-stream launch on this prompt rotation only. They leave the
40 tok/s target about 8 ms per transition away. The historical
2,344 tok/s prefill benchmark requires its own matched replay.

dec17GqaEdge/run.sh rebuilt the single-query fixture with direct
pre-softmax score comparisons (e7a8cf7f7b57). All 28 cases matched
the old score kernel, including the poisoned suffix of every head,
and the complete scalar attention result. Memcheck passed again.
The fallback rebuilt with dec17PackBuild/build.sh (0471a4c01cbb,
both combined dispatch and shared keys disabled) passed
`python3 -B test/inkling2_small_cuda_ep.py "$PWD/nv.so" --check-parallel`.

## 17 December · Reusing the live residual on the CPU

**Rejected.** Dynamic layers query three depth mixtures of one frame.
dec17SharedLive/run.sh compiled the Small-only
`-DIFN_SMALL_SHARED_LIVE` experiment against the greedy host build.
Normalize the live vector once before scoring the three queries.
Keep archived rows immutable and preserve accumulation order. The
raw directory retains the host source and test/live.c. Under taskset
on logical CPU 16 the fixture matched all 192 buffers across 48
layers with and without depth queries and dynamic taps. Invalid
queries and residuals failed as expected. ASan and UBSan passed.
Alternating the two executables for ten pairs saved a median 0.218 ms
per synthetic 48-layer sweep (nine wins). Related isolated RMS
screens in dec17RowCheck, dec17RowBits, dec17RowSimd, dec17RowMask
and dec17RowReuse gave compiler-sensitive results. The weighted
loop using the existing BF16 helper took 6.77 vs 5.63 µs in
dec17RowReuse. No replacement normalization implementation retained.

dec17LiveQA/run.sh repeated the dec17GqaQA rotation with CUDA
8581221d7b2a fixed. Host SHA-256 prefixes 18be31e86bab,
890ab6183442 and 18be31e86bab. The first control overlapped a
separate CUDA compilation on logical CPUs 64–67. The return
control was faster than the first.

| Fresh, 21,800 inputs / 512 outputs | Before | Shared live row | After |
|---|---:|---:|---:|
| Prefill tok/s | 2,106 | 2,101 | 2,106 |
| Decode tok/s | 30.38 | 30.32 | 30.45 |
| Median TTFT s | 10.294 | 10.299 | 10.263 |
| Pooled p50/p95/p99 ms | 31.76/40.76/48.73 | 31.85/41.27/49.31 | 31.70/40.91/48.68 |
| GPU J/transition | 11.39 | 12.04 | 12.05 |

All 21 matched token IDs, both logit hashes and prompt/remote
counts. Zero sampled swap or process storage reads. Peaks stayed
within 93,352/94,880 MiB GPU and 363.14 GiB RSS. Only one of six
fresh inputs beat both controls. Keep the existing host code.

## 17 December · Recombine prompt and continuation policies

Use the f61f1fa host and CUDA sources. Host 18be31e86bab,
CUDA 8581221d7b2a for 128-row flash groups and 6ac3121e07fd for
512-row groups. Both builds keep the 512-row projection tile.
dec17FlashMixBuild/build.sh adds only `-DIFN_SMALL_FLASH_512`
to dec17GqaFull/build.sh. The grouping applies to eligible prompt
tiles. Single-row scores continue to share keys. Keep the 5,416-row
ranking suffix, 32-pick cutoff and the two staged refill teams.
Run `bash tools/benchmark_small_campaign.sh extended` in the
dec17LiveQA/after environment with a fresh OUT per arm. See
dec17FlashMixQA/run.sh. Its before directory links to the preceding
dec17LiveQA/after control. Count that process only once.

| Six fresh 21,800 + 512 | 128 | 512 | 128 return |
|---|---:|---:|---:|
| Prefill tok/s | 2,106 | 2,126 | 2,104 |
| Median TTFT s | 10.263 | 10.177 | 10.294 |
| Prompt upload GiB/request | 172.44 | 171.59 | 172.40 |
| Decode tok/s | 30.45 | 30.37 | 30.33 |
| Pooled p50/p95/p99 ms | 31.70/40.91/48.68 | 31.83/41.06/49.54 | 31.90/40.97/49.07 |
| Wall s, six requests | 162.79 | 162.49 | 163.28 |
| GPU J/transition | 12.05 | 12.02 | 12.12 |

All six reached the first token sooner than both controls. Pooled
prefill improved 0.97–1.06%. Decode was inside control variation
and p99 was worse by 0.47–0.86 ms. Small changes in upload volume
also contribute to the observed prefill difference. Keep grouping
as an experimental option. All 21 generations matched earlier
token IDs, prompt and continuation logits hashes, prompt picks
and remote counts. No swap or fresh storage reads. Peaks up to
93,352/94,880 MiB per GPU and 363.14 GiB RSS.

### Immediate pinning with the original eviction policy

dec17PinMixQA/run.sh reused dec17FlashMixQA/lanes as its first
control. Hold the 512-row flash build, host, stage and input order
fixed. Set `EXPERT_PINNED_MIB=61420` only for the middle process,
with `PROMPT_PIN_AFTER_MIB` unset. The two staging teams reserve
12 MiB in every arm. Pinned backing stays inside the existing
360,448 MiB RAM budget. Compare both controls with 689949b
(dec17MixCheck/run.sh, all four comparisons passed).

```bash
for arm in before after; do
  for pair in Flash:flash-group Pin:backing; do
    d="$RAW/dec17${pair%:*}MixQA"
    python3 -B tools/benchmark_small_campaign.py compare-solo-window \
      "--${pair#*:}" "$d/$arm/long21800/generation.json" "$d/lanes/long21800/generation.json"
  done
done
```

| 21,800 + 512 | Staging | Immediate pins | Staging return |
|---|---:|---:|---:|
| Initial decode tok/s | 27.56 | 26.98 | 27.58 |
| Fresh prefill tok/s | 2,126 | 2,030 | 2,127 |
| Median fresh TTFT s | 10.177 | 9.928 | 10.166 |
| Fresh decode tok/s | 30.37 | 29.83 | 30.42 |
| Expert MiB/transition | 147.14 | 169.42 | 147.11 |
| Pooled p50/p95/p99 ms | 31.83/41.06/49.54 | 32.07/43.56/52.78 | 31.77/40.76/48.05 |
| Wall s, six fresh requests | 162.49 | 167.21 | 162.30 |
| GPU J/transition | 12.02 | 12.11 | 12.06 |
| Peak GPU MiB | 93352/94880 | 93356/94880 | 93352/94880 |
| Peak RSS KiB | 380775472 | 380832440 | 380770168 |

Reject immediate pinning with default ranking. The median hides a
14.14 s first fresh TTFT, versus 10.88 and 10.87 s. Initial C TTFT
rose from 22.11 to 33.03 s, with 12.79 s cumulative allocation time
for pins. Direct pinned uploads accounted for 19.76% of fresh prompt
bytes and 26.76% of decode bytes. All six continuations slowed down.
All 21 matched tokens, both logit hashes, selection counts and remote
counts. Zero sampled process swap and zero fresh process storage bytes.
System free swap declined by about 3 MiB during the pinned run.
The initial controls and candidates in adjacent brackets overlap.

### How much could prompt lookup cover?

Replay recorded scalar tokens through the **unchanged** C index in
`src/engine/lookup.c`. Use the same last 8,192 prompt tokens and the
first generated token as the initial history in Mini's adaptive path.
Only push committed tokens. At each scalar boundary, a matching
16-token suffix offers up to seven tokens. Compare the proposal with
the recorded greedy continuation until the first mismatch. Charge
one additional output for either the correction or the bonus token.
When fewer than a full block of outputs remain, use scalar steps.
Each width includes the anchor. Width eight is hypothetical for Small.

Raw dec17LookupFinal/run.sh. Control report SHA-256 prefixes
7a7709027c1e and f1674d6e2fd4. Compile on the analysis host.

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror -Isrc/engine \
  test/inkling2_small_lookup.c src/engine/lookup.c -o lookup
for report in "$RAW/dec17FlashMixQA/lanes/long21800" "$RAW/dec17RecycleSoloCode/after/long8192"; do
  python3 -B tools/analyze_small_lookup.py "$report/generation.json" ./lookup
done
```

Exclude the initial request in each process. Each distinct panel has
3,066 useful transitions across six continuations. The source runs
use different builds, prompts and lengths. Compare widths within
each panel. ASan and UBSan replay produced identical JSON.

| Panel | Width | Checks | Correct guesses | Scalar steps left | Break-even ms/check | Free verifier tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Long, 30.37 scalar tok/s | 2 | 337 | 308 | 2,421 | 62.59 | 38.39 |
| Long | 4 | 168 | 475 | 2,423 | 125.15 | 38.35 |
| Long | 8 | 105 | 534 | 2,427 | 199.08 | 38.30 |
| Repository, 23.68 scalar tok/s | 2 | 67 | 59 | 2,940 | 85.37 | 24.78 |
| Repository | 4 | 40 | 87 | 2,939 | 144.92 | 24.79 |
| Repository | 8 | 26 | 104 | 2,936 | 228.30 | 24.82 |

Break-even divides the recorded scalar time of covered transitions
by check count. Free verification removes exactly that time and
holds every other interval constant. The model assumes identical
future routing, latency and cache state. Actual checking, rollback,
lookup and interference could change them. No GPU verification was
timed here. The long math and extraction continuations gave no
matches. At width eight, 182 of 534 correct guesses came from
English and 201 from JSON. Even free checks under these assumptions
miss 40 tok/s. Prioritize the scalar critical path. Keep lookup as
a possible specialization for repeated text.

### What could graph replay remove?

Use the two existing Nsight Systems English continuations, 511 scalar
steps each. They predate shared-key attention. Reanalyze on core-1
without rerunning inference (dec17Gaps2/run.sh).

```bash
for build in Pack Send; do
  python3 -B tools/analyze_small_campaign.py --warm-continuation \
    "$RAW/dec17${build}Prof/trial/long21800.sqlite" \
    "$RAW/dec17${build}QA/lanes/long21800" >"$build.json"
done
```

All previously reported fields matched exactly. For each synchronous
callback, partition the time with neither GPU running a recorded kernel
or copy. Entry ends at the first device activity, exit starts at the
last completion. Count gaps within that envelope only once across
devices. Reconcile their sum with the existing union accounting.
Normalize over all 511 steps, including steps with expert misses.

| Trace, callback | Calls | Entry ms/step | Inside ms/step | Exit ms/step |
|---|---:|---:|---:|---:|
| Packed return, attention | 24,528 | 0.350 | 0.500 | 0.214 |
| Packed return, post without refill | 21,068 | 0.339 | 2.633 | 0.289 |
| Packed both ways, attention | 24,528 | 0.345 | 0.489 | 0.211 |
| Packed both ways, post without refill | 21,068 | 0.335 | 2.377 | 0.282 |

The second trace recorded 681,668 kernel launches. Only 0.840 ms/step
of device idle coincided exclusively with launch or kernel-name calls.
That attribution overlaps the table. Removing **all** interior gaps
in both rows at fixed other costs saves 2.87 ms out of 35.74, yielding
30.4 tok/s on this trace. This is a sensitivity calculation. It neither
measures graph speed nor limits a redesign that also changes the
callback boundaries. Traces include profiler overhead.

The larger interior gap spans host route decisions and peer coordination.
See `decode_rows` in test/inkling2_small_text.py and
`ifn_small_start_stripes` in test/inkling2_small_cuda_ep.cuh.
Capturing only dense attention launches leaves these dependencies intact.
Prioritize the resident route, dispatch and ordered return as a unit.
Keep miss handling dynamic and retain the exact scalar control.

### Can direct pinned backing coexist with prompt residency?

Use dec17RankPins/run.sh with the same long 512-row flash setup as
dec17PinMixQA/lanes. Keep the 61,420 MiB expert pin limit and two
staging rings. Retain the 32-pick cutoff and 5,416-row suffix.
Ordinarily a pinned host copy makes a slot eligible for early recycling.
In a scratch copy of test/inkling2_small_text.py, after assigning
`cache.scan_rank_tail`, set `cache.scan_keep_pinned = True` for
`args.solo_stripe`. Record `scan_keep_pinned` in the numerical report.
The cutoff is assigned **before** the override. Do not select the
four-pick verification policy. Raw keep.patch in the run directory.
Only the first two processes use this override. Leave PROMPT_PIN_AFTER_MIB
unset for the first, set it to 157696 for both remaining processes.
Run the same seven prompts once per process, in order, without prefix
reuse. The final process uses the unchanged driver.

| Metric | Immediate, retain | Delayed, retain | Delayed, original |
|---|---:|---:|---:|
| Initial TTFT s | 36.351 | 30.981 | 31.115 |
| Fresh prefill tok/s | 2,103 | 2,153 | 2,215 |
| Fresh median TTFT s | 10.111 | 9.793 | 9.748 |
| Fresh scalar tok/s | 30.21 | 30.70 | 30.13 |
| ITL p50/p95/p99 ms | 31.99/41.38/49.30 | 31.46/40.22/47.00 | 31.87/41.85/50.40 |
| Expert MiB/transition | 147.92 | 148.13 | 171.23 |
| Direct pinned share of decode uploads | 11.57% | 26.49% | 40.20% |
| GPU J/transition | 12.03 | 12.00 | 12.12 |
| Wall s, six fresh requests | 163.706 | 160.628 | 160.805 |

All 21 matched immediate pinning with the original policy on output
tokens, both logit hashes, prompt picks and remote counts. No sampled
process swap or fresh storage reads. Sampled peaks up to 93,356 and
94,880 MiB, peak RSS 381,004,008 KiB. At fixed pin delay, retention
improved decode for each fresh request (median 0.679 ms/transition)
but lost 2.8% pooled prefill. The 0.177 s net difference across six
requests does not establish a repeatable overall gain. Keep the change
in scratch. A pin budget must also account for cold first-token time.

### Recheck the 21,800-token prefill-only baseline

On 17 December replay the [historical rotation](../inkling2-small-competitive-assessment.md#matched-native-nvfp4x4-rotation-after-prompt-scan-changes)
on core-1 with the same host library 2c1ac6dc7d38, native NVFP4x4
profile and one output. No continuation or prefix cache. Commands
in each raw directory's run.sh. Run the linked extended command
after sourcing win22a/env.sh and selecting the respective libraries.
Each process uses one initial prompt, six fresh inputs and 14 revisits.
Pool tokens over seconds within each phase.

| Raw directory | First TTFT s | Fresh tok/s | Fresh TTFT median/max s | Revisit tok/s | Fresh upload GiB/request |
|---|---:|---:|---:|---:|---:|
| mxcountRotation22, 16 Dec | 29.718 | 2,344 | 9.291/9.735 | 2,335 | 179.03 |
| dec17RotationGuard, current | 34.261 | 2,103 | 10.328/11.716 | 2,221 | 177.19 |
| dec17ArchiveRotation, archived | 30.739 | 2,324 | 9.335/9.929 | 2,330 | 179.03 |
| dec17RotationReturn, current | 30.744 | 2,322 | 9.372/9.945 | 2,327 | 178.97 |

Both current processes used the same CUDA file e3047061283a
(nativeLtfull/build.sh on the current sources) and qualification
driver 156ec38bc000. The archive used e42261697537 and f93711b1f81d.
dec17PrefillSass/check.sh compares both libraries via CUDA 13.5
cuobjdump -sass. Normalize translation-unit hashes and the two
ep_move signature changes. All 280 function instruction streams
matched, including both 64-bit words per instruction. This check
excludes host machine code and other CUDA build configurations.

The pinning experiments ran between the first and second new
processes. Only the last two ran back to back. CPU-only instruction
comparisons ran on logical CPU 68 during the return. Fresh cumulative
copy time averaged 11.14, 9.47 and 9.48 s/request across the three
new processes. These times overlap other work. No fresh process
storage reads or sampled process swap. Sampled GPU peaks up to
90,850/89,314 MiB. All 63 predictions, logit hashes and prompt pick
counts matched the historical run. The initial 10.3% slowdown did
not repeat. The final pair differed by 0.09% on fresh prefill.
The return still fell 0.92% short of the historical 2,343.66 tok/s.
This comparison does not establish a guaranteed throughput floor.

### Retire striped results with the ordered reduction

Screen two separate changes to the packed-return path. Keep the 512-row
flash build 6ac3121e07fd as the control for both. In each directory
run.sh builds the changed library, check.sh exercises both owners with
`python3 -B test/inkling2_small_cuda_ep.py "$trial" --check-parallel`
directly and under Compute Sanitizer memcheck and initcheck. Both
experiments passed, including all-local, all-remote, mixed, capacity
failure and recovery. Zero reported sanitizer errors. Run the same
driver with `--time-parallel` on CPU 16 in control, trial, control order.
Each cell gives the median of eight case p50s or p95s in µs over the
two layer formats, two owners and two routing patterns. Each case
uses 20 warm-ups and 200 measured calls. No expert misses in timing.

| Experiment | Rows | Control p50/p95 | Trial p50/p95 | Return p50/p95 | Lower p50 than both |
|---|---:|---:|---:|---:|---:|
| Event | 1 | 157.03/164.27 | 163.24/165.27 | 158.68/161.13 | 0/8 |
| Event | 2 | 224.32/231.84 | 228.43/231.77 | 220.94/227.57 | 0/8 |
| Combined finish | 1 | 161.16/166.80 | 152.42/154.77 | 158.33/161.27 | 8/8 |
| Combined finish | 2 | 224.73/231.39 | 214.88/221.37 | 217.33/223.48 | 5/8 |

Reject dec17EventReturn (trial.patch 5051aa29e3de, library d3eb6f666a67).
It recorded an event after gathering remote rows and enqueued a cross-device
wait before the return transfer. The host still had to drain both streams.

dec17JoinFinish (library df246e32c749) retains the original peer
synchronization before copying. The owner queues the scatter, ordered
sum, optional convolution and result copy on one stream. Keep both
workspaces borrowed through the final owner drain, then release the
peer. Failure paths drain owner before peer. No extra allocation.
The qualification driver selects the combined call by symbol presence.
The separate entry points remain available for controls and prompts.

For dec17JoinQA/run.sh use dec17FlashMixQA/lanes as the numerical
reference. Rebuild that CUDA recipe with `-DIFN_SMALL_JOIN_FINISH`
for the middle arm only. Keep host 18be31e86bab, stage f8145faad052
and test/inkling2_small_text.py d793f7ef65ea fixed. Record the library
hash and dynamic symbols per arm. Use the same seven development
prompts per process with 21,800 input tokens and 512 outputs. Pool
the six fresh requests, excluding the initial warm-up. Decode counts
3,066 transitions per arm. No prefix reuse or change to GPU budgets.

| Metric | Separate | Combined | Separate return |
|---|---:|---:|---:|
| Initial decode tok/s | 27.45 | 27.77 | 27.48 |
| Fresh decode tok/s | 30.21 | 30.50 | 30.33 |
| Prefill tok/s | 2,128 | 2,124 | 2,126 |
| Median TTFT s | 10.148 | 10.173 | 10.186 |
| Pooled ITL p50/p95/p99 ms | 31.93/41.16/48.84 | 31.69/40.91/49.11 | 31.84/40.94/49.09 |
| Upload MiB/transition | 147.149 | 147.122 | 147.133 |
| GPU J/transition | 12.064 | 12.074 | 12.081 |
| Sampled peak GPU MiB | 93352/94880 | 93346/94878 | 93352/94880 |
| Peak RSS KiB | 380771492 | 380774484 | 380773712 |
| Wall s, six fresh | 162.972 | 162.098 | 162.623 |

All 21 matched output IDs, prompt and continuation logit hashes,
prompt pick counts and remote selections. No observed swap or process
storage reads. Five of six fresh continuations improved against both
controls. Median savings were 0.212 and 0.181 ms per transition.
Pooled decode improved 0.58–0.97%, with slightly worse p99 and
prefill. Keep as an optional measurement path. These results do not
establish a new default or predict paired generation throughput.

dec17JoinProf/run.sh profiles the warm English continuation using
`PROFILE_WARM=1` and `profile-extended`. Analyze with
`tools/analyze_small_campaign.py --warm-continuation` against
dec17JoinQA/lanes/long21800. Per step across 511 transitions, kernel
only took 20.64 ms, copy only 3.95 ms, both 0.015 ms and neither
10.06 ms. Of 24,528 post callbacks, 21,070 had no refill. Internal
idle in these callbacks contributed 1.96 ms/transition. The trace
uploaded 50,761,728 and 38,817,792 additional expert bytes relative
to the untraced run. Avoid a causal comparison with the older trace
which also used different attention code.

At fixed kernel and copy durations, 24.60 ms/step is already spent
with at least one device active. Reaching 25 ms would leave about
0.40 ms for all remaining gaps. Even perfect retirement cannot deliver
that. Dense BF16 projection launches accumulated 8.39 ms/step and
the two GPUs overlapped kernel and copy activity for just 0.015 ms.
Measure the dense traffic floor and which refills can begin before
resident projections finish. Kernel durations may overlap one another.

dec17JoinProf/dense-gap.sh replays the SQLite trace read-only. Group
the BF16 grids via `scalar_dense_traffic`. Per transition the eight
projection families read a logical 11,438,991,360 weight bytes. At
1,792 GB/s on one active owner at a time that would take 6.38 ms
versus 8.386 ms measured. This assumes one full read and no cache
benefit. Query/gate, output and head achieved 1,542, 1,507 and 1,645
logical GB/s respectively. These are elapsed-time estimates, not
counter readings. The three together used 6.45 ms.

For each device, intersect post callbacks with that device's staged
expert copies and exact expert linear kernels. Among callbacks with
copies and exactly two projection pairs, compare the earliest copy
start with the first down projection end. Require every copy to
finish by the second gate/up start. Exclude 24 and 36 other callbacks
with copies respectively.

| GPU | Mixed callbacks | Early DMA | Median delay µs | First pair span ms/step |
|---|---:|---:|---:|---:|
| 0 | 2,040 | 0 | 112.19 | 0.273 |
| 1 | 1,695 | 0 | 123.55 | 0.227 |

Even the sum of those resident spans is only 0.50 ms/step before
accounting for device overlap. Investigate the delay preceding first
DMA and whether missing slots can be identified earlier. Simply
overlapping copies with those resident kernels has limited upside.

### What if both expert uploads started together?

In dec17SkewReport/run.sh reanalyze the two English traces and
the earlier short C trace. Use the same command with the respective
untraced reference. For example, from the campaign root:

```bash
python3 -B tools/analyze_small_campaign.py --warm-continuation \
  dec17JoinProf/trial/long21800.sqlite dec17JoinQA/lanes/long21800
```

The new `stripe_skew` field uses the first through last expert DMA
per GPU per post callback. Move the later stripe's first copy up to
the earlier start. Hold each device's durations and internal gaps
fixed. Sum the shortening of the joint envelopes, counting concurrent
time only once. This models removing start skew alone. Competing
host reads, later dependencies or serialization could reduce the gain.
The separate simultaneous column uses the measured intersection of
actual copy intervals, excluding gaps. All prior summary fields
reproduced exactly. Dual counts matched recorded parallel refills.

| Trace | Steps | One GPU missed | Both missed | GPU 1 first | Median GPU 1 lag µs | Simultaneous ms/step | Ideal saving ms/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| dec17SendProf | 511 | 3,122 | 338 | 54 | 293.9 | 0.132 | 0.180 |
| dec17JoinProf | 511 | 3,121 | 337 | 48 | 311.5 | 0.126 | 0.187 |
| dec17ColumnsTraceCode | 127 | 1,892 | 525 | 76 | 82.9 | 1.836 | 0.614 |

The 311 µs lag applies only to the 337 dual refills. Even perfect
alignment recovers about half a percent of this traced English step.
Avoid adding a rendezvous to every layer. The code trace uses a
different build and output length, so compare only within a row.

### Validate MXFP8 scales before each transfer

The host checks that each MXFP8 scale byte lies in [111,119]. The
old unsigned invalid flag caused the host compiler to widen the
input bytes. Reduce the byte minimum and maximum instead, without
caching validation or changing which values are accepted. No new
allocations. No change to weight expansion, CUDA math or Mini.

Raw dec17ByteRange/check.py calls both compiled validators via ctypes
on CPU 16. Compare unaligned ranges with all byte values at first,
middle and last positions. Each timing samples 256 distinct buffers
seven times. Median µs per call, original / trial / trial / original:

| Scale bytes | Original | Trial | Trial | Original |
|---:|---:|---:|---:|---:|
| 331,776 | 33.36 | 9.44 | 9.44 | 33.27 |
| 663,552 | 66.05 | 18.40 | 18.36 | 66.06 |

dec17ByteOperator/operator.sh compiles test/inkling2_small_mx_tc_test.cu
with the same flags as dec17JoinFinish. Offset lengths around vector
boundaries passed every byte at every position. Both GPUs matched the
reference expansion in both banks for all 254 finite codes and nine
exponents. GPU 0 memcheck and initcheck each reported zero errors.

dec17ByteCode/run.sh uses dec17JoinQA with the combined finish
throughout, SCAN_RECYCLE=1, LENGTH=8192, SUITE=corpus and the verified
cktim1 inputs. Switch only the CUDA library from df246e32c749 to
23d36aed506f and back. Check against dec17RecycleSoloCode/after,
allowing for the later 512-row flash grouping. Use the same six fresh
requests and 511 transitions per request after the first generation.

| Metric | Original | Byte reduction | Return |
|---|---:|---:|---:|
| Decode tok/s | 25.05 | 25.12 | 24.92 |
| Prefill tok/s | 912 | 929 | 928 |
| Median TTFT s | 8.972 | 8.866 | 8.899 |
| Pooled ITL p50/p95/p99 ms | 37.00/59.63/81.24 | 36.95/58.66/80.08 | 37.17/59.25/81.91 |
| Expert MiB/transition | 507.48 | 507.46 | 507.48 |
| GPU J/transition | 12.34 | 12.92 | 12.93 |
| Wall s, six fresh | 176.30 | 174.96 | 176.05 |

All 21 matched tokens, both logit hashes, prompt picks and remote
counts. No sampled process swap. Sampled peaks up to 92,160 and
92,728 MiB, peak RSS 374,784,092 KiB. Initial control incurred
1,697,742,848 bytes of fresh process reads in prefill and 86,257,664
in decode. The other arms recorded zero. Only two fresh decodes beat
both controls, though all six beat the return. Retain the simpler
byte-range calculation for its isolated gain. The integrated effect
is too small to separate reliably from run variation.

### Split the vocabulary without splitting a dot product

The scalar trace above spent 1.12 ms on the output matrix. Each
vocabulary row is independent. Test two contiguous ranges with the
existing BF16 kernel and copy the FP32 logits straight into their
final host offsets. No peer access, reduction, compression or device
replica required by the proposed split. The isolated benchmark keeps
both the full and partitioned matrices allocated to alternate controls.

On core-1 under the dual-device guard, dec17HeadOwner0/run.sh uses
the existing GPU 0 head owner as the control. Exclude the earlier
dec17HeadScreen GPU 1 control from this comparison. With MODEL set
to the verified 885d78bfca61 safetensors directory, run:

```bash
/usr/local/cuda-13.5/bin/nvcc -O3 -std=c++20 --fmad=false --Werror all-warnings \
  -gencode arch=compute_120a,code=sm_120a -Icuda -Isrc \
  test/inkling2_small_head_bench.cu cuda/kernels_gemv.cu -o probe
python3 -B - "$MODEL" <<'PY' | taskset -c 16 ./probe
from pathlib import Path
import json,sys,struct
p=Path(sys.argv[1])
k='model.llm.unembed.weight'
name=json.loads((p/'model.safetensors.index.json').read_text())['weight_map'][k]
with (p/name).open('rb') as f:
 n=struct.unpack('<Q',f.read(8))[0]
 t=json.loads(f.read(n))[k]
 a,b=t['data_offsets']
 assert t['dtype']=='BF16' and t['shape']==[201024,4608] and b-a==201024*9216
 f.seek(8+n+a)
 for i in range(0,200058,1024):
  sys.stdout.buffer.write(f.read(min(1024,200058-i)*9216))
PY
```

Replay the same 220 seeded synthetic hidden states for each pass,
excluding 20 warm-ups per pass. Include input uploads, launches,
logit downloads and stream completion. Compare all 200,058 finite
logits byte for byte with the full projection outside the timer.
All 880 split projections matched. Medians across alternating passes:

| Partition | Passes | p50 µs | p95 µs | p99 µs |
|---|---:|---:|---:|---:|
| GPU 0, full | 5 | 1,191.92 | 1,196.46 | 1,200.03 |
| GPU 0 first 100,032 rows, GPU 1 remainder | 4 | 642.86 | 645.27 | 647.85 |

The measured 0.549 ms isolated reduction would move 30.50 to about
31.02 tok/s if every other cost stayed fixed. Moving 100,026 rows to
GPU 1 would also move about 879 MiB of weights from GPU 0. Any
increased refills on GPU 1 count against this gain. Keep this as a
standalone probe pending a matched cache-pressure and generation
comparison. There is no change to the actual model's head placement.

### Split vocabulary in full scalar generations

Test the isolated gain under real cache pressure. Use the opt-in
Small qualification driver in 607fe30, CUDA SHA-256 c9109869e39a,
host 18be31e86bab and the existing decode staging library. The
first 100,032 output rows stay on GPU 0. GPU 1 holds the remaining
100,026. Submit both projections before reading the two disjoint
logit ranges. Keep scalar arithmetic, token order and FP32 KV.
No Mini, provider or public API change.

Under the dual UUID reservation run
`python3 -B test/inkling2_small_cuda_head.py "$CUDA"` directly
and under compute-sanitizer memcheck and initcheck with
`--error-exitcode 55`. All passed in dec17SplitHeadCheck,
including incompatible handles, partial banks and reuse after errors.
Run each panel in separate processes with SPLIT_HEAD=0, 1, 0.
See dec17SplitHeadCode/run.sh for the exact exported environment
and corpus digests. The 8K run predates an extra launcher guard
against combining split mode with TC_VERIFY. Verification was off.

```sh
# With the corresponding panel's environment and a fresh OUT per arm
bash tools/benchmark_small_campaign.sh extended
# From the panel directory with the updated tools and n set to LENGTH
for ref in before after; do
  python3 -B tools/benchmark_small_campaign.py compare-solo-window --split-head \
    "$ref/long$n/generation.json" "lanes/long$n/generation.json"
done
```

Exclude the first request. Pool six changing prompts, 512 output
tokens each, 511 timed transitions per response. Prefill includes
the first prediction. No prefix reuse. ITL percentiles pool all
3,066 transitions. Energy sums both boards over decode.

| Prompt | Head | Prefill tok/s | Median TTFT s | Decode tok/s | ITL p50/p95/p99 ms | Expert MiB/step | J/step | Total s |
|---|---|---:|---:|---:|---|---:|---:|---:|
| 8,192 corpus | GPU 0 | 927 | 8.882 | 25.45 | 36.53/57.41/76.93 | 507.47 | 12.23 | 173.50 |
| 8,192 corpus | Split | 928 | 8.863 | 25.54 | 36.40/57.57/78.04 | 507.56 | 12.79 | 172.99 |
| 8,192 corpus | GPU 0 return | 931 | 8.859 | 25.10 | 36.93/58.49/81.06 | 507.47 | 12.88 | 174.94 |
| 21,800 dev | GPU 0 | 2,131 | 10.159 | 30.58 | 31.54/40.54/48.58 | 147.16 | 12.04 | 161.65 |
| 21,800 dev | Split | 2,019 | 10.505 | 31.12 | 30.98/40.17/47.99 | 147.14 | 11.92 | 163.31 |
| 21,800 dev | GPU 0 return | 2,134 | 10.151 | 30.63 | 31.52/40.34/49.03 | 147.13 | 12.02 | 161.41 |

Raw long panel in dec17SplitHeadLong/run.sh. All 42 requests
matched dec17ByteCode/lanes or dec17JoinQA/lanes respectively on
tokens, both logit digests, prompt picks and remote counts. All
four split comparisons passed. No sampled process swaps or filesystem
inputs. Peak sampled GPU memory across arms was 92,160/92,728 MiB
for corpus and 93,358/94,880 MiB for dev. Maximum RSS 380,778,420 KiB.
First TTFTs were 19.51/19.51/19.46 s and 22.14/22.22/22.15 s.

The split moved 7.4 MiB of expert uploads per step from GPU 0 to
GPU 1 on corpus, 3.6 MiB on dev. Each fresh dev decode beat both
controls by a median 0.456 and 0.536 ms per step respectively.
However, two dev prompts added about 1.6 s each during prefill.
Average prompt uploads rose from 171.64 to 172.48 GiB. This panel
cannot establish the cause of the outliers. The smaller corpus
decode gain over the first control falls inside control variation.
Keep SPLIT_HEAD=1 experimental. Retain the full head on GPU 0 as
the default. Recheck prompt cache pressure before considering a
change in placement.

### Which resident work could use fixed CUDA graphs?

Replay the three Nsight databases from dec17SkewReport with the
same `--warm-continuation` commands. See dec17GraphIdle/run.sh and
Join.json, Send.json and Columns.json. All existing report fields
reproduced exactly. No new GPU runs. Join and Send cover the same
English continuation with different builds. Columns covers C code.

In `graph_shapes`, count a resident layer when neither GPU receives
an expert upload during its post callback. Reset consecutive runs at
each miss, layer ownership change and token boundary. Recover each
device's pick count from the paired gate/up and down projection
grids in ifn_small_exact_expert_linear. Require eight total picks
per layer, including all refill waves. Check the cross-device sum
against the driver's solo_remote counter. Same split means equal
counts at the same layer on adjacent resident steps. Expert identities,
addresses and dependency readiness can still differ.

| Trace | Resident layers | Fully resident steps | Mean resident run | Same split given adjacent hits |
|---|---:|---:|---:|---:|
| Join | 21,070/24,528 | 9/511 | 6.43 | 4,314/18,309 |
| Send | 21,068/24,528 | 9/511 | 6.43 | 4,317/18,310 |
| Columns | 3,679/6,096 | 0/127 | 2.92 | 554/2,407 |

Sum `submit_return_idle_s` over the indicated GPU 0 pick counts
and divide by measured transitions. Count only time with neither
device active between router selection and the first projection,
and between the last projection and ordered reduction. Check the
sum across all nine splits against both resident phase totals.

| Trace | 4 only ms/step | 3–5 | 2–6 | All | Share of resident calls at 2–6 |
|---|---:|---:|---:|---:|---:|
| Join | 0.525 | 1.203 | 1.530 | 1.624 | 93.87% |
| Send | 0.628 | 1.496 | 1.914 | 2.034 | 93.88% |
| Columns | 0.542 | 1.348 | 1.782 | 1.914 | 92.77% |

These are optimistic savings for removing two specific gaps at
fixed device work. Profiling adds overhead. Replay still has to
handle slot selection, cache accounting, stream dependencies and
staged peer transfers. Five count patterns could require many more
graph instances across formats, owners and buffer addresses.

Defer full-step capture. Even 1.53 ms is small relative to the
7.70 ms needed to move the untraced 30.58 tok/s control to 40.
For a bounded experiment, choose the shape after routing, use
indirect slots, keep ordered reduction and fall back on any miss.
Measure the cost of maintaining residency metadata and transferring
route decisions before committing to a new scheduling architecture.

### Scalar resident dispatch with device-generated slot order

Try removing the two small pageable order uploads between the route
and the resident projections. Reuse the sorted route already in the
packed dispatch. One warp per active GPU compacts the local ranks
by expert parity into the existing order buffer. Each rank keeps its
original position in the final ordered sum. Mark active slots in use
before launch so eviction still fences readers. Either device missing
a pick sends both through the original wave path. The route readback,
host residency checks, LRU accounting, expert math, peer traffic and
return protocol remain. This is a step toward device dispatch, not
a fully GPU-resident scheduler.

Use dec17OrderBuild/build.sh, adding only `-DIFN_SMALL_DEVICE_ORDER`
to dec17SplitHeadBuild/build.sh. CUDA SHA-256 prefixes c9109869e39a
and d669372c2684. From dec17OrderShapes/check.sh, run
`python3 -B test/inkling2_small_cuda_ep.py "$trial" --check-parallel`
under both GPU guards, then repeat under memcheck and initcheck.
All passed, including retries, mixed refills, paired histories and
all nine resident partitions on each owner at layers 0 and 40.
For each build, use `--time-parallel` on CPU 16 after 20 warm-ups,
200 measured callbacks per case. Medians across eight scalar cases:

| Resident callback µs | Host | Device | Host return |
|---|---:|---:|---:|
| p50 | 153.58 | 144.48 | 151.89 |
| p95 | 156.67 | 147.88 | 154.36 |

Seven of eight p50 cases improved against both controls. The earlier
dec17OrderQual run before expanding partition coverage improved all
eight. The two-row dispatch still uses the original implementation.

Use dec17OrderLong/run.sh, the dec17SplitHeadLong environment with
SPLIT_HEAD=0 throughout, changing only CUDA for the middle process.
Run `bash tools/benchmark_small_campaign.sh extended` per arm. Full
GPU 0 vocabulary, 21,800 inputs and 512 outputs. Exclude the first
request, pool six fresh requests and 3,066 timed decode transitions.

| Metric | Host | Device | Host return |
|---|---:|---:|---:|
| Prefill tok/s | 2,131 | 2,133 | 2,130 |
| Median TTFT s | 10.138 | 10.096 | 10.154 |
| Decode tok/s | 30.61 | 30.74 | 30.41 |
| ITL p50/p95/p99 ms | 31.59/40.60/48.73 | 31.40/40.39/47.95 | 31.77/40.87/49.02 |
| Expert MiB/transition | 147.14 | 147.14 | 147.14 |
| Board J/transition | 11.96 | 12.01 | 12.09 |
| Total s | 161.54 | 161.07 | 162.23 |

All 21 matched dec17JoinQA/lanes on token IDs, both logit digests,
prompt picks and remote counts. No observed process storage reads
or swap. Peak sampled GPU memory 93,352/94,880 MiB in every arm.
Peak RSS 380,778,108 KiB. Median paired savings were 0.142 and
0.277 ms per transition. Only three of six fresh continuations beat
both controls. Keep the path opt-in for experiments that need device
ordering. The scalar projection and refill costs remain. The small
aggregate gain alone does not justify a default change.

### Ordering spread and mapped route publication

dec17OrderLong was one control/candidate/control sequence. The six
different prompts in each arm share a process and evolving caches.
Each contributes 511 timed transitions. The ranges below describe
prompt variation, not repeatability at fixed input. Compute nearest
rank p99 separately within each prompt for this comparison.

| Ordering | Min / median / max tok/s | Per-prompt p99 min / median / max ms |
|---|---|---|
| Host | 29.40 / 30.39 / 32.52 | 41.32 / 46.80 / 50.46 |
| Device | 29.70 / 30.57 / 32.44 | 41.06 / 46.08 / 51.00 |
| Host return | 29.72 / 30.31 / 31.64 | 43.26 / 47.65 / 50.99 |

Compared with the midpoint of each prompt's controls, rate improved
on six of six and p99 on four of six. Median differences were +0.215
tok/s and −1.288 ms. Fixed process order and a single candidate arm
leave drift unresolved. The pooled p99 change cannot be attributed
to CPU scheduling from this evidence.

#### Remove the separate scalar route copy

The selection kernel already writes the ordered IDs, coefficients
and missing mask to the dispatch packet. In dec17MapRouteBuild/build.sh
add `-DIFN_SMALL_MAPPED_ROUTE` to dec17OrderBuild, CUDA SHA-256
prefix 1ba5ab88fa30. Mirror those same fields into one mapped host
route per enabled workspace (68 bytes requested, allocation granularity
can be larger). Consume it only after successful stream synchronization.
The host still makes all eviction decisions. Destruction drains the
stream before releasing the mirror. No polling, precision change or
cross-device mapping. Paired and prefill paths retain explicit copies.

Repeat the dec17OrderShapes checks via dec17MapRouteQual/check.sh.
Both sanitizer runs passed. Median of eight scalar p50 values in µs
was 143.22 / 134.77 / 144.95. All eight beat both controls. In
dec17MapRouteLong/run.sh both builds additionally passed the per-rank
owner missing-mask assertions across all nine partitions. Use the
dec17OrderLong panel with d669372c2684 / 1ba5ab88fa30 / d669372c2684.

| Metric | Device order | Plus mapped | Device order return |
|---|---:|---:|---:|
| Fresh prefill tok/s | 2,120 | 2,128 | 2,134 |
| Median TTFT s | 10.224 | 10.180 | 10.142 |
| Fresh decode tok/s | 30.58 | 30.85 | 30.80 |
| ITL p50/p95/p99 ms | 31.58/40.65/48.97 | 31.16/41.11/49.17 | 31.34/40.35/48.34 |
| Expert MiB/transition | 147.14 | 147.13 | 147.13 |
| Board J/transition | 11.98 | 11.99 | 11.99 |
| Total s | 161.95 | 160.85 | 160.83 |

All 21 matched archived tokens, logit digests, prompt picks and
remote counts. No observed process storage reads or swap. Peak RSS
380,778,728 KiB, peak GPU usage 93,352/94,880 MiB. Four fresh decode
rates beat both controls. Keep the experiment opt-in. The p99
regression and essentially equal total time to the return control
argue against default enablement.

#### Matched timeline

dec17MapRouteProf/run.sh runs `PROFILE_WARM=1 bash tools/benchmark_small_campaign.sh profile-extended`
and `tools/analyze_small_campaign.py --warm-continuation` against
dec17MapRouteLong/lanes/long21800. Original, control and candidate
refer to c9109869e39a, d669372c2684 and 1ba5ab88fa30 respectively.
One warm English continuation per build. All 511 transitions and
24,528 post callbacks per trace reconciled. Use unprofiled panels
for throughput. Times below are ms per traced transition.

| Device union | Host order | Device order | Plus mapped |
|---|---:|---:|---:|
| Kernels only | 20.641 | 20.651 | 20.632 |
| Copies only | 3.991 | 3.970 | 3.947 |
| Both | 0.015 | 0.002 | 0.002 |
| Neither | 9.993 | 9.973 | 9.492 |
| Total | 34.640 | 34.596 | 34.073 |

From selection kernel start to the first leg of the packed peer
send, cumulative time was 0.986 / 0.988 / 0.536 ms per step. The
number of explicit 68-byte device-to-host copies fell from 24,528
to zero. Mapped stores still traverse PCIe. The stream synchronize
count stayed near 265 per token. Kernel launches increased from
1,334 to 1,416 with device order. On the device-order control,
5.85 ms of GPU idle fell outside measured CUDA runtime calls,
2.32 ms during asynchronous copies and 0.80 ms during kernel launch
calls. These are associations, not causal CPU scheduling measurements.

One request, layers 0–23 and 24–47 on successive owners. Experts
are striped by ID parity. With peer mapping disabled CUDA stages
the peer copy through two legs, and the owner combines returned
rows in rank order. No NCCL all-reduce. Each trace carried 4.272 MiB
logical peer payload per step. Summing both legs with srcKind and
dstKind equal to 2 gives about 0.29 ms/step. Expert H2D was
160.28 / 160.34 / 160.34 MiB per step. Kernel execution on both
GPUs overlapped for 2.45 / 2.51 / 2.53 ms per step. Dense BF16,
expert linear and attention value products accumulated about 8.39,
7.42 and 3.77 ms per step. These durations overlap the union above.
Physical DRAM reads remain unmeasured with restricted counters.
Prioritize reducing the number of serialized host decisions and
increasing actual dual-device overlap over optimizing transfer of
the small peer payload alone.

### Run the attention gate on the other GPU?

**Decision, 17 December.** Reject both placements for integration.
The gate projection overlaps useful work, but duplicating weights
displaces experts. Changing placement instead introduces a visible
pause between the first two tokens. Keep the existing owner path.
All experimental sources and commands remain under the raw campaign
root. Start from 9c6fa0f with dec17MapRouteBuild/nv.so (1ba5ab88fa30)
as the control. No Mini changes.

The gate and query both consume inputs[0] in ifn_small_attention_run,
including dynamic layers with different key and value inputs. One
6144 × 4608 BF16 gate per layer means 54 MiB each, 1,296 MiB per
24-layer stage. At the previously measured 1,542 logical GB/s,
hiding all 48 GEMVs could save about 1.76 ms/step before contention
and transport. Preserve FP32 outputs, the existing projection kernel,
KV, convolution and all reductions. Send a second 18 KiB input from
host memory, project on a nonblocking peer stream while the owner
processes K/V and Q, and return 24 KiB before attention consumes it.

Use the archived build.sh in each directory with IFN_SMALL_PEER_GATE.
Under the same two UUID guards, each qualification run.sh invokes
its matching test/inkling2_small_gate_compare.py with MODEL, control
and candidate paths. Use actual checkpoint weights for all 48 layers
and deterministic synthetic normalized-input substitutes (uniform
samples in [−1, 1], seed 23). Compare every output byte with the
first control, including dynamic inputs, history and repeated lane
creation. Alternate five passes starting and ending on control.
Exclude 16 positions per pass then measure 100 × 24 calls per owner.
Repeat a short fixture under Compute Sanitizer memcheck and initcheck.
All three final fixtures passed with zero reported errors.

| Build / qualification | Library SHA-256 prefix | Return | Typical owner p50 µs |
|---|---|---|---:|
| dec17GateBuild / dec17GateQual | aee4d634653a | Peer stream sync then peer copy | 183–184 |
| dec17GateEventBuild / dec17GateEventQual | a6c15cba4f23 | Pinned row and cross-device event | 170 |
| dec17GateMoveBuild2 / dec17GateMoveQual2 | 1baaee053f1c | Event, single weight copy | 170–171 |
| Control | 1ba5ab88fa30 | Local | 188–190 |

The initial phase-switch build lacked a visible symbol. The rebuilt
library passed the explicit SHA-256 and export checks in the second
qualification script after a quoting error in its build wrapper.
The fixture repeats valid placement calls, rejects an invalid placement
and checks local-to-remote transitions. The event variants use a 24 KiB
pinned return per owner. The owner waits on the event before uploading
the gate result. Drain outstanding peer operations on failure.

#### Full generation

Run the respective dec17GateEventLong and dec17GateMoveLong scripts
with the same seven 21,800-token development prompts and 512 outputs
as dec17MapRouteLong. Each panel changes only the CUDA build between
arms. The second panel uses its own archived test/inkling2_small_text.py
(e93acf037fcdfd14), which calls the phase switch on both banks when
available. Release previous weights before lazily filling the new
placement. Charge both transitions to TTFT and the first decode gap.
Include every interval in throughput. Compare within each panel.

| Placement | Prefill tok/s | Decode tok/s | Median first gap ms | Pooled p99 ms | Expert MiB/step | GPU J/step | Six fresh requests s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Local | 2,123 | 31.09 | 61.98 | 47.20 | 147.15 | 11.64 | 160.215 |
| Duplicate | 2,082 | 31.21 | 66.17 | 48.78 | 158.14 | 11.92 | 161.069 |
| Local return | 2,124 | 31.11 | 62.07 | 48.18 | 147.12 | 11.91 | 160.121 |
| Local | 2,134 | 31.14 | 62.71 | 47.88 | 147.14 | 11.77 | 159.750 |
| Move | 2,101 | 31.40 | 183.11 | 47.49 | 147.26 | 11.94 | 159.901 |
| Local return | 2,132 | 30.97 | 62.93 | 47.74 | 147.15 | 11.95 | 160.361 |

All 42 generations matched archived token IDs, both logit digests,
prompt picks and remote counts. No observed process storage reads or
swap. Maximum RSS 380,782,860 KiB. Sampled GPU peaks in MiB were
93,358/94,868 with duplication and 92,052/93,582 with relocation.
The reserve constrains expert residency, so peak usage alone hides
the cache cost. Median fresh TTFT rose from 10.17 to 10.50 s with
duplication and from 10.14 to 10.35 s with relocation.

Excluding the first interval would put relocation at 31.70 tok/s.
Every fresh request waited 176–204 ms for its second token. This
happens once in 511 intervals, so even pooled p99 misses it. Replay
dec17GateReport/run.sh to verify the new solo_phase first interval
median and maximum against all six arms. Future work should target
parallelism that leaves weight placement stable across phases.

### What makes the slowest decode steps expensive?

Replay dec17StepTail/run.sh on the three dec17MapRouteProf databases.
The new step_tail report leaves every previous field unchanged. For
each 511-step English trace rank whole scalar NVTX ranges by duration.
Take the longest 26 (ceiling of 5%, earlier steps win ties). Exclude
inter-step gaps. Reconcile expert bytes with the full trace and reject
activity between steps. Average each group separately. The groups may
contain different token positions across builds.

| Order | Group | Step ms | Expert MiB | Expert DMA outside kernels ms | Neither GPU busy ms |
|---|---|---:|---:|---:|---:|
| Host | Slowest 26 | 46.94 | 512.47 | 10.66 | 14.77 |
| Host | Other 485 | 33.98 | 141.40 | 3.03 | 9.73 |
| Device | Slowest 26 | 46.59 | 505.13 | 10.49 | 14.60 |
| Device | Other 485 | 33.95 | 141.86 | 3.03 | 9.72 |
| Device plus mapped | Slowest 26 | 46.05 | 513.02 | 10.62 | 13.98 |
| Device plus mapped | Other 485 | 33.43 | 141.44 | 3.03 | 9.25 |

On the device-order trace, 7.46 ms of the 12.64 ms difference
occurred during expert uploads with no concurrent kernel on either
GPU. Another 4.88 ms occurred with neither kernels nor copies on
either device. These disjoint intervals account for 98% of the
difference. Other transfers can overlap expert DMA. Treat this as
time attribution only. The comparison cannot show that eliminating
a transfer would save its full duration, or that OS scheduling
caused the idle time. Prioritize reducing exposed expert refills and
the waiting around them. Preserve the measured cache capacity when
testing overlap. Keep device ordering experimental.

### Reverse the ordering experiment

Repeat dec17OrderLong in reverse, device / host / device. The first
wrapper stopped before inference because the current projection
source differed from the archived one. dec17OrderReverse2/run.sh
restores the original scratch source, checks both archived library
hashes and reverses only the arm selection in the old launch script.
Same seven prompts per process, one warm-up then six fresh requests
with 21,800 inputs and 512 outputs. Use solo_rotation on each
{before,lanes,after}/long21800/generation.json. The two panels ran
at different times. Low-priority CPU trace replay on CPU 68 overlapped
part of the first reverse arm.

| Panel and order | Decode tok/s | Pooled p99 ms | Prefill tok/s | Six requests s |
|---|---:|---:|---:|---:|
| Original host | 30.608 | 48.73 | 2,131 | 161.54 |
| Original device | 30.736 | 47.95 | 2,133 | 161.07 |
| Original host | 30.408 | 49.02 | 2,130 | 162.23 |
| Reverse device | 30.753 | 48.16 | 2,131 | 161.08 |
| Reverse host | 30.381 | 48.37 | 2,123 | 162.52 |
| Reverse device | 30.866 | 48.08 | 2,129 | 160.78 |

Device minus host using the midpoint of the two outer arms gave
+0.228 and +0.428 tok/s, −0.927 and −0.249 ms p99. Across the
three processes per build, median rate improved 30.408 → 30.753
(+1.13%) and median pooled p99 fell 48.73 → 48.08 ms. Taking
per-prompt medians across the three processes per build improved
rate on 6/6 and nearest-rank p99 on 5/6. These are repeated prompts
in the same order within each process. The 9,198 intervals per build
are correlated. This supports a small effect on this rotation, with
no claim of statistical significance or generalization to holdouts.

All 42 generations matched archived token IDs, both logit digests,
prompt picks and remote counts. No observed swaps or fresh process
storage reads. Fresh expert traffic 147.13–147.15 MiB/transition.
Reverse peak RSS 380,780,300 KiB, sampled GPU peaks 93,352/94,880
MiB. Both cards returned to idle. No service state changes.

### Can resident work cover scalar refills?

Use dec17OverlapBound/repeat.sh against the archived Nsight databases.
The initial run.sh assumed a single late wave. The delayed schedule
can launch one completed refill with the next transfer in flight.
The replay therefore consumes pairs of projection grids from the end
of each device's callback until their pick count exactly matches the
uploaded bytes divided by that layer's expert size. Require eight
total picks across devices. The remaining leading pair on each GPU,
if present, is the resident wave. Include the gap between its first
and last kernels, favoring overlap. Preserve each pair's duration.

Within each post callback take the union across devices separately
for expert DMA and resident waves. Count their current intersection
once. Additional overlap is at most the smaller union less the
intersection, assuming fixed concurrent execution within each union
and arbitrary placement of one against the other. Sum over callbacks
with uploads and divide by **all** transitions. Units are ms/step.

| Trace | Refill callbacks | Resident wave | DMA | Overlap | Additional |
|---|---:|---:|---:|---:|---:|
| MapRouteProf original | 3,458 | 0.632 | 3.415 | <0.001 | 0.632 |
| MapRouteProf control | 3,459 | 0.634 | 3.412 | <0.001 | 0.633 |
| MapRouteProf candidate | 3,459 | 0.633 | 3.420 | <0.001 | 0.632 |
| ColumnsTraceCode | 2,417 | 1.722 | 12.617 | 0 | 1.722 |
| DelayQA | 2,417 | 2.470 | 12.239 | 1.218 | 1.251 |

The English traces contain 511 steps each. The two older code
traces contain 127 each. Scheduling changes the observed durations.
Do not interpret the last column as a speedup or a bound on changing
the layer dependencies. Even ideal same-layer overlap covers little
of the roughly 7.5 ms/step needed to reach 40 tok/s on English.
Keep the immediate-launch control.

### Would previous routes predict the missing experts?

Replay dec17Lookback/run.sh using the two commands under “Where
striped solo decode traffic comes from” with --causes --solo.
All previously recorded fields matched dec17StripeAnalyzeLong and
dec17StripeAnalyzeCode on all 14 requests. Exclude startup from each.
Use only earlier decode steps in the same request. The input to
step i is tokens[i]. Compare each layer's actual fills with the
same layer's selections one step earlier and at the last occurrence
of that input token. Union predictions before counting shared bytes.
Treat all wrong guesses as free and all correct guesses as timely.

| Six fresh requests × 511 steps | Actual MiB/step | Previous | Same token | Either | Coverage |
|---|---:|---:|---:|---:|---:|
| Rotation 21.8K | 147.153 | 0.089 | 0.982 | 1.071 | 0.73% |
| Repository 8K | 507.487 | 10.206 | 21.387 | 31.322 | 6.17% |

Frequent repeat selections can already be resident. Counting those
as predictable traffic would overstate what speculative copies can
save. Reject these two predictors for the runtime. These are byte
coverage estimates at recorded placement, without prompt history,
eviction feedback or an assumption of equal transfer latency.

### Stable attention gate placement on two GPUs

**Keep as a Small qualification option only.** The previous experiment
moved 48 gates between phases, adding ~120 ms before the second
token. Instead retain each BF16 gate on the opposite device from
its layer owner. Populate the peer on the first prefill. Reuse the
owner's existing 54 MiB transient matrix for one layer across prompt
windows. This requires immutable retained constants, so no transient
filter can overwrite that matrix. A fresh layer-major pass stages
2,592 MiB of local gate weights. This traffic is separate from the
expert counters. Decode requires no weight relocation.

Compile test/inkling2_small_cuda_attention.cu with IFN_SMALL_PEER_GATE
only in an exclusive two-GPU test process with logical GPUs 0 and 1.
Use retained constants and one scalar history with layers 0–23 on
GPU 0, 24–47 on GPU 1. The peer computes the scalar gate concurrently
with local projections. Use the same event, 24 KiB pinned return per
bank and ordered owner consumption described above. No peer mapping.
Keep the local projection for temporal rows and pair calls. Multi-lane
execution and MTP are unqualified with this option.

On rtx-85b4 use dec17GateStableBuild/build.sh (library dd5959b1d161)
and dec17GateStableQual/run.sh. Control 1ba5ab88fa30. The final source
adds comments and braces. dec17GateFinalBuild rebuilds both variants
(local 00fb3336f5ce, peer 4929630d0ad6). The peer build matches the
timed candidate on the ELF .text section (28727ba106a1) and cuobjdump
SASS instruction lines (62bc784e2e9a). Full generation timings below
use the earlier binaries. dec17GateFinalQual/run.sh checked the new
local build against the old one in short mode and repeated the full
operator fixture and short memcheck and initcheck against the new
peer build. Zero reported errors. With both UUID guards applied:

```bash
taskset -c 16 python3 -B test/inkling2_small_gate_compare.py "$MODEL" "$LOCAL" "$PEER"
```

The fixture uses the same weights and inputs as the earlier gate test.
First issue two consecutive temporal calls per layer, then scalar
calls in token order. Compare all output bytes across the two builds
and successive lanes. Median scalar call time fell from about 189
to 170 µs. No change to Mini, the public provider or the default
placement.

#### End-to-end crossover

Run dec17GateStableLong/run.sh (development rotation, local/peer/local)
and dec17GateStableCode/run.sh (repository, peer/local/peer).
Both invoke the extended campaign with the previous mapped route
settings, seven requests per process and 512 outputs. The code
panel uses SUITE=corpus LENGTH=8192 SCAN_RECYCLE=1. Exclude startup.
Use dec17GateStableReport/run.sh to reproduce the comparison for
each panel, including both earlier failed strategies. Pass three
distinct reports in chronological order. Confirm the library hashes
in session.log separately because the settings JSON omits them.

```bash
python3 -B tools/benchmark_small_campaign.py compare-solo-crossover --matched \
  "$panel"/{before,lanes,after}/long"$n"/generation.json
```

| Panel / placement | Prefill tok/s | Decode tok/s | First gap median ms | p99 ms | Expert MiB/step | GPU J/step | Six requests s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 21,800 local | 2,124 | 31.10 | 62.29 | 47.75 | 147.14 | 11.54 | 160.158 |
| 21,800 peer | 2,106 | 31.67 | 63.31 | 47.07 | 147.16 | 11.84 | 158.946 |
| 21,800 local | 2,130 | 31.15 | 62.63 | 49.05 | 147.13 | 11.95 | 159.826 |
| 8,192 peer | 917 | 25.80 | 168.90 | 78.59 | 507.45 | 12.65 | 172.439 |
| 8,192 local | 929 | 25.37 | 170.89 | 79.79 | 507.48 | 12.89 | 173.758 |
| 8,192 peer | 916 | 25.80 | 169.86 | 78.34 | 507.45 | 12.82 | 172.501 |

Across both panels all 42 generations matched archived tokens,
prefill and decode logit hashes, prompt picks and remote counts.
No observed swap or fresh storage reads. Sampled peaks 93,352 and
94,880 MiB, maximum RSS 380,780,948 KiB. No extra permanent gate
matrix per layer. Decode won every matched fresh comparison.
The 21,800 peer arm had a 96.64 ms maximum interval versus 78.24
and 80.96 ms, so the p99 improvement did not cover every outlier.

Count first output at prefill completion, then all 511 intervals.
The average elapsed time curve stayed ahead of both alternatives
from output 233 on the long rotation and 198 on code. Individually
4/6 and 5/6 requests respectively finished sooner against both
comparisons. Earlier duplication and phase switching never achieved
a sustained mean lead against both controls. Stable placement gained
~1.7% in decode but traded away ~1% of prefill. Six-request elapsed
time improved under 1% in each panel. One reversal per workload
does not qualify a default or a length-based serving policy. Retain
the local control for shorter responses and subsequent experiments.

### Split global attention by KV head?

**Reject history replication for this schedule.** Each global layer
has eight KV heads and 48 query heads. A 4+4 split leaves the causal
FP32 accumulation unchanged. If all the previously observed 602 µs
of global attention at 21,800 positions scaled perfectly, eight
layers could save about 2.4 ms per step before communication. The
actual half-grid measurements rule out that estimate here.

Use dec17SplitAttentionChurn/run.sh and build.sh on rtx-85b4.
Compile test/inkling2_small_head_split.cu in place of
test/inkling2_small_attention_bench.cu in dec17GqaBuild/gqa.sh,
changing -o gqa to -o split. Binary d469f0583525. Reserve and guard
both devices in the campaign UUID order. Leave peer mapping disabled.

```bash
taskset -c 16 ./split >regular.log
taskset -c 16 ./split churn >churn.log
for tool in memcheck initcheck; do
  /usr/local/cuda-13.5/bin/compute-sanitizer --tool "$tool" --error-exitcode 55 ./split short
done
```

Use synthetic FP32 histories, one global query and capacity 32,768.
Mode 0 executes all heads on the owner. Mode 1 executes just the
first half for a compute diagnostic. Mode 2 sends the clipped query,
relative vector, sink, gate, current K and V for the second half
to the peer in six copies. Both devices launch the existing Small
score, normalization and value kernels. Return the peer half to
the owner before stopping the host timer. The output projection
and weight reads for Q/K/V are outside this experiment. Every
launch uses the same full clipping pass. Rotate modes after four
warm-ups per mode. Compare each produced byte with the original
unsplit prompt-attention entry point, including the 8,192/8,193
boundary and 21,801 tail. Both sanitizer checks passed on 21,801
in both directions. All 2,016 timed output checks passed.

Times are median µs over 24 samples per cell, GPU 0 / GPU 1 owner.
Regular repeatedly uses the same data. Churn touches 256 MiB of
unrelated floats per card before each timed call. This tests
sensitivity to locality without assuming a specific cache hit rate.

| Positions | Full regular | Split regular | Full churn | Half churn | Split churn |
|---|---:|---:|---:|---:|---:|
| 1,024 | 35/35 | 89/88 | 58/57 | 53/52 | 130/130 |
| 8,192 | 174/174 | 214/214 | 253/251 | 237/234 | 315/317 |
| 16,384 | 389/384 | 371/367 | 512/509 | 442/440 | 520/520 |
| 21,800 | 581/581 | 472/472 | 646/643 | 583/582 | 661/649 |
| 32,768 | 1,480/1,480 | 1,399/1,392 | 1,541/1,536 | 1,493/1,490 | 1,573/1,571 |

The earlier dec17SplitAttention regular-only probe gave the same
direction. At 21,800 the repeated-data gain disappears with churn.
At 32,768 even regular p95 rose from 1,485/1,483 to 1,525/1,529 µs.
At 21,800, per-step logical traffic per global layer is 30,304 B
out and 12,288 B back. The separate history timer measured about
4.1 ms per layer to copy 21,799 rows of two full-stride banks
before the first query. A resident full-stride replica for four
remote global layers would add 1 GiB per GPU at capacity 32,768.
The fixture reuses one pair of banks across cases. No end-to-end
generation rate is inferred from this screen.

**Value stride control.** dec17Stride/run.sh generates two copies
of the scalar value kernel with only the source addressing changed.
Repack FP32 values by KV head or by 32-channel group, preserving
the serial sums. Compare output bytes for every invocation. Use
three warm-ups and 16 CUDA event timings per configuration, excluding
repacking. With repeated data on GPU 0 at 21,800, the original
4,096-byte stride, 512-byte stride, 128-byte stride and original
return all took 248 µs. At 30,720 the medians were 346, 499, 507
and 346 µs. GPU 1 showed the same regression. Keep the existing
layout. Changing stride alone did not remove the long-context cliff.

### How much of scalar decode is the qualification harness?

At fd5fab4, use the mapped-route control, full vocabulary head and
one independent history. Raw scripts under the campaign root are
`dec17HostShare/run.sh` (monotonic timestamps), `dec17HostMarkers/run.sh`
(Nsight) and `dec17MappedBackQual/check.sh` (return path screen).
Keep these measurements separate.

**Untraced.** The six fresh 21,800-token prompts yielded 3,066
transitions. In `dec17HostShare/timing.json` mean time per transition
was 32.234 ms. Embedding lookup and argument preparation took 0.006 ms,
the native step including callbacks 31.715 ms, full-logit SHA-256
0.378 ms, checked greedy selection 0.107 ms and the balance 0.029 ms.
All seven generations including cold matched the control's tokens,
both digests, picks and remote counts. A separate CPU build overlapped
part of this diagnostic. Even eliminating the entire checksum cost at
fixed other times would move 31.02 to only 31.39 tok/s. Keep hashing.

**Traced.** To reproduce, apply the marker patch in a disposable copy
before the warm profile, in place of the marker insertion in
`dec17HostMarkers/run.sh`. Use that script's environment and guard.

```sh
git apply docs/performance/small-decode/costs.patch
PROFILE_WARM=1 bash tools/benchmark_small_campaign.sh profile-extended
python3 -B tools/analyze_small_campaign.py --warm-continuation \
  "$OUT/long21800.sqlite" ../dec17MapRouteLong/lanes/long21800 > costs.json
```

The marked text driver has SHA-256
`37f183a97fd1a06b686670a3c558bf76ac7b825d41f8aed80fc4f1e2f8cc082a`.
The optional `stripe_costs` field uses the union of both GPUs' recorded
activity. Classify each post callback by expert DMA anywhere in that
callback. Divide summed milliseconds by all 511 English transitions.
Idle means neither GPU had recorded work. Intervals include waits and
instrumentation. Their durations do not predict savings from removing
the corresponding host instructions.

| Region | Calls | Wall ms/step | Idle ms/step |
|---|---:|---:|---:|
| Resident dispatch | 21,069 | 2.280 | 1.005 |
| Resident cache bookkeeping | 21,069 | 0.858 | 0.020 |
| Resident join and finish | 21,069 | 4.080 | 1.058 |
| Upload dispatch | 3,459 | 0.402 | 0.175 |
| Upload cache work including refill waits | 3,459 | 5.263 | 1.327 |
| Upload join and finish | 3,459 | 0.541 | 0.282 |
| Hash | 511 | 0.380 | 0.380 |
| Greedy | 511 | 0.110 | 0.110 |
| Outside these markers | — | 20.241 | 5.176 |
| Entire trace | 511 | 34.154 | 9.533 |

Only 0.020 ms/step of resident cache work was exposed. Focus on the
submission and completion boundaries and the refill path. The balance
also includes other model work and gaps between steps.

**Mapped return screen.** In dec17MappedBackBuild, let the peer gather
ordered rows and the slot trailer into a portable mapped host buffer,
synchronize its stream, then let the owner unpack directly. This adds
147,488 pinned bytes per workspace. The isolated candidate passed
`--check-parallel`, memcheck and initcheck. Pin `--time-parallel` to
CPU 16 with 20 warm-ups and 200 measured calls per case. Across eight
cases per shape, median of case medians in µs for control / mapped /
control was 132.66 / 134.19 / 138.18 for one row and
216.49 / 212.44 / 208.74 for two. Mapped beat both controls in only
2/8 and 4/8 respectively. Reject the extra pinned allocation and
lifecycle complexity. No end-to-end speedup inferred.

### Scalar depth scoring across decoder layers

The marked English trace put 1.663 ms/step between layer entry and
the attention callback and 1.395 between attention and the post
callback. Both GPUs were idle throughout these intervals. They
include the CPU residual preparation and callback overhead. The
first interval had a median of 22.5 µs at layer 1 and 33.6 µs at
layer 46. Layers 5 and 47 each prepare three attention inputs and
took 64.1 and 97.4 µs. Even a free implementation of both gaps
would leave 31.10 ms on this instrumented trace.

**CPU screen.** Keep all FP32 sums in their original channel order.
Fuse query decoding and validation with scoring. Specialize the
one through nine simultaneous depth scores by count, retaining one
accumulator per state. The scratch variant uses little-endian FP32
loads on core-1. It is specific to this experiment. Keep portable
decoding and the shared Mini math source unchanged.

Starting at c346388 use dec17RowDots/run.sh and dec17RowNamed/run.sh
under the raw root. The fixture from dec17SharedLive/test/live.c
covers all 48 layers under four combinations of depth queries and
dynamic taps, plus malformed final queries and nonfinite residuals.
The timed synthetic loop exercises three queries every third layer
rather than the checkpoint's every sixth. It excludes MLP input
preparation. Compare complete output buffers, including padding.
Both candidates matched. ASan and UBSan passed.

Use dec17RowNamed/repeat.sh on logical CPU 16. Rotate four arms
over 12 rounds. Each observation takes the median of ten CPU-time
samples of 32 sweeps after two warm-ups. Units are ms per sweep.

| Score implementation | Min | Median | Max | Wins against control |
|---|---:|---:|---:|---:|
| depth4.patch | 1.803 | 1.805 | 2.221 | — |
| Indexed scores | 2.068 | 2.074 | 2.077 | 1/12 |
| Named accumulators | 1.488 | 1.492 | 1.822 | 12/12 |
| Named, SLP vectorization disabled | 1.653 | 1.659 | 2.121 | 12/12 |

The indexed loop generated memory operands for scalar adds. The named
version used packed multiply and add instructions across independent
outputs. Reject indexed scoring. Test the named variant against both
full-generation controls before drawing throughput conclusions.

**Full generation.** Use dec17RowNamedLong/run.sh for the isolated
control / trial / control sequence. Recreate the generated test source
in a disposable c346388 checkout. The command below uses the raw
campaign root as RAW. Leave the input file intact.

```bash
python3 -B docs/performance/small-decode/row-dots.py \
  <test/inkling2_small_text.c >test/row-dots.c
sha256sum test/row-dots.c
cp "$RAW/dec17GreedyCheck/"{decoder_exp.c,frame.so,small-avx2.o} .
sed 's/-O2 /-O2 -DIFN_SMALL_ROW_DOTS /;s|test/inkling2_small_text.c|test/row-dots.c|' \
  "$RAW/dec17GreedyCheck/host.sh" >candidate.sh
ORIGIN='$ORIGIN' bash candidate.sh
```

The generated source hashes to ea1cd87b9203. The actual build used
the original filename and produced host 893193a77653. Controls used
18be31e86bab. Keep CUDA 1ba5ab88fa30, frame 13cfc148c31d and stage
f8145faad052 fixed. Use 21,800 prompt tokens, 512 generated tokens,
the development rotation and a single history. Report fresh throughput
over 3,066 transitions, including each first interval. Exclude the
initial cold C request. Compare against dec17JoinQA/lanes and run
`compare-solo-crossover --matched` on all three reports.

| Arm | Cold decode | Fresh decode | Prefill | ITL p50/p95/p99 ms | GPU J/step | Rotation s |
|---|---:|---:|---:|---:|---:|---:|
| Control | 28.26 | 31.002 | 2,127 | 31.12/40.10/47.90 | 11.54 | 160.388 |
| Named | 28.54 | 31.461 | 2,132 | 30.68/39.38/47.86 | 11.93 | 158.813 |
| Return | 28.25 | 31.165 | 2,132 | 31.01/39.90/47.60 | 11.94 | 159.741 |

Rates in tok/s. The candidate improved each of the six fresh prompts
against both controls. Median paired savings were 0.477 and 0.324 ms
per transition. Aggregate rate improved 1.21% relative to the midpoint.
One rotation per process limits confidence. No credible p99 or energy
improvement. The candidate used 147.15 MiB of expert uploads per
step versus 147.12 and 147.14. Sampled peaks were 93,352/94,880 MiB
and process RSS reached 380,784,664 KiB, within 2 MiB of the return.
Zero swap and process filesystem inputs. All 21 generations matched
archived token IDs, both full logit digests, prefill pick counts and
remote counts. See dec17RowNamedLong/matched.json.

Keep the generator as an experiment. A second workload, portability
review and a compact implementation would be needed before adopting
it. No stacking of its gain with the peer gate result is assumed.
Both GPUs returned to idle and the service state stayed unchanged.

### How much would balancing resident experts buy?

Replay dec17ResidentBalance/run.sh with the current
`tools/analyze_small_campaign.py --warm-continuation`. The inputs are
dec17HostMarkers/trial and dec17MapRouteProf/control against
dec17MapRouteLong/lanes/long21800, and dec17ColumnsTraceCode/trial
against dec17ColumnsTraceCode/plain/long8192. All previously recorded
fields from trial-check.json, base-check.json and dec17GraphIdle/Columns.json
respectively reproduced. No additional inference was needed.

Use `graph_shapes.balance`. For each post without expert DMA take
each active card's first gate/up launch start through down completion,
including activation and any intervening gap. Reject overlap of
dependent projections on one device. The observed envelope runs from
the earliest start to the latest finish. Aligning starts at fixed
durations gives the longer of the two spans. Perfectly divisible work
at fixed total card time gives half their sum, including zero on an
unused card. These are alternative scenarios. They exclude dispatch,
return, all refill callbacks and the cost of changing placement.

For an empirical comparison use the mean observed envelope for 4:4
routes in each layer times that layer's resident call count. Subtract
from its observed total, retaining negative differences. Skip layers
without a balanced sample and report coverage. Device clocks, route
identity and cache locality may differ between selections. This
comparison estimates sensitivity and cannot establish causation.

| Trace | Matched / resident | Observed | Aligned | Divisible | Observed less matched 4:4 |
|---|---:|---:|---:|---:|---:|
| Marked English | 21,069/21,069 | 4.275 | 3.965 | 3.244 | 0.396 |
| English control | 21,069/21,069 | 4.280 | 3.961 | 3.242 | 0.394 |
| C | 3,679/3,679 | 3.102 | 2.814 | 2.284 | 0.291 |

Milliseconds per transition over 511, 511 and 127 transitions, including
those with refills. The two English profiles use the same continuation.
Even the divisible scenario saves only 1.04 ms in the control. Replicating
experts to force a balanced split would consume cache space and risk
extra misses. Do not trade residency for balance on this evidence.

### STATUS · 17 December, 18:31 CET

On the fresh 21,800 development rotation the best recent single
arm was the peer attention gate at 31.67 tok/s versus its 31.10 and
31.15 local controls. Reaching 40 needs another 6.58 ms per transition.
Holding all measured kernel and copy durations fixed on the marked
English trace, deleting all idle time gives 40.62 tok/s. That extreme
assumption is specific to the profiled timeline. There is little
room to reach the goal with launch changes alone. The 2,344 tok/s
prefill reference remains a separate configuration.

1. Test the interaction of peer gates and independent depth scores on
   fresh prose and code. Low engineering cost. Their isolated savings
   total about 0.94 ms against local controls, before interaction.
2. Evaluate a layer-wide schedule that overlaps independent dense work
   and reduces the host boundaries together. High engineering cost.
   Preserve the exact path and measure dual-card traffic before changing
   ownership. Return the design for review.
3. For wider cohorts prioritize avoiding expert reloads over evening out
   resident work. High engineering cost. The four-pair FIFO screen
   uploaded about 1.61 GiB per useful token across the two cards.
   Even ideal concurrent transfer at 107.1 GiB/s limits that mix to
   about 66 tok/s before compute. Reaching 120 requires under 0.893
   GiB per token at that bandwidth.

Only qualification tools changed. No provider, Mini or default Small
execution changes. No new serving, speculation or soak qualification.

### Peer gate with independent residual scores · 18:54 CET

Reproduce with dec17PeerRowLong/run.sh and dec17PeerRowCode/run.sh
under the raw root. As in dec17RowNamedLong, vary only HOST within
each panel. Hold the peer gate build dd5959b1d161 fixed. Use the same
driver 180fe39b150e, staging library and full head. Reverse the order
for code, using SUITE=corpus LENGTH=8192 SCAN_RECYCLE=1. The middle arm
in the code panel is the **control**. Check matched.json in each
directory. Each line uses six fresh requests after the warm-up.
Throughput in tok/s, latency in ms, expert traffic in MiB per transition.

| Length | Host | Decode | Prefill | ITL p50/p95/p99 | Upload | GPU J/step | Rotation s |
|---|---|---:|---:|---:|---:|---:|---:|
| 21,800 | Control | 31.757 | 2,105 | 30.35/39.49/47.94 | 147.17 | 11.77 | 158.669 |
| 21,800 | Named | 31.945 | 2,098 | 30.23/39.08/47.17 | 147.17 | 11.86 | 158.307 |
| 21,800 | Control | 31.495 | 2,091 | 30.71/39.41/47.56 | 147.16 | 11.94 | 159.892 |
| 8,192 | Named | 26.058 | 916 | 35.53/57.23/77.94 | 507.45 | 12.57 | 171.328 |
| 8,192 | Control | 25.831 | 917 | 35.95/57.32/78.75 | 507.44 | 12.72 | 172.271 |
| 8,192 | Named | 25.931 | 917 | 35.73/57.28/79.43 | 507.46 | 12.76 | 171.843 |

Compared with the control midpoint the long panel gained 1.01%.
It won four of six prompts against the first control and six against
the return. The two code trials beat the control on all six prompts
each, averaging +0.63%. Median paired interval savings were 0.312 and
0.130 ms on code. Code p99 moved in opposite directions. Do not claim
tail or energy savings. No separate held-out workload in this screen.

All 42 generations matched archived token IDs, both full logit digests,
prompt picks and remote counts. No observed swaps or process storage
reads. Peak sampled GPU usage was 93,352/94,880 MiB on the long panel
and 92,162/92,728 MiB on code. Process RSS peaked at 380,780,388 and
374,787,116 KiB respectively. Both GPUs returned to idle, metrics
remained active and the previously inactive inference service stayed
inactive. The isolated experiment remains off the default path.

**Decision.** This closes the first STATUS item. The 31.945 tok/s arm
still needs 6.30 ms less per transition to reach 40. Retain the exact
control. Avoid further proliferation of count-specific CPU code.
Prioritize the layer schedule and present measured ownership and
communication costs for review before changing the architecture.

### Schedule the relative and sink projections on the peer

**Hypothesis.** In scalar attention, the 768 relative outputs and
48 sink outputs use the same normalized 4,608-channel FP32 input
as the 6,144 gate outputs. Can one peer launch compute all three
while the owner handles K, V and Q? Keep the output projection,
KV state, dynamic taps and softmax on their original owner.

Replay dec17PeerRowTrace/run.sh on core-1 with the 21,800 development
panel's named host 893193a77653 and peer gate dd5959b1d161. The
warm continuation matched dec17PeerRowLong/lanes. Use
`tools/analyze_small_gate.py` on trial/long21800.sqlite. For each
of 511 transitions require 48 attention callbacks. Match BF16
projection grids to owner and peer, the peer D2H return and the
owner upload through pinned memory. Check sizes, direction and
dependencies up to the query clip. Define slack as owner Q completion
less peer D2H completion. Exclude all expert routing and transfers.

All 24,528 calls had positive slack, median 28.167 µs. The peer
gate took 1.758 ms/step. The two local projections used 0.696 ms
and the entire Q-end to clip-start interval was 1.367 ms/step.
At fixed other costs, deleting 0.696 ms from 31.945 tok/s would give
32.67 tok/s. Removing the full interval gives 33.40 tok/s. These are
sensitivity estimates using traced intervals and untraced throughput.

**Experiment.** The packed matrix places whole BF16 rows in gate,
relative, sink order. The existing GEMV uses four output rows per
block. Increase grid X from 1,536 to 1,740. Keep the existing peer
stream, one 18 KiB input and one return event. The FP32 return grows
from 24,576 to 27,840 bytes per layer per leg (+153 KiB/step per leg).
The owner places this return directly in three consecutive disjoint
regions of scalar scratch. Per-layer gate/relative/sink ownership
changes symmetrically across GPUs, so total retained matrix bytes per
GPU do not change. Add 3,264 bytes of pinned host and device result
space per bank. Each local prompt staging matrix grows by 7.172 MiB.
A full layer-major pass stages 344.25 MiB more weights locally,
before any extra cache pressure. Reuse each slot across adjacent
windows of the same layer. Keep temporal BF16 projections separate.

Use dec17PackGateBuild/run.sh and dec17PackGateQual/run.sh for the
initial scratch build e66b400d5e85 against 4929630d0ad6. The real-weight
48-layer fixture matched output bytes. Alternating five passes with
2,400 measured calls per device per pass, control p50 was 169.3–170.0 µs
and packed p50 was 156.1–156.7 µs. Short memcheck and initcheck passed.

**Initial end-to-end panels.** In dec17PackGateLong/run.sh and
dec17PackGateCode/run.sh hold the named depth host fixed. Use
dd5959b1d161 for the original peer gate and e66b400d5e85 for the
packed experiment. See matched.json in each directory. Exclude
the first request and keep all 511 subsequent intervals per fresh
request, including the first after prefill. The code panel reverses
the order and uses the existing SCAN_RECYCLE=1 setting. Rates in
tok/s, nearest-rank pooled p99 in ms, expert uploads in MiB/transition.

| Length | Gate | Decode pooled | Per-prompt min/median/max | Prefill | p99 | Upload | GPU J/step | Rotation s |
|---|---|---:|---|---:|---:|---:|---:|---:|
| 21,800 | Original | 32.017 | 30.91/31.85/33.84 | 2,103 | 47.23 | 147.15 | 11.74 | 157.959 |
| 21,800 | Packed | 32.942 | 31.67/32.76/35.17 | 2,022 | 46.35 | 147.14 | 11.68 | 157.754 |
| 21,800 | Original | 32.030 | 30.81/31.79/34.09 | 2,109 | 46.94 | 147.17 | 11.86 | 157.742 |
| 8,192 | Packed | 26.519 | 25.07/26.21/29.16 | 912 | 78.06 | 507.43 | 12.42 | 169.498 |
| 8,192 | Original | 25.979 | 24.60/25.73/28.47 | 914 | 78.98 | 507.46 | 12.69 | 171.815 |
| 8,192 | Packed | 26.634 | 25.13/26.33/29.38 | 914 | 77.52 | 507.41 | 12.54 | 168.883 |

All 42 generations matched archived token IDs, both full logit digests,
prompt picks and remote counts. No observed swaps or process storage
reads. Peak sampled GPU usage 93,358/94,880 MiB and RSS 380,783,116
KiB. Packed won all six fresh decode comparisons against each
neighbor on each panel. Median paired savings were 0.875/0.890 ms
on the long panel and 0.776/0.933 ms on code.

**Regression.** The 21,800-token panel lost 4.0% pooled prefill
against the midpoint. Its fifth fresh request took 12.284 s against
10.093 and 10.103. GPU 1's host timer around evict() went from
0.218 to 2.549 and back to 0.228 s. That interval can include device
waits and host descheduling. It overlaps work on the other GPU. Total
expert uploads for that prefill rose from 165.96 to 168.38 GiB with
no process storage reads. Keep this sample. Its extra latency consumed
nearly the entire rotation's decode benefit.

**Opt-in implementation.** In dec17PackGateFinal/run.sh start with
the local and peer builds from dec17GateFinalBuild. Add
`-DIFN_SMALL_PACK_GATE` alongside `-DIFN_SMALL_PEER_GATE` only on the
third build. Leave both flags absent for normal execution. The three
libraries start with SHA-256 6b2f238a23ba, c362e0bf2ea6 and
4a0fb4ea6460. Host code differs from the scratch build. Extracted
SASS instruction lines matched it (62bc784e2e9a). The current
fixture also tests a cold scalar call before two local temporal
calls, then more scalar calls and a new lane with retained weights.
Local and original peer builds each matched earlier controls in
short mode. Regular peer versus packed scalar p50 was 169.7–169.9
vs 156.3–156.6 µs. Short CUDA memcheck and initcheck passed.

Use the same dual UUID guards and model as the initial comparison.

```sh
taskset -c 16 python3 -B test/inkling2_small_gate_compare.py "$MODEL" "$PEER" "$PACKED"
for tool in memcheck initcheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 55 \
    python3 -B test/inkling2_small_gate_compare.py "$MODEL" "$PEER" "$PACKED" --short
done
python3 -B tools/analyze_small_gate.py "$RAW/dec17PeerRowTrace/trial/long21800.sqlite"
python3 -B tools/analyze_small_gate.py --packed "$RAW/dec17PackGateTrace/trial/long21800.sqlite"
```

**Did packing use idle peer time?** Yes. On the matched English
continuation all 24,528 packed peer returns still completed before
the owner's Q projection ended. Median slack was 27.105 µs.
Each transfer leg now carries 1,336,320 bytes per transition versus
1,179,648. The following trace intervals overlap. Times in ms/step.

| Measurement | Original | Packed |
|---|---:|---:|
| Peer projection | 1.758 | 1.976 |
| Owner Q completion to clip | 1.367 | 0.654 |
| Attention callback | 14.214 | 13.519 |
| Both GPUs running kernels | 3.767 | 3.976 |
| Neither GPU active | 9.671 | 9.650 |

The schedule removed two owner launches per layer, 96 per transition.
It shortened attention by 0.695 ms while idle time changed by only
0.021 ms. Numerical comparison uses the untraced rotation. Do not
derive throughput from the profiled request.

**Reverse-order check on the maintained source.** dec17PackGateReverse
uses the same host and workload, now with packed 4a0fb4ea6460
around peer c362e0bf2ea6. The analyzer matched all three reports
and all 21 generations passed the same identity checks.

| Gate | Decode pooled | Per-prompt min/median/max | Prefill | p99 ms | GPU J/step | Rotation s |
|---|---:|---|---:|---:|---:|---:|
| Packed | 32.977 | 31.83/32.76/35.07 | 2,029 | 45.99 | 11.61 | 157.423 |
| Original | 31.980 | 30.84/31.73/33.97 | 2,105 | 47.04 | 11.85 | 158.012 |
| Packed | 32.814 | 31.75/32.58/35.00 | 2,029 | 46.58 | 11.69 | 157.915 |

Across the two orders the median pooled decode rate was 32.017
original and 32.942 packed (+2.89%). Both packed arms beat the middle
control on every fresh decode request. However the same fifth fresh
prefill took 12.289 and 12.400 s against 10.102 s. GPU 1 spent
2.590 and 2.519 s in evict() against 0.230 s. Count non-reused
evictions as evictions minus reused_slots per prefill tier.
The original runs freed 441, 442 and 442 GPU 1 slots on that prompt.
Packed freed 4,800, 4,800 and 4,797. The regression persisted across
both source builds and process order. Reject packed execution with
this long-prompt allocation policy for promotion.

**Change only the allocation rule.** Run dec17PackGateRecycle/run.sh.
Reuse the preceding packed return as the initial control. Keep the
same binary, host and GPU reserve for the next two processes. Enable
SCAN_RECYCLE=1 in the middle process only. The existing switch allows
a retired identical-size allocation to be reused down to the reserve.
It leaves the extra 2 MiB growth margin intact for new allocations.
Check both before-match.json and after-match.json with the existing
`compare-solo-window --recycle` command.

| Packed | GPU 1 frees, fifth prompt | Evict s | Fifth prefill s | Pooled prefill | Decode | p99 ms | Rotation s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial | 4,797 | 2.519 | 12.400 | 2,029 | 32.814 | 46.58 | 157.915 |
| Reuse | 441 | 0.205 | 10.113 | 2,099 | 32.917 | 45.38 | 155.461 |
| Return | 4,800 | 2.599 | 12.292 | 2,033 | 32.913 | 46.71 | 157.494 |

The return reproduced the cliff. Same-size recycling avoided it
on this rotation without changing the model, reserve or decode
allocator. The timers do not establish which individual eviction
initiated the extra frees. The middle arm used 147.13 MiB of expert
uploads and 11.66 GPU J per transition, and peaked at 93,358/94,880
MiB with process RSS 380,776,240 KiB. No observed swaps or process
storage reads. Both new processes passed all seven identity checks.

**Matched allocation policy, maintained build.** Finally set
SCAN_RECYCLE=1 in every arm. Use dec17PackGateMatched/run.sh with
the same binaries as the reverse-order trial. In a separate process
for each arm run the extended campaign and verify the reports.

```bash
panel="$RAW/dec17PackGateMatched"
python3 -B tools/benchmark_small_campaign.py compare-solo-crossover --matched \
  "$panel"/{before,lanes,after}/long21800/generation.json
```

| Gate | Decode pooled | Per-prompt min/median/max | Prefill | ITL p50/p95/p99 ms | GPU J/step | Rotation s |
|---|---:|---|---:|---|---:|---:|
| Original | 32.030 | 31.02/31.63/34.23 | 2,105 | 30.16/39.04/46.73 | 11.83 | 157.853 |
| Packed | 32.805 | 31.58/32.52/34.97 | 2,098 | 29.32/38.73/47.10 | 11.70 | 155.818 |
| Original | 31.930 | 31.07/31.72/33.84 | 2,101 | 30.18/39.03/46.80 | 11.88 | 158.266 |

Packed improved every fresh decode pair. Median savings were 0.671 and
0.826 ms/step. Pooled decode gained 2.58% against the midpoint and
prefill declined 0.27%. P99 rose 0.34 ms. Median first-token times
were 10.289/10.299/10.303 s. GPU 1 freed 442/443/442 slots on the
fifth prompt. Packed used 147.17 MiB/transition of expert uploads,
peaked at 93,350/94,878 MiB sampled GPU memory and 380,780,936 KiB
process RSS. Zero swap and process filesystem inputs. All 21
generations matched, bringing the five panels to 98 checked
generations in 14 distinct processes. Count the reused initial
recycling control once. The repeated prompts are correlated.

**Decision.** Keep IFN_SMALL_PACK_GATE as an opt-in Small experiment
with IFN_SMALL_PEER_GATE, retained constants and prompt recycling.
Keep ordinary peer and local controls. Do not select a new default.
The matched run leaves 5.48 ms/step to reach 40 tok/s. The trace
still has 9.65 ms/step with no device activity. Investigate boundary
overlap before changing layer ownership. Fresh held-out inputs, wider
cohorts, MTP and sustained service remain unqualified for this build.
Both GPUs returned to idle. The inference service stayed inactive
and hs-metrics remained active throughout the recorded checks.

### Submit the owner's key projection before the packed gate

**Hypothesis.** The packed peer return arrived a median 27.1 µs
before query completion. Move the owner K projection ahead of the
device switch so K can run during peer submission. A 13 µs saving
on all 48 layers would save 0.624 ms/transition and move the earlier
32.805 tok/s arm to 33.49 at fixed other costs.

**Dependency check.** The peer reads the original attention input,
without consuming the owner's K output or changing its convolution
state. On a dynamic layer the two inputs can be different. Keep
the original pointers, all projection arithmetic and the cross-device
return event. Queue the peer once, after issuing K and before any
dynamic tap projection. The owner still orders its K convolution, V,
Q and attention. Keep the stream drains on failure. No new storage,
threads, transfers or kernels. Only change scalar calls with retained
weights, a packed gate and two visible devices. The prompt path still
stages all three matrices as before.

**Screen.** Under the raw root run dec17GateShift/run.sh. It changes
only the submission site in a temporary packed build at dad2a73.
Compare 4a0fb4ea6460 and 7e9fddc1bf21 with the same dual UUID guards
and commands as the packed gate. Real-weight scalar attention p50
fell from 156.0–156.4 to 142.6–143.2 µs across five alternating passes.
Every output byte matched. Short memcheck and initcheck passed.

**End-to-end comparison.** Use dec17GateShiftLong/run.sh and
dec17GateShiftCode/run.sh. Each arm has a fresh process, 512 outputs
per request and SCAN_RECYCLE=1. Use the same named host, original
checkpoint, native NVFP4x4 prompt profile, FP32 history, cache and
reserve settings as dec17PackGateMatched. Verify matched.json using
`compare-solo-crossover --matched` and check library hashes in
session.log. Exclude the initial request. Pool 3,066 transitions
including the first interval of each fresh prompt. Rates in tok/s,
intervals in ms, expert uploads in MiB per transition.

| Length | First submission | Decode | Prefill | ITL p50/p95/p99 | Upload | GPU J/step | Rotation s |
|---|---|---:|---:|---|---:|---:|---:|
| 21,800 | Gate | 32.708 | 2,097 | 29.45/38.31/46.58 | 147.15 | 11.62 | 156.106 |
| 21,800 | Key | 33.180 | 2,100 | 29.05/38.08/46.09 | 147.16 | 11.64 | 154.682 |
| 21,800 | Gate | 32.878 | 2,103 | 29.29/38.22/46.78 | 147.14 | 11.71 | 155.452 |
| 8,192 code | Key | 26.767 | 912 | 34.48/55.84/78.08 | 507.43 | 12.38 | 168.454 |
| 8,192 code | Gate | 26.663 | 916 | 34.66/56.03/78.37 | 507.42 | 12.51 | 168.620 |
| 8,192 code | Key | 26.898 | 916 | 34.36/55.91/76.84 | 507.43 | 12.55 | 167.662 |

Key won all six matched prompts against both adjacent arms in
each rotation. Relative to the outer-arm midpoint the rate gain
was 1.18% on long prompts and 0.64% on code. Median matched
transition savings were 0.442/0.293 and 0.137/0.344 ms respectively.
Median TTFT in arm order was 10.339/10.274/10.270 s and
9.045/8.991/8.997 s. No consistent prefill or energy win.
Each workload has just three process runs with correlated prompts.
Code moves 3.45× as many expert bytes per step as the long rotation.

Matched all 42 generations including warm-ups on token IDs, logit
digests, prefill picks and remote counts. No observed swaps or
filesystem inputs. Peak RSS 380,782,940 KiB, sampled GPU peaks
93,358/94,880 MiB across both rotations.

**Maintained build.** Run dec17GateShiftFinal/run.sh. Add
`-DIFN_SMALL_KEY_FIRST` to the packed peer build. SHA-256 prefixes
cbcbbd554bf9 (packed control), 7f29667ce345 (key first). The latter
and the screen binary have matching host .text (453ef3b288b9)
and extracted SASS instruction lines (62bc784e2e9a). Short
comparisons against prior local, peer and packed builds passed.
The alternating packed comparison matched byte for byte, including
dynamic layers, with 155.6–156.4 vs 142.6–143.1 µs scalar p50.
Compute Sanitizer memcheck and initcheck each reported zero errors
on the short scalar-first and prompt-reuse schedules. Local checks
passed (254 campaign, 87 refill, 24 expert RAM, 11 audit plus lint).

**Timing attribution.** Replay dec17GateShiftTrace/run.sh and
dec17GateShiftControl2/run.sh with the maintained key-first and gate-first
libraries respectively. The initial control stopped on an incorrect
file comparison before inference. Read packed.json in each directory,
generated with `python3 -B tools/analyze_small_gate.py --packed
trial/long21800.sqlite`. Ignore the auxiliary control.json from an
older scan configuration. Each marked English continuation has 511
steps and 24,528 attention calls. Keep these profiles separate from
the uninstrumented rates above.

| Traced measurement | Gate first | Key first |
|---|---:|---:|
| K started before peer, calls | 1 | 24,524 |
| Median peer start minus K start, µs | −9.79 | 6.53 |
| Median Q end minus peer host return, µs | 27.28 | 16.87 |
| Peer host returns after Q, calls | 0 | 1 |
| Attention entry to K, ms/step | 0.969 | 0.457 |
| K start to Q end, ms/step | 3.152 | 3.446 |
| Q end to clip, ms/step | 0.655 | 0.654 |
| Whole attention callback, ms/step | 13.535 | 13.318 |
| Concurrent compute across GPUs, ms/step | 3.952 | 4.143 |
| GPU kernels only / copies only, ms/step | 18.728 / 4.014 | 18.531 / 4.023 |
| Kernels and copies / neither, ms/step | 0.098 / 9.812 | 0.098 / 9.688 |
| Full traced transition, ms | 32.652 | 32.339 |

The earlier K start saved 0.512 ms, of which 0.294 ms reappeared
between K and Q completion. The net 0.218 ms accounts for almost
the entire attention change. Cross-GPU compute overlap is included
in the device union. Both paths averaged 1,320 launches and about
265 stream synchronizations per step. Keep key first as an opt-in
schedule. The event remains essential even on this trace.

**Next decision.** Read step_tail and post_windows in trace.json.
On key first the 26 slowest transitions averaged 44.00 ms against
31.71 ms for the other 485. Expert uploads were 510.17 vs 141.48
MiB/step, with 10.63 vs 3.05 ms of exposed DMA. That difference
accounts for about 62% of the wall-time gap by duration. The control
showed 10.63 vs 3.04 ms. All marked expert DMA used pinned memory.
This association alone cannot predict a cache-policy speedup.

Only 9/511 steps had zero refills, although 21,069/24,528 layer
visits did. The post callback had 4.13 ms/step with both GPUs idle
including 2.29 ms in no-upload calls. Removing even that entire
2.29 ms at fixed other costs would leave 30.05 ms on this trace.
Reaching 40 tok/s from the untraced 33.18 needs 5.14 ms. Prioritize
a layer-level schedule with independent transfer submission on
both devices and an ordered join. Measure overlap and tail costs
on code as well as English before changing ownership. Keep the
existing cache and exact reduction as controls. Both devices returned
to idle with metrics active and inference service state unchanged.

### Can balancing cold experts improve tail latency?

**Decision, 17 December.** Keep the current fixed stripes. Start
alignment alone is worth at most 0.19 ms on English and 0.48 ms
on repository documentation at fixed DMA envelope durations.
Balancing whole misses also offers limited average headroom.
The slowest steps are repeatable, and their traffic suggests a
different experiment targeting reloads rather than placement.

**Reproduction.** Begin with 9c92ddb and the profiling tools in
this change. Run dec17ShiftCodeDocs/run.sh under the campaign
root, using the same key-first binary as dec17GateShiftTrace.
Set LENGTH=8192 SUITE=corpus REPEAT=7 TC_TURNOVER=solo TC_OUTPUTS=512
PROFILE_WARM=1 and run `bash tools/benchmark_small_campaign.sh profile-extended`.
The capture takes the first two requests of the full rotation.
Warm up on C and capture the fresh documentation prompt. No prefix
reuse. Both matched the original dec17GateShiftCode/before run
on tokens, logit digests, prompt picks and remote counts.
Both cards returned to idle. Service state was unchanged.

Replay with dec17StripeBounds/run.sh. For example, from the raw root:

```sh
python3 -B dec17StripeBounds/tools/analyze_small_campaign.py --warm-continuation \
  dec17ShiftCodeDocs/trial/long8192.sqlite dec17GateShiftCode/before/long8192
```

All previously reported fields reproduced exactly on that capture
and both 21,800 traces. For each of 48 layers reconstruct whole
misses from DMA bytes on each GPU using the layer's actual layout.
For the fixed assignment sum the larger payload per layer. For
perfect whole-expert balance count ceil(misses/2) experts instead.
Divide by 53.6 GiB/s per card. For perfectly divisible weights divide
total bytes by 107.1 GiB/s aggregate. Read stripe_link_bytes by group
and divide by group size. Sum numerators before computing all-step
means. These are isolated link service times under a bandwidth
assumption, excluding computation, contention and cache churn.
They grant simultaneous starts. Do not add start-skew savings.

| Prompt and steps | Wall ms | MiB/step | Exposed DMA ms | Fixed ms | Balanced whole ms | Divisible ms |
|---|---:|---:|---:|---:|---:|---:|
| English, 511 | 32.33 | 160 | 3.43 | 2.68 | 2.48 | 1.46 |
| English, slowest 26 | 44.00 | 510 | 10.63 | 7.99 | 6.68 | 4.65 |
| English, other 485 | 31.71 | 141 | 3.05 | 2.40 | 2.25 | 1.29 |
| Documentation, 511 | 42.03 | 577 | 12.02 | 8.87 | 7.73 | 5.26 |
| Documentation, slowest 26 | 81.17 | 2,047 | 40.65 | 27.89 | 22.60 | 18.66 |
| Documentation, other 485 | 39.94 | 499 | 10.49 | 7.85 | 6.93 | 4.55 |

Wall is mean time inside the scalar markers, excluding gaps between
steps. Group by descending duration within each capture. Expert
DMA outside kernel execution accounted for 30.17 of the 41.23 ms
tail gap on documentation. Only 1/511 steps had no misses there.
Of 9,956 refill calls, 6,388 needed just one expert. On English
2,860/3,459 did. Whole-expert rebalancing cannot shorten those
single-miss transfers. Each trace samples only one fresh prompt.

**Cross-check without tracing.** Rank the 511 zero-based transition
indices by descending NVTX ifn_scalar_step duration, then independently
by runs[1].decode_seconds in each untraced generation.json. The two
top-26 sets shared 22/22/21 indices across the three English arms and
26/23/24 for documentation in before/lanes/after order. In the first
untraced documentation arm these indices averaged 76.03 ms versus
37.09 ms elsewhere. The slow steps survive removal of profiling.
A causal test should preserve the prompt, route and position sequence
and distinguish first touches from reloading previously used experts.

### Which experts account for the slowest steps?

Do not join the older dec17StripeCapture{Code,Long} routing records
directly to the new timings. dec17TailReplay stopped at the configuration
check. The old records lack the current flash_group=512 and
scan_recycle=reserve-only-v1 settings, despite matching generated IDs.

**Two negative policy screens on the older records.** Before spending
GPU time on a new policy, use dec17DecayScreen/run.sh and
dec17PrevSeed/run.sh with the archived 511-transition captures.
Replay WindowFrequency at the starting payload of each stripe, matching
slots within 32 candidates. Compare six fresh prompts per rotation,
excluding startup. Figures are simulated mean upload MiB/transition.
Fixed capacity overestimates actual traffic as in the ranked-start
screen above. Compare only columns in the same row.

| Workload | Current | Discount at 12,288 | At 24,576 | At 49,152 | Remove at 24,576 |
|---|---:|---:|---:|---:|---:|
| Repository | 558.53 | 565.79 | 564.40 | 561.80 | 578.62 |
| Long | 184.30 | 190.70 | 189.18 | 186.80 | 212.10 |

Subtract half the original prompt points once at the indicated number
of device touches, or all points in the final column. Clamp at zero
and rebuild ties from current recency. Leave the normal aging interval
in place. Every trial lost on five repository and all six long prompts.

| Workload | Current | Previous 10% | 25% | 50% | 100% |
|---|---:|---:|---:|---:|---:|
| Repository | 558.53 | 562.31 | 572.09 | 591.14 | 657.48 |
| Long | 184.30 | 186.50 | 190.86 | 199.75 | 234.44 |

Blend the immediately preceding generation's selection frequencies
with the current prompt frequencies, normalize to current prompt length,
round demand down and use the original square-root scoring. No later
route contributes. Every blend increased mean traffic on both panels.
Reject both changes. Keep request-specific scoring and isolation.

**Matched rerun.** Use dec17MatchedRoutesCode/run.sh and
dec17MatchedRoutesLong/run.sh for fresh captures, with the key-first
binary 7f29667ce345. The initial postprocessing step reused a variable
for elapsed time and classification, then stopped at aggregation.
The measurement files were intact. Reanalyze with corrected tooling
in dec17TailCode2 and dec17TailLong2. The regression test now combines
fill_ns and tail classification. For example, from the raw root:

```sh
python3 -B dec17TailCode2/tools/analyze_small_pair_uploads.py --causes --solo --tail \
  dec17GateShiftCode/before/long8192 dec17MatchedRoutesCode/capture/long8192
```

Take the slowest 26 positions of each uninstrumented 511-step
continuation, ranked within that request. At the same positions
in the capture classify all actual uploads by prior use. First
means absent at decode start and never yet used in this decode.
Lost means initially resident but evicted before first use.
Recent and older reloads split at 32 steps since previous use.
Early covers positions 0–127 inclusive. Sum tail_bytes by bucket
across runs 1–6, excluding startup, then divide by bucket size.
Units are MiB/transition. Cache timing can change the actual victim
across runs. These are capture bytes at matched positions.

| Panel, before arm | Steps | First | Lost | Recent | Older |
|---|---:|---:|---:|---:|---:|
| Repository early slow | 88 | 1,740.76 | 170.96 | 6.67 | 10.29 |
| Repository early rest | 680 | 316.17 | 149.61 | 16.59 | 16.59 |
| Repository later slow | 68 | 429.49 | 205.70 | 244.90 | 648.72 |
| Repository later rest | 2,230 | 93.07 | 76.02 | 61.85 | 191.83 |
| Long early slow | 88 | 513.58 | 2.88 | 0.00 | 1.75 |
| Long early rest | 680 | 135.84 | 6.87 | 0.18 | 1.74 |
| Long later slow | 68 | 365.67 | 46.48 | 7.87 | 133.00 |
| Long later rest | 2,230 | 67.75 | 14.30 | 1.56 | 37.27 |

In dec17DemandBinsCode and dec17DemandBinsLong, look up each first
use in the capture's full prompt demand for its layer and expert.
Reconcile all four buckets with the first-use column. Among early
slow positions only 3.82 and 0.78 MiB/step respectively were never
selected by the prompt. Experts with at least 128 prompt selections
accounted for 1,213.59 MiB/step on repository inputs and 204.29 on
long inputs. This is a retrospective count across the full prompt.
The existing eviction rule sees up to 5,416 rows of the current
pass. The two prompt lengths provide different opportunities to
accumulate selections. Avoid using 128 as a universal threshold.

All 14 captured generations matched all three untraced arms on
tokens, both logit digests, prompt picks and remote counts. The
first-use mean for slow early positions ranged from 1,741 to
1,747 MiB on repository prompts and 509 to 514 on long prompts
when selecting positions independently from the three timing arms.
Both GPUs returned to idle. The capture jobs' original summaries
failed after generation. Both corrected CPU replays passed.

**Recommendation.** Keep the original cache as the reference. For
early tails, test whether the most popular experts can survive the
last prompt sweep without losing same-size slot reuse. The earlier
eight-band experiment cut repository traffic but nearly doubled
unreused evictions on long prompts. Separate the two expert formats
in the victim search and compare against a single ordered search
with the same priority bands. Preserve active layer protection,
reserve checks and the existing decode policy. Require lower
first-use traffic, then check prefill and total elapsed time on both
rotations. This targets the handoff only. Later repository tails
contain 894 MiB/step of reloads and need independent evaluation.

### Split prefill retention bands by weight format

**Question.** Does preferring a reusable slot within the least valuable
priority band protect decode without the allocation penalty from the
earlier eight-band experiment? Test only in the Small qualification
driver. Do not change the cache budget, GPU ownership, history or math.

The earlier band experiment saved about 52 MiB per transition on
repository prompts and about 5 MiB on long prompts. At 53.6 GiB/s on
one link these correspond to 0.95 and 0.09 ms of serial service.
Allow also for reduced staging work. At unchanged compute and prompt
cost, those service reductions alone would move 26.77 to 27.47 and
33.18 to 33.28 tok/s. The long rotation mainly tests for regressions.
A larger change calls for checking allocation and transfer behavior.

**Reproduction.** Start from df722f8. Use dec17FormatBandsCode/run.sh
and dec17FormatBandsLong/run.sh under the campaign root. These scripts
generate each driver in its private directory with edit.py. Archive
arm-*.py and check SHA-256 prefixes in session.log. All arms use
7f29667ce345, 893193a77653 and the same two 6 MiB pinned rings,
32-pick cutoff, 5,416-row suffix, SCAN_RECYCLE=1 and 512 outputs as
the key-first experiment.

- Original (180fe39b150e) uses the cold queue then ordinary recency.
- Global (4fae7d8eeffe) ranks slots from 0 to 7 by suffix picks divided
  by 32, rounding down and saturating. Evict from the lowest eligible
  band, newest first within a band. The old implementation iterates
  the ordered dictionaries in reverse. This corrects the earlier
  description of FIFO ties.
- Format (f46100e309c5) uses the same eight bands and splits each in
  two. Within a band prefer the incoming format, then the opposite
  format, then proceed to the next band. Never cross an active scan
  or prefetch protection. Unranked slots use the original fallback.
  Allocation and the free-space check still decide actual reuse.

The CPU fixture dec17FormatBandsCheck/check.py uses seed 51024.
Each build passed 500 randomized cases against independent sorting,
including refreshed layer ranks, protected layers, exhaustion and
cleanup. Run compare-solo-crossover --matched against the two archived
outer arms for output validation. The scratch drivers differ by source
hash, so keep that identity alongside the report. Compare timings
within this screen. Each arm starts a fresh process, excludes startup
and pools six different prompts. The original driver runs last on
both panels. Reverse the order of the band variants between panels.

| Input and arm | Decode pooled | Median and range | Prefill | ITL p50/p95/p99 ms | MiB/step | GPU J/step | Six requests s |
|---|---:|---|---:|---|---:|---:|---:|
| 8K global | 27.71 | 27.44 [26.33,30.16] | 911 | 33.90/52.94/65.51 | 455.69 | 12.09 | 164.61 |
| 8K format | 27.78 | 27.46 [26.40,30.15] | 915 | 33.77/52.82/65.46 | 455.79 | 12.27 | 164.13 |
| 8K original | 26.84 | 26.55 [25.35,29.47] | 916 | 34.45/55.80/76.91 | 507.39 | 12.50 | 167.90 |
| 21,800 format | 33.25 | 33.16 [31.81,35.41] | 2,090 | 29.05/37.57/44.17 | 143.25 | 11.64 | 154.80 |
| 21,800 global | 33.20 | 32.91 [31.95,35.31] | 2,083 | 29.08/37.82/44.36 | 142.03 | 11.61 | 155.14 |
| 21,800 original | 32.86 | 32.53 [31.65,35.31] | 2,098 | 29.31/38.38/46.40 | 147.15 | 11.69 | 155.64 |

Format beat original in all twelve fresh decode comparisons.
Subtract per-prompt means for positions 0–127, then take the
median. The repository saving was 4.94 ms [3.04,6.15] and long
0.39 ms [0.24,1.29]. From position 128 onward the same differences
were 0.04 ms [−0.02,0.20] and 0.24 ms [0.02,0.76]. Repository
early p99 fell 102.45 → 67.36 ms while later p99 rose 64.37 → 65.08.
Pool intervals within each slice and take nearest-rank p99.

Format beat global on only four of six prompts in each rotation.
Total unrecycled prefill evictions (global / format / original)
were 4,556 / 4,334 / 4,297 on repository and 5,149 / 5,139 / 5,062
on long. Summed host eviction seconds were 1.97 / 1.95 / 2.06 and
2.64 / 2.52 / 2.48 respectively. No evidence that the extra format
preference alone materially speeds up decode. The previous long
regression did not recur with recycling enabled in all three arms.
The binary has also changed since the old experiment.

All 42 generations matched the archived controls, including first
predictions, full prompt and decode logit digests, token sequences
and remote pick counts. No observed swaps or fresh filesystem
inputs. Peak sampled GPU usage 93,358/94,880 MiB, peak RSS
380,780,696 KiB. No changes to inference services.

**Check the cause.** Capture format with INKLEBERRY_SMALL_TRACE_CONTINUATION=1
in dec17FormatCaptureCode and dec17FormatCaptureLong. Use
dec17FormatDeltaCode and dec17FormatDeltaLong to compare both sets
of captures against the same untraced original timings. For example:

```sh
cd "$RAW/dec17FormatDeltaCode"
for capture in dec17MatchedRoutesCode dec17FormatCaptureCode; do
  python3 -B tools/analyze_small_pair_uploads.py --causes --solo --tail \
    ../dec17FormatBandsCode/original/long8192 "../$capture/capture/long8192"
done
```

All 14 new captures matched both timing arms. Sum bytes before
dividing by step count. The early tail is a subset of the early
intervals chosen from the original timing arm. The same positions
are used for both columns. This avoids comparing different tokens
as the slowest positions change. Each cell gives original → format
in MiB/transition. First and lost have the definitions above.

| Group | Steps | First | Lost | Total including reloads |
|---|---:|---:|---:|---:|
| Repository early | 768 | 479.40 → 352.54 | 152.05 → 72.10 | 662.78 → 459.49 |
| Repository early tail | 87 | 1,751.44 → 769.49 | 163.43 → 57.15 | 1,929.93 → 841.66 |
| Repository later | 2,298 | 103.02 → 131.86 | 79.86 → 49.12 | 455.49 → 454.56 |
| Long early | 768 | 179.12 → 166.72 | 6.41 → 2.78 | 187.43 → 170.61 |
| Long early tail | 82 | 523.38 → 423.78 | 2.47 → 0.59 | 527.93 → 425.62 |
| Long later | 2,298 | 76.57 → 80.08 | 15.25 → 12.15 | 133.66 → 134.05 |

This improves the handoff. The repository early reduction of
203 MiB/step corresponds to 3.70 ms of serial service at 53.6 GiB/s.
Later, more first-use misses offset most of the benefit from fewer
initially resident experts lost to eviction. Late repository reloads
still cost 274 MiB/step. No sustained long-generation uplift follows
from the early result.

**Maintained candidate.** Test-only switch SCAN_FORMAT_BANDS=1
passes --scan-format-bands to the driver. Require solo striped TC
continuation, frequency eviction, scan recycling, suffix ranking and
no direct expert pins. The two bounded staging teams remain enabled.
This records scan_format_bands=eight-by-format-v1. The default omits
the field and retains binary ranking. No Mini, CUDA, ABI, provider or
serving changes. In dec17MaintBandCheck the maintained driver
2147202c7d68 passed the 500-case eviction oracle.

**Controlled repeat.** Run dec17HandoffCode/run.sh and
dec17HandoffLong/run.sh. Keep the screen settings above, including
the two staging rings. Change only SCAN_FORMAT_BANDS from 0 to 1
then back to 0 in three separate processes per length. Each runs
`bash tools/benchmark_small_campaign.sh extended`. In each directory
validate both comparisons, setting LENGTH to 8192 or 21800.

```sh
for control in before after; do
  python3 -B tools/benchmark_small_campaign.py compare-solo-window \
    --format-bands "$control/long$LENGTH/generation.json" \
    "format/long$LENGTH/generation.json"
done
```

Exclude the first generation from timings. Each arm pools six
different prompts and 3,066 decode intervals. Median and range use
the six individual decode rates. Include prefill once per request
in elapsed time. The 8K repository and 21,800 development panels
use different content, so their difference cannot isolate length.

| Input and arm | Decode pooled | Median and range | Prefill | ITL p50/p95/p99 ms | MiB/step | GPU J/step | Six requests s |
|---|---:|---|---:|---|---:|---:|---:|
| 8K before | 26.93 | 26.67 [25.46,29.68] | 913 | 34.34/55.47/77.31 | 507.39 | 12.35 | 167.70 |
| 8K format | 27.71 | 27.38 [26.34,30.21] | 906 | 33.88/52.83/66.18 | 455.80 | 12.27 | 164.94 |
| 8K after | 26.92 | 26.63 [25.46,29.63] | 918 | 34.33/55.88/77.35 | 507.40 | 12.54 | 167.41 |
| 21,800 before | 33.03 | 32.73 [31.92,35.38] | 2,095 | 29.19/38.04/45.84 | 147.16 | 11.71 | 155.28 |
| 21,800 format | 33.26 | 33.04 [31.91,35.40] | 2,097 | 28.95/37.66/45.19 | 143.23 | 11.64 | 154.58 |
| 21,800 after | 33.18 | 33.00 [31.81,35.41] | 2,097 | 29.01/37.92/45.71 | 147.14 | 11.67 | 154.76 |

**Where the time went.** Read runs[1:] in generation.json. Take the
median of decode_seconds[0] across requests. Pool decode_seconds[:128]
and [128:] separately for interval rates and nearest-rank p99.
Use completion_curve on the six rows per arm for mean elapsed time
including prefill. Triples follow table order.

- Repository first interval 169.4 / 54.6 / 167.7 ms. Early rate
  24.22 / 27.21 / 24.18 tok/s and p99 106.42 / 69.46 / 102.91 ms.
  Late rate 27.98 / 27.87 / 27.98. Mean first token arrived 73–127 ms
  later with bands. All six requests finished 32 tokens sooner than
  both controls, by 328–377 ms on average. At 512 tokens the average
  lead was 411–459 ms. Decode improved on all six, +2.9% pooled.
- Long first interval 60.9 / 46.2 / 61.4 ms. Early rate
  31.32 / 31.85 / 31.28 and p99 53.75 / 49.04 / 53.12 ms. Late rate
  33.64 / 33.75 / 33.87. The mean lead at 512 tokens was 30–117 ms.
  Decode beat the two controls on 5/6 and 4/6 respectively. A
  0.22–0.69% pooled difference is too small to call a sustained win.

All 42 generations matched token IDs, both logit digests, prompt
picks and remote counts. No observed process filesystem inputs or
reported fresh storage bytes. Peak sampled GPU usage 93,358/94,880
MiB, peak RSS 380,782,864 KiB. Both GPUs returned to idle and
hs-metrics remained active. No service state changes.

**Decision.** Retain as an opt-in qualification experiment. The
handoff matters for short code completions. TTFT can regress and
the later steps show no consistent gain. The screen does not isolate
a material benefit of format tie-breaking over frequency bands alone.
Keep binary retention as default. Any further scheduling change
should reduce recurring stalls after the first 128 intervals.

### When is a CUDA submission outstanding during decode idle?

**Decision, 17 December.** Defer graph capture around the existing
callbacks. Test the cost of the boundary itself before changing the
executor. On the key-first trace, even removing every idle interval
inside attention and resident post callbacks leaves 28.58 ms/step
(32.34 − 3.76). This sensitivity assumes unchanged work and includes
profiler overhead. It predicts neither graph speed nor untraced rate.

**Replay.** Start from 9e36f3a plus the analyzer in this commit.
Use the previously validated staged scalar traces on core-1.
dec17DecodeSubmit4/run.sh and check.py reproduce the reports and
cross-checks under the campaign root. The first two scratch copies
omitted a Python module and a reference manifest respectively.
Neither ran inference. The third replay covered whole callbacks.
The fourth also separates layer preparation, head and handoff.

```sh
for name in GateShiftTrace PackGateTrace ColumnsTraceCode; do
  n=21800
  if [ "$name" = ColumnsTraceCode ]; then n=8192; fi
  python3 -B tools/analyze_small_submit.py --decode \
    "$RAW/dec17$name/trial/long$n.sqlite" >"$name.json"
done
```

Join kernels and copies to CUDA runtime calls by process and
correlation ID. Both staged peer legs can share a call. Across both
devices, extend each activity back to the earlier of API exit and
device start, then back to API entry. Subtract the nested unions.
During time with neither device active, classify each nanosecond
exactly once by the furthest progress of any outstanding activity.

- Unissued means no matching API has started for any pending kernel
  or copy. This includes host work, waits and measurement overhead.
- In API means a call has begun, with no pending activity whose call
  has returned. Device execution may begin before API return.
- Returned means at least one API returned ahead of its activity.
  An outstanding submission may still wait on stream dependencies.

Total idle and separate attention, post, head and handoff idle
matched archived reports exactly to the nanosecond. Include gaps
between steps. These durations do not identify runnable work,
physical DRAM bandwidth or causal CPU scheduling delays.

| Trace | Steps | Idle ms/step | Unissued | In API | Returned |
|---|---:|---:|---:|---:|---:|
| Packed gate, English | 511 | 9.650 | 6.048 | 1.265 | 2.337 |
| Key first, English | 511 | 9.688 | 6.113 | 1.239 | 2.336 |
| Earlier Columns build, code | 127 | 16.110 | 10.774 | 2.300 | 3.036 |

The older code trace changes both build and generation length.
Use it to identify pressure within that trace only. Each row below
sums the phases over all steps, including steps without refills.

| Key first, ms/step | Idle | Unissued | In API | Returned |
|---|---:|---:|---:|---:|
| Layer marker start to attention entry | 1.531 | 1.531 | 0 | 0 |
| Attention exit to post entry | 1.252 | 1.252 | 0 | 0 |
| Attention callback | 1.473 | 0.297 | 0.334 | 0.842 |
| Resident submit | 0.549 | 0.063 | 0.222 | 0.264 |
| Resident return | 0.755 | 0.038 | 0.082 | 0.636 |
| Remaining resident post | 0.984 | 0.431 | 0.308 | 0.244 |
| Post with any refill | 1.842 | 1.233 | 0.267 | 0.342 |
| Head and handoff | 0.094 | 0.060 | 0.026 | 0.008 |
| Other including between steps | 1.208 | 1.208 | 0 | 0 |

Only 0.101 ms/step of resident submit and return had no pending
API activity. Capturing just these phases cannot address the
2.783 ms around host residual preparation. In the older code trace
post callbacks with refills accumulated 6.800 ms idle, of which
4.381 ms was unissued. Remeasure with key first and the same output
budget before comparing across workloads.

**Review boundary.** Measure a Small-only split of archived depth
scores from the live residual. In ifn_small_attention_inputs and
ifn_small_mlp_input, normalized archived rows are immutable once
published. Their query products can potentially overlap prior GPU
work. The newest block at a block transition is unavailable until
its normalization completes. Preserve live-row dependencies,
FP32 channel order, the final mixture and existing errors. The
2.783 ms includes other work, so only a fraction is addressable.
Require an isolated timing and bitwise oracle before considering
a new callback or moving frame ownership. No executor, model,
service or GPU state changed during this offline replay.

### Can archived scores hide enough residual preparation?

**Reject the executor change.** On core-1 a split saved a median
0.234 ms per synthetic 48-layer sweep assuming free overlap. Running
the same work serially added 0.223 ms. Even crediting 0.234 ms to
the untraced 33.18 tok/s control would yield only 33.44 tok/s, before
any callback, dispatch or synchronization cost. Keep the existing
named accumulators together.

**Scope and reproduction.** Use dec17DepthSplitPair under the raw
root, derived from the dec17RowNamed host experiment (layerhost.so
893193a77653, test/inkling2_small_text.c ea1cd87b9203). Copy run.sh,
gen.py, split.c and time.py to a new sibling directory and run
`bash run.sh`. The generator extracts the same ordered named dot
products for the archived rows. At a block boundary it also moves
normalization of the prior hidden row before MLP scoring. This
assumes that input remains stable during attention. The live path
normalizes the returned row, computes its dot in channel order and
retains the original softmax, mixture and gain. Single thread, CPU
16, GCC -O2 -flto -fno-fast-math -ffp-contract=off. No GPU activity.

Regular and ASan/UBSan builds matched SHA-256 0f7427f89744 for all
four output streams. Compare padded output, residual and archived
rows after each stage. Five synthetic fixtures cover all 48 layers,
one or three branches, every-sixth-layer dynamic inputs, absent
attention depth queries and tied scores. Both paths returned
IFN_FORMAT for a nonfinite final dynamic query, a malformed MLP
query and a nonfinite hidden row. The harness stops at the first
error. No pipeline or async lifetime claims follow from these checks.

dec17DepthSplit used separate processes and measured 0.175 ms median
ideal savings with a 0.061–0.594 ms range. For dec17DepthSplitPair,
rotate control / split / split / control within one process. Discard
16 sweeps. Group the next 1,024 into 16 blocks of 64. Within a block
take each arm's median across 32 sweeps. Each sweep includes 48
attention and 48 MLP preparations with different query data per layer.
Report median across blocks in ms, using CLOCK_MONOTONIC_RAW.

| Work | Current | Split live | Split preparation |
|---|---:|---:|---:|
| Attention inputs | 1.593 | 1.481 | 0.242 |
| MLP inputs | 1.264 | 1.138 | 0.222 |
| Both | 2.858 | 2.620 | 0.464 |

Paired live savings were 0.185–0.242 ms across blocks. Serial split
lost in all 16. The central constraint is the remaining full-width
live dot product. The current loop already scores the archived rows
alongside it. The entire 2.783 ms trace interval cannot be hidden
by preparing the immutable part early.

### Matched 8K repository trace and boundaries between expert uploads

**Question.** Does changing prompt retention defer refills until
later in decode? Would removing the stream drain between experts
address a large part of exposed DMA time?

**Method.** dec17HandoffTrace/run.sh at 84c7ebb sources the
configuration from dec17HandoffCode and runs
`PROFILE_WARM=1 bash tools/benchmark_small_campaign.sh profile-extended`
for binary and format separately with SCAN_FORMAT_BANDS=0 and 1.
Both use CUDA 7f29667ce345, host 893193a77653, driver 2147202c7d68,
512 outputs and key first. Compare the first two requests of each
process against the corresponding dec17HandoffCode report with
`tools/analyze_small_campaign.py --warm-continuation`. Run
`tools/analyze_small_submit.py --decode` on both SQLite files.
Use `PYTHONPATH=tools python3 -B replay.py` and likewise drain.py
inside this raw directory. Low-priority baseline replay on CPU 68
overlapped the second capture. Use the untraced rotation above for
throughput. Each capture here covers one fresh continuation after
warm-up. Both matched output IDs, both logit digests, prompt picks
and remote counts. Per-device upload bytes can vary slightly from
the untraced controls. Total differences were −44,789,760 and
+53,747,712 bytes. Observed idle matched the archived union within
each arm. Both cards returned to idle and hs-metrics remained active.

Take the first to last scalar marker in each group. Include gaps
inside that interval. Refill callbacks include lead, upload envelope
and drain. Units are per transition. The two groups together account
for every pinned expert byte. No pageable expert DMA was observed.

| Steps | Arm | ms | Expert MiB | Refill callbacks | Refill wall ms | Refill idle ms | Unissued in refills ms |
|---|---|---:|---:|---:|---:|---:|---:|
| First 128 | Binary | 47.703 | 775.05 | 24.34 | 26.952 | 7.593 | 5.088 |
| First 128 | Format | 42.931 | 595.43 | 20.95 | 21.670 | 6.285 | 4.254 |
| Last 383 | Binary | 39.898 | 511.26 | 17.86 | 18.034 | 4.892 | 3.163 |
| Last 383 | Format | 39.870 | 509.56 | 17.78 | 17.979 | 4.851 | 3.119 |

The benefit concentrated in the early intervals. No compensating
late surge in this trace. Across 511 transitions, exposed expert DMA
fell from 6.024 to 5.586 seconds. Only 24 and 35 microseconds of that
expert DMA union overlapped kernels across the **whole** capture.

**Check the stream drain hypothesis.** For each layer and device
validate the exact sequence of four weight banks split into 1 MiB
chunks against expert_layouts(). Reject any unmatched bytes,
partial experts or overlapping transfers on the same device. Mark
the time from the last chunk of one expert to the first of the
next within a callback. Union those intervals across devices and
intersect with time neither device runs a kernel or copy. Repeat
within experts. The two categories can overlap across GPUs.

| Trace | Same-device expert boundaries | Between experts ms/step | Idle within those gaps | Idle within experts | Idle union |
|---|---:|---:|---:|---:|---:|
| Repository binary | 3,471 | 1.021 | 0.869 | 0.497 | 1.355 |
| Repository format | 2,836 | 0.834 | 0.709 | 0.483 | 1.183 |
| English key first | 467 | 0.151 | 0.130 | 0.174 | 0.301 |

**Decision.** Leave the drain in place. These gaps include host
decisions and readiness of the next source. Eliminating the drain
cannot be credited with all this time. The larger opportunity is
to execute useful projections during the transfers. Revisit the
earlier delayed launch screen only with a schedule that avoids
delaying the first copy and accounts for per-device idle. Keep
ordered reduction and the current cache budget as controls.

### Would delaying resident work actually shorten the refill?

**Decision.** Preserve immediate resident launches. Starting transfers
earlier has a measurable opportunity, but moving only the projections
later mostly shifts existing overlap. Do not enlarge the staging ring
to address the first upload. No inference run or service change was
needed for this analysis.

**Reproduction.** Start at 175eb98 with this commit's analyzer.
dec17Lead/run.sh uses the previously validated 1 MiB staged scalar
captures. In the raw directory run, for example:

```sh
python3 -B tools/analyze_small_submit.py --decode --first-upload \
  "$RAW/dec17HandoffTrace/format/long8192.sqlite"
```

Compare dec17HandoffTrace before and format, dec17GateShiftTrace,
dec17ColumnsTraceCode and dec17DelayQA. All four prior submission
reports reproduced exactly after removing the new first_upload field.
For all five traces, the new groups reconcile with the entire lead
window in both idle and wall time. Within each refill callback, split
at router kernel end, first cudaMemGetInfo entry, its exit clipped to
first DMA and the start of the first expert copy on either GPU.
The first querying device need not win the race to start DMA.
Divide by all transitions. Cells give wall / both-device idle ms.

| Trace | Refill visits | To selection | To query | First query | To first DMA |
|---|---:|---|---|---|---|
| Repository before | 9,955 | 0.505 / 0.267 | 1.744 / 0.363 | 0.885 / 0.496 | 1.548 / 1.510 |
| Repository format | 9,492 | 0.479 / 0.252 | 1.654 / 0.341 | 0.849 / 0.467 | 1.526 / 1.490 |
| English key first | 3,459 | 0.169 / 0.085 | 0.581 / 0.114 | 0.330 / 0.167 | 0.656 / 0.635 |
| Earlier code immediate | 2,417 | 0.491 / 0.261 | 2.253 / 0.792 | 0.846 / 0.534 | 1.784 / 1.758 |
| Earlier code delayed | 2,417 | 0.491 / 0.261 | 1.931 / 1.053 | 0.842 / 0.637 | 1.742 / 1.723 |

The first three captures contain 511 steps each. Compare the last
two only to each other (127 steps each). Delaying the hits shortened
time to first DMA by 0.368 ms, while idle before first DMA increased
by 0.330 ms. The two effects can coexist because the immediate
schedule was already overlapping host preparation with resident work.

**Resident waves.** Run dec17Issue/issue.py with PYTHONPATH set to
$RAW/dec17HandoffTrace/tools. Reconstruct mixed callbacks as in
dec17OverlapBound above. Take the last resident down projection
completion across both cards and subtract it from first DMA start.
For repository format, hits finished before or at DMA start in
9,487/9,491 mixed callbacks. Median gap 80.38 µs. The resident
projection envelope union was 1.682 ms/step, including 0.385 ms
concurrent with memory queries. English had 3,454/3,456 and 83.31 µs,
with 0.165 of 0.635 ms overlapping queries. Earlier code immediate
versus delayed moved the median gap from +94.72 to −103.79 µs.
The resident envelope expanded from 1.722 to 2.470 ms/step while
its overlap with queries fell from 0.314 to 0.221. Extra DMA overlap
alone overstates recoverable latency.

**What happens after the query?** dec17Lead/stage.py uses the same
PYTHONPATH. Correlate first DMA by PID and CUDA correlation ID to
its submitting thread. Start at that thread's first memory query
return in the callback. Split at the final cudaEventSynchronize
before first copy submission, its return and cudaMemcpyAsync entry.
This uses a different query boundary from the first table. Times are
ms/step. Slot handling includes subsequent queries and Python work.
Chunk preparation includes worker wake-up and submission overhead.

| Trace | Slot with malloc/free | Other slot | Event wait | Prepare first chunk | API entry to DMA |
|---|---:|---:|---:|---:|---:|
| Repository before | 0.101 | 0.573 | 0.019 | 0.696 | 0.131 |
| Repository format | 0.157 | 0.522 | 0.018 | 0.675 | 0.125 |
| English key first | 0.131 | 0.174 | 0.007 | 0.290 | 0.047 |

The first copy thread waited a median 0.87–0.90 µs on its event.
Even deleting all first-chunk preparation and all slot handling
at unchanged other costs saves only 1.35 ms on repository format
and 0.60 ms on English. Neither can close the gap to 40 tok/s.
This rules out a ring-depth or first-copy-only campaign. Preserve
the free-space check, device budget and slot publication protocol.

### Can temporary protection reduce sustained reloads?

**Model.** Use dec17FormatCaptureCode and dec17FormatCaptureLong.
Each panel has six different prompts after the excluded first
generation. Start with the actual per-device slot order. Replay 511
scalar transitions per prompt in order, splitting by expert ID parity.
Keep all picks of a visit protected and use the same search across 32
frequency candidates. The simulated limit is each starting payload.
No growth unless specified. Compare simulations within the same row.
Allocator behavior, live growth and concurrent transfer rates are
outside this model.

Reproduce with run.sh in dec17Recent, dec17Increment,
dec17MissRecent and dec17AdaptiveMiss. Check data for per-request
results. The columns below are mean MiB per transition. Late uses
the last 383 intervals. All use the same score aging and saturation.

| Rule | Repository | Repository late | Long | Long late |
|---|---:|---:|---:|---:|
| Current frequency | 507.63 | 508.14 | 178.29 | 174.31 |
| Recent 2,048 distinct keys, +8 | 488.04 | 483.03 | 183.98 | 180.89 |
| Increase ordinary increment from 4 to 8 | 511.66 | 511.09 | 187.14 | 184.16 |
| New fills only, +8 for 1,024 touches | 492.05 | 489.38 | 179.53 | 175.74 |
| Same after at least 192 misses in previous 4,096 touches | 493.82 | 491.33 | 178.29 | 174.31 |

The recent-key screen resets at normal score aging. The fill-only
boost expires on another reference, eviction, age reset or after
1,024 further touches on that device. Never apply the temporary
bonus to permanent scores. The last row uses a per-device pressure
threshold (4.69%). It starts disabled. A threshold of 128 already
increased simulated long traffic. The 192 threshold was selected on
these panels. Neither workload is an independent holdout.

**Sensitivity.** dec17Grace/run.sh separately implements the last
rule as a WindowFrequency subclass and uses replay_small_stages.
At zero extra capacity all 24 totals (two policies per prompt) match
the earlier replay to 0.001 MiB per transition. Alternate arm order
by prompt and reverse within each four-run group. Grant any growth
at the start to both arms. Values below are simulated, including the
extra CPU time in process_time_ns over both stripe replays. The
latter cannot directly predict GPU latency.

| Extra MiB per GPU | Repository before → trial | Extra CPU ms/step | Long before → trial | Extra CPU ms/step |
|---|---|---:|---|---:|
| 0 | 507.63 → 493.82 | 0.150 | 178.29 → 178.29 | 0.074 |
| 512 | 498.80 → 485.36 | 0.148 | 173.61 → 173.61 | 0.060 |
| 1,024 | 489.99 → 477.22 | 0.118 | 169.24 → 169.24 | 0.067 |
| 2,048 | 472.35 → 461.07 | 0.113 | 161.41 → 161.41 | 0.075 |

At 53.6 GiB/s on one link 13.81 MiB is only 0.252 ms. Even if
the entire transfer saving translated into latency, subtracting
the observed CPU increment leaves about 0.10 ms on code. Simulated
long traffic stayed unchanged on all six inputs at each budget.

**Measured screen on core-1.** dec17GraceTrial/run.sh starts from
731ab37 and the dec17HandoffCode format recipe. edit.py inserts the
same Grace subclass used in dec17Grace/replay.py into an isolated copy
of the driver and substitutes it only in prompt_frequency. Control
2147202c7d68, trial 2fb5815ef406, CUDA 7f29667ce345, host
893193a77653. The added policy is identified by the archived source
hash, outside generation.json. Both use SCAN_FORMAT_BANDS=1 and
`bash tools/benchmark_small_campaign.sh extended`. One process per
arm, collected at different times. Exclude the first request. For
each remaining request include every interval after the first token.
Use the same 128 and 383 split as the maintained format screen.

| Repository 8K | Earlier format | With temporary protection |
|---|---:|---:|
| Upload MiB/transition | 455.80 | 444.82 |
| Decode pooled tok/s | 27.705 | 27.782 |
| Median and range | 27.38 [26.34,30.21] | 27.44 [26.34,30.18] |
| Early / late tok/s | 27.21 / 27.87 | 27.08 / 28.03 |
| ITL p50/p95/p99 ms | 33.88/52.83/66.18 | 33.93/52.20/65.23 |
| Prefill tok/s | 906 | 911 |
| Median TTFT s | 9.100 | 9.069 |
| Board J/transition | 12.27 | 11.55 |
| Six requests s | 164.94 | 164.34 |

All seven generations matched tokens, both logit digests, prompt picks
and remote counts. The scratch driver passed 89 refill tests. No
observed process filesystem inputs or fresh storage traffic. Trial
peaks 92,162/92,726 MiB sampled and RSS 374,790,084 KiB. Both devices
returned to idle. Service state was unchanged.

**Reject integration.** Uploads dropped 2.41%. The trial won on
four of six full decodes with a paired median of 0.080 ms saved per
interval. The later portion improved on all six, but the early portion
lost on four. A 0.28% overall change against a historical control
does not justify extra bookkeeping. No return control, long GPU run,
sanitizer or held-out claim for this abandoned screen.

**Remaining transfer opportunity.** dec17GraceFloor/run.sh repeats
the following command for Code/8192 and Long/21800. The striped
scalar report now adds frequency_bytes using the same seeds and
32-slot search as the driver. Cross-checked all twelve fresh totals
against dec17AdaptiveMiss to 0.001 MiB per transition. No change to
non-striped or joint replay.

```sh
python3 -B tools/replay_small_continuation.py --residency-floor \
  "$RAW/dec17FormatCaptureCode/capture/long8192"
```

| Fixed initial bytes, MiB/transition | LRU | Frequency | Compulsory | Offline reload | Offline minimum |
|---|---:|---:|---:|---:|---:|
| Repository | 574.34 | 507.63 | 187.14 | 61.91 | 249.05 |
| Long | 239.90 | 178.29 | 101.78 | 13.97 | 115.75 |

The ideal policy uses future routes and can evict part of an expert.
It is an optimistic bound, unavailable to inference. At fixed initial
capacity the 258.58 and 62.54 MiB gaps correspond to 4.71 and 1.14 ms
of serial service at 53.6 GiB/s. Live payload growth, staging cost and
overlapping links preclude using these values as throughput estimates.
Even the long-panel modeled headroom is small compared with the
5.14 ms needed to reach 40 tok/s from 33.18. Keep the two workloads
separate when ranking further decode work.

### Ordered value products with register lookahead

On the key-first 21,800-input trace, scalar value products account
for 3.775 ms of device time per decode transition. Each of the 48
layers launches a block per query head and 32 output channels. The
control waits at two barriers per 64 positions, including a serial
FP32 sum by one warp. Test overlapping that sum with future loads.
Keep scores, contiguous FP32 KV, sliding offset, gate, multiply
rounding and causal addition order fixed.

**Screen.** dec17PipeValues/run.sh (no register lookahead) tested
32/56/64/96 positions with alternating shared buffers. On GPU 0 the
96-position candidate took 230 µs against 248 at 21,800, but 631
against 552 at 32,768. Reject. dec17AheadValues/run.sh added loads
one tile ahead in registers and widths 128 and 160. All outputs
matched, including uneven tails. Choose 128 over 160 for similar
global time with 32 instead of 40 KiB of shared memory per block.

**Implementation.** Add only `-DIFN_SMALL_VALUE_LOOKAHEAD` to
dec17GateShiftFinal/key.sh. The 288-thread block stages two shared
tiles (control 256 threads and 8 KiB). Eight producer warps prepare
the next values and weights while publishing rounded products. A
ninth warp drains the previous tile. One uniform barrier per round
protects publication and reuse. No extra persistent allocation.
Only the single-query launch changes. The deferred pair kernel,
multi-row prefill, checkpoint and numerical profile stay unchanged.
The initial build reported an unused control kernel under strict
warnings. Mark the retained fixture control maybe_unused.

**Recheck.** dec17AheadBuild/run.sh, nv.so 7c04a97bbc6b,
regular.log / churn.log. CUDA event medians in µs on GPU 0, three
warm-ups then 16 samples per arm. Churn writes 256 MiB outside each
timed interval. This stresses locality without guaranteeing any
particular cache state.

| Positions | Repeated control / ahead / control | Churn control / ahead / control |
|---|---:|---:|
| 1,024 local at 21,800 | 16 / 14 / 16 | 31 / 16 / 31 |
| 8,192 global | 96 / 74 / 96 | 161 / 76 / 161 |
| 21,800 global | 248 / 188 / 248 | 410 / 193 / 410 |
| 32,768 global | 549 / 287 / 549 | 623 / 285 / 623 |

GPU 1 also measured 410 / 193 / 410 at 21,800 after churn.
Byte comparisons passed for 20 cases × two devices × two cache
conditions × three arms × 19 launches. Compute Sanitizer memcheck,
initcheck, synccheck and racecheck passed on both devices at 128
and 385 positions (full tile and partial drain after reuse).

dec17AheadBench/build.sh compiles the checked-in
test/inkling2_small_attention_bench.cu with single-query, GQA,
clip and lookahead. Both devices passed 24 additional direct value
comparisons apiece and 28 full attention cases apiece, each with
15 checked launches. This also covers both sides of the 8,192
boundary and the 32,768-position global and sliding cases.

**Full model.** dec17AheadLong/run.sh and dec17AheadCode/run.sh
under the raw campaign root. Run the existing key-first striped
schedule (7f29667ce345), lookahead (7c04a97bbc6b), then key-first
again. Same 893193a77653 host and f8145faad052 stage. Use
`bash tools/benchmark_small_campaign.sh extended` per process,
TC_TURNOVER=solo, SOLO_STRIPE=1, SCAN_RECYCLE=1, SCAN_KEEP_ROWS=32,
SCAN_RANK_TAIL=5416, DECODE_LOCAL_LRU=frequency, SPLIT_HEAD=0,
TC_OUTPUTS=512, REPEAT=7. See run.sh for the full pinned environment.

```sh
# From the corresponding raw directory, set LENGTH to 21800 or 8192.
python3 -B tools/benchmark_small_campaign.py compare-solo-crossover \
  --matched {before,ahead,after}/long$LENGTH/generation.json
```

Exclude the first generation, pool six fresh requests per process,
511 transitions each. Range spans different prompts. The midpoint
of the two controls estimates baseline drift across a single panel.
These are development comparisons with correlated observations.

| SUITE=dev, LENGTH=21800 | Before | Lookahead | After |
|---|---:|---:|---:|
| Decode tok/s | 32.890 | 34.982 | 33.084 |
| Per-request min / median / max | 31.34 / 32.96 / 34.95 | 33.55 / 34.74 / 37.63 | 31.79 / 32.95 / 35.29 |
| ITL p50 / p95 / p99 ms | 29.18 / 38.37 / 47.48 | 27.50 / 36.30 / 44.32 | 29.07 / 38.14 / 46.24 |
| Prefill tok/s | 2,092 | 2,093 | 2,098 |
| Expert MiB/transition | 147.15 | 147.18 | 147.13 |
| Board J/transition | 11.27 | 11.17 | 11.66 |
| Six requests s | 155.73 | 150.15 | 155.02 |

Lookahead beat both controls on all six fresh prompts. Decode
improved 6.05% against the midpoint and p99 fell by 2.54 ms.
Expert payload peaks were identical at 73,386,528,768 and
75,091,525,632 bytes on the two GPUs and 363,794,494,392 bytes
in the RAM tier. These counters exclude other process allocations.

| SUITE=corpus, LENGTH=8192 | Before | Lookahead | After |
|---|---:|---:|---:|
| Decode tok/s | 26.901 | 27.431 | 26.915 |
| Per-request min / median / max | 25.62 / 26.60 / 29.67 | 25.98 / 27.06 / 30.36 | 25.45 / 26.63 / 29.67 |
| ITL p50 / p95 / p99 ms | 34.34 / 55.91 / 77.17 | 33.63 / 55.04 / 78.04 | 34.28 / 55.69 / 77.36 |
| Prefill tok/s | 912 | 917 | 916 |
| Expert MiB/transition | 507.37 | 507.40 | 507.39 |
| Board J/transition | 12.39 | 12.35 | 12.52 |
| Six requests s | 167.84 | 165.37 | 167.58 |

Code improved 1.94%, winning six of six against both controls.
Pooled p99 worsened 0.78 ms against their midpoint. Peak expert
payload stayed at 76,187,381,760 and 77,946,126,336 bytes on GPU
and 367,279,138,528 bytes in RAM. The two suites differ in length
and content, so their difference cannot isolate context scaling.

**Decision.** Retain as an opt-in Small experiment. All 42 runs
including warm-ups matched the archived key-first panels on generated
IDs, both logit hashes, prompt picks and remote counts. No reported
swap or measured fresh process storage reads. Both GPUs returned
to idle, metrics active, inference service still inactive. These
panels cover B=1 ordinary decode only. No default, speculative or
serving promotion. The long panel still needs 3.59 ms per transition
to reach 40 tok/s. For code, prioritize exposed expert upload time
in slow steps given 507 MiB per transition and the p99 result.

### Dispatch cold scalar projections at local readiness

**Hypothesis.** Each GPU starts resident picks immediately. On a
miss, decode_rows in test/inkling2_small_text.py waits for both
uploaders before ifn_small_join_stripes dispatches remaining picks.
Can the faster GPU use the other one's remaining transfer time?

**Bound.** dec17ColdWave/detail.py on the immediate-launch traces
groups four staged banks per expert, then matches the last two
exact linear grids of each refilling device to its missing count.
The 48-byte descriptor and four bytes of order per missing pick
follow that device's final expert DMA. On the last device to finish
DMA, the interval to first cold kernel includes these components,
averaged over all 511 steps in ms per transition.

| Trace | Until descriptor | Descriptor | Until order | Order | Until kernel |
|---|---:|---:|---:|---:|---:|
| dec17HandoffTrace before | 0.347 | 0.006 | 0.517 | 0.006 | 0.094 |
| dec17HandoffTrace format | 0.333 | 0.006 | 0.484 | 0.006 | 0.090 |
| dec17GateShiftTrace trial | 0.123 | 0.002 | 0.153 | 0.002 | 0.034 |

These are GPU timeline gaps, including host and peer activity.
Only 2,145/9,955, 1,885/9,492 and 338/3,459 refill callbacks
respectively needed both links. Only these allow cold work to start
before the last DMA on the other GPU. The original delayed-hit
experiment combines picks differently and failed the suffix shape
check. Exclude it from this analysis.

**Experiment.** At 994bded run dec17ReadyBuild/run.sh. In a scratch
copy of test/inkling2_small_cuda_projections.cu, inside the slot
1 → 2 publication branch after the existing wave threshold, apply:

```cpp
if (work->independent_pair && work->pending_rows == 1) {
    for (int i = 0; i < ifn_small_router_top; ++i)
        if (work->pending_slots[work->ids[i]] == 1)
            return cudaSuccess;
    return ifn_small_flush_wave(work);
}
```

This submits the remaining local picks on the existing stream
after the last local descriptor. No change to ownership, slot
eviction, ordered return, join, projection math or scratch size.
The two-GPU check in test/inkling2_small_cuda_ep.py with
`--check-parallel` passed normally and under memcheck and initcheck,
including abort and retry. Same compiler options as dec17AheadBuild.

**Untraced.** dec17ReadyCode/run.sh repeats the previous repository
panel with lookahead as control. SHA-256 prefixes 7c04a97bbc6b,
1ae0d78dd612 and 7c04a97bbc6b. Use the same comparison command
with {before,ready,after} and LENGTH=8192.

| Metric | Before | Local ready | After |
|---|---:|---:|---:|
| Decode tok/s | 27.438 | 27.635 | 27.447 |
| ITL p50 / p95 / p99 ms | 33.61 / 55.09 / 76.48 | 33.41 / 54.47 / 75.76 | 33.61 / 54.98 / 76.74 |
| Prefill tok/s | 914 | 916 | 917 |
| Expert MiB/transition | 507.42 | 507.42 | 507.39 |
| Board J/transition | 12.20 | 12.28 | 12.32 |
| Six requests s | 165.50 | 164.60 | 165.31 |

All 21 matched archived predictions, prefill and decode logit hashes,
prompt picks and remote counts. Same expert payload peaks as the
previous code panel. No reported swap or fresh storage reads.
Five of six measured requests beat both controls. Pooled throughput
rose 0.70% against the midpoint and pooled p99 fell 0.85 ms.

**Trace cross-check.** dec17ReadyTrace/run.sh uses PROFILE_WARM=1
with profile-extended. Both warm continuations passed the existing
reference checks against dec17ReadyCode. Run on both before and ready:

```sh
python3 -B tools/analyze_small_submit.py --decode --suffix \
  "$RAW/dec17ReadyTrace/ready/long8192.sqlite"
```

The suffix check requires one gate/up and down wave for the exact
number of misses per refilling device, starting after its last weight
transfer. For each callback, measure the positive gap from last DMA
across both GPUs to first cold projection and the tail until last
cold projection completion. Measure overlap against actual DMA
intervals. Exclude activation and peer copies from projection time.
Cross-check controls in dec17ReadyAnalysis/run.sh also returned zero
cold overlap on the three immediate traces above and dec17ColumnsTraceCode.

| First fresh request, 511 transitions | Before | Local ready |
|---|---:|---:|
| Callbacks with uploads to both GPUs / all refills | 2,145 / 9,956 | 2,146 / 9,956 |
| Cold wave started before peer finished | 0 | 1,979 |
| Cold linear kernels during DMA, ms/step | 0 | 0.062 |
| Positive gap, ms/step | 0.934 | 0.483 |
| Tail, ms/step | 1.619 | 1.259 |
| Both GPUs idle in entire drain, ms/step | 1.529 | 1.258 |

**Decision.** Leave this schedule in scratch. The trace shows
earlier submission and a shorter drain, but only 31.7 ms of cold
linear execution overlapped expert copies across the entire capture.
Both moved 309,383,774,208 pinned bytes. Exposed expert DMA remained
5.98 s versus 6.17 s, so overlap alone cannot explain the difference.
The gap, tail and idle columns intersect. Timing under profiling
cannot establish the untraced effect size. The single crossover
does not justify coupling cache publication to scalar dispatch.
Both cards returned idle and the service state was unchanged.

### Decode eviction versus prefill retention with value lookahead

**Question.** Can eviction reduce recurring uploads after the first
128 intervals? Does eight-band retention still improve handoff after
the attention change? Keep an ordinary B=1 request, the same checkpoint,
layer and expert ownership, pinned ring sizes and 512 outputs.

**Fixed payload screen.** Use dec17FormatCaptureCode and
dec17FormatCaptureLong, prompts 1–6. Start from the recorded
per-device slots, with no allowance for growth. Preserve held picks,
the ID-parity split and the 32-candidate slot match unless stated.
Reproduce with run.sh in dec17History, dec17HistoryFresh and
dec17HistoryHeads. The latter replays only the expert IDs, initial
placement and prompt counts extracted onto the controller. An initial
controller script reset the age window to zero, duplicating the control.
Discarded that run. haz2.py asserts nonzero candidate windows.
The three controls agree on both panels. Values are simulated mean
upload MiB/transition, each prompt weighted equally. Late is 128–510.

| Rule | Code | Code late | Long | Long late |
|---|---:|---:|---:|---:|
| Current 65,536 touches | 507.63 | 508.14 | 178.29 | 174.31 |
| Age every 16,384 | 496.45 | 494.44 | 199.85 | 202.74 |
| No aging | 520.52 | 525.33 | 177.16 | 172.81 |
| Slot search up to 128 | 514.03 | 514.17 | 187.19 | 182.21 |
| No prompt seed | 534.80 | 534.87 | 208.24 | 208.13 |
| Seed min(28, floor(sqrt(picks))) | 513.53 | 514.32 | 175.97 | 172.06 |
| Miss increment 8, hit 4 | 505.66 | 502.89 | 189.03 | 186.66 |
| Hit increment 8, miss 4 | 522.44 | 527.80 | 177.79 | 173.66 |
| Age discount at queue heads, 2,048 | 491.26 | 487.08 | 184.28 | 181.79 |

For the last row, consider the oldest eligible key from each
score queue up to 12 points above the first eligible score. Subtract
one point per 2,048 local touches since last use, capped at 12.
Unvisited keys start at time zero. Search for a matching format
from the chosen bucket. This increases the mean number of code
fills without a matching final eviction from 437 to 639. Even
the 16.37 MiB/step decrease is only 0.30 ms at an isolated
53.6 GiB/s link, before accounting for search time. Reject these
changes. These simulations do not predict allocator timing or PCIe
overlap. Compare the live panels separately.

**Live crossover.** dec17BlendCode and dec17BlendLong use
dec17AheadBuild/nv.so (7c04a97bbc6b), host 893193a77653 and
stage f8145faad052. Use the preceding lookahead recipe and
`bash tools/benchmark_small_campaign.sh extended` in fresh processes
with SCAN_FORMAT_BANDS=0, 1, 0. No prefix reuse. The only candidate
change is the prefill retention order. The first generation per
process warms the cache, then six different prompts contribute
3,066 timed decode intervals. Split each request after the first
128 intervals before pooling, giving 768 early and 2,298 late
observations. The prefill result produces token one. Use the
updated solo_phase report for both outer comparisons, for example:

```sh
for arm in before after; do
  python3 -B tools/benchmark_small_campaign.py compare-solo-window --format-bands \
    "$RAW/dec17BlendCode/$arm/long8192/generation.json" \
    "$RAW/dec17BlendCode/format/long8192/generation.json"
done
```

Raw aggregation in dec17BlendReport/run.sh. ITL values in ms.
First ITL is the median time **after** token one until token two.
Early and late cells pair pooled decode tok/s with nearest-rank p99.

| Arm | Prefill tok/s | Decode tok/s | MiB/step | First ITL | Pooled p99 | Early | Late | Six requests s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Code 8K before | 911 | 27.121 | 507.41 | 177.08 | 76.90 | 24.27 / 103.77 | 28.23 / 64.70 | 166.99 |
| Code 8K format | 916 | 28.271 | 455.79 | 53.66 | 65.39 | 27.78 / 67.19 | 28.44 / 64.80 | 162.09 |
| Code 8K after | 916 | 27.432 | 507.40 | 167.79 | 76.52 | 24.58 / 103.24 | 28.54 / 63.51 | 165.42 |
| Long 21,800 before | 2,100 | 35.118 | 147.17 | 58.87 | 43.66 | 33.06 / 50.37 | 35.86 / 40.87 | 149.59 |
| Long 21,800 format | 2,096 | 35.168 | 143.25 | 45.33 | 42.73 | 33.53 / 46.54 | 35.75 / 40.44 | 149.57 |
| Long 21,800 after | 2,100 | 35.060 | 147.17 | 59.58 | 43.45 | 33.06 / 50.30 | 35.78 / 39.95 | 149.74 |

All 42 generations matched the archived dec17GateShiftCode and
dec17GateShiftLong lanes on token IDs, both logit hashes, prompt picks
and remote counts. No observed swap or fresh storage traffic.
Peak expert payload rose by at most 26 MiB per device at unchanged
budgets. Code board J/transition was 12.01 / 12.15 / 12.32 and long
11.21 / 11.15 / 11.17. Both GPUs returned idle with metrics active
and inference still inactive.

**Decision.** Keep format bands available for short code completions
in this experimental profile. Relative to the midpoint, code uploads
fell 10.17%, early decode improved 13.72%, and pooled decode improved
3.65%. Mean TTFT was 8.99 / 8.94 / 8.94 s. Late code throughput and
p99 do not beat both controls. Long improved only 0.23% overall and
mean TTFT rose 17 ms. These are development prompts, one rotation
per workload. No default change. At the observed late rates, reaching
40 tok/s still requires removing about 10.16 ms per code transition
and 2.97 ms per long transition. Further handoff tuning cannot supply
those savings.

### What sets the sustained decode tail?

**17 December, core-1, 8e40d09.** dec17BlendTrace/run.sh used
PROFILE_WARM=1 SCAN_FORMAT_BANDS=1 bash tools/benchmark_small_campaign.sh
profile-extended with the previous format builds and prompts. One traced
512-output solo request per family. Reconcile Code/long8192.sqlite
and Long/long21800.sqlite against the corresponding dec17Blend{Code,Long}
format/longN directories with analyze_small_campaign.py --warm-continuation.
The generation checks passed. dec17ServiceOverlap/run.sh splits each
trace at 128 transitions and ranks ifn_scalar_step spans separately
in each window. No pageable expert bytes. These timings include tracing
and exclude gaps between steps. Use the untraced rotation above for rates.

| After transition 128 | Steps | Wall ms | Both idle ms | Expert DMA outside kernels ms | Expert MiB | Expert linear kernel union ms |
|---|---:|---:|---:|---:|---:|---:|
| Code rest | 363 | 37.05 | 12.12 | 9.12 | 439 | 5.27 |
| Code slowest | 20 | 72.31 | 20.48 | 35.21 | 1,797 | 5.91 |
| Long rest | 363 | 29.77 | 9.45 | 2.82 | 129 | 5.04 |
| Long slowest | 20 | 38.83 | 12.43 | 8.61 | 404 | 5.27 |

In these traces the increase in exposed expert DMA accounts for 74%
and 64% of the respective wall-time gaps. The two largest cumulative
kernel costs per late step were BF16 projection (7.92 ms each workload)
and expert linear (7.57 / 7.44 ms). Cumulative times count concurrent
work on both devices.

For each layer with uploads on both GPUs, measure first DMA start to
last DMA finish. Decompose this interval on the last-finishing GPU
into start delay, transfer time and gaps between its transfers.
Aggregate by sums. Both busy is the intersection of the cards' expert
copy intervals divided by summed envelope duration. This overlaps
kernel work and must not be added to wall time. The analyzer emits
stripe_service for the whole trace by duration bucket and card count.

| Dual uploads only | Layers/step | Delay + busy + gaps ms/step | Both busy | Total GiB/s |
|---|---:|---:|---:|---:|
| Code rest | 2.69 | 0.39 + 1.99 + 0.40 | 37.9% | 46.47 |
| Code slowest | 17.70 | 1.03 + 19.76 + 4.80 | 41.9% | 45.40 |
| Long rest | 0.44 | 0.12 + 0.24 + 0.05 | 22.7% | 43.09 |
| Long slowest | 2.45 | 0.54 + 1.62 + 0.31 | 27.6% | 43.09 |

One-card refill envelopes delivered 39.4–41.9 GiB/s. The aggregate
107.1 GiB/s pinned-copy benchmark substantially overstates what these
uneven layer refills achieve. Measure replay with identical per-layer
payloads, first pre-pinned and then with normal staging, before proposing
a split-expert layout. The trace alone cannot separate contention,
packing delays and load imbalance.

**Rejected projection screen.** dec17FixedShape3/run.sh tested fixed
4608/2304 columns and direction, unroll 1/2/4/8 and 2/4/8 warps on
synthetic resident banks on both devices. Three warm-ups, 12 samples
of 32 launches, alternating order, 1/2/4/6/8 picks. All sampled final
outputs matched control bytes. GPU 0 four-pick medians in microseconds
for control / fixed unroll 4 with two warps / control were NVFP4 gate-up
56.67 / 54.65 / 58.46 and down 29.57 / 28.53 / 30.85, MXFP8 gate-up
98.70 / 99.91 / 99.85 and down 46.74 / 47.71 / 48.12. Mixed results
do not justify another kernel variant. No inference changes.

### How much does pinned backing recover at fixed misses?

**17 December, core-1, d81d4e8 plus this fixture.** Use the two
dec17BlendTrace captures above. dec17LinkReplay/run.sh holds the GPU
reservation and checks both UUIDs before each run. After the same
guards, for each trace and its checked continuation report run

```bash
C=/usr/local/cuda-13.5
gcc -O3 -std=c11 -pthread -Wall -Wextra -Werror -I"$C/include" \
  test/inkling2_small_link_replay.c -L"$C/lib64" -Wl,-rpath,"$C/lib64" -lcudart -o replay
python3 -B tools/analyze_small_link.py "$trace" "$report" >visits
timeout 360 taskset -c 6,7 ./replay <visits >times
python3 -B tools/analyze_small_link.py "$trace" "$report" --replay times
```

Code.txt and Long.txt contain 9,492 and 3,478 nonempty visits. Export
reconciles all bytes and preserves step, layer, format and both miss
counts. Use 512 MiB rotating synthetic source per card per backing,
1 GiB total pinned plus the two 6 MiB teams. Eight 32 MiB destinations
per GPU. Verify returned bytes before timing for both formats on both
cards in all three modes. Launch both owners together at each layer.
The staged arm uses ifn_stage_upload. Pinned chunks preserve 1 MiB
tiling and event waits. Pinned banks use four copies per expert.
Every arm drains per expert. Four rounds alternating forward/reverse.
dec17LinkQA reran strict build and a two-layer smoke after input parser
hardening, checked truncated input rejection and reproduced both
summaries. Both cards idle afterward, metrics active.

Median of four rounds. Time is summed first-active-owner start to
last-active-owner return per layer divided by 511 steps, including
zero-miss steps. Late buckets keep the original trace ranking.
Bandwidth uses total bytes divided by summed intervals by visit type.

| Trace / source | Mean ms/step (range) | Late rest / slowest ms | One / both cards GiB/s |
|---|---:|---:|---:|
| Code staged | 11.681 (11.678–11.684) | 9.65 / 39.57 | 43.46 / 46.11 |
| Code pinned chunks | 8.909 (8.903–8.916) | 7.55 / 26.81 | 49.70 / 82.63 |
| Code pinned banks | 8.434 (8.425–8.442) | 7.15 / 25.32 | 52.47 / 87.41 |
| Long staged | 3.427 (3.425–3.444) | 2.84 / 8.82 | 43.87 / 47.40 |
| Long pinned chunks | 2.829 (2.828–2.832) | 2.37 / 7.02 | 49.73 / 88.64 |
| Long pinned banks | 2.679 (2.678–2.685) | 2.25 / 6.66 | 52.50 / 93.79 |

Removing host staging recovered 2.77 of the 3.25 ms code difference
and 0.60 of 0.75 ms long. Copy size alone has less leverage. No
kernels, allocator, eviction or Python dispatch compete here. The
barrier removes original launch skew. Pin registration and first
touch precede timing. These measurements cannot be subtracted
directly from observed token intervals.

**Budget sensitivity.** Average staged minus pinned-bank interval per
visit over the four rounds. Sum by layer over steps 0–127. Enumerate
counts of NVFP4 and MXFP8 layers fitting 61,420 MiB at 384 experts
per layer, using the best layers by summed difference for each count.
With code training this selects 2,3,1,18,29,4,0,35,11. Credit only
those visits in steps 128–510 and divide by 383. Estimated savings
are 0.602 ms code and 0.073 ms long. Long training selects
34,31,38,39,35,33,32,37,28 for 0.510 ms code and 0.177 ms long.
Even crediting all layers recovers only 3.109 / 0.675 ms respectively
in this replay. No whole-layer pin policy change. Prioritize reducing
miss bytes and overlapping independent work before increasing locks
on host RAM. Pinning alone cannot close the measured 40 tok/s gap
under this model.

### Can the existing lock budget cover expensive decode misses?

**17 December, core-1 CPU replay at ea10122 plus this analyzer.**
Use dec17PinCarry/run.sh. For each of the same two format captures,
check every measured fill against picks, parity and tier counters.
Use the first request only to seed the previous-set comparison.
Pool bytes and dual-upload visits over requests 1–6, 511 steps each.

```sh
python3 -B tools/analyze_small_pins.py --pin-mib 61420 "$RAW/dec17FormatCaptureCode/capture/long8192"
python3 -B tools/analyze_small_pins.py --pin-mib 61420 "$RAW/dec17FormatCaptureLong/capture/long21800"
```

Per request rank experts within each format by count, then by key.
Enumerate feasible MXFP8 counts and fill remaining space with NVFP4,
maximizing count times payload. Prompt uses all prompt demand.
Nonresident removes both GPU sets at decode entry before ranking.
Previous uses the preceding nonresident selection unchanged. Oracle
uses actual future miss counts and bounds static byte coverage only.
No future routes enter the other policies. Allow 12 MiB for staging.
The model counts payload and ignores page rounding, host availability,
registration and overlap. Pinning changes how bytes reach the GPU.
Every column still transfers 455.79 / 143.21 MiB per transition.

| Panel | Prompt | Nonresident | Previous | Oracle | Newly selected GiB/request |
|---|---:|---:|---:|---:|---:|
| Code | 0.74% | 40.43% | 22.43% | 67.83% | 43.85 |
| Long | 0.08% | 70.13% | 29.68% | 97.77% | 41.52 |

Only 15.53% / 48.21% of visits uploading to both cards had every
miss covered by nonresident selection. This matters because the
largest staging penalty in dec17LinkReplay occurred on those visits.
The current prompt's final resident set becomes known at handoff.
Paying to lock or copy over 40 GiB then could consume the gain.
Reject ranking by raw prompt frequency. Require measured handoff
cost on the next experiment before changing the host tier.

**Eviction screens.** dec17Pressure2 and dec17Spacing replayed the
same extracted demand, initial order and routes (SHA-256 e60902efc56c
prefix). Hold initial payload fixed and compare with the 507.63 /
178.29 MiB frequency simulation. Halving scores after 1,024 misses
in addition to normal aging gave 499.55 / 181.33 and increased code
unmatched allocations from 437 to 537 per request. At 3,072 misses
it gave 503.44 / 178.29. Crediting a use within eight steps with
eight points and other uses with two gave 533.62 / 174.07. Reject
these variants. Neither pressure nor reuse spacing justifies a new
runtime policy.

**Capacity sensitivity.** dec17FloorFormat reproduced the earlier
249.05 / 115.75 MiB future-aware floor with fixed starting payload.
dec17FloorFull instead grants both configured limits of 75,776 and
81,920 MiB immediately with identical starting keys. Frequency then
moves 380.25 / 113.84 MiB and the byte-granular oracle needs 209.57 /
101.78 MiB. The latter long result equals first fills alone.
Reproduce with replay_small_continuation.py --residency-floor and
--budget-mib 75776 81920. This optimistic limit ignores the free
space guard and active allocations. Never compare the live allocator
directly to either simulated policy as a measured speedup.

### Does refreshing nonresident pins at handoff pay?

**17 December, core-1, b22b220 plus this fixture.** Reject synchronous
refresh for the 511-step horizon. This is a staged-transfer replay and
a separate host cost screen. There is no change to generation.

For dec17MixLink use the link replay build and reservation guards
above. Export the nonresident policy's per-device bit masks with bit
zero for the first upload of a visit. Keep layer order, device, miss
order and size. Replay four paired rounds reversing arm order each
round. The control stages every miss and the trial sends selected
misses from pinned banks. Verify synthetic bytes before timing,
reject out-of-range masks and preserve the original three-arm smoke.
Use runs 1 and 4 of each format capture as a development screen.
dec17MixReport rechecks the masks and all upload counts and reads both
owners' start and finish timestamps. Example within the guarded shell
with D set to the capture directory and OUT a fresh directory:

```sh
python3 -B tools/analyze_small_pins.py --export "$OUT" "$D"
for n in 1 4; do
  taskset -c 6,7 ./replay --mixed <"$OUT/$n.txt" >"$OUT/$n.out"
done
python3 -B tools/analyze_small_pins.py --replay "$OUT" "$D"
```

Savings are median paired differences in summed active-owner wall
intervals. Break-even divides newly selected bytes by that saving.
Previous selections carry over for free, including from unmeasured
requests. Host cost uses the fastest measured copy method below,
scaled linearly with payload. Times in seconds per request.

| Request | Transfer saving | New GiB | Required GiB/s | Estimated copy cost |
|---|---:|---:|---:|---:|
| Code 1 | 0.638 | 47.35 | 74.3 | 1.029 |
| Code 4 | 0.427 | 36.51 | 85.5 | 0.793 |
| Long 1 | 0.196 | 42.37 | 215.7 | 0.921 |
| Long 4 | 0.124 | 43.27 | 350.3 | 0.940 |

**Host screen.** dec17RefreshSpread/run.sh builds
test/inkling2_small_pin_refresh.c with the link replay flags replacing
-pthread with -fopenmp. Run under the same dual UUID guard:

```sh
OMP_DYNAMIC=FALSE OMP_PROC_BIND=TRUE \
OMP_PLACES='{4},{12},{28},{36},{44},{52},{60},{6},{5},{13},{29},{37},{45},{53},{61},{7}' \
taskset -c 4,12,28,36,44,52,60,5,13,29,37,45,53,61,6,7 ./refresh
```

32 NVFP4 and 16 MXFP8 payloads, four aligned banks each, 1,098,842,112
bytes of touched anonymous source and an equally sized portable pinned
destination. Discard round −1 and use median times across five rounds.
Register/release separately reached 19.97/51.98 GiB/s and combined
14.43 GiB/s. Whole banks with 1/2/4/8/16 workers reached
16.65/28.75/40.12/37.27/36.81 GiB/s. Stripes within each bank
with 8/16 workers reached 39.78/46.01 GiB/s. Every copy passed memcmp.
Earlier dec17Refresh used the default core order and whole banks only,
peaking at 36.98 GiB/s. GPU memory returned to 2/26 MiB and metrics
stayed active.

No actual checkpoint registration, 60 GiB pin allocation or GPU
compute in the handoff test. Large fragmented file mappings, host
contention and real overlap could change the result. A future scheme
would need to avoid repacking most bytes, amortize across requests
or overlap earlier with prefill without harming first-token latency.

### Can another independent history cover expert transfers?

**17 December, core-1, dc7d81e plus these probes.** Two different
experiments address the schedule and transport separately.

**Fixed B=2 timeline.** Reuse the archived two-owner C/docs capture,
127 transitions for each lane. The analyzer first runs the existing
reference, upload, ordering and callback checks. dec17ReadyTime2/run.sh:

```sh
python3 -B tools/analyze_small_ready.py \
  "$RAW/dec17OverlapNs/protected/pair8192.sqlite" \
  "$RAW/dec17StageScreen/protected/pair8192"
```

On GPU 0 the head callback starts before reacquiring the owner. Match
the full vocabulary BF16 grid to each callback. On GPU 1 measure from
the end of the synchronous handoff to entry of layer 24. At each
boundary intersect that window with expert DMA on the destination
only. Cap the intersection by the duration of the head kernel or the
union of layer 24 kernels before the first expert post, respectively.
This optimistically permits fragmented execution, immediate submission
and independent buffers. Host delays after handoff are included.

| Destination and candidate | Windows with DMA | DMA intersection | After work cap | Capped ms/transition |
|---|---:|---:|---:|---:|
| GPU 0 output head | 134/254 | 469.35 ms | 136.80 ms | 0.539 |
| GPU 0 next step after head | 0/252 | 0 | 0 | 0 |
| GPU 1 first attention | 102/254 | 388.59 ms | 19.30 ms | 0.076 |

The 254 head kernels took 284.64 ms and the first attention kernels
48.08 ms. Destination expert DMA took 2.898 / 2.745 seconds. The
capped windows are 4.7% / 0.7% of those respective durations. Never
add across GPUs or interpret as measured speedup. Changing the
dispatch order could open other windows. A separate stream for just
these two operations cannot explain the throughput gap on this trace.

**Continuous transfer screen.** dec17Sat/run.sh tested a scratch
fixture. dec17SatReturn/run.sh repeated it with the checked-in
inkling2_small_link_replay.c built as above. dec17SatMean/run.sh
adds the mean-seeded B=8 schedule. Exclude the first cohort from each
protected/pair8192/interleaved.json. Check all lanes have the declared
output count and every refill is staged. Compute NVFP4 and MXFP8
counts separately from device counters and exact bank sizes, checking
against misses. Scale to 128 aggregate transitions and round each
count. After dual UUID guards, supply GPU 0 NVFP4, GPU 1 NVFP4 and
GPU 1 MXFP8 counts to the fixture. The layer cut puts all MXFP8 on
GPU 1. Both owners begin together, spreading the MXFP8 copies evenly
without layer or per-request barriers. Preserve per-expert drains.

```sh
taskset -c 6,7 ./replay --continuous 2813 1304 685   # dec17OverlapS512
taskset -c 6,7 ./replay --continuous 2907 2190 990   # dec17BoundFour
taskset -c 6,7 ./replay --continuous 4280 3114 1488  # dec17CompactEight4
taskset -c 6,7 ./replay --continuous 3977 2927 1365  # dec17WideMean
```

Rows give round, mode (0 staging, 2 pinned), device, start and end ns.
Use 128 divided by median elapsed seconds across four reversing rounds,
from earlier start to later finish. These are **transfer-only transition
equivalents per second**. Actual decode rates in the first column are
historical independent-request runs with different prompt mixes and
lengths. No generation occurred in this test.

| Group | Prior decode | Staged (range) | Pinned | Target |
|---|---:|---:|---:|---:|
| B=2 | 34.55 | 77.12 (76.68–77.48) | 142.75 | 65 |
| B=4 | 35.95 | 59.35 (59.30–59.50) | 100.88 | 90 |
| B=8 sum | 27.50 | 40.58 (40.42–40.74) | 69.17 | 120 |
| B=8 mean | 28.71 | 43.68 (43.42–43.85) | 74.37 | 120 |

Scratch staged medians for the first three were 76.74, 58.33 and
40.57. The maintained build sustained 53.48–54.01 GiB/s aggregate
staged and 90.89–99.98 GiB/s pinned. All sampled synthetic round
trips passed. The fixture also rejected an oversized count and passed
the old fixed and mixed schedule smokes. GPUs returned to idle and
monitoring stayed active.

**Decision.** At these rates and traffic ratios the B=4 path needs
at least 34% fewer staged bytes to reach 90. B=8 mean needs 64%
fewer staged bytes or 38% fewer even from fully pinned sources for
120. This assumes unchanged bandwidth and complete overlap with
compute. A different transfer strategy or placement changes the
calculation. No claim of a hardware limit. Keep the current pipeline
as control. Before building another scheduler, compare these required
reductions against offline minimum demand at the actual B=4 and B=8
capacities. For B=2 focus on simultaneous computation and movement
within each stage, beyond advancing just the head and first attention.

### Can eviction alone put stage pairs within the transfer targets?

**17 December, core-1.** Repeat the B=4 sum and B=8 mean prompt
scores from dec17BoundFour and dec17WideMean with route recording.
The hardware, kernels, cache policy and 24/24 split stay fixed. Each
stage handles two independent histories at a time. Record resident
keys at prefill handoff, the sixteen ordered selections and absent
IDs before each layer visit, then the end payload. Trace overhead
can change pair arrival order. Use these runs for bytes only.

Raw scripts, instrument.patch, stage.so and routesN.json are under
dec17BoundTrace and dec17WideMeanTrace. Both use native.so
effd35b61ca0, layerhost.so 00ea580dc5fa and stage.so f8145faad052
(SHA-256 prefixes). Run the following from the repository with RAW
pointing to the campaign root. dec17CapFull contains the replay output.
The initial dec17CapAnalysis and dec17CapCurrent attempts stopped on
an obsolete WindowFrequency constructor in scratch. Use the complete
current Python tools and test helpers together.

```sh
for tag in Bound WideMean; do
  d="$RAW/dec17${tag}Trace"
  test -f "$d/passed" || exit 1
  python3 -B tools/replay_small_stages.py --capacity \
    "$d/protected/pair8192/interleaved.json" "$d" > "$tag.jsonl" || exit 1
done
```

Exclude the first cohort. Sum both device counters and divide by
total timed transitions, 127 per lane. Prompt length 8,192, output
length 128. All traffic below is expert payload in MiB per transition.
Reconcile misses, hits, total bytes and MX bytes per device before
replay. At each visit protect the full pair union. The offline model
can evict fractions of experts in farthest-next-use order. It knows
every subsequent route, which a running decoder cannot do.

* End payload grants each stage its recorded final payload from the
  beginning. This is a sensitivity test since capacity varies.
* Full cap grants all 74 and 80 GiB to the respective stages from
  the start, preserving exactly which experts prefill left resident.
* Ideal start also gives free choice of initial contents. Subtract
  at most one cache fill from the empty-start minimum per GPU.
  This is a lower bound with no charge for arranging that placement.

| Width | Steps | Actual (cohort range) | First absent | Lost before first use | Reload | End payload | Full cap | Ideal start |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B=4 | 3,048 | 922.53 (630–1,163) | 296.62 | 61.17 | 564.73 | 523.63 | 464.07 | 341.67 |
| B=8 | 2,032 | 1,255.57 (1,080–1,431) | 205.51 | 35.70 | 1,014.36 | 669.88 | 535.26 | 462.38 |

First absent means first use of an expert missing at handoff.
Reloads account for 61% and 81% of uploads. Actual GPU 0/1 demand
was 388/535 and 531/725 MiB. Average end payloads were 70.75/73.42
and 66.88/69.50 GiB. Even granting end payload immediately, the best
of the four online seed scales and unseeded replay used 898.25 and
1,255.50 MiB. These estimates omit allocation and compute time.

At 53.48 and 53.56 GiB/s aggregate staged, budget = GiB/s × 1,024
divided by target transitions/s. B=4 at 90 allows 608.48 MiB. This
leaves room in the offline model, but requires eliminating about
79% of the difference from actual to the end-payload floor. B=8 at
120 allows 457.05 MiB. Even the full-cap model with recorded initial
contents tops out at 102.47 transitions/s for copies alone. Free
initial placement raises that to 118.62. The latter is close enough
that bandwidth variation could reverse the comparison. Two warm
cohorts cannot establish a hardware ceiling.

**Decision.** Stop tuning the frequency divisor for these targets.
A B=8 experiment needs faster delivery or a change in the visit order
or placement. At current traffic even the earlier pinned-only control
fell short. First evaluate a bounded overlap experiment on B=2, with
identical cache budgets and independent outputs. Keep the 24/24 control.
No inference or scheduling changes here.

All 28 B=4 and 24 B=8 lanes including warm-up matched independent
dec17FourExtend and dec17WideOracle on prompt IDs, output IDs, both
logit digests and recorded pick counts. Neither run reported swap.
Both GPUs returned idle, monitoring active, inference still inactive.

### How much DMA can same-layer B=2 projections hide?

**17 December, core-1, 6fdb040 plus analyzer changes.** Measure the
opportunity before changing the resident-wave launch. On each GPU
separately, within each mixed scalar callback, allow the two resident
linear kernels to slide freely across the expert DMA union. Subtract
existing overlap. Then allow the two cold linear kernels to overlap
only copies after the first missing expert is fully present. Grant
the entire cold wave at that instant, including the last expert, and
allow arbitrary fragmentation. Cap the combined overlap by the DMA
union. This deliberately overstates what a real schedule could save.
Keep all-miss fallback and all-hit execution unchanged.

Start with dec17OverlapLimits/run.sh and the previous 128-output
dec17OverlapNs trace. Then use dec17MatchProfile/run.sh for a fresh
512-output profile of dec17OverlapS512. The scratch benchmark shell
selects scalar for the three-pair Nsight capture, as in dec17OverlapNs.
Same 8,192-token inputs, staged 1 MiB chunks, 32-candidate slot search,
native NVFP4x4 prefill, no accessible peer mapping. CUDA, host, staging
and driver SHA-256 prefixes 98a1d4af17a9, 00ea580dc5fa, f8145faad052
and 1003f4f82e59. The complete three-pair panel passed the serial
checks. Profile only the first warm C/docs pair. Reproduce
dec17MatchedLimit/measured.json with:

```sh
python3 -B tools/analyze_small_campaign.py --stages \
  "$RAW/dec17MatchProfile/protected/pair8192.sqlite" \
  "$RAW/dec17OverlapS512/protected/pair8192"
```

All callback sequences, expert bytes and misses reconciled. Divide
projection_overlap nanoseconds by total transitions on both lanes
and 1e6. Times below are ms per useful transition on the named GPU.
Combined includes resident. Never sum columns across devices.

| Outputs per lane | GPU | Mixed | Multiple misses within mixed | Extra resident | Extra combined |
|---|---:|---:|---:|---:|---:|
| 128 | 0 | 4,015 | 1,990 | 1.608 | 2.007 |
| 128 | 1 | 3,311 | 1,412 | 1.591 | 1.924 |
| 512 | 0 | 15,690 | 7,365 | 1.577 | 1.938 |
| 512 | 1 | 12,758 | 5,067 | 1.537 | 1.827 |

For the 1,022-transition capture, local kernel and expert DMA
intersections were zero. Across GPUs simultaneous expert transfers
occupied 3.318 s. Grant perfect inter-stage pipelining, erase all
idle time and ignore other copies. Keep measured kernel and DMA
durations fixed. The stage budget for 65 aggregate tok/s is 15.385 ms.

| GPU | Kernel union | Expert DMA | After combined overlap | Remaining excess |
|---|---:|---:|---:|---:|
| 0 | 10.239 | 10.718 | 19.020 | 3.635 |
| 1 | 9.735 | 10.130 | 18.038 | 2.653 |

**Decision.** With only this overlap the slower stage allows at
most 52.6 aggregate transitions/s under those assumptions. This is
a trace sensitivity calculation, not measured throughput. Nsight
changes timing. Keep the 34.55 untraced control. Defer splitting cold
grids for the last 0.36 / 0.29 ms. Test reducing refill service time
at matched misses first. At unchanged kernel times even with combined
overlap the first stage needs at least 34% less DMA time. Include
the cost of preparing pinned sources and the common host memory bus.
Both GPUs returned idle with metrics active and inference inactive.

### Can bounded pinned sources close the stage-local B=2 gap?

**17–18 December, core-1, 89c0a35 plus qualification tools.**
Keep exact host-to-device bytes, stage ownership and upload order.
Aim for a 34% reduction in transfer time, motivated by the previous
profile. The two measurements use different schedules. A reduction
in synthetic transfer time does not establish a decode gain.

dec17PinB2/run.sh repeats dec17OverlapS512 with the same three
independent pairs. The file instrument.patch records picks, absent
IDs, initial residency and actual uploads separately for each owner.
The six 8,192-input, 512-output requests passed the serial checks.
Before exporting schedules, reconcile every miss in order against
uploads, prompt demand, tier bytes, MX bytes, route geometry and hits.
The warm-up pair seeds the carryover policies. Each timed pair has
1,022 transitions. These traces include instrumentation overhead.

Use a 61,420 MiB pin selection budget under the existing host limit.
The remaining space includes staging rings. Count only payload bytes.

* Prompt selects experts by prompt demand after removing those already
  on the corresponding device at handoff. Carry matching selections
  across pairs for free. Estimate refresh at the previously measured
  46.01 GiB/s host copy rate.
* Oracle maximizes bytes served by a static set using future upload
  counts. It only bounds static byte coverage. Timing depends on which
  GPU is busiest and when it needs the host memory bus.
* Retain partitions the budget equally by owner. On a miss, assume
  the staging copy could remain in a pinned slot. Credit only later
  uploads of the same key before whole-expert LRU eviction. Carry
  contents across pairs. This assumes free metadata and no slowdown
  for staging to a larger working set.

From a new scratch directory per experiment with the same guarded
build as dec17SatReturn, run the following for dec17OwnerReplay.
Add --retain to both Python calls for dec18Retain. dec18OwnerResults
rechecks the original schedules using the expanded counter checks.

```sh
python3 -B tools/analyze_small_pins.py --owners --export . "$RAW/dec17PinB2"
for n in 1 2; do
  for d in "$GPU0" "$GPU1"; do INKLEBERRY_TEST_GPU_UUID=$d guard /bin/true; done
  timeout 420 taskset -c 6,7 ./replay --owners <"$n.txt" >"$n.out"
done
python3 -B tools/analyze_small_pins.py --owners --replay . "$RAW/dec17PinB2"
```

The two GPU owners replay independently from a common barrier, with
no layer synchronization or inference kernels. Four rounds reverse
arm order on alternating rounds. Time each round from earliest start
to latest finish. Each GPU cycles through 512 MiB of synthetic pinned
and 512 MiB of pageable sources. The harness verifies byte round trips
before timing. It does not allocate the modeled 60 GiB pin set, touch
checkpoint pages, or time pin provisioning. Staged misses use the
existing seven-worker copy ring per card. Hits use four pinned banks.

| Warm pair | MiB per transition | Reloads | Prompt coverage | Oracle coverage | Retain coverage |
|---|---:|---:|---:|---:|---:|
| 1 | 880.68 | 75.9% | 16.8% | 46.3% | 36.7% |
| 2 | 553.99 | 68.3% | 23.8% | 55.6% | 41.7% |

Coverage measures the fraction of total upload bytes read from a
pinned source without staging. The same bytes cross PCIe in every arm.
With perfect future knowledge and byte eviction, the VRAM traffic
floors at recorded end payload were 407.57 and 262.95 MiB per
transition. Granting full configured capacity at decode entry with the
same contents gives 360.57 and 231.04. These figures bound a different
intervention, reducing actual uploads.

**Static selections.** Median seconds per pair, four rounds.
Differences are medians of paired samples. The prompt set changes
by 52.36 and 43.26 GiB, costing an estimated 1.14 and 0.94 seconds
at the earlier host rate. After that charge, the apparent gains
shrink to 0.39 and 0.34 seconds, before any interference with compute.

| Pair | Staged (range) | Prompt | Oracle | Prompt saving | Oracle saving |
|---|---:|---:|---:|---:|---:|
| 1 | 15.910 (15.861–16.220) | 14.381 | 11.794 | 1.529 | 4.121 |
| 2 | 10.089 (10.014–10.115) | 8.810 | 7.327 | 1.282 | 2.737 |

**Retained sources.** Repeat with the same two control arms. The
third arm reads directly from pinned banks on LRU hits only.
dec18OwnerFinal independently regenerated both schedules and verified
the per-owner order and all four timing reversals.

| Pair | Staged (range) | Prompt | Retain (range) | Retain saving |
|---|---:|---:|---:|---:|
| 1 | 15.954 (15.901–16.314) | 14.407 | 12.652 (12.639–12.666) | 3.301 |
| 2 | 10.131 (10.107–10.159) | 8.891 | 7.967 (7.959–7.990) | 2.162 |

**Decision.** Retention cut synthetic transfer time by 20.7% and
21.4% on the two pairs. Even the future-aware static policy missed
the 34% objective. Reject synchronous prompt-based repacking. Before
changing the loader, measure real retained staging writes into a
bounded pool. Require identical bytes after eviction and reuse.
Do not add a duplicate 60 GiB cache on top of the existing RAM tier.
No measured change to inference throughput, latency or memory use.
Both cards returned idle and monitoring remained active.

### What does it cost to retain a staged miss?

**18 December, core-1, d487940 plus the link fixture.** The previous
21% transfer reduction assumed retaining bytes would come for free.
Check that assumption with a miss-only replay before reserving more
host memory. dec18Write/run.sh builds the fixture with the earlier
link flags (binary SHA-256 prefix 0e2053104c14). In the guarded shell:

```sh
taskset -c 6,7 ./replay --write-through 2813 1304 685 >2.out
taskset -c 6,7 ./replay --write-through 2907 2190 990 >4.out
```

These are the dec17SatReturn format mixes for 128 aggregate
transitions. In each of four alternating rounds compare mode 0
(three reusable 1 MiB ring slots per owner), 3 (advance the
destination across 512 MiB of pinned memory per owner, retaining
the same chunk events), and 4 (advance without chunk events).
Both rotating arms keep the whole expert contiguous, drain once per
expert, and wrap only before the next expert. Check both the saved
host copy and GPU readback against the original pageable bytes for
32 alternating formats per owner and rotating arm before timing.
Same synthetic pool sizes as before. No inference or LRU hits here.

Median seconds from first start to last finish, including submission
skew. All four samples for a given mix and mode used identical bytes.

| Mix | Ring | Rotating with events | Rotating without events | Without events / ring |
|---|---:|---:|---:|---:|
| B=2 | 1.650 | 5.243 | 5.072 | 3.07× |
| B=4 | 2.142 | 7.599 | 6.926 | 3.23× |

**CPU store sensitivity.** dec18WriteNT failed compilation because
the scratch header insertion preceded _GNU_SOURCE. dec18WriteNT2
corrected the include, enabled -mavx2 and replaced only ifn_part's
memcpy with unaligned 32-byte loads, aligned non-temporal stores
and one _mm_sfence per participating thread before acknowledgment.
Reject unaligned destinations or lengths. This was a separate binary
(a94bac9488b5), including for its ring control. Repeat the commands above.

| Mix | NT ring | NT rotating with events | NT rotating without events | Without events / original ring |
|---|---:|---:|---:|---:|
| B=2 | 2.384 | 2.381 | 2.374 | 1.44× |
| B=4 | 3.132 | 3.133 | 3.121 | 1.46× |

Non-temporal writes nearly removed the difference between destinations
but also slowed the small ring. This comparison includes compiler flag
and run-order effects. The original ring remains fastest. At a 1.44×
miss cost and 36.7% byte hits, a linear B=2 model leaves only
1 − 1.44 × 0.633 = 8.8% of baseline time for all hits to break even.
They would have to cost under 24% as much per byte as the original
ring. Actual service depends on simultaneous demand on the two cards.

**Decision.** Keep the small ring. Reject ordinary rotating stores.
Check the mixed hit and miss schedule with non-temporal writes before
allocating any larger pool. The previous 21% is conditional on free
retention and cannot be carried forward as an inference estimate.
Both completed builds passed the round trips and original continuous
and owner schedule smokes. GPUs returned to idle, monitoring remained
active and inference inactive. No change to Mini or the loader.

### Does retention still pay when misses write into the pool?

**18 December, core-1, e05f850 plus the NT fixture.** Compare all
three arms in one binary. dec18RetainedMix/run.sh adds -mavx2 and
-DIFN_LINK_NT to the link build (SHA-256 prefix 48b760ec5c05).
Use the previously verified dec18Retain schedules in the guarded
shell. Rows retain each owner's upload order and exact format.
The first bit is ignored. The second bit marks a simulated LRU hit.

```sh
for n in 1 2; do
  for d in "$GPU0" "$GPU1"; do INKLEBERRY_TEST_GPU_UUID=$d guard /bin/true; done
  timeout 420 taskset -c 6,7 ./replay --retained \
    <"$RAW/dec18Retain/$n.txt" >"$n.out"
done
```

Use analyze_small_pins.owner_times on each output. Arm 0 stages
all transfers through the original 3 MiB ring. Arms 1 and 2 read
hits from four pre-pinned banks. Arm 1 gives misses the original
ring cost. Arm 2 writes misses into the rotating 512 MiB pool using
non-temporal stores and a store fence per worker before acknowledgment.
Only the fixture opts into this instruction path. Owners drain each
upload before reuse. Alternating format host checks and device
readbacks run before timing. The 60 GiB LRU ordering is simulated.
The fixture charges actual rotating writes but has no cache lookup
cost, model computation, or physical 60 GiB allocation.

| Pair | Original median s | Free retention s | Charged retention s (range) | Charged vs original |
|---|---:|---:|---:|---:|
| 1 | 16.081 | 12.731 | 17.297 (17.293–17.301) | +7.56% |
| 2 | 10.165 | 7.962 | 10.552 (10.530–10.588) | +3.80% |

Charged retention lost in all eight matched rounds. Both cards
returned idle and metrics stayed active. These are isolated transfer
times. Neither the loader nor its allocation policy changed.

**Selective admission screen.** dec18RetainFilter/run.sh uses the
same exact uploads with empty pools and counts at each pair boundary,
so no carryover from warm-up. Divide 61,420 MiB equally. Compare
retaining from the first, second or third upload of each expert
onward with whole-expert LRU. Count byte hits per byte written to
the pool, excluding unretained ring transfers. Ratios were
0.56 / 0.80 / 1.00 on pair 1 and 0.68 / 1.01 / 1.14 on pair 2.
Waiting for the third upload covered only 25.2% / 21.6% of bytes.
Selecting a fixed set by exact future repeat count times weight
under each budget would give 5.79 / 4.08, serving 39.5% / 44.3%
of bytes after first touch. This is diagnostic only.

**Decision.** Reject retaining every miss. Keep the original small
ring. Repeated evictions show a concentrated opportunity, but simple
repeat thresholds sacrifice coverage. Prioritize avoiding the PCIe
transfer by keeping frequently reloaded experts in VRAM. Require
evaluation against untouched workload transitions before promotion.

### Should the device score reflect recent demand instead of lifetime counts?

**18 December, core-1, 105cb6c plus replay tools.** Retain prompt
priors and add four points per pick in the last 24,576 local touches
(128 aggregate transitions per 24-layer owner). Cap the score at 31.
On expiry recompute from the prior and the remaining count even for
evicted keys. Only resident keys participate in ties. Reinsert an
expiring resident at the tail of its bucket even on saturation.
Keep the same 32-candidate slot search. No future inputs.

First replay dec17PinB2, dec17BoundTrace and dec17WideMeanTrace.
Exclude warm-up and grant both policies the recorded final capacity
at the start. Use local prompt scores with the original scale (mean
for eight, sum otherwise). The first scratch protection run mishandled
age resets and the second seeded the opposite owner's entries too.
Use dec18LocalProtect instead. Discard dec18SeedReset (queue error).
dec18SeedEpoch resets counters at fixed boundaries, dec18Rolling
expires individual selections. dec18RollingCheck/run.sh reconciled
all ten selected rolling results and allocation counts exactly against
the repository implementation. For grouped traces use:

```sh
for d in "$RAW/dec17BoundTrace" "$RAW/dec17WideMeanTrace"; do
  python3 -B tools/replay_small_stages.py "$d/protected/pair8192/interleaved.json" "$d"
done
```

Sum both rolling.upload fields per cohort and divide by transitions.
Compare with scale1 or scale8 as appropriate. For B=2 call account
with rows=1 and replay with rolling=True on each owner's scalar visits.

| Simulated MiB/transition | B=2 | B=4 | B=8 |
|---|---:|---:|---:|
| Current | 717.43 | 922.46 | 1,255.50 |
| Protect 128 most recent reloads until reuse or displacement | 698.79 | 934.22 | 1,288.71 |
| Protect 1,024 most recently touched keys | 687.93 | 937.85 | 1,312.18 |
| Reset to prompt prior every 128 transitions | 713.26 | 887.85 | 1,272.18 |
| Rolling 128 | 700.19 | 875.67 | 1,248.11 |

Rolling 128 improved 2/2, 6/6 and 1/2 cohorts respectively. B=4
unmatched allocations fell from 9,262 to 9,101. This parameter was
chosen on the same development traces after screening four prior
scales and five windows. The screen also changes the treatment of
ties and the prompt prior. It does not isolate recency alone.

**Hardware reversal.** dec18Rolling{A,B,C}/run.sh reuse the archived
dec17BoundFour driver and builds. Run the extended scalar control,
replace only WindowFrequency in prompt_frequency with RollingFrequency
for the middle process, then repeat the control. B/instrument.patch
records the exact change. Class text SHA-256 starts a0b5dd175e0b in
both the checked-in replay and the isolated driver. Driver hashes
start c8da8c2884ac / f00012062786 / c8da8c2884ac. The inherited cache
trial label in the JSON is unchanged, so use the directory and hash
to identify the arm. Seven B=4 cohorts per process, 8,192 inputs and
128 outputs each. Exclude warm-up for 3,048 transitions per arm.
Read paired.json and protected/pair8192/interleaved.json.

| Metric | Control | Rolling 128 | Control return |
|---|---:|---:|---:|
| Upload MiB/transition | 922.55 | 874.96 | 922.55 |
| Misses without slot reuse | 9,763 | 9,428 | 9,575 |
| Aggregate decode tok/s | 36.084 | 36.681 | 36.202 |
| Prefill tok/s | 1,772 | 1,763 | 1,732 |
| Output/s with prefill | 15.716 | 15.781 | 15.536 |
| ITL p50/p95/p99/max ms | 106/154/257/688 | 104/149/254/697 | 106/150/251/668 |
| Decode board J/transition | 9.666 | 9.717 | 9.759 |

All 84 lane runs matched dec17FourExtend on prompt IDs, output IDs,
both logit digests and pick counts. No observed swaps or fresh process
storage reads in timed warm runs. GPUs returned idle with metrics
active and inference inactive.

**Decision.** Traffic fell 5.16%, decode rose 1.49% relative to the
control midpoint. Four warm cohorts beat both controls, one lost to
both, one split. P99 remained within control spread and maximum ITL
increased. Keep the replay for comparison only. One candidate process
on development data does not justify changing defaults. The residual
875 MiB still exceeds the 608 MiB budget for 90 staged transitions/s.
Prioritize reducing per-layer synchronization and host execution cost
over retuning the window.

### Where does each B=4 stage wait inside the expert callback?

Reproduce with dec18FourNs/run.sh and measure.sh. This captures the first
warm cohort of the dec18RollingA control using Nsight Systems. Only the
profiling harness selection changes to allow the seven-cohort scalar
stage-pair schedule. Same driver c8da8c2884ac and staging f8145faad052.
From the raw campaign root with the checkout in IFN:

```sh
PYTHONPATH="$IFN/test" python3 -B "$IFN/tools/analyze_small_pair_idle.py" \
  dec18FourNs/protected/pair8192.sqlite \
  dec18RollingA/protected/pair8192/interleaved.json
```

All 28 lanes matched the serial dec17FourExtend predictions, both logit
hashes and pick counts without swap. Both GPUs returned idle with metrics
active and inference inactive. Raw reduction in dec18FourAnalyze4/measured.json.
Two workers, each advancing two independent histories for 127 steps.
Check 48 joint callbacks per worker step and reconcile the DMA histogram
and all staged bytes. Of 6,096 expert callbacks on each device, 5,329
and 5,283 contained refills (252,327,591,936 and 315,382,616,064 bytes).

| Inside callbacks, ms per aggregate transition (508) | GPU 0 | GPU 1 |
|---|---:|---:|
| Wall | 19.557 | 23.384 |
| Kernel and copy union | 14.805 | 17.825 |
| Idle before next launch API entry | 3.208 | 3.945 |
| Idle after entry, including previously queued operations | 1.417 | 1.486 |
| Last completion to callback exit | 0.127 | 0.128 |

The 90 KiB handoff can be queued by the other worker. Count its
activity once in the device union. These are traced device timelines
within callbacks only. They overlap across GPUs and cannot be summed
or substituted for unprofiled request latency.

The largest idle edge was between consecutive 48-byte descriptor
updates in ifn_small_cuda_route_update (8,262 / 8,416 gaps). Of
1.349 / 1.975 ms total, 1.266 / 1.888 ms preceded entry into the next
copy API. Intersection with the same worker's CUDA runtime calls
attributes 0.543 / 0.553 ms to cudaMemGetInfo and 0.025 / 0.025 ms
to cudaStreamSynchronize. Another 0.698 / 1.295 ms was outside traced
CUDA calls. This can include host scheduling and profiler overhead.
Even the entire edge is smaller than the gap to 90 aggregate tok/s.
Retain eviction fences. A bounded experiment could amortize the memory
query across equal-size recycled slots while enforcing the reserve
before every allocation. Measure unprofiled before changing any default.

### Can a pair reuse the memory reading across recycled slots?

**18 December, core-1.** Repeat the dec18RollingA control with
the seven development cohorts, four independent lanes, 8,192 input
and 128 output tokens each. Keep the 74/80 GiB expert limits and
8 GiB reserve. No profiler. dec18Reserve{A,B,C,D,E}/run.sh builds
and runs each arm from the dec17BoundFour snapshot. Compare paired.json
and protected/pair8192/interleaved.json. The two instrument.patch
files capture the exact driver edits. The panel label stays fixed.

A/B/C tested sampling only when resident plus incoming exceeded the
byte cap. B (2879474ba731) skipped **zero** queries on both cards.
The reserve can trigger eviction earlier. Discard B as evidence for
this optimization (36.056 tok/s against 36.064 and 36.153).

D (5a0ff594fe15) uses the existing needs_eviction test on the last
reading within one exclusive pair callback. Start empty. Only retain
a sample after equal-size recycling, and only reuse if at least the
reserve plus 2 MiB remains and eviction is mandatory. Read again after
each actual free. No new allocation relies on a retained sample. Keep
the descriptor clear, reader fence, publication and failure cleanup.
All sample state expires at return. No striped, lookahead or prefill use.
Including warm-up, RESERVE_COUNTS reported 44,101 / 49,122 skipped
queries over 171,588 decode misses. Use the C and E controls (c8da8c2884ac)
around D. Exclude warm-up for 3,048 transitions per column.

| Metric | C | D | E |
|---|---:|---:|---:|
| Aggregate decode tok/s | 36.153 | 36.715 | 36.061 |
| Prefill tok/s | 1,770 | 1,772 | 1,753 |
| Output/s with prefill | 15.720 | 15.834 | 15.617 |
| Upload MiB/transition | 922.55 | 922.62 | 922.50 |
| ITL p50/p95/p99/max ms | 106/151/248/696 | 104/148/248/688 | 106/152/255/697 |
| Board J/transition | 9.825 | 9.764 | 9.813 |
| Peak GPU MiB sampled | 90,870/91,270 | 90,698/91,260 | 90,870/91,266 |

All 140 lanes across the five processes matched dec17FourExtend
on prompt IDs, predictions, both logit digests and pick counts.
No observed swap or timed warm process storage reads. C/D/E peak
RSS stayed below 370 GiB. D beat both controls in all six cohorts,
+1.69% versus their midpoint. One candidate process on development
data supports keeping this experiment for dedicated device owners.
Leave defaults alone. External allocations can change headroom within
a callback. No evidence yet for shared-device use or a tail guarantee.
This saves about 0.46 ms per aggregate transition without reducing
the 923 MiB traffic demand.

### Can a host expert finish faster than its upload?

**18 December, core-1.** dec18HostRotate/run.sh builds rows.so
(ddc0f7f7f7f9, GCC 13.3) against b6ba2ac plus the host fixture.
Use a scratch checkout, the pinned model and verification receipt
from the results recipe. The two CPU runs were isolated from CUDA
timings under the same reservation lock.

```sh
cc -std=c11 -O3 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fopenmp -mavx2 \
  -fPIC -ffunction-sections -fdata-sections -fvisibility=hidden -shared \
  -Wl,--gc-sections -Wl,--no-undefined -Iinclude -Isrc -Isrc/core -Isrc/model \
  test/inkling2_small_host_bench.c test/inkling2_small_moe.c src/cpu/decoder_math.c \
  src/cpu/weights.c src/cpu/weight_decode.c src/cpu/avx2.c src/core/foundation.c -lm -o rows.so
sha256sum rows.so test/inkling2_small_host_bench.*
export OMP_PLACES=cores OMP_PROC_BIND=spread OMP_DYNAMIC=false
timeout 90 taskset -c 0-63 python3 -B test/inkling2_small_host_bench.py "$MODEL" "$VERIFIED" rows.so >rows.jsonl
test "$(wc -l <rows.jsonl)" -eq 14
timeout 90 taskset -c 0-63 python3 -B test/inkling2_small_host_bench.py --rotate "$MODEL" "$VERIFIED" rows.so >rotate.jsonl
```

Time one gate/up, activation and down projection at a time, with
OpenMP row parallelism and the existing CPU decoder. One fixed sine
input. Validate every output byte against ifn_small_probe_expert.
The repeated arm uses expert 0, three warm-ups and ten samples per
team. The rotation pre-reads 32 experts per format for the references,
then warms up three times and measures one pass over IDs 0–31.
The mapped checkpoint is warm. No attempt to flush caches. The runs
differ in team sequence and clock history as well as working set.

| Median ms per expert | NVFP4 layer 0 | MXFP8 layer 40 |
|---|---:|---:|
| Repeated, 8 threads first pass | 2.837 | 17.917 |
| Repeated, 32 threads first pass | 0.724 | 4.529 |
| Repeated, 64 threads | 0.382 | 2.296 |
| Rotation, 32 threads first pass | 0.640 | 3.964 |
| Rotation, 64 threads | 0.366 | 2.112 |
| GPU 0 staged DMA | 0.458 | — |
| GPU 1 staged DMA | 0.422 | 0.780 |

dec18HostRows/dma.sh reads dec18FourNs. Check each consecutive
pinned transfer sequence against the four tiled banks and reconcile
14,084 GPU 0 and 9,843 + 4,233 GPU 1 misses. Measure first chunk
start through last chunk end, including gaps. This omits GPU compute
and initial staging, and includes profiler effects. The CPU test omits
handoff, merging and contention with the two live staging teams.
Both CPU runs passed all serial comparisons. CPU sums in logical
column order differ in structure from CUDA warp reductions.

**Decision.** Reject routing misses generally to this CPU path.
Only NVFP4 with all 64 physical cores beat a single upload median.
A useful alternative must overlap a cold expert with other transfers
without degrading their throughput, and match the GPU math contract
before integration. No engine changes. Both GPUs returned idle,
monitoring active and inference inactive.

### Can longer turns reduce expert reloads without starving other requests?

**18 December, core-1, 6c5588a plus replay tools.** Use the two
validated route captures from the capacity study. Reconstruct each
GPU's ownership order separately, map each 24-layer visit to its
pair and token ordinal, then replay both stages in a common dispatch
order. Keep pair membership, all picks, slot matching, initial
residency and final payload budgets fixed. Initialize scores from
the prompt sum at B=4 and mean at B=8. The replay reconciles original
device counters before changing order. No future route informs dispatch.

A turn gives each active pair Q steps, alternating individual steps
within the group. Then the next group runs. The last turn can be
short. Count the largest number of other pair dispatches before a
pair's first or next step. This measures a fairness cost in work
units only. Wall time depends on actual contention and pipeline
overlap. The optional reset clears scores at each group switch and
keeps resident bytes in LRU order. Q=1 is the fair comparison with
scores retained.

From a checkout with RAW set to the campaign root:

```sh
for tag in Bound WideMean; do
  d="$RAW/dec17${tag}Trace"
  test -f "$d/passed" || exit 1
  python3 -B tools/replay_small_stages.py --quanta 1 4 16 64 127 -- \
    "$d/protected/pair8192/interleaved.json" "$d" > "$tag.jsonl" || exit 1
done
```

Sum both devices' upload bytes excluding cohort zero and divide by
3,048 or 2,032 timed transitions. Raw results in dec18RotationReset
and dec18RotationConfirm. B=8 with two active pairs reports the range
over the three partitions of four pairs. No dynamic partner selection.

| Requests | Active pairs | Q | Max skipped | Keep scores MiB/transition | Reset MiB/transition |
|---|---:|---:|---:|---:|---:|
| 4 | 1 | 1 | 1 | 922.46 | — |
| 4 | 1 | 4 | 4 | 922.47 | 1,247.02 |
| 4 | 1 | 16 | 16 | 914.63 | 1,265.97 |
| 4 | 1 | 64 | 64 | 871.76 | 953.97 |
| 4 | 1 | 127 | 127 | 774.13 | 767.54 |
| 8 | 2 | 1 | 3 | 1,255.31–1,255.95 | — |
| 8 | 2 | 4 | 9 | 1,253.83–1,256.57 | 1,620.81–1,624.25 |
| 8 | 2 | 16 | 33 | 1,249.47–1,257.47 | 1,584.52–1,607.81 |
| 8 | 2 | 64 | 129 | 1,198.25–1,204.80 | 1,183.75–1,201.46 |
| 8 | 2 | 127 | 255 | 1,115.35–1,122.51 | 1,067.47–1,091.47 |
| 8 | 1 | 127 | 381 | 1,033.74 | 890.33 |

**Decision.** Keep fair dispatch. At Q=16 the largest traffic saving
among these two-pair partitions is below 0.5%, while the longest
wait rises from 3 to 33 dispatches. Even serializing complete pairs
with score resets leaves 768 / 890 MiB against budgets of 608 / 457
and sacrifices inter-pair pipeline overlap. Short turns benefit from
retaining scores across requests. Reject an inference trial of these
policies. No latency or throughput was measured in this CPU replay.

### Does filling the staging ring ahead of the CUDA owner help?

**18 December, core-1, 6c9981e.** Test the cost of waking and
joining seven workers per 1 MiB tile. Publish one four-extent job
per expert. Workers stripe each tile seven ways while the owner
submits completed tiles. Initially grant three slots. Release each
subsequent slot only after its previous copy event completes. Wait
for all worker acknowledgments before returning borrowed addresses,
including cancellation of pending fills after an error. Reject new
uploads after a failed stream drain. The control has the same pinned
budget and uses eight stripes including the owner.

The experimental source is archived outside the maintained driver.
Apply dec18AheadSource/experiment.patch (SHA-256
b3a87466db09d74d53f801e843d7a9cfcfc6026f9527d896551873b4234b8598)
at 6c9981e with git apply in a scratch checkout. Use the same
guarded shell, two GPU identities and compiler settings as the
retention replay, replacing -DIFN_LINK_NT -mavx2 with
-DIFN_STAGE_AHEAD. The --ahead mode uses --owners input and ignores
the pin choices. Take the first 2,400 uploads per GPU from
dec18Retain/1.txt. Keep order within each GPU. The two owners
transfer 90.41 GiB combined, with a stream drain per expert.
Use analyze_small_pins.owner_times to compute first start through
last finish. All four rounds run control / ahead / control. Check
alternating formats by copying the results back before measuring.

**Unprofiled inference.** dec18Ahead{A,B,C}/run.sh use the same
seven development cohorts and validation as dec18ReserveC. B alone
rebuilds stage.so with -DIFN_STAGE_AHEAD, source cbca5b3c1e1c,
binary 6ffd0e9462b1. Control binary f8145faad052. Python driver
c8da8c2884ac and model math unchanged. Exclude warm-up.

| B=4 metric | Control | Ahead | Return |
|---|---:|---:|---:|
| Aggregate decode tok/s | 35.949 | 36.194 | 36.015 |
| Prefill tok/s | 1,773 | 1,771 | 1,733 |
| Output/s with prefill | 15.698 | 15.734 | 15.505 |
| ITL p50/p95/p99/max ms | 107/151/249/702 | 106/152/251/701 | 106/152/259/674 |
| Upload MiB/transition | 922.64 | 922.61 | 922.58 |
| Board J/transition | 9.606 | 9.791 | 9.840 |
| Peak GPU MiB sampled | 90,702/91,270 | 90,870/91,262 | 90,870/91,270 |

All 84 lane runs matched dec17FourExtend on prompt IDs, predictions,
both logit digests and picks. No swap or fresh timed warm storage
reads observed. Peak RSS below 370 GiB. Ahead beat both controls
in four of six cohorts, split one and lost one. Aggregate gain
0.59% against the midpoint. The p99 falls within control spread.

**Failure checks.** dec18AheadChecks passed both ordinary builds
before ASan initialization failed. dec18AheadPlacement therefore
never launched. dec18AheadDiag repeated the failure with diagnostics
and passed CUDA Compute Sanitizer memcheck with zero errors and leaks.
The dual-device tests inject record, wait and drain failures and check
partial creation, retry, cleanup, poison and odd-sized readbacks.
dec18AheadAsan passed standalone UBSan. Both GCC 13 and Clang 18
ASan builds failed with CUDA out-of-memory even on cudaGetDeviceCount
in dec18AheadClang/probe.c before any application allocation. The base
uploader also failed initialization under ASan. dec18AheadDelayed
passed both compilers' ASan+UBSan checks using a host stub deferring
copies to event completion or drain. Real CUDA with ASan remains
unverified.

**CPU placement reversal.** dec18AheadShort screened the original
prototype. Repeat with the final replay binary 78bf95e50d16 and
identical input 4c1f4d0780f3. dec18AheadMasks/run.sh alternates
taskset masks for the two owners, leaving worker placement unchanged.
Median wall seconds per arm:

| Owner mask | Control | Ahead | Return |
|---|---:|---:|---:|
| 6,7 | 1.681 | 1.548 | 1.679 |
| 16,17 | 1.583 | 1.612 | 1.571 |
| 6,7 | 1.678 | 1.537 | 1.676 |

On this host CPUs 6,7 share L3 with workers 4,5. CPUs 16,17 are
in the one L3 group without workers. The inference command uses
16–23. The apparent replay win on 6,7 reverses on 16,17. With
16,17 and just one busy owner (one sentinel upload on the other),
dec18AheadSingle recorded 0.858 / 0.860 / 0.857 s on GPU 0 and
1.093 / 1.086 / 1.093 s on GPU 1. Replays use synthetic RAM and
omit model compute. CPU affinity alone cannot establish the exact
cause of the end-to-end difference.

**Decision.** Reject the additional worker protocol. Keep the
original staging path. Use the inference owner's L3 group for future
transfer comparisons. The spread controls imply about 57.3 GiB/s
for this continuous mix, or 652 MiB/transition at 90 tok/s before
compute. This still falls well short of delivering 923 MiB in that
budget. Both cards returned idle and metrics remained active.

### Can pinned sources sustain the wider cohorts?

Replay the actual warm decode miss sequences from dec17BoundTrace
(B=4) and dec17WideMeanTrace (B=8). Each stage owns 24 layers and
processes two rows together. Count a shared missing expert once,
in first-pick order. These traces lack the separate scalar upload
log. Validate the reconstructed schedule against recorded miss IDs,
cache accounting and staged byte totals on each card. Keep the
original independent histories and upload volume fixed.

Use core-1 dec18PinWide, base 6c9981e, CUDA 13.5, unchanged link
harness (source SHA-256 prefix 8e57c6da3846, binary bab58d75168f).
The export tool was 3fb213671f4d. dec18PinCheck verified identical
replay JSON with d13b2181860c and identical B=2 retention schedules
including warm-up. Run under the campaign reservation with guard
and GPU UUIDs loaded. Use empty output directories.

```sh
C=/usr/local/cuda-13.5
gcc -O3 -std=c11 -pthread -Wall -Wextra -Werror -I$C/include \
  test/inkling2_small_link_replay.c -L$C/lib64 -Wl,-rpath,$C/lib64 -lcudart -o replay
for tag in Bound WideMean; do
  mkdir "$tag"
  python3 -B tools/analyze_small_pins.py --paired-owners --export "$tag" \
    "$RAW/dec17${tag}Trace" >"$tag/input.jsonl"
done
for i in Bound/1 WideMean/1 Bound/2 Bound/3 WideMean/2 Bound/4 Bound/5 Bound/6; do
  for d in "$GPU0" "$GPU1"; do INKLEBERRY_TEST_GPU_UUID=$d guard /bin/true; done
  timeout 470 taskset -c 16,17 ./replay --owners <"$i.txt" >"$i.out"
done
for tag in Bound WideMean; do
  python3 -B tools/analyze_small_pins.py --paired-owners --replay "$tag" \
    "$RAW/dec17${tag}Trace" >"$tag/output.jsonl"
done
```

As in the B=2 replay, allow independent owners to run continuously
without layer barriers or inference. Cycle synthetic 512 MiB pinned
and 512 MiB pageable sources per GPU. Each cold start of the replay
process represents one warm inference cohort. Exclude cohort zero
from timing but carry its selected set into refresh accounting.
Use 127 decode transitions per lane. Sum matching rounds across
cohorts before taking the median and range of four alternating
rounds. Time from first owner start to last finish.

| Width | Cohorts | H2D GiB | Source | Direct bytes % | Median s (range) | GiB/s | Transitions/s |
|---|---:|---:|---|---:|---|---:|---:|
| 4 | 6 | 2,745.96 | Staged | 0 | 47.566 (47.510–47.637) | 57.73 | 64.08 |
| 4 | 6 | 2,745.96 | Prompt | 22.59 | 42.635 (42.611–42.653) | 64.41 | 71.49 |
| 4 | 6 | 2,745.96 | Future | 50.29 | 37.614 (37.561–37.660) | 73.00 | 81.03 |
| 8 | 2 | 2,491.53 | Staged | 0 | 42.801 (42.758–42.885) | 58.21 | 47.48 |
| 8 | 2 | 2,491.53 | Prompt | 15.22 | 39.774 (39.761–39.805) | 62.64 | 51.09 |
| 8 | 2 | 2,491.53 | Future | 43.96 | 34.768 (34.709–34.822) | 71.66 | 58.45 |

Direct reads bypass CPU staging. All bytes still cross PCIe. Select
up to 61,420 MiB using prompt counts for absent experts or perfect
future upload counts, weighting by exact bank size. Future maximizes
coverage, which need not minimize time. No pin provisioning is timed.
At the prior 46.01 GiB/s host copy rate, synchronous prompt refresh
would add 5.597 s for 257.52 GiB at B=4 and 1.328 s for 61.10 GiB
at B=8. That would lose 0.666 s at B=4 and save 1.699 s at B=8.
The latter covers just two cohorts.

#### Sensitivity to unlimited pinned coverage

dec18PinIdeal used the same binary and CPUs on the largest upload
cohort at each width. For Bound/2 and WideMean/1 replace each input
mask with `awk '{print $1,2+($1>=24)}'`, repeat the guarded command
above and read the three arms with owner_times. This makes source
buffers direct on neither card, GPU 1 only, then both. GPU 1 carries
more bytes on both schedules. Verified each modified row against
its source and all 24 timestamps per cohort (start/end pairs).

| Cohort | GiB | Staged s | Direct GPU 1 s | Direct both s | Both GiB/s | Both transitions/s |
|---|---:|---:|---:|---:|---:|---:|
| Bound/2 | 576.77 | 9.728 | 6.700 | 6.019 | 95.82 | 84.40 |
| WideMean/1 | 1,420.02 | 23.942 | 16.925 | 15.297 | 92.83 | 66.42 |

At fixed traffic, 90 and 120 transitions/s require 102.18 and
167.72 GiB/s respectively on those cohorts. Even granting the earlier
107.1 GiB/s sustained aggregate copy rate, the heavy B=8 cohort
needs 36.1% fewer bytes to fit that time budget, before allowing
for imperfect overlap. These are transfer-only sensitivities. The
GPU 1 arm assumes unrestricted coverage on that card. It cannot
establish a gain from allocating the limited pin budget to GPU 1.

**Decision.** Keep the staging implementation unchanged. Prioritize
reducing the expert bytes per useful transition and check the volume
by owner before testing any new placement. Neither replay qualifies
an inference speedup. Both GPUs returned idle with metrics active.

### Can predicting popularity or upcoming picks prevent enough reloads?

**18 December, core-1.** Replay dec17BoundTrace and dec17WideMeanTrace
as above. Use the actual starting contents, give each GPU its entire
final payload from the start, charge whole banks, and hold the union
of both rows through each visit. All results are modeled expert MiB
per aggregate transition except the observed device counters. Exclude
cohort zero. Sum both owners over 3,048 transitions at B=4 and 2,032
at B=8. Keep the 24/24 split and visit order. No GPU work or timing.

Raw dec18Popularity (initial counts), dec18NextDispatch (451a58cc82e1)
and dec18ForecastCheck (d2b5885825c3). Reproduce from a checkout:

```sh
for tag in Bound WideMean; do
  d="$RAW/dec17${tag}Trace"
  python3 -B tools/replay_small_stages.py --counts --capacity \
    "$d/protected/pair8192/interleaved.json" "$d" > "$tag.jsonl"
done
```

**Popularity.** The causal estimates start with 32 times the prompt
selection fraction per expert (count divided by total prompt tokens).
Add one per distinct bank per visit. Decay with a half-life of 32 or
128 aggregate transitions. The two offline comparisons instead rank
by exact total visits or visits remaining after each use. Evict the
lowest score with oldest touch breaking ties. Unlike Rolling 128 this
experiment has no score saturation or matching-slot preference.
Differences include the replacement rule. Neither oracle optimizes
next-use distance. The fractional floor has perfect next-use knowledge
and permits partial eviction.

| Width | Observed | Rolling 128 | Decay 32 | Decay 128 | Total oracle | Remaining oracle | Fractional floor |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | 922.53 | 875.67 | 1,075.60 | 927.86 | 733.40 | 644.78 | 523.63 |
| 8 | 1,255.57 | 1,248.11 | 1,427.65 | 1,248.68 | 1,077.51 | 981.35 | 669.88 |

**Next dispatches.** Separately retain Rolling 128 and its slot search.
At the start of each 24-layer stage pass, protect the union of picks
in the following N passes on this owner. Never fetch early. If the
protected union plus current picks could cover all slots, protect only
the current picks. A pass advances two independent lanes. The following
pass can belong to another pair. This assumes knowledge of actual future
routes and dispatch order, beyond what a single draft token supplies.

| Width | Owner | Rolling 128 | N=1 | N=2 | N=4 | N=8 |
|---|---|---:|---:|---:|---:|---:|
| 4 | 0 | 369.12 | 367.50 | 361.16 | 354.31 | 344.76 |
| 4 | 1 | 506.55 | 504.86 | 499.02 | 492.84 | 481.42 |
| 4 | Both | 875.67 | 872.36 | 860.18 | 847.15 | 826.18 |
| 8 | 0 | 534.44 | 531.18 | 525.33 | 511.50 | 495.40 |
| 8 | 1 | 713.67 | 710.94 | 707.72 | 693.09 | 675.54 |
| 8 | Both | 1,248.11 | 1,242.12 | 1,233.05 | 1,204.59 | 1,170.94 |

**Decision.** Reject both causal replacements. Neither beats rolling
on either panel. Even with eight future dispatches, at 90 and 120
transitions/s the corresponding aggregate uploads require 72.61 and
137.22 GiB/s. At B=8 even the remaining-count oracle needs 115.00
GiB/s, above the measured 107.1 GiB/s concurrent pinned copy rate.
These comparisons test retention only. Speculative verification could
also amortize execution or change the visit order. The results do
not estimate that effect or rule out other eviction strategies.

Verification compared parsed JSON for all seven Bound and three
WideMean cohorts, including warm-ups. The initial byte comparison
stopped on a changed field order after moving ahead next to rolling.
Running the second panel separately and comparing all fields by key
gave exact equality across both replay versions.

### Does verifying more tokens amortize the expert uploads?

**18 December, core-1 CPU replay.** Distinguish two byte counts.
Operands count each distinct selected expert bank once per layer
per target pass. They estimate the weights a perfectly sharing
kernel could consume, without measuring DRAM transactions. Uploads
count the misses under the same frequency policy and initial contents.
A repeated selection that already hits VRAM can reduce operands while
saving zero PCIe traffic. All numbers below are MiB per useful target
transition. No prediction of elapsed time, acceptance or draft cost.

#### Independent cohorts with hypothetical perfect drafts

Raw dec18PerfectPairs, replay_small_stages.py 2a7bb7f076ed. Repeat
the capacity study on both archives with these arguments:

```sh
for tag in Bound WideMean; do
  d="$RAW/dec17${tag}Trace"
  python3 -B tools/replay_small_stages.py --capacity --temporal 1 2 4 8 16 -- \
    "$d/protected/pair8192/interleaved.json" "$d" > "$tag.jsonl"
done
```

Recover both device halves by pair and ordinal. In round-robin order,
advance each independent pair by D consecutive positions per lane,
including the current position. Keep the 127-position final tail.
Compare separate passes in this same order against a single pass per
turn with all 2D rows together, protecting the full layer union. Keep
original score seeds, slot search and final payload limits. Give the
grouped arm free correct proposals and unchanged routes. Count the
same 3,048 and 2,032 warm transitions as the preceding study.
Depth one agreed exactly between arms on every cohort.

| Width | D | Separate uploads | Grouped uploads | GPU 0 | GPU 1 | Grouped operands |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 1 | 922.46 | 922.46 | 388.02 | 534.45 | 7,258.32 |
| 4 | 2 | 922.26 | 910.95 | 382.34 | 528.60 | 6,236.24 |
| 4 | 4 | 922.47 | 899.71 | 375.97 | 523.74 | 5,238.24 |
| 4 | 8 | 921.75 | 886.02 | 368.63 | 517.39 | 4,212.59 |
| 4 | 16 | 914.63 | 855.04 | 350.90 | 504.14 | 3,219.13 |
| 8 | 1 | 1,255.50 | 1,255.50 | 530.92 | 724.59 | 7,272.03 |
| 8 | 2 | 1,256.14 | 1,226.29 | 516.76 | 709.54 | 6,253.67 |
| 8 | 4 | 1,256.60 | 1,195.81 | 502.16 | 693.65 | 5,258.57 |
| 8 | 8 | 1,254.91 | 1,153.56 | 481.73 | 671.83 | 4,234.95 |
| 8 | 16 | 1,260.15 | 1,107.98 | 459.28 | 648.70 | 3,239.67 |

Even at D=16 the heavier GPU would need 76.0 GiB/s at the B=8
target of 120 transitions/s. These group widths are offline route
experiments. They grant no extra capacity for drafts, KV or rollback.

#### Replace only the rows of the recorded MTP1 trace

Raw dec18RealPacking, analyze_small_mtp_uploads.py 5083210f9f91.
All previously recorded attribution fields matched each of the 14
requests in dec17MtpAttribution2. Preserve the striped replay's
initial usable byte capacity and frequency seeds. Exclude one warm-up
per input. The documentation tail lacks a route capture, so exclude
that final local transition from every arm and denominator. Sum 762
C transitions and 756 documentation transitions over six runs each.
Earlier attribution divided paired bytes by all 127 transitions.

```sh
python3 -B tools/analyze_small_mtp_uploads.py --packing \
  "$RAW/dec17MatchedResume/verify/mtp_striped" \
  "$RAW/dec17MtpRoutes2/verify/mtp_striped" > costs.jsonl
```

Recorded keeps both rows including rejections. Gated removes just
the discarded rows in hindsight and preserves block boundaries.
Repack the retained rows in order at depths 1, 2 and 4 to test
ideal sharing. The table gives modeled frequency-policy traffic
on the recorded routes. The original captured runtime used LRU.

| Target rows | C passes/request | C operands | C uploads | Docs passes/request | Docs operands | Docs uploads |
|---|---:|---:|---:|---:|---:|---:|
| Recorded | 82 | 8,498.48 | 869.97 | 105 | 10,434.81 | 839.72 |
| Gated | 82 | 6,806.84 | 774.76 | 105 | 7,059.32 | 666.49 |
| Depth 1 | 127 | 7,472.25 | 774.81 | 126 | 7,472.25 | 666.24 |
| Depth 2 | 64 | 6,444.96 | 773.71 | 63 | 6,152.56 | 665.81 |
| Depth 4 | 32 | 5,380.90 | 773.04 | 32 | 5,004.69 | 664.97 |

**Decision.** Keep scalar decode. Perfect two-position grouping saved
0.14% and 0.06% of modeled uploads. Real proposals increased them
12.3% and 26.0%. The same ideal grouping saved about 14% in operands
on both wider panels, yet only 1.2% and 2.4% of uploads versus the
corresponding separate turns. Do not pursue a deeper draft to address
PCIe traffic. Revisit speculation for shared dense computation and
launch amortization once the scalar execution cost is lower.

### Can the final attention convolution publish directly to the host?

**18 December, core-1, 6c9981e.** Test the last copy on the scalar
attention path. Allocate a private 18 KiB mapped host row lazily per
stage sequence. Let the existing post-convolution kernel store its
4,608 FP32 outputs there. Keep its stream drain, copy the result into
the caller's buffer only on success, and free the mapped row during
sequence teardown. Keep the existing device destination for prompt,
multi-row and device callers. This removes one copy call per layer.
The convolution still writes the same number of output bytes over PCIe.

**Operator check.** Under the raw campaign root reproduce from
dec18MapConv/run.sh and patch.py in a fresh sibling with HEAD sources
at the revision above. instrument.patch SHA-256 prefix 7800dbcd021b.
Use dec17GateShiftFinal/key.sh for both libraries with only
-DIFN_SMALL_MAP_CONV added in map.sh. CUDA 13.5, sm_120a, contraction
off. Control bd7b224905dc8c55, candidate 5271d204c1255dbf.
After reserving and guarding both cards run:

```sh
taskset -c 16 python3 -B test/inkling2_small_gate_compare.py "$MODEL" "$PWD/nv.so" "$PWD/map.so"
for tool in memcheck initcheck; do
  /usr/local/cuda-13.5/bin/compute-sanitizer --tool "$tool" --error-exitcode 55 \
    python3 -B test/inkling2_small_gate_compare.py "$MODEL" "$PWD/nv.so" "$PWD/map.so" --short
done
taskset -c 16 python3 -B test/inkling2_small_gate_compare.py "$MODEL" "$PWD/map.so" "$PWD/nv.so"
```

All compared output bytes matched. Both short checks reported zero
errors. Across both orders each pass timed 2,400 calls per device
after warm-up. Per-device medians were 142.32–144.28 µs for the
control and 139.06–141.72 µs for direct output. Even 3 µs saved
on every layer would only recover 0.144 ms per transition.

**Inference.** dec18MapLong/run.sh derives measure.sh from
dec17GateShiftLong. Its Python driver is 180fe39b150e, named host
893193a77653. The exact CUDA sources are in dec18MapConv.
Use the same guarded extended recipe, scan recycling, prompt profile,
staging and seven 21,800-token inputs. Compare generation.json in
{before,lanes,after}/long21800 using compare-solo-crossover --matched.
Exclude the first generation, pool six fresh requests with 511
transitions each. ITL uses nearest rank in ms. Energy sums both board
counters during decode. Low-priority compilation of the query split
overlapped part of the first control on separate CPUs.

| Arm | Decode tok/s | Prefill tok/s | ITL p50/p95/p99 | Upload MiB/step | GPU J/step | Six requests s |
|---|---:|---:|---|---:|---:|---:|
| Original | 33.138 | 2,096.81 | 29.02/38.01/46.22 | 147.16 | 11.239 | 154.904 |
| Mapped | 33.414 | 2,095.51 | 28.79/37.84/46.08 | 147.14 | 11.603 | 154.177 |
| Return | 33.046 | 2,097.38 | 29.09/38.16/46.04 | 147.16 | 11.676 | 155.143 |

All 21 generations matched the archived token IDs, both full logit
hashes, prompt picks and remote counts. No observed swaps or fresh
storage bytes. All arms peaked at 93,358/94,880 MiB sampled. Peak
process RSS was 380,782,216 KiB. Both cards returned idle.

**Decision.** Leave this as a scratch experiment. Decode gained
0.97% over the control midpoint with per-request wins on 4/6 and
6/6. P99 and energy remained inside the control range. One candidate
process and a larger observed gain than suggested by the isolated
screen leave substantial uncertainty. At 33.414 tok/s another
4.93 ms per transition is required to reach 40.

### Can the peer compute a suffix of the query projection?

**18 December, core-1.** The packed gate and Q use the same normalized
input. Extend the existing peer BF16 projection with complete output
rows from the end of Q. Place them first, ahead of the gate, relative
and sink rows in the packed return. Compute only the leading rows on
the layer owner. Move the query scratch directly before the gate so
the existing copy fills the suffix without a new launch or fence.
No KV moves. Keep full Q available locally for prompts and fallback.

**Estimate.** dec18QueryModel/run.sh rechecks all 24,528 calls and
reproduces dec17GateShiftTrace/packed.json before estimating savings.
Scale the Q and peer durations by their respective new row counts.
Compare the later of Q completion and peer download completion before
and after. Hold other gaps constant. At unchanged copy costs the
1,024 and 1,536 splits predict 0.293 and 0.362 ms saved per transition.
Scaling both copy leg durations by the new payload gives 0.284 and
0.341 ms. This assumes projection time varies linearly with rows.

**Measurement.** Raw dec18QueryTail/run.sh and patch.py. Base 6c9981e,
instrument.patch 88539d8dd172. Apply to a clean scratch tree and use
the same operator commands as dec18MapConv. Replace map.so with
q1024.so or q1536.so and compile each from that experiment's control
build.sh with -DIFN_SMALL_QUERY_TAIL=1024 or 1536. Control bd7b224905dc,
variants 0f54a3037b99 and 2d2dece84ef8. All byte checks passed,
including prompt-to-decode handoff. Short memcheck and initcheck
reported zero errors on both. No mapped convolution in this screen.

| Extra rows | Control p50 µs | Split p50 µs | Control p95 µs | Split p95 µs |
|---|---:|---:|---:|---:|
| 1,024 | 143.05 | 144.24 | 173.48 | 162.87 |
| 1,536 | 142.48 | 144.40 | 167.79 | 154.79 |

Median of ten device/pass statistics per arm, 2,400 timed calls each.
Both process orders included. These statistics mix local and global
layers and cannot predict request tail latency. The extra peer weights
cost 216 and 324 MiB per card plus scratch. Each transfer leg grows
by 4 or 6 KiB per layer.

**Decision.** Reject uniform query splitting before full generation.
The median regressed despite modeled slack. The faster p95 warrants
separating dynamic layers from ordinary layers before attributing
any gain. Keep the existing query owner. Metrics remained active,
inference remained inactive and both cards returned to idle.

**Layer check.** dec18QueryLayers/run.sh repeats both orders and
libraries, changing only timing buckets in inkling2_small_gate_compare.py.
Bucket by device and layer index modulo six equal to five. All output
comparisons passed. Median of ten per-device pass medians, µs:

| Rows | Sliding control | Sliding split | Global control | Global split |
|---|---:|---:|---:|---:|
| 1,024 | 142.28 | 143.86 | 166.62 | 162.10 |
| 1,536 | 142.26 | 144.08 | 166.45 | 152.25 |

For 1,536 rows all global split medians (151.94–152.33) beat all
controls (163.74–167.50), while every sliding median regressed.
Weighting just the global difference by eight layers gives 0.114 ms
per transition at the short positions in this test. Replicating only
the four peer matrices per device would cost 54 MiB each. This narrow
opportunity cannot explain the remaining multi-millisecond gap. Defer
the layer-specific branch. Both cards returned idle.

### Can device-resident frame computation remove scalar host boundaries?

**18 December, core-1.** Measure the cost before moving ownership.
dec18FrameGaps/measure.py replays the key-first English trace
dec17GateShiftTrace/trial/long21800.sqlite. Within each NVTX attention
and post range, place the first kernel start and the last kernel end
across both GPUs. Check that the corresponding 18 KiB download starts
after the last kernel and finishes inside the range. All 49,056
downloads reconciled over 511 transitions.

| Kernel boundary | Count | Median µs | Total ms/transition |
|---|---:|---:|---:|
| Attention to post | 24,528 | 47.31 | 2.313 |
| Post to attention, same owner | 23,506 | 50.80 | 2.647 |
| Post to attention, change owner | 511 | 92.49 | 0.093 |

These gaps include copies, CPU arithmetic, scheduling and profiler
overhead. They exclude embedding and head boundaries. The same-owner
4.96 ms is a generous budget for replacement, since some transfers
and submission work would remain.

**Isolate the arithmetic.** The new test/inkling2_small_frame_cost.cu
uses the actual short-frame kernels on deterministic packed state for
each attention and post projection. Retain the three serial FP32
reductions in channel order. Each GPU handles its ordinary 24 layers,
including one- and three-branch queries and block boundaries. Preload
all inputs. No residual updates, archive maintenance, owner handoff,
attention, MoE or transfer of the resulting rows inside this timer.

The first arm copies the scores out, evaluates host softmax and copies
the probabilities back. The two diagnostic arms retain the computation
of scores but feed the recorded probabilities directly into the mixture.
One submits individual kernels and one captures them on the per-thread
stream. Check graph sizes of 237 and 240 kernels respectively for GPUs
0 and 1. Restore clean scratch before each sweep and compare the entire
allocation bytewise with the live-softmax arm after timing. Frozen
probabilities are valid only on that fixture. They cannot serve requests.

**Implementation.** IFN_SMALL_VECTOR_FRAME in the Small qualification
source aligns the short reduction buffer to 16 bytes, loads four adjacent
products per shared-memory instruction and adds them in the original
scalar order. No reassociation or new storage. The existing path remains
the default. dec18FrameGraph first measured the unmodified kernels.
dec18FrameVector stopped before CUDA execution on an unexpanded pragma.
dec18FrameVector2 and dec18FrameMore used a constant to sweep unrolling.
At 8/16/32/64/96/128 vector loads per unrolled group, median graph times
were 3.772/3.454/3.294/3.245/3.209/3.192 ms. The raw live output
hash matched a7bab6790f75 across variants. Keep 128 for the experiment.

**Reproduction.** Raw dec18FrameFinal/run.sh, base 6c9981e, Small CUDA
frame source ca502afbcd41, cost fixture 529ae0d08504. Use the existing
dual UUID reservation, both idle guards and CUDA 13.5 environment.
From the checkout:

```bash
for i in 0 1; do
  flags=()
  if [[ "$i" = 1 ]]; then flags=(-DIFN_SMALL_VECTOR_FRAME); fi
  nvcc --default-stream per-thread -std=c++20 -O3 --Werror all-warnings \
    --fmad=false -arch=sm_120a -Itest "${flags[@]}" \
    test/inkling2_small_frame_cost.cu -o "cost$i"
done
taskset -c 16 ./cost0 >regular0.log
taskset -c 16 ./cost1 >regular1.log
taskset -c 16 ./cost0 >regularreturn.log
for tool in memcheck initcheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 55 ./cost1 quick
done
```

Sum the two sequential GPU durations by arm and round. Rotate arm order
after one excluded warm-up. Median of 24 sums in ms, range in parentheses.

| Build | Live softmax | Frozen | Frozen graph |
|---|---:|---:|---:|
| Control | 4.929 (4.917–5.024) | 3.856 (3.848–3.865) | 3.785 (3.775–3.791) |
| Vector | 3.972 (3.950–4.009) | 3.264 (3.259–3.285) | 3.193 (3.189–3.202) |
| Return | 4.929 (4.916–4.993) | 3.849 (3.845–3.867) | 3.776 (3.773–3.788) |

Both sanitizer runs had zero errors. Independently build the shortcheck2
frame shadow recipe with -DIFN_SMALL_VECTOR_FRAME added to frame.sh.
dec18FrameFinal checked both projections against the CPU on all layers
at 1, 2, 7, 32 and 128 rows, including rejection and recovery for malformed
gain. The 129 versus 127+2 resident split matched. The earlier vector
prototype also reduced median synchronous resident frame time by 3.0–7.6%
at 2/4/8/16/32/64/128 rows in dec18FrameResident, six samples per arm.
Both GPUs returned idle with metrics active.

**Decision.** Retain the opt-in frame experiment. Live frame time fell
19.4% but still exceeds the earlier 2.858 ms named CPU preparation.
With frozen probabilities and graph replay, the measured difference
from the same-owner gap is only about 1.77 ms before omitted work.
These are different fixtures, not a projected inference speedup. Defer
the scalar ownership change. No inference path or numerical profile changes.

### Can delayed expert pinning restore prefill with ordered value lookahead?

On 18 December replay dec17BlendLong/before with its archived inputs,
driver 2147202c7d68, CUDA 7c04a97bbc6b, host 893193a77653 and stage
f8145faad052. Change only the backing policy in the middle process.
Use dec18LatePins/run.sh and config.sh under the campaign root.
From that configuration run the following in a fresh subshell per arm,
setting OUT to a separate directory and keeping SCAN_FORMAT_BANDS=0.

```sh
# Before and after
unset PROMPT_PIN_AFTER_MIB
EXPERT_PINNED_MIB=0 bash tools/benchmark_small_campaign.sh extended
# Delayed
EXPERT_PINNED_MIB=61420 PROMPT_PIN_AFTER_MIB=157696 \
  bash tools/benchmark_small_campaign.sh extended
```

B=1, seven 21,800-input dev prompts with 512 outputs per arm. Exclude
the first request from pooled results. Each remaining prompt contributes
511 decode intervals. Use summarize --solo-turnover and sum each
phase's expert tier counters. Divide pinned payload by total uploads.
The historical 2,344 tok/s rotation used one output and different
retention settings. This test measures prefill alongside real decode.

| Metric | Before | Delayed | After |
|---|---:|---:|---:|
| Initial TTFT s | 22.23 | 32.81 | 22.31 |
| Fresh median TTFT s | 10.31 | 10.62 | 10.33 |
| Prefill tok/s | 2,097 | 1,999 | 2,093 |
| Decode tok/s | 34.949 | 34.138 | 34.859 |
| ITL p50/p95/p99 ms | 27.53/36.57/44.40 | 27.98/37.72/47.48 | 27.58/36.27/43.78 |
| Prompt upload GiB/request | 172.04 | 173.23 | 172.15 |
| Decode upload MiB/transition | 147.14 | 171.14 | 147.16 |
| Direct pinned share, prompt/decode | 0/0% | 20.77/40.21% | 0/0% |
| Board J/transition | 10.72 | 11.26 | 11.19 |
| Six requests s | 150.12 | 155.23 | 150.46 |

All 21 matched archived predictions, prefill and decode logit digests,
prompt picks and remote counts. No observed swap or fresh process
storage reads. Sampled peaks 93,358/94,880 MiB on the GPUs in each
arm. Peak RSS 380,933,528 KiB. Both devices returned idle and the
service state stayed unchanged.

Reject this combination. The policy makes pinned sources eligible for
earlier device eviction. Decode payload rose 16.3% and the candidate
lost to both controls on five of six prompts. Against their midpoint
decode fell 2.2% and prefill fell 4.5%. The first two fresh requests
account for about 3 s of extra prefill time. Two later prompts beat
both controls. This one crossover cannot isolate the effect of pinning
at fixed residency. Retain the bounded staging teams.

### What is the scalar owner doing while no GPU work is pending?

On 18 December replay both checked dec17BlendTrace captures with the
lookahead, key-first and format-band settings above. Raw dec18Owner
contains run.sh and the two JSON reports. One 511-transition dev
continuation per family. Include gaps between steps.

```sh
for t in Long/long21800 Code/long8192; do
  python3 -B tools/analyze_small_submit.py --decode --owner "$RAW/dec17BlendTrace/$t.sqlite"
done
```

Of both-device idle time, split only intervals where no matching API
has begun for a pending kernel or copy. Intersect with runtime calls
on the thread issuing ifn_scalar_step, giving synchronization calls
precedence over memory management, then other APIs. Exclude worker
thread calls from this subdivision. Each idle union matches the
archived activity_s.neither to the nanosecond. Units are ms/step.

| Interval | Long | Code |
|---|---:|---:|
| Traced wall | 30.849 | 39.686 |
| Both idle | 9.933 | 12.890 |
| Pending after API return | 2.341 | 2.676 |
| Pending inside API | 1.263 | 1.647 |
| Unissued total | 6.329 | 8.566 |
| ↳ Stream, event or device synchronize | 0.175 | 0.252 |
| ↳ Memory query, allocation or free | 0.387 | 0.807 |
| ↳ Other owner CUDA calls | 0.358 | 0.363 |
| ↳ Outside owner CUDA calls | 5.409 | 7.144 |

The two host preparation spans account for 2.911 / 3.014 ms outside
owner calls. Lead, refill and drain contribute 0.822 / 2.374 ms
outside those calls. These intervals include host computation, waits
and profiler overhead. A synchronization dependency can delay future
work even when the API call overlaps earlier GPU work.

Subtracting every unissued interval leaves 24.520 / 31.120 ms.
Removing every idle interval leaves 20.916 / 26.796 ms at fixed
device activity. Even the latter exceeds the 25 ms target on code.
These are sensitivities within traced timelines. They motivate
measuring dual-link service at fixed misses before restructuring the
owner. Use unprofiled runs to judge candidate throughput.

### Would splitting each missed expert evenly across the GPUs help?

**18 December, core-1.** Measure the transfer part of an alternative
to expert ID parity before changing the layout. Feed the two
dec17LinkReplay visit lists to the same guarded link replay as above.
Use whole / --halves / whole, separate processes. Raw dec18Half/run.sh
and results.sh, source based on 6c9981e. Both traces re-exported
exactly from dec17BlendTrace. Keep the two 512 MiB rotating synthetic
sources per device (one pageable and one pinned), worker placements,
1 MiB tile size, two three-slot staging teams, eight destination slots
per device and per-expert drains. Before timing, verify copies back
byte for byte for both formats on both cards in all three modes.

In --halves, each owner sends half of all four extents for every
miss. Both owners handle the original sum of misses at that visit.
The analyzer checks both half counts against the original visit,
includes both timelines even for a formerly single-link upload and
charges the original number of whole bytes. No change to miss order
across layers or total payload. Prepacked halves only. No reshaping,
peer exchange, arithmetic, competing compute or changed cache misses
in these times. This experiment measures transfer feasibility only.

```sh
# After the existing UUID guards and strict link replay build.
timeout 360 taskset -c 6,7 ./replay --halves <visits >times
python3 -B tools/analyze_small_link.py "$trace" "$report" --replay times --halves
```

Per process take the median of four alternating rounds. Each round
sums the first active owner start to last active owner finish per
visit over 511 transitions including zero-miss steps. Late slowest
uses the original 20 slowest steps after step 128. All cells in ms
per transition. Code has 9,492 visits and Long has 3,478.

| Source | Whole | Halves (range) | Whole return | Late slowest whole / halves / return |
|---|---:|---:|---:|---:|
| Code staged | 11.392 | 11.628 (11.586–11.659) | 11.090 | 38.55 / 38.52 / 37.40 |
| Code pinned chunks | 8.916 | 6.412 (6.126–7.310) | 8.909 | 26.76 / 19.50 / 26.80 |
| Code pinned banks | 8.428 | 6.013 (5.699–6.560) | 8.430 | 25.30 / 19.54 / 25.30 |
| Long staged | 3.271 | 3.526 (3.449–3.537) | 3.279 | 8.42 / 9.04 / 8.45 |
| Long pinned chunks | 2.835 | 2.131 (1.926–2.384) | 2.831 | 7.03 / 5.47 / 7.03 |
| Long pinned banks | 2.679 | 1.862 (1.604–2.034) | 2.680 | 6.66 / 4.93 / 6.65 |

On formerly single-link visits, pinned-bank throughput rose from
52.47 to 84.96 GiB/s on code and 52.49 to 82.31 on Long. Staged
throughput on the same visits reached only 44.15 and 43.10 GiB/s
with halves. Relative to the midpoint, overall staged intervals grew
3.4% and 7.7%. Even the all-pinned bank comparison recovered only
2.42 and 0.82 ms before paying for any cross-device exchange.
The synthetic source fits into locked memory, unlike the full host
tier. Keep whole-expert ownership. Both GPUs returned idle with
metrics active and the inference service still inactive.

### Can the target router identify a cold expert one layer early?

**18 December, core-1, diagnostic only.** During each scalar transition
make three private copies of the input frame, reuse ifn_small_mlp_input
with the target layer's original normalization and depth weights, then
score each with the resident BF16 router and ifn_small_probe_rank.
The production computation reads none of the estimates. Also score the
actual normalized input to check selected set membership. Dispatch sorts
by ID for reduction. Comparing that ordering with descending score order
would count spurious differences.

- Zero uses current hidden state with the attention contribution set to zero.
- Last substitutes the same layer's previous token attention contribution
  after convolution. Clear it between requests. The first step uses zero.
- Prior substitutes the preceding layer's pre-expert residual for the
  current hidden state and zero for current attention. This can start at
  the preceding post callback. Skip layer zero.
- Agree keeps the intersection of Zero and Last in Zero rank order.

Run the estimates at the real post callback for observation, without
issuing speculative transfers. Record both directory masks before
refill. Filter out predictions already present on their parity owner.
This grants even Prior the directory at target lookup. Count every
incorrect nonresident prediction as extra bytes. Give no reuse credit
for a possible later hit. Use each layer's actual bank size. Reconcile
missing bytes against both device counters on every request.

**Reproduction.** Raw dec18ForecastRoute/run.sh and stats.sh. In a
disposable checkout of 6c9981e, generate the row-dots host variant and
apply the capture patch before compiling. Only the diagnostic host and
Python driver change from dec17BlendLong/format and dec17BlendCode/format.
CUDA 7c04a97bbc6b, stage f8145faad052. Diagnostic host dae7f49c7325,
C source bd125a2a57f8 and Python source 76999d4301c7. The driver
writes IDs and residency masks under the raw output directory.
Keep the diagnostic out of timed runs.

```sh
python3 -B docs/performance/small-decode/row-dots.py <test/inkling2_small_text.c >row.c
mv row.c test/inkling2_small_text.c
git apply docs/performance/small-decode/forecast.patch
# Use dec17RowNamed/candidate.sh with its existing frame and decoder inputs.
# Under the original guarded rotation environment, once per family
SCAN_FORMAT_BANDS=1 bash tools/benchmark_small_campaign.sh extended
# Replay against the earlier Nsight capture of the first fresh prompt
for arm in Long Code; do
  n=21800
  if [ "$arm" = Code ]; then n=8192; fi
  python3 -B tools/analyze_small_forecast.py "$RAW/dec18ForecastRoute/$arm/long$n" "$n" \
    --timing "$RAW/dec17BlendTrace/$arm/long$n.sqlite" "$RAW/dec17LinkReplay/$arm.txt"
done
```

**Correctness.** All 14 generations matched the archived prompt picks,
remote counts, output IDs and both logit digests. No sampled process
swap. The shadow router on the actual input matched all 343,392
eight-expert sets. First-step Last matched Zero on every layer. For
each family exclude the startup request and pool six fresh prompts
with 511 transitions each. Long transferred 143.26 MiB per transition,
Code 455.79. Count full predicted top eights, omitting residents.
Overlap is the average number of correct selections including hits,
per eligible layer. Precision is useful divided by predicted bytes.
Coverage is useful divided by actual missing bytes.

| Workload and estimate | Overlap | Useful MiB | Extra MiB | Precision | Coverage |
|---|---:|---:|---:|---:|---:|
| Long Zero | 4.82 | 72.66 | 820.06 | 8.1% | 50.7% |
| Long Last | 4.92 | 47.58 | 191.44 | 19.9% | 33.2% |
| Long Prior | 4.39 | 46.72 | 755.96 | 5.8% | 32.6% |
| Long Agree | 3.77 | 37.75 | 67.41 | 35.9% | 26.4% |
| Code Zero | 5.47 | 267.67 | 689.25 | 28.0% | 58.7% |
| Code Last | 5.36 | 204.95 | 206.62 | 49.8% | 45.0% |
| Code Prior | 5.07 | 211.67 | 687.50 | 23.5% | 46.4% |
| Code Agree | 4.46 | 171.40 | 66.97 | 71.9% | 37.6% |

**Filtering.** In raw rank3.py first count each nonresident Prior
prediction by layer and predicted rank on fresh prompts 1–3. Keep
buckets with at least 16 observations and at least two thirds correct.
Apply only those buckets to prompts 4–6. On Long, 16 buckets gave
52.7% precision and 1.45% coverage. On Code, 99 gave 73.8% and 10.8%.
Also conditioning on 0, 1 or 2+ earlier misses in layers L−5 through
L−2 in the same step reduced coverage to 1.15% and 8.99%. This split
uses development data. It grants unlimited time to complete guesses.

**Lead time.** Use the earlier, unmodified Nsight timeline of the
first fresh request. Skip visits where miss counts differ on either
GPU between captures. Long excludes 9 of 24,528 visits and retains
155.57 MiB/transition. Code excludes 3 and retains 530.97. Simulate
each link at 53.55 GiB/s, half the measured concurrent pinned rate.
Grant free prediction, free staging and exclusive bandwidth until the
target post callback starts. Ignore contention with current expert
transfers, compute, allocation and eviction. Issue in predicted order
per device. Count whole experts available by then and, separately,
credit any useful partial next transfer. Partial credit assumes bytes
can be retained until demand. The oracle knows all true misses at
release. Prior and its oracle start at the previous post entry and
exclude layer zero. Other estimates start at target attention entry.
Percentages use all matched missing bytes including layer zero.

| Release and estimate | Long complete | Long incl. partial | Code complete | Code incl. partial |
|---|---:|---:|---:|---:|
| Previous post, oracle | 83.72% | 94.41% | 86.59% | 92.91% |
| Previous post, Prior | 27.68% | 30.90% | 46.86% | 50.24% |
| Attention, oracle | 15.29% | 60.74% | 9.53% | 51.91% |
| Attention, Zero | 6.79% | 30.97% | 6.15% | 33.83% |
| Attention, Last | 4.57% | 19.42% | 4.83% | 27.80% |
| Attention, Agree | 3.57% | 16.11% | 4.25% | 24.66% |

**Decision.** Reject unconditional cross-layer uploads. Prior would
send an extra 618.62 / 530.74 MiB per transition with partial credit.
Agree during attention is more selective on Code (130.94 useful and
32.90 extra MiB), yet Long still wastes 46.71 to cover 25.07 MiB.
Even at the ideal per-link rate a serial 130.94 MiB costs 2.39 ms.
These modeled bytes are not a measured wall-time improvement. A
credible trial needs bounded partial buffers, useful prefix retention
and demand priority, with an explicit charge for the two extra router
passes. Neither activation estimates nor their schedules are enabled.
Both devices returned idle and the service state stayed unchanged.

### Can requests share more resident experts by changing cohort membership?

**18 December, core-1.** Earlier experiments kept the same requests
together. Grouping all eight rows within a layer reduced modeled PCIe
traffic by less than 1%. Instead, consider an offline queue of eight
independent waiting requests. Is there a partition into two successive
groups of four that puts fewer distinct demands on the cache?

**Rule.** Use only the token IDs in each prompt. The affinity of two
prompts is the sum over token IDs of the minimum of their two counts.
For each of 35 partitions, sum this affinity over the six pairs inside
each group. Maximize the sum, break ties lexicographically, keep the
oldest request in the first cohort and retain queue order within each
group. Never wait for more requests in this model. Never move a request
across a window. The warmup cohort stays first. The three resulting
zero-based permutations relative to the window are 0346/1257,
0137/2456 and 0357/1246. This is a benchmark choice only.

**Offline screen.** Raw dec18Grouping/screen.jsonl. Reconcile
dec17BoundTrace with its two device counters and shared picks. Join the
two halves of each pair by step. Count each selected expert once per
paired layer visit. For each candidate cohort and GPU use all future
counts to select an ideal static set of whole experts by bytes avoided
at the configured 74/80 GiB limits. Charge each visit outside the set,
giving placement and transient slots for free. This model ignores
eviction and prompt state. Its best partition minimizes only this static
cost. Dynamic caching can do better or worse. No future information
enters the prompt rule. Each window contributes 1,016 transitions.

| Window | FIFO MiB/transition | Prompt rule | Best | Worst | Rule rank / 35 |
|---|---:|---:|---:|---:|---:|
| 1 | 642.67 | 408.25 | 408.25 | 671.43 | 1 |
| 2 | 433.19 | 380.35 | 377.97 | 456.70 | 2 |
| 3 | 490.36 | 383.83 | 383.83 | 538.95 | 1 |
| Combined | 522.07 | 390.81 | 390.02 | 555.70 | |

**GPU experiment.** Raw dec18Cohort/run.sh and config.sh. Use the
dec17BoundFour driver c8da8c2884ac, CUDA dec17LocalQual4/native.so,
host dec17RowLive/layerhost.so and stage f8145faad052. Test driver
639757151628 adds the order override immediately after loading the
28 prompts. All three arms use the same test driver. Run under the
existing guards with the dec17BoundTrace/measure.sh environment,
TC_PAIR=scalar, TC_TURNOVER=transitions, IFN_STAGE_OVERLAP=1,
TC_OUTPUTS=128, REPEAT=7. Here scalar is the harness argument, which
the fixture maps to stage-pairs. The panel checker requires four
independent lanes and two executing pairs. For each arm set a fresh
OUT and run bash tools/benchmark_small_campaign.sh extended. Set
IFN_REORDER_PANEL=1 for the middle arm only. The permutation is
generated outside request timing. No prefix reuse.

```sh
python3 -B tools/small_cohort_order.py "$RAW/dec17BoundTrace"
for arm in before grouped after; do
  opts=()
  if [[ $arm = grouped ]]; then opts=(--grouped); fi
  python3 -B tools/small_cohort_order.py "$RAW/dec18Cohort/$arm/pair8192/interleaved.json" \
    --serial "$RAW/dec17FourExtend/combined.json" "${opts[@]}"
done
```

Charge waiting time under the assumption that all eight requests in
each window arrive at its start and cohorts execute back to back. Add
the measured first cohort wall time to the second cohort's TTFT and
map back to original request IDs. This excludes real arrival gaps,
admission overhead and HTTP service time. All totals below exclude
warmup and cover 24 requests, 3,048 decode transitions per arm.

| Warm metric | FIFO | Grouped | FIFO return |
|---|---:|---:|---:|
| Aggregate committed decode tok/s | 36.261 | 41.656 | 36.134 |
| Aggregate prefill tok/s | 1,773 | 1,700 | 1,771 |
| Output tok/s with prefill | 15.756 | 16.267 | 15.720 |
| Decode upload MiB/transition | 922.62 | 714.10 | 922.61 |
| GPU 0 / 1 MiB/transition | 387.97 / 534.65 | 295.06 / 419.04 | 387.97 / 534.65 |
| Shared picks / selections | 2.83% | 4.57% | 2.83% |
| ITL p50/p95/p99/max ms | 106/152/247/687 | 91/137/237/641 | 106/153/254/704 |
| Mean TTFT inside cohort s | 18.34 | 19.13 | 18.36 |
| Queued TTFT mean / max s | 35.08 / 52.80 | 35.03 / 53.22 | 35.17 / 52.95 |
| Board J/transition | 9.63 | 9.03 | 9.80 |

All 84 lane runs matched their isolated references on IDs, prompt and
decode logit hashes and prompt picks. Maximum progress skew one token
inside a cohort. No sampled process swap or warm process storage reads.
Peak observed GPU memory 90,870 / 91,270 MiB, peak RSS 387,158,516 KiB.
Both devices idle at release. Service state unchanged.

Against the control midpoint, decode improved 15.08%, with 22.60%
fewer uploaded bytes. All three eight-request windows improved decode
against both controls. Prefill fell 4.05%. Including prefill, throughput
improved 3.36%. Window two took 62.73 s against 62.25 and 62.26.
Mean queued TTFT masks the cost to individual users. Five requests
waited over ten seconds longer than the control midpoint. The largest
increase was 34.31 s and the largest decrease 33.77 s. Grouping
therefore requires an explicit allowance for changing admission order.

**Reverse order, new excerpts.** Raw dec18QueueCheck/run.sh, inputs.py
and results.sh. Keep the four warmup prompts. Take the remaining
non-overlapping 8,192-token blocks from dev/{c,english,json,typescript}
and held/{agent,extraction,hungarian,legal,math}, in that order. Exclude
blocks already used (including the 8,191-token alternate). Shuffle the
remaining 16 with Python random.Random(20261218). Panel JSON SHA-256
3c94a3372e3af1d3b088c7a3c444839964c131f7c09a1af801a9e8e57cd2c6a9.
This is a new partition of existing source files. The sources have
also appeared in development measurements.

First run TC_PAIR=serial with the dec17FourExtend standalone fixture
using these 20 inputs (driver 75abeb5eded4). Require all 128 output
IDs per request and matching hashes and picks for the common warmup.
Use the same four-lane setup as above with five cohorts, test driver
c806ffed46e4 and the unchanged prompt rule. Window orders 0246/1357
and 0236/1457. Check grouped, fifo and return with the same tool,
passing --serial serial/pair8192/generation.json and --grouped for the
outer two arms. Reconcile all 60 lane runs against isolated predictions,
prompt and decode hashes and pick counts. All passed.

| Warm metric | Grouped | FIFO | Grouped return |
|---|---:|---:|---:|
| Aggregate committed decode tok/s | 49.616 | 46.396 | 49.186 |
| Aggregate prefill tok/s | 1,841 | 1,832 | 1,805 |
| Output tok/s with prefill | 18.257 | 17.754 | 17.974 |
| Decode upload MiB/transition | 494.91 | 576.35 | 495.02 |
| GPU 0 / 1 MiB/transition | 164.58 / 330.33 | 200.08 / 376.28 | 164.58 / 330.44 |
| Shared picks / selections | 6.37% | 4.82% | 6.37% |
| ITL p50/p95/p99/max ms | 75/116/184/559 | 80/122/210/601 | 76/118/186/558 |
| Mean TTFT inside cohort s | 17.66 | 17.74 | 18.01 |
| Queued TTFT mean / max s | 32.38 / 47.22 | 32.19 / 46.78 | 32.95 / 48.34 |
| Board J/transition | 8.22 | 8.51 | 8.20 |

Over 2,032 measured transitions per process, the grouped midpoint
improved aggregate decode 6.48%, reduced transfers 14.12% and improved
output including prefill 2.04%. Both windows beat FIFO on decode in
both grouped processes. The second window took 57.50 s on return
against FIFO's 57.07 s. Three requests waited over ten seconds longer
against FIFO, up to 29.59 s. Peak sampled GPU memory 90,870 / 91,266 MiB,
RSS 385,584,436 KiB. No sampled process swap or warm process storage
reads. Maximum lane skew within a cohort one token. Both cards returned
idle and the inference service remained inactive with metrics active.

**Decision.** Keep as an offline throughput experiment. It reduced
uploads and improved decode across all five windows. Queue time for
individual requests can regress by an entire cohort. Preserve FIFO
for interactive traffic. No change to serving, kernel arithmetic,
public interfaces or Mini. These fixed cohorts remain below the B=4
90 tok/s target. The two panels contain too few windows for a
general serving claim.

### Can we keep FIFO admission and change just the execution partners?

Replay the six warm dec17BoundTrace cohorts with each of the three
matchings of four lanes. Fix the oldest lane first and keep the two
remaining lanes in FIFO order. Hold the recorded post-prefill cache,
prompt scores and routes fixed. Count a selected bank once per pair
and layer for logical operand bytes. Replay actual cache slot matching
for estimated uploads. Each cohort contributes 4 × 127 transitions.

```sh
python3 -B tools/small_cohort_order.py "$campaign/dec17BoundTrace" --partners >check.jsonl
```

All 18 rows matched dec18Partners/results.txt from the scratch
replay, including both-device totals and GPU 1 uploads. Average
MiB per committed transition across the 3,048 transitions per policy:

| Partners | Logical expert operands | Estimated H2D | GPU 1 H2D |
|---|---:|---:|---:|
| FIFO | 7,258.32 | 922.46 | 534.45 |
| Largest prompt token multiset overlap | 7,132.03 | 922.17 | 534.26 |
| Independent minimum per column | 7,132.03 | 922.00 | 534.20 |

Prompt overlap minimized logical operands in all six cohorts. Most
of those shared operands would already hit the cache. Even selecting
the best matching for total uploads with hindsight saved only 0.05%.
The last row allows different choices per column. It bounds just these
three fixed pairings under the replay assumptions. Preserve FIFO.
No live latency, bandwidth or throughput inference from this replay.

### Would releasing per-lane attention scratch materially improve residency?

**18 December, CPU replay on core-1.** Repeat the dec18Room measurements
with the Bound and WideMean commands in the popularity section, retaining
`--capacity` and dropping `--counts`. Skip cohort zero. The new
frequency_at_cap field uses the same slot search and prompt seed as
the measured panel (scale1 at four lanes, scale8 at eight). Start with
identical keys, admit only actual misses, and allow growth to the
configured cap. Compare with replay at the recorded final payload
granted from the start. Sum upload bytes and divide by 3,048 or 2,032
committed transitions. The gap column averages capacity minus final
payload across cohorts. All units are MiB.

| Lanes | GPU | Gap | Actual/step | Replay/step | At cap/step | At cap offline floor/step |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 0 | 3,330 | 387.95 | 388.02 | 346.72 | 201.73 |
| 4 | 1 | 6,739 | 534.58 | 534.45 | 441.98 | 262.34 |
| 8 | 0 | 7,294 | 530.92 | 530.92 | 432.32 | 229.22 |
| 8 | 1 | 10,754 | 724.66 | 724.59 | 552.86 | 306.03 |

The cap is hypothetical. The allocator also protects an 8 GiB reserve.
Even granting all the gap as free space, the heaviest B=8 cohort
requires 511.91 + 628.28 MiB per transition. At 120 transitions/s
that requires 133.6 GiB/s aggregate and 73.6 GiB/s on GPU 1 alone,
above the measured 107.1 aggregate and about 53.6 on one link.
The offline floor permits future knowledge and fractional eviction.

**Scratch sensitivity.** dec18Room/scratch.py and scratch.txt repeat
the replay with a smaller credit. Use the allocation formula from
dec17LocalQual4/test/inkling2_small_cuda_attention.cu,
ifn_small_cuda_sequence_create_range, at 8,320 reserved positions.
For each device set final to the recorded endpoint plus
`(lanes - 2) * 4 * (512 * 29520 + 128 * 48 * 8320)` bytes.
This models retaining two 252.65625 MiB workspaces with free sharing
of the remainder. No KV, convolution state or precision changes.
The total traffic drops from 922.46 to 908.45 MiB/transition at
B=4 and from 1,255.50 to 1,206.13 at B=8. Avoid a new shared
scratch lifetime for these 1.52% and 3.93% reductions. No GPU
execution, memory reserve changes or latency claims in this test.

### Can one resident expert dispatch replace two or four pairs?

**18 December · core-1 · qualification only.** Keep the layer on its
current owner. Group four or eight independent FP32 inputs in one
router call and one slot reservation window. Launch the existing
4/2/1 expert tiles, including separate resident and refill waves for
mixed residency. Reduce each row in its original rank order. The
independent path bypasses temporal prefill tensor-core dispatch.
There is no temporal convolution, striped join or sequence scheduler
in this experiment.

The first dec18JointTest attempt stopped at the compact 16-slot guard.
The opt-in build keeps the guard and reserves 64 slots. The additional
activation scratch is 48 × 2,304 × 4 bytes, 432 KiB per workspace.
dec18JointWideTest exposed only one device through the single-device
launcher and stopped at device 1. dec18JointBoth and dec18JointIrregular
check the two GPU UUIDs separately before each two-device process
under the campaign lock. No system configuration changes.

Rebuild in the source tree from the dec17LocalQual4/native.sh recipe
with -DIFN_SMALL_COHORT_EXPERTS added to -DIFN_SMALL_PAIR_EXPERTS.
Raw dec18JointWide/native.sh, CUDA 13.5, sm_120a, fmad disabled.
SHA-256 prefixes 2734604ae4bf for native.so, 474cfaaf455e for
inkling2_small_cuda_ep.py and 800b955f6524 for inkling2_small_text.py.
Use dec18JointIrregular/run.sh and report.py. After the UUID checks:

```sh
taskset -c 16 python3 -B test/inkling2_small_cuda_ep.py "$PWD/native.so" --time-cohort
taskset -c 16 python3 -B test/inkling2_small_cuda_ep.py "$PWD/native.so" --check-joint
taskset -c 16 compute-sanitizer --tool memcheck --leak-check full --error-exitcode 40 \
  python3 -B test/inkling2_small_cuda_ep.py "$PWD/native.so" --check-cohort
```

**Workload.** Synthetic weights and inputs, real CUDA dispatch. From
dec18Room/routes.py, match dec17BoundTrace and dec17WideMeanTrace by
pair, step and layer. Excluding startup, merging pair sets reduces
distinct expert visits by 6.30/6.11% at four rows and 15.23/15.28%
at eight (NVFP4/MXFP8). No visit shared all eight picks across all
lanes. The mixed fixture uses 31 → 29 and 62 → 53 distinct visits.
It approximates this overlap only. Also check zero, two and eight
common picks. Force a failed reservation during a split and retry.
Require exact scalar IDs, coefficients and every output byte, distinct
lanes, one miss per absent key and no new uploads in resident samples.

Alternate repeated pairs and one cohort. Time from Python dispatch to
synchronous return, including route selection, host cache access, scatter
and output copy. Five warm-ups then 50 samples per arm, three processes.
Median of process p50s and p95s in µs for all rows, mixed fixture:

| Layer | GPU | Rows | Pair p50/p95 | Group p50/p95 | Rate gain at p50 |
|---|---:|---:|---:|---:|---:|
| 0 | 0 | 4 | 604/606 | 546/549 | 10.6% |
| 0 | 1 | 4 | 606/609 | 547/555 | 10.8% |
| 40 | 0 | 4 | 911/914 | 841/843 | 8.4% |
| 40 | 1 | 4 | 914/923 | 841/844 | 8.7% |
| 0 | 0 | 8 | 1,211/1,307 | 997/1,100 | 21.5% |
| 0 | 1 | 8 | 1,214/1,319 | 998/1,113 | 21.6% |
| 40 | 0 | 8 | 1,878/2,172 | 1,614/1,873 | 16.3% |
| 40 | 1 | 8 | 1,897/2,185 | 1,589/1,887 | 19.4% |

Mixed median times improved on 24/24 comparisons. Disjoint medians
improved 1.3–9.6% across processes and configurations. The large
all-shared speedups are unrepresentative. Keep the optional local
expert operation for a staged execution trial. Wider dispatch ties
histories together and can reduce concurrency between stages. Include
missing weights, head, attention, independent histories and both
pipeline owners before claiming a committed decode rate improvement.

All numerical and retry checks passed, including the original pair
regression on layers 0 and 40 on both GPUs. Compute Sanitizer memcheck
reported zero errors and zero leaked allocations. Both GPUs returned
to idle with 2/26 MiB used. Metrics stayed active and inference inactive.

### Four-row experts in an eight-request pipeline

**18 December · core-1 · full checkpoint.** Test whether the resident
gain survives demand loading and a wider coordination barrier. All
arms have eight independent sequences, pairwise attention with private
queries, convolution histories and output heads. No speculative steps
or prefix hits. Keep stage-local 24/24 ownership and the dec17WideMean
prompt scoring, memory limits, prefetch and FIFO admission. Run the
same enlarged CUDA workspace in every arm. Host and stage SHA-256
prefixes 00ea580dc5fa and f8145faad052, CUDA 2734604ae4bf.
Keep the engine, installed interfaces and Mini untouched.

* Pairs use four workers. Each owns one pair across a stage.
* Quartets use two groups of four. Inside a group one pair yields at
  the expert boundary, the other supplies the remaining two rows.
  A private four-row buffer gathers and scatters. Only one of the
  two pair workers runs at a time under the group’s stage lock. Finish
  both post-convolutions before releasing a stage. Publish four
  outputs together after both heads return. Both groups can advance
  on different cards. This is a fixed-length qualification harness.
* Split uses the same coordination and buffer with two successive
  pair projections. Each dispatch protects only its own working set.

**Reproduction.** Use dec18QuadBefore/run.sh with the dec17WideMean
driver (8c16e96760b1). In a disposable copy apply
[quartet.patch](quartet.patch) with `git apply --unidiff-zero`
to that exact Python file for the grouped arm (cb2154937912).
Apply [quartet-split.patch](quartet-split.patch) on top for the
split arm (8abe7c18679a). Both patches reproduced their measured
driver hashes. These are experimental changes against the archived
driver, unsuitable for direct application to the maintained driver.
Keep normal Python assertions and the GPU reservation and health
checks in each run.sh. Run the extended campaign inside the scratch
copy. Validate each result from the maintained checkout:

```sh
python3 -B test/inkling2_small_tc_pair.py "$RAW/dec17WideOracle/combined.json" \
  "$RAW/dec18QuadTrial/protected/pair8192/interleaved.json" --pipeline-width 8 --mean-demand
```

**Accounting.** Per process, exclude the first eight requests. Each
of the next two cohorts contributes 8 × 127 transitions, with the
first output token charged to prefill. Pool 2,032 transitions and
780,288 expert selections. A triple uses a pair tile and a scalar
tile. A quad uses a single four-row tile. Check all rows against
isolated tokens, prefill and continuation logit hashes and prefill
dispatch counts, including startup. Require synchronous emissions
within each group, non-overlapping ownership on each card, and
nonzero simultaneous ownership across cards. Ownership spans can
include host waits. They do not measure simultaneous GPU activity.

Raw directories under the campaign root have prefix dec18Quad and
the column suffix below. Run the same command with each suffix.
dec18QuadSrc/{report,table,gaps}.py summarize the panels. The two
measured cohorts per process repeat the same 16 prompts across arms,
8,191–8,192 inputs and 128 outputs. These are development results,
below the six-warm-cohort promotion threshold.

| Warm metric | Before | Trial | After | Split | Return |
|---|---:|---:|---:|---:|---:|
| Schedule | Pairs | Quartets | Pairs | Split | Quartets |
| Aggregate prefill tok/s | 2,134 | 2,233 | 2,133 | 2,236 | 2,236 |
| Aggregate decode tok/s | 28.828 | 29.523 | 28.692 | 29.117 | 29.528 |
| Output/s including prefill | 15.525 | 16.059 | 15.483 | 15.947 | 16.069 |
| Mean TTFT s | 30.39 | 29.03 | 30.41 | 29.00 | 28.99 |
| ITL p50/p95/p99 ms | 235/456/542 | 265/328/499 | 235/458/573 | 268/332/500 | 265/328/500 |
| Expert MiB/transition | 1,255.52 | 1,251.19 | 1,255.50 | 1,251.66 | 1,251.20 |
| GPU J/transition | 11.12 | 10.80 | 11.27 | 11.18 | 10.79 |
| Worst lane lead, tokens | 1 | 1 | 1 | 1 | 1 |
| GPU 0/1 peak sampled MiB | 90,696/93,424 | 90,700/93,420 | 90,694/91,260 | 90,702/93,420 | 90,698/91,258 |

**Result.** Trial improved aggregate decode 2.65% against the two pair
controls' midpoint. The quartet midpoint beat Split by 1.40% in
decode and 0.73% including prefill. The prompt implementation was
unchanged. Its measured rate varied between processes, so avoid
crediting that difference to decode. Grouping increased duplicate
picks from 20,598 to 68,453 across the same measured selections.
Only 613 quad tiles ran, with 5,333 triples. Transfers fell just
0.037% against Split. Many shared weights already hit VRAM.

**Latency.** The median gap rose by 30 ms versus pairs. P95 dropped
by 129 ms. The interval from output one to two includes the wait for
the last prefill. Excluding that interval per lane leaves 2,016 gaps
per process. P99 then ran 490/354/493/356/354 ms, with 318/16/326/16/16
gaps over 400 ms. Split recovered most of the tail benefit, consistent
with a scheduling effect. Intervals within each group are correlated.

**Limits.** Stage 1 held its device for 32.08 and 32.14 ms per
aggregate transition across the two quartet arms. For the individual
cohorts the fixed-service ceilings were 28.33 and 34.65 tok/s in
Trial, 28.25 and 34.61 on Return. These divide committed transitions
by the larger of stage 0 plus head time and stage 1 time, assuming
perfect scheduling at the measured service costs. The second card
carried 723 MiB/transition. This schedule alone cannot approach
120 tok/s. Keep it experimental. Next measure which stage service
costs can actually shrink with concurrent expert reads and compute.

All five processes passed isolated reference and ownership checks
on 120 generations (15,360 output IDs counting repeats). No detected
boundary swaps or warm process filesystem reads. Peak process RSS
398,494,812 KiB. Both cards returned idle, monitoring remained active
and inference remained inactive. No HTTP, cancellation or general
continuous batching qualification is implied.

### How much quartet DMA overlaps computation on its destination?

Run dec18QuadTrace/run.sh from the campaign root. Same quartet driver,
model, staging and launch configuration as Trial. Apply the dec18FourNs
harness selection for profiling scalar stage transitions with seven
source pairs, then run profile-extended. Capture only the first warm
eight-request cohort. The two leaders alternate with two partners.
Each partner owns 48 joint expert calls per step for 127 steps. All
24 generations passed the independent serial comparisons on both logit
hashes, predictions and prefill picks without swap. Both GPUs returned
idle (2/26 MiB), metrics active, inference inactive.

Reproduce from the raw campaign root with IFN pointing at the checkout:

```sh
for pair in FourNs:RollingA QuadTrace:QuadTrial; do
  PYTHONPATH="$IFN/test" python3 -B "$IFN/tools/analyze_small_pair_idle.py" \
    "dec18${pair%:*}/protected/pair8192.sqlite" \
    "dec18${pair#*:}/protected/pair8192/interleaved.json"
done
```

Raw reductions in dec18QuadSrc/{four,eight}-idle.json. Reconcile
the transfer size histogram and callback bytes per device. Intersect
the union of expert DMA intervals with the union of kernels on that
device inside each callback. Divide by 508 or 1,016 committed decode
transitions across all lanes. The two GPUs can run simultaneously.
The B=4 trace provides context on a different workload.

| Requests | GPU | Refill calls of 6,096 | MiB/transition | DMA alone ms | DMA with kernels ms | Overlap | Callback ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0 | 5,329 | 473.70 | 11.429 | 0.616 | 5.12% | 19.557 |
| 4 | 1 | 5,283 | 592.07 | 13.806 | 0.658 | 4.55% | 23.384 |
| 8 | 0 | 6,074 | 616.09 | 15.004 | 1.216 | 7.50% | 24.784 |
| 8 | 1 | 6,063 | 811.04 | 18.659 | 1.572 | 7.77% | 30.215 |

**Observer effect.** The profiled interval took 70.257 s versus
37.633 and 37.635 s uninstrumented (27.00 aggregate tok/s in each).
The slower capture can change overlap. DMA alone means no concurrent
local kernel. It can overlap peer work and CPU activity. These times
cannot be subtracted from the uninstrumented run.

**Traffic limit.** The two uninstrumented runs sent 810.71 and
810.74 MiB per transition to GPU 1. At 120 aggregate tok/s this card
alone would require 95.0 GiB/s. Even pooling both cards perfectly
would require 167.2 GiB/s against 107.1 GiB/s measured concurrently.
At that optimistic ceiling the budget is 914 MiB across both cards,
requiring at least 36% fewer bytes than the observed 1,427 MiB before
allowing for host contention. Overlap alone cannot meet this target.
Prioritize a traffic-reduction experiment on heterogeneous prompts
before changing the quartet scheduling implementation.

### Can lossless packing reduce transfer volume and improve residency?

18 December, core-1. CPU-only screen on the original 885d78bfca61
checkpoint. Use the paired stage traces because these include the
initial resident keys and every visit. No changes to runtime storage,
kernels or precision. Reproduce from the checkout with RAW set to
the campaign root:

```sh
PYTHONPATH=test python3 -B tools/analyze_small_packing.py \
  /data/models/safetensors/inkling-2-small-885d78bfca61 \
  "$RAW/dec17WideMeanTrace" "$RAW/dec17BoundTrace"
```

Raw dec18PackFinal/{final,repeat}.jsonl matched byte for byte.
dec18Packing/results.json retains per-block measurements. Sample
one aligned 64 KiB block relative to each selected bank component,
random seed 885. For all 48 layers and four streams (w13, w2 and
their scales), use the four experts with most misses in B=8 cohort
one and four independently sampled IDs per stream. All 1,536 blocks
round-tripped exactly with zlib 1.3 level 1. Use raw size if smaller.
Weight stream ratios by full component size.

| Fraction of original bytes | NVFP4 missed | NVFP4 uniform | MXFP8 missed | MXFP8 uniform |
|---|---:|---:|---:|---:|
| zlib | 94.75% | 94.75% | 81.74% | 81.73% |
| Empirical byte entropy / 8 | 92.96% | 92.96% | 79.37% | 79.35% |

Model the missed-bank ratios by format. Wire-only scales reconciled
device misses. Cache plus wire replays the same visits under the
original score and 32-slot victim search with smaller banks from
handoff onward. Preserve initial keys, leave recovered room empty,
grant final capacity immediately and ignore fragmentation, metadata,
codec cost and scratch. Entropy estimates independent byte coding
with a free per-block distribution. They cannot bound more elaborate
codecs. No compressed inference or latency measurement.

| MiB per aggregate transition | B=4 wire | B=4 cache + wire | B=8 wire | B=8 cache + wire |
|---|---:|---:|---:|---:|
| Original | 922.53 | 922.46 | 1,255.57 | 1,255.50 |
| zlib size model | 842.53 | 681.40 | 1,146.18 | 959.22 |
| Byte entropy model | 824.60 | 633.58 | 1,121.75 | 898.43 |

**Decision.** Skip a runtime codec. B=8 zlib sizes would still
require 112.4 GiB/s at 120 tok/s with both optimizations. Even the
entropy model needs 1,040.60 MiB per transition in the first warm
cohort (about 122 GiB/s). GPU 1 alone needs 63.1 GiB/s in that cohort.
The mean hides this difference between workloads. The B=4 modeled
reduction merits reconsideration only with a credible cheap decoder
and an unpacked working set that fits alongside compressed storage.

### Can prompt rank buy a cheaper first decode?

CPU replay on core-1, dec18PlacementLocal/{Bound,WideMean}.jsonl.
Reconcile route and tier counters as for the stage-local eviction
experiment. From the checkout with RAW set to the campaign root:

```sh
for tag in Bound WideMean; do
  d="$RAW/dec17${tag}Trace"
  PYTHONPATH=test python3 -B tools/replay_small_stages.py --placement \
    "$d/protected/pair8192/interleaved.json" "$d" > "$tag.jsonl"
done
```

Exclude warmup. Keep recorded start bytes as the placement budget,
grant the recorded end payload during decode and use identical score
seeds, victim search and demand in each arm. Rank whole banks by
prompt picks, prefer a local hit on ties and skip banks too large
for the remaining bytes. Peer restricts choices to either card's
resident set. Prompt permits all prompt picks. Replace retains every
bank belonging to the local 24 layers in its original relative order,
then uses only space recovered from the other stage. Future fills in
first-use order with unavailable future knowledge. It is a diagnostic,
not an optimal eviction policy.

Decode columns show cumulative expert MiB per committed transition
at N, 8N and 127N transitions for N requests. These are aggregate
prefixes in recorded pair order, without assuming equal lane progress.
Placement columns show additional GiB per cohort. Count a bank once
from the peer if present there or from host otherwise. Charged adds
both to full decode before dividing by 127N. This compares payload
volume only, ignoring extra hops, timing, slot fragmentation, possible
overlap and changes to the following prompt's residency.

| N | Placement | Peer GiB | Host GiB | N | 8N | 127N | Charged |
|---|---|---:|---:|---:|---:|---:|---:|
| 4 | Recorded | 0 | 0 | 3,083 | 1,684 | 922.46 | 922.46 |
| 4 | Peer | 6.86 | 0 | 2,906 | 1,614 | 906.36 | 920.20 |
| 4 | Prompt | 3.08 | 54.33 | 1,003 | 871 | 846.03 | 961.74 |
| 4 | Replace | 0.36 | 15.90 | 2,138 | 1,333 | 883.96 | 916.75 |
| 4 | Future | 3.24 | 60.47 | 0 | 0 | 794.26 | 922.69 |
| 8 | Recorded | 0 | 0 | 3,583 | 1,765 | 1,255.50 | 1,255.50 |
| 8 | Peer | 6.94 | 0 | 3,435 | 1,717 | 1,241.31 | 1,248.30 |
| 8 | Prompt | 2.42 | 51.47 | 1,684 | 1,282 | 1,213.33 | 1,267.64 |
| 8 | Replace | 0.23 | 13.68 | 2,834 | 1,578 | 1,232.22 | 1,246.23 |
| 8 | Future | 2.52 | 60.45 | 0 | 898 | 1,190.61 | 1,254.08 |

**Decision.** Avoid a synchronous preload. Replace saved bytes on
all six four-lane and both eight-lane cohorts after charging placement,
but only 0.62% and 0.74% on average. At 8N even this selective preload
still costs more than demand loading. Prompt cut B=8 first-prefix
traffic by 53% before the placement bill. That result would matter
if the final prefill could leave the right banks in place for free.
A separate reload would move the wait into the first token interval.

### Can the existing prefill stripes retain experts on their decode owner?

18 December, core-1. Compare binary scan retention against eight demand
bands with format tie-breaking. Keep the 24/24 decode split and the
prompt's even/odd expert stripes. When both uploaders join, rank the
completed stripe using the cumulative picks through the current lane
divided by 256 (eight lanes times 32 picks), capped at seven. Give
the other GPU's decode layers band zero. Preserve the active and
prefetched layers and fall back to existing eviction order. No extra
placement pass. The hypothesis is that local prompt hits will reduce
the burst of expert uploads as all four pairs begin decoding.

Raw dec18Local{Before,Trial,After}/run.sh, protected/pair8192,
paired.json and dec18StageSrc/{report.py,measured.txt}. Reproduce
from the campaign root using the same launch scripts. Trial applies
[stage-retain.patch](stage-retain.patch) to the scratch-only B=8
driver dec17WideMean/test/inkling2_small_text.py (8c16e96760b1 →
4f1b9b657eee, SHA-256 prefixes). Use only with this fixed shape.
Same native.so 2734604ae4bf, layerhost.so 00ea580dc5fa, stage.so
f8145faad052 and prefill profile native-nvfp4x4-f32-v1 throughout.

```sh
cd dec18StageSrc
PYTHONPATH=../dec18QuadSrc/test:../dec18LocalBefore/test \
  python3 -B report.py Before Trial After
```

All 72 independent generations matched the dec17WideOracle serial
token IDs, both logit digests and prompt picks. Exclude one warmup
cohort per process. Two measured cohorts per arm, 8,192 inputs and
128 outputs per lane, 2,032 timed decode transitions. No swap or
process storage reads observed during the measured runs. No lane
led by more than one token. Both GPUs returned idle with metrics
running and inference inactive. The 90 host refill tests passed.

| Metric | Before | Trial | After |
|---|---:|---:|---:|
| Prefill tok/s | 2,139 | 2,146 | 2,132 |
| Mean TTFT s | 30.328 | 30.226 | 30.415 |
| Aggregate decode tok/s | 28.685 | 29.161 | 28.588 |
| Output tok/s including prefill | 15.499 | 15.660 | 15.451 |
| ITL p50/p95/p99 ms | 235/458/566 | 234/453/514 | 236/460/571 |
| Prompt expert GiB | 589.67 | 600.57 | 589.65 |
| Decode expert MiB/transition | 1,255.53 | 1,239.14 | 1,255.53 |
| Decode board J/transition | 11.07 | 11.16 | 11.31 |
| Sampled peak MiB GPU 0/1 | 90,876/93,424 | 90,702/93,418 | 90,702/93,424 |

**Distribution.** Time from decode start until every lane emitted
token two fell from 1.173 to 0.863 s and 0.976 to 0.730 s against
the controls' midpoint. Across both cohorts, 0.77 s of the 1.28 s
decode gain arrived by the time all lanes had emitted token nine.
Prompt transfers rose by 10.91 GiB while decode saved 32.51 GiB.
The net saving was just 0.70% of all expert payload.

**Decision.** Preserve as a qualification experiment. Pooled decode
rose 1.83%, pooled p99 fell 9.59% and total output rate rose 1.20%.
The first measured cohort took 69.69 s versus 67.83 and 68.13 s.
Its prefill took 31.75 s versus 29.24 and 29.35 s. The second cohort
finished in 61.08 s versus 64.31 and 64.42 s. One candidate process
cannot distinguish placement from prefill timing variation. No
promotion or claim of improved time to first token. The remaining
steady-state reloads still dominate the traffic.

### Can exact power-of-two expansion shorten the scalar expert step?

18 December, core-1. Recheck dec17BlendTrace/{Long,Code} with
dec18Scale/cost.py. Identify the two indirect single-row linear
instantiations by demangled name. Require 640 NVFP4 and 128 MXFP8
grid-Y picks per transition for 511 steps each (up and down).
The MXFP8 kernel union across both GPUs took 1.169 / 1.202 ms per
transition and NVFP4 took 3.903 / 4.126 ms. Each union can overlap
other work. Even eliminating the entire MXFP8 product leaves most of
the gap to 40 tok/s.

**Experiment.** Use dec18Scale/run.sh in a new sibling of dec18JointWide.
Change only indirect MXFP8 expansion. Split the signed scale exponent
into two parts with an arithmetic shift by one and the remainder.
Construct two normal FP32 powers of two from their biased exponents.
Multiply the decoded E4M3 value first by the smaller exponent's factor,
then by the other. The first product of a nonzero finite code stays
normal and exact. Keep the final FP32 rounding, signed zero, channel
order, fused multiply-add sequence and warp sum. Both GPUs matched
ldexpf bitwise for all 254 finite codes times 256 scale bytes including
the extremes. No lookup tables, persistent memory or API changes.

Build SHA-256 prefixes 2734604ae4bf and 2f74ad604135, CUDA 13.5
sm_120a with --fmad=false. Run the existing --time-parallel fixture
on CPU 16 in control / trial / trial / control order. Exclude 20 warm
calls then take 200 per cell. Average the reported cell medians and
p95s across owners and two sharing cases, in µs. The scalar inputs
reuse the first row of each sharing fixture.

| Resident MXFP8 | Control | Trial | Trial | Control |
|---|---:|---:|---:|---:|
| One row median | 198.12 | 185.51 | 183.90 | 190.86 |
| One row p95 | 201.85 | 195.13 | 195.48 | 201.78 |
| Two rows median | 282.83 | 272.91 | 270.76 | 277.97 |
| Two rows p95 | 292.25 | 280.79 | 282.07 | 285.34 |

**Isolate device work.** Run dec18ScalePanel/run.sh using
dec17FixedShape3 and dec18Scale/test/scale.cuh. Compare the original
linear against the above MXFP8 expansion. Separately test packed
FP32 pair multiplies with __fmul2_rn for NVFP4 scale then outer.
Both preserve row order and keep the original two-warps-per-block
grid. Rotate control / trial / trial / control, reversing index order
each round. Three warm rounds and 12 measured rounds with 32 launches
per sample. Each final buffer matched control bytes. Run read.py in
the output directory. Sum the up and down CUDA event medians per arm
across the two matching slots, µs for four picks.

| GPU | MXFP8 control | MXFP8 trial | NVFP4 control | NVFP4 trial |
|---|---:|---:|---:|---:|
| 0 | 144.91 | 142.60 | 84.27 | 93.57 |
| 1 | 145.41 | 142.49 | 85.40 | 94.80 |

**Decision.** Reject packed NVFP4. It was slower at 2, 4, 6 and 8
picks on both devices. Defer MXFP8. Even the best sampled reduction
of 7.94% at one pick applied to the entire MXFP8 union would save
only about 0.095 ms per transition at fixed overlap. Four picks
improved 1.59–2.00%. No throughput, energy or full-model claims.
Both GPUs returned idle with metrics active and inference inactive.

### Can recent routes choose better quartets at each decode step?

Replay dec17WideMeanTrace on core-1. From the checkout run:

```sh
PYTHONPATH=test python3 -B tools/small_cohort_order.py \
  "$RAW/dec17WideMeanTrace" --quartets
```

Raw dec18Affinity/result.jsonl. Reconcile all stage counters and
shared picks for the two warm cohorts. Reconstruct the individual
histories from the two devices' distinct pair orders. At a token
barrier, partition all eight into two four-row dispatches. Always
put lane zero first, retain FIFO inside each group and advance
everyone exactly once. Maximum lead is one token. This assumes free
reassignment, sorting and barriers. No new request admission.

Score each of 35 partitions by the logical bytes consumed by expert
tiles. Charge two reads for three occurrences (pair and single), one
for one, two or four occurrences. The recent rule starts from prompt
token overlap, then minimizes the rolling sum of tile bytes across
completed steps only, keeping the previous grouping on ties. The two
offline minima see all routes for either a fixed or a per-step choice.
They optimize tile traffic. The upload column independently replays
the same initial cache, final payload and mean prompt scores as the
original stage experiment. Units are MiB per transition across 2,032
committed transitions. No measured latency or DRAM counters.

| Rule | Partition changes by cohort | Logical tile bytes in MiB | Estimated upload MiB |
|---|---:|---:|---:|
| FIFO | 0 / 0 | 6,866.92 | 1,250.77 |
| Prompt | 0 / 0 | 6,778.36 | 1,249.82 |
| Last step | 84 / 92 | 6,748.37 | 1,249.65 |
| Last eight | 9 / 33 | 6,752.61 | 1,249.87 |
| Last 32 | 9 / 19 | 6,768.52 | 1,250.47 |
| Offline fixed | 0 / 0 | 6,764.15 | 1,250.97 |
| Offline per step | 84 / 92 | 6,684.64 | 1,249.52 |

**Decision.** Skip dynamic partner selection. Even the per-step
minimum saves only 2.65% of tile bytes. All three causal history
windows save under 0.1% of uploads. The numerical qualification
required for moving live histories between workers would outweigh
the opportunity observed here. Next compare the cost of admitting
all eight at once against serving the identical queue in two waves.

### Should eight simultaneous requests run in two FIFO waves?

18 December, core-1. Compare archived dec18LocalBefore and
dec18LocalAfter B=8 controls to a fresh B=4 dec18FourMean process.
The two controls ran first. No interleaved timing claim. Shared CUDA
2734604ae4bf, host 00ea580dc5fa, stage f8145faad052. dec18FourMean/run.sh
adapts dec17BoundFour to divide demand by lane count as in B=8.
Driver 36df2a7dfe79, same cache limits, private histories, lockstep
prompt layers, two-row dispatch, no prefix reuse or speculation.

Match prompts 8–23 in original order against dec17FourExtend. Exclude
the first eight requests on both paths and the last four unique to
the narrower panel. All 28 generations in the new run matched serial
prediction IDs, both logit digests and picks. Recheck both B=8 controls
against the same reference for their shared 24 prompts. No swap or
warm process storage reads observed. Both GPUs returned idle, metrics
active and inference inactive. From the campaign root:

```sh
cd dec18Affinity
PYTHONPATH=../dec18QuadSrc/test:../dec18LocalBefore/test \
  python3 -B burst.py dec18LocalBefore dec18FourMean dec18LocalAfter
python3 prefix.py
```

Two bursts of eight arrivals. For B=4 add the entire first wave wall
time to second-wave TTFT and completion. No gap between waves. ITL
uses only intervals between successive emissions within each lane.
Prefill here includes wall time before the timed decode. All rates
are aggregate, with 2,032 decode transitions and 2,048 outputs.

| Metric | B=8 first | B=8 second | Two B=4 waves |
|---|---:|---:|---:|
| Prefill tok/s | 2,138 | 2,132 | 1,768 |
| Decode tok/s | 28.685 | 28.588 | 36.912 |
| Output tok/s with prefill | 15.499 | 15.451 | 15.856 |
| Prompt expert GiB | 589.67 | 589.65 | 1,108.55 |
| Decode expert MiB/transition | 1,255.53 | 1,255.53 | 910.59 |
| ITL p50/p95/p99 ms | 235/458/566 | 236/460/571 | 104/146/252 |
| Arrival to first token mean/max s | 30.33/32.05 | 30.42/32.12 | 34.17/52.77 |
| Arrival to final token mean/max s | 66.03/67.83 | 66.24/68.13 | 48.07/66.76 |
| Decode s / total s | 70.84/132.14 | 71.08/132.55 | 55.05/129.17 |
| Both boards prefill + decode kJ | 48.40 | 49.41 | 47.87 |
| Peak sampled MiB GPU 0/1 | 90,876/93,424 | 90,702/93,424 | 90,870/91,270 |

**Output length sensitivity.** Sum the last lane's emission time at
each output ordinal across waves. This reuses the recorded 128-token
runs. It assumes zero cleanup and unchanged cache state in later waves,
so it does not measure a new run at a shorter length. At 64 outputs,
B=8 took 97.18 and 97.47 s versus B=4 at 103.28 s. At 96 outputs
B=8 still led by 1.42–1.76 s. The first and sustained crossover was
output 107 against both controls. Never hard-code this length.

**Decision.** Smaller simultaneous working sets improved aggregate
decode by 28.9% and reduced mean completion time by 27.3% on these
bursts. Additional prompt work consumed 12.73 of 15.91 s saved during
decode, leaving a 2.46% output rate gain. The second wave waited
up to 52.77 s for its first token. Preserve the existing serving policy.
A useful experiment would retain the single wide prefill while splitting
decode service, measuring the extra wait between tokens one and two.

### Wide prefill followed by narrower decode

18 December, core-1. Retain all eight independent histories and
prefill them together. Use two pairs at a time for decode. Advance
lanes 0–3 by Q transitions each, wait for both pairs to publish, then
advance lanes 4–7 by the same amount. Repeat for the remaining rows.
Keep both devices' slots and scores across switches. All eight first
tokens are emitted during prefill. Measure the first gap separately.

Raw dec18Wave127 and dec18Wave8/run.sh. In a disposable copy of
dec17WideMean apply [decode-waves.patch](decode-waves.patch) with
git apply to test/inkling2_small_text.py (8c16e96760b1 → 503d5cdb55c2).
Run the same guarded extended campaign with IFN_WAVE_STEPS=127
then 8. The latter ends with seven transitions per lane. Controls
are the earlier dec18LocalBefore and dec18LocalAfter. Same inputs,
host 00ea580dc5fa, CUDA 2734604ae4bf, stage f8145faad052 and mean
prompt scoring. Serial oracle dec17WideOracle. All 48 new generations
matched output tokens, both logit hashes and prompt picks. Check
wave boundaries against device ownership and emission timestamps
including warmup with the updated validation helper:

```sh
for q in 127 8; do
  python3 -B test/inkling2_small_tc_pair.py "$RAW/dec17WideOracle/combined.json" \
    "$RAW/dec18Wave$q/protected/pair8192/interleaved.json" --pipeline-width 8 --mean-demand
done
cd "$RAW/dec18WaveSrc"
PYTHONPATH=test python3 -B report.py LocalBefore LocalAfter Wave127 Wave8
```

Raw measured.txt. Exclude one warmup, pool two bursts of eight
8,192-token requests with 128 outputs each. Time 2,032 committed
transitions per process. Report first gaps by lane group including
any remaining prefill. Later gaps exclude just that first interval
per request. No measured warm storage reads or swap. Both GPUs
returned idle, inference inactive and metrics active.

| Metric | Fair first | Fair second | Q=127 | Q=8 |
|---|---:|---:|---:|---:|
| Prefill tok/s | 2,139 | 2,132 | 2,233 | 2,237 |
| Aggregate decode tok/s | 28.685 | 28.588 | 32.437 | 28.865 |
| Output tok/s with prefill | 15.499 | 15.451 | 16.878 | 15.878 |
| MiB/transition | 1,255.53 | 1,255.53 | 1,115.75 | 1,254.59 |
| Board J/transition | 11.07 | 11.31 | 10.45 | 11.23 |
| Mean first / second token s | 30.33 / 31.46 | 30.42 / 31.54 | 29.03 / 37.04 | 28.97 / 30.53 |
| First gap lanes 0–3 / 4–7 s | 1.22 / 1.04 | 1.21 / 1.04 | 0.95 / 15.09 | 0.93 / 2.18 |
| ITL p50/p95/p99 ms | 235/458/566 | 236/460/571 | 119/172/262 | 133/1,331/1,552 |
| Maximum ITL ms | 1,400 | 1,399 | 17,575 | 2,449 |
| Later gaps over 1 s / 2,016 | 0 | 0 | 0 | 228 |
| Maximum lead in tokens | 1 | 1 | 127 | 8 |
| Mean finish s | 66.03 | 66.24 | 52.34 | 63.99 |
| Peak GPU 0/1 MiB | 90,876/93,424 | 90,702/93,424 | 90,876/91,266 | 90,876/91,264 |

**Decision.** Preserve fair dispatch for streaming. Full waves cut
expert traffic by 11.1% and improved decode 13.3% over the control
midpoint. Both individual bursts beat both controls. P99 misses the
first-gap stall affecting half the requests because just eight out
of 2,032 gaps are affected. Q=8 recovered little throughput and
caused repeated stalls. Full waves remain an offline candidate for
non-streamed work with an explicit completion-order policy. One
process per candidate. Prefill code was unchanged, so do not credit
its speed variation to scheduling. No serving changes.

### Can similar prompts and a score reset improve offline waves?

**18 December, core-1.** Keep the single wide prefill and run two
waves to completion, Q=127. Compare FIFO and prompt affinity, each
with and without a popularity reset. No change to Mini, arithmetic,
cache size or service policy. The affinity pass runs before timing
and changes the order of both prefill and decode. Its effect includes
any change to initial residency. Use only prompt tokens, keep request
zero in the first wave and preserve FIFO within each group. Orders
for the two measured windows were 0256/1347 and 0127/3456. A reset
clears frequency scores once both first-wave workers have joined,
keeps every resident slot and rebuilds ties in LRU order. Its cost
is inside decode time.

Replay dec18Affinity/narrow.py against dec17WideMeanTrace first.
Use the original per-GPU prompt scores and slots. Replay paired
visits in the new order, resetting after 127 × 48 visits per GPU
when selected. The replay cannot model prefill reordering or the
exact worker interleaving. Mean predicted MiB per transition were
1,115.35 FIFO, 1,037.78 grouped, 962.71 grouped with reset and
1,067.48 FIFO with reset.

**Reproduction.** Same guarded Q=127 recipe as above. Apply
[decode-affinity.patch](decode-affinity.patch) after decode-waves.patch
to the archived driver. Copy tools/small_cohort_order.py to its
test directory. The resulting SHA-256 starts 0bd0c422681e.
Use IFN_RESET_WAVE=0 or 1. For reset alone skip the reordering
loop (dec18WaveOnly uses an empty range). Original controls omit
the second patch. Each run.sh in the five directories retains
the exact launch and verification commands. The first FIFO run
predates Q=8. The next four processes ran consecutively.

```sh
cd "$RAW/dec18WaveCheck"
bash compare.sh Wave127 WaveGroup WaveReset WaveOnly WaveReturn
# Example using the repository checker for the combined arm
python3 -B tools/small_cohort_order.py \
    ../dec18WaveReset/protected/pair8192/interleaved.json \
    --serial ../dec17WideOracle/combined.json --waves --grouped --reset
```

Exclude the unchanged eight-request warmup. Pool two independent
bursts of eight, 8,192 inputs and 128 outputs per lane. Preserve
original request identity for completion and wait comparisons.
Rates count 2,032 committed decode transitions or 2,048 outputs
including prefill. ITL includes the first gap. The worker admits
eight histories and advances four at once in pairs.

| Metric | FIFO | Group | Group + reset | Reset | FIFO return |
|---|---:|---:|---:|---:|---:|
| Decode tok/s | 32.437 | 33.077 | 35.272 | 33.385 | 32.143 |
| Burst 1 / 2 | 29.83/35.55 | 31.46/34.87 | 34.23/36.38 | 31.11/36.02 | 29.64/35.10 |
| Upload MiB/transition | 1,115.75 | 1,046.90 | 972.62 | 1,068.42 | 1,115.78 |
| Board J/transition | 10.45 | 10.22 | 9.96 | 10.31 | 10.55 |
| Prefill tok/s | 2,233 | 2,239 | 2,236 | 2,133 | 2,233 |
| Output tok/s with prefill | 16.878 | 17.071 | 17.621 | 16.741 | 16.797 |
| Mean finish s | 52.34 | 51.91 | 50.95 | 53.28 | 52.58 |
| Mean second wave first gap s | 15.09 | 15.03 | 14.94 | 15.09 | 15.28 |
| P99 / max ITL ms | 262/17,575 | 369/18,341 | 257/18,254 | 254/17,558 | 259/17,726 |

Raw dec18WaveCheck/measured.txt. All 120 generations including
warmups matched isolated tokens, both logit digests and prompt
routing counts. Verified wave barriers and reset tags. No measured
storage reads or swap. Peak sampled GPU 0/1 usage across arms
90,876/91,268 MiB. Both cards returned idle, metrics active and
inference still inactive. Reapplying both patches reproduced the
combined driver byte for byte.

**Decision.** Grouping plus reset beat both FIFO runs on both
bursts. Versus the control midpoint, expert traffic fell 12.8%,
decode rose 9.2% and output rate including prefill rose 4.7%.
At 972.62 MiB/transition even ideal transfers at 107.1 GiB/s cap
aggregate decode at 112.8 tok/s before compute. GPU 1 alone still
took 556.48 MiB/transition. Reset alone lost end-to-end due to
prefill variability. Avoid attributing prefill changes to a reset
inside decode.

Relative to the first FIFO run, 11/16 requests finished earlier
with both changes. One finished 15.61 s later. The second wave
still waited almost 15 s after token one on average. Keep this
for offline investigation only. A single process per candidate on
two development bursts does not establish a general improvement.
Do not implement reordering in serving on these results.

### Would free access to the other GPU's expert cache help?

**18 December, core-1, offline replay.** Keep all independent requests
active, preserving pair identities and the recorded stage order. Pool
the two final payload budgets and grant that space immediately. At
handoff retain the union of resident experts, paying for duplicates
only once. Model peer reads, movement, allocation and synchronization
as free. The local comparison uses the same fixed final budgets.
No change to the running decoder.

```sh
for tag in Bound WideMean; do
  d="$RAW/dec17${tag}Trace"
  test -f "$d/passed" || exit 1
  python3 -B tools/replay_small_stages.py --pool \
    "$d/protected/pair8192/interleaved.json" "$d" > "$tag.jsonl" || exit 1
done
```

Raw dec18SharedEmpty/{run.sh,report.py,measured.txt} and
dec18SharedClock/run.sh. Replay script SHA-256 prefix 9280c8d8fdd6.
Check hits, misses, bytes, paired routes and ownership before
interpreting the model. Serialize each 24-layer dispatch by its
recorded start or end time, excluding the head. Both orders gave
identical totals on each cohort. Neither reconstructs individual
kernel times. Compare after warmup over 3,048 and 2,032 committed
transitions respectively. Figures are expert MiB per transition.

| Scenario | B=4 | B=8 |
|---|---:|---:|
| Measured stage-local traffic | 922.53 | 1,255.57 |
| Local replay, ordinary aging | 922.46 | 1,255.50 |
| Shared, ordinary aging | 880.39 | 1,220.90 |
| Shared, matched aging | 900.67 | 1,234.58 |
| Local, empty handoff | 1,060.29 | 1,301.31 |
| Shared, empty handoff, matched aging | 1,056.09 | 1,294.43 |
| Local future-aware byte floor, recorded start | 523.63 | 669.88 |
| Shared future-aware byte floor, union start | 507.93 | 659.39 |

A single queue sees twice as many touches. Compare the original
65,536-touch local results to the shared replay with 131,072 touches
between halvings. Only take the shared columns from the longer-clock
scratch run. Keep the driver's prompt seed scale (sum at four,
mean at eight), 32-slot victim search and full pair protection.
At matched aging the modeled reduction drops to 2.36% and 1.67%.
Charging all first accesses by starting both alternatives empty
leaves just 0.40% and 0.53%. Duplicate initial bytes per transition
were 14.77/4.31 MiB and peer-only banks 18.06/9.72 MiB. The
future-aware floors allow fractional eviction and are conditional on
the chosen ordering. They cannot establish a speedup.

**Decision.** Keep stage-local ownership. Shared placement alone
has little leverage here even with free cross-device access. The
matched-clock replay also changes tie order and victim selection.
Actual hardware would need additional synchronization and a way
to access or execute remote experts. No GPU benchmark or service
change for this experiment.

**Control for score age.** Keep both caches separate and halve the
scores after 8,192 / 16,384 / 32,768 / 65,536 / 131,072 touches.
Raw dec18SharedEmpty/clock.py and clock-fixed.txt. First launch
selected the archived replay module and failed to import pair_inputs.
Run with tools first on PYTHONPATH. Verify the 65,536 arm against
both devices' original byte totals for every cohort. Means from
rounded MiB per transition in the five arms were 1,047.43 / 934.98 /
900.57 / 922.46 / 930.94 at four and 1,405.80 / 1,285.34 / 1,241.99 /
1,255.51 / 1,295.93 at eight. The shorter 32,768 interval alone
explains much of the apparent shared-queue gain. It regressed one
of six four-lane cohorts. Leave the actual policy unchanged.

### Can another group compute during the exposed uploads?

**18 December, core-1.** Repeat the two [destination-overlap
reductions](#how-much-quartet-dma-overlaps-computation-on-its-destination)
using tools/analyze_small_pair_idle.py. Raw dec18Other/run.sh,
report.py and measured.txt. Use current tools and test modules
together. Initial attempts with an incomplete copy and older helper
modules failed at import. Both complete reductions reproduced every
earlier field and reconciled exposed nanoseconds to the independent
union calculation.

Both captures used two independent groups. On each GPU split
kernel-free expert DMA at the other group's prerequisite boundaries.
Give GPU 1 credit starting at the end of the last GPU 0 expert call
until the first GPU 1 call. On GPU 0 count potential head work from
the last GPU 1 expert return through pair-step exit. Credit a new
body from step exit until the next GPU 0 expert call, including an
optimistic first admission. Ignore residual work, lock acquisition,
handoff cost and the time actually required to execute the head.
This screens eligibility on the recorded timeline. It does not
simulate moving work or creating additional groups.

| Requests / GPU | Exposed ms/token | Next body eligible | Head eligible | Neither |
|---|---:|---:|---:|---:|
| 4 / 0 | 11.429 | 0.149 | 0.973 | 90.18% |
| 4 / 1 | 13.806 | 1.567 | 0 | 88.65% |
| 8 / 0 | 15.004 | 0.155 | 0.670 | 94.50% |
| 8 / 1 | 18.659 | 2.080 | 0 | 88.85% |

**Uninstrumented cross-check.** Use queued_work in the same tool on
the warm runs of dec18RollingA (pairs), dec18QuadTrial (quartets)
and dec18LocalBefore/After (four pairs). Raw dec18Other/queued.py
and queued.txt. These are service intervals, not DMA times. Count
time another group could request the same stage, from emission or
decode start until the first stage acquisition, from handoff completion
until the second acquisition and from second release until head
acquisition. Prioritize a waiting body over a waiting head and count
simultaneous waiters once. Exclude GPU 0 holding its lock after the
copy completes and exclude head service from body time.

| Lanes × groups | GPU 0 body eligible | GPU 0 head only | GPU 1 body eligible |
|---|---:|---:|---:|
| 2 × 2 | 1.04% | 7.86% | 11.85% |
| 4 × 2 | 0.83% | 5.82% | 10.93% |
| 2 × 4 first | 66.46% | 33.54% | 14.57% |
| 2 × 4 return | 66.61% | 33.39% | 14.65% |

Two groups offer little same-device work to hide DMA. Four pairs
often have ready work on GPU 0 but leave GPU 1 waiting on the
forward path. In the first four-pair run GPU 0 retained its lock for
9.46 s after completing handoff copies across 70.84 s of decode.
Test releasing it immediately to let another pair advance.

### Release GPU 0 after both handoff copies

**18 December, 05:30–05:54 CET, core-1.** At B=8, four independent
pairs can queue work for GPU 1. In the baseline GPU 0 retains the
forward lock until GPU 1 accepts the pair. Instead release it after
the second synchronous copy returns. The pair owns its two destination
frames in its private four-frame scratch. All copies using the common
handoff buffer still occur under the GPU 0 lock. The D2H copy in
ifn_small_cuda_handoff_copy completes before crossing returns, and
GPU 1's FIFO lock still guards the second half of the forward pass.
Keep the head reacquisition and all numerical operations unchanged.

**Reproduction.** Raw dec18Free{A,B,C,D,E,F}/run.sh, config.sh,
verify.sh, protected/pair8192/interleaved.json and GPU telemetry.
Use the archived dec17WideMean driver 8c16e96760b1 and the same
dec18JointWide/native.so and dec17RowLive/layerhost.so as the
four-pair controls. Apply [early-pairs.patch](early-pairs.patch) to
B/D/F only (driver 82fba4a2d3f2). Use the existing guarded extended
campaign in a fresh sibling per arm. No prefix reuse or draft work.
Raw aggregation in dec18Other/measured-free.txt:

```sh
cd "$RAW/dec18Other"
PYTHONPATH=test:tools python3 -B trials.py Free{A,B,C,D,E,F}
```

Per process discard one eight-request warmup and time the same two
fresh bursts of eight with 8,192 inputs and 128 outputs per lane.
Pool 2,032 transitions for decode and count all 2,048 outputs for
end-to-end rates. A/B/C and D/E/F reverse the order. Repetitions
share prompt content. Each row represents a separate process.

| Arm | Release | Decode tok/s | Output tok/s incl. prefill | Prefill tok/s | ITL p50/p95/p99 ms | MiB/transition | Board J/transition |
|---|---|---:|---:|---:|---:|---:|---:|
| A | Coupled | 28.682 | 15.495 | 2,138 | 236/459/569 | 1,255.55 | 11.00 |
| B | Early | 30.940 | 15.960 | 2,093 | 252/319/469 | 1,255.61 | 10.79 |
| C | Coupled | 28.797 | 15.499 | 2,129 | 234/457/563 | 1,255.48 | 11.25 |
| D | Early | 31.115 | 16.153 | 2,132 | 251/317/484 | 1,255.51 | 10.79 |
| E | Coupled | 28.672 | 15.477 | 2,133 | 235/461/573 | 1,255.58 | 11.26 |
| F | Early | 31.025 | 16.123 | 2,130 | 251/318/469 | 1,255.53 | 10.80 |

**Mechanism.** Across both warm bursts, retained GPU 0 time dropped
from 9.29–9.51 s to 0.0008 s. GPU 1 had another pair past the
handoff during 99.02–99.21% of its body service versus 14.34–14.63%.
GPU 0 body eligibility while another body ran fell from 66.61–66.62%
to 3.29–3.84%. The bottleneck moves to the second stage. The median
of process decode rates rose 8.2%, output including prefill 4.1%.
Median process p95 fell from 459 to 318 ms and p99 from 569 to
469 ms. Median token spacing rose from 235 to 251 ms. This schedule
improves the slow gaps at a cost to typical spacing.

All 144 generations matched independent predictions, both logit
digests and prompt picks. All measured bursts kept maximum progress
skew to one token. No warm process storage reads or boundary swaps.
Peak GPU 0/1 sampled usage reached 90,876/93,424 MiB on both
configurations. Both GPUs returned idle, metrics active, inference
remained inactive. Local regression and audit checks passed.

**Decision.** Keep as an isolated B=8 candidate. No kernel, Mini,
service or default changes. Results apply to two development bursts,
with no cancellation, uneven completion or endurance evidence. Test
whether a second pair can advance independent GPU 1 work during
refill before changing the ownership protocol. At unchanged second
stage service, F already delivers 31.025 of 2,032 / 65.16 = 31.19
aggregate tok/s. Another lock-only improvement has little headroom.

### How much independent compute can cover the second stage's uploads?

**18 December, 05:55 CET.** Profile the early release schedule with
four pairs on core-1. Raw dec18FreeNs/run.sh uses the dec18FreeF
driver byte for byte, selecting transitions for profile-extended
as in the quartet capture. Reconcile all 24 generations with isolated
tokens, prefill and decode logit digests and routing counts. Both
GPUs returned idle, metrics active and inference inactive.

```sh
cd "$RAW/dec18FreeStudy"
bash run.sh FourNs:RollingA QuadTrace:QuadTrial FreeNs:FreeF
python3 -B budget.py FourNs QuadTrace FreeNs
PYTHONPATH=test:tools python3 -B ceiling.py
```

Raw FreeNs.json, budget.txt, ceiling.txt. Capture only the first
warm burst, 1,016 transitions. Trace cost was substantial at
71.345 s versus 35.785–35.933 s without tracing. GPU 1 expert
uploads were 812.26 versus 811.86–811.91 MiB/transition. Use
captured durations to describe the timeline, never subtract them
from uninstrumented latencies.

**Trace validation.** The initial gap checker rejected a DMA that
started 56 ns before a callback. Inspect the 90 KiB handoff copies
with entries.py and cross.py. Five crossed callback entries on GPU 1
by 56–1,675 ns. In the four-pair early-release analysis only,
intersect such copies with callback time when a different known
worker submitted them. Keep rejecting crossing kernels, expert
uploads, unknown workers and crossing exits. The final reduction
matched the diagnostic reduction byte for byte. Previous two-group
results also reproduced, excluding the new kernel breakdown.

**Overlap screen.** Count time with expert uploads and no local
kernel. Credit eligible intervals for other groups once even with
multiple waiters. Body work takes precedence over head work. On GPU
1, sum the device kernel union inside the expert callbacks, before
the first callback of each 24-layer dispatch and between consecutive
callbacks within that dispatch. The first interval generously includes
any preceding tail work. These are execution categories, not
independent critical-path savings.

| Per committed token | Four pairs, GPU 0 | Four pairs, GPU 1 |
|---|---:|---:|
| Exposed expert DMA ms | 15.651 | 19.564 |
| Other body potentially eligible ms | 0.388 | 19.395 |
| Other head only ms | 3.110 | 0 |
| Neither ms | 12.153 | 0.169 |

GPU 1 executed 0.114 ms of first-layer kernels, 3.316 ms between
callbacks and 3.942 ms inside callbacks per token. Moving just the
next pair's first layer could cover at most 0.58% of exposed DMA
at fixed durations. Even moving all non-expert kernel work under
copies gives at most 17.53% on this timeline. It would require
crossing several expert dependencies, not just admitting a second
pair. The 99% eligibility observation measures availability of a
waiting pair, not the amount of ready arithmetic.

**Independent uninstrumented limit.** Sum exclusive GPU 0 first
stage through copy completion plus head service. Divide by committed
tokens across the two warm bursts. Hold that service fixed and
remove *all* GPU 1 work and queueing. This gives an optimistic
ceiling for changing only the second stage.

| Early process | Actual tok/s | GPU 0 ms/token | GPU 1 ms/token | GPU 0 ceiling tok/s |
|---|---:|---:|---:|---:|
| B | 30.940 | 30.067 | 32.155 | 33.259 |
| D | 31.115 | 30.037 | 31.974 | 33.293 |
| F | 31.025 | 30.176 | 32.065 | 33.139 |

**Decision for review.** Defer a second GPU 1 executor. Its best
possible gain at fixed GPU 0 service is under 7.6%. The current
device work object owns the pending route, row count, slot states,
resident prefix/suffix, work buffers and stream. Releasing its lock
during a refill would allow the next pair to overwrite live state.

A larger experiment would separate per-pair continuation state from
the per-device cache owner on **both** cards. Keep an exclusive
owner for allocation and eviction. Retain the active slot set until
the corresponding stream event completes. Allow a second pair to
advance through attention and routing while the first waits for DMA,
then resume the first with the original weighted reduction order.
Cap at two in-flight groups per device. Charge private scratch against
the existing payload budget and measure any extra reloads. Before
changing ownership require a schedule replay including both device
dependencies, bounded queues and the head, then independent checks
of completion, cancellation, delayed uploads and slot reuse. This
would be a new execution protocol and needs review before adoption.

### Two bounded continuations per device · schedule replay for review

**18 December, core-1. CPU replay only.** Raw dec18FreeStudy
final.jsonl, fair.py, fair.txt, prices.jsonl. Use the first warm
burst, the only one with a matching Nsight capture. Eight requests,
four fixed pairs, 127 decode transitions per lane. The three
unprofiled processes B/D/F repeat the same eight prompts. Their
28.27–28.39 tok/s are for this burst alone. The 31.03 tok/s result
above includes a second, faster burst.

```bash
d="$RAW/dec18FreeStudy"
trace="$RAW/dec18FreeNs/protected/pair8192.sqlite"
arms=("$RAW"/dec18Free{B,D,F}/protected/pair8192/interleaved.json)
python3 -B tools/replay_small_overlap.py "$trace" "${arms[@]}" > "$d/recheck.jsonl"
python3 -B tools/replay_small_overlap.py "$trace" "${arms[@]}" \
    --routes "$RAW/dec17WideMeanTrace" > "$d/reprice.jsonl"
```

Check exclusive ownership, pair-step order and matching prompt arrays,
token IDs, logit digests and picks. Reconcile transfer sizes and
volumes per card. Take layer durations and kernel-free DMA fractions
from Nsight, normalized separately to each unprofiled pair's measured
stage duration. Center exposed DMA within each layer. Charge measured
head service on GPU 0 and keep measured setup and teardown. Each pair
must finish GPU 0, GPU 1 and the head before its next token. A device
has one compute owner, a serialized copy queue and one or two live
slots. A queued upload retains its slot. Resume the oldest eligible
continuation first. No additional cross-device overlap assumed
beyond independent resources and measured handoff service.

**Calibration.** At one slot each, elapsed time matched all three
measurements within 0.051%. This tests reconstruction of dependencies
given service times. It does not independently validate the two-slot
assumptions. Actual p99 from token two onward was 403–420 ms versus
409 ms median simulated. Simulated quantiles below also exclude the
first gap and use all four pairs once per emission.

| GPU 0 / GPU 1 slots | Switch µs | Added exposed copy cost | Median aggregate tok/s | p99 ms | Maximum lead |
|---|---:|---:|---:|---:|---:|
| 1 / 1 | 0 | 0 | 28.37 | 409 | 1 |
| 2 / 1 | 0 | 0 | 28.35 | 396 | 1 |
| 1 / 2 | 0 | 0 | 30.14 | 391 | 1 |
| 2 / 2 unrestricted | 0 | 0 | 41.63 | 243 | 5 |
| 2 / 2 fair | 0 | 0 | 41.23 | 243 | 1 |
| 2 / 2 fair | 50 | 0 | 40.68 | 248 | 1 |
| 2 / 2 fair | 50 | 10% | 38.62 | 262 | 1 |
| 2 / 2 fair | 50 | 25% | 35.77 | 287 | 1 |
| 2 / 2 fair | 50 | 50% | 31.34 | 337 | 1 |

A fair head waits outside the live slots until all active groups
have emitted the previous token. This prevents a blocked head from
taking the last slot needed by the slowest group. Switching cost is
charged when changing groups with a live continuation. Both costs
are hypothetical. At 50 µs with no extra transfer cost, halving or
multiplying the exposed fraction by 1.5 (capped by each layer's
duration) changed the estimate to 35.45 or 33.94 tok/s. At the higher
fraction and 25% extra copy cost, 27.69 tok/s loses to the control.
The unprofiled split between compute and copy is the key uncertainty.

**Cache pressure.** Reuse the coupled dec17WideMeanTrace route
capture after matching inputs, generated tokens and logits. The first
check rejected its coupled tag. Require coupled for routes and early
release for the actual timing controls. Require the exact sequence of
visits in the one-slot replay. For two slots reorder by simulated
dispatch at 50 µs with fairness enabled. Protect all picks of a
suspended group until it resumes. Subtract hypothetical private
scratch from the recorded final payload per GPU. These prices do not
feed back into the fixed trace's miss positions or service times.

| Extra MiB per device | Local control MiB/token | Two slots GPU 0 | Two slots GPU 1 |
|---|---:|---:|---:|
| 0 | 1,431.03 | 616.71–616.98 | 812.06–812.45 |
| 256 | 1,440.31 | 621.45–621.52 | 816.82–817.68 |
| 1,024 | 1,468.14 | 634.30–634.52 | 831.72–831.94 |

**Review decision.** A bounded two-device prototype merits testing.
No measured two-slot throughput yet. Preserve private pair histories,
separate per-continuation scratch and slot reservations, one FIFO
copy queue per GPU and the existing single-owner fallback. Reject
unrestricted head admission. First measure a two-slot native replay
with real transfers and frozen routes under the current VRAM guards.
Check delayed and failed copies, cancellation while suspended and
retirement before slot reuse. Require real unprofiled end-to-end
comparisons before accepting any new execution ownership model.

### Two private staging slots on real hardware

**18 December, core-1.** Test whether the previous scheduling model
can hide work using the existing uploader. Freeze the first burst of
dec17WideMeanTrace/routes1.json after reconciling stage order,
misses and byte counts with the eight-request run. Sample transitions
0–3, 62–65 and 123–126. Alternate four independent pairs within
each layer, 1,152 visits per GPU per round. Each GPU runs its 24
layers independently. This removes cross-stage dependencies.

Use real checkpoint expert banks from layers 0, 24 and 40, reusing
the corresponding population by device and format. Keep all 384
experts per population resident as controls. On every recorded miss
transfer the complete expert again from the mapped host bank into
private device scratch. Every duplicate pick uses its first pointer.
Use deterministic synthetic input rows and coefficients. Project all
16 picks together with the existing selected kernels and combine in
rank order. This fixture measures the effect of queue depth alone.
It omits attention, sampling, cache eviction and waiting for upstream
layers. The smaller host working set and grouping of all picks into
one projection wave also differ from live decode.

Allocate two 512 MiB scratch ranges per device in both arms plus two
private prompt workspaces and descriptor packets. Use one compute
stream per device. The owner still drains each expert upload before
its projection. At depth two the next visit's uploads can overlap the
previous projection. There are never two concurrent upload owners on
one GPU. Keep seven CPU helpers per device, 12 MiB total pinned
uploader rings, and the same CPU sets. Depth one waits for the
previous projection before staging the next visit.

**Reproduction.** Raw dec18Slots{Smoke,Full,Mem,Repeat} under the
campaign root. Use the original test tree and the unsplit projection
source. Build in an isolated Linux scratch copy alongside the captured
routes, with CUDA 13.5. Run under the campaign reservation with
MODEL, VERIFIED and both approved device UUIDs from native07/env.sh.

```bash
set -euo pipefail
c=/usr/local/cuda-13.5
export LD_LIBRARY_PATH="$PWD:$c/lib64"
"$c/bin/nvcc" -std=c++20 -O3 --Werror all-warnings --fmad=false \
  -gencode arch=compute_120a,code=sm_120a -Itest -Icuda -Isrc \
  -DIFN_SMALL_EXPERT_CHANNELS -Xcompiler=-fPIC -shared \
  test/inkling2_small_slots.cu cuda/kernels_gemv.cu -o slot.so
gcc -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared -pthread \
  -I"$c/include" test/inkling2_small_slots.c -L. -l:slot.so -L"$c/lib64" \
  -Wl,-rpath,"$c/lib64:$PWD" -lcudart -Wl,--no-undefined -o trial.so
for d in "$GPU0" "$GPU1"; do
  INKLEBERRY_TEST_GPU_UUID=$d python3 -B tools/run_cuda_smoke.py "$c/lib64" /bin/true
done
timeout 500 taskset -c 6,7 python3 -B test/inkling2_small_slots.py \
  "$MODEL" "$VERIFIED" ./trial.so ../dec17WideMeanTrace >result.txt
python3 -B tools/analyze_small_slots.py result.txt
```

Exclude a fully resident reference and one warm staging pass.
Measure depth 1/2/2/1 three times. Take the earliest device start
through the latest finish including final retirement. Exclude result
readback and compare every FP32 output bit with the resident control
after each round. Report minimum/median/maximum wall seconds.
Effective GiB/s divides 160.214 GiB of expert uploads by elapsed
time including projections, excluding descriptor traffic.

| Process | Depth one | Depth two | Reduction | Effective GiB/s |
|---|---|---|---:|---:|
| Full | 3.42479/3.42994/3.43603 | 3.20439/3.20721/3.21574 | 6.49% | 46.71 → 49.95 |
| Repeat | 3.43392/3.43446/3.43594 | 3.20705/3.21697/3.22502 | 6.33% | 46.65 → 49.80 |

**Checks.** The warm pass discards the first projection, rejects
resubmission and close while pending, drains the event, then replaces
the result. This simulates a discarded output, without exercising
request cancellation in a live scheduler. Build the C side with
`-DIFN_SLOT_FAULT -Wl,--wrap=cudaMemcpyAsync` for Mem. Run the same
driver with `--smoke` (transition zero, both depths) under
`compute-sanitizer --tool memcheck --error-exitcode 19`. Reject
submission of the second chunk after submitting one real copy,
require a drained upload stream and unpublished new allocation, then
retry into separate scratch and check every output. Both cards
passed, zero memcheck errors. Actual CUDA device faults remain fatal
to this fixture. The fresh Repeat process includes the final
two-device trace guard, C formatting and disabled fault injector.
No inference configuration or service changes.

**Decision.** Overlap hides part of the transfer and projection time.
The replay keeps both cards fed and the next route ready, and fixes
the misses despite changed execution order. It cannot establish
the previous estimate of 41.23 aggregate tok/s. Before changing
execution ownership, compare an isolated two-slot implementation
against early release with live cache capacity, real dependency
waits, independent histories and exact output checks. Include
cancellation at the scheduler boundary, resource retirement,
delay to first token and per-request tail latency. Keep the existing
single-owner path.

### Lending GPU 1 compute during real eight-request refills

**18 December · core-1 · feasibility only.** The isolated two-slot
replay kept two independent projections ready. Live decode must
first discover the second route. Test how far we can get with two
pair histories admitted on the second stage while retaining the
existing single routing workspace, cache owner, pinned uploader
and compute stream. Do not duplicate the large prefill workspace.
GPU 0, the head, and the 24/24 split stay unchanged.

- **Loan A.** During the first staged upload of a layer, release
  compute so another pair can execute its prefix through attention.
  Never let it route or mutate the cache until the current pair has
  projected or drained its abort. Separate FIFO locks control MoE and
  compute. A pair may wait behind the previous owner's next prefix.
- **Turn B.** Give an already waiting router priority at projection
  completion. The previous pair can run its post and next prefix
  during the next owner's first transfer. Condition waits enforce
  ownership. An all-hit layer or aborted projection also returns
  control. All later refills of that layer remain synchronous.
- **Return C.** Repeat the dec18FreeF early-release driver with
  one pair per stage. The common GPU 0 handoff buffer remains
  protected through both synchronous copies in every arm.

**Reproduction.** Use raw dec18Loan{A,B,C,D}/run.sh, config.sh,
protected/pair8192/interleaved.json and protected/gpu.csv.
Start with the exact archived dec18FreeF tree (Python driver
82fba4a2d3f2), CUDA 2734604ae4bf, host 00ea580dc5fa, staged
uploader f8145faad052. Apply either [stage-loan.patch](stage-loan.patch)
or [stage-turn.patch](stage-turn.patch) with `patch -p1` for A
or B respectively. Final drivers 63c19f23ac9d and d1b76c2457dc.
Run `bash tools/benchmark_small_campaign.sh extended` in the same
guarded reservation as FreeF. Every process runs three bursts of
eight independent histories with 8,192 inputs and 128 outputs each.
Exclude the first burst. Count 2,032 decode transitions, including
the delays from the first to second token for the ITL distribution.
Use the same 2,048 outputs for the rate including prefill.

**Validation.** In an isolated copy of the archived validator apply
[stage-loan-validation.patch](stage-loan-validation.patch) only for
these trials. The second stage intervals bound admission and can
overlap. Check a maximum depth of two, mutually exclusive upload
windows through reacquisition, handoff counts, and the original
GPU 0 exclusivity. Union the second stage for overlap metrics.
These intervals cannot prove GPU activity during a transfer.
Keep the original single-owner test unchanged.

```bash
cd "$RAW/dec18Loan"
PYTHONPATH=../dec18FreeF/test python3 -B check.py ../dec18FreeF ../dec18Loan{A,B,C,D}
PYTHONPATH=../dec18FreeF/test python3 -B report.py ../dec18FreeF ../dec18Loan{A,B,C,D}
PYTHONPATH=../dec18FreeF/test python3 -B negative.py
```

Six malformed timing or protocol controls rejected. Run
`python3 -B test/inkling2_small_turn_test.py` in the B tree
for the two CPU scheduling tests. They exercise mixed hits,
a failed upload, cancellation before routing, and subsequent
resource release. Live generation uses complete requests throughout.

| Arm | Decode tok/s | Output incl. prefill | Prefill tok/s | ITL p50/p95/p99 ms | MiB/transition | Board J/transition |
|---|---:|---:|---:|---:|---:|---:|
| Earlier FreeF | 31.025 | 16.123 | 2,130 | 251/318/469 | 1,255.53 | 10.80 |
| Loan A | 29.948 | 15.882 | 2,146 | 261/331/505 | 1,256.05 | 10.86 |
| Turn B | 32.025 | 16.739 | 2,226 | 242/337/511 | 1,256.05 | 10.58 |
| Return C | 31.169 | 16.172 | 2,134 | 251/317/466 | 1,255.52 | 10.74 |
| Head D | 32.827 | 16.469 | 2,099 | 237/330/471 | 1,256.10 | 10.47 |

**Mechanism.** A allowed another prefix during 22,067 first-refill
calls across both measured bursts. Waiting to reclaim compute after
those calls cost 0.107 s total. The small wait is consistent with the next pair
already waiting to route. We did not instrument every lock hold.
B made 14,644 explicit transfers of control in 22,067 windows.
Reclamation took 1.820 s, but the second stage's admitted union
fell to 34.523 / 27.953 s versus C's 35.521 / 29.334 s.
Neither number measures GPU compute utilization.

GPU 0 held its exclusive body and head for 34.784 / 28.153 s
of B's 35.070 / 28.380 s decode. Holding those intervals fixed,
eliminating all remaining GPU 0 idle time caps the combined rate
at 32.29 tok/s. Another body had inputs ready for 23.67 s during
GPU 0 body execution, versus only 1.94 s for FreeF. Use the
summed waits for diagnosing queueing only. They overlap across pairs.

| Arm | Mean TTFT burst 1/2 s | Head wait summed s | Head held s | ITL p99 excluding first gap ms | Head wait p99 excluding first gap ms |
|---|---:|---:|---:|---:|---:|
| Loan A | 29.00/31.46 | 10.90 | 7.58 | 362 | 53 |
| Turn B | 29.09/29.16 | 48.31 | 7.58 | 426 | 122 |
| Return C | 29.03/31.76 | 12.26 | 7.03 | 358 | 56 |
| Head D | 29.08/32.72 | 39.76 | 5.02 | 368 | 111 |

Use dec18Loan/{ceiling,queue,headstats,tails}.py on the same
directories to reproduce the interval analysis. D moved 2.19 s
of aggregate time between head release and emission outside the
lock. The two measured bursts reached 29.93 and 36.34 aggregate
decode tok/s versus C's 28.45 and 34.46. Against C, D improved
pooled decode by 5.32% and output including prefill by 1.84%.
Median spacing improved, p95 and p99 rose by 13 and 4 ms
respectively. The first run of each process is excluded from all
rates. No prompt algorithm changed. Prefill variation affects the
end-to-end ordering, so avoid ranking these arms by prefill.

**Checks and decision.** A–D matched independent token sequences,
prompt and decode logit digests and prompt pick counts for all 96
generations. The measured bursts kept maximum progress skew to one
token. No measured process storage reads or boundary swaps. Sampled
GPU memory peaked at 90,702 / 93,424 MiB across A–D. Both GPUs
returned idle after each run, metrics active, inference inactive.
Reject A. Keep D as a candidate for repeat tests, with no scheduler
or production changes. These are one-process pilots per variant on
development inputs. Head-only release against C, reverse-order
repetitions, unseen workloads, and live cancellation and retirement
are still needed to separate effects and justify promotion.

### Separate score release from second-stage overlap

18 December, core-1. Compare the original early-handoff pipeline
with the two-admission Turn experiment. In both, the head reads
scores synchronously into a pair's private buffers. Only the time of
GPU 0 release changes. Keep the two logit digests and greedy selection
in the end-to-end timing even when they happen outside the lock.

**Prediction.** On FreeF, stage two was occupied for 65.16 of 65.50
measured seconds. Holding those intervals fixed, completely removing
GPU 0 head work could reach at most 31.19 aggregate tok/s. On Turn B
the GPU 0 owner was occupied for 62.94 of 63.45 seconds. Releasing
about two seconds of head work could matter there if that interval
coincided with another ready pair. After D, 12.68 seconds of summed
head delay occurred while GPU 0 served bodies admitted after the
head was ready. This is an opportunity to change queue order, not
an estimate of removable wall time.

**Procedure.** Continue the previous pilot on the same host, both
approved GPUs, fixed CUDA, uploader and host binaries, unchanged
inputs and resource guards. Raw dec18Loan{E,F,G,H,I}/run.sh,
config.sh, session.log, protected/gpu.csv, protected/pair8192/
interleaved.json and the independent dec17WideOracle/combined.json.
Use the previously documented extended command, serial checks and
the isolated admission validator. Each invocation starts a fresh
process and qualifies one warm-up and two measured bursts. Every
burst has eight independent histories and 1,016 timed transitions.
The same prompts recur across processes. These are development
repetitions with two workload samples per process.

- **E** applies [stage-head-only.patch](stage-head-only.patch) to
  the archived FreeF driver. SHA-256 prefix 063432f34b7d. Compare C.
- **F then G** repeat combined D then control C in reverse order.
- **H** applies [stage-head-priority.patch](stage-head-priority.patch)
  to D. Prefix cde8b1657385. Give a waiting head the next free GPU 0
  slot ahead of queued bodies, FIFO within each class. No preemption.
  A head needs a completed body first, limiting consecutive bypasses
  to the other three pairs in this fixed cohort. The isolated lock
  test dec18Loan/priority_test.py checks 50 synthetic schedules with
  timeout cleanup against the extracted class.
- **I** returns to the exact D driver. Compare H to F and I.

The supplemental [head timing analyzer](../../../tools/analyze_small_head.py)
requires already qualified input. Use the same archived validator and
run the analyzer separately from the Inkleberry root.

```bash
(
  cd "$RAW/dec18Loan"
  export PYTHONPATH=../dec18FreeF/test
  python3 -B check.py ../dec18FreeF ../dec18Loan{B,C,D,E,F,G,H,I}
)
python3 -B tools/analyze_small_head.py \
  "$RAW"/dec18{FreeF,LoanB,LoanC,LoanD,LoanE,LoanF,LoanG,LoanH,LoanI}/protected/pair8192/interleaved.json
```

A queue window starts on release of the second stage, before the
worker calls acquire. It includes thread scheduling. Count one unit
of waiting time per pair. For the publication window, take the
union of all intervals between head release and emission. Count
overlap with GPU 0 ownership once. The ownership clock includes
CPU work and stalls. These are host observations, not GPU busy time.

| Arm | Stage 2 / head policy | Aggregate decode | Incl. prefill | ITL p50/p95/p99 ms | Head wait p99 ms | Head s | Host overlap s |
|---|---|---:|---:|---:|---:|---:|---:|
| FreeF | One / original | 31.03 | 16.12 | 251/318/469 | 60 | 7.20 | <0.01 |
| B | Turn / original | 32.03 | 16.74 | 242/337/511 | 122 | 7.58 | <0.01 |
| C | One / original | 31.17 | 16.17 | 251/317/466 | 60 | 7.03 | <0.01 |
| D | Turn / early | 32.83 | 16.47 | 237/330/471 | 111 | 5.02 | 1.40 |
| E | One / early | 31.16 | 16.19 | 250/313/496 | 55 | 4.85 | 0.06 |
| F | Turn / early | 32.71 | 16.45 | 237/328/480 | 114 | 5.24 | 1.58 |
| G | One / original | 29.90 | 15.80 | 257/357/500 | 71 | 7.06 | <0.01 |
| H | Turn / early priority | 32.62 | 16.90 | 237/331/478 | 72 | 5.25 | 1.61 |
| I | Turn / early | 32.61 | 16.51 | 237/328/472 | 117 | 5.25 | 1.58 |

Rates in tok/s, head held and publication overlap in seconds over
two measured bursts. The ITL distribution includes token one to two.
Use group.py in dec18Loan to read per-process statistics and tails.py
to inspect steady gaps separately. For process medians use the
same driver over FreeF/C/G and D/F/I. C/D and F/G are the adjacent
opposite-order comparisons. Treat the independent repetitions as
processes, never as 2,032 independent samples.

**Head release alone.** E saved 2.19 seconds of exclusive head time
versus C. Only 0.061 seconds of the 2.10 seconds spent publishing
after readback overlapped another owner. Idle time increased from
4.38 to 6.65 seconds. The throughput change was −0.04%. Retaining
the original release point is reasonable in the one-pair schedule.

**Priority.** Waiting for a body admitted after the queue window
opened accounted for 12.68 and 13.89 summed seconds in D and F.
H eliminated this component. H still spent 25.69 summed seconds
behind bodies already running. A faster head reacquisition did not
produce a commensurate improvement in token spacing. Excluding the
first gap, p99 wait to start the next body went from 92 ms in F to
121 ms in H. P99 ITL moved from 368 to 375 ms. The high output rate
including prefill in H coincided with 2,227 tok/s prefill versus
2,101 for F. No prefill code changed. Reject this extra queue.

**Control variation.** Keep G in the sample. Its first measured burst
took 38.074 s versus 35.707 s for C. The same groups visited each
stage in the same order. GPU 0 expert bytes were identical, GPU 1
changed by under 0.01%. For transitions 49–80 of 127, total body
ownership grew by 1.575 s on GPU 0 and 1.803 s on GPU 1. These times
overlap. There was no corresponding increase in head service in that
interval. Across the process, GPU samples above 80,000 MiB averaged
2,242 / 2,239 MHz versus 2,241 / 2,238 for C. Involuntary context
switches rose from 15,591 to 20,874. These observations locate a
slow interval on both devices without establishing its cause.
See dec18Loan/{delays,therm}.py. No samples dropped.

**Result.** Median process decode rose from 31.025 (29.899–31.169)
to 32.706 (32.615–32.827) aggregate tok/s, a 5.42% increase. C→D
gained 5.32% and G→F gained 9.39%. The latter comparison includes
G's slower interval. Every combined process beat the best control on
both workload samples. This is a repeatable effect on these prompts,
with only three processes per configuration and no holdout claim.
Equivalent average per active lane went from 3.88 to 4.09 tok/s.
Output including prefill rose from 16.12 to 16.47 tok/s. Board
energy fell from 10.80 to 10.48 J/transition. Median process mean
TTFT went from 30.44 to 30.88 seconds. Traffic remained close to
1,256 MiB/transition. Median process ITL p50/p95/p99 went from
251.3/318.2/468.6 to 237.0/327.7/471.7 ms. P95 rose 2.98% at
the median and 4.09% on C→D. H and the I return control differed
by under 0.001 tok/s despite a 45 ms difference in p99 head wait.

**Decision.** Preserve Turn with early release as an experimental
candidate. Do not promote it on this sample. Its p95 result is on
the regression boundary, and some benefit comes from overlapping
qualification work that serving may omit. Recheck on different
workloads before changing scheduling. The steady traffic at this
rate is about 40 GiB/s. At the same byte count 120 tok/s would
require about 147 GiB/s, exceeding even the measured 107.1 GiB/s
concurrent pinned transfer rate before allowing for compute.

E–I matched independent token sequences, prompt and decode logit
digests and prompt pick counts on all 120 generations. Maximum
measured progress lead was one token. No process storage reads in
the measured bursts or observed swaps. Sampled GPU peaks across
these five runs were 90,702 / 93,424 MiB. Both cards returned idle
after each session, metrics active, inference inactive. No live
cancellation, admission churn or production service changes.

### Can past reuse identify the expert banks worth retaining?

18 December, CPU replay on core-1 from 73b461d with the accompanying
replay changes. Raw results are under dec18ReuseK. From the project
root with RAW set to the campaign root, run

```sh
export PYTHONPATH=test:tools
for d in dec17BoundTrace dec17WideMeanTrace; do
  nice -n 10 python3 -B tools/replay_small_repeat.py "$RAW/$d" > "$d-final.jsonl"
done
```

Reconcile recorded uploads, misses, MXFP8 bytes, pair order and
stage ownership before scoring. Each arm starts with the recorded
prompt keys and receives the recorded final payload limit up front.
Keep both rows protected and search up to 32 slots for a size match.
Sum both stages' upload bytes over cohorts 1–6 at B=4 and 1–2 at
B=8. Divide by 3,048 and 2,032 committed transitions respectively.
Cohort zero supplies training observations only. Token ID sequences
are distinct within each panel. These are development traces with
related workloads, so this does not establish generalization.

The rolling counter credits the last 128 request transitions on top
of the prompt score. Repeat withholds that credit until the second
pick. Unique credits a shared bank once per pair visit while still
expiring history after the same number of picks. Both combines them.

The last two arms learn how often a bank appears in the next four
pair dispatches given its prompt score and log-binned cumulative
selection count. Train per GPU and width on complete warm-up blocks.
Freeze the table, rebuild resident ranks at block boundaries, and keep
causal counts even across evictions. Rank also conditions on log-binned
time since last use, with 32 prior observations from the counts bucket.
Charge all transfers including the partial final block. No lookahead
into the measured routes. Numbers are MiB per transition.

| Policy | B=4 | B=8 | B=8 GPU 0 | B=8 GPU 1 |
|---|---:|---:|---:|---:|
| Fixed-payload driver control | 922.46 | 1,255.50 | 530.92 | 724.59 |
| Rolling | 875.67 | 1,248.11 | 534.44 | 713.67 |
| Repeat | 885.61 | 1,278.36 | 552.86 | 725.50 |
| Unique | 875.58 | 1,248.23 | 534.74 | 713.49 |
| Both | 885.55 | 1,278.92 | 553.00 | 725.93 |
| Learned counts | 879.36 | 1,204.74 | 510.13 | 694.61 |
| Learned rank with recency | 876.37 | 1,199.95 | 511.69 | 688.26 |

Reject delayed credit. It increased traffic over rolling on every
measured cohort. Recency helped only slightly over learned counts.
At B=8, rank reduced the two rolling results from 1,402.67 and
1,093.56 to 1,362.59 and 1,037.31. At B=4 it lost on three of six
cohorts and slightly increased mean traffic. Even free rank updates
would require 80.66 GiB/s on GPU 1 alone at 120 transitions/s.
At 53.6 GiB/s the optimistic copy ceiling is 79.7 transitions/s,
before computation or staging. Getting under that link budget at
120 requires another 33.5% reduction on GPU 1. Do not integrate
this table into the driver. This replay measures neither throughput
nor tail latency. It changes no device allocation or inference code.

### How much PCIe traffic can phase-specific memory reuse remove?

18 December, core-1, 349e9c2 plus the accompanying footprint tool.
Use dec18Footprint under the campaign root. Compile-only checks against
the actual dec17LocalQual4/native.sh profile verified the table sizes.
The first probe used -arch=sm_120a and ptxas rejected a generated
sm_120 target for the FP4 instruction. Both probes then passed with
the recorded explicit gencode. To reproduce in dec17LocalQual4, use
the first line of native.sh through --fmad=false, followed by
`-gencode arch=compute_120a,code=sm_120a -Itest -Icuda -Isrc -c`
and each of the two dec18Footprint wrapper translation units. Each
includes its corresponding original .cu file and checks these sizes
with static_assert. No inference run or production changes.

- **Expert**. One ifn_small_prompt_work per owner occupies 1,641,463,824
  bytes including 1,152 MiB for ordered output. Hypothetically resize
  8,192 rows to 16 between prompt and decode. Keep the matrix, activation
  and invalid flag. The current structure has fixed offsets. Reclaiming
  this space requires a different allocation layout and a verified
  completion barrier. Shrinking a live object in place would be unsafe.
- **Shared**. Also keep two full sets of temporary buffers per GPU.
  Each set contains 252.65625 MiB attention scratch at 8,320 positions,
  a 54 MiB projection staging matrix and 6 MiB of direct BF16 operands.
  This assumes no additional simultaneous users. Count no cuBLAS savings.
- **Ring**. Also grant an ideal switch from the existing compact 2,560
  local rows to a 1,024-row FP32 ring after prefill for 20 layers.
  Four full layers, convolution histories and all positions remain.
  Charge no rearrangement, rollback storage or barriers. This requires
  a different local addressing and rollback design.

From the checkout run the following for the same two traces as the
reuse study. Freeze the same per-owner learned ranking on run zero.
Grant cumulative credits only to the observed end payload, clipped at
the configured 74/80 GiB limits. All credits fit. This sensitivity
assumes unchanged allocator overhead and preserves the 8 GiB reserve.
Both controls reproduced the previous study's per-run bytes and fresh
slot counts exactly on both devices.

```sh
export PYTHONPATH=test:tools
for d in dec17BoundTrace dec17WideMeanTrace; do
  nice -n 10 python3 -B tools/replay_small_footprint.py "$RAW/$d" > "$d.jsonl"
done
```

All traffic in MiB per committed transition, summed over both cards
except the GPU 1 column. Divide totals by 3,048 or 2,032 as before.

| Lanes | Cumulative change | Extra MiB/card | Driver | Learned | Learned GPU 1 | GPU 1 GiB/s at target |
|---|---|---:|---:|---:|---:|---:|
| 4 | Control | 0 | 922.46 | 876.37 | 506.98 | 44.56 |
| 4 | Expert | 1,521.80 | 880.21 | 840.94 | 488.13 | 42.90 |
| 4 | Shared | 2,147.12 | 863.97 | 827.21 | 480.87 | 42.26 |
| 4 | Ring | 3,107.12 | 839.13 | 806.15 | 470.13 | 41.32 |
| 8 | Control | 0 | 1,255.50 | 1,199.95 | 688.26 | 80.66 |
| 8 | Expert | 1,521.80 | 1,205.92 | 1,155.86 | 664.21 | 77.84 |
| 8 | Shared | 3,397.74 | 1,148.18 | 1,102.67 | 634.78 | 74.39 |
| 8 | Ring | 5,317.74 | 1,090.99 | 1,054.22 | 608.01 | 71.25 |

**Re-entry sensitivity.** Immutable banks need no writeback. To undo
the extra capacity, discard at most the credit plus one 31.32421875
MiB bank per GPU when evicting whole banks until the old limit fits.
Charging one replacement upload for each discarded byte adds at most
6.11 / 8.58 / 12.36 MiB per B=4 transition or 3.06 / 6.75 / 10.53
at B=8 for the three arms. This is a one-reload scenario. Later
replacement cascades, prefill placement, allocation latency and the
effect on subsequent prompts remain unmeasured.

**Decision.** Reclaiming expert workspace alone cuts modeled driver
traffic 4.6% at B=4 and 3.9% at B=8. Even the combined learned ring
case at B=8 would require 71.25 GiB/s on GPU 1 at 120 transitions/s.
Both measured cohorts separately exceed the 457.39 MiB GPU 1 budget
at 53.6 GiB/s (681 and 535 MiB). Do not change KV addressing or
introduce cross-lane scratch ownership for this result. The driver
and learned controls indicate B=4 could fit the direct-pinned link
budget on average, with little room on heavier cohorts. Investigate
how much of that bandwidth is accessible under bounded pinning and
concurrent compute. These are traffic estimates only.

### Should the heavier owner get the entire pin allowance?

18 December, core-1. GPU 1 holds the last 24 layers including all
eight MXFP8 layers. Test whether spending all 61,420 MiB of expert
pins there reduces the slower owner's elapsed time. Keep both 3 MiB
staging rings per team within the previous host allowance. Compare
fully staged sources, reselecting missing GPU 1 banks by current
prompt frequency, and a set chosen **only** by GPU 1 upload counts
on cohort zero. The fixed set has no measured-cohort lookahead.
Both policies use the existing whole-bank size-aware selection. The
fixed sets contain 2,978 banks at B=4 and 2,883 at B=8, each totaling
64,401,702,912 bytes. No change to device replacement or admission.

**Link replay.** Use the dec18PinWide build and commands above with
`--second-owner` added to both invocations of analyze_small_pins.py.
Raw dec18PinSkew/bench.sh, inputs and outputs. Binary bab58d75168f.
dec18SkewCheck at db8062b reproduced every exported schedule and
input summary byte for byte. Verified all owner masks, timestamps,
miss counts and bytes against both recorded panels and the earlier
global allocation controls. Four reversing rounds, synthetic buffers,
one drain per bank. Each device runs without waiting for the other
until round end. Take the median of matched sums over all warm
cohorts, 3,048 and 2,032 aggregate transitions respectively.

| Lanes | Source | Direct / total GiB | GPU 0 s | Elapsed s (range) | GiB/s | Transfer-only transitions/s |
|---|---|---:|---:|---:|---:|---:|
| 4 | Staged | 0 / 2,746 | 38.95 | 48.071 (48.020–48.140) | 57.12 | 63.41 |
| 4 | Prompt | 826 / 2,746 | 31.74 | 41.167 (40.844–41.624) | 66.70 | 74.04 |
| 4 | Fixed | 700 / 2,746 | 33.25 | 42.195 (41.805–42.473) | 65.08 | 72.24 |
| 8 | Staged | 0 / 2,492 | 34.86 | 42.661 (42.638–42.941) | 58.40 | 47.63 |
| 8 | Prompt | 617 / 2,492 | 30.12 | 37.687 (37.617–37.859) | 66.11 | 53.92 |
| 8 | Fixed | 705 / 2,492 | 29.50 | 37.075 (37.007–37.260) | 67.20 | 54.81 |

GPU 1 finished last in all 96 arm/cohort/round observations. GPU 0
also got faster at identical staged bytes, consistent with reduced
contention for host memory bandwidth. The replay excludes provisioning
and compute. Reselecting prompt pins would refresh 202.84 / 51.88 GiB
over the two rotations. At the previous 46.01 GiB/s copy rate that
would add 4.41 / 1.13 s if synchronous. The fixed policy avoids
refresh. Test that arm with actual pinned weights before considering
a runtime policy.

**Real B=4 intervention.** Use dec18AheadA's grouped driver at
c8da8c2884ac, dec17LocalQual4/native.so effd35b61ca0,
dec17RowLive/layerhost.so 00ea580dc5fa and stage.so f8145faad052.
The starting 28 prompts match dec17FourExtend. Generate the fixed
list from the earlier calibration cohort only, with the db8062b tools
and PYTHONPATH=test:tools. The remaining six cohorts never contribute
to pin selection.

```sh
python3 -B - "$RAW/dec17BoundTrace/routes0.json" <<'PY'
import json, sys
from analyze_small_pins import second_owner_pins
pins = second_owner_pins(json.load(open(sys.argv[1])), 61420 << 20)
with open("pins.json", "x") as f:
    json.dump(sorted(pins), f)
PY
```

Raw dec18StaticB/setup.sh creates pin.patch dc941f01d9f0. It checks
the B=4 calibration digest 72ae4a8ebce4, limits first-touch pin
allocations to that list and keeps pinned banks eligible for the
same prefill residency as pageable banks. Controls and candidate
use that same test driver 550111555019. The calibrated checker
explicitly accounts for the changed host pin configuration against
the unpinned serial reference. Require no RAM evictions, no GPU 0
decode pins, positive GPU 1 direct bytes in every cohort, and full
reconciliation of both traffic paths. Preserve the existing checks
on independent histories, emissions, ownership, picks and logits.

Run in distinct scratch directories with the same guard, native07
environment, dec18AheadA/measure.sh and pinned model as the earlier
B=4 experiments. The scripts call
`bash tools/benchmark_small_campaign.sh extended` with TC_PAIR=scalar
(mapped to stage-pairs in this fixture). Set EXPERT_PINNED_MIB to 0,
61420 and 0 in the respective copies. Raw dec18StaticA, dec18StaticB
and dec18StaticReturn. dec18StaticC copied B's modified script and
failed before inference on missing pins.json. Discard that attempt.
Use the explicitly checked zero-pin script from A for the return.

| Metric | A | Fixed GPU 1 | Return |
|---|---:|---:|---:|
| Initial first lane TTFT s | 30.57 | 42.21 | 30.60 |
| Initial cohort wall s | 46.37 | 58.12 | 46.56 |
| Warm prefill tok/s | 1,760 | 1,764 | 1,732 |
| Aggregate decode tok/s | 36.315 | 36.209 | 35.850 |
| Output tok/s incl. prefill | 15.697 | 15.698 | 15.472 |
| ITL p50/p95/p99/max ms | 106/151/256/697 | 105/150/247/658 | 107/154/257/693 |
| Decode GiB via pins / total | 0 / 2,746 | 703 / 2,755 | 0 / 2,746 |
| GPU 1 stage held s | 77.98 | 78.09 | 79.11 |
| Decode elapsed s | 83.93 | 84.18 | 85.02 |
| Board J/transition | 9.78 | 9.77 | 9.84 |
| GPU peaks MiB | 90,870/91,270 | 90,874/91,268 | 90,870/91,270 |

All 84 generations checked against independent serial tokens, prompt
and decode logit digests and TC pick counts. No observed swaps or
warm process storage reads. The candidate provisioned exactly the
predicted 59.98 GiB, redirected 44.1% of second-owner transfers and
beat both controls on three warm cohorts while losing on three.
The link replay savings did not carry over. GPU 1 stage wall time
includes overlapped work and must not be added to GPU 0 time.
The small tail improvement has only one process sample. Reject the
synchronous pin path for its startup cost and inconclusive warm gain.

**Copy submission and repeat controls.** The link fixture sends four
direct extents to a nonblocking stream and drains once per expert.
The checkpoint driver calls ifn_small_copy_chunks, using four
synchronous cudaMemcpy calls. Test that difference in a scratch
build. dec18AsyncB/run.sh applies direct.patch b749ab109c9a on
top of dec18StaticB. Only pinned decode uploads bypass the CPU ring
and use four cudaMemcpyAsync calls on the owner's existing transfer
stream. Drain before publishing the expert. Keep pinned bytes separate
from staged bytes. Rebuild both sides of the private stage shim
together (driver e5ee46f1bb43 and stage.so 4675fd96d928).
Use the same pinned list and invocation as B. Follow with fresh
copies of B and A using dec18SyncReturn and dec18ZeroReturn,
respectively. These are isolated experiments on the earlier fixture,
with no changes to the maintained native or provider ABI.

| Metric | Async fixed | Sync fixed repeat | Zero-pin repeat |
|---|---:|---:|---:|
| Initial first lane TTFT s | 42.22 | 42.21 | 30.70 |
| Initial cohort wall s | 57.42 | 57.37 | 46.37 |
| Warm prefill tok/s | 1,921 | 1,917 | 1,764 |
| Aggregate decode tok/s | 37.334 | 37.400 | 36.182 |
| Output tok/s incl. prefill | 16.693 | 16.688 | 15.696 |
| ITL p50/p95/p99/max ms | 102/146/249/670 | 102/147/243/667 | 106/152/248/702 |
| Decode GiB via pins / total | 703 / 2,756 | 703 / 2,756 | 0 / 2,746 |
| GPU 1 stage held s | 75.40 | 75.48 | 78.45 |
| Decode elapsed s | 81.64 | 81.50 | 84.24 |
| Board J/transition | 9.63 | 9.62 | 9.81 |
| GPU peaks MiB | 90,696/91,268 | 90,698/91,264 | 90,692/91,254 |

**Decision.** Reject the async shim. The synchronous repeat was
0.18% faster on decode. Both later pinned runs beat all three unpinned
controls on every warm cohort, but the first synchronous run did not.
The two synchronous runs used the same code and calibration and
differed by 8.7% in warm prefill. The cause remains unresolved.
Do not attribute the prefill difference to decode submission.

Sum all seven cohort wall intervals, including initial provisioning
within the first cohort but excluding process startup and teardown.
Unpinned totals were 242.076, 245.120 and 242.085 s. Synchronous
pinned totals were 253.806 and 241.451 s. Async took 241.441 s.
The best observed spread against the fastest unpinned run was
0.635 s (0.26%) for nearly 60 GiB of locked RAM. Retain the
unpinned driver. A steady service case would need longer independent
rotations, stable placement and a measured amortization point.

Rechecked all 168 generations across the six complete panels against
serial tokens, both logit digests and prompt picks. Maximum observed
progress lead one token. No sampled process swap or warm process
storage reads. Both GPUs returned idle (2 / 26 MiB), metrics active,
inference service still inactive. No service changes, CUDA sanitizer
qualification of the discarded shim, or B=8 generation in this study.

### 18 December · single-request suffix replay

At 7532d57, replay two frozen striped scalar traces on core-1.
Each panel has one warm-up and six fresh prompts with 512 output IDs
each. Count the 3,066 transitions after first tokens. A suffix hit offers
one token following the latest previous occurrence in committed history.
Overlaps are legal. A two-row check would advance two on a match and
one on rejection. Misses and the final single transition stay scalar.

| Panel | Scalar tok/s | Proposal | Matches / checks | Scalar transitions left | Break-even ms/check | Budget at 40 tok/s |
|---|---:|---|---:|---:|---:|---:|
| Repository 8,192 | 28.27 | Existing lookup | 59 / 67 | 2,940 | 74.30 | impossible |
| Repository 8,192 | 28.27 | Four IDs | 659 / 888 | 1,519 | 61.85 | 26.04 |
| Repository 8,192 | 28.27 | Two IDs | 874 / 1,476 | 716 | 56.28 | 34.73 |
| Long 21,800 | 35.17 | Existing lookup | 308 / 337 | 2,421 | 54.18 | 22.94 |
| Long 21,800 | 35.17 | Four IDs | 1,116 / 1,213 | 737 | 54.49 | 45.81 |
| Long 21,800 | 35.17 | Two IDs | 1,272 / 1,483 | 311 | 52.73 | 45.63 |

Budget = (transitions / target rate − recorded uncovered scalar seconds)
divided by checks, including all incremental costs. These are conditional
estimates. Expert residency and scalar costs may change with verification.
No GPU verifier ran in this experiment. Long outputs repeat prompt
fragments frequently. Extending the four-ID window from 8,192 to 32,768
added just one correct proposal there. Test four IDs on long prompts
first and keep the two-ID candidate for the tougher repository panel.

In campaign-1797288641400/dec18ShortLookup, the optimized C four-ID
scan and its ASan/UBSan build agreed with an independent Python index
at all 7,154 positions including warm-ups. Both generated byte-identical
summaries. The other lengths are Python sweeps. No changes to Mini,
production lookup, model weights or arithmetic.

```bash
export PYTHONPATH=test:tools
cc -std=c11 -O3 -Wall -Wextra -Werror -DIFN_SMALL_SUFFIX_REPLAY \
  test/inkling2_small_suffix.c -o regular
for tag in Code/format/long8192 Long/format/long21800; do
  f="../dec17Blend$tag/generation.json"
  python3 -B tools/analyze_small_suffix.py "$f" ./regular > "${tag%%/*}.regular.json"
  python3 -B tools/analyze_small_lookup.py "$f" ../dec17LookupFinal/lookup > "${tag%%/*}.control.json"
done
```

For sanitized replay replace -O3 with -O1 -fsanitize=address,undefined
-fno-sanitize-recover=all -no-pie. Input SHA-256 in table order by panel

- dd2908e572b3d410580d54a10a277e9390318f6d68e09a5acf07ac7f3137e61f
- 022a468f05b067bb57256589fe68f13853eea7321cd1d5a45b1865b3858cd3bb

### 18 December · real suffix verification with 21,800 input tokens

Use the four-ID replay above as a causal proposal, with an exact two-row
target and no draft model. This is one request. The first output comes
from prefill. Each decode step submits the last emitted token and, if
available, one guess. Keep the second row only when the guess matches
the first prediction and that prediction is not a stop. A correction
rewinds both device histories and the host cursor by one. The final
single transition always goes through scalar decode. Include proposer
search, commits and frequency policy teardown in the measured steps.
The target stores full FP32 KV for every layer and a six-slot history
for each short convolution. No local KV recycling or MTP tap capture.

Build the dec17BlendLong control with IFN_SMALL_LOOKUP_TARGET added
to both the C and CUDA flag sets. Compile the proposer separately.

```bash
cc -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared \
  test/inkling2_small_suffix.c -o suffix.so
export INKLEBERRY_SMALL_SUFFIX_TARGET=$PWD/suffix.so
export LENGTH=21800 REPEAT=7 SUITE=dev TC_TURNOVER=solo TC_OUTPUTS=512
export SOLO_STRIPE=1 DECODE_LOCAL_LRU=frequency SCAN_FORMAT_BANDS=1
# With the rest of the guarded dec17BlendLong format environment
bash tools/benchmark_small_campaign.sh extended
PYTHONPATH=test:tools python3 -B tools/compare_small_suffix.py \
  ../dec17BlendLong/format/long21800/generation.json "$OUT/long21800/suffix.json"
```

The suffix output records seconds per target call and each proposal
and commit length separately. Count committed transitions per second.
A two-token emission has one step interval. Step quantiles therefore
describe stalls between emissions. They cannot be compared directly
with per-token quantiles of a scalar request.

**Reject the original peer-gate layout for this workload.** The
dec18ShortRun rotation passed all seven exact token, prefill and
decode logit digest and prompt TC pick checks. All 1,213 offers and
1,116 accepts on six fresh prompts agreed with causal replay.
3,066 transitions took 301.61 s (10.17 tok/s). Two-row checks averaged
229.72 ms, scalar steps 31.16 ms. Fresh expert H2D was 455.3 GiB
versus the archived scalar 428.9 GiB.

The expert counters omit BF16 projection traffic. In the control,
ifn_small_attention_run uses retained peer weights only on scalar
calls. Each temporal check traverses layers 0–47 and replaces the
one-layer staged gate, relative and sink matrices on each owner.
The requested uploads total 48 × 6,960 × 4,608 × 2 bytes per check,
or 3.397 TiB over the fresh panel, calculated from dispatch geometry.
The first check begins at layers 0 and 24, different from the last
prefill layers 23 and 47. Scalar calls leave the staging slots intact.
Other CPU workloads ran during this test. Treat the observed time as
diagnostic and avoid inferring sustainable PCIe bandwidth from it.

#### Retain gate weights for both target rows

The local control removes IFN_SMALL_KEY_FIRST, IFN_SMALL_PACK_GATE
and IFN_SMALL_PEER_GATE. This keeps immutable gate projections on each
layer owner for both scalar and two-row calls. The candidate adds
IFN_SMALL_SUFFIX_GATE to the original packed peer build. It borrows
the existing peer bank for two consecutive host input rows. Three
matrix slices write gate, relative and sink blocks in the original
two-row layout. The scalar case still issues one packed projection.
The peer adds 27,840 pinned bytes and 46,272 device scratch bytes
per bank. Model storage is unchanged.

On core-1, run the archived dec18ShortTarget/{host,key,local}.sh
and dec18ShortPeerBuild/peer.sh builds. After both GPU guards, compare
the two temporal outputs and three following scalar positions on
all 48 layers. Repeat the candidate on a fresh lane borrowing the
same weights. Byte equality, memcheck and initcheck passed in
dec18ShortPeer using the following operator command with and without
compute-sanitizer (--tool memcheck or initcheck --error-exitcode 55).

```bash
python3 -B test/inkling2_small_gate_compare.py "$MODEL" \
  ../dec18ShortTarget/local.so ../dec18ShortPeerBuild/nv.so --short --temporal
```

All seven exact comparisons passed on each rotation. One observation
per setup, same input and policy. Six fresh requests after warm-up.

| Scratch run | Mean check ms | Mean scalar ms | Step p99 ms | Decode tok/s | Prefill tok/s |
|---|---:|---:|---:|---:|---:|
| dec18ShortRun | 229.72 | 31.16 | 313.25 | 10.17 | 1,646 |
| dec18ShortLocal | 68.53 | 31.36 | 88.26 | 28.86 | 2,119 |
| dec18ShortPeer | 66.25 | 29.22 | 83.53 | 30.09 | 2,083 |

Both resident layouts avoid repeated full gate uploads and move
455.7 GiB of expert tensors over the six continuations. The large
difference against staging includes changing host contention. No
isolated attribution of the entire elapsed difference to H2D.
Keep the peer layout for the next experiment to match scalar placement.

#### Temporal value products

For long-context two-row checks, the generic value kernel assigned
each channel's ordered accumulation to a single thread, sharing loads
between heads. Test the scalar pipelined product kernel twice, then
dispatch both rows in one grid using blockIdx.z. Each row reads its
own normalized scores and gate, advances its causal endpoint by its
row index and writes its own output. Both share the same KV allocation.
This change requires IFN_SMALL_SUFFIX_VALUES plus IFN_SMALL_LOOKUP_TARGET
and IFN_SMALL_VALUE_LOOKAHEAD. Keep the two-row score matrix, FP32
product order, checkpoint and prefill policy unchanged.

Build test/inkling2_small_attention_bench.cu with IFN_SMALL_BENCH_TEMPORAL
in place of IFN_SMALL_BENCH_SINGLE_QUERY. Compare against scalar attention
for local and full heads at 14 endpoints from 32 to 32,768 including
8,192 and 8,193. Three warm-ups and twelve timed CUDA event repetitions
per case, all byte equal. Weight median times by 40 local and eight
full layers. At 21,800 the estimate fell from 25.09 to 8.81 ms with
two launches. A second comparison gave 8.83 vs 7.93 ms for two launches
vs one grid. The 8,192 case still uses the original short-score path.
These estimates exclude projections, convolution, staging and the head.

Use dec18ShortValues/{control,candidate,values}.sh for the two-launch
study and dec18ShortZ/{candidate,values}.sh for the combined grid.
In both cases run the same dec18ShortPeer schedule against the new
library. The final combined build is
e3eff2fc9dce22acc2e70362cf848c749a4238779b6085ce2b2c05a43fe65804.
Each run directory holds run.sh, session.log, format/gpu.csv, the
expanded format/long*.cmd and the raw generation.json or suffix.json
in format/long*/. Use tools/compare_small_suffix.py as above.

| Panel and run | Decode tok/s | Request min / median / max | Step p50 / p95 / p99 ms | Prefill tok/s | Expert H2D GiB |
|---|---:|---|---|---:|---:|
| Long archived dec17BlendLong | 35.17 | 33.71 / 34.93 / 37.69 | 27.36 / 36.31 / 42.73 | 2,096 | 428.9 |
| Long two launches dec18ShortValuesRun | 38.36 | 37.33 / 37.96 / 41.00 | 42.94 / 57.88 / 64.88 | 2,082 | 455.7 |
| Long combined dec18ShortZRun | 39.04 | 37.90 / 38.38 / 41.88 | 42.00 / 56.64 / 64.63 | 2,093 | 455.6 |
| Long same build scalar dec18ShortAfter | 34.79 | 33.08 / 34.52 / 37.32 | 27.69 / 36.38 / 43.37 | 2,091 | 428.9 |
| Repository archived dec17BlendCode | 28.27 | 26.83 / 27.96 / 30.82 | 33.16 / 52.12 / 65.39 | 916 | 1,364.7 |
| Repository combined dec18ShortCode | 28.56 | 27.07 / 27.90 / 31.72 | 39.95 / 74.43 / 94.92 | 915 | 1,480.8 |

All seven requests in each rotation including warm-up matched the
scalar output IDs, both full logit digests and prompt TC pick counts.
The combined grid averaged 47.00 ms per check on long prompts
(1,116 accepts from 1,213), 59.98 ms on repository prompts (659/888).
All six fresh long requests improved over the fresh scalar comparison.
The 12.2% aggregate gain still missed 40 tok/s. The repository result
is within 1.1% of the archived control, with lower median request
throughput and longer stalls. No fresh process storage reads in
decode. Long combined peak sampled device use was 93,354 / 94,880 MiB.
The value kernel reuses existing buffers.

Keep the experiment opt-in. One rotation per setup cannot establish
repeatability. The repository panel has much higher expert traffic
and less predictable continuations. A universal lookup policy would
risk tail regressions. These results cover one greedy sequence with
two temporal positions and provide no independent batching claim.

dec18ShortSan ran the two-row operator benchmark with compute-sanitizer
--tool memcheck and --tool initcheck, filtering the combined grid by
--kernel-name kns=ifn_small_pipeline_values. Both reported zero errors.
Full end-to-end CUDA sanitizer coverage remains outstanding.

#### Two temporal queries per GQA key tile

dec18ShortScores/{candidate,values}.sh adds IFN_SMALL_SUFFIX_SCORES
to the combined-grid study. Each KV tile serves the six heads in its
group for two adjacent positions. Limit each output row separately
at both ends, especially when the second local window advances.
Preserve the scalar dot-product order. No new scratch. Target binary
42f0a8238d0d85fa77ae656299efda4dbf371db3b50420d7b120c414c9ce6d5f.

dec18ShortScoresRun passed the operator and seven generation checks
against the same reference. Weighted attention estimate at 21,800
fell from 7.97 to 7.00 ms. Fresh decode measured 39.26 tok/s over
3,066 useful transitions, request min / median / max 37.66 / 38.91 /
42.17. Mean check 46.56 ms. Step p50 / p95 / p99 41.38 / 56.25 /
65.13 ms. Fresh prefill 2,081 tok/s, 455.6 GiB expert uploads,
zero process storage read bytes in fresh decode, peak sampled
93,354 / 94,880 MiB. The observed 0.23 tok/s increment over
dec18ShortZRun needs repeated measurements. Keep it experimental.
The repository comparison above used the combined grid without
this final score change.

dec18ShortRawCheck and dec18ShortSingleRun compared scores before
softmax, including poisoned unused slots, and final attention bytes
at all 28 cases for temporal and scalar queries respectively. Use
dec18ShortRaw/candidate.sh and dec18ShortSingle/single.sh. The first
raw wrapper counted a guard banner on stdout as a result. Redirecting
the banner to stderr gave exactly 28 rows. Filtered memcheck and
initcheck on the temporal fixture (kns=ifn_small_decode_scores)
reported zero errors. Both GPUs returned idle at 2 and 26 MiB.
Metrics remained active and the previously inactive inference service
stayed inactive.

### 18 December · can recent matches decide when to speculate?

A four-token suffix often occurs in repository prompts without a
predictable next token. At 3fb7eb6 on core-1, add a per-request
history of the last 16 available guesses. Require 14 correct before
dispatching a two-row target. This is a conservative development
threshold selected from replay. Include scalar fallback observations
and the interior of a kept pair, always after successful commit.
No update for a missing guess, no learning from discarded logits
and no confidence transfer between requests.

The Python checker independently reconstructs all proposal positions
from committed IDs, requires exact scalar tokens, prefill and decode
digests and prompt TC counts, and apportions observed time differences
at aligned token boundaries. That includes all downstream effects of
different routing and cache contents. A separate hindsight sensitivity
picks the lesser of each measured check and its matching scalar
interval, leaving other scalar positions at control time. It holds
the offer schedule fixed and grants free foresight, with no simulation
of subsequent cache changes. It is not a realizable policy or an upper
bound for alternative proposal schedules.

**Reproduction.** Same checkpoint, two guarded RTX cards, unchanged
dec18ShortScores build 42f0a8238d0d and the previous 512-output
rotation settings. Raw dec18Policy{Before,Code,After,Scalar} each
contain run.sh, format.log, format/long8192.cmd, format/gpu.csv and
format/long8192/{suffix,generation}.json as applicable. In the
established guarded shell use SUITE=corpus LENGTH=8192 REPEAT=7 and
TC_OUTPUTS=512 with the identical suffix library. Set
INKLEBERRY_SMALL_SUFFIX_ADAPTIVE to 0, 1, 0 respectively before
running bash tools/benchmark_small_campaign.sh extended. Unset the
suffix library variable for Scalar. One warm-up, six fresh requests
per process. Check all suffix runs against the same fresh scalar run.

```bash
export PYTHONPATH=test:tools
for arm in Before Code After; do
  python3 -B tools/compare_small_suffix.py \
    "$RAW/dec18PolicyScalar/format/long8192/generation.json" \
    "$RAW/dec18Policy$arm/format/long8192/suffix.json"
done
```

| Repository | Accept / verify | Committed tok/s | Emission p50 / p95 / p99 ms | Expert GiB | Both boards J/token |
|---|---:|---:|---|---:|---:|
| Fixed before | 659 / 888 | 28.61 | 39.88 / 74.00 / 95.11 | 1,480.84 | 11.36 |
| Adaptive | 206 / 253 | 28.35 | 34.34 / 61.12 / 78.46 | 1,390.01 | 11.95 |
| Fixed after | 659 / 888 | 28.62 | 40.01 / 73.80 / 95.54 | 1,480.67 | 11.66 |
| Scalar | — | 27.97 | 33.61 / 52.54 / 65.89 | 1,364.74 | 12.17 |

On 3,066 useful transitions fixed checks saved 8.30 / 8.29 s
on matches and cost 5.91 / 5.91 s on rejections. Adaptive checks
saved 2.56 s on matches and cost 1.24 s on rejections. The fixed
schedule hindsight comparison reached 30.26 tok/s in both controls.
Reject a default switch. Adaptive reduces fixed-policy p99 by 17–18%,
but still stalls longer than scalar, uses more energy than fixed and
misses the 40 tok/s objective even under that hindsight sensitivity.

**Long-prompt cross-check.** Repeat with LENGTH=21800 SUITE=dev,
adaptive enabled, in dec18PolicyLong. Compare with dec18ShortAfter
scalar and dec18ShortScoresRun fixed on the identical CUDA build.
Adaptive gave 39.25 tok/s against 39.26 fixed and 34.79 scalar.
It skipped 48 successful guesses and prevented no rejections
(1,068/1,165). The mean check time fell from 46.56 to 45.87 ms.
One rotation cannot separate run variability from policy effects.
Emission p50/p95/p99 was 40.59/55.30/63.07 ms. Energy was 9.75
board J/token, versus 9.66 fixed and 11.20 scalar. Energy excludes
CPU, prefill and host RAM. Adaptive expert uploads were 455.63 GiB.

| Rotation | Min / median / max request tok/s | Prefill tok/s | Sampled peak MiB per board |
|---|---|---:|---|
| Before | 27.06 / 27.96 / 31.83 | 915 | 91,760 / 90,714 |
| Code | 26.93 / 27.85 / 31.57 | 912 | 92,162 / 92,716 |
| After | 27.04 / 27.98 / 31.81 | 914 | 92,162 / 92,716 |
| Scalar | 26.60 / 27.63 / 30.50 | 910 | 91,728 / 91,436 |
| Long | 38.17 / 38.57 / 42.49 | 2,084 | 93,354 / 94,880 |

All five rotations matched all seven token sequences and logit
digests per panel including warm-up. No sampled process swap or
fresh decode storage reads. Recomputed comparisons in dec18PolicyReport.
Both GPUs returned idle, metrics active, inference still inactive.
No service changes. Keep this policy in qualification only. Future
work should target per-step costs on both scalar and speculative
paths, particularly the cost of serving missing experts.

### 18 December · can transient fills protect recurrent experts?

**Reject for solo decode.** On each GPU, remember the most recent
low-score fill of each bank size. Prefer it for eviction on the next
matching miss unless held by the current route. A hit removes that
preference. Keep normal frequency credit across eviction and use the
same initial bytes, score aging and fallback victim search as the
control. Cutoffs apply to scores before the fill earns credit.

Replay the six measured requests after warm-up per family, 511
transitions each. Commands from the campaign's dec18Transient
directory with the checkout's test and tools directories available.

```sh
for path in ../dec17FormatCapture{Code,Long}/capture/long*/continuation-[1-6].json
do
    PYTHONPATH=test:tools python3 -B tools/replay_small_transient.py "$path"
done
```

| Cutoff | Code 8192 MiB/transition | Long 21800 MiB/transition |
|---|---:|---:|
| Control | 507.630 | 178.289 |
| 0 | 507.747 | 178.211 |
| 4 | 512.342 | 178.613 |
| 8 | 536.663 | 180.934 |
| 16 | 583.854 | 189.078 |
| 31 | 635.821 | 198.449 |

Raw JSONL in dec18Transient/data. Each control matches the earlier
dec17History/data current arm to 0.001 MiB/transition. At cutoff 4
all six coding requests regressed by 1.64–10.53 MiB/transition.
Unconditional reuse reduced unmatched allocations from 2,622 to
2,153 on code while increasing traffic 25.3%. These are modeled
whole-bank transfers with no payload growth. This CPU replay makes
no inference about live throughput or tail latency. No GPU or
service changes.

### 18 December · can prompt history identify missing experts early?

Capture the full prompt routes and decode fills together on the
dec17FormatCaptureCode build. Use its run.sh through the extended
campaign invocation with INKLEBERRY_SMALL_TRACE_PROMPT=1 in a fresh
dec18PromptHistory directory. Keep the same checkpoint, GPU guards,
NVFP4x4 prefill, FP32 history, 8,192 inputs and 512 outputs. CUDA
7f29667ce345, host 893193a77653, driver script f46100e309c5.
From dec18PromptAnalysis run

```sh
PYTHONPATH=test:tools taskset -c 68 nice -n18 python3 -B tools/analyze_small_prompt_history.py \
  ../dec17FormatBandsCode/format/long8192 ../dec18PromptHistory/capture/long8192 >votes.jsonl
```

All seven token streams and prefill and decode logit digests matched
the untraced control. Prompt histograms and striped fills reconciled.
Exclude warm-up and pool 3,066 transitions from six requests. Each
request uses its own prompt and completed decode rows only. Choose
the latest previous occurrence of the input token or the earlier
position sharing most (layer, expert) picks through the indicated
layer count. Break ties by recency. A match can predict only later
layers. Count one vote per distinct position even if several cuts
choose it. Do not rank using future selections.

Actual uploads averaged 455.80 MiB per transition. Count each
correctly predicted missing bank as fully hidden even if there is
insufficient lead time. For wrong guesses count only unselected
banks absent from the initial decode cache and never filled so far.
This understates immediate unused traffic for unfiltered dispatch
because evictions are ignored. A later layer visit could reuse a
speculative fill. No claims about net bytes or wall time with a
changed cache.

| Predictor | Covered MiB/step | Coverage | Unused MiB/step at least |
|---|---:|---:|---:|
| Same input token | 65.58 | 14.39% | 76.00 |
| First layer | 81.39 | 17.86% | 142.63 |
| First layer, exact eight picks | 15.96 | 3.50% | 23.59 |
| First four | 86.23 | 18.92% | 129.89 |
| First twelve | 68.70 | 15.07% | 96.51 |
| First 24 | 45.60 | 10.01% | 65.39 |
| Union | 139.45 | 30.59% | 328.96 |
| Two votes | 39.46 | 8.66% | 14.79 |
| Three votes | 8.72 | 1.91% | 1.11 |

**Keep offline.** The two-vote rule covered 5.02–9.95% across
requests. At 40 GiB/s serial DMA, 39.46 MiB represents about 0.96 ms
of transfer service per transition before prediction, contention
and overlap. Even perfectly hiding this component alone would leave
most of the coding deficit. Reject unfiltered nearest-neighbor
prefetch. The vote result warrants comparison with a very cheap
predictor if routing history is already available on device. No GPU
lookup implementation or speed claim. Both boards returned idle at
2 and 26 MiB, metrics active, inference still inactive.

### 18 December · how fast must a four-position verifier be?

Test a single request proposing three consecutive IDs after the
latest previous occurrence of its four-ID suffix. The window remains
8,192. If the source overlaps the target, repeat the committed period.
Score matches only to the first rejection, include one correction or
bonus and run scalar if fewer than four transitions remain. Test the
same scheduler at width two against every actual pair decision.

Raw dec18PromptAnalysis/code-width.json and long-width.json. From
that directory with the checkout's test and tools directories:

```sh
export PYTHONPATH=test:tools
python3 -B tools/analyze_small_suffix_width.py \
  ../dec18PolicyScalar/format/long8192/generation.json \
  ../dec18PolicyAfter/format/long8192/suffix.json \
  ../dec17FormatCaptureCode/capture/long8192
python3 -B tools/analyze_small_suffix_width.py \
  ../dec18ShortAfter/format/long21800/generation.json \
  ../dec18ShortScoresRun/format/long21800/suffix.json \
  ../dec17FormatCaptureLong/capture/long21800
```

All 14 streams, prompts and both logit digests matched across
scalar, pair and scalar route capture. Reconcile measured fills
before replay. Exclude warm-up. Each panel has 3,066 transitions.
Subtract the recorded scalar times at uncovered positions from
each wall-time target and divide by proposed checks. Hold those
scalar costs fixed. A changed schedule may alter cache contents.

| Check metric | Code 8192 | Long 21800 |
|---|---:|---:|
| Proposed four-row checks | 577 | 649 |
| Advance 1 / 2 / 3 / 4 | 168 / 98 / 63 / 248 | 60 / 30 / 36 / 523 |
| Committed transitions per check | 2.678 | 3.575 |
| Scalar transitions left | 1,521 | 746 |
| Measured two-row mean ms | 59.82 | 46.56 |
| Four-row ms to tie scalar | 96.08 | 102.54 |
| Four-row ms to tie measured pairs | 91.80 | 87.06 |
| Four-row ms for 40 tok/s | 38.96 | 84.84 |
| Four-row ms for 50 tok/s | 12.39 | 61.22 |

For fully accepted blocks only, count distinct expert payload per
layer in adjacent pairs and across all four positions. Code drops
from 26,334 to 22,275 MiB per block (15.4%), Long from 26,422 to
22,854 (13.5%). These are logical weights. They do not measure DMA,
cache misses or kernel reads. Rejected rows have unknown routes.
No four-row GPU timing or numerical qualification in this replay.

**Decision.** Wider verification could help repeated long prompts.
Even charging the current mean two-row cost for all four rows would
miss 40 tok/s on code. Prioritize reducing execution cost shared
by scalar and verified steps. A future four-position test must
qualify temporal attention, striped expert reduction and three-row
rollback together. The independent cohort kernel alone cannot
verify a sequence.

### 18 December · vector gain application in Small frame preparation

**Hypothesis.** Both GPUs wait for host preparation before attention
and post. The scalar RMS reduction has a strict FP32 dependency.
The following normalization and optional BF16 gain application are
independent across channels. On core-1 use unaligned AVX-512F/BW
loads and integer expansion of 16 BF16 gains at once. Mask malformed
gains before multiplication. Reject nonfinite sums, gains or products.
Keep the scalar square sum, divide, square root, product order and
disabled contraction. No new buffers. This is a compile-time option
for the x86 Small qualification driver only. The default still calls
the shared portable implementation. Embedding and final gain stay
on the original path in both arms.

**CPU screen.** Raw dec18Gain/run.sh reuses dec17DepthSplitPair's
fixture with splitting disabled, five input patterns, 48 attention
and 48 MLP calls, an extra infinite gain case and all previous
negative tests. Control, vector and ASan/UBSan builds produced
identical output and history bytes (SHA-256 prefix 0f7427f89744).
Alternate control and candidate on CPU 16 for 12 pairs. Each
observation takes the median of 32 sweeps after eight warm-ups.
Median combined time fell from 2.812 to 1.919 ms, saving
0.893 ms (range 0.731–0.896, 12/12 wins). These binaries both
included the named depth accumulators. No GPU work in this screen.

**Rebuild.** Raw dec18GainRebuild/run.sh and dots.sh. On core-1
use the dec18ShortTarget host.sh recipe and its decoder_exp.c,
small-avx2.o and frame.so. Use the same includes for the native
test. Run both normally and with -fsanitize=address,undefined
-fno-sanitize-recover=all -no-pie. The test compares against
ifn_cpu_rmsnorm on disjoint and in-place rows, including all
65,536 BF16 gain encodings, square and product overflow and NaN.

```bash
cc -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
  -ffunction-sections -fdata-sections -Wl,--gc-sections \
  -Iinclude -Isrc -Isrc/core -Isrc/model -Isrc/cpu \
  test/inkling2_small_frame_gain.c src/cpu/forward.c src/cpu/weight_decode.c \
  -lm -o check-gain
./check-gain
python3 -B docs/performance/small-decode/row-dots.py \
  <test/inkling2_small_text.c >test/row-dots.c
```

All three host builds from the checked-in sources matched the
dec18GainHost scratch binaries byte for byte. Control 420baac9dd7d,
add -DIFN_SMALL_FRAME_GAIN for vector 1f7d79e56f6a, additionally use
test/row-dots.c and -DIFN_SMALL_ROW_DOTS for combined 6c8862fed7a6.
The combined arm tests an interaction. Compare vector alone with
the controls to isolate gain application.

**Full generation.** Raw dec18GainLong/run.sh, dec18GainReport/report.sh
and summary.txt. On core-1 run four consecutive processes under the
dual UUID guard and shared lock. Keep dec18ShortScores/nv.so
42f0a8238d0d and the fixed suffix proposer 6e501db81807 unchanged.
Follow the suffix recipe above with SCAN_FORMAT_BANDS=1 and
INKLEBERRY_SMALL_SUFFIX_ADAPTIVE=0. Set HOST to the corresponding
library for each arm. From dec18GainLong repeat this check for each
of before, vector, dots and after:

```bash
PYTHONPATH=test:tools python3 -B tools/compare_small_suffix.py \
  ../dec18ShortAfter/format/long21800/generation.json "$arm/long21800/suffix.json"
```

All 28 generations matched the scalar control on token IDs, prompt
picks and both logit digests. Each rotation excludes its first
request. Six fresh 21,800-token inputs, 512 outputs each. Time
3,066 committed transitions, 1,116 accepted guesses in 1,213
two-position checks and 737 scalar transitions. No decode storage
reads or recorded decode swap. Rates in tok/s, times in ms. Emission
gaps include two-token bursts.

| Arm | Decode | Request min / median / max | Prefill | Check / scalar | Emission p50 / p95 / p99 | Board J/token |
|---|---:|---|---:|---|---|---:|
| Before | 39.402 | 37.951 / 38.819 / 42.734 | 2,092 | 46.344 / 29.306 | 41.30 / 55.97 / 63.43 | 9.237 |
| Vector | 40.498 | 39.219 / 40.047 / 43.712 | 2,087 | 44.990 / 28.676 | 40.00 / 54.75 / 62.22 | 9.542 |
| Combined | 41.323 | 40.304 / 40.526 / 44.429 | 2,082 | 44.063 / 28.152 | 39.04 / 53.75 / 62.02 | 9.419 |
| Return | 39.399 | 37.353 / 39.053 / 42.601 | 2,064 | 46.347 / 29.309 | 40.58 / 57.55 / 66.27 | 9.664 |

**Retain for qualification.** Relative to the mean of the controls
the vector option improved decode 2.79% and combined improved 4.88%.
Both beat both controls on all six fresh requests. Expert uploads
ranged from 455.597 to 455.678 GiB. Maximum sampled board use was
93,354 / 94,880 MiB. Board energy and prefill were inside the control
range. No energy claim. This rotation does not requalify the separate
2,344 tok/s prefill configuration. The 50 tok/s speculative objective
remains open, as do ordinary scalar and code crossover tests. Both
GPUs returned idle at 2 / 26 MiB. Metrics remained active and
inference inactive.

### 18 December · scalar frame preparation crossover

**Question.** Does the gain from vector normalization and named
depth scores persist on ordinary autoregressive decode? Use the
same host and CUDA binaries as the [suffix experiment](#18-december--vector-gain-application-in-small-frame-preparation).
Disable speculation for every arm. One request at a time, original
checkpoint, native NVFP4x4 prompt, FP32 history, no prefix reuse.
The control uses the standard Small host with verification capacity
compiled in. The experiment changes only the host library.

**Reproduction.** Source ca9a0d2. Raw dec18GainSolo/run.sh,
report.sh, code/{before,dots,after} and code/stats.json. Run under
the guarded dec18GainLong environment with reserved GPUs and the
same expert cache and stage workers. From a new campaign directory:

```bash
unset INKLEBERRY_SMALL_SUFFIX_TARGET INKLEBERRY_SMALL_SUFFIX_ADAPTIVE
export TC_OUTPUTS=512 TC_TURNOVER=solo REPEAT=7 SCAN_FORMAT_BANDS=1
export LENGTH=8192 SUITE=corpus
family=code
for arm in before dots after; do
  export OUT="$PWD/$family/$arm" HOST="$RAW/dec18GainHost/base.so"
  if [[ $arm = dots ]]; then export HOST="$RAW/dec18GainHost/dots.so"; fi
  mkdir -p "$family"
  bash tools/benchmark_small_campaign.sh extended
done
PYTHONPATH=test:tools python3 -B tools/benchmark_small_campaign.py \
  compare-solo-crossover --matched "$family"/{before,dots,after}/long$LENGTH/generation.json
```

All arms must additionally match the archived same-panel control
on configuration, generated tokens, both logit digests, tensor-core
prompt picks and remote expert pick counts. Discard one request per
process only for warm metrics. First tokens count toward prefill.
Each warm rate pools six fresh requests and 3,066 transitions.
ITL covers individual tokens, including the first gap after prefill.
Board energy excludes host work. Each crossover uses one process per
arm, so differences between prompts do not measure run-to-run noise.

**Repository, 8,192 inputs.** All 21 generations matched
dec18PolicyScalar/format/long8192. Decode and prefill in tok/s.
Early covers transitions 1–128 and late 129–511.

| Arm | Decode | Request min / median / max | Early / late | Prefill | ITL p50 / p95 / p99 ms | J/token |
|---|---:|---|---|---:|---|---:|
| Before | 27.963 | 26.582 / 27.638 / 30.396 | 27.425 / 28.148 | 913 | 33.62 / 52.79 / 65.25 | 12.07 |
| Combined | 29.048 | 27.578 / 28.700 / 31.628 | 28.503 / 29.234 | 914 | 32.24 / 50.66 / 63.73 | 11.95 |
| Return | 27.738 | 26.162 / 27.563 / 30.297 | 27.251 / 27.904 | 910 | 33.84 / 53.38 / 67.10 | 12.20 |

The combined host beat both controls on all six fresh requests.
Throughput rose 4.30% over their mean, with 1.30–1.70 ms saved per
transition by request. The improvement persisted past transition 128.
First request decode was 29.44 / 30.47 / 29.47 tok/s. Expert uploads
were 455.79–455.80 MiB per transition, with zero warm process storage
reads during decode. Maximum sampled GPU use across arms reached
92,162 / 92,728 MiB. Keep the host option for qualification. The
40 tok/s scalar target still requires cutting around 9.43 ms per
transition on this workload.

**Long, 21,800 inputs.** Repeat with LENGTH=21800 SUITE=dev and
family=long. Raw dec18GainSolo/long. All 21 generations matched
dec18ShortAfter/format/long21800. Same timing boundaries as Code.

| Arm | Decode | Request min / median / max | Early / late | Prefill | ITL p50 / p95 / p99 ms | J/token |
|---|---:|---|---:|---|---|---:|
| Before | 34.705 | 33.355 / 34.494 / 37.006 | 32.967 / 35.327 | 2,091 | 27.76 / 36.65 / 43.53 | 11.26 |
| Combined | 35.962 | 34.709 / 35.594 / 38.748 | 34.342 / 36.538 | 2,091 | 26.74 / 35.59 / 42.31 | 11.06 |
| Return | 34.643 | 33.317 / 34.473 / 37.157 | 33.035 / 35.216 | 2,092 | 27.78 / 36.40 / 43.07 | 11.27 |

Again the combined arm beat both controls on six of six fresh
requests. The aggregate gain was 3.71% versus the control mean.
First request decode was 31.65 / 32.77 / 31.27 tok/s. Warm uploads
were 143.23–143.26 MiB/transition, with zero process storage reads
during decode. Peaks across arms reached 93,358 / 94,880 MiB.
Both boards returned idle at 2 / 26 MiB, metrics active, inference
inactive. The scalar candidate needs to save 2.81 ms/transition
to reach 40 tok/s. On the same prompts the earlier combined suffix
run delivered 41.323 tok/s, 14.91% above this scalar measurement.
The two modes ran in separate experiments. No claim that this
multiplier transfers to other workloads or a faster scalar engine.

### 18 December · reuse peer residency for two-position verification

**Hypothesis.** The striped scalar path already maintains a byte per
expert on publication and eviction. The suffix verifier rebuilt the
same mask by testing 384 keys at each of 48 layers. A CPU 16 screen
on core-1 with 96 entries per layer timed 100 complete sweeps in
each of five rounds. Rebuilding cost 1.176–1.179 ms/sweep. Reading
the published arrays cost about 0.003 ms. That is roughly 2.7% of
one 44 ms check. Only 1,213 of the 1,950 calls per warm rotation
check two positions.

**Change.** DeviceExperts.pair_residency borrows the peer layer's
existing array when live masks are enabled. ifn_small_start_stripes
in test/inkling2_small_cuda_ep.cuh reads it synchronously into pending
slots before returning to the Python owner. Refills start afterwards.
No new cross-thread use or storage. Keep the snapshot loop for
other paired callers. Tests in test/inkling2_small_refill.py cover
mask identity, same-size recycling across layers, close, fallback
and paired retry. No change to Mini, scalar dispatch, kernels, cache
policy or ABI.

**Reproduction.** Raw dec18MaskLong/run.sh, report.sh and
{before,live,after}/long21800/suffix.json. Use the guarded
dec18GainLong environment and the same combined host library
6c8862fed7a6 for all arms, CUDA 42f0a8238d0d and the fixed suffix
proposer 6e501db81807. Only test/inkling2_small_text.py changes
from 44358f472188 to 4f974107138b and back. Run the extended
campaign and compare_small_suffix.py against dec18ShortAfter's
scalar rotation for each arm. Seven requests per process, exclude
the first. Same timing boundaries as the frame gain experiment.

| Arm | Decode tok/s | Request min / median / max | Prefill tok/s | Check / scalar ms | Emission p50 / p95 / p99 ms | Board J/token |
|---|---:|---|---:|---|---|---:|
| Before | 41.492 | 40.149 / 40.863 / 44.895 | 2,079 | 43.850 / 28.090 | 38.80 / 53.52 / 61.86 | 9.31 |
| Live | 42.179 | 41.014 / 41.346 / 45.502 | 2,089 | 42.756 / 28.260 | 37.52 / 52.71 / 61.27 | 9.37 |
| Return | 41.502 | 40.400 / 40.897 / 44.668 | 2,091 | 43.829 / 28.102 | 38.91 / 53.46 / 61.50 | 9.45 |

**Retain in the qualification driver.** All 21 generations matched
scalar tokens, both logit digests and prompt picks. Every warm
rotation accepted 1,116 of 1,213 proposals. Across 3,066 committed
transitions, throughput rose 1.64% over the control mean. Live won
six of six against both controls. Mean checks saved 1.084 ms and
scalar fallbacks cost 0.164 ms more. Expert uploads were 455.63–455.71
GiB with zero warm process storage reads and no recorded decode
swap. Maximum sampled MiB per GPU 93,354 / 94,880. One crossover
does not establish an energy or tail-latency win. The 50 tok/s
goal requires a further 3.71 ms per committed token on this panel.
Both devices returned idle, metrics active, inference inactive.

### 18 December · parallel query clipping for temporal checks

**Selection.** The [suffix traces](../inkling2-small-profiling.md#two-position-lookup-verification--18-december-2026)
showed 1.27 ms per long check in a two-block query clip. The BF16
projection kernels already use B=2. Check for an exposed peer gate
before attempting to combine its three matrix slices. In
dec18SuffixTrace/gateReturn.py group the two B=2 1,536-block BF16
projections and one 55,680-byte gate D2H per layer in launch order
on the device timeline. Identify the owner by the GPU opposite the
copy. The peer copy finished before the owner's query projection in
10,223/10,224 long and 3,408/3,408 repository layers. Median lead
7.75 and 8.07 microseconds respectively. This leaves the subsequent
owner H2D and event handling in place. Skip a gate rewrite.

**Hypothesis.** Reuse the scalar head-parallel clipping kernel for
two adjacent positions, preserving the serial FP32 sum inside each
head. Give each position its own z plane, absolute position, query
and relative vector. Both use the same clipping coefficients.
No new allocations. The existing dispatch selects the same tiling
and score path as before. Only the private Small test build enables
IFN_SMALL_SUFFIX_CLIP alongside IFN_SMALL_DECODE_CLIP.

**Reproduction.** In dec18ClipBuild, add -DIFN_SMALL_SUFFIX_CLIP to
the dec18ShortScores/{candidate,values}.sh commands, using the
updated test/inkling2_small_cuda_attention.cu. Build and verify with
the same CUDA 13.5 toolchain, sm_120a, --fmad=false. SHA-256 prefixes
9855065db9f5 (operator) and f59351629f34 (shared object).
dec18ClipQA/run.sh uses the guarded dec18MaskLong live recipe in
all arms, changing only CUDA from 42f0a8238d0d to f59351629f34
and back. Compare each arm with dec18GainSolo/long/dots/long21800
using compare_small_suffix.py. report.sh reads the three reports.
The earlier dec18ClipLong harness truncated a Python summary loop
before generation. No rates from that attempt.

Both operators matched the scalar attention oracle byte for byte
over 14 endpoints × local and full attention, three warm-ups and
12 measured iterations. Weight the median event times by 40 local
and eight global layers for one pair. This excludes projections,
expert traffic and the vocabulary head.

| End | Control ms | Candidate ms |
|---:|---:|---:|
| 8,192 | 11.321 | 11.321 |
| 8,193 | 4.235 | 3.163 |
| 21,800 | 7.070 | 5.947 |
| 32,768 | 14.114 | 13.013 |

**Long rotation.** Seven fresh 21,800-token inputs per arm, 512
outputs each. Exclude the process startup request and count 3,066
committed transitions. Intervals end at publication, which can
release two tokens at once. Power is combined board energy during
decode divided by the summed decode intervals.

| Arm | Decode tok/s | Request min / median / max | Prefill tok/s | Check ms | Emission p50 / p95 / p99 ms | W | J/token |
|---|---:|---|---:|---:|---|---:|---:|
| Before | 42.513 | 41.288 / 41.817 / 46.160 | 2,090 | 42.384 | 37.46 / 52.10 / 59.94 | 392 | 9.226 |
| Two planes | 43.292 | 41.885 / 42.795 / 46.488 | 2,085 | 41.260 | 36.33 / 51.17 / 58.80 | 401 | 9.260 |
| Return | 42.542 | 41.284 / 41.900 / 45.889 | 2,085 | 42.347 | 37.45 / 51.88 / 60.08 | 397 | 9.326 |

**Retain for qualification.** The candidate led both controls on
all six prompts. Throughput rose 1.80% over the control mean.
Checks saved 1.105 ms on average, close to the estimated 1.122.
Scalar fallbacks cost an extra 0.092 ms. The combined saving was
0.415 ms per transition. At 43.29 tok/s another 3.10 ms per token
is needed for 50. The 1,116 accepted of 1,213 attempts represent one
prompt mix. Do not extrapolate to repository code or independent
requests. This crossover cannot establish sustained energy or
tail-latency gains.

All 21 generations matched scalar IDs, prefill and continuation
logit hashes and prompt picks. The three arms also matched every
proposal and commit (extra.py). Cold decode was 40.09 / 40.97 /
39.90 tok/s. Warm uploads 455.62–455.70 GiB, zero warm process
storage read bytes and no recorded swap. Peak sampled GPU MiB
93,354 / 94,880 throughout. dec18ClipCheck ran compute-sanitizer
memcheck and initcheck filtered to ifn_small_clip_one on the
operator binary. Both reported zero errors. The earlier helper in
dec18ClipSan lacked its shell guard and never launched sanitizer.
Both devices returned idle at 2 / 26 MiB, metrics active and
inference inactive.

**Follow-up screen only.** dec18ClipShort enabled two-row tiling
from the 1,024-key window, adding a 1,023 endpoint to the operator
fixture. The before / short / after operator logs in dec18ClipSan
passed byte comparison. At endpoints 1,024, 4,096 and 8,192 the
layer-weighted estimates in ms were 5.603 / 1.916 / 5.603,
8.045 / 2.380 / 8.061 and 11.305 / 3.146 / 11.306. At 8,193
both paths already tile. This scratch change needs short-prompt
generation and prefill-tail controls. It is absent from the table's
CUDA binaries and the checked-in dispatch.

### 18 December · two-position dispatch at the local window

**Hypothesis.** The old attention threshold came from prompt
processing. At 2,050–2,177 keys, a suffix check still launched
the direct kernel even though both temporal score rows can reuse
a key tile. The preceding operator screen at 1,024 and 4,096
suggests saving about 4–6 ms per two-position check. On the fixed
scalar outputs, lookup replay predicted 288 such checks, 268 hits,
20 rejected guesses and 206 scalar calls in 762 transitions.
Saving 4 ms on each check at unchanged fallback cost would move
the first control from 38.14 to about 40.47 tok/s.

**Implementation.** IFN_SMALL_SUFFIX_WINDOW uses the tiled path
for two adjacent queries when the local end reaches 1,024. The
original longer-context condition remains in force. No new kernel,
weight, scratch or reduction change. Independent sequences still
pass a single row per call. Leave the untiled build available.
The attention probe adds 1,023 to the existing 1,024 and 1,025
boundary fixtures. The 2,050-token campaign uses one 4,096-row
prefill window with --prompt-last. Four 512-row attention chunks
leave two rows. That tail and each two-position decode check
exercise the new dispatch. Compare the prefill logit digest as
well as the full generation.

**Reproduction.** Start from 19f0238. Build dec18WindowBuild using
dec18ClipBuild/{candidate,values}.sh with -DIFN_SMALL_SUFFIX_WINDOW
added. Operator SHA-256 prefix 2a636925b4ed and shared object
4f88e19d7d8e. Compare against f59351629f34. Keep decoder host
6c8862fed7a6 and suffix proposer 6e501db81807. Raw dec18WindowQA
contains run.sh, report.py, candidate.log, each launch command and
the four arms. The guarded dec18ClipQA environment changes to
LENGTH=2050 TC_OUTPUTS=128 SUITE=dev TC_TURNOVER=solo REPEAT=7.
Unset INKLEBERRY_SMALL_SUFFIX_TARGET for scalar alone. Use fixed
suffix lookup for before, live and after. Only live changes CUDA.

```bash
bash tools/benchmark_small_campaign.sh extended
# After all four arms, from dec18WindowQA
for arm in before live after; do
  PYTHONPATH=test:tools python3 -B tools/compare_small_suffix.py \
    scalar/long2050/generation.json "$arm/long2050/suffix.json"
done
python3 -B report.py
```

C warms each process. Time the fresh English, TypeScript, JSON,
math, legal and extraction prompts. This reuses the established
rotation and is development evidence. Count 127 committed tokens
per request after the first prediction. Emission intervals measure
time between groups, which may contain two tokens.

| Arm | Decode tok/s | Request min / median / max | Mean check ms | Gap p50 / p95 / p99 ms | Prefill tok/s | Mean TTFT / complete s | W | J/token |
|---|---:|---|---:|---|---:|---|---:|---:|
| Scalar | 35.487 | 33.369 / 35.472 / 39.238 | — | 26.91 / 38.64 / 45.63 | 350.50 | 5.849 / 9.428 | 347 | 9.788 |
| Before | 38.136 | 37.237 / 38.132 / 39.538 | 49.281 | 40.64 / 62.72 / 72.83 | 349.98 | 5.857 / 9.188 | 349 | 9.143 |
| Window | 42.024 | 40.520 / 41.780 / 44.099 | 43.030 | 35.50 / 55.72 / 69.92 | 350.89 | 5.842 / 8.864 | 364 | 8.673 |
| Return | 37.801 | 36.751 / 37.613 / 38.986 | 49.650 | 41.16 / 63.86 / 72.23 | 349.39 | 5.867 / 9.227 | 352 | 9.313 |

**Retain for qualification.** All six warm inputs beat both controls.
The pooled rate improved 10.68% over the control mean and 18.42%
over scalar. Mean checks saved 6.44 ms. Average prefill plus decode
fell 3.73% against the two controls. The p99 gap remained 53% higher
than scalar. Combined board power rose while measured joules per
committed transition fell. These rates are native driver timings,
excluding process initialization and network delivery. The 21,800
case already used tiling. This change cannot explain any gain there.

All 28 generations matched the scalar predictions, logit digests
and prompt picks, including the first prediction after the two-row
tail. Each suffix arm matched all proposals and retained counts
across the rotation, including all 20 warm rejections. Fresh
uploads totaled 185.13 GiB per speculative arm versus 180.13 GiB
scalar. No warm process storage reads during decode or reported
swap. Peak samples across all arms reached 91,618 / 91,756 MiB.
The smaller peak samples in the window arm cannot establish
a memory saving. Startup request decode was 32.82 / 36.62 /
40.64 / 36.51 tok/s in table order.

dec18WindowCheck/run.sh ran compute-sanitizer memcheck and
initcheck on the operator probe with filters for ifn_small_clip_one,
ifn_small_decode_scores and ifn_small_pipeline_values. Both reported
zero errors. All 30 local and full attention fixtures passed the
byte comparison. Both GPUs returned to 2 / 26 MiB. Metrics stayed
active and inference inactive.

### 18 December · share the output head during verification

**Hypothesis.** In dec18SuffixTrace/Long/long21800.sqlite the 213
B=2 vocabulary launches (50,015 blocks) took 239 ms, 1.12 ms per
check, about the same as the scalar head. With one matrix read split
evenly between the two cards the ideal kernel saving is 0.56 ms per
call. At 1,950 calls per 3,066 committed transitions, perfect scaling
of just this operation could take 43.29 to about 43.95 tok/s. Each
half still needs submission, input and readback. The changed expert
cache placement can also affect prompt and decode times.

**Experiment.** Extend the private scalar split projection to one or
two consecutive positions. Each GPU submits the same BF16 kernel
over its own contiguous vocabulary partition. Each warp still consumes
one entire dot product in the existing order. Restore the full row
stride on readback before softcap, greedy selection, commit and
digest. Preserve the existing drains and reject unsupported counts
before allocation. One worker owns both devices. Keep the existing
full head as default and the scalar entry point intact. No new
buffers beyond the pre-existing four-row output capacities.
The split transfers 100,026 BF16 rows of 4,608 columns to GPU 1
at initialization instead of storing those rows on GPU 0.

**Reproduction.** Base eda54c5. Rebuild with dec18WindowBuild/values.sh
in dec18VerifyHead. Shared object SHA-256 prefix 8510d8639c2a;
same host, proposer and C++ flags as the window study.
dec18VerifyHeadLong/run.sh uses the guarded long recipe with
TC_OUTPUTS=512 LENGTH=21800 REPEAT=7. All arms use the same
CUDA binary. Test the split scalar build first. Then run the fixed
suffix proposer with SPLIT_HEAD=0, 1, 0. After the dual UUID checks,
test/inkling2_small_cuda_head.py compares both rows byte for byte
with independent full projections, including error handling and
scalar reuse. Its plain, compute-sanitizer memcheck and initcheck
runs passed. Launch and check from the campaign directory.

```bash
bash tools/benchmark_small_campaign.sh extended
export PYTHONPATH=test:tools
base=../dec18GainSolo/long/dots/long21800/generation.json
split=scalar/long21800/generation.json
python3 -B tools/benchmark_small_campaign.py compare-solo-window --split-head "$base" "$split"
for arm in before live after; do
  ref=$base
  if [ "$arm" = live ]; then ref=$split; fi
  python3 -B tools/compare_small_suffix.py "$ref" "$arm/long21800/suffix.json"
done
python3 -B report.py
```

Use the archived dec18VerifyHeadLong/split.patch (SHA-256 prefix
14951733f01d) on eda54c5 to reproduce the experiment. After the
warm-up, each process handled the same six fresh 21,800-token
prompts with 512 outputs. Pool 3,066 committed transitions.

| Arm | Decode tok/s | Request min / median / max | Mean check / fallback ms | Gap p50 / p95 / p99 ms | Mean TTFT / complete s | W | J/token |
|---|---:|---|---|---|---|---:|---:|
| Split scalar | 36.760 | 35.177 / 36.405 / 39.345 | — | 26.16 / 34.76 / 41.47 | 10.416 / 24.317 | 395 | 10.754 |
| Full | 43.310 | 41.639 / 42.934 / 47.044 | 41.162 / 28.308 | 36.25 / 51.61 / 58.81 | 10.562 / 22.361 | 401 | 9.259 |
| Split | 43.622 | 41.616 / 43.002 / 47.521 | 41.065 / 27.780 | 35.81 / 51.13 / 60.89 | 10.442 / 22.156 | 402 | 9.213 |
| Full return | 43.354 | 42.102 / 42.850 / 46.486 | 41.210 / 28.132 | 36.43 / 50.83 / 58.47 | 10.404 / 22.191 | 401 | 9.260 |

**Reject the temporal split.** The rate gain over the control mean
was 0.67%. Fallback saved 0.44 ms, but verification saved only
0.12 ms. The candidate beat both controls on four of six prompts.
JSON lost 0.62 ms per token against the control mean. The split
increased measured p99 and saved only 35 ms per request against
the return control including prefill. The earlier opt-in scalar
split remains available. Its 36.76 tok/s here was a single run
against an archived reference, without contemporary full-head
scalar controls.

All 28 generations matched scalar IDs, logit digests and prompt
picks. Each suffix arm accepted the same 1,116 / 1,213 warm
proposals. Prefill in table order measured 2,093 / 2,064 / 2,088 /
2,095 tok/s. Warm decode uploads changed from 239.65 / 216.00 GiB
to 229.12 / 226.06 GiB across GPUs 0 / 1. No fresh decode process
storage reads or recorded swaps. Peak samples 93,356 / 94,880 MiB.
Both boards returned to 2 / 26 MiB at handoff. Metrics active,
inference inactive.

### 18 December · only draft an unambiguous continuation

**Hypothesis.** The previous four-ID policy always used the newest
matching context. The [aligned suffix trace](../inkling2-small-profiling.md#two-position-lookup-verification--18-december-2026)
found substantial extra transfers on rejection. Prefer a longer
match when present, allow shorter matches to improve coverage and
abstain when equally long matches disagree. Keep the two-position
verifier, exact acceptance rule, rollback and scalar fallback.

**Selection replay.** For every anchor, search the last 8,192
committed IDs for earlier instances of the current suffix. Count
matches up to 16 IDs, starting at two. Use only the longest matches,
including overlapping occurrences whose continuation has already
been committed. Return no proposal if their next IDs differ. No
draft input comes from future output or from the previous request.
The verifier still reserves the last single transition for scalar
decode. Proposals depend only on this history. Disable adaptive
gating when testing this policy.

The following counts are offline predictions from
dec18VerifyHeadLong/search.py and search.log on six warm inputs
per family. Each cell gives hits / rejects / uncovered transitions.
A hit consumes two transitions, a rejection one and a fallback one.
One fewer rejection can therefore also change future opportunities.

| Input / output | Newest four | Longest 2–16, newest tie | Longest 2–16, unanimous tie |
|---|---|---|---|
| Long 21,800 / 512 | 1,116 / 97 / 737 | 1,300 / 155 / 311 | 1,288 / 73 / 417 |
| Repository 8,192 / 512 | 659 / 229 / 1,519 | 907 / 535 / 717 | 813 / 254 / 1,186 |
| Short 2,050 / 128 | 268 / 20 / 206 | 312 / 33 / 105 | 312 / 2 / 136 |

At 41.14 ms per check and 11.50 s for the 417 uncovered scalar
positions, the long replay suggests 45.4 tok/s. The 50 tok/s
goal requires checks under 36.61 ms at that fallback cost.
Costs can change with the selected positions and residency.
On repository code the acceptance fraction changes little and
absolute rejections rise. Measure each separately.

**Reproduction.** Start from 5e3e5c9 with the consensus patch.
Compile test/inkling2_small_suffix.c in dec18Consensus with
cc -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared -o suffix.so
(SHA-256 prefix a14783654d3f). check.sh selects the new native
function in the replay entry point and uses ASan and UBSan.
An independent Python forward index searches suffix lengths in
descending order. All 8,043 predictions agreed, including warm-ups
and positions inside accepted pairs across the three panels.
The unit fixtures also check conflicting ties, zero as a valid
token, longer matches after conflicts, window expiry, rejection
and recovery. The policy label is suffix2-16-consensus-v1.

In dec18ConsensusLong and dec18ConsensusCode use run.sh with
the guarded window recipe, CUDA 4f88e19d7d8e, host 6c8862fed7a6
and the full head on GPU 0. The long driver copy still contained
the inactive experimental split binding. SPLIT_HEAD=0 throughout
and the CUDA build predates that scratch change. The repository
driver uses the checked-in full-head path. Run separate processes
for before, live and after with fresh OUT each time. Use 0 / 1 / 0
for INKLEBERRY_SMALL_SUFFIX_CONSENSUS with adaptive gating off,
and the same suffix.so for all arms.

```bash
export TC_OUTPUTS=512 TC_TURNOVER=solo REPEAT=7 SPLIT_HEAD=0
export INKLEBERRY_SMALL_SUFFIX_TARGET=$PWD/../dec18Consensus/suffix.so
export INKLEBERRY_SMALL_SUFFIX_ADAPTIVE=0
export SUITE=dev LENGTH=21800
family=long
# Repository rotation uses SUITE=corpus LENGTH=8192 and family=code
bash tools/benchmark_small_campaign.sh extended
PYTHONPATH=test:tools python3 -B tools/compare_small_suffix.py \
  "../dec18GainSolo/$family/dots/long$LENGTH/generation.json" \
  "$OUT/long$LENGTH/suffix.json"
```

**Long results.** One process per arm, C startup excluded. Pool
3,066 committed transitions after first predictions on six fresh
requests. Gap statistics count publication intervals. TTFT and
completion are mean native request times.

| Long | Decode tok/s | Request min / median / max | Mean check / fallback ms | Gap p50 / p95 / p99 ms | Mean TTFT / complete s | W | J/token |
|---|---:|---|---|---|---|---:|---:|
| Four | 43.438 | 42.095 / 42.849 / 46.921 | 41.139 / 28.062 | 36.31 / 50.53 / 58.32 | 10.393 / 22.156 | 401 | 9.231 |
| Consensus | 45.234 | 43.026 / 45.060 / 48.115 | 41.353 / 27.575 | 37.87 / 52.31 / 60.19 | 10.436 / 21.732 | 403 | 8.902 |
| Four return | 43.283 | 42.010 / 42.664 / 46.677 | 41.245 / 28.229 | 36.45 / 50.85 / 58.60 | 10.435 / 22.241 | 400 | 9.240 |

Consensus delivered 4.32% more committed tokens/s than the control
mean and beat both controls on six of six inputs. It issued 148 more
checks and 320 fewer scalar calls. Check duration rose slightly.
Warm decode shrank from 70.71 to 67.78 s. At proposal-aligned
positions, hits saved 18.82 s versus the archived scalar and
rejections cost 1.34 s. Even choosing the cheaper measured path
at each existing check boundary in hindsight gives 46.18 tok/s
at fixed costs. Reaching 50 here requires faster execution or
different proposal boundaries.

The speedup came with a 1.73 ms increase in p99 publication gap.
Expert traffic rose from 455.67 to 458.02 GiB. Prefill in table
order was 2,098 / 2,089 / 2,089 tok/s. Cold decode was 40.81 /
41.91 / 40.78. Peak samples 93,352 / 94,880 MiB. No recorded
swap or warm decode process storage reads. All 21 generations
matched scalar outputs, prompt picks and both logit digests.
The offline hit and rollback counts matched actual events.

**Repository results.** Same timing and ownership. Independent
processes with 8,192 input tokens and 512 outputs on each request.

| Repository | Decode tok/s | Request min / median / max | Mean check / fallback ms | Gap p50 / p95 / p99 ms | Mean TTFT / complete s | W | J/token |
|---|---:|---|---|---|---|---:|---:|
| Four | 30.315 | 28.272 / 29.685 / 34.100 | 54.680 / 34.617 | 38.11 / 69.87 / 90.71 | 8.970 / 25.826 | 340 | 11.206 |
| Consensus | 31.234 | 27.881 / 31.415 / 34.616 | 54.313 / 33.903 | 41.33 / 70.29 / 92.98 | 8.967 / 25.327 | 343 | 10.982 |
| Four return | 30.438 | 28.302 / 29.872 / 34.033 | 54.481 / 34.463 | 38.11 / 69.19 / 89.81 | 8.988 / 25.776 | 345 | 11.339 |

The pooled gain was 2.82%. Five of six requests beat both controls.
The first documentation input fell from 28.27–28.30 to 27.88 tok/s.
Consensus hit 813 times in 1,067 checks. Accepted checks saved
12.47 s relative to aligned scalar positions, rejected ones cost
5.21 s. Even selecting measured scalar intervals in hindsight at
the same boundaries gives only 32.96 tok/s. Warm decode moved
1,480.39 GiB against 1,480.78 and 1,480.80 GiB in controls.
Prefill was 913 / 914 / 911 tok/s. Cold decode was 34.05 / 33.91 /
34.11 tok/s. All 21 generations matched the scalar controls and
proposal replay. Peak sampled GPU MiB 92,162 / 92,726, no measured
swap or warm decode process storage reads. Both GPUs idle at
2 / 26 MiB afterwards, metrics active and inference inactive.

**Retain as an opt-in Small qualification policy.** Keep the
original fixed proposer and scalar controls. Both panels showed
higher throughput and higher p99 gaps. Improvement depends on
prompt repetition, and these development panels informed the
choice of policy. The 50 tok/s objective remains open. Address
the cost per useful position before further policy tuning.

### 18 December · parallel preparation for consecutive verification rows

**Hypothesis.** Two consecutive positions in one history can prepare
their row inputs concurrently within a layer. They must still respect
causal attention, convolution and the accept/reject boundary. Reuse
the independent pair's OpenMP loops in ifn_small_layer_window and join
before each device callback. Leave the callback sequence, expert order,
suffix policy, scalar decode and Mini unchanged. Use two workers within
the existing eight-thread limit. No additional device buffers.

**Recipe.** From 619b2bb plus this experiment, repeat the consensus
rotation above with INKLEBERRY_SMALL_SUFFIX_CONSENSUS=1 throughout.
Use the named row dots and vector gain build from dec18GainHost
(dots.so 6c8862fed7a6) on either side of the same host build with
-DIFN_SMALL_VERIFY_ROWS (dec18Temporal/host.sh, layerhost.so
2f262d7633bb). Keep the window CUDA binary 4f88e19d7d8e and suffix
library a14783654d3f. Run bash tools/benchmark_small_campaign.sh
extended for each arm. Raw commands, logs, comparisons and report.py
in dec18TemporalLong and dec18TemporalCode. One cold request then
six different warm prompts per arm, each generating 512 IDs. Exclude
the first ID from decode. Gaps measure emission events, including
the time to verify a pair that may deliver two tokens together.

| Long 21,800 | Pooled tok/s | Request min / median / max | Mean check / fallback ms | Gap p50 / p95 / p99 ms | Mean TTFT / complete s | GPU J/token |
|---|---:|---|---|---|---|---:|
| Serial | 45.008 | 42.936 / 44.938 / 48.009 | 41.566 / 27.699 | 38.15 / 52.17 / 60.02 | 10.48 / 21.83 | 8.714 |
| Parallel | 45.892 | 44.039 / 45.667 / 48.998 | 40.596 / 27.715 | 37.37 / 50.93 / 58.16 | 10.43 / 21.57 | 8.832 |
| Serial return | 44.756 | 42.982 / 44.555 / 48.470 | 41.830 / 27.755 | 38.11 / 52.86 / 62.48 | 10.58 / 21.99 | 8.940 |

All six warm inputs beat both controls (+2.25% pooled against
their midpoint). CPU utilization across the job was 218 / 222 / 217%.
Checks accepted 1,288 of 1,361 proposals. Expert uploads during warm
decode stayed within 458.08–458.17 GiB. Peak sampled GPU memory
93,354 / 94,880 MiB. Prefill 2,081 / 2,090 / 2,061 tok/s and cold
decode 42.04 / 43.18 / 42.24 tok/s. No clear energy advantage.

| Repository 8,192 | Pooled tok/s | Request min / median / max | Mean check / fallback ms | Gap p50 / p95 / p99 ms | Mean TTFT / complete s | GPU J/token |
|---|---:|---|---|---|---|---:|
| Serial | 31.025 | 27.164 / 31.375 / 34.728 | 54.587 / 34.215 | 41.58 / 70.70 / 92.59 | 9.02 / 25.49 | 10.952 |
| Parallel | 31.678 | 28.166 / 31.986 / 35.058 | 52.921 / 33.995 | 40.56 / 69.32 / 91.76 | 8.96 / 25.09 | 10.932 |
| Serial return | 30.870 | 27.889 / 30.958 / 34.531 | 55.014 / 34.249 | 41.57 / 71.96 / 93.78 | 9.00 / 25.56 | 11.137 |

All six warm repository inputs beat both controls (+2.36% against
their midpoint). CPU utilization 338 / 345 / 340%. Checks accepted
813 of 1,067 proposals. Warm decode uploaded 1,480.42–1,480.47 GiB,
3.23 times the long panel's traffic for the same 3,066 useful
transitions. Peak sampled GPU memory 92,158 / 92,726 MiB. Prefill
908 / 914 / 910 tok/s and cold decode 33.40 / 35.35 / 34.74 tok/s.

**Decision.** Retain as an opt-in Small experiment. All 42 runs
passed scalar comparison and replay. Within each panel all three
arms agreed on token IDs, logit hashes, prefill logit hashes, TC
picks and suffix events. No reported swap or warm decode process
storage reads. Both GPUs returned to idle at 2 / 26 MiB, metrics
active and inference inactive. One rotation per panel establishes
a development result. The remaining gap to 50 tok/s on long inputs
requires checks around 36.57 ms at the observed fallback cost.

### 18 December · staging worker placement and owner placement

**Hypothesis.** Two simultaneous staged uploads may compete in the
same L3 domains. Replay the original 511-step [scalar copy
schedule](#how-much-does-pinned-backing-recover-at-fixed-misses)
with different placements, leaving the number of threads, slots,
expert order and transfer sizes fixed. core-1 exposes eight shared
L3 groups of eight physical cores each. CPU 0–7 share the first
group, 8–15 the next, through 56–63. No SMT siblings used here.

At 9e40356, dec18Layout/run.sh builds scratch variants of
test/inkling2_small_link_replay.c with GCC -O3, CUDA 13.5 and
the original decode stage. Keep the fixture's byte readbacks.
Time only staged mode, twice. Run each executable under taskset
-c 16,17 with stdin from dec17LinkReplay/{Code,Long}.txt. Use
tools/analyze_small_link.py summarize with two rounds and one
mode (layout.py). PYTHONPATH=tools python3 -B report.py checks
9,492 code and 3,478 long visits per round. Each value below is
the average of two summed active-owner spans divided by 511.
These timings exclude model execution.

| Worker CPUs for GPU 0 / GPU 1 | Code ms | Long ms |
|---|---:|---:|
| 4,12,28,36,44,52,60 / 5,13,29,37,45,53,61 | 11.046 | 3.203 |
| 4,5,12,13,28,29,30 / 36,37,44,45,52,53,60 | 11.560 | 3.551 |
| 4,5,12,13,28,29,36 / 2,3,10,11,26,27,37 | 11.700 | 3.345 |
| 4,5,12,13,28,29,36 / 37,44,45,52,53,60,61 | 11.150 | 3.269 |
| First placement again | 10.573 | 3.191 |

**Keep the spread workers.** The balanced four-group variant
improved simultaneous bandwidth on long input (58.65–59.89 GiB/s)
but lost on one-card transfers (44.28–44.89 GiB/s versus
45.88–46.42). No alternative reduced overall time on either trace.

**Control the submitting threads too.** dec18LayoutOwners/run.sh
reuses spread (SHA-256 prefix 94bf08f821be). Change only taskset
between 6,7 and 16,17 in ABBA order. The former shares an L3
domain with workers 4,5. The latter uses the domain reserved for
inference owners (16–23). Four measurements per mask.

| Schedule | Owner mask | ms/step range | Simultaneous GiB/s range |
|---|---|---:|---:|
| Code | 6,7 | 11.388–11.736 | 45.82–47.35 |
| Code | 16,17 | 10.809–10.908 | 53.56–54.16 |
| Long | 6,7 | 3.320–3.400 | 46.98–48.33 |
| Long | 16,17 | 3.303–3.370 | 52.31–54.35 |

Use 16,17 for future transfer replays approximating this driver.
The earlier 46 GiB/s figure understates simultaneous service with
separate owner placement. Changing the mask also changes physical
cores, so the test cannot isolate L3 effects. The inference runs
already separate the domains. No inference speedup claimed. Both
sessions returned to 2 / 26 MiB idle, metrics active, inference off.

### 18 December · how much time can wider consensus checks replace?

**Question.** Can a longer suffix draft reach 50 committed tok/s
without requiring a speedup on unrelated positions? The earlier
four-ID replay used scalar fallback everywhere outside a four-row
check. Instead retain the measured two-position consensus schedule
whenever the draft runs out of evidence or the output tail is short.

**Replay only.** At 9e40356 plus tools/analyze_small_consensus_width.py,
use the existing scalar oracle and the parallel verification arm.
For each eligible boundary propose one ID at a time using longest
unanimous suffixes of length 2–16 within 8,192 IDs. Include earlier
tentative guesses in that window. Require all W−1 guesses before
selecting width W. Selection cannot inspect future target IDs. Stop
scoring at the first incorrect token and count one target correction
or bonus. No extra MTP head. No inference or speedup measured here.

If the first guess fails the two-row control also advances one.
If the second fails, it advances two including the correction.
When both match, the committed prefix entering the next pair
equals the tentative prefix. Repeat until rejection or completion.
This allows the replay to charge whole observed pair intervals
even on rejection. Validate the pair proposals and boundaries,
scalar identities and complete time partition before pricing.
Raw dec18Wider/run.sh and Long.json, Code.json. From that directory:

```bash
export PYTHONPATH=test:tools
python3 -B tools/analyze_small_consensus_width.py \
  ../dec18GainSolo/long/dots/long21800/generation.json \
  ../dec18TemporalLong/live/long21800/suffix.json
python3 -B tools/analyze_small_consensus_width.py \
  ../dec18GainSolo/code/dots/long8192/generation.json \
  ../dec18TemporalCode/live/long8192/suffix.json
```

Exclude warm-up and pool 3,066 transitions in each family. Divide
the wall time of replaced pairs by wider calls for the tie column.
For 50 tok/s, divide (61.32 seconds minus unchanged time) by calls.
Each budget includes proposing, verification and rollback.

| Input | W | Calls | Advance counts, 1 through W | Replaced pairs | Unchanged s | Tie ms | 50 tok/s ms |
|---|---:|---:|---|---:|---:|---:|---:|
| Long | 4 | 653 | 73 / 0 / 0 / 580 | 1,233 | 16.279 | 77.38 | 68.98 |
| Long | 8 | 324 | 71 / 0 / 0 / 0 / 0 / 0 / 0 / 253 | 1,083 | 22.095 | 138.00 | 121.06 |
| Repository | 4 | 591 | 184 / 98 / 44 / 265 | 900 | 48.802 | 81.19 | 21.18 |
| Repository | 8 | 407 | 159 / 79 / 31 / 20 / 18 / 15 / 8 / 77 | 779 | 55.344 | 101.82 | 14.68 |

**Decision for review.** Four positions are the first useful
candidate on repetitive long prompts. The budget permits 28.38 ms
above the 40.60 ms mean for all two-position checks. The replaced
subset itself cost 50.529 seconds. On repository inputs even a
21.18 ms four-position check would be needed to reach 50, below
the observed 34.00 ms scalar fallback. The long panel's all-or-
first-rejection pattern makes it an optimistic case. In the six
long outputs only 47–65 distinct token IDs appeared per 512 IDs,
versus 107–262 for repository code. Require separate qualification
on fresh tasks. A wider verifier can cause additional expert misses
and longer emission gaps. This analysis holds remaining times fixed
and makes no assumptions about routes after an incorrect guess.
Keep the measured two-row path until a wider verifier demonstrates
causal convolution, KV and rollback equivalence and a live win.

### 18 December · native four-position suffix verification

**Hypothesis.** Under the [consensus replay](#18-december--how-much-time-can-wider-consensus-checks-replace)
the long panel allows 68.98 ms per four-row check for 50 tok/s,
including rejected drafts. Test this on one real history, with 48
layers of joint attention, four-way routing and a single output head
call. Keep scalar and pair fallback. No model or public API change.

**Implementation.** Starting at 431adf6, enable
INKLEBERRY_SMALL_SUFFIX_QUAD=1 with the consensus policy. Extend
the tentative prefix only while the longest matches agree. Score
four consecutive inputs together when three proposals are available
and at least four transitions remain. Fall back to the original pair
on an incomplete draft, scalar on no proposal or the last transition.
Restore both stages and host cursor to the verified prefix. Publish
only retained logits. Count all evaluated inputs at the stage boundary,
including discarded rows. This uses the existing six convolution
slots (three retained lags plus at most three rejected positions)
and distinct KV slots through 32,768 positions.

An initial attempt to apply two expert callbacks after four attention
rows failed the convolution cursor check at dec18QuadLong. Keep the
check. Submit all 32 picks to the existing striped expert waves.
Protect the union of selected slots and scatter original positions
before the owner's ordered reduction and one four-row convolution.
The compact build needs 16 additional activation rows of 2,304
floats per GPU (144 KiB). The first completed generation in
dec18QuadJoint then failed the old two-row handoff accounting.
Neither attempt contributes timings.

**Reproduction.** Use the [parallel preparation](#18-december--parallel-preparation-for-consecutive-verification-rows)
build plus the four-row grouped entry in test/inkling2_small_text.c.
dec18QuadHost/host.sh builds layerhost.so (8f1d2281cc34 prefix). Use
dec18WindowBuild/values.sh with -DIFN_SMALL_SUFFIX_QUAD in every
new CUDA build. Keep FP32 history, original weights, NVFP4x4 prompt
and exact decode arithmetic. dev with LENGTH=21800, REPEAT=7,
TC_OUTPUTS=512 and TC_TURNOVER=solo. Under the campaign root
use each arm's run.sh in isolation, then from its working directory:

```bash
PYTHONPATH=test:tools python3 -B tools/compare_small_quad.py \
  ../dec18GainSolo/long/dots/long21800/generation.json \
  ../dec18TemporalLong/live/long21800/suffix.json live/long21800/suffix.json
```

Compare every token, prefill and generated-logit SHA-256, prompt pick
counts, checkpoint and input identity. Replay every draft independently
and check advancement including corrections. Count 3,066 committed
transitions across six warm inputs, excluding the first token of each.
Emission gaps measure whole bursts. Do not divide a four-token gap
by four to represent interactive latency.

**One rotation per arm on two RTX PRO 6000 Blackwell cards.**
All 21 full generations passed exact scalar comparisons and event
replay. Warm counts in every arm matched the prediction of 653
four-row calls (580 full accepts, 73 first-token corrections),
128 two-row accepts and 417 scalar steps. Zero warm process storage
reads or reported swap. Each arm ran with the existing GPU and host
memory guards. Other CPU work appeared during the last two arms.
These observations cannot establish a controlled speedup.

| Raw arm | CUDA SHA prefix | Mean four-row ms | Cold decode | Pooled warm tok/s | Request min / median / max | Prefill tok/s | Gap p50 / p95 / p99 ms | GPU J/token | Expert GiB |
|---|---|---:|---:|---:|---|---:|---|---:|---:|
| dec18QuadFirst | e647ae139658 | 219.97 | 18.65 | 19.16 | 18.04 / 19.16 / 20.33 | 2,087 | 206 / 236 / 252 | 13.63 | 501.84 |
| dec18QuadGateLong | fc485f60e667 | 113.84 | 36.45 | 33.26 | 28.68 / 33.58 / 37.39 | 1,757 | 90 / 145 / 172 | 9.71 | 501.68 |
| dec18QuadBothLong | a1a96541e042 | 93.03 | 41.96 | 38.78 | 33.48 / 39.37 / 42.38 | 1,544 | 67 / 124 / 150 | 8.68 | 501.66 |

The first build selects the staged prompt gate path for four rows.
One full traversal needs 48 × 6,960 × 4,608 × 2 bytes (2.87 GiB)
of gate, relative and sink weights if reloaded. Expert counters
exclude these dense transfers. IFN_SMALL_SUFFIX_QUAD_GATE allows
all four rows to use the resident peer bank, adding 55,680 pinned
bytes and 92,544 device bytes per bank versus two positions.
IFN_SMALL_SUFFIX_QUAD_TILE additionally uses the parallel clipping,
shared key tiles with four independent causal bounds, and pipelined
value products. Device builds are under dec18QuadDevice,
dec18QuadGate and dec18QuadBoth respectively. Peak sampled GPU
MiB over the three panels was 93,358 / 94,876.

dec18QuadGateLong compared the gate build to dec18ShortTarget/local.so
with test/inkling2_small_gate_compare.py --short --quad across all 48
layers, following scalar calls and fresh lane reuse. memcheck and
initcheck passed. dec18QuadChecks used dec18QuadTile/candidate.sh
with IFN_SMALL_BENCH_TEMPORAL and IFN_SMALL_SUFFIX_QUAD_TILE.
All 30 local and global cases through 32,768 positions matched the
original score tiles including poisoned tails and the scalar output
bytes. memcheck and initcheck passed for decode scores, clipping
and pipelined values. These are operator checks, not sanitizer
coverage of the full checkpoint run.

**Contended run.** From the campaign root
run python3 -B dec18QuadFirst/price.py to align each measured interval
to the earlier two-row arm by committed position. Fully accepted
checks averaged 91.93 ms versus 81.46 for both earlier pairs.
First-token corrections averaged 101.78 versus 44.99 ms. Even
the unchanged scalar and pair intervals took 31.04 and 42.00 ms
versus 27.72 and 36.89 ms earlier. Verify under quiet matched
conditions before attributing these differences to execution width.
The four-row arm uploaded 43.57 GiB more expert data than pairs.

**Striped return safety.** dec18QuadTrailerQA/trailer.sh replaces
the projections translation unit with test/inkling2_small_quad_return.cu
in the combined build and removes shared-library flags. With the
full 32-slot permutation, exercise every remote count 1–32 using
an exactly sized packet. Compare every original slot and require
untouched slots to stay zero. dec18QuadTrailerChecks passed on
both devices individually and under memcheck and initcheck on GPU 0.
The fixture tests the gather and scatter kernels. The real two-GPU
runs above exercised peer transfers.

### 18 December · four positions against repeated pair controls

Use the same binaries for pair, four-position and return pair processes.
The only policy change is INKLEBERRY_SMALL_SUFFIX_QUAD=0, 1, 0 with
consensus enabled. See dec18QuadABA/run.sh
under the campaign root. Host 8f1d2281cc34 and CUDA a1a96541e042
include the resident peer gate and tiled temporal attention. Each
process starts empty, emits 512 tokens on each of seven inputs, and
reuses expert residency without prefix reuse. Cold decode follows
the first prefill. Pool the following six requests by elapsed time,
excluding the first token of each (3,066 useful transitions). Gaps
are wall intervals between bursts, including rejected work.

| Prompt | Width | Cold tok/s | Warm tok/s | Warm min / median / max | Prefill tok/s | p50 / p95 / p99 gap ms | Decode GPU J/token | Expert uploads GiB |
|---|---|---:|---:|---|---:|---|---:|---:|
| Long 21,800 | 2 | 43.09 | 45.80 | 43.83 / 45.67 / 48.64 | 2,091 | 37 / 51 / 59 | 8.51 | 458.02 |
| Long 21,800 | up to 4 | 51.21 | 51.90 | 49.23 / 51.90 / 54.99 | 2,087 | 55 / 78 / 91 | 7.86 | 501.82 |
| Long 21,800 | 2 return | 43.28 | 45.98 | 43.87 / 45.94 / 48.83 | 2,085 | 37 / 51 / 59 | 8.83 | 458.13 |

**Long prompts.** Four positions won on all six warm prompts against
both controls, up 13.1% over their mean. Mean prefill plus decode
fell from 21.59 to 20.29 seconds (return 21.57). Four-position checks
took 65.38 ms on average, inside the 68.98 ms budget. The 580 checks
that advanced four positions each took 64.68 ms versus 81.57 for two
pairs at the same positions, saving 9.80 seconds. The 73 first-token
corrections cost back 1.88 seconds (70.95 versus 45.19 ms). The
128 pairs and 417 scalar steps together changed by only 42 ms.
No Java processes appeared in the three-second samples. Peak sampled
VRAM was 93,358 / 94,876 MiB in the trial, within 6 MiB of the first
control on each GPU. No process storage reads during warm decode.

The extra staging (43.8 GiB) and longer gaps between bursts matter
for interactive users. These generations have substantial repetition.
One rotation between controls establishes a workload-specific win.
It does not establish a general advantage for unseen prompts or
neural drafting. Leave the feature opt-in.

**Reproduction.** Run each saved run.sh in a new sibling under the
campaign root after acquiring the same reservation. For offline
checks from the root, run the following with the checkout in REPO.
Repeat with after in place of before. dec18QuadAlignment holds both
reports. Pair and trial must match the pinned scalar tokens, logit
hashes, prompt and selection counts. Reconstruct every draft from
the causal prefix before matching the time spent reaching each
committed position. The long rotation passed on all 21 generations.

```sh
d=dec18QuadABA
python3 -B "$REPO/tools/compare_small_quad.py" \
  dec18GainSolo/long/dots/long21800/generation.json \
  "$d/before/long21800/suffix.json" "$d/live/long21800/suffix.json"
```

### 18 December · repository code challenges wider drafting

Repeat the preceding test with LENGTH=8192 SUITE=corpus using
dec18QuadCodeABA/run.sh. For the offline command substitute
dec18QuadCodeABA, dec18GainSolo/code and long8192. All 21 complete
generations matched the scalar control, including token sequences,
prompt selection counts and logit hashes. The trial exercised all
four commit lengths in the same session. No warm decode storage reads.

| Width | Cold tok/s | Warm tok/s | Warm min / median / max | Prefill tok/s | p50 / p95 / p99 gap ms | Decode GPU J/token | Expert uploads GiB |
|---|---:|---:|---|---:|---|---:|---:|
| 2 | 35.48 | 31.66 | 28.21 / 31.99 / 34.98 | 912 | 41 / 70 / 91 | 10.84 | 1,480.42 |
| up to 4 | 28.02 | 22.65 | 19.23 / 22.49 / 26.21 | 641 | 48 / 165 / 206 | 13.19 | 1,712.27 |
| 2 return | 30.18 | 29.53 | 24.70 / 30.23 / 32.62 | 809 | 43 / 76 / 103 | 11.37 | 1,480.47 |

**Timing confound.** The three-second samples found zero Java
processes in the first control, up to 16 during the trial and
a declining count during the return. Unchanged scalar fallback
took 40.68 ms versus 34.04 ms at the same positions. Peak
sampled trial VRAM was 92,162 / 92,722 MiB. dec18QuadCodeQuiet
refused to start while competing processes were present. Do not
attribute the full rate difference to width. See the quiet repeat in the following section.

**What the token trace establishes.** Of 591 four-position calls,
184 advanced one token, 98 two, 44 three and 265 four. Only 44.8%
advanced four versus 88.8% on the long panel. For 282 of those calls
the pair would have advanced just as far in a single call. Across
3,066 useful transitions the wider policy scored 3,884 rows
(1,186 scalar, 167 pairs and 591 quartets), versus 3,320 for pairs
alone. Extra expert uploads were 231.85 GiB over the first control.
Prefer pair verification for code until wider drafts earn their cost
on held-out continuations. Any adaptive policy must decide from the
committed prefix and past outcomes alone.

### 18 December · choose verification width from committed predictions

**Hypothesis.** Preserve wide drafting during sustained copying while
avoiding expensive wrong continuations on repository code. With the
previous long panel's 9.80 s of gross savings, even avoiding every
first-position rejection there could recover only 1.88 s. The bigger
opportunity is avoiding the code panel's 282 wide calls that did no
more work for the user than one pair.

**Change.** Base dfcad67, same native binaries as the repeated pair
controls. In the qualification driver set INKLEBERRY_SMALL_SUFFIX_AUTO_WIDTH=1
with INKLEBERRY_SMALL_SUFFIX_QUAD=1 and INKLEBERRY_SMALL_SUFFIX_CONSENSUS=1.
Use pairs until at least 15 of the last 16 **available** consensus
predictions were correct. Abstentions provide no evidence. On each
successful commit update that request's window at every retained
position, including the bonus token, ignoring uncommitted predictions.
A fresh request starts empty. No timing input, prompt classification,
CUDA change or learned drafter. An independent forward index replays the
gate from prior token IDs. Misaligned pair boundaries fail comparison.

**Development replay.** Requiring eight consecutive positions including
abstentions to predict correctly retained just 272 full advances from
580 on long outputs. The selected 15/16 gate retained 556. On repository
code it reduced four-position calls from 591 to 114, of which 75 fully
advanced. These counts come from the scalar token streams. No simulated
rate is used.

**Held-out rotation.** Freeze the gate before generating the new outputs.
Under the raw campaign root see dec18WidthHoldout/run.sh, built,
scalar, before, live and agreement.json. SUITE=held TC_TURNOVER=solo
LENGTH=8192 REPEAT=7 TC_OUTPUTS=512 with the existing extended launcher.
Start with Hungarian, then rotate through agent, math, extraction,
legal, Hungarian and agent passages. None of their 32-token blocks
occurred in the two development panels. The templates remain repetitive
(46–66 unique generated token IDs per 512), so this checks generalization
to new passages within a favorable workload class. Prefix reuse is off.

| Policy | First decode | Warm tok/s | Warm min / median / max | Prefill tok/s | Mean prefill + decode s | Gap p50 / p95 / p99 ms | GPU J/token | Expert GiB |
|---|---:|---:|---|---:|---:|---|---:|---:|
| Scalar | 38.09 | 39.05 | 37.89 / 38.75 / 41.54 | 1,068 | 20.76 | 25 / 33 / 38 | 9.63 | 407.55 |
| Pair | 50.27 | 50.21 | 48.38 / 49.93 / 53.77 | 1,062 | 17.89 | 34 / 46 / 53 | 8.06 | 423.41 |
| Automatic | 60.06 | 59.22 | 55.61 / 60.01 / 63.39 | 1,064 | 16.33 | 42 / 66 / 76 | 7.01 | 445.44 |

All seven automatic outputs and both logit digests matched scalar and
pair controls. Automatic won on all six scored requests, +17.9% pooled
over pairs. Of 578 wide calls, 546 advanced four and 32 advanced one.
At corresponding positions the full advances saved 10.15 s and early
rejections cost 0.75 s. Mean wide call 56.48 ms. No measured decode
storage reads or swap in the warm panel. GPU samples peaked at
92,160 / 92,726 MiB across all arms. The process samples found no
competing Java job. Each arm ran once, with 3,066 useful timed tokens.

From the raw root with REPO pointing to this checkout, verify with

```sh
d=dec18WidthHoldout
python3 -B "$REPO/tools/compare_small_quad.py" \
  "$d/scalar/long8192/generation.json" "$d/before/long8192/suffix.json" \
  "$d/live/long8192/suffix.json"
```

**Controls on the development panels.** dec18WidthLong and
dec18WidthCode each reuse the earlier quiet pair arm (before symlink),
then run automatic and a fresh pair control in that order. These
are separate processes and the first controls predate the change.
Compare agreement.json and against-return.json for both sets of
controls. Use the same command with the dec18GainSolo scalar paths
above. All 14 automatic generations agreed with scalar and both
pair runs. All measured wide call counts matched replay. The
automatic and return runs had no observed Java processes, swap or
warm decode storage reads.

| Panel | Pair / automatic / return tok/s | Automatic first | Warm min / median / max | Prefill tok/s | Gap p50 / p95 / p99 ms | GPU J/token | Expert GiB | Peak GPU MiB |
|---|---|---:|---|---:|---|---:|---:|---|
| Long | 45.80 / 51.64 / 45.55 | 51.11 | 48.89 / 51.56 / 54.59 | 2,095 | 54 / 77 / 89 | 7.92 | 501.85 | 93,358 / 94,876 |
| Code | 31.66 / 31.64 / 31.53 | 35.80 | 28.38 / 32.09 / 35.68 | 911 | 41 / 77 / 108 | 10.91 | 1,508.13 | 92,158 / 92,718 |

Long inputs improved on every scored request versus both pair runs
(+13.1% pooled versus their mean). Code was essentially flat. On code
75 full and eight three-token advances saved 1.82 s versus the earlier
pairs. The 20 one-token and 11 two-token advances lost 0.96 s. Scalar
and pair fallback cost an extra 0.91 s in total. Small changes there
include normal timing variation. The code p99 gap grew from 91 to
108 ms. Mean prefill plus decode was 20.30 s on long and 25.14 s on
code. Average decode board power was 409 and 345 W respectively.

**Quiet repeat of fixed four-position code.** dec18FixedCodeQuiet
reused the previous fixed-width build and the same 8,192-token inputs.
No competing Java process in the 65 samples. All seven outputs matched
the scalar, earlier pair and dec18WidthCode return controls. First
36.29 tok/s, warm 31.29 (min / median / max 26.90 / 31.97 / 36.76)
with 911 prefill tok/s. Warm gap percentiles 39 / 103 / 135 ms,
11.01 GPU J/token, 1,712.29 GiB uploads and no decode storage reads.
The 591 four-position calls averaged 83.44 ms versus 129.32 ms during
contention. Do not use the contended 22.65 tok/s result as a width
penalty. Automatic avoided 204 GiB of uploads and reduced p99 by 27 ms
versus quiet fixed four. Pairs still offered the shortest gaps and
lowest traffic of these policies on repository code.

**Template return.** dec18WidthReturn replayed pairs after the other
panels. The same seven prompts and outputs passed comparison. Warm
50.20 tok/s (48.60–53.87), p99 gap 53.12 ms and 423.42 GiB uploads,
consistent with 50.21 earlier. No competing Java samples. Keep the
15/16 gate as an experimental control. Next targets are 45 tok/s
ordinary and 65 tok/s favorable speculative, scored independently.

### 18 December · price width by expected committed tokens per millisecond

**Question.** Does accounting for expensive verification beat the
15/16 gate at 18da22a? Keep the checkpoint, 512-output rotations,
binaries and numerical path unchanged. Add one opt-in policy to
the Python qualification driver. No provider, Mini or kernel change.

[Request-local cost model](../../../test/inkling2_small_suffix_cost.py).
Start with 28, 41 and 65 ms per step rounded from the quiet long
panels. At a prefix with an unambiguous consensus proposal, compare
scalar and pair. Include four only with three unanimous proposals
and four remaining positions. Estimate useful tokens as one plus
the sum of probabilities of accepting each successive draft prefix.
Each conditional probability uses the last 32 observed attempts at
its depth with three prior hits and one miss. Score even declined
proposals as committed tokens become available, discarding the
remainder on the first mismatch. No rejected scratch IDs or future
tokens contribute. Suffix consensus is the confidence filter.

Estimate transfer pressure from recent expert uploads per evaluated
row, with the amount above 0.15 GiB/row priced at an assumed effective
40 GiB/s. Learn the residual elapsed cost separately by width. Both
moving averages use gain 1/8. This is a cache pressure proxy and
calibration assumption. It does not measure isolated bus bandwidth.
Exclude speculative actions priced above 90 ms and cool down a
speculative width for 32 subsequent committed tokens after a step
above 100 ms. This cannot bound actual p99. Always allow scalar.
Observed step time includes proposal and verification. Reported
wall time also includes policy updates and final cleanup.

**Evidence.** dec18CostWidth/built records the source hashes.
dec18CostCode, dec18CostHoldout and dec18CostLong each contain run.sh,
live.json, after.json, live/longN and after/longN. The earlier automatic
arm is the preceding panel's live run, separated in time. Rerun 15/16
immediately after the cost policy on the same host. As before, each arm
has one first prompt plus six scored prompts. Use the same offline
comparison with the pair control. Live selects
INKLEBERRY_SMALL_SUFFIX_COST_WIDTH=1, INKLEBERRY_SMALL_SUFFIX_AUTO_WIDTH=0.
For each step check the causal draft independently, replay the decision
using the controller and prior observations, reconcile upload totals
with both devices and verify the full scalar token and logit identities.
When scalar declines a proposal it can split an earlier pair, so the
verifier omits pair-aligned timing for this policy.

| Inputs | Earlier 15/16 | Cost | Return 15/16 | Cost first | Warm min / median / max | Cost p50 / p95 / p99 ms | Return p99 | GPU J/token | Expert GiB |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| Code | 31.64 | 31.30 | 31.93 | 35.29 | 27.44 / 31.54 / 35.50 | 39 / 68 / 88 | 107 | 10.68 | 1,468.77 |
| Template passages | 59.22 | 59.43 | 58.25 | 61.48 | 55.84 / 60.10 / 63.07 | 40 / 66 / 82 | 82 | 6.94 | 445.58 |
| Long | 51.64 | 51.42 | 51.53 | 51.37 | 47.71 / 51.35 / 54.54 | 52 / 77 / 86 | 89 | 7.90 | 501.40 |

All 21 cost-policy and 21 return generations matched, including prompt
and output logit hashes. No warm decode storage reads or swap. No Java
processes observed during the three-second sampling. Peak sampled GPU
usage across arms 93,358 / 94,876 MiB. Code, template and long cost
runs averaged 334 / 412 / 406 W during decode, with prefill at
912 / 1,069 / 2,091 tok/s. Mean prefill plus decode was 25.31 / 16.27 /
20.36 s. No kernel changes. 495 local tests passed. No new sanitizer
run in this scheduling experiment.

**Decision.** Freeze width tuning. Keep 15/16 as the automatic
qualification control and the cost model as a latency experiment.
On code it declined 269 proposals and saved 39.4 GiB versus the
return control while losing throughput on every scored request.
The template throughput gain over the earlier control was only
0.35%. These are single rotations. No default serving change.

**Conditional opportunity.** For example from the raw root run

```sh
d=dec18CostHoldout
PYTHONPATH="$REPO/test:$REPO/tools" python3 -B "$REPO/tools/analyze_small_cost.py" \
  dec18WidthHoldout/scalar/long8192/generation.json \
  "$d/before/long8192/suffix.json" "$d/live/long8192/suffix.json"
```

See dec18CostWidth/{Code,Holdout,Long}-{live,after}.json. The offline
shortest path can see every future outcome but only pick legal proposals.
It charges each width its measured mean across the six scored requests.
Real prices change with cache trajectory, so this is a sensitivity test.

| Panel | Scalar / pair / four ms | Best calls 1 / 2 / 4 | Hindsight tok/s |
|---|---|---|---:|
| Code | 35.10 / 53.11 / 72.41 | 1,396 / 239 / 309 | 36.47 |
| Template passages | 25.21 / 36.25 / 56.67 | 504 / 143 / 569 | 61.16 |
| Long | 27.87 / 40.26 / 64.75 | 490 / 128 / 580 | 54.39 |

Even perfect choices at these prices would miss 65 tok/s by 2.96 s
over 3,066 template transitions. Target at least 1.44 ms less per
committed token on the actual schedule. Ordinary 39.05 to 45 tok/s
requires 3.38 ms less per step on that panel.

### 18 December · fresh ordinary and verification critical paths

[Full six-trace accounting and opportunity budgets](width-critical-path.md).
All ordinary and 15/16 captures matched the untraced controls for
both first and second generations. Width choice is frozen. Prioritize
shared BF16 projections, exact expert products and exposed expert
uploads, especially on repository code. No kernel optimization is
claimed from these measurements.

### 18 December · share static QKV projections

[Both A/B/A rotations, kernel timing, numerical checks and the peer
dependency](shared-qkv.md). Retain the compile-time experiment only.
Ordinary decode improved on both panels. Wider checks now spend
more time waiting for the peer. Keep 15/16 and the cost alternative
unchanged.

### 18 December · can packed exact expansion reduce NVFP4 expert time?

Only in the isolated resident fixture. With no cache reuse, reading
320 NVFP4 experts of 17.086 MiB each once at 2 × 1,792 GB/s takes
1.60 ms. The earlier 3.90–4.13 ms scalar NVFP4 kernel union leaves
about 2.3–2.5 ms even for an ideal balanced implementation in that
model. This includes other costs besides weight expansion.

Reproduce with dec18UnpackExact/run.sh in a fresh sibling of
dec18ScalePanel, CUDA 13.5 sm_120a, --fmad=false, benchmark hash
e09fe4a6681d. Duplicate each scale byte into a pair, decode E4M3
and E2M1 using the existing packed intrinsics and multiply the two
pairs with __hmul2 before widening. Finite nonzero products range
from 2^-10 to 2,688 with at most six significant bits. This temporary
representation is exact. Keep checkpoint bytes, outer scaling,
accumulation and reductions unchanged. Compare against the original
FP32 expansion for every packed value and finite scale, including
signed zero. Both cards matched all 256 × 254 combinations and all
fixture output bytes. No implementation change retained.

Use the same rotating 64-bank scalar fixture as dec18ScalePanel.
Three warm-ups, 12 measured ABBA rounds of 32 calls per sample
with CUDA events. Sum of gate/up and down medians in µs.

| Picks | GPU 0 original / trial | GPU 1 original / trial |
|---:|---:|---:|
| 1 | 19.07 / 18.78 | 19.04 / 18.78 |
| 2 | 43.97 / 44.49 | 44.05 / 44.57 |
| 4 | 86.61 / 86.97 | 87.18 / 87.39 |
| 6 | 125.40 / 125.84 | 127.83 / 127.63 |
| 8 | 166.84 / 166.85 | 169.76 / 169.92 |

Reject. Even extrapolating the best isolated 1.52% saving to all
4.13 ms would save only 0.063 ms. Two and four picks regressed on
both GPUs. No extra storage. No model latency or tail claim. Both
GPUs returned to 0% utilization and 2 / 26 MiB occupied. Metrics
remained active, the inference service remained inactive.

### 18 December · test the value of previously observed expert counts

Offline only, dec18Priors/{probe.py,data,rank.py,rankdata} on core-1.
Use PYTHONPATH=test:tools and the same fixed-payload scalar captures as
the transient slot experiment. Reproduce with probe.py PANEL INDEX for
Code and Long, indices 1–6. Compare the recorded prompt prior to the
preceding generation's expert counts, capped at seven, or a half blend
rounded ties-to-even in those seven units. Multiply by four to seed the
unchanged per-device frequency queues. Cross uses the other workload's
preceding generation. Oracle uses the current generation's full future
selection counts as a diagnostic only. No cross-request state in the
engine. All numbers are simulated MiB per transition.

| Panel | Current | Blend | Previous | Cross blend | Cross | Oracle blend | Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|
| Code | 507.63 | 558.88 | 659.69 | 553.93 | 642.78 | 442.25 | 422.94 |
| Long | 178.29 | 195.61 | 230.81 | 206.44 | 261.01 | 163.32 | 157.29 |

For rank.py train on index 0 of each family first, then score 1–6.
Use the local replay_small_repeat.py with ID parity over 48 layers and
eight-transition blocks. Freeze aggregate next-block reuse frequencies
by prompt bucket, log count and optional log age. With age, training
on Code produced 509.15 / 197.63 on Code / Long. Training on Long
gave 539.73 / 209.45. Without age these pairs were 531.28 / 193.25
and 533.66 / 196.89. All lost to the current rule. Reject both
experiments before changing the runtime or its isolation boundary.
No GPU latency, allocation or energy claims.

[Host submission gaps](width-critical-path.md#where-do-both-gpus-wait-for-the-next-submission)
point instead to the frame calculations shared across widths.

### 18 December · vectorize independent depth-mixture channels

[Frame preparation and repository crossover](frame-mix.md). The
private AVX-512 host reduced median CPU frame preparation by 0.689 ms.
Using the unmodified CUDA control, 24/24 warm requests improved against
both bracketing controls across ordinary and speculative decode. Keep
the candidate separate from Mini, the portable host and QKV fusion.
