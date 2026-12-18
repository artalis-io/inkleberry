# Small prompt execution on two RTX PRO 6000 Max-Q cards

Core-1, 2026-12-14. This is the native Small qualification driver.
The released Mini runtime, weights and kernels are unchanged.

**Attention dominated the original long-prompt trace.** At 8,192 positions,
158.10 of 215.66 traced seconds were spent in attention, split
between 84.27 seconds local and 73.83 seconds global. At 1,024
positions attention took 1.05 seconds. The driver falls back from
32 queries per launch to one after position 1,024. It pays the
cost of limited parallelism as well as longer histories. The trace
does not by itself separate those two effects.

The first experiment used parallel query tiles after 1,024. With 32 queries per
launch throughout, the 8K shape would need 12,288 attention launches
instead of 345,600. Keep causal bounds, local eviction and the
ordered score reduction fixed, then check every existing first-token
logit hash. Test local and global layers independently. Even removing
all attention time leaves about 57.56 seconds on this trace. The
next priority is cross-window expert reuse and transfer volume.
No host-side tuning is proposed.

## Measured prefill

In `roof124.t1b9Mn`, each length starts in a fresh process with
empty expert tiers. The OS page cache is uncontrolled. One cold
observation includes loading the dense weights and head. Warm runs
reuse the weights and start with fresh sequence state. The first
three lengths have six warm repetitions each. The two longer prompts
have two each because a single pass takes minutes. Use medians with
[min, max]. These are nested prefixes of one code workload. They
do not establish a universal fit threshold or a comparison with
DeepSeek, whose model, quantization and cache settings differ.

| Tokens | Cold tok/s | Cold TTFT s | Warm tok/s | Warm TTFT s | Warm useful TFLOP/s |
|---:|---:|---:|---:|---:|---:|
| 128 | 5.91 | 21.938 | 306.62 [266.54, 310.78] | 0.422 [0.417, 0.485] | 10.47 |
| 512 | 12.60 | 40.759 | 80.52 [65.01, 97.54] | 6.363 [5.253, 7.880] | 2.77 |
| 1,024 | 21.21 | 48.589 | 124.49 [118.97, 129.07] | 8.232 [7.938, 8.611] | 4.32 |
| 4,096 | 31.91 | 128.471 | 49.80 [49.71, 49.89] | 82.249 [82.098, 82.399] | 1.76 |
| 8,192 | 31.74 | 258.244 | 38.12 [38.11, 38.12] | 214.940 [214.910, 214.970] | 1.37 |

| Tokens | Unique layer/expert pairs | Unique GiB | Cold uploads GiB | Warm uploads GiB | Warm staging s | Of which copy calls s | MMA row fill |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 7,985 | 150.77 | 150.77 | 0 | 0.046 | 0 | 54.8% |
| 512 | 12,471 | 234.52 | 234.52 | 88.19 | 4.979 | 4.222 | 78.5% |
| 1,024 | 13,654 | 256.70 | 256.70 | 114.42 | 5.347 | 4.408 | 87.6% |
| 4,096 | 15,414 | 291.19 | 561.54 | 407.26 | 19.761 | 16.182 | 88.1% |
| 8,192 | 15,989 | 302.46 | 975.91 | 830.30 | 40.442 | 33.181 | 88.2% |

There are 18,432 layer/expert pairs, 350.26 GiB of packed device
payload. The host tier holds all of them. Count distinct pairs using
first-pass RAM misses with zero evictions. Subtract the two host-only
amax scalars per NVFP4 pair. Fill is useful selections divided by
eight times the number of masked tiles across all passes. At 1,024,
393,216 selections used 13,654 distinct experts, about 29 selections
per upload on the first pass. Across 8,192, cold uploads exceeded the
unique bytes by 673.44 GiB. The layer sweep across multiple windows
is evicting weights that later windows need.

At one-second sampling, peak device memory used was 94,382 MiB on
GPU 0 and 93,388 MiB on GPU 1. The 4,096 MiB reserve checks expert
admissions. It cannot guarantee that much free space after later
allocations such as the lazy head. Plan those allocations up front
before adopting this layout for serving.

Only the shortest prompt fit the effective split of 79 and 83 GiB.
In the 512-token run, the process reached 78.99 and 82.24 GiB of
expert residency. With no change to staging, even a perfect 53.6 GiB/s
pinned copy stream would need 2.13 seconds at 1,024 and 15.49 seconds
at 8,192 for median warm uploads. At these volumes that alone limits
a sequential owner to about 480 and 529 tok/s. All warm runs recorded
zero RAM misses and zero process storage reads. Cold process storage
reads ranged from 19 to 298 GiB. Do not equate application cold starts
with forced disk reads.

## What executes

The layer cut is 24/24. For a single sequence the two devices take
turns. Within each 1,024-position window, a stage traverses all its
layers before the next stage begins. The host calls the peer handoff
once per row. The next window starts after both stages complete.
There is no prompt-prefix cache in this test.

| Path | Actual execution | Consequence |
|---|---|---|
| Q, K, V, relative, gate, sink, output and global tap projections | `ifn_small_device_bf16` takes 32 rows, `ifn_small_dense_tile` computes 16 outputs × 16 positions per CTA with BF16 weights, FP32 inputs, scalar FMA and warp reductions | Genuine tiled matrix products. No tensor-core GEMM here. A 1,024-token prompt still launches each projection 32 times per layer. Short tails go through the shared dispatcher. |
| Router | `ifn_small_cuda_prompt_routes` submits all rows. `ifn_cuda_launch_linear` splits into groups of eight. Each warp reads a BF16 weight row and updates eight FP32 sums. | One narrow matrix product per eight tokens, 128 launches per layer at 1,024. The head uses one row because only the final prediction is needed. |
| Expert gate/up and down | `ifn_small_mma_linear` loads compressed weight fragments and issues m16n8k16 tensor instructions with FP32 accumulation. NVFP4 expands to FP16 operands and MXFP8 to BF16. | The expert kernels use tensor cores. The storage formats do not imply native FP4 or FP8 peak FLOPS. Short groups still issue an eight-column tile. |
| Attention scores and value reduction | FP32 dot products and ordered reductions. A single thread per head does the max, exponential sum and normalization denominator. The first 1,024 positions can run parallel queries. Later tiles launch once per query. | A second scaling break at 1,024. Even local layers fall back to per-position launches. Global layers also process longer prefixes. |
| Convolutions and state | GPU KV, post-convolution history, taps and state updates. Stage owner retains weights. | Depth mixing, RMS preparation and residual assembly still access host frames between GPU callbacks. |

Mini's [wide prompt path](inkling2-small.md#what-mini-actually-runs-during-prefill)
uses larger prompt slices and device-resident intermediates. Reusing the
fragment operations alone does not give Small the same execution schedule.

### Expert reuse and residency

Selection is on-device. Each row returns eight IDs, eight coefficients
and a missing mask to the host. The driver holds every distinct selected
expert for the current layer window against eviction, scoring demand
in 64-row intervals. Splitting ready and missing experts lets ready
projections run during some refills. Counting sort and range packing
group by expert in each set. Both projections use the same grouping.
Scatter and weighted sums preserve original selection order.

A given expert can serve many rows with **one upload per layer window**.
Every group of at most eight rows streams the weights again inside the
GPU. A later window can require a new upload. These three counts
(selections, matrix tiles and PCIe transfers) differ substantially.

### What can stay resident

The attention and convolution math already runs on the device.
Keep normalized depth rows, hidden activations and intermediate
residuals there too. Preserve the existing FP32 reduction order when
moving depth and RMS. Pass the five live vectors directly to the next
GPU, keeping the receiving frames alive until all consumers retire.
The current path uploads CPU frames to GPU 0, calls `cudaMemcpyPeer`
then downloads them into CPU frames on the other side.

The router, histogram, prefix offsets, packed ranges, selected weights
and final scatter can all stay on-device on hits. Misses still need
a host residency owner for RAM and storage. Return compact missing IDs,
reserve slots until dependent work retires, and publish descriptors
after upload completion. Compare routes, row order and logits with the
present path before changing arithmetic. For long prompts, investigate
layer-major scheduling over multiple attention tiles so each expert
can serve more than one 1,024-token window before eviction. Bound
scratch and preserve causal order. Do not start by widening the MMA tile.

## Reproduction

Use checkpoint `885d78bfca61`, CUDA 13.5, sm_120a, locked host page
allowance at least 60 GiB and the existing [Small driver](inkling2-small.md).
Build the same experimental dual-MMA configuration as the grouped-state
experiment with these defines on both the host and CUDA compilations.

```sh
-DIFN_SMALL_WIDE_PROMPT -DIFN_SMALL_WIDE_DENSE -DIFN_SMALL_LONG_PROMPT
# additional host flags
-DIFN_SMALL_PARALLEL_ROWS -DIFN_SMALL_ROW_LIMIT=8 -fopenmp
# additional CUDA flags
-DIFN_SMALL_MMA_UP -DIFN_SMALL_MMA_DOWN -DIFN_SMALL_GROUP_STATE
```

The long probe allocates distinct KV slots for each position to avoid
overwriting a key before the earliest query of a tile reads it. Local
reads remain capped at 1,024. At 8,193 capacity this costs about 3 GiB
of FP32 KV across both GPUs, compared with about 832 MiB for compact
local rings and full global history. This allocation is for measurement.
The normal build retains compact rings. The CPU reference cap is unchanged.

Use one real code file from a fixed revision, disable special token
insertion and take nested prefixes. Inputs are raw model IDs. Time
from the first row lookup through the final normalized vector for
prompt throughput and through logits, digest and greedy selection for
native TTFT. This excludes process startup, checkpoint validation,
lane creation, tokenization and HTTP. `prefill_seconds` retains the
historic TTFT meaning. `prompt_body_seconds` stops before the head.

```sh
git show edece44:test/inkling2_small_text.c >input.c
python3 - "$MODEL/tokenizer.json" <<'PY'
from pathlib import Path
from tokenizers import Tokenizer, __version__
import sys
assert __version__ == "0.22.1"
ids = Tokenizer.from_file(sys.argv[1]).encode(Path("input.c").read_text(), add_special_tokens=False).ids
assert len(ids) >= 8192
Path("input.ids").write_text(" ".join(map(str, ids[:8192]))+"\n")
PY
mkdir -p "$OUT"
read -ra code <input.ids
export OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE
for n in 128 512 1024 4096 8192; do
  reps=7
  if ((n >= 4096)); then reps=3; fi
  taskset -c 16-23 python3 -B test/inkling2_small_text.py "$MODEL" "$IDENTITY" "$HOST" "$OUT/$n" \
    --profile cpu-avx2-fp32-v1 --layer-cut 24 --cuda-projections "$CUDA" --cuda-attention "$CUDA" \
    --cuda-gpu 0 --second-gpu 1 --resident-dense --device-head --reserve-vram-mib 4096 \
    --resident-router --resident-group --device-route --decode-post --prompt-last --attention-post \
    --prompt-post --resident-constants --retain-dense --prompt-reads --prompt-read-depth 4 \
    --lazy-pages --frequency-cache --frequency-rows 64 --decode-overlap --generate 1 --long-prefill \
    --head-on-first --reuse-slots --expert-pinned-mib 61432 --prefill-width 1024 --expert-ram-mib 360448 \
    --prompt-moe --prompt-overlap --frequency-mru --logit-digest --expert-vram-mib 80896 \
    --second-vram-mib 84992 --prompt-reuse 8 --pin-layers 19 20 21 22 23 43 44 45 46 47 \
    --repeat "$reps" --prompt-ids "${code[@]:0:n}"
done
python3 tools/analyze_small_prefill.py "$OUT"/{128,512,1024,4096,8192}
```

SHA-256 of input.ids is `6e79f778b7d617218e35c8c26faf0b5fbb5c38745303ec6596fec6dabf088df2`.
The measurement binaries were `8a7f9a1a57b2c376fc66bbcdebf330a8d3ea9254ecddc885d89d613630cf8ffb`
(host) and `fa391faee23f499995aff8c99f4735485ddd2dbe8d0b41c3148d51589ab6a58c` (CUDA).

## Roofline assumptions

Count one multiply and add as two operations. With hidden width 4,608,
the two expert matrices contain 4,608 × (4,608 + 2,304) = 31,850,496
coefficients. The 48 × 8 active selections account for 12.231 billion
weights per token. Dense attention matrices contribute 4.713 billion
and the 384-way routers another 84.9 million. That gives **17.028
billion active matrix coefficients per prompt token** before attention
scores, plus 921.9 million once for the head. This excludes embedding
lookup, norms, depth mixing, convolutions, softmax, selection, padding,
dequantization, and the optional draft and vision networks.

For N positions let P = N(N+1)/2 and L be the sum of min(i,1024)
for i from 1 through N. In addition to 34.056 GFLOP of projections
per position, include 2 × 48 × [256 × (40L + 8P) + 16 × 48L] FLOP
for QK, AV and relative scores. Divide by prompt body time for useful
throughput. This is a count of useful mathematical work. It excludes
extra MMA instructions for short expert groups.

Use the [same-card calibration](inkling2-small.md#device-bandwidth-reference)
of 1,470 GB/s device copy, 375 TFLOP/s square BF16 and ~53.6 GiB/s
pinned host upload. The two 300 W Max-Q cards each have 97,887 MiB
and PCIe Gen 5 ×16. Use a single card's rates because the stages
execute sequentially. The optimistic BF16 compute-only rate for
1,024 positions is about 10,800 tok/s. That would require the whole
workload to run as efficiently as a large square GEMM. Even the expert
tiles have at most 28.44 useful FLOP per weight byte for NVFP4 and
15.52 for MXFP8 at full occupancy, far below the calibration ratio
of 255 FLOP/byte. Dense 16-row tiles give 16 FLOP/byte. L2 reuse
can improve these figures. The kernels also read activations and
scales and execute conversions and reductions.

For a fixed trace, estimate weight traffic by counting one BF16
matrix per 16-position dense tile, one router per eight positions
and a single head. Add 17,915,904 bytes per paired NVFP4 expert
tile and 32,845,824 per MXFP8 tile. Count the paired grids by format
from the actual up/down launches. Divide this traffic by the device
copy calibration. Separately divide measured expert uploads by the
pinned rate. The maximum of compute, device and upload times is the
idealized overlap model. It excludes storage, host work and launch
gaps. Calibration rates are empirical, and logical weight traffic
does not measure DRAM traffic.

Nsight Compute 2026.4 returned ERR_NVGPUCTRPERM. Nsight Systems
reported insufficient privilege on both GPUs and passwordless sudo
was unavailable for both profilers. No driver settings changed.
Hardware tensor-pipe utilization, executed instruction FLOPS and
physical device DRAM bandwidth remain unmeasured. Neither the active
time of an MMA kernel nor GPU utilization measures tensor-pipe usage.

## CUDA timeline and copy accounting

Separate Nsight Systems 2026.5.2 runs (`tr124.jr2tcI`) used the same
inputs and libraries with two repetitions, one cold and one replay.
Collect with `nsys profile -t cuda,nvtx -s none --cpuctxsw=none --export sqlite`.
Push an NVTX range named `ifn_prompt` immediately before the call
to `first_token` in the standalone driver and pop immediately after.
Name each export `trace<N>.sqlite` and place the corresponding
generation and tier reports under `<N>/`. Pass that directory to
`tools/analyze_small_prefill.py --traces` alongside the five untraced
report directories. The [machine-readable results](../validation/inkling2-small-prefill-2026-12-14.json)
include both trace windows, hashes, exact bytes and kernel counts.
Timings below are traced and kept separate from throughput samples.
The first token and its full logit digest matched across all cold,
warm and traced runs at each length. This verifies repeatability
within the experimental MMA profile. No independent long-context
reference was run. Synthetic GPU tests compare scalar and grouped
queries across position 1,024 and check local eviction analytically.

| Tokens | Cold H2D bytes | Replay H2D bytes | D2H bytes each | GPU 0 → 1 bytes each |
|---:|---:|---:|---:|---:|
| 128 | 173,607,475,016 | 276,416,024 | 239,506,920 | 11,796,480 |
| 512 | 264,362,633,312 | 93,387,542,816 | 955,626,984 | 47,185,920 |
| 1,024 | 289,290,066,192 | 130,805,406,096 | 1,910,453,736 | 94,371,840 |
| 4,096 | 623,270,245,848 | 446,439,633,672 | 7,639,414,248 | 377,487,360 |
| 8,192 | 1,077,076,314,072 | 907,438,982,232 | 15,278,028,264 | 754,974,720 |

These are CUDA copy payloads inside the range, excluding protocol
overhead. CUPTI reported some portable pinned host uploads as copy
kind 10 with source kind 1. Treat those as H2D. Only kind 10 with
both endpoints in device memory counts as peer traffic. The totals
reconcile independently to the stage and upload counters.

- Each position transfers 92,160 peer bytes, five FP32 vectors of
  width 4,608. This also costs one H2D and one D2H copy per position.
- H2D activations total 117 such individual vectors per token (64
  attention inputs, 48 MoE inputs and five for handoff), plus one
  vector for the head per prompt. Add the router biases, sorted
  indices, masked ranges, expert table changes, expert payloads
  and 11,445,553,152 bytes for first-use matrices and constants.
- D2H returns 101 vectors per token including handoff, 48 × 68
  route bytes per token, and 800,232 logit bytes per prompt.
- The first replay is one observation. Its expert eviction order
  can differ from subsequent passes. Do not equate its H2D bytes
  with the warm median of six or two independent timings.

| Tokens | Replay body s | Attention launches | Local s | Global s | Dense s | Expert MMA s |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0.410 | 192 | 0.018 | 0.004 | 0.075 | 0.134 |
| 512 | 4.809 | 768 | 0.227 | 0.045 | 0.298 | 0.341 |
| 1,024 | 9.590 | 1,536 | 0.878 | 0.176 | 0.597 | 0.576 |
| 4,096 | 82.591 | 148,992 | 36.620 | 17.728 | 2.391 | 2.294 |
| 8,192 | 215.664 | 345,600 | 84.273 | 73.829 | 4.783 | 4.587 |

The timings sum kernel durations. They can overlap copies. Dense here
excludes the router and output head. Split attention by ordered layer,
checking each grid against the expected 32-query or single-query shape.

| Tokens | Logical weight GB | Device model s | Warm expert upload model s | Expert MMA TFLOP/s | Logical expert GB/s |
|---:|---:|---:|---:|---:|---:|
| 128 | 307.9 | 0.209 | 0.000 | 42.54 | 1,698 |
| 512 | 952.3 | 0.648 | 1.645 | 46.74 | 1,869 |
| 1,024 | 1,771.0 | 1.205 | 2.135 | 49.70 | 1,988 |
| 4,096 | 7,049.9 | 4.796 | 7.598 | 49.57 | 1,983 |
| 8,192 | 14,095.9 | 9.589 | 15.491 | 49.55 | 1,983 |

The CUDA binary disassembly shows HMMA in the expert projection
and FFMA in both dense and router paths. The MMA rate counts eight
columns per observed grid tile (including masked columns) divided
by MMA kernel time. Logical expert bandwidth counts one load of
each expert per tile. The same weights can be read from L2 by
multiple tiles, so this number can exceed physical VRAM bandwidth.
It is not a hardware counter.

## Follow-up — retain query parallelism past position 1,024

The sections above describe the original schedule at `24e13db`.
The follow-up keeps the same projection, convolution, causal score,
ordered FP32 reduction and KV placement. Whenever a validated
multi-row tile belongs to one history, use the existing independent
(query, head) grid even after the first window. Each block needs
one float per visible key. Bound local scratch at 4 KiB and global
scratch at the tile's final prefix length, up to 32 KiB at 8,192
positions. Single rows and independent lanes keep their original
dispatch. The compact KV build still rejects an unsafe multi-row
write crossing its ring. Use the long-prompt build for this sweep.

Rebuild only the CUDA library using the command above with the
changed attention source. Its SHA-256 was
`2633ef1dc9871ed89474702c0d7053245a9029955e94e933a16887a1d4330b64`.
Use the frozen baseline, candidate `tile125.DFitKG`, then rerun the
original binary as `ret125.Kl7P40` on both long prompts. The 8K
baseline spent 158.10 s in attention out of 215.66 s traced.
Eliminating all attention time with no other changes would give
about 142 tok/s. This experiment targets the launch schedule only.

| Prompt | Original warm tok/s | Tiled warm tok/s [range] | Repeat original warm tok/s | Tiled cold tok/s | Tiled cold / warm TTFT s |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 49.80 | 114.07 [113.52, 114.63] | 49.91 | 54.06 | 75.89 / 35.91 |
| 8,192 | 38.12 | 103.12 [102.78, 103.45] | 37.98 | 67.87 | 121.00 / 79.45 |

These are single-stream measurements with the same two warm runs
per long prompt as before. Both samples beat both controls at each
length. Two samples give limited evidence about variability. Cold
times include uncontrolled filesystem cache effects. A separate
CPU workload appeared during the shorter regression panel, so only
use those runs for correctness. All 27 untraced candidate generations
at the five lengths matched the retained first token and full
first-token logit SHA-256 for their prompt. The long-prompt control
and candidate pairs had identical per-pass expert upload byte counts.
This does not qualify subsequent decode tokens or concurrent queries.

Nsight Systems replay `ttr125.EBTrhY` confirmed the expected launch
counts. Cold and replay H2D, D2H and peer bytes, expert tile counts
and logit hashes matched the corresponding original traces. See
[paired evidence](../validation/inkling2-small-query-tiles-2026-12-14.json)
for both passes and the repeat controls. The analyzer accepts either
the original fallback or uniform full-width tiles, checking every
grid after the first window.

| Prompt | Launches before → after | Local s | Global s | Attention s before → after | Replay body s |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 148,992 → 6,144 | 5.990 | 2.630 | 54.35 → 8.62 | 36.37 |
| 8,192 | 345,600 → 12,288 | 12.809 | 10.283 | 158.10 → 23.09 | 80.65 |

At 8K, expert uploads still average about 830 GiB per warm pass.
This tiled build is the numerical and timing control for the
cross-window experiment below.

## Layer-major prefill across expert windows

On core-1, run `layers126.W92iAV` used the tiled CUDA binary above
for all three arms. Rebuild the long-prompt host with the same flags
listed above. Run 4,096 and 8,192 in order with `--prefill-width 1024`,
then with `--prefill-width "$n"`, then with 1,024 again. Keep the
expert budgets at 79 and 83 GiB, host cache at 352 GiB and all other
settings fixed. Each cell represents one fresh process, one cold
pass and two warm repetitions with new sequence state. The prompt
is always processed from scratch.

The control completes all 48 layers on one 1,024-token window before
starting the next. The candidate runs consecutive windows through
the same layer before changing layers. Each stage still processes
24 layers. The internal expert window stays bounded at 1,024 and
the attention projection tile stays at 32. For a final singleton
tail, the driver moves one row from the preceding window so both
calls can use grouped routing. No change to CUDA kernels, eviction
policy, arithmetic or the released Mini path was required.

The trade-off is host activation memory. Two frame arrays of nine
FP32 vectors per position cost 324 MiB at 1,024 and 2,592 MiB at
8,192. The final vectors add 18 and 144 MiB respectively. The
extended schedule requires the long-prompt probe and both post
callbacks. It only qualifies single-request prefill through the
first prediction. It does not measure decode or batch throughput.

| Tokens | Arm | Cold tok/s | Cold TTFT s | Warm tok/s [range] | Warm TTFT s | Expert uploads GiB cold / warm | Warm copy calls s |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4,096 | Before | 52.88 | 77.58 | 113.62 [113.32, 113.92] | 36.05 | 561.54 / 407.26 | 16.17 |
| 4,096 | Layer-major | 60.65 | 67.67 | 140.52 [139.72, 141.32] | 29.15 | 297.49 / 247.98 | 10.15 |
| 4,096 | After | 53.93 | 76.07 | 114.57 [114.55, 114.59] | 35.75 | 561.54 / 407.26 | 16.12 |
| 8,192 | Before | 68.22 | 120.20 | 91.89 [81.49, 102.29] | 90.31 | 975.91 / 830.30 | 41.75 |
| 8,192 | Layer-major | 88.56 | 92.64 | 143.58 [142.65, 144.51] | 57.07 | 317.59 / 333.27 | 13.53 |
| 8,192 | After | 69.12 | 118.64 | 103.80 [103.38, 104.22] | 78.93 | 975.91 / 830.30 | 33.15 |

Warm median gains over the faster control were 22.65% and 38.32%.
All 18 first-token IDs and complete logit hashes matched the original
MMA reference for the corresponding length. The first 8K control
includes a 100.52 s pass with 49.87 s in copy calls. Keep that
sample. No warm run had a RAM cache miss or process storage read.
The cold 8K runs read 198–246 GiB from storage, so cold timing
includes variable OS page cache effects. Two long repetitions cannot
establish tail latency or a reliable confidence interval.

The 8K working set was 15,989 distinct layer/expert pairs (302.46 GiB).
The candidate still recorded 17,527 and 17,530 warm misses. Even
if no expert were present at entry, these imply at least 1,538 and
1,541 repeated loads within the respective passes. The loader
protects the picks in the current window. Later windows may need
an expert skipped in that window. Measure protection over a full
layer visit against the same budgets before increasing cache sizes.

### What changed on the GPU

The [measurement file](../validation/inkling2-small-layer-major-2026-12-14.json)
includes separate Nsight Systems replays with one cold and one
warm pass. Compare the earlier tiled trace `ttr125.EBTrhY` with
`ltr126.dej9NC`. All expert tile counts, logits, D2H and peer bytes
match between schedules. Below, take the union of kernel and memcpy
intervals across both GPUs in the warm prompt range. Overlap includes
activity on different cards. Neither means no recorded kernel or
memcpy, which may include synchronization and driver work.

| Prompt | Trace | Kernel only s | Copy only s | Overlap s | Neither s | H2D bytes |
|---:|---|---:|---:|---:|---:|---:|
| 4,096 | Control | 13.46 | 12.77 | 0.82 | 9.33 | 446,439,633,672 |
| 4,096 | Layer-major | 13.57 | 16.59 | 0.70 | 10.65 | 268,277,067,960 |
| 8,192 | Control | 32.84 | 26.31 | 1.58 | 19.92 | 907,438,982,232 |
| 8,192 | Layer-major | 33.14 | 10.62 | 1.27 | 12.69 | 375,587,880,456 |

The 4K traced candidate was **slower** than the traced control
despite moving fewer bytes. For H2D copies larger than 10 MB, divide
the total bytes by summed copy durations per GPU. Pageable sources
fell from 28.47/28.36 to 9.64/16.42 GB/s. Pinned sources stayed
above 57 GB/s. The cause of the variation is unknown. Use untraced
runs for throughput, and repeat before relying on a latency bound.

The 8K replay spent 23.09 s in attention, 4.79 s in dense tiles
and 4.62 s in expert MMA, within 0.01 s of the control for each.
Even eliminating every transfer and gap at the current serialized
kernel costs leaves about 34.4 s, or 238 tok/s. Attention alone
limits this schedule to roughly 355 tok/s. This makes attention
kernel efficiency a separate priority even with perfect caching.
The trace gives durations and copy volumes. Hardware counters for
tensor-pipe utilization and physical DRAM throughput remain unavailable.

### Short-prompt regression

In `short126.vKqAbO`, the new host with a 1,024-position span
matched all 21 retained predictions and full first-token logit
hashes. These prompts fit in one window and exercise the common
path. Each row has one cold and six warm samples. There was no
paired short-prompt control in this experiment.

| Tokens | Cold tok/s | Cold TTFT s | Warm tok/s [range] | Warm TTFT s |
|---:|---:|---:|---:|---:|
| 128 | 5.23 | 24.59 | 319.47 [317.83, 319.76] | 0.405 |
| 512 | 13.99 | 36.78 | 97.81 [90.65, 108.46] | 5.239 |
| 1,024 | 22.79 | 45.23 | 120.96 [114.74, 128.17] | 8.471 |

For the host-only boundary test, compile the synthetic callback
library with `IFN_SMALL_LONG_PROMPT` and `IFN_SMALL_WIDE_DENSE`,
keeping the 128-row expert workspace. Run
`python3 test/inkling2_small_prefill_test.py "$HOST" --wide-dense --layer-major`.
The oracle partitions 129, 133 and 257 positions explicitly and
checks absolute positions, draft taps and failure in a later window.
