# Small latency and roofline

Core-1, 2026-12-15. [Reproduction and hashes](inkling2-small-results.md).
Nsight Systems 2026.5.2, CUDA and NVTX only. One cold and one repeat
per trace. All four traces matched both untraced controls on input IDs,
tokens and full logit digests. The SSH channel closed during the 8K
replay. The locked profiler continued, wrote the report and exited.
The SQLite export was run separately on that report. No duplicate job.

## What occupied the wall clock

Second iteration only, seconds. Each interval contributes to exactly one
of the four activity columns. Both GPUs active is a separate intersection
of their activity unions. Neither includes untraced work and gaps. It
does not measure pure CPU time. Memory operations here are explicit
CUDA memcpy events. Host bookkeeping, page faults and API waiting can
overlap device activity.

| Range | Elapsed | Kernel only | Copy only | Kernel + copy | Neither | GPU0 / GPU1 active | Both GPUs active |
|---|---:|---:|---:|---:|---:|---|---:|
| 128 prompt | 3.147 | 0.464 | 1.665 | 0.180 | 0.838 | 0.613 / 1.696 | 0 |
| 127 decode | 5.952 | 2.702 | 1.477 | 0.001 | 1.772 | 1.607 / 2.573 | 0 |
| 2 × 128 prompt | 8.584 | 0.747 | 5.568 | 0.511 | 1.758 | 2.735 / 5.259 | 1.167 |
| 2 × 127 decode | 10.905 | 3.203 | 4.164 | 1.409 | 2.129 | 4.681 / 7.211 | 3.116 |
| 2,048 prompt | 25.318 | 11.709 | 7.569 | 0.233 | 5.806 | 8.379 / 11.133 | 0 |
| 8,192 prompt | 97.343 | 56.262 | 23.105 | 1.623 | 16.354 | 34.553 / 46.436 | 0 |

Checkpoint index and identity check took 2–17 ms, device setup
465–487 ms. Neither measures loading the full model. Lazy loading spans
the first request. Use unprofiled results for throughput. Under the
8K profiler, Linux attributed ~15.7 GiB of swap to the worker in one
sample. System zram usage was ~16 GiB. During the repeat there were zero
expert backing reads but 7,478,886,400 bytes of process storage reads.
Do not treat this sample as a no-fault bandwidth measurement. Host
compilation also overlapped part of that profiling session.

## Device work and launch pressure

Cumulative kernel seconds, rounded. Linear combines the non-tiled dense,
router and output head calls. Long prefill has just one head invocation.
Stream waits count explicit cudaStreamSynchronize calls. Additional
synchronous copies and allocation calls can wait internally.

| Range | Expert projections | Attention | Dense tiles | Linear | Conv + KV | Activation + combine + select | Launches | Stream waits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 prompt | .522 | .021 | .075 | .016 | .007 | .002 | 3,951 | 5,903 |
| 127 decode | .891 | .634 | 0 | 1.068 | .070 | .042 | 122,821 | 24,355 |
| 2 × 128 prompt | 1.040 | .042 | .150 | .035 | .014 | .004 | 7,745 | 19,321 |
| 2 × 127 decode | 1.800 | 1.267 | 0 | 2.135 | .137 | .085 | 253,458 | 61,326 |
| 2,048 prompt | 6.997 | 3.272 | 1.197 | .342 | .108 | .026 | 51,471 | 28,229 |
| 8,192 prompt | 28.063 | 23.109 | 4.811 | 1.365 | .432 | .105 | 206,148 | 41,087 |

8K uses ~25 launches per prompt token. Solo decode uses ~967 per
useful interval. Launch API totals are 0.520 s and 0.297 s respectively.
At 8K, cudaFree took 10.83 cumulative seconds, cudaMalloc 0.736 and
explicit stream waits 0.106. At solo decode the corresponding numbers
are 0.070, 0.075 and 0.030. These are inclusive host durations. They
cannot be added to GPU time or assumed removable.

8K exact expert grids have X=2,304 blocks of two warps per output
pair and Y indexed by tile. Group by demangled name and gridY.
Both projections together count 1,261,178 four-row, 62,878 two-row
and 72,412 single-row NVFP4 tiles. MXFP8 counts are 251,334, 13,728
and 15,784. Divide by two for complete up/down pairs. Gate/up is
4,608 × 4,608 and down is 4,608 × 2,304. Logical packed traffic
divided by projection time yields 610 GB/s, independent of L2 reuse.
Useful expert math is ~7.14 TFLOP/s. The eight-row router accounted for
49,152 launches and 1.363 s, the head for 1 launch and 1.12 ms. Query
the trace with `StringIds.id = CUPTI_ACTIVITY_KIND_KERNEL.demangledName`
and group by value and gridX. Historical exact eight-row widening
[regressed both formats](../design/inkling2-small.md#resident-screen).
Changing a row-count constant alone is not justified.

## CUDA copy bytes

| Range | H2D | D2H | Peer | D2D |
|---|---:|---:|---:|---:|
| 128 prompt | 61,295,174,784 | 239,506,920 | 11,796,480 | 0 |
| 127 decode | 44,165,045,024 | 338,618,712 | 11,704,320 | 29,711,000 |
| 2 × 128 prompt | 200,683,448,112 | 455,420,880 | 0 | 0 |
| 2 × 127 decode | 193,410,730,640 | 653,681,328 | 0 | 107,744,000 |
| 2,048 prompt | 259,952,664,768 | 3,820,107,240 | 188,743,680 | 0 |
| 8,192 prompt | 303,962,161,056 | 15,278,028,264 | 754,974,720 | 0 |

8K H2D includes 266.62 GiB of expert payload. Per-device H2D rates
(bytes / sum of event durations, decimal GB/s) were 30.4/29.7 pageable
at 2K, 10.9/10.2 at 8K and 57.0 pinned on GPU0 at both lengths.
The solo lock budget is consumed by early layers. At paired decode both
cards had pinned transfers around 56.9 GB/s. The two-stage handoff uses
CPU-visible frames, explaining the absence of peer copies in that arm.

## Decision

An ideal elimination of all gaps and transfers at the observed serialized
kernel costs leaves 57.89 s at 8K (~142 tok/s), or 2.703 s for 127
decode intervals (~47 tok/s). Under the unchanged expert cost alone
8K cannot pass 292 tok/s. The earlier opt-in MMA profile shifts that
bottleneck to attention. Keep the two contracts separate.

The union reconciles elapsed time. It does not individually attribute
CPU embedding, norms, depth mixing, residual updates, sampling, cache
decisions and scheduling. Gate/up and down share a kernel symbol.
MTP did not run in these traces. Neither tensor-pipe occupancy nor
physical DRAM bandwidth can be inferred from these events.

## 21,800-token trace and architecture review

Using the extended control binaries in the [results ledger](inkling2-small-results.md)
and the script at `97eaa75`, replay with
`LENGTH=21800 OUT=$PWD/nsext bash tools/benchmark_small_campaign.sh profile-extended`.
Compare with `python3 -B tools/analyze_small_campaign.py nsext/long21800.sqlite ext1/long21800`.
Both replay hashes and token IDs match. The separate warm trace took
264.653 s with 222.320 kernel only, 14.304 copy only, 1.033 both
and 26.997 neither (rounding to milliseconds). GPU0 was active 114.049 s,
GPU1 123.607 s, simultaneous 0. Checkpoint indexing 17 ms and initial
GPU setup 506 ms. Swap usage stayed below 151 MiB in procmem.log.

| Warm component | Cumulative device seconds |
|---|---:|
| Eight global layers, global score scratch | 93.482 |
| Forty local layers, shared score scratch | 35.641 |
| Expert gate/up and down | 76.211 |
| Dense tiles | 12.952 |
| Linear remainder, router and head | 3.622 |
| State convolutions | 1.004 |
| Expert activation | 0.171 |
| KV preparation | 0.155 |
| Expert combination | 0.110 |
| Selection | 0.005 |

Group the attention launches by demangled name. The two specializations
`ifn_small_attention_state<true,false>` and `<true,true>` account for
5,456 and 27,280 launches. Global and local differ both in span and
scratch location. This experiment cannot isolate the scratch penalty.
The full pass made 548,235 launches and 64,757 explicit waits. H2D
351,261,269,952 bytes, D2H 40,655,533,032 and peer 2,009,088,000.
Warm pinned H2D reached 57.03 GB/s on GPU0. Pageable H2D reached
31.55/19.63 GB/s by summed copy times. Only ~5.4% of wall time
was exclusively copying. The measured kernel union alone caps
the existing serial schedule near 97.6 tok/s.

### Decision requested

A 500 tok/s target permits 43.6 s for this prompt. Global attention
alone uses more than twice that. Even free attention leaves ~94 s
of kernels. Doubling device parallelism alone cannot close the gap.
First test a bounded attention implementation that reuses KV across
query rows and tiles global scores without changing causal accumulation.
Compare separately with the ordered softmax flag and the existing
extended control. Then test grouped expert projections that reuse input
and weight tiles across warps while preserving the original per-output
FP32 sequence. A reduction-tree change needs a separate numerical decision.
Keep the single-request owner and 24/24 control for these experiments.
Consider cross-device expert placement only after measuring the new
compute/transfer balance. No change to serving, Mini or default policy.

## Profile after ordered softmax and tiled scoring

At `f475214`, use the [tiled build](inkling2-small-prefill.md#8k-reversal-and-repeatability)
in `qtile`. Under the same reservation, using the same model,
host, GPU order and prompt, run

```bash
CUDA=$PWD/tile.so LENGTH=8192 OUT=$PWD/ns8 bash tools/benchmark_small_campaign.sh profile-extended
python3 -B tools/analyze_small_campaign.py ns8/long8192.sqlite opt8r/long8192 >ns8.json
```

Both predictions and full logit digests matched. The warm trace took
68.860 s. Count each nanosecond once. Kernel only took 39.519 s,
copy only 12.295 s, both 0.753 s, neither 16.293 s. GPU0 and GPU1
were active 22.967 and 29.600 s respectively, with zero simultaneous
activity. The unprofiled warm candidate median was 59.588 s. Use
the trace for attribution only.

| Cumulative kernel time | Seconds |
|---|---:|
| Four-row NVFP4 experts | 21.284 |
| Four-row MXFP8 experts | 5.101 |
| One- and two-row expert tails | 1.949 |
| Dense tiles | 4.895 |
| Attention state including scalar fallback | 3.409 |
| Tiled scores | 1.405 |
| Clip queries | 0.322 |
| Remaining linear projections | 1.366 |
| All other kernels | 0.541 |

Group the expert demangled names as above. Four-row calls account
for 93.1% of projection time. Under a fixed serial schedule, even a
2× speedup on those calls alone saves at most 13.19 s on the trace.
The original 8K attention cost 23.109 s versus 5.137 s here. Different
host memory pressure prevents attributing the wall time difference
to that kernel change. Launches rose to 230,628, exactly two extra
per tiled call. Explicit stream waits remained at 41,087. The trace
recorded 6,547 cudaFree calls taking 11.150 inclusive host seconds.

H2D 303,962,161,056 bytes, D2H 15,278,028,264 and peer 754,974,720.
The warm pass had 14,015 expert RAM hits and no backing misses.
Process reads were 290,816 bytes. GPU0 received 64,407,674,880 pinned
bytes in 1.131 s and 65,921,781,504 pageable bytes in 2.580 s.
GPU1 received 173,632,704,672 pageable bytes in 8.785 s and no
pinned transfers. The full GPU1 transfer cost belongs in the
critical-path analysis when testing alternatives to the layer split.

## Which work changed after grouping four output channels?

Compare the previous `qtile` profile with the [NVFP4-only experiment](inkling2-small-prefill.md#full-model-8k-reversal)
in `expertch`. Use the same profile command with `CUDA=$PWD/nv.so`
in the latter directory. Both cold and repeat replays matched their
untraced control on prompt IDs, output token and logits hash. To regenerate
the detailed tables in each directory with the reader at `71f110e`, run

```bash
python3 -B tools/analyze_small_campaign.py ns8/long8192.sqlite opt8r/long8192 >ns8.gaps.json
```

| Warm trace, seconds | Tiled attention | Plus four-channel NVFP4 |
|---|---:|---:|
| Elapsed | 68.860 | 51.709 |
| Kernel only | 39.519 | 30.995 |
| Copy only | 12.295 | 8.941 |
| Both | 0.753 | 0.644 |
| Neither | 16.293 | 11.130 |
| GPU0 / GPU1 active | 22.967 / 29.600 | 17.340 / 23.240 |
| Both devices active | 0 | 0 |

Both warm traces have exactly the same H2D, D2H and peer byte counts,
230,628 launches, 3,582 expert projection calls and the same expert
tile counts across all six format and reuse combinations. The 830
four-row NVFP4 launches now use grid X=576 instead of 2,304, still
processing 1,261,178 tiles. Their cumulative time falls from 21.284
to 12.391 s (1.72×). Total expert projection time falls from 28.334
to 19.485 s. This 8.85 s difference is close to the 8.32 s saved
in the untraced comparison against the faster control. The much larger
profiled wall difference includes substantial copy and idle variability.

### Accounting for gaps

The reader sweeps kernel, memcpy and CUDA runtime interval endpoints.
At every instant with no kernel or copy on either device, assign time
to the enclosing runtime API, overlapping API names, or outside the
runtime. This is correlation. The last category can include driver,
application, operating system and tracing work. Explicit memory sets
are outside this kernel/copy definition. The gap sum reconciles to
the independent activity union in every marked interval of both traces.

| Warm gap, seconds | Tiled attention | Plus four-channel NVFP4 |
|---|---:|---:|
| Outside runtime calls | 10.848 | 6.530 |
| Synchronous memcpy | 2.146 | 1.749 |
| Asynchronous memcpy | 1.099 | 0.977 |
| Allocation | 0.801 | 0.687 |
| Free | 0.605 | 0.522 |
| Memory query | 0.612 | 0.516 |
| Stream synchronization | 0.090 | 0.076 |
| Kernel launch | 0.068 | 0.053 |

In the candidate, cudaFree took 8.730 inclusive host seconds.
Only 0.522 s coincided with device gaps. Treating the entire host
duration as recoverable would dramatically overstate the opportunity.

### Architecture review

For 8,192 positions, 500 tok/s allows 16.384 s. Even with perfect
copy overlap and no gaps the current serial kernel union of 31.639 s
would yield only 259 tok/s. Perfect two-way distribution of that work
would take 15.820 s, leaving just 0.564 s for all uncovered transfers
and scheduling. With the present imbalance even perfect overlap of
the two devices' measured active times would require at least 23.240 s
if work and transfer behavior per device stayed fixed.

Test a bounded split of the grouped expert work across both GPUs on
recorded routes first. Keep original expert slot order for combination
and account for peer traffic and any lost cache residency. Use measured
costs for NVFP4 and MXFP8 to partition that work. A static half of the
expert IDs on each GPU need not balance either bytes or compute. Return
a change to ownership or execution scheduling for review before wiring
it into the model. The current layer split remains the oracle.

## Dual-GPU expert placement experiment

**Question.** Can both devices contribute to one prompt while preserving
the owner's exact slot reduction? The previous 8K trace spent 19.485 s
in expert projections and recorded zero simultaneous device work.
Perfect two-way arithmetic splitting could save at most 9.74 s of
that component with identical per-GPU rates. Test the cost of returning
all remote contributions individually before considering a model change.

**Method.** Capture ordered expert IDs on the C development prompt
and the Hungarian holdout. Use the same `nv.so` and host as the
[8K reversal](inkling2-small-prefill.md#full-model-8k-reversal). The
trace writes inside the prefill interval. Exclude capture timings.
All three passes per input matched on full route content, first token
and logits digest. The C prompt also matched the uninstrumented control.
No independent Hungarian reference was run here.

Use `180978a`, the [campaign environment](inkling2-small-results.md)
and two idle GPUs under one reservation. Keep all data outside Git.
Raw inputs and plans on core-1 are under `ep1` in the campaign root.
The original captures at `6a3d9dc` used `IFN_SMALL_TRACE_PROMPT`.
The current spelling below follows the project environment convention.

```bash
export CUDA=$PWD/nv.so
for suite in dev held; do
    INKLEBERRY_SMALL_TRACE_PROMPT=1 SUITE=$suite OUT=$PWD/cap-$suite LENGTH=8192 \
        bash tools/benchmark_small_campaign.sh extended
    d=cap-$suite/long8192
    cmp "$d/prompt-0.jsonl" "$d/prompt-1.jsonl"
    cmp "$d/prompt-0.jsonl" "$d/prompt-2.jsonl"
done
python3 -B tools/replay_small_placement.py cap-dev/long8192/prompt-0.jsonl \
    cap-held/long8192/prompt-0.jsonl inputs >plans.jsonl
nvcc -DIFN_SMALL_WIDE_PROMPT -DIFN_SMALL_EXPERT_CHANNELS -std=c++20 -O3 \
    --Werror all-warnings --fmad=false -gencode arch=compute_120a,code=sm_120a \
    -Itest -Icuda -Isrc test/inkling2_small_placement.cu cuda/kernels_gemv.cu -o placement
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU0,$GPU1"
export LD_LIBRARY_PATH=/usr/local/cuda-13.5/lib64
for suite in dev held; do
    for gpu in "$GPU0" "$GPU1"; do
        INKLEBERRY_TEST_GPU_UUID=$gpu python3 -B tools/run_cuda_smoke.py "$LD_LIBRARY_PATH" /bin/true
    done
    timeout 900 ./placement "inputs/$suite.txt" inputs/stripe.map inputs/balanced.map >"$suite.csv"
done
python3 -B tools/summarize_small_placement.py dev.csv held.csv
```

Route SHA-256 values in order are
`167acec0949d1c10c5c8f00fb237f9ca3c31a6c1014b949bc2ba43328772ef87`
and `c53fe1f2c2862ba44a5d058e97d1d64c96f867a742d91f43789611de031e7c70`.

The [fixture](../../test/inkling2_small_placement.cu) uses the real
Small grouped projection, activation and ordered combination kernels.
Synthetic resident banks reproduce the packed shapes of one layer of
each format on each device. Inputs are deterministic FP32 values.
Routing coefficients are synthetic. This measures a resident expert
stage only. Before timing, prepare dispatch lists, upload metadata,
poison outputs and remote input, and synchronize. Exclude checkpoint
access, cache misses, routing, CPU grouping and result checks.
Include peer input copy, both expert projections, activation, return
packing, peer copy, synchronization, scatter and ordered reduction on
the layer owner. No change to model execution or production ownership.

Each pass rotates policy order on every window. Compare all 4,718,592
combined floats bytewise between policies for each window and reject
nonfinite warm-up results. The [placement model](inkling2-small-streaming.md#split-expert-placement-on-the-captured-8k-prompts)
accounts for missing weight transfers separately. Do not add its
hypothetical transfer times to the resident timings.

### Resident results and decision

Raw `ep2/{dev,held}.csv` from `180978a`. Binary SHA-256
`f65dc73f0c1e27149890ca052189a3b695934ca83ac2c8ab3d978796ee82101d`.
Discard one full warm-up, then sum the 384 timed windows separately
for each policy in each of six sweeps. Speed intervals are paired
bootstrap ratios of medians over sweep indices (10,000 resamples,
Python Random(127), 95%). Window percentiles pool all 2,304 timed
windows per policy. These are expert-stage latencies, not token
intervals. Trial variation on two fixed prompts does not measure
uncertainty across workloads.

| Input | Placement | Seconds median [range] | Relative speed [interval] | Window p50 / p95 / p99 ms |
|---|---|---:|---:|---:|
| C | Layer | 20.653 [20.507, 20.670] | 1 | 46.44 / 94.41 / 95.81 |
| C | Stripe | 11.325 [11.277, 11.332] | 1.824 [1.820, 1.824] | 26.06 / 49.07 / 55.29 |
| C | Balanced | 10.488 [10.438, 10.493] | 1.969 [1.966, 1.971] | 23.58 / 47.53 / 48.62 |
| Hungarian | Layer | 20.353 [20.344, 20.384] | 1 | 46.09 / 92.19 / 93.23 |
| Hungarian | Stripe | 11.258 [11.254, 11.265] | 1.808 [1.807, 1.809] | 25.45 / 50.03 / 60.94 |
| Hungarian | Balanced | 11.257 [11.250, 11.267] | 1.808 [1.807, 1.809] | 24.64 / 56.86 / 59.73 |

All 5,376 three-way window comparisons including warm-ups matched
bitwise. The fixture samples in `ep2/samples.csv` show 19,698 and
19,722 MiB used during the C sweep. These figures cover synthetic
banks replicated for the three policies, not the live model footprint.
After both runs the GPUs returned to 2 and 26 MiB and zero utilization.
The HS metrics unit was running and the previously stopped vLLM
unit stayed inactive.

The preliminary `ep1` run copied the return map after the setup barrier.
Move this copy before synchronization to guarantee metadata readiness
independently of pageable copy behavior. Discard its timings for
qualification. Its stripe medians were 11.290 and 11.267 s, consistent
with the corrected measurement.

**Decision for review.** Prefer alternating expert IDs for an isolated
weight-streaming prototype. The trained map won on development but
saved only 0.63 ms across the entire held-out sweep and raised its p95
window time. Stripe also costs 34.30 GiB of extra peer traffic on the
holdout. Check concurrent H2D contention with these peer returns before
changing any model ownership.

As a sensitivity estimate, applying the C stripe ratio to the measured
19.485 s projection component alone would save 8.80 s. Applied to the
51.184 s unprofiled C median with everything else unchanged, that gives
about 193 tok/s. This mixes trace and replay measurements. It is not
a measured full-model result or a bound. The 500 tok/s target would
still need about 26 additional seconds removed or overlapped. Keep the
24/24 control and LRU. Require actual checkpoint execution, full logits,
routing, rollback and mixed-length tests before replacing either.

## Combined 21,800-token profile

**Question.** After the [matched full-model runs](inkling2-small-prefill.md#21800-token-full-model-check),
does attention still dominate? On core-1 use the same verified candidate
and checkout as `longq1`, with driver at `fa5e8cc`. The unprofiled
warm TTFT median was 128.65 s. The separate Nsight replay took 159.934 s
on the first prompt and 132.248 s on the repeat. Both token IDs and
complete logit hashes matched the original extended control. Peak
device samples were 90,878 / 89,290 MiB. No model code changed.

Under the [campaign reservation and environment](inkling2-small-results.md#reproduction),
run from `longq1`. See `ns.sh`, `ns.log`, `ns/` and `ns-summary.json`.
The analysis at `c1c7923` also handles the original and 8K traces.

```bash
sha256sum -c out/hashes
HOST=$PWD/../extended/layerhost.so CUDA=$PWD/extended-nv.so SUITE=dev \
    OUT=$PWD/ns LENGTH=21800 bash tools/benchmark_small_campaign.sh profile-extended
python3 -B tools/analyze_small_long.py ns/long21800.sqlite out/long21800 >ns.json
python3 -B tools/analyze_small_long.py ../nsext/long21800.sqlite ../ext1/long21800 >base.json
python3 -B tools/analyze_small_long.py ../expertch/ns8/long8192.sqlite \
    ../expertch/opt8r/long8192 >opt8.json
```

The analyzer matches the order in `ifn_small_project_prompt` on each
device and stream. Every gate/up grid needs a corresponding down
grid around an activation of the correct length. It verifies all
8,371,200 picks by device and checkpoint format. Attention attribution
uses 48 sequential layers, global every sixth, 32 queries per launch
and eight in the last tile. It checks score dimensions and layer
ownership against the observed grids. This interpretation is specific
to the single-pass 24/24 FP32 driver.

### Warm trace accounting

| Elapsed seconds | Original | Combined |
|---|---:|---:|
| Kernel only | 222.320 | 96.073 |
| Kernel and copy simultaneously | 1.033 | 0.992 |
| Copy only | 14.304 | 10.838 |
| Neither | 26.997 | 24.345 |
| Total | 264.653 | 132.248 |

Both runs show zero simultaneous kernel or copy activity across
devices. In the combined run GPU0 was active 48.261 s, GPU1 59.643 s.
The kernel sum below agrees with the kernel union to within 1 µs.
Include the 0.992 s overlap only once. The following times are
cumulative kernel seconds across both devices.

| Component | Original | Combined |
|---|---:|---:|
| Global attention | 93.482 | 17.283 |
| Local attention | 35.641 | 8.097 |
| NVFP4 gate/up | 40.353 | 24.969 |
| NVFP4 down | 20.758 | 12.596 |
| MXFP8 gate/up | 9.958 | 10.288 |
| MXFP8 down | 5.142 | 5.310 |
| Dense tiles | 12.952 | 13.399 |
| Linear remainder, router and head | 3.622 | 3.634 |
| Convolutions | 1.004 | 1.041 |
| Expert activation | 0.171 | 0.173 |
| KV preparation | 0.155 | 0.160 |
| Combination and selection | 0.115 | 0.117 |

Global query clipping, scoring and state took 0.145 / 4.272 / 12.866 s.
Local equivalents took 0.747 / 2.354 / 4.996 s. The combined profile
added 65,376 launches for clipping and scoring. Total launches rose
to 613,611 (28.15 per token) while attention time fell 80.3%.
The 64,757 stream synchronizations consumed 142 ms of host API time.
Only 95 ms of idle time overlapped these waits. Of 24.345 s with no
recorded device activity, 17.491 s lay outside traced runtime calls,
4.666 s inside synchronous or asynchronous host copy APIs and 1.892 s
inside malloc, free or memory queries. Reclaimable CPU work cannot
be inferred from idle time alone.

Transfer volume matched the original byte for byte. H2D was
351,261,269,952 bytes including 304,212,049,920 expert bytes,
D2H 40,655,533,032 and peer 2,009,088,000. Pinned H2D on GPU0
sustained 56.99 GB/s. Pageable H2D reached 31.65 / 30.02 GB/s on
GPU0 / GPU1 by summed copy times. Only 8.2% of elapsed time was
exclusive to copies.

### Implications for 500 tok/s

Expert projections took 40.2% of wall time, attention 19.2% and
dense plus remaining linears 12.9%. Useful body arithmetic per
wall second rose from 3.07 to 6.14 TFLOP/s. The original FP32
reduction order is intact. NVFP4 refers to stored weights. The
exact expert kernel decodes them and uses FP32 FMA. It does not
perform native FP4 tensor-core products.

| Bank | Picks | Tiles per projection | Picks/tile | Useful TFLOP/s before → after | Logical weight reads |
|---|---:|---:|---:|---:|---:|
| NVFP4 | 6,976,000 | 1,864,509 | 3.74 | 7.27 → 11.83 | 33.40 TB |
| MXFP8 | 1,395,200 | 374,365 | 3.73 | 5.89 → 5.70 | 12.30 TB |

Read estimates multiply tile counts by one payload including both
projections and scales. This gives 889 and 788 GB/s of logical
weight demand. Actual DRAM traffic depends on cache hits and memory
transactions. Hardware counter access remains unavailable. These
are useful math and logical traffic estimates, not measured DRAM
bandwidth or tensor-core utilization.

The target allows 43.6 s. Removing all exposed copies and idle
time still leaves 97.065 s of kernel work, about 225 tok/s at
the measured serial rates. Even ideal division across two equally
fast GPUs gives 48.53 s or 449 tok/s. This sensitivity calculation
holds kernel rates fixed and ignores communication. A further
1.11× kernel speedup is necessary even under those assumptions.
Applying the 8K resident stripe ratio of 1.82× only to the 53.162 s
of expert projections yields about 201 tok/s, with everything else
fixed. Neither estimate is a measured full-model result.

**Decision for review.** Dual-device expert placement alone cannot
meet the target at current rates. Keep the 24/24 fallback. Evaluate
more reuse per exact expert weight decode on real routing groups
and quantify the cost of irregular tails before integrating any new
ownership scheme. A tensor-core profile with a different reduction
order remains a separate numerical decision.

### How much wider reuse is available?

In the 21,800-token trace the four-row groups alone account for
33.428 s NVFP4 and 14.155 s MXFP8, 89.5% of projection time. The
remaining one- and two-row groups account for 5.58 s. Optimize the
large groups first. Use the actual 8K captures from `ep1` for the
following independent routing calculation. Each group consists of
picks for the same expert within one 1,024-row window. Count a full
tile at the given width, then decompose the remainder into powers of
two. No padding or merging across windows.

```bash
PYTHONPATH=tools python3 -B - "$RAW/ep1" <<'PY'
from collections import Counter
from pathlib import Path
import sys
from replay_small_placement import windows

for suite in ("dev", "held"):
    path = Path(sys.argv[1]) / ("cap-" + suite) / "long8192/prompt-0.jsonl"
    trace = list(windows(path, 8192))
    for mx in (False, True):
        groups = [v for layer, ids in trace if (layer >= 40) == mx
                  for v in Counter(ids).values()]
        for width in (4, 8, 16, 32):
            full = sum(v // width * width for v in groups)
            tiles = sum(v // width + (v % width).bit_count() for v in groups)
            print(suite, mx, width, full / sum(groups), tiles)
PY
```

Set `RAW` to the campaign root. The C four-row counts agree exactly
with the 8K trace. The following wider counts describe opportunity
before placement or staging splits. They are not timing predictions.

| 8K input | Bank | Tiles at 4 / 8 / 16 | Picks in full groups of 16 |
|---|---|---:|---:|
| C | NVFP4 | 698,234 / 396,546 / 257,185 | 85.06% |
| C | MXFP8 | 140,423 / 80,513 / 53,000 | 83.96% |
| Hungarian | NVFP4 | 701,088 / 401,269 / 262,894 | 84.46% |
| Hungarian | MXFP8 | 138,370 / 77,156 / 48,316 | 88.01% |

The [prior exact eight-row experiment](../design/inkling2-small.md#resident-screen)
slowed both formats. Increasing accumulator count alone is a poor
candidate. Test sharing decoded weight tiles across warps while
preserving each warp's original FP32 accumulation order, on the
existing four-channel NVFP4 path first.

## 8K shared-weight trace

For the [reversal above](inkling2-small-prefill.md#end-to-end-8k-reversal),
see `shmem4/profile.sh`, `control.json` and `candidate.json`. Use the
trace reader at `22fcd8e`. Run separately from the benchmark.

```bash
HOST=$RAW/layerhost.so CUDA=$PWD/nv.so SUITE=dev LENGTH=8192 OUT=$PWD/ns \
    bash tools/benchmark_small_campaign.sh profile-extended
python3 -B tools/analyze_small_long.py ns/long8192.sqlite trial/long8192 >candidate.json
python3 -B tools/analyze_small_long.py ../expertch/ns8/long8192.sqlite \
    ../expertch/opt8r/long8192 >control.json
```

On the repeat, 139,361 full NVFP4 tiles covered 2,229,776 of
2,621,440 picks (85.06%). Counting each tile once for up and once
for down, the shared kernel took 10.462 s and remaining four-row
groups took 1.646 s. The historical control spent 12.391 s on all
four-row groups. Although the tile count fell substantially, each
tile still performs the original FP32 accumulations. Aggregate
useful NVFP4 arithmetic rose from 12.08 to 12.31 TFLOP/s.

| Warm prompt phase, seconds | Previous trace | Shared |
|---|---:|---:|
| NVFP4 gate/up | 9.209 | 8.906 |
| NVFP4 down | 4.617 | 4.662 |
| MXFP8 projections | 5.659 | 5.671 |
| Kernel only | 30.995 | 30.536 |
| Copy only | 8.941 | 8.928 |
| Overlap | 0.644 | 0.643 |
| Neither | 11.130 | 11.112 |
| Wall | 51.709 | 51.220 |

Only the four activity intervals partition wall time. The projection
rows are cumulative kernel measurements. The two traces are diagnostic
samples. In particular there is no evidence here of a down-projection
win on the real prompt. Even hiding every copy and host gap would
leave 31.18 s of device computation at current rates against a target
of 16.384 s. Advancing both GPUs on the same layer and raising
effective arithmetic throughput are more consequential than another
shared tile variant. The independently tested stripe replay remains
a candidate for a separate, opt-in integration review.

## Where the striped 8K pass stalls

In `d7e50d1` the optional NVTX trace tags synchronous attention,
prompt expert, stage transfer and head callbacks. The analyzer intersects
each interval with the union of all device kernel and copy intervals.
Gaps between callbacks are assigned to the next callback's **before**
bucket, including initial setup after the prompt marker. They include
host work, scheduling, callback overhead and waiting. They do not
measure an individual CPU function. The wall intervals are disjoint.

Reproduce with the [delayed pinning environment](inkling2-small-streaming.md#delayed-pinning-on-the-two-device-scan)
and the uninstrumented trial report as the independent reference.

```bash
export PROMPT_EP=parallel PROMPT_SCAN=1 PROMPT_PIN_AFTER_MIB=157696
LENGTH=8192 OUT=$PWD/ns bash tools/benchmark_small_campaign.sh profile-extended
python3 -B tools/analyze_small_campaign.py ns/long8192.sqlite \
    "$RAW/pinstripe1/trial/long8192" >ns.json
```

The two replay predictions and logit hashes matched the uninstrumented
trial. Warm request in `$RAW/pinstripe2/ns.json` on core-1, in seconds.

| Interval | Calls | Wall | Neither GPU active |
|---|---:|---:|---:|
| Before attention | | 3.952 | 3.952 |
| Attention including projections and convolution | 12,288 | 11.612 | 1.000 |
| Before expert submission | | 1.988 | 1.988 |
| Experts including routing, refills, ordered sum and convolution | 192 | 13.862 | 1.876 |
| Stage handoff | 8,192 | 0.236 | 0.177 |
| Head | 1 | 0.001 | <0.001 |
| Other gaps and tail | | 0.023 | 0.023 |
| Total | | 31.675 | 9.015 |

The cross-device union was 17.377 s kernel only, 4.019 s copy only,
1.264 s overlapping and 9.015 s neither. Both GPUs were active
together for 6.420 s. CUPTI recorded 144,055,631,184 H2D bytes,
15,278,028,264 D2H and 36,594,393,480 peer. The trace is slower
than the uninstrumented median. Exclude it from timing comparisons.

**Decision for review.** The 5.94 s between submissions before attention
and experts accounts for 65.9% of the observed idle time. In
[the stage loop](../../test/inkling2_small_text.c), host
`ifn_small_attention_inputs` and `ifn_small_mlp_input` read frame
history, mix across depth and apply RMS normalization. The host also
updates residuals between windows. Test a device-resident frame path
on the owning stage with the original ordered arithmetic as the oracle.
Compare every frame component at block transitions before attaching
it to the expert path. Avoid a change to the installed runtime.
Even deleting all 9.015 idle seconds leaves 22.66 s of device work
in this trace, above the 16.384 s target. Dense projections, attention
and expert work will also need improvements.

## 21,800 positions with resident frames

The [extended screen](inkling2-small-prefill.md#extended-resident-frame-screen)
uses the same host and CUDA libraries for the timed trial and trace.
With the trial environment in `$RAW/resident3` run the commands below.
Use the analyzer at `01bf060` or later. Both profiled predictions and
logit hashes matched the uninstrumented trial.

```bash
LENGTH=21800 OUT=$PWD/ns bash tools/benchmark_small_campaign.sh profile-extended
python3 -B tools/analyze_small_campaign.py ns/long21800.sqlite trial/long21800 >ns.json
```

The analyzer reconciles CUPTI bytes with synchronous callback spans
using device timestamps. A copy crossing a span boundary is counted once
in a separate category. No such crossings occurred in this warm pass.
The buckets before callbacks include GPU frame work and host scheduling.
Units below are seconds and decimal GB.

| Warm interval | Calls | Wall | Neither GPU busy | H2D | D2H | Peer |
|---|---:|---:|---:|---:|---:|---:|
| Before attention | | 3.762 | 1.122 | 19.714 | 25.746 | 2.009 |
| Attention including projections and convolution | 32,736 | 42.904 | 2.681 | 25.716 | 19.287 | 0 |
| Before experts | | 2.448 | 0.184 | 19.325 | 19.310 | 0 |
| Expert callbacks | 528 | 31.468 | 3.461 | 172.811 | 19.358 | 95.715 |
| Head and remainder | 1 | 0.008 | 0.005 | 0.024 | 0.001 | 0 |
| Total | | 80.589 | 7.453 | 237.590 | 83.703 | 97.725 |

The warm trace measured 61.263 s kernel only, 10.428 s copy only,
1.446 s overlap and 7.453 s neither. Both GPUs were active together
for 15.153 s. Device activity totaled 42.943 and 45.347 s. The cold
trace took 121.836 s with 35.637 s idle, 32.329 s of that inside
expert callbacks. Never include these instrumented samples in speed ratios.

Cumulative work across 1,529,679 warm kernel launches includes 17.943 s
in attention state, 6.623 s in score tiles, 12.991 s in dense tiles,
3.622 s in the smaller BF16 linear path, 14.735 s in exact expert
projections and 10.332 s in tensor-core weight unpacking. These numbers
overlap. They are not independent amounts of recoverable time.

Even removing every copy-only and idle interval leaves 62.709 s of
kernel activity. The 500 tok/s target requires 43.6 s. Attention alone
occupies almost that entire budget, and each 32-row attention tile
still traverses values independently for the six heads per KV group.
Prioritize shared attention work and wider matrix execution. Eliminating
the remaining host round trips alone cannot close this gap.

## Split-K and wide attention at 21,800 positions

Run `$RAW/width6/run.sh` as described in the
[wide tile screen](inkling2-small-prefill.md#wide-tiles-at-21800-positions).
The final arm runs `LENGTH=21800 OUT=$PWD/ns bash tools/benchmark_small_campaign.sh profile-extended`
and `python3 -B tools/analyze_small_campaign.py ns/long21800.sqlite trial/long21800 >ns.json`.
Both profiled predictions and logit hashes matched the uninstrumented trial.
The trace is excluded from throughput results. The older resident-frame
trace above is a different numerical profile.

| Warm interval | Calls | Wall s | Both GPUs idle s | H2D GB | D2H GB | Peer GB |
|---|---:|---:|---:|---:|---:|---:|
| Before attention | | 2.884 | 0.425 | 19.714 | 25.746 | 2.009 |
| Attention including projections and convolution | 8,256 | 31.031 | 0.909 | 25.716 | 19.287 | 0 |
| Before experts | | 2.252 | 0.112 | 19.325 | 19.310 | 0 |
| Experts | 528 | 30.727 | 3.018 | 174.719 | 19.358 | 95.715 |
| Head and remainder | | 0.008 | 0.005 | 0.024 | 0.001 | 0 |
| Total | | 66.902 | 4.469 | 239.498 | 83.703 | 97.725 |

The first run took 103.276 s. The warm run had 50.483 s of kernel
work alone, 10.445 s of copies alone, 1.505 s of both and 4.469 s
of neither. GPU 0 was active for 37.539 s and GPU 1 for 40.239 s,
including 15.345 s together. Removing all idle and copy-only intervals
would still leave 51.988 s, exceeding the 43.6 s budget for 500 tok/s.

Across 1,285,208 warm launches, the MXFP8 expert linear path used
14.748 cumulative device seconds in 1,812 calls and the NVFP4 weight
expansion used 10.329 s in 212,794 calls. Grouped values used 7.301 s,
score tiles 6.644 s, attention state 2.751 s and dense join 4.152 s.
The kernel times overlap. These are priorities for isolation, not
additive wall-time savings. The 8,256 attention calls are 48 layers
times 170 full tiles and two tail calls per layer.

## Fused Small prefill at 21,800 positions

Follow-up to the [fused screen](inkling2-small-prefill.md#fused-attention-with-fp32-history).
Run `$RAW/flashns/run.sh` (checkout `ae03ab2`, binary from `flash2`).
It uses `FLASH=1 DENSE_TC=1 LENGTH=21800` and the same EP settings as
the unprofiled screen. From the scratch checkout with those settings run

```sh
OUT=$PWD/ns bash tools/benchmark_small_campaign.sh profile-extended
python3 -B tools/analyze_small_campaign.py ns/long21800.sqlite ../flash2/trial/long21800 >ns.json
```

Both instrumented first predictions and complete logit digests matched
the corresponding uninstrumented experimental requests. The warm NVTX
interval spans 52.697 seconds. Use the uninstrumented trial for rates.
The previous trace was taken before the four-query value optimization
and used a different numerical profile.

| Warm interval | Calls | Wall s | Both GPUs idle s | H2D GB | D2H GB | Peer GB |
|---|---:|---:|---:|---:|---:|---:|
| Before attention | | 3.353 | 0.891 | 19.714 | 25.746 | 2.009 |
| Attention including projections and convolution | 8,256 | 15.925 | 0.921 | 25.716 | 19.287 | 0 |
| Before experts | | 2.362 | 0.220 | 19.325 | 19.310 | 0 |
| Experts | 528 | 31.049 | 3.313 | 173.620 | 19.358 | 95.702 |
| Head and remainder | | 0.008 | 0.005 | 0.024 | 0.001 | 0 |
| Total | | 52.697 | 5.349 | 238.399 | 83.703 | 97.711 |

The time union comprises 35.410 s of kernels alone, 10.483 s of copies
alone, 1.455 s of both and 5.349 s of neither. GPU 0 was active 30.026 s,
GPU 1 for 32.507 s and both for 15.184 s. There were 1,291,397 launches.
The four fused kernels each ran 7,440 times. Their cumulative device
time was 1.105 s, including 0.643 s in the main kernel, 0.263 s bias,
0.144 s operand packing and 0.055 s combine. Projections, clipping,
convolution, short tiles and transfers remain inside the callback.

The largest named device costs were the MXFP8 linear path (14.607 s),
NVFP4 expansion (10.310 s across 212,522 launches) and the dense join
(4.121 s). Join `CUPTI_ACTIVITY_KIND_KERNEL.demangledName` to `StringIds.id` inside
the same warm prompt interval to separate the 6.377 s labelled Kernel2.
CUTLASS BF16 256×128 accounts for 6.357 s (49,200 calls), FP16 128×256
for 0.020 s (162 calls).
Device totals overlap. There were 173,046 split-K reduction launches
and 25,441 runtime stream synchronizations. Their cumulative times
cannot be added to wall time. Expert callbacks occupy 59% of this
interval. Even eliminating the entire fused kernel family would leave
the run above the 43.6 s budget for 500 tok/s. Prioritize stable expert
reduction, weight expansion reuse and the last eight layers.

### Where Maya avoids intermediate traffic

The warm 21.8K trace in `$RAW/flashns` also exposes a substantial
difference in dense arithmetic. Reproduce in `ns/long21800.sqlite`
with this query.

```sql
WITH warm AS (
  SELECT start, end FROM NVTX_EVENTS WHERE text = 'ifn_prompt'
  ORDER BY start DESC LIMIT 1
)
SELECT s.value, count(*), sum(k.gridX * k.blockX), sum(k.end - k.start) / 1e9
FROM CUPTI_ACTIVITY_KIND_KERNEL k
JOIN StringIds s ON k.demangledName = s.id
JOIN warm w ON k.start >= w.start AND k.end <= w.end
WHERE s.value LIKE '%ifn_dense_join%'
GROUP BY s.id;
```

The 49,248 joins cover 20,619,067,392 outputs. Cross-check the launch
count as 171 tiles × 48 layers × 6 projections. Each eligible position
contributes 19,712 values per layer (Q and gate 6,144 each, K and V
1,024 each, relative 768, output 4,608). The last eight positions use
the short path. All eligible dimensions align with the 256-thread grid.

[Our numerical experiment](../../experimental/small/cuda/inkling2_small_dense_tc.cuh)
forms three BF16 operands and 32 partial dot products per operand.
Each final scalar therefore has 96 FP32 intermediates. That means
**7.918 TB written to temporary products and 7.918 TB read back**
over the request, in addition to the 82.5 GB of final output. These
are logical array accesses. They exclude cuBLAS internals and cache
effects. The join alone consumed 4.121 device seconds. The scratch
is reused, so this is traffic, not a simultaneous allocation.

[Maya's dense matmul](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L461-L475)
uses one FP16 operand per input with an FP32 result. Its sliding
[attention dispatch](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L1115-L1135)
can concatenate Q, K, V, relative, gate and sink projections where
inputs and storage allow it. It has no application-level 96-way
partial buffer. Internal cuBLAS reductions can still vary. Reducing
the number of residual components or changing the reduction tree
would change our numerical profile. First measure a fused reduction
that retains the existing addition tree, or separately qualify a
single-component profile against the FP32 oracle.

### All-layer expert GEMMs at 21,800 positions

Replay the [48-layer experiment](inkling2-small-results.md#grouped-expert-prefill-across-all-48-layers)
using `$RAW/mxns/run.sh`. With the same settings, set MX_TC=1, use
`profile-extended` and compare against `mxlong/mxwide/long21800` via
`tools/analyze_small_campaign.py`. First and warm prediction hashes
matched. The following measurements are for the warm NVTX range.

| Stage | Calls | Wall seconds | Neither GPU active, seconds | H2D GB | D2H GB | Peer GB |
|---|---:|---:|---:|---:|---:|---:|
| Before attention | | 3.155 | 0.777 | 19.624 | 25.746 | 2.009 |
| Attention including projections and convolution | 8,256 | 8.680 | 0.863 | 25.716 | 19.287 | 0 |
| Before experts | | 2.066 | 0.077 | 19.314 | 19.310 | 0 |
| Experts | 144 | 20.021 | 3.129 | 179.176 | 19.358 | 95.681 |
| Head and remainder | | 0.012 | 0.006 | 0.100 | 0.001 | 0 |
| Total | | 33.935 | 4.852 | 243.931 | 83.703 | 97.690 |

The time union was 17.035 s kernels alone, 10.926 s copies alone,
1.122 s overlap and 4.852 s idle. Both devices were active for
7.299 s. There were 645,293 kernel launches. The leading FP16 GEMM
accounted for 7.181 cumulative seconds across 79,854 calls. NVFP4
unpack used 3.297 s and the dense join 0.413 s. All peer transfers
together occupied 1.793 cumulative seconds. Device durations overlap.

There is still a repeated small projection. Of 131,153 BF16 non-shared
linear launches, 130,800 had grid X=96 and 128 threads. They used
3.655 device seconds. The shape and count match the 384-expert router
(21,800 × 48 / 8). Grouping those launches across the prompt window
can preserve the exact per-dot reduction. Even eliminating the entire
3.655 s from the critical path would cap that isolated improvement at
about 12.1%. Measure it before considering a peer reduction that would
also change the expert addition order.

### Router replay and remaining activation transfers

Repeat the preceding Nsight screen at d7b296d using
`$RAW/rns/run.sh` and the tiled CUDA fixture. See
`$RAW/rns/ns/long21800.sqlite` and the last prompt in
`$RAW/rns/ns.json`. Both output digests matched the unprofiled runs.
Use the [unprofiled repetitions](inkling2-small-results.md#tiled-prompt-router)
for speed comparisons.

| Warm 21,800-token prompt | Previous | Tiled |
|---|---:|---:|
| Wall seconds | 33.935 | 31.762 |
| Kernels only | 17.035 | 13.570 |
| Copies only | 10.926 | 11.744 |
| Concurrent copies and kernels | 1.122 | 1.181 |
| Neither | 4.852 | 5.267 |
| Both GPUs active, subset of busy time | 7.299 | 7.596 |
| Kernel launches | 645,293 | 514,685 |
| Expert callback wall seconds | 20.021 | 17.450 |

The entire launch difference matches the router. Its 130,800
eight-row grids averaged 27.9 µs each. The two 8,192-row windows
used 96 grids of 24 × 512 blocks, the 5,416-row window used 48 grids
of 24 × 338, and its eight-row remainder used 48 original grids.
The 144 large grids together took 0.159 cumulative device seconds
(1.10 ms per grid). The remainder took about 1 ms total.
The leading GEMM and unpack kernels remained at 7.195 and 3.300
cumulative seconds respectively. None of these durations should
be added to the wall-time partition above.

Traffic was unchanged at 243.931 GB H2D, 83.703 GB D2H and
97.690 GB peer. The [frame fixture](../../experimental/small/cuda/inkling2_small_resident.cuh)
returns rows through host memory to the
[attention](../../experimental/small/cuda/inkling2_small_cuda_attention.cu) and
[expert](../../experimental/small/cuda/inkling2_small_cuda_projections.cu) fixtures,
which also return outputs through host memory. Counting FP32 rows
at width 4,608 gives 25.716 GB for 64 attention input branches
and 19.287 GB each for attention output, expert input and expert
output. This accounts for approximately 83.58 GB **each way**.
It excludes compact routing and frame control data. This byte
estimate is an opportunity ceiling, not a time saving.

Prioritize a same-device handoff experiment with explicit borrowed
buffer lifetimes, a host fallback and unchanged frame arithmetic.
Check layer outputs, selected experts and logits before timing.
Measure expert upload overlap separately. The current trace has
40.960 GB and 39.548 GB of pageable uploads at the two large copy
sizes of 21,233,664 and 10,616,832 bytes. Their cumulative 5.758 s
includes concurrent work. Preserving rank-ordered expert combination
avoids introducing another numerical change during this comparison.

### Measured effect of device rows

At 081bfb3 the second 21,800-token request in
`$RAW/dns/ns/long21800.sqlite` confirmed the predicted saving exactly.
The SSH stream closed during profiling. The remote capture completed
and the two predictions and hashes passed offline verification.
Analyze with `python3 -B tools/analyze_small_campaign.py ns/long21800.sqlite ../rtlong/rtile/long21800`
from the archived fixture directory. Use the
[separate unprofiled runs](inkling2-small-results.md#device-row-transport)
to compare throughput.

| Warm prompt | Host rows | Device rows |
|---|---:|---:|
| Wall seconds | 31.762 | 23.831 |
| Kernels only | 13.570 | 13.632 |
| Copies only | 11.744 | 4.771 |
| Overlap | 1.181 | 1.156 |
| Neither | 5.267 | 4.272 |
| H2D GB | 243.931 | 160.353 |
| D2H GB | 83.703 | 0.125 |
| Local D2D GB | 0 | 83.578 |
| Peer GB | 97.690 | 97.690 |
| Kernel launches | 514,685 | 514,685 |

Each direction lost 83,578,060,800 bytes of host traffic. Local device
copies consumed 94 ms cumulative across both cards. Attention callbacks
fell from 8.782 to 6.818 s and expert callbacks from 17.450 to 14.998 s.
The expert stage still includes 3.049 s with both devices idle.
Pageable uploads across all stages carried 96.035 GB in 5.518 cumulative
device seconds, pinned uploads 64.318 GB in 1.178 s. Peer traffic used
1.809 s. These durations overlap. The next comparison should isolate
overlap of expert staging with current-layer work. Eliminating even
all 4.771 copy-only seconds at fixed compute and idle time would only
yield 1.25×. Further gains require reducing exposed compute or idle
intervals. The 79,854 leading GEMMs and 66,502 NVFP4 expansions still
accounted for 7.201 and 3.300 cumulative seconds respectively.

### Expert upload exposure by layer

At 6a846d8 the analyzer intersects the union of H2D uploads with
the kernel union on either GPU inside each synchronous expert callback.
A copy is exposed here whenever neither GPU runs a kernel. This is
an upper bound on the removable interval because CPU work may overlap.
Count portable pinned transfers reported as kind 10 from host source 1
as H2D. Filter by the six possible weight and scale copy sizes.
A threshold alone had included 169,869,312 bytes of first-request
router loads (48 × 384 × 4,608 × 2). For device rows require exact
reconciliation with the per-request expert counters.

Repeat `tools/analyze_small_campaign.py` on `dns/ns/long21800.sqlite`
against `dlong/drows1/long21800` and `pinmxns/ns/long21800.sqlite`
against `pinmx/mx/long21800` under the raw root. See `pinmxns/base.json`
and `pinmxns/ns.json`. In the last prompt, sum `expert_uploads` over
the first 120 callbacks (40 layers × three windows) and the last 24.

| Warm prompt | Layers | Pageable GiB | Pinned GiB | Exposed seconds | Overlap seconds |
|---|---|---:|---:|---:|---:|
| Delayed | 0–39 | 29.97 | 53.11 | 0.930 | 0.816 |
| Delayed | 40–47 | 59.01 | 6.79 | 1.992 | 0.337 |
| MX pins | 0–39 | 82.89 | 0 | 2.059 | 0.887 |
| MX pins | 40–47 | 7.19 | 58.76 | 0.692 | 0.341 |

Moving the pins saved 1.300 s in the last eight layers but added
1.129 s in the first forty. Almost all exposed upload time occurred
in the first window of each layer (2.897 of 2.922 s for delayed,
2.745 of 2.751 s for MX). The warm expert callbacks took 14.998
and 14.932 s. See the [timing reversal](inkling2-small-streaming.md#reassigning-the-pinned-budget-to-mxfp8-layers).

### Wider expert windows

Compare the second prompt in `$RAW/pinmxns/base.json` (8K, original
delayed pins) and `$RAW/wideprof/ns.json` (16K, same policy). Both
use 21,800 positions. The 16K profiler replay matched both reference
logit hashes and recorded zero process swap at the prompt boundaries.

| Measurement | 8K | 16K |
|---|---:|---:|
| Profiled wall s | 23.831 | 22.419 |
| Expert callbacks | 144 | 96 |
| Expert callback wall s | 14.998 | 14.220 |
| Idle in expert callbacks s | 3.049 | 3.237 |
| Expert uploads exposed s | 2.922 | 2.788 |
| Expert uploads overlapping kernels s | 1.153 | 1.599 |
| All kernel launches | 514,685 | 426,154 |
| Leading FP16 GEMM calls / cumulative s | 79,854 / 7.201 | 54,808 / 6.829 |
| NVFP4 expansion calls / cumulative s | 66,502 / 3.300 | 45,672 / 2.283 |
| Peer pack and unpack cumulative s | 0.230 | 0.208 |

Wider grouping removed 31% of NVFP4 expansions. GEMM calls also
fell by 31%, but their device duration fell only 5%. More upload
time overlapped kernels despite higher upload volume. The idle
portion of the expert stage grew. These individual captures show
less GPU work, while the [unprofiled repetitions](inkling2-small-results.md#comparing-8k-and-16k-expert-windows)
do not establish a reliable throughput gain. Investigate scratch
lifetimes and larger GEMM efficiency before increasing width again.

### Route handoff and peer returns

The [striped analyzer](../../tools/analyze_small_campaign.py) recognizes
four peer copies per expert callback in order. The input extent fixes
the expected number of 68-byte route packets. The order array fixes
the extent of the returned FP32 rows. For each callback the analyzer
subtracts the union of other recorded device activity from the interval
between the end of the router D2H copy and the start of peer input,
and independently from the return copy interval. This mode requires
the current mixed two-device protocol in every callback.

From the raw root with the updated tools, use the matching unprofiled
reference to verify predictions. Separately compare the two profiled
runs' cache counters. See `bulkep2/{dns,bulkep2}.json`.

```bash
for arm in dns bulkep2; do
  python3 -B tools/analyze_small_campaign.py --striped \
    "$RAW/$arm/ns/long21800.sqlite" "$RAW/singlelong1/drows1/long21800" >"$arm.json"
done
```

| Warm prompt, 144 expert callbacks | Original | Native ID snapshot |
|---|---:|---:|
| Profiled seconds | 23.831 | 21.542 |
| Expert callback wall s | 14.998 | 12.814 |
| Expert callback idle s | 3.049 | 0.801 |
| Idle between route packet and peer input s | 2.259 | 0.020 |
| Peer result copy without concurrent CUDA work s | 1.375 | 1.376 |
| Whole prompt kernel only s | 13.632 | 13.854 |
| Whole prompt copy only s | 4.771 | 4.791 |
| Whole prompt kernel and copy s | 1.156 | 1.136 |
| Whole prompt neither s | 4.272 | 1.761 |

The route gap is a subset of expert idle. Both traces agree on
21,800 input IDs, cold and warm logit digests, tensor-core pick
counts, hits, misses, evictions, upload bytes and pinned bytes by
GPU. Comparing the new trace with the unprofiled run initially
failed the strict eviction check. Both profiler runs evicted one
extra expert per GPU in the first prompt and uploaded an additional
17,915,904 bytes per GPU in the second. Keep the two measurement
classes separate. The new trace recorded zero swap at all four
prompt boundaries. The older trace lacks that field.

Per prompt each trace transferred 19,287,244,800 input bytes and
76,306,268,160 result bytes in the expert callbacks. Returning one
weighted FP32 sum per row would reduce the result bytes to the input
extent. At constant observed transfer rate this saves about 1.03 s
before additional local reduction work. It also changes the order
of additions. The native snapshot keeps rank order and requires
no such numerical change. The peer estimate remains hypothetical.

### One peer result per token

The [per-GPU sum experiment](inkling2-small-prefill.md#optional-per-gpu-sums)
replaces the index and packed-output copies with a single contiguous
FP32 tensor. The analyzer checks the size and copy count against
the declared profile. Compare the second profiled 21,800-token
request in `$RAW/bulkep2/bulkep2.json` and `$RAW/sum2/ns.json`.

| Measurement | Rank order | Per-GPU sums |
|---|---:|---:|
| Peer result bytes | 76,306,268,160 | 19,287,244,800 |
| Total peer bytes including inputs and handoffs | 97,690,315,680 | 40,654,732,800 |
| Exposed result copy s | 1.376 | 0.344 |
| Kernel only s | 13.854 | 13.882 |
| Copy only s | 4.791 | 3.747 |
| Overlap s | 1.136 | 1.145 |
| Neither s | 1.761 | 1.374 |
| Wall s | 21.542 | 20.148 |

The original 1.03 s estimate agrees with the observed exposed
copy reduction of 1.032 s. The separate reduction in idle time
cannot be attributed to the copy change. Routing differs across
profiles. Neither trace establishes a new arithmetic contract.

### NVFP4 expansion diagnostic

In the second `bulkep2/bulkep2.json` prompt, 66,502 NVFP4 weight
expansions consumed 3.323 s cumulative GPU time across both cards.
The 33,251 expert pairs each read packed weights and block scales
and write FP16 for 3 × 4608 × 2304 entries. At 2.5625 bytes per
entry this is about 827 GB/s of logical traffic per active kernel
second. Actual DRAM traffic depends on cache hits and store sectors.

The private `IFN_SMALL_VECTOR_UNPACK` build gives each thread eight
entries. Disassembly shows one 128-bit store in each kernel in
place of eight strided 32-bit stores for sixteen entries. Rebuild
with `bash operator.sh` and `bash build.sh` in `$RAW/vec1` on
core-1. The operator test substitutes `test/inkling2_small_unpack.cu`
for the projections translation unit and removes `-shared`.
Run `compute-sanitizer --tool memcheck --error-exitcode 7 ./unpack`
under the same reservation as the campaign.

Memcheck passed both shapes with every packed byte and nonnegative
finite block scale. All three 8K route traces and final logit arrays
matched `bulkep1/capture` byte for byte. Process swap reached
21,180,133,376 bytes at sampled boundaries. Discard these timings.
Keep disabled pending an uncontaminated profile and timing reversal.

### Concurrency of expert uploads

`tools/analyze_small_campaign.py --striped` additionally reports
`upload_overlap` for each marked prompt with expert callbacks.
The existing `expert_uploads` union answers whether *any* GPU ran
a kernel during an expert upload. Per-device exposure instead counts
upload time without a kernel on the receiving device. These can differ
when one GPU is computing while its peer uploads. The intersection of
both GPUs' upload intervals is the sum of their individual busy unions
minus the combined busy union. All durations use CUDA activity records.
Neither metric measures how much faster a future implementation will
run. A kernel can overlap DMA while competing for memory bandwidth.

Recompute under the [campaign environment](inkling2-small-results.md#reproduction).

```bash
for arm in sum2 combotrace; do
    python3 -B tools/analyze_small_campaign.py --striped \
      "$RAW/$arm/ns/long21800.sqlite" "$RAW/$arm/trial/long21800" > "$arm.json"
done
```

The reader rejects a replay whose predicted tokens or logit hashes
differ from its own timing run. Expert upload bytes must reconcile
with cache counters. The two profiles can differ from one another.
The first request includes RAM population. The second repeats the
same input with histories reset and prefix reuse disabled.

The original `combolong/ns` replay swapped 21,297,434,624 bytes
at the first prompt boundary. Reject its timings. `combotrace`
repeated just the trace with the same binary and a link to
`combolong/trial`. Both prompts had zero sampled process swap at
both boundaries. The predictions and logit hashes reproduced.

| Trace, seconds | Wall | Attention stage | Expert stage | Expert upload without kernels on either GPU | Both GPUs uploading |
|---|---:|---:|---:|---:|---:|
| Summed residual, first | 58.831 | 8.855 | 48.505 | 14.718 | 0 |
| Combined, first | 55.969 | 6.779 | 47.737 | 15.257 | 0 |
| Summed residual, repeat | 20.148 | 7.112 | 11.658 | 2.920 | 2.610 |
| Combined, repeat | 16.283 | 4.576 | 10.382 | 3.289 | 2.618 |

The repeat saved 2.536 seconds in attention including projections
and convolution, and 1.276 in the expert stage. Exposed expert copies
actually increased by 0.369 seconds. Combined arithmetic changed
routing, so the two traces do not isolate any individual kernel.

On the combined first pass, 223.35 GiB pageable and 59.97 GiB pinned
expert traffic passed through the serial staging path. Neither GPU
ran kernels or copies for 26.038 seconds across the entire prompt.
This includes host waits and preparation. It cannot all be assigned
to storage. On repeat, 89.25 GiB pageable and 59.91 GiB pinned moved.
GPU 0 overlapped 0.507 of its 3.367 upload seconds with local kernels,
GPU 1 overlapped 0.526 of 3.428. The uploads already overlap each
other much more than they overlap local compute.

Removing every exposed upload interval from the repeat with everything
else unchanged would leave 12.995 seconds (about 1,678 tok/s). This
optimistic subtraction cannot explain Maya's published time. Measure
[one-layer prefetch](inkling2-small-competitive-assessment.md#when-does-each-engine-move-experts)
alongside expert unpack and grouped product efficiency. The 66,658
`ifn_tc_unpack` launches accounted for 3.250 seconds of **summed**
device work, which overlaps across GPUs and cannot be subtracted
from wall time.

### Staging during attention

`pfatttrace/ns/long21800.sqlite` and `pfread/ns.json` use the same
host and GPU binaries as `combotrace`. Compare the first warm replay
with the same number of useful positions and identical final logits.
Both runs sampled zero process swap. A short descriptor transfer may
finish before an earlier weight copy that crosses the callback start.
The reader accounts for both GPUs in start order, checks completion at
callback end, and reconciles weight bytes over successive windows
including their preceding attention intervals.

| Warm metric, seconds | Demand only | Previous-window staging |
|---|---:|---:|
| Wall | 16.283 | 16.213 |
| Attention callbacks including submission | 4.576 | 6.134 |
| Expert callbacks including join | 10.382 | 8.217 |
| Both devices uploading simultaneously | 2.618 | 2.467 |
| Expert uploads overlapping any kernel | 0.889 | 0.961 |
| Expert uploads without kernels | 3.289 | 3.201 |
| Neither copies nor kernels | 1.432 | 1.628 |

The apparent 2.165-second expert-stage saving includes work shifted
into attention. Only 0.088 seconds of exposed upload time disappeared.
Both traces transferred 149.157 GiB. Sampling a single profiled repeat
cannot explain the full change in the unprofiled medians. A first pass
without history did no speculative uploads.

### Group size and tensor-core utilization

`tools/analyze_small_long.py --tc` matches the seven launches in
`ifn_maya_tc_range` per expert in device and stream order. The
decoder's single-component activation profile fixes the two products
to cuBLASLt algorithm 67 on the tested SM120 build. Check the gather
row count, weight expansion grids, both 64-column product geometries,
SwiGLU and scatter. Reconcile all 40 NVFP4 and 8 MXFP8 layers at
eight picks per position. Reject unfamiliar layouts. The report sums
device nanoseconds by format and row-count bucket. Buckets are upper
bounds with the preceding bucket excluded. The 8192 bucket covers
513 through 8192 rows.

From the [combined trial environment](inkling2-small-prefill.md#combined-one-component-trial),
use the same host library and change only the CUDA unpack flag.
The expert schedule remains demand-only with prefetch disabled.
Each pair of expert GEMMs computes 2 × 31,850,496 useful FLOPs per
assignment. Effective TFLOP/s divides that by the accumulated GEMM
time, including partially filled tiles. It is not a hardware counter
or a measure of whole-request throughput.

```bash
python3 -B tools/analyze_small_long.py --tc \
  "$RAW/combotrace/ns/long21800.sqlite" "$RAW/combolong/trial/long21800" >scalar.json
```

On the second 21,800-token prompt, 10,730 of 33,329 NVFP4 groups
had at most 16 assignments. Those groups covered 58,388 out of
6,976,000 assignments (0.84%). Their products delivered 5.3 useful
TFLOP/s over 0.696 cumulative seconds. Their expansion alone took
1.038 cumulative seconds. The 3,430 groups above 512 rows handled
4,009,125 assignments at 179.3 useful TFLOP/s. The latter spent
0.344 cumulative seconds expanding weights. The two groups together
illustrate the cost of expanding the same matrix regardless of demand.

### Vector expansion with single-component activations

The profile at `vtrace/ns` changes the CUDA compile flag
`-DIFN_SMALL_VECTOR_UNPACK` only. Both second prompts sampled zero
swap, matched logit hashes and transferred 149.157 GiB of expert
weights. Compare `vcalc/scalar.json` with `vtrace/ns.json` under the
campaign root. Regenerate the second report with the following command.

```bash
python3 -B tools/analyze_small_long.py --tc \
  "$RAW/vtrace/ns/long21800.sqlite" "$RAW/vcombo2/trial/long21800" >vector.json
```

| Warm metric at 21,800 positions | Scalar stores | Vector stores |
|---|---:|---:|
| NVFP4 gate/up expansion, cumulative GPU s | 2.113 | 0.481 |
| NVFP4 down expansion, cumulative GPU s | 1.137 | 0.256 |
| NVFP4 products, cumulative GPU s | 3.625 | 3.703 |
| MXFP8 expansion, cumulative GPU s | 0.180 | 0.180 |
| Wall s with kernels only | 9.844 | 8.818 |
| Wall s with copies only | 4.115 | 4.210 |
| Wall s with kernels and copies | 0.892 | 0.682 |
| Wall s without kernels or copies | 1.432 | 2.980 |
| Trace wall s | 16.283 | 16.690 |

Unpacking fell by 77.3% over the same 66,658 launches. Groups of
at most 16 rows still spent 0.699 cumulative seconds on products
and 0.235 on NVFP4 expansion. Idle time outside recorded CUDA runtime
calls increased from 1.065 to 2.011 seconds and idle time attributed
to synchronous cudaMemcpy from 0.118 to 0.644 seconds. Neither
attribution proves a specific host bottleneck. More idle time can
also result from shorter kernels exposing an existing wait. This
trace gives no end-to-end speedup. Use unprofiled reversals for
that decision.

### Probe direct packed products for short groups

The [Small diagnostic](../../test/inkling2_small_packed.cu) tests
whether fusing unpack with a warp-level matrix multiply avoids the
global FP16 matrix for tiny NVFP4 groups. Each warp owns eight output
channels. Keep a single accumulator chain across K. Compare every
FP32 bit against vector expansion plus the fixed cuBLASLt algorithm
67 on synthetic inputs, seed 8543, then check unused rows for writes.
Both K dimensions passed at every height from 1 to 16, including
Compute Sanitizer memcheck on core-1. No dispatch changes.

Reproduce with the combined build's flags under the same reservation.
Raw commands, timings and memcheck output live under `pkverify1`.

```bash
sed 's/-shared //;s/inkling2_small_cuda_projections.cu/inkling2_small_packed.cu/;s/-o nv.so/-o packed/' "$RAW/combo1/build.sh" >operator.sh
bash operator.sh
compute-sanitizer --tool memcheck --error-exitcode 7 ./packed verify
./packed
```

Median CUDA event microseconds per product over 11 samples of 40
repetitions on the same weights. Fixed arm order and hot buffers make
these a screening measurement only.

| Rows | Gate/up control | Gate/up packed | Down control | Down packed |
|---:|---:|---:|---:|---:|
| 1 | 55.62 | 50.25 | 30.30 | 17.50 |
| 4 | 55.66 | 53.42 | 31.53 | 18.40 |
| 8 | 51.80 | 55.47 | 27.54 | 19.47 |
| 16 | 41.16 | 58.54 | 25.80 | 20.86 |

Reject blanket replacement. Gate/up regresses at 8 and 16. Even
saving 13 microseconds on every one of the 10,730 short down groups
would recover about 0.14 cumulative GPU seconds before overlap.
No full-prompt, tail-latency or allocation benefit established.

### Router cutoff and layer locality

The [cutoff trial](inkling2-small-results.md#yielding-to-the-router-during-previous-window-prefetch)
has two matched Nsight traces in `pfyns1`. Its run.sh invokes
`profile-extended` with `PREFETCH_YIELD=0` and then 1. Compare only
the first warm request in each process. The analyzer reconciles
expert H2D bytes against physical uploads and compares prompt IDs,
output IDs and logit hashes to `pfmap1/trial/long21800`.

```bash
for i in 0 1; do
    python3 -B tools/analyze_small_long.py --tc "$RAW/pfyns1/ns$i/long21800.sqlite" \
      "$RAW/pfmap1/trial/long21800" >"label$i.json"
done
```

| Warm wall intervals in seconds | Wait | Yield |
|---|---:|---:|
| Kernel only | 9.672 | 9.406 |
| Copies only | 3.985 | 3.717 |
| Kernel and copy | 0.928 | 1.182 |
| Neither | 1.222 | 1.455 |
| Total | 15.807 | 15.761 |

Expert uploads alone occupied 3.136 vs 2.870 seconds without any
kernel. Uploads overlapping kernels rose from 0.926 to 1.179 seconds.
The additional 0.233 seconds with neither kernels nor copies largely
offset the drop in exposed transfers. A single trace per arm cannot
identify a causal relationship. Both devices were simultaneously
active for 6.378 vs 6.380 seconds.

[The layer loop](../../test/inkling2_small_text.c) visits windows
of 8,192, 8,192 and 5,416 rows **within each layer**. Label each
entry of `expert_uploads` by zero-based layer, window, token offset and
row count. Each interval includes the preceding attention work.
A one-row remainder borrows one position from its preceding window.
The following two partitions cover the same activity independently.

| Partition | Wait GiB | Yield GiB | Wait exposed s | Yield exposed s |
|---|---:|---:|---:|---:|
| Layers 0–15 | 0 | 0 | 0 | 0 |
| Layers 16–31 | 37.49 | 37.49 | 0.854 | 0.744 |
| Layers 32–47 | 111.66 | 111.66 | 2.282 | 2.126 |
| Window 0 across layers | 146.63 | 142.41 | 3.126 | 2.824 |
| Window 1 across layers | 2.52 | 5.12 | 0.010 | 0.041 |
| Window 2 across layers | 0 | 1.63 | 0 | 0.005 |

Within layers 32–47, the eight MXFP8 layers alone account for
66.01 GiB, including 59.68 GiB pageable, and 2.032 vs 1.940 exposed
seconds. Target their first window for earlier transfer scheduling.
Saving the entire final window's exposed uploads could recover only
about 5 ms in the cutoff trace. Any earlier staging must protect
in-flight experts from scan eviction and preserve the bounded cache.

### Did earlier MXFP8 uploads leave more kernels ready to run?

For each 21,800-token trace, take the second request in one fresh
process. Count the union of expert DMA time with no running kernel on
either device. Correlate each kernel with its CUDA runtime call. Expand
the kernel interval back to the earlier of API return and GPU start,
then to API entry. Differences between the unions give three disjoint
parts of the exposed time, in seconds.

| Schedule | Exposed | No outstanding launch | Call in progress only | At least one launch returned |
|---|---:|---:|---:|---:|
| Router cutoff | 2.870 | 2.058 | 0.788 | 0.024 |
| Earlier MXFP8 | 2.717 | 1.518 | 1.168 | 0.031 |

Earlier staging moved 1,401 uploads (46,016,999,424 bytes) forward.
The no-launch interval shrank by 540 ms, but time inside launch calls
grew by 380 ms during exposed DMA. These categories describe host
submission progress. They cannot establish why a launch took time or
whether a stream dependency blocked execution. Layer labels identify
the active layer at copy time, which can differ from the destination.

Prompt wall time changed from 15.761 to 15.511 s under tracing.
Attention callbacks took 6.053 vs 6.805 s and expert callbacks took
8.322 vs 7.292 s. These overlap the DMA accounting above. This
single diagnostic did not predict [sustained performance](inkling2-small-results.md#next-layer-mxfp8-staging).

Use the router cutoff exports with mapped pages, prompt prefetch
and yield enabled. The two captures were separate sessions on core-1.
The second was diagnostic only after the timed trial failed its
activity check.

```bash
PREFETCH_NEXT_MX=0 LENGTH=21800 OUT="$RAW/pfyns1/ns1" bash tools/benchmark_small_campaign.sh profile-extended
PREFETCH_NEXT_MX=1 LENGTH=21800 OUT="$RAW/mxdiag1/ns1" bash tools/benchmark_small_campaign.sh profile-extended
python3 -B tools/analyze_small_submit.py "$RAW/pfyns1/ns1/long21800.sqlite" >reference.json
python3 -B tools/analyze_small_submit.py "$RAW/mxdiag1/ns1/long21800.sqlite" >submit.json
```

## Distinct expert staging at 21,800 positions

Compare the second prompt from `asyncbase1` and `aggns1` on core-1.
Use the same compact 16K build as the [timing runs](inkling2-small-results.md#collapse-repeated-expert-touches-during-protected-scans).
The first trace analysis rejected genuine gathers larger than 8K.
Reanalyze the same SQLite export with the window-aware reader from
`e537851` or later. Both traces have 27,520 complete expert groups.

```bash
# From the corresponding run directory with the environment in run.sh
LENGTH=21800 OUT="$PWD/ns1" bash tools/benchmark_small_campaign.sh profile-extended
# Use agglong1 instead of tvc16 for the candidate.
python3 -B tools/analyze_small_long.py --tc ns1/long21800.sqlite \
    ../tvc16/trial/long21800 >ns1.json
python3 -B tools/analyze_small_submit.py ns1/long21800.sqlite >submit.json
```

| Warm Nsight timeline, seconds | Original | Distinct touches |
|---|---:|---:|
| Prompt | 14.593 | 13.147 |
| Kernel only | 6.830 | 6.927 |
| Copy only | 4.122 | 4.101 |
| Both | 1.059 | 1.085 |
| Neither | 2.582 | 1.035 |

The four activity rows partition the union across devices. Within
the 96 expert callbacks, wall time fell from 6.379 to 4.869 s and
idle time from 1.855 to 0.341 s. The 8,256 attention callbacks took
6.875 and 6.937 s. Exposed expert copies occupied 3.286 and 3.272 s
within the copy-only intervals. Both arms uploaded 59.91 GiB pinned
and 90.72 GiB pageable expert data. The observed benefit came from
closing idle gaps. Copy overlap barely changed.

On the candidate, 1.831 s of exposed copies occurred in the eight
MXFP8 layers, with 59.65 GiB of pageable uploads. Across all layers,
1.792 s of exposed copies had no outstanding correlated kernel launch,
1.438 s had a launch in progress and 0.041 s had a returned launch.
These are submission states, not proof of why a GPU waited. Test
bounded, event-ordered slot publication against the synchronous path.
Keep the source pages and descriptors alive through completion,
including cancellation and error exits. Measure fresh, partially
backed windows separately from fully backed repeats.

## Bounded asynchronous recycled-slot uploads

[Small experiment 52f5610](../../experimental/small/cuda/inkling2_small_cuda_projections.cu).
Maya [queues uploads and waits by group](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L1443-L1518).
Our hypothesis was that wave-level copy dependencies could hide a
substantial share of the 3.272 s exposed in the preceding trace.
Even perfect overlap at fixed durations would save at most that
amount, roughly a 33% speedup on this instrumented run.

Build the compact 16K vector configuration with the extra
`-DIFN_SMALL_SCAN_DMA` flag. The default binary retains synchronous
uploads. On protected, RAM-backed scans, each GPU queues the four
slices of each recycled allocation on a private nonblocking stream.
Descriptors keep their existing publication fence. A compute wave
waits on the copy event before consuming any pending weights.
At most 24 recycled slots per stripe may be outstanding. Each worker
drains in its finally path before lending the RAM bank back, including
prefetch yield and failure. New allocations and windows needing
serial eviction keep the synchronous copy path.

Repeat the preceding trace commands with `dmans1/run.sh` and
`dmalong1/trial/long21800` as the reference. Both timelines contain
27,520 expert groups. The second prompt has the following costs.

| Warm prompt | Original | Async |
|---|---:|---:|
| Wall seconds | 13.147 | 13.080 |
| Both kernels and copies active, s | 1.085 | 1.187 |
| Exposed expert copies, s | 3.272 | 3.173 |
| Exposed in final eight layers, s | 1.831 | 1.735 |
| Attention callbacks, s | 6.937 | 5.535 |
| Expert callbacks, s | 4.869 | 6.218 |
| cudaMemcpy calls | 29,723 | 12,399 |
| cudaMemcpyAsync calls | 34,761 | 52,140 |
| cudaStreamWaitEvent calls | 0 | 56 |

The two callback costs move in opposite directions and include
background staging. The direct gain in exposed copies is only
99 ms. Deferred predictions increased from hundreds to thousands
per prompt. Pinning, slot allocation, per-descriptor synchronization
and the actual placement of copies still constrain overlap. The
implementation is an experiment. A follow-up should compare
per-size slot pools and event-ordered descriptor updates, tracking
bytes completed before routing and the tail after routing separately.

## Slot reuse versus descriptor publication

Use the second prompt from `dmans1/ns1/long21800.sqlite` with the
16K DMA build. Count copies of 48 bytes (the resident weights
descriptor size) with copyKind 1 inside the NVTX prompt range.
Match correlation IDs to CUPTI runtime rows, ordered by start,
then check the next call on the same globalTid. This size-based
classification could include other payloads of exactly 48 bytes.

The 14,828 small copies consumed 14.99 ms of cumulative device work.
Their host calls took 72.42 ms in aggregate. For 14,827 calls the
immediately following operation was a stream synchronization,
totaling another 95.40 ms. The same trace has 2,901 cudaMalloc
and 3,268 cudaFree calls totaling 1.721 s across host threads.
These are overlapping intervals. Within the GPU-idle partition,
only 39 ms and 48 ms were attributed exclusively to malloc and
free, respectively. Removing even every descriptor call and its
immediate wait at fixed surrounding costs could directly recover
only about 1.3% of the 13.080 s trace. Indirect overlap changes
would require separate evidence. Retain the publication fence.

### Experiment with size-specific slots

[Maya's allocation strategy](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L785-L869)
allocates slot pools by payload size. In `690bfe2` we test the
reuse mechanism independently of arena allocation. Small grows
each class on demand, permits a separate MXFP8 byte cap and keeps
each allocation individually owned. At a class limit the newest
unprotected matching slot is retired and recycled. Both classes
remain subject to the same global free-space reserve. With no
split requested the cache remains shared. Scope is one prediction
in the protected scan experiment only.

Equal slots per layer suggest roughly 27% of bytes for the final
eight layers. An alternative 50% share favors the heavier transfers.
A demand-only replay used effective GPU budgets of 68 and 73 GiB
and the four 16K captures from `readycap2/dma`, twice in order.
Within each layer, remove requested keys from their device and
size pool, evict newest remaining entries to fit, then restore the
requested keys. This approximation excludes prediction and pressure.
It estimated about 42 versus 11 GiB of MXFP8 transfers on revisits
for 27% versus 50%. The actual timing runs include both effects.

For each run, let N be the sum of both devices' prefill misses plus
completed prefetch uploads. The controller removes all speculative
uploads from demand misses. Let T be total expert upload bytes.
The two payloads have sizes A = 4,608 × 6,912 × 9/16 for NVFP4
and B = 4,608 × 6,912 × 33/32 for MXFP8. Validate that
(T − N × A) / (B − A) is integral and in [0, N]. This gives the
MXFP8 upload count. N minus both devices' reused slots gives fresh
expert allocations. These metrics cover the expert path only.

### Which kernels run without overlap?

For the experimental one-component profile, use the two existing
Nsight exports. This analysis requires no GPU reservation. Write the
new summaries outside the checkout and preserve the original captures.

```bash
python3 -B tools/analyze_small_long.py --tc \
  "$RAW/ranknsctl1/ns1/long21800.sqlite" "$RAW/ranklongreturn1/trial/long21800" >control.json
python3 -B tools/analyze_small_long.py --tc \
  "$RAW/rankns1/ns1/long21800.sqlite" "$RAW/ranklong1/trial/long21800" >candidate.json
python3 - control.json candidate.json <<'PY'
import json, sys
from collections import Counter
for path in sys.argv[1:]:
    with open(path) as f:
        cold, warm = [r for r in json.load(f) if r["phase"] == "ifn_prompt"]
    for phase, run in (("first", cold), ("repeat", warm)):
        seconds = Counter()
        for row in run["kernel_partition"]:
            names = {row["gpu0"], row["gpu1"]} - {""}
            if names and not row["copy"]:
                key = next(iter(names)) if len(names) == 1 else "mixed"
                seconds[key] += row["ns"] / 1e9
        print(path, phase, seconds.most_common(12))
PY
```

Each `kernel_partition` cell reports elapsed nanoseconds once across
both devices. An empty device label means no kernel ran there.
The copy flag covers recorded memcpy on either card. The seven
launches in each validated expert group identify the projection
direction even when cuBLAS uses the same symbol for both products.
Unrelated kernels keep their short names. Simultaneous distinct
operations on one card have a joined label. Summing by kernel
alone would count concurrent launches more than once.

The example ranks intervals with no concurrent copy. If the same
operator runs on both GPUs, its time appears once. Distinct operations
on opposite cards are grouped under `mixed`. These intervals describe
the observed schedule. A kernel change can also move later work or
expose a waiting transfer, so verify any speedup with untraced runs.

#### Results for the retained-expert trial

Ran the comparison above at `55bdcb5` on core-1. Raw JSON in
`partition55/{control,candidate}.json`. Both trace replays reconciled
their inputs, predictions, logit hashes and expert transfer counts
with the matching timing arms. Times below are wall seconds on
the second 21,800-position prefill. Each interval belongs to one
row. Copies include all recorded memcpy operations on either GPU.

| Kernel activity | Control alone | Control with copies | Keep 32 alone | Keep 32 with copies |
|---|---:|---:|---:|---:|
| Expert group on one card | 0.636 | 0.139 | 0.447 | 0.212 |
| Expert groups on both cards | 1.944 | 0.226 | 1.655 | 0.600 |
| Attention including bias, packing and scores | 1.435 | 0.353 | 0.987 | 0.811 |
| Other nvjet products | 1.047 | 0.276 | 0.676 | 0.653 |
| Frame kernels | 0.838 | 0.043 | 0.777 | 0.108 |
| Router dense tile | 0.412 | 0.060 | 0.325 | 0.150 |
| Stripe reduction | 0.108 | 0 | 0.106 | 0 |
| Other or mixed kernels | 0.396 | 0.087 | 0.284 | 0.203 |
| No kernel | 1.109 | 3.993 | 0.749 | 2.037 |

For this grouping classify validated NVFP4 and MXFP8 operations as
expert groups. Attention includes names containing flash, score_tile,
clip_queries, grouped_values or attention_state. Group remaining
nvjet names separately from split-K reduction. Frame names start
with ifn_frame. Mixed means different categories overlapped.

The trial spent 2.255 of 2.914 expert-only-category seconds executing
experts on both GPUs. Scatter consumed 184 ms cumulative device time,
so removing it alone cannot explain a multi-second difference.
On first use the trial took 32.001 s and spent 13.620 s without
a kernel or copy. Of that idle interval 10.789 s coincided solely
with cudaHostAlloc runtime calls. The 3,420 calls totaled 10.898 s.
On the warm replay the corresponding idle attribution was zero.
This motivates a separate test of the host pin budget. It does
not establish that reducing pins will improve warm performance.

### Sustained decode after 8K C prefill

Raw `hottrace1/run.sh` on core-1 starts from `968822c`. Same
`peerd1` binary, layer-local continuation and 512 outputs as
`peerd512ctrl`, one request. The scratch wrapper accepts
`TC_OUTPUTS=512` with `profile-extended`, uses one repetition and
adds three nested `ifn_segment` NVTX ranges to `ifn_decode`.
Set `NSYS_NVTX_PROFILER_REGISTER_ONLY=0` and add
`--capture-range=nvtx --nvtx-capture=ifn_decode --capture-range-end=stop`
to the usual CUDA/NVTX Nsight Systems command. The first and full
digests, TC picks and all 512 tokens matched. The capture took
30.43 s for decode vs 29.91 s in the untraced control. Use
`analyze_small_campaign.analyze` on each range in the exported
SQLite file. Results in `seg{0,1,2}.json`. Durations below are
disjoint unions across both cards in ms per useful step.

| Steps | Wall | Kernels alone | Copies alone | Both | Neither | H2D MiB/step | Launches/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1–63 | 100.83 | 33.89 | 37.63 | 0.87 | 28.43 | 1298.40 | 1173 |
| 64–127 | 55.14 | 31.45 | 9.75 | 0.52 | 13.42 | 343.78 | 1111 |
| 128–511 | 53.52 | 31.45 | 8.45 | 0.39 | 13.23 | 297.17 | 1105 |

The last range had zero concurrent device activity. Of the time
with neither copies nor kernels, 7.50 ms per step occurred outside
CUDA runtime calls. The largest kernel totals per step were
`ifn_small_grouped_values` (11.482 ms across 48 launches),
BF16 linear (8.388 ms across 401), and exact expert projection
(8.333 ms across 117.46). The original value kernel launches only
24 blocks per single query for the two-head grouping. Eliminating
all its runtime at fixed other costs would increase throughput
from 18.68 to 23.79 tok/s on this traced interval. A shorter
value pass is worthwhile, with a limited solo ceiling.

### Single-query value distribution

The previous Small-only kernel computed two heads and all 128
channels per block. An 8K-plus single query consequently launched
24 blocks with a dependent loop over every position. We compared
launch shapes on GPU 0 with three warmups and twelve CUDA events
per shape using the 28 single-query attention fixtures. Every
measured case matched the scalar FP32 reference bytes. Medians in
µs per complete single-query attention call, including score
formation, normalization and gating.

| Shape | Sliding at 21,800 | Global 8,193 | Global 21,800 | Global 32,768 |
|---|---:|---:|---:|---:|
| Original earlier control | 91 | 523 | 2594 | 4493 |
| One head, 32 channels, unroll 128 | 61 | 288 | 1216 | 2397 |
| Shared 32 positions × 32 channels | 55 | 240 | 746 | 1720 |
| Shared 64 × 32 | 53 | 221 | 692 | 1635 |
| Shared 128 × 32 | 57 | 252 | 721 | 1679 |
| Shared 64 × 64 | 63 | 301 | 1092 | 2239 |
| Shared 64 × 128 | 81 | 449 | 1654 | 3090 |
| Original later control | 90 | 524 | 2586 | 4482 |

Raw directories `valuegrid1` and `valuegrid2` include all variants
and repeated control timings. The chosen kernel launches 192 blocks.
Each uses eight warps to compute products for a 64-position tile
into 8 KiB of shared memory. One warp accumulates those products
in causal order, including a bounded tail. Explicit FP32 operations
retain the reference build's separate multiply and add. This requires
the same contiguous KV contract as the tiled decode control.

`products1` failed to compile due to a leftover template parameter.
The corrected `products2` fixture and shared library use only
`-DIFN_SMALL_DECODE_PRODUCTS` in addition to the flags in
`attstep2/operator.sh` and `peerd1/build.sh`, respectively.
The fixed shape also enables tiled single-query scores from position
count 1,024. The complete global attention call at 1,024 / 4,096 /
8,192 took 54 / 126 / 221 µs versus 117 / 422 / 831 in the earlier
`attstep2` fixture. At 21,800 it took 695 µs. CUDA 13.5 memcheck
reported zero errors on the 28-case fixture. Library SHA-256
`ecf65e25d3e37719f91d470536539af1f9eb926939bd7aac69b9024b98ae9216`.

The matching `hottrace2` capture uses `6fd8303` and the same
measurement method as `hottrace1`. Every generated token and both
logit hashes matched the untraced candidate. Time per step in ms.

| Steps | Wall | Kernels alone | Copies alone | Both | Neither |
|---|---:|---:|---:|---:|---:|
| 1–63 | 91.47 | 24.58 | 37.71 | 0.86 | 28.32 |
| 64–127 | 45.72 | 22.08 | 9.76 | 0.53 | 13.35 |
| 128–511 | 43.94 | 21.93 | 8.46 | 0.39 | 13.17 |

In steps 128–511 the value kernel fell to 1.951 ms per step
from 11.482. The 9.531 ms kernel difference accounts for nearly
the entire 9.58 ms change in wall time. Launch counts and copy
volumes matched. BF16 linear took 8.389 ms, expert projection
8.335 ms and time outside the CUDA runtime with neither device
active was 7.49 ms. Both cards were never active simultaneously
in this interval. At these durations, removing all exposed copies
would only raise the traced rate to 28.2 tok/s. Exceeding 40
requires reducing kernel or submission costs as well. See the
[untraced results](inkling2-small-results.md#single-query-attention-with-staged-fp32-products).

To reproduce with step-level markers, use the same campaign
environment, weights and GPU guards as `prod512c` with a fresh
output path and the matching untraced run in `REFERENCE`.

```sh
TC_OUTPUTS=512 DECODE_LOCAL_LRU=1 NO_PEER_ACCESS=1 LENGTH=8192 \
  bash tools/benchmark_small_campaign.sh profile-extended
python3 tools/analyze_small_campaign.py "$OUT/long8192.sqlite" \
  "$REFERENCE/long8192" --continuation > "$OUT/segments.json"
```

This captures the first request's decode only. Ranges start with
the first scalar call and end with the last call in each segment,
including the gaps between calls. The initial LRU reorder before
the first step is outside these markers. One marker per actual
decode step is required. The analyzer rejects a mismatched untraced
configuration or divergent predictions, logits or TC dispatch.

`hottrace3` exercised these commands against `prod512c` and
passed. Sustained steps 128–511 took 16.87325 s, within 1 ms
of the earlier block-marked capture over 384 steps.

### Scalar decode gaps and BF16 projections

On core-1, repeat the preceding command on the same 8,192 C prompt
and 512 outputs. Raw captures are in `hottrace3` (step ranges) and
`hottrace4` (added synchronous callback ranges on 6423702). Both
matched `prod512c` including the full logit digest. The following
groups cover all 401 calls per step to
`ifn_cuda_linear_bf16_nosmem_t_kernel` in steps 128–511 of
`hottrace3`. Group CUPTI kernels by grid X, count four output rows
per block and trim the vocabulary tail. Multiply rows by input
width and two bytes. O reads 6,144 channels, all others 4,608.

| Projection | Grid X | Calls/step | Weight MB/step | GPU ms/step | Effective TB/s |
|---|---:|---:|---:|---:|---:|
| Q and gate | 1536 | 96 | 5435.82 | 3.527 | 1.54 |
| O | 1152 | 48 | 2717.91 | 1.795 | 1.51 |
| Head | 50015 | 1 | 1843.73 | 1.121 | 1.65 |
| K and V | 256 | 96 | 905.97 | 0.813 | 1.11 |
| Relative | 192 | 48 | 339.74 | 0.377 | 0.90 |
| Router | 96 | 48 | 169.87 | 0.329 | 0.52 |
| Sink | 12 | 48 | 21.23 | 0.321 | 0.07 |
| Dynamic taps | 8 | 16 | 4.72 | 0.106 | 0.04 |

The effective rates count logical weight bytes. Actual DRAM traffic
and cache residency require hardware counters. Streaming 11.439 GB
once at the nominal single-card 1.792 TB/s would take 6.38 ms
against 8.39 ms observed. The cards execute sequentially here.
Even this idealization saves only about 2 ms of 43.94 ms. Sharing
weight reads across useful predictions has more potential.

For `hottrace4`, inspect `segments.json` entry 2, field `callbacks`.
Divide by 384. Intersect each synchronous host interval with the union
of kernels and transfers on both devices, counting overlap once.

| Interval | Wall ms/step | Both devices inactive ms/step |
|---|---:|---:|
| Layer load callback | 0.081 | 0.081 |
| Between layer load and attention | 1.913 | 1.913 |
| Attention callback | 13.242 | 1.013 |
| Between attention and post-router callback | 1.600 | 1.600 |
| Router, experts and post-convolution callback | 23.471 | 6.059 |
| Handoff | 0.052 | 0.042 |
| Head callback | 1.209 | 0.072 |
| Before layer load | 2.630 | 2.630 |
| Other gaps | 0.056 | 0.056 |

Total 44.25 ms including instrumentation, up about 0.7% from the
step-only trace. Of the 2.630 ms before layer loads, 2.467 ms is
between the previous head callback and the next step's first layer
(383 transitions). The median such gap was 2.491 ms. This includes
the 200,058 scalar softcaps, digest, ordered greedy scan and setup.
The remaining 47 transitions per step account for only 0.163 ms.
Do not attribute the entire gap to weight loading. The two gaps
around attention include CPU residual, depth and normalization work.
The largest remaining inactive interval lies inside expert dispatch.

Group the same capture's 18,432 post-router windows by layer
(index modulo 48). Count only fully enclosed expert linear kernels
and H2D copies of at least 331,776 bytes, including mapped transfers
(kind 10). These are component sums inside the callback, potentially
overlapping. The copy filter is a payload proxy for this trace.

| Layers | GPU | Callback ms/step | Expert linear ms/step | Large H2D ms/step | Large H2D MiB/step |
|---|---:|---:|---:|---:|---:|
| 0–23 | 0 | 6.442 | 3.431 | 1.208 | 34.127 |
| 24–39 | 1 | 10.054 | 3.154 | 4.129 | 154.841 |
| 40–47 | 1 | 6.974 | 1.757 | 3.216 | 105.964 |

GPU 1 carries 88.4% of these bytes. The last eight layers alone
do not explain the skew. See the [placement replay](inkling2-small-results.md#fixed-budget-layer-cut-replay).

### Can the existing prefill frame projections accelerate scalar decode?

The two gaps around attention in `hottrace4` sum to 3.513 ms per
step. Even eliminating both would only move a 43.94 ms step to
40.43 ms (24.7 tok/s). This is an upper bound on the opportunity
from moving the work in these gaps alone.

On core-1, `framestep3` times `ifn_frame_project` after input
packing and one warmup, with 16 calls per layer and phase.
`framestep4` stages independent channel products into 18 KiB
of shared memory per block and folds them on one thread in the
original order. Both include the host libm score round trip.
Allocation, initial upload, packing, final export and comparison
are excluded. Values are the sums of 96 mean times, in ms for the
whole row group. Inputs are synthetic (seed 13). Each run checked
both phases of all 48 layers against the CPU implementation and
tested rejection and recovery after an infinite gain.

| Rows | Existing projection | Parallel products with ordered sum |
|---:|---:|---:|
| 1 | 25.370 | 5.091 |
| 2 | 25.841 | 5.109 |
| 4 | 26.186 | 5.180 |
| 8 | 26.552 | 5.493 |
| 16 | 26.633 | 5.723 |
| 32 | 26.900 | 7.161 |
| 128 | 28.677 | 11.323 |

The candidate already exceeds the entire singleton gap with inputs
resident. Keep CPU frame preparation for scalar decode. At two rows
the arithmetic costs 2.55 ms per row. That leaves under 1 ms per row
for gathering and returning state if replacing two serial CPU calls.
The existing independent pipeline does not dynamically gather rows.

The scratch implementations and build commands remain in the campaign
directories above (`run.sh`, `frame-*.csv`). For a fresh numerical check
with either instrumented shadow library, run the following from the
checkout with the library path in `HOST`.

```sh
for rows in 1 2 4 8 16 32 128; do
    python3 -B test/inkling2_small_cuda_frame.py "$HOST" --rows "$rows" || exit 1
done
```

The bracketed repeat in `lanecheck1` ran all seven sizes on each
arm. One row took 25.350 / 5.083 / 25.337 ms and two rows took
25.699 / 5.111 / 25.700 ms (control / candidate / control).
All 2,016 layer-phase checks passed. The decision for singleton
decode stands. No experimental frame kernel entered the runtime.

## Two-card decode latency by dependency · 16 December

The [independent-pair captures](inkling2-small-batching.md#where-the-second-card-helps-and-where-it-waits)
contain 6,096 joint callbacks per arm. Group device events by enclosing
callback and device. An upload is one of the six bank sizes checked by
`analyze_small_campaign.py --paired`. Each projection wave has one
activation separating equal counts of up and down kernels. The last
wave in a callback with misses consumes the newly uploaded experts.
The diagnostic scripts live under `$RAW/pairreturn8a`. Run with Python 3
from there. Pass `../stripeprof2/joint ../stripeprof1/parallel` to
`pair_timing.py`. The other three scripts use the sibling paths directly.

| Median by device and callback, µs | Joint layer owner | Striped concurrent |
|---|---:|---:|
| Entry to first weight copy on that GPU | 223.5 | 447.1 |
| First copy start minus last resident down end | −279.4 | +96.3 |
| Last copy end to first missing up start | 34.7 | 70.9 |
| Absolute skew between final uploads, both devices missing | — | 686.0 |

In 73.8% of 7,513 striped device visits with both waves the first copy
started **after** the last resident kernel finished. The local rate was
26.1% of 4,796. In 2,495 visits both cards uploaded weights. Advancing
the faster card's missed projections by the upload skew could shift at
most 0.140 s of that work into the other GPU's copy window, summed over
visits (`pair_bound.py`, minimum of skew and earlier GPU's missing
projection span). The gain on the critical path could be much smaller.

`pair_wall.py` partitions the 5,029 striped callbacks with misses from
entry through route selection (0.491 s), to first weight transfer
(1.933 s), through final weight transfer (9.380 s), through final
expert projection (0.704 s), to ordered combine (0.247 s) and through
exit (0.085 s). The first-to-last transfer span includes intervening
launches, gaps and resident work. Its duration exceeds the DMA union.
The corresponding spans for 4,804 local callbacks with misses were
0.141, 1.618, 9.621, 0.639, 0.001 and 0.068 s.

`pair_pin.py` divides bytes by cumulative device copy time separately
by source kind. Striped pageable copies moved 184.32 GiB at 21.44
GiB/s and pinned copies moved 60.62 GiB at 52.69 GiB/s. The layer
owner reached 27.89 and 52.70 GiB/s respectively. Pricing pageable
copies at the observed pinned rate while retaining all per-GPU gaps
and taking the later finish per callback gives 6.04 s instead of
9.38 s striped. This sensitivity estimate ignores shared bandwidth
contention and the cost of staging or pinning. It does not justify
locking the whole checkpoint. `pair_layers.py` shows pageable traffic
distributed across the model, including 49.71 GiB on layers 0–7 and
25.30 GiB on layers 44–47. Moving a single pin range cannot cover it.

The paired analyzer reports `pair_refills` for direct reproduction of
the source totals, first-to-last window and final-upload skew. The
first upload on **either** GPU began at median +402.7 µs striped.
The table above counts each participating device separately. Both
captures passed the 48-callback check per step and per-card byte
reconciliation.

### Two separate scheduling experiments

Start with `stripepaircheck1` and the [pair recipe](inkling2-small-batching.md#reproducing-the-pair-experiments)
using `TC_PAIR=parallel TC_TURNOVER=0`. Use `tc8pair1/serial` as
the correctness oracle. Archived scripts, independent patches and
diagnostics are in `pairreturn8a`. Apply each patch separately with
`patch -p2` at the source root. Use the corresponding archived
`build.sh` and `run.sh` files, with new output paths. The original
build uses a host wait before returning packed rows and another before
returning control to the ordered projection.

- `return-event.patch` adds `IFN_SMALL_PAIR_RETURN_EVENT`. The peer
  writes to a disjoint spare region of the owner's output and order
  arrays, records an event and gates scatter on the owner stream.
  Both sender and receiver drain before reuse. No new allocations.
  Raw build and memcheck in `pairreturn1`, timing in
  `pairreturn8a/{event,control}`. CUDA SHA256
  `392fc911497ae1e3c3ec0dd3599b71347eb8dbc85003a7f45781c6834b36fe1c`.
- `ready-wave.patch` adds `IFN_SMALL_PAIR_READY_WAVE`. Each uploader
  issues its missing projections when its final descriptor arrives.
  The original peer handoff remains. No extra storage. Raw build
  and memcheck in `pairready1`, timing in `pairready8a/ready`.
  CUDA SHA256
  `fae92518448ca46dbd7853b83ddce6b4462b8e8fdd00168ca4b921c25e2abf27`.

| Two warm pairs | Decode s by pair | Aggregate tok/s | ITL p95 / p99 ms | Prefill tok/s | GPU peaks MiB |
|---|---|---:|---|---:|---|
| Earlier control | 17.629 / 17.629 | 14.41 | 171.98 / 202.21 | 1051.05 | 89134 / 89316 |
| Event return | 17.546 / 17.543 | 14.48 | 170.94 / 202.32 | 1054.43 | 91568 / 92132 |
| Fresh control | 17.605 / 17.623 | 14.42 | 175.76 / 202.14 | 1054.73 | 91568 / 89320 |
| Independent miss wave | 17.363 / 17.507 | 14.57 | 171.09 / 201.16 | 1053.90 | 89134 / 89322 |

Both experiments passed synthetic scalar comparisons across devices
and both formats, Compute Sanitizer memcheck (zero errors) and all
six real histories against serial tokens, first and full logit digests
and TC dispatch. All three new processes peaked near 331.6 GiB RSS,
had zero filesystem inputs and uploaded 987.34 MiB per warm transition.
Peaks are sampled and include prefill. The longest interval between
emissions stayed above 8 s because prompt admission still blocks decode.

**Reject both changes for the maintained path.** Improvements of 0.4%
and 1.0% over the fresh control are small at two measured pairs per
process, with no evidence of improved worst-case service. Preserve the
raw patches for reproduction. The next high-value question is how
much of the 9.38 s transfer window can be removed by avoiding misses
at fixed capacity. Any replacement must also preserve the next
prompt's locality on unseen workload transitions.

## Alternating 8K layers on two independent histories

Core-1 raw `pairlayersns1/run.sh` uses the isolated
[alternating layer fixture](inkling2-small-batching.md#layer-alternating-prefill-feasibility-on-core-1)
with the protected corpus preset, 3 pairs and 128 outputs per lane.
The sole capture range `ifn_pair_prefill` brackets the first warm
pair (C/docs) from immediately before scheduling through retirement
of the second prefill. The profiler stops before decode. Compare
against `pairlayers2`, which uses the same scheduler without tracing.
Both arms passed the single-window serial comparison on all six lanes.
Use a fresh destination for the guarded run, then analyze with

```sh
python3 -B tools/analyze_small_long.py --paired-prefill \
  "$RAW/pairlayersns1/protected/pair8192.sqlite" \
  "$RAW/pairlayers2/protected/pair8192" >paired.json
```

The analyzer checks the unprofiled histories, every seven-launch
expert sequence, selection totals, and both lanes' upload counters.
Each layer has two successive windows, one per lane. It also checks
the disjoint kernel and copy partition against the device union.
The raw trace took 15.118 s compared with 13.483 s unprofiled.
Use the trace for attribution only. Profiling added about 12%.

| Activity anywhere on the two GPUs | Wall s |
|---|---:|
| Kernel, no copy | 5.680 |
| Kernel and copy | 1.136 |
| Copy, no kernel | 5.656 |
| Neither | 2.645 |

Of the 400,649 launches, 32,335 expert groups account for 226,345.
At least one expert kernel ran for 3.00 s including overlap, with
both GPUs running expert groups for 1.52 s. Attention kernels with
names containing flash, score_tile, clip_queries, grouped_values or
attention_state occupied 1.39 s. Other nvjet products occupied 0.98 s
and frame kernels 0.68 s. These times are subsets of the table.
Measured simultaneous device activity including copies was 4.72 s.
Of the 2.645 s without kernels or copies, 2.118 s fell inside expert
callbacks. Idle here includes runtime work and waits.

| Lane and layer range | Pageable GiB | Pinned GiB | Exposed upload s | Upload with kernel s |
|---|---:|---:|---:|---:|
| First, 0–39 | 100.60 | 27.67 | 3.527 | 0.644 |
| First, 40–47 | 45.27 | 0 | 1.592 | 0.152 |
| Second, 0–39 | 11.26 | 5.39 | 0.283 | 0.255 |
| Second, 40–47 | 5.72 | 0 | 0.144 | 0.081 |

The main opportunity is first-lane expert delivery. Exposed expert
uploads occupied 5.546 s of the 5.656 copy-only seconds. Only 33.05
of 195.91 GiB came from pinned sources. Keep the 61,432 MiB pin cap.
No evidence here supports changing attention precision.

### Logical versus physical copy accounting

On this unmapped run, Nsight emitted two records for each of 290
peer calls, one device-to-host leg and one host-to-device leg with
both memory kinds set to device. `logical_bytes` matches process and
correlation ID, the peer runtime API, opposite devices and identical
sizes before counting each payload once. The capture contains
196.26 GiB logical H2D, 90.78 MiB D2H, 58.50 GiB local D2D and
28.46 GiB between devices. The raw `transfers` field preserves both
legs for auditing. Neither the logical count nor CUPTI's short
leg intervals establish physical PCIe bandwidth.

### Carrying history across an uneven prompt pair

The warm-up has 8,192 and 8,191 tokens. Resetting the shared predictor
on the shorter length cleared the entire history at the 8,192-row
threshold. That left the C/docs pair with no first-lane prediction.
Try keeping the history for this pair only, then test descending
frequency instead of first-use order. This predicts expert weights
and never reuses prior user KV state.

Raw `pairpredict1/run.sh` changes the isolated fixture's reset from
the minimum to the maximum of these two lengths. `pairpredict2/run.sh`
also replaces the predictor's selection order with
`tuple(e for e, n in Counter(picks).most_common())`. Retain the same
C/docs and Python/CUDA panel, GPU guards, comparison and controls
as `pairlayers2`. Each arm ran once with two measured pairs.

| Run | C/docs s | Python/CUDA s | Prefill tok/s | Decode tok/s | Output/s incl. prefill | Prompt uploads GiB | ITL p95 / p99 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| pairlayers2 | 13.483 | 11.915 | 1290.19 | 15.74 | 8.88 | 390.70 | 197 / 271 |
| pairpredict1 | 12.344 | 11.975 | 1347.45 | 15.73 | 9.04 | 396.24 | 196 / 268 |
| pairpredict2 | 12.494 | 11.990 | 1338.36 | 15.75 | 9.02 | 394.30 | 196 / 265 |

Both trials matched all six serial histories, including token arrays,
logit digests and TC dispatch. Each peaked near 362 GiB RSS with zero
process swap or filesystem inputs. Peak GPU MiB were 90690 / 91266
and 90694 / 91244. Frequency ordering reduced unused predictions
across the two pairs from 19.50 to 16.28 GiB but cost 0.7% in
pooled prefill versus first use. Unused means unused by the predicted
lane. The second lane can still hit that expert.

Keep first-use order for subsequent experiments. Preserving history
improved pooled prefill 4.4% and end-to-end throughput 1.8% with
5.54 GiB more traffic. Only C/docs improved. This does not justify
changing the global threshold or enabling predictions for a short
lane beside an arbitrarily long prompt. Test heterogeneous pairs
separately before recommending a scheduling policy.

## Use second-lane attention to fetch the next layer

The first lane accounted for 5.119 s of the 5.546 s of exposed
expert uploads in the alternating C/docs trace. After that lane
has completed a layer the second lane finds most of its experts
resident. Test spending its attention interval on next-layer hits
predicted from the preceding pair. Compare to the maximum-length
reset and first-use predictor above. No new pinned stage.

In the isolated fixture, the second visit to layer L targets L+1
for L = 0 through 46. Restrict candidates to prior selections
still backed by the host cache and absent from the correct GPU.
Both lanes share only immutable weight metadata and expert slots.
Cache NVFP4 per-bank scale denominators from actual layer loads
before using them in speculative lookups. A missing scale, missing
RAM entry or non-adjacent lookup is fatal. Retain the current and
predicted layers through the sweep, stop submitting at routing,
drain both uploaders and verify at the destination. Discount
speculative misses in the interval that submitted them. Credit
usefulness against actual picks at the destination. The initial
pair has no prior history and performs no speculative transfers.

All four raw directories below have a guarded `run.sh` recording
the isolated source transformation and full settings. Use a fresh
destination under the same raw root. Both arms include the metadata
cache and counter changes. The test driver reuses the next-MX
switch only in this isolated copy and records the all-layer trial
as `pair-next-layer-yield-v1`. Do not use the ordinary next-MX
switch to reproduce these results on an unmodified driver.

| Patched test/inkling2_small_text.py | SHA256 |
|---|---|
| Control | `9ef73933b0a1eb4cfc06925ac407cea22a065e27206f3162107903e41b9129c9` |
| One layer ahead | `050ef8a5c954e4a506d8b85b022f86bcb5bb9531e33d06f3ffc09d06605166a5` |

The repository pair ran candidate first. The mixed pair reverses
the order. Each process warms with 8,192 and 8,191 tokens and
then processes two pairs of 8,192-token inputs with 128 outputs
per lane. There are 32,768 measured input tokens, 508 decode
transitions and 512 outputs. The comparison checks both arms
against serial execution and rejects mismatched configuration,
dispatch counts, lane totals, token arrays, logit digests or swaps.

```sh
for i in 1 2; do
  ref=protectedcorpus1
  if [ "$i" = 2 ]; then ref=stripefresh1; fi
  python3 -B test/inkling2_small_tc_pair.py \
    --prefetch-control "$RAW/pairaheadctl$i/protected/pair8192/interleaved.json" \
    "$RAW/$ref/serial/pair8192/generation.json" \
    "$RAW/pairahead$i/protected/pair8192/interleaved.json" || exit 1
done
```

| Raw run | Prefill tok/s | Aggregate decode tok/s | Output/s incl. prefill | Upload GiB in prefill | ITL p95 / p99 ms | GPU peaks MiB |
|---|---:|---:|---:|---:|---|---|
| pairaheadctl1 | 1348.40 | 15.78 | 9.06 | 396.26 | 196 / 266 | 89122 / 89308 |
| pairahead1 | 1472.52 | 15.75 | 9.39 | 400.79 | 196 / 273 | 90696 / 91256 |
| pairaheadctl2 | 1534.70 | 24.09 | 12.06 | 337.55 | 113 / 144 | 90702 / 91260 |
| pairahead2 | 1656.67 | 23.99 | 12.50 | 344.79 | 114 / 150 | 90698 / 91256 |

| Input | Control TTFT left / right s | Trial TTFT left / right s | Wall s control / trial |
|---|---|---|---|
| C/docs | 12.24 / 12.34 | 11.30 / 11.40 | 30.51 / 29.62 |
| Python/CUDA | 11.86 / 11.96 | 10.75 / 10.85 | 25.99 / 24.88 |
| Hungarian/math | 10.62 / 10.75 | 9.81 / 9.93 | 21.78 / 21.01 |
| Legal/extraction | 10.48 / 10.60 | 9.73 / 9.85 | 20.66 / 19.94 |

All four processes matched their six serial histories. Peak RSS
was about 362 GiB on the repository panel and 350 GiB on templates.
No swaps or process filesystem inputs were observed. Warm-up prefill
took 31.38 s in both repository runs and 31.37 / 31.45 s on templates.
The trial moved 145.15 GiB and 139.10 GiB one layer early, including
speculation that did not pay off. Total warm prompt traffic rose
1.1% and 2.1%. Prefill improved 9.2% and 7.9%, with end-to-end
throughput up about 3.6% in each panel. This measures a scheduling
benefit despite extra transfers. Exact overlap requires a separate
trace of the trial.

Keep as a candidate for already queued independent requests. Both
decode rates decreased slightly and both p99 intervals increased.
One process per configuration and panel cannot establish stable
tail behavior. No effect on first use was demonstrated. Keep the
native scheduling decision separate from this experimental fixture.

## What would perfect expert residency buy in solo decode?

On core-1, `soloroute1` repeats the [8K solo workspace run](inkling2-small-results.md#solo-scratch-and-decode-residency--16-december)
with `INKLEBERRY_SMALL_TRACE_CONTINUATION=1`. Reuse the same CUDA and host
libraries. The initial LRU snapshot now mirrors prompt demand ranking
before replay partitions by layer. The real first step still pays for
ranking. The standard timing summarizer correctly refused diagnostic
I/O. Running the final comparison in `soloroute1/run.sh` separately
confirmed all three 512-token sequences, both logit digests and pick
counts against the 16K control. Use the untraced run for throughput.

Each warm repeat had 511 steps of 48 blocking `decode_post` callbacks.
The table reports actual upload bytes and elapsed seconds inside
`DeviceExperts.select`. Excess is the sum over uploading calls of
elapsed time minus that layer's median zero-upload time in the same
repeat. Every layer has at least 254 zero-upload observations. The
difference includes refill, host scheduling, synchronization and
changed projection paths. It does not isolate DMA time.

| Owner and layers | Upload GiB | Callback s | Estimated excess s |
|---|---:|---:|---:|
| GPU 0, 0–23 NVFP4 | 16.40 / 16.44 | 3.18 / 3.24 | 0.84 / 0.89 |
| GPU 1, 24–39 NVFP4 | 78.79 / 80.69 | 4.68 / 4.73 | 3.11 / 3.16 |
| GPU 1, 40–47 MXFP8 | 52.46 / 52.40 | 3.37 / 3.35 | 2.23 / 2.21 |

GPU 1 carries 89% of uploads. Outside the callback, 10.37 s per
repeat remains. Replacing uploading calls with hit medians would
leave 15.42 / 15.42 s, about **30.2 ms per step or 33.1 tok/s**.
This is a sensitivity estimate. It assumes all other work stays
fixed. Even this optimistic scenario needs another 6.4 ms per step
to match [Maya's published 42 tok/s](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/docs/INKLING2.md#61-measured).
The checkpoint, KV precision, prompt and timing conditions differ.

Reproduce from `soloroute1` with the following commands.

```sh
python3 -B tools/replay_small_continuation.py trial/long8192 --local-cut 24 25 26 27 28 29 30
python3 - <<'PY'
import json, statistics
from pathlib import Path
p = Path('trial/long8192')
for i in (1, 2):
    rows = json.loads((p / f'continuation-{i}.json').read_text())['routes']
    for lo, hi in [(0, 24), (24, 40), (40, 48)]:
        volume = elapsed = excess = 0
        for layer in range(lo, hi):
            group = rows[layer::48]
            assert len(group) == 511 and all(row[0] == layer for row in group)
            hit = statistics.median(ns for _, _, b, ns, _ in group if not b)
            for _, _, b, ns, _ in group:
                volume += b
                elapsed += ns
                if b:
                    excess += ns - hit
        print(i, lo, volume / 2**30, elapsed / 1e9, excess / 1e9)
PY
```

Moving the cut to 26 lowers simulated warm uploads from 158.0 / 159.7
to 151.1 / 153.2 GiB. Even the control model overstates live traffic
by about 10 GiB because it freezes the initial payload budget. Keep
24/24. Profile the 20.3 ms per step outside these callbacks and the
cost of single-device resident computation before changing placement.

## Accounting for solo time outside expert dispatch · 16 December

The uninstrumented ranked 8K workspace is `ranksolo8k1`. Reproduce the
first request's trace with the same environment, `profile-extended`
instead of `extended` and the existing NVTX decorators. The original
`hot8rank1/run.sh` added a second copy of five decorators that are now
in the tree. The analyzer rejected their nested ranges. The diagnostic
`hot8rank1/outer.sh` verified strict same-thread and same-label nesting
in each adjacent pair and removed only the 73,683 duplicate inner
ranges in a derived SQLite copy. The original capture is intact.
The normal analyzer then passed the full token, first and full logit
hash, pick count, swap and step checks. For a fresh capture without
duplicate instrumentation use the original database directly.

```sh
python3 -B tools/analyze_small_campaign.py trial/long8192.sqlite \
  ../ranksolo8k1/trial/long8192 --continuation >segments.json
```

Mean milliseconds per step from the final segment (128–511), first
generation. Instrumentation and first-use residency differ from the
warm miss trace above. Inactive time is contained in wall time.

| Host interval | Wall ms | Both GPUs inactive ms |
|---|---:|---:|
| Layer callback | 0.145 | 0.145 |
| Before attention | 1.814 | 1.814 |
| Attention including projections | 13.300 | 1.058 |
| Before routed experts | 1.529 | 1.529 |
| Router, experts and post-convolution | 22.023 | 6.175 |
| GPU handoff | 0.049 | 0.039 |
| Head callback | 1.208 | 0.070 |
| Before layer callback including inter-step work | 2.635 | 2.635 |
| Other | 0.053 | 0.053 |

Of 42.756 ms total, 20.733 ms lies outside the expert callback.
Attention alone takes 64% of that remainder. To inspect cumulative
kernel time in the original trace, join CUPTI kernel short names and
sum durations starting with step 128. This capture ends at decode.

```sql
SELECT s.value, count(*), sum(k.end-k.start) / 384000000.0 AS ms_per_step
FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
WHERE k.start >= (SELECT start FROM NVTX_EVENTS WHERE text='ifn_scalar_step'
                  ORDER BY start LIMIT 1 OFFSET 127)
GROUP BY s.value ORDER BY ms_per_step DESC;
```

BF16 projections across all stages took 8.395 ms. The attention
value products, query clipping, score tile and attention state took
1.954, 1.195, 0.942 and 0.686 ms respectively. The old 16K trace
showed 1.190 ms for the same 48 clip calls. Each uses just one block
for the whole row. This is a repeatable opportunity of at most 2.8%
of step time with the rest of the schedule fixed.

## Overlap during independent Small continuations

The [four schedules](inkling2-small-batching.md#reproduce-the-four-arm-check)
separate prompt order from decode concurrency. Hold alternating prefill
fixed and trace the first warm C/documentation pair on core-1. Each
request has already emitted a first token from 8K prefill. Both execute
127 scalar transitions. The control alternates complete steps. The
candidate lets the two requests occupy different layer stages at once.
Both use the same clipping kernel and disable explicit peer mapping.

| Time in seconds | Alternating steps | Overlapped stages |
|---|---:|---:|
| First layer entry to last head exit | 20.590 | 13.532 |
| Kernel only | 5.078 | 2.725 |
| Copy only | 8.939 | 6.948 |
| Kernel and copy | 0.002 | 1.740 |
| Neither recorded | 6.572 | 2.119 |
| Both cards executing kernels | 0 | 0.609 |
| Both cards uploading experts | 0 | 2.282 |
| Expert upload with neither card executing kernels | 8.844 | 6.907 |

Only the first four activity categories partition elapsed time. The
last three rows intersect those categories. The interval excludes
work outside the outer stage edges. Uncovered time can include host
work, submission gaps and profiler overhead. Use uninstrumented rates
for throughput. These are individual captures, not estimates of variance.

The largest change was 4.453 s less time with neither tracked activity.
Kernel busy time on GPU 0 stayed near 2.60 s and GPU 1 near 2.47 s.
Expert uploads barely changed (289,437,401,088 vs 289,452,331,008 bytes).
Both cards transferring at once cost bandwidth per device. The union
of exposed and hidden expert uploads on GPU 0 rose from 4.800 to
5.822 s and on GPU 1 from 4.044 to 5.085 s. Nearly all hiding was
across devices. On the same device only 12 microseconds of upload
overlapped kernels in the candidate. Unhidden expert copies still
occupied 51% of the window. Measure earlier bounded upload submission
against resident computation before adding more workers. This does
not measure single-request speedup or a grouped expert GEMM.

### Replay

Under the same RAW root as the four arms, each trace directory retains
its scratch run.sh based on 146a8c6. The capture enables local profile=1
inside run() for the extended pair fixture and uses the existing Nsight
Systems ifn_decode NVTX trigger. Each command checks all three pairs
against the unprofiled histories, validates the stage sequence by thread
and reconciles device upload bytes with the first warm pair counters.

```bash
python3 -B tools/analyze_small_campaign.py --stages \
    "$RAW/layerstagetrace1/candidate/pair8192.sqlite" "$RAW/layerstage1/candidate/pair8192"
python3 -B tools/analyze_small_campaign.py --stages \
    "$RAW/layerstagetrace2/control/pair8192.sqlite" "$RAW/layerstage1/control/pair8192"
```

### Why early resident execution hides almost no DMA

The same commands now print `split_delays` for each GPU. For each
decode-post interval through the next layer, handoff or head, map
kernels to the layer owner. A mixed route emits two pairs of
`ifn_small_exact_expert_linear` projections, first resident then
refilled. Measure the first expert H2D start minus the end of the
resident down projection. Negative values mean the transfer started
before resident completion. Exclude all-hit pairs and the three full
misses with eight scalar pairs. Check that events belong to exactly
one callback on the corresponding device.

| Schedule | GPU | Mixed routes | Copy began before resident completion | Median signed gap |
|---|---:|---:|---:|---:|
| Alternating | 0 | 4226 | 0 | +67.68 µs |
| Alternating | 1 | 3546 | 147 | +147.39 µs |
| Overlapped | 0 | 4225 | 0 | +86.50 µs |
| Overlapped | 1 | 3545 | 4 | +197.41 µs |

The split in `ifn_small_begin_split` already launches resident work
before `refill`. By the time the host resolves source views, checks
capacity, evicts a victim and starts DMA, that work has usually
finished. The measured interval includes driver and profiler effects.
It does not attribute the entire gap to Python. Moving existing
resident launches later just to raise the overlap fraction would risk
lengthening the critical path. A useful test needs to advance the
first copy while retaining slot ownership and final reduction order.

### Advancing the first upload · 16 December

The first-transfer delay on the two devices totaled 0.436 and
0.964 s respectively in their mixed-route intervals. Even removing
both completely could save at most 1.400 s of 13.532 s with all
other durations fixed, and some of these waits overlap. Test whether
we can recover any of that before investing in native integration.

The scratch trial launches the first miss on the existing upload
stream immediately after the resident launch returns to the host.
Only use a source already in the full RAM cache and an unselected
oldest victim of matching size when eviction is needed. Retire its
descriptor before reuse, hold both source and slot, compare all four
pointers and sizes against the ordinary loader, drain DMA before
publication and release on failure. Keep the same delayed pin budget
and reduction. This uses the existing scan stream during decode
under exclusive stage ownership. No new CUDA allocation is required.

The analyzer now checks all four checkpoint components per expert,
matches each device's miss and route counts, and partitions the
time from the resident down kernel's end to the refilled gate/up
kernel's start. Times below are cumulative seconds **per card**
for mixed routes only. DMA is the union inside this gap. Within
counts gaps between components of one expert and between counts
gaps across experts. None of these gaps necessarily means device
idle time.

| GPU / launch | Before first | Within | Between | After last | DMA | Median signed gap µs |
|---|---:|---:|---:|---:|---:|---:|
| 0 ordinary | 0.436 | 1.098 | 0.625 | 0.120 | 5.810 | 86.50 |
| 0 earlier | 0.194 | 1.052 | 0.806 | 0.305 | 5.807 | 28.72 |
| 1 ordinary | 0.964 | 0.512 | 0.871 | 0.144 | 5.079 | 197.41 |
| 1 earlier | 0.868 | 0.484 | 0.931 | 0.220 | 5.058 | 189.09 |

On the C/docs replay, first uploads starting before resident
completion rose from 4/7770 to 1141/7777. Same-device overlap grew
to just 1.10 ms on GPU 0 and 27.48 ms on GPU 1. Gaps after the
first submission grew. Trace duration moved from 13.532 to
13.596 s. Actual traced upload volume varied slightly (289.45 vs
289.22 decimal GB). Both traces matched all six histories against
their own unprofiled runs. The profile does not support using
early-start count as an optimization target.

```bash
python3 -B tools/analyze_small_campaign.py --stages \
    "$RAW/earlystagetrace1/early/pair8192.sqlite" "$RAW/earlystage1/early/pair8192"
```

Use the [four-arm check](inkling2-small-batching.md#reproduce-the-four-arm-check)
with the combined arm replaced by
`$RAW/earlystage$i/early/pair8192/interleaved.json`. Both scratch
directories preserve run.sh, experiment.patch and the modified test
driver (SHA-256 `faebbf4d79bed0fd2dde5d703c2c19ecb1829d1b96f98d2c84d8271e33fc5e34`).
The base revision is 8fcf3d7. The tag is first_trial=immediate-reuse-v1.
Both arms matched six independent reference histories per panel,
including first and full logit digests. Both excluded the first
pair. Warm aggregate rates count 508 transitions and 512 outputs.

| Panel | Submission | Prefill tok/s | Decode tok/s | Output/s incl. prefill | p95 / max ITL ms |
|---|---|---:|---:|---:|---:|
| Repository | Normal | 1150.09 | 22.14 | 9.95 | 149 / 339 |
| Repository | First miss early | 1144.41 | 22.09 | 9.92 | 150 / 344 |
| Mixed | Normal | 1348.43 | 30.68 | 12.53 | 109 / 298 |
| Mixed | First miss early | 1345.02 | 30.69 | 12.51 | 111 / 298 |

Earlier submission peaked at 379,595,888 and 367,342,648 KiB RSS
with sampled GPU peaks of 90,690 / 91,266 and 90,690 / 91,270 MiB.
These single panels against the preceding controls showed no
material gain. Reject the extra ownership path. Peak RAM includes
mapped files. No prefix reuse or change to Mini was involved.

### Queue consecutive eligible expert transfers

The same test with `$RAW/bulkstage1/early/pair8192/interleaved.json`
queues consecutive misses in selection order on the upload stream
until the first ineligible victim or source. It holds each retired
slot separately, drains the stream before the first publication and
consumes the resulting slots in order. The scratch tag is
first_trial=queue-reuse-v1. The driver digest is
`fbe65304c0b7cf349c8e9c1e9db3b0c7bfe475b35156554f0b2410b65fc308f1`.
The raw directory retains run.sh and experiment.patch from 8fcf3d7.
No additional staging allocation or kernel change was needed.

On the two warm repository pairs, the number of earlier submissions
rose from 9,484 to 16,396 (subtract the first cumulative EARLY_DMA
counts from the last). All six histories matched the independent
reference. Aggregate decode reached 22.17 tok/s compared with 22.14
ordinary. Prefill measured 1144.98 tok/s and end-to-end throughput
9.94 vs 9.95 outputs/s. ITL p95 / max was 149 / 343 ms. Peak RSS
was 379,592,376 KiB and sampled GPU peaks were 90,690 / 91,266 MiB.
Uploads remained at 885.28 MiB per transition vs 885.69 ordinary.
Reject at this screening stage. No mixed workload or additional
trace was run for this variant. A promising follow-up would reduce
the transferred bytes themselves and account for the next pair's
prefill after any changes to decode residency.

## Solo stripe residence and join costs · 16 December

The [one-row ownership experiment](inkling2-small-streaming.md#keeping-experts-on-their-prompt-gpu-through-solo-decode--16-december)
saved upload bytes but slowed warm decode. To locate that loss, use
`solostripetime2` and `sololocaltime3` under the same raw root.
Each `run.sh` instruments the test callback on 7e3deb0 with
`time.monotonic_ns()` and repeats the Hungarian 8,192 / 128 workload
three times. In `sololocaltime3`, run `bash visits.sh` to join the
`trial/long8192/visits-*.json` files. Both builds reproduced the
reference outputs and both digests. The join checks identical ordered
expert IDs and layer order at every position, plus uploaded bytes
against both GPUs' combined counters. No rate claim uses traced runs.

The two warm requests yielded 12,192 layer visits per arm. One
layer-owned visit missed all eight experts and continued outside the
callback. Exclude that position on both sides for this timing table.
The first request had ten such visits. The separate end-to-end
measurements include all work.

| Same visit on both arms | Count | Layer callback ms | Stripe callback ms | Stripe minus layer ms |
|---|---:|---:|---:|---:|
| Both resident | 9,798 | 2012.4 | 2329.5 | +317.1 |
| Stripe alone resident | 225 | 245.4 | 55.2 | −190.2 |
| Layer alone resident | 212 | 44.9 | 238.7 | +193.8 |
| Both uploaded | 1,956 | 2526.7 | 2548.5 | +21.8 |

A warm resident stripe visit averaged 237.9 µs over 10,023 visits.
The host spent 1.05 µs entering dispatch, 38.89 rebuilding the
peer residency flags, 54.07 routing and starting both waves,
16.44 recording touches, 110.78 in the join and 16.69 finishing
the ordered result. These are elapsed host intervals. The join
includes outstanding GPU execution, cross-device return, scatter
and stream waits. Removing all 110.78 µs is not a realistic target.
Layer-owned resident visits averaged 205.5 µs including computation.

The 384 membership probes in the flag loop alone could account for
the observed resident difference. At 48 visits per step and the
measured hit and miss costs, eliminating that loop entirely could
save about 1.9 ms of a roughly 39 ms warm interval. The next test
therefore changed the host representation of residency while leaving
the GPU join intact.

The first instrumented scripts (`solostripetime1`, `sololocaltime1`)
failed at Python parsing before executing the model. The second local
trace missed uploads made by the all-missing fallback. The third
recorded the full miss mask, charged all eight layer-specific payloads
outside the callback for those visits and reconciled the total.

## When the first warm expert transfer starts · 16 December

The first warm 8K Hungarian continuation shows why a second copy
stream alone is insufficient. The first expert upload usually starts
after the resident projections finish. This happens in the ordinary
layer-owned path and in the experimental one-row stripe.

### Reproduce a warm scalar trace

Use the [previous 8192 / 128 environment](inkling2-small-results.md#hungarian-8192--128-reversal)
on the two reserved cards with a new OUT directory. Keep prefix reuse
and mapped peer access off. The reference directory must contain the
corresponding uninstrumented generations including the first repeat.

```bash
PROFILE_WARM=1 SUITE=held LENGTH=8192 TC_OUTPUTS=128 DECODE_LOCAL_LRU=ranked \
  bash tools/benchmark_small_campaign.sh profile-extended
python3 -B tools/analyze_small_campaign.py --warm-continuation \
  "$OUT/long8192.sqlite" "$RAW/solostripehucontrol1/trial/long8192"
```

This runs two full requests and captures only the second decode.
The analyzer checks both histories, both logit digests, TC counts,
the warm NVTX range, every step and per-device payload totals from
CUPTI against the traced process. It also reports byte deltas against
the uninstrumented second request. Require `matched_upload_bytes`
for a matched-traffic comparison. The first-request mode is unchanged.

Under the [raw root](inkling2-small-streaming.md#reproduction-and-integrity),
`warmdriver1` exercised the new command on the layer-owned control.
Its 127 steps took 4.827 s including instrumentation. The other
three captures used a scratch marker selection from 27ddb19 with
the same two-request sequence. Their launch scripts are in each
directory. From each scratch directory, run
`python3 -B ../warmmaskns1/lead.py` and
`PYTHONPATH=tools python3 -B ../warmmaskns1/overlap.py`.
The latter verifies that each nested joint marker in the one-row
experiment belongs to a unique outer decode callback, then counts
only the outer span. No trace timings are used for throughput.

| Trace | Step span s | Expert upload only ms | Upload overlapping kernels ms | Both GPUs uploading ms | Neither GPU active s |
|---|---:|---:|---:|---:|---:|
| warmlocalns1 | 4.808 | 677.84 | 0.069 | 0 | 1.579 |
| warmmaskns1 | 5.081 | 740.59 | 0.004 | 69.68 | 1.995 |
| warmmaskdmans1 | 5.062 | 737.13 | 1.449 | 71.46 | 1.978 |

Expert upload only means neither card ran a kernel during the
transfer. Both-GPU upload time is a subset of the transfer union.
Never add that column to elapsed time. The masked arms transferred
the same 32,317,304,832 bytes, of which 19,181,961,216 were pinned.
Removing every exposed upload from the masked trace would still
leave 4.34 s for 127 steps, about 29.3 tok/s at traced overhead.

All four trace wrappers **failed their additional exact traffic
comparison** against unprofiled runs. The warm trace in each case
loaded one extra NVFP4 payload (17,915,904 bytes), on GPU 0 for
the stripes and GPU 1 for the local path. Both requests in every
trace matched all tokens, digests and TC counts and showed no swap.
Use the traces to locate waiting, not to infer identical cache state.

Of 1,107 masked layer visits with expert uploads, 1,104 started
copying after all previously launched exact expert linear kernels
had finished, two during a kernel and one without a preceding
projection. The median signed delay from the latest end of those
kernels to the first copy was 149.0 µs (149.8 µs with async copies).
The local trace had 961 late starts among 984 uploading visits.
These gaps can include other useful work and host scheduling.

### Reuse the prefill upload stream during decode

[Maya's scheduling](inkling2-small-competitive-assessment.md#what-maya-actually-does-differently--15-december)
can issue transfers before dependent expert computation. To test
how much stream selection alone buys, `warmmaskdma2/run.sh` used
the same masked driver and CUDA binary as `solomaskhu1`, submitting
recycled-slot copies to the existing scan stream. The event at wave
consumption orders weight use and both uploaders drain before return.
Fresh slots retain the ordinary copy path. The earlier `warmmaskdma1`
failed its assumption that all selected experts already have RAM views.
The revised experiment uses synchronous fallback for the entire visit
if any view is missing. It issued 5,997 async expert loads in seven
requests, including 774 on the first warm decode.

| Unprofiled | First decode | Warm decode median [range] | Median prefill | Wall output/s | p95 / p99 ITL ms |
|---|---:|---:|---:|---:|---:|
| Mask | 25.53 | 26.39 [25.98–26.70] | 1533 | 12.59 | 51.19 / 59.05 |
| Mask plus async | 25.81 | 26.42 [26.13–26.55] | 1531 | 12.60 | 50.31 / 59.58 |

All 896 outputs, both digests, TC counts, physical prompt loads
and per-device decode demand counts and bytes matched. Peak RSS
was 286,882,696 KiB. GPU peaks were 90,692 / 91,258 MiB.
The warm gain was 0.10% (paired bootstrap −0.31% to +0.41%,
six repeats). Reject this change. A second reversal was unnecessary
for rejection. Keep the existing default. The next experiment should
move the first submission earlier relative to resident work and
separately account for the gaps between layer callbacks.

### Submit selected decode misses before launching hits · 16 December

The question from [Maya's two-GPU decode loop](inkling2-small-competitive-assessment.md#which-maya-scheduling-choices-apply-to-which-phase--16-december)
is whether moving real copies earlier can hide a material part of
the ~740 ms upload window above. Even eliminating that entire
interval from the 5.081 s trace would give only 1.17× at fixed
kernel and host timing. This is a one-request decode experiment.
It does not change prefill scheduling or test speculative execution.

On core-1, start from `f4de6d9` and the preceding solo mask trial.
Under the [raw root](inkling2-small-streaming.md#reproduction-and-integrity),
each run's `run.sh` contains the exact scratch transformation, build
and launch. Use the script in a fresh sibling with the same archived
sources. The initial `experiment.patch` alone omits later transformations.
The campaign used `NO_PEER_ACCESS=1` throughout. The FP32 reference,
Mini, ABI, default LRU and repository kernels are unchanged.

* `earlymail1` stopped at the free VRAM check. Increasing the cache
  reserve by 56 MiB during prefill (`mailpad1`) also failed that check.
  Neither associated control ran inference. No guard was relaxed.
* Allocate both spare slots **before** the first prompt and retain
  them for the process. Each GPU reserves 17,915,904 + 32,845,824
  bytes (48.41 MiB) and a nonblocking stream. Rebuild the pointer
  table from immutable pinned sources at the start of each continuation.
  The host budget covers every expert, so pointers cannot be evicted.
  This assumption excludes bounded host-cache configurations.
* With `ISSUE=1`, submit the first selected pinned miss on each card
  immediately after routing. Demand lookup still checks source address,
  layout and capacity, retires the normal victim, synchronizes the
  copy stream, swaps slots and publishes the descriptor. Other misses
  take the existing path. With `ISSUE=0`, reserve the same storage
  and submit all transfers at demand. CUDA binary SHA-256
  `69a9057d93a6776fcd35dca41e8700aadf56fdb7ec681367d3402048af434185`.
* Run `SUITE=held LENGTH=8192 TC_OUTPUTS=128 REPEAT=7 bash tools/benchmark_small_campaign.sh extended`
  with each script's exports. The first output belongs to TTFT.
  Each warm median uses six replays of the Hungarian prompt with
  no prefix reuse. ITL percentiles pool 762 warm intervals per arm.

| Run in order | First decode | Warm decode median [range] | Warm prefill | Wall output/s | p95 / p99 ITL ms |
|---|---:|---:|---:|---:|---:|
| `mailsetup1` early | 26.46 | 27.02 [26.59–27.21] | 1530 | 12.72 | 49.48 / 57.48 |
| `mailsetupctrl1` demand | 25.59 | 26.45 [26.12–26.71] | 1526 | 12.59 | 51.27 / 56.39 |
| `mailsetup2` early | 26.39 | 26.92 [26.65–27.12] | 1531 | 12.70 | 49.39 / 56.52 |

Each early arm issued 2,715 / 2,670 early copies. The first wrapper
failed its traffic gate against the older, smaller-footprint
`solomaskhu1`. Its first decode uploaded one extra NVFP4 payload
on each card. All 896 outputs, both logit hashes and TC pick counts
matched. The subsequent equal-footprint comparison across all three
arms also matched per-card decode hits, misses and bytes, physical
prompt load counts and prompt bytes. No swap or process storage
reads. Maximum RSS 286,922,192 KiB and sampled GPU peaks
90,686 / 91,264 MiB across these arms.

Relative to demand, median warm decode improved 2.16% [0.98%, 3.12%]
and 1.78% [1.49%, 2.18%]. These are inverted control-to-early ratios
from `benchmark_small_campaign.reversal`, paired by repeat index
(95%, 10,000 resamples). Wall output improved 0.98% and 0.86%.
The prefill intervals include zero. The same control serves both
comparisons. These are repeatability estimates for one prompt.

#### Why launching earlier helps so little

Use `PROFILE_WARM=1` and `profile-extended` in the corresponding
scripts. From each trace directory, run the archived checks

```sh
python3 -B ../mailsetupns1/lead.py
PYTHONPATH=tools python3 -B ../mailsetupns1/overlap.py
python3 -B ../mailsetupns1/split.py
```

The analysis includes contiguous payloads as well as four-piece
transfers, validates nesting of all 6,096 joint callbacks and
reconciles per-GPU bytes against the traced process. Overlap is
the intersection of time unions across devices. A kernel running
on either GPU counts. The copy-only column below excludes kernels
but can include unrelated transfers.

| Warm trace | 127 steps s | Expert copy only ms | Expert copy with kernels ms | Both GPUs uploading ms | Neither GPU active s |
|---|---:|---:|---:|---:|---:|
| `mailsetupctrlns1` demand | 5.081 | 743.63 | 0.004 | 71.42 | 1.992 |
| `mailsetupns1` early | 4.981 | 675.91 | 41.08 | 96.57 | 1.944 |

Both trace wrappers failed the exact unprofiled traffic comparison.
GPU 0 uploaded 35,831,808 extra bytes on the first request and
50,761,728 extra on the second. GPU 1 matched. The two traces match
each other on warm bytes per GPU, with 19,214,807,040 pinned and
13,189,091,328 pageable bytes combined. Both requests in each trace
matched the token, hash, pick and swap checks. Use untraced runs
for performance.

Of 1,111 layer visits with uploads, the first copy began before
any expert linear kernel in 560 visits versus one under demand.
All 723 contiguous copies were in layers 24–47. The first local
expert kernel began before the copy ended in 349/354 cases on
the layer owner (GPU 1), and 0/369 on GPU 0. Its median start on
GPU 0 was 17.8 µs after copy completion. The peer needs the layer
input and routing descriptors before it can process even a hit.

#### Give the peer input and routes priority

`mailroute1` moves the same early submissions just after both peer
copies are enqueued, before either resident wave. It issued the same
5,385 early transfers. All seven sequences, digests, picks, prompt
loads and bytes, and per-device decode traffic matched the equal
footprint control. No process storage reads or swap. Peak RSS
286,920,968 KiB, sampled GPU peaks 89,126 / 89,316 MiB.
First decode was 26.23 tok/s, warm 26.82 [26.64–26.92], warm
prefill 1,524 tok/s, wall 12.65 output/s and p95/p99 49.66/56.35 ms.
The extra reordering did not beat either early arm.

In `mailroutens1`, GPU 0 began its first local expert kernel
before copy completion in 333/369 cases, up from zero. GPU 1 stayed
at 349/354. Across devices the overlap with kernels increased only
from 41.08 to 49.25 ms. Another GPU was already computing in some
of the recovered intervals. The 4.972 s trace still had 667.58 ms
of exposed expert copies. The same trace traffic gate failed with
the same deltas and the numerical checks passed.

#### Decision

Keep these variants in scratch. The gains do not justify adding a
second lifetime for cache slots to the maintained implementation.
A single repeated prompt cannot establish a workload-independent win.

Run `python3 -B ../mailsetupns1/quiet.py` from each trace directory
to intersect gaps between outer NVTX callbacks with the union of
kernel and copy activity. In `mailsetupns1`, neither GPU ran a
kernel or copy for 264.28 ms between layer lookup and attention,
220.81 ms between attention and expert processing, and 359.98 ms
between the head and the next layer lookup. Together that is
845.07 ms of the 1.944 s inactive, already included in wall time.
These intervals were also quiet in both other traces. They include
host work, instrumentation and scheduling.

Next, measure the [scalar frame operations](../../test/inkling2_small_text.c#L292-L334)
and full-logit softcap, digest, selection and next-token preparation
separately. The 360 ms interval spans all of these token-boundary
operations. Keep validation enabled. Even eliminating the three gaps
entirely would give only 1.20× on this trace at fixed remaining cost.

### Inside the scalar frame and token gaps · 16 December

Run `hostwatch2/run.sh` under the [raw root](inkling2-small-streaming.md#reproduction-and-integrity)
with the source archive from `f1af69b`. This diagnostic adds
monotonic C timers to the scalar forward and Python timers around
hashing and selection. The host is built with the 8K frame library,
no parallel softcap, and the same CUDA binary as `cliphu1`.
`hostwatch1` failed to compile because of incorrectly escaped newlines.
The corrected run matched all seven 8,192-token Hungarian requests
against `cliphu1` on 128 outputs each, both logit hashes, TC counts
and per-card decode hits, misses and bytes. No swap.

| Operation | Median ms per transition |
|---|---:|
| Prepare attention inputs | 1.818 |
| Prepare MLP input | 1.496 |
| Apply full-vocabulary softcap | 1.483 |
| Hash logits | 0.329 |
| Check finite values and choose first maximum | 0.600 |

Each sample is the mean over 127 transitions, then take the
median of the six warm requests. Ignore the sixth timer field.
It wrapped prompt embedding reads rather than the scalar path.
This leaves scalar embedding time unmeasured. Neither this run
nor the preceding NVTX profile permits removing validation costs
from reported throughput. The biggest single group is the 3.31 ms
of scalar frame work. See the [short-window CUDA comparison](inkling2-small-prefill.md#short-window-frame-reductions--16-december).

### Split dense prefill on six changing 21,800-token inputs · 16 December

The earlier turn218ns capture measured the 128-row configuration.
On core-1, `ns512a/run.sh` repeats the rotation with 512-row attention
and 128-row direct products. Use dense512real2's environment and
the experiment scripts from be1ee0f. CUDA library SHA-256 starts
with 728d1ead6366 and the host library with d8155a32048a. Both
GPUs used unmapped handoffs. Expert pin budget was 61,432 MiB.

```bash
bash tools/benchmark_small_campaign.sh profile-extended
python3 -B tools/analyze_small_long.py --tc extended/long21800.sqlite \
  ../dense512real2/extended/long21800 >ns.json
python3 -B tools/analyze_small_submit.py extended/long21800.sqlite >submit.json
```

All seven first tokens, logit hashes and per-device TC picks matched
the unprofiled baseline with zero observed prompt swap. Excluding
the cold C input, each prompt had 2,208 attention callbacks and
96 expert callbacks. Mean expert uploads were 84.34 GiB on GPU 0
and 83.66 GiB on GPU 1. Intersecting both timelines gives the
following mutually exclusive mean seconds per request.

| Activity | turn218ns | ns512a |
|---|---:|---:|
| Kernel only | 4.880 | 4.612 |
| Kernel and copy together | 3.097 | 2.800 |
| Copy only | 1.852 | 3.203 |
| Neither | 1.750 | 2.143 |
| Total | 11.579 | 12.759 |

Mean attention callback time fell from 4.302 to 3.745 s. The expert
callbacks rose from 5.898 to 7.614 s. The latter include 3.102 s
of exposed expert uploads, of which 2.761 s had no pending launch.
Neither callback time nor upload time is additive to the table.
Two requests issued 4,293 and 4,065 cudaFree calls and reused only
511 and 599 GPU 1 slots. The other four issued 317–1,030 frees.
The first four changing inputs read 0.54–1.29 GiB each from storage,
versus 0.20 and 0.16 GiB on the last two. The last two exposed only
1.96 and 2.09 s of expert transfers. Use these traces to locate
variation. They do not isolate a regression in the new attention
path. A concurrent Maya weight download was active.

### Where one expert window saves time · 16 December

In win22ns on core-1 use the [one-window FP16 build](inkling2-small-prefill.md#one-expert-window-for-21800-positions--16-december-2026)
from 1ca31af and the same 8 GiB reserve and seven distinct inputs
as ns512a. No explicit peer mapping. Repeat the preceding profile
commands with `../winpred1/first/long21800` as the unprofiled
reference. All predictions, logit digests and per-GPU Tensor Core
selection counts matched. No boundary swap was recorded.

Means over six fresh prompts after the cold prompt. The four time
categories partition each prompt across both device timelines.

| GPU timeline, seconds | ns512a · two windows | win22ns · one window |
|---|---:|---:|
| Kernel only | 4.612 | 3.206 |
| Copy only | 3.203 | 2.271 |
| Kernel and copy together | 2.800 | 3.848 |
| Neither | 2.143 | 1.868 |
| Total | 12.759 | 11.192 |

Use every other record starting at index 4 in ns.json, and skip
the first record of submit.json. The following measurements overlap
the table. Kernel sums count work on both GPUs, including concurrent
execution. Logical H2D removes the host legs of peer transfers.

| Per-prompt mean | Two windows | One window |
|---|---:|---:|
| Selections | 8,371,200 | 8,371,200 |
| NVFP4 / MXFP8 expert groups | 21,912 / 4,292 | 12,038 / 2,350 |
| Total kernel launches | 385,304 | 301,770 |
| Unpack, summed GPU seconds | 0.613 | 0.357 |
| Up and down GEMMs, summed GPU seconds | 3.950 | 3.535 |
| Logical H2D GiB | 168.47 | 179.37 |
| Logical peer GiB | 37.86 | 37.86 |
| Exposed expert copies, seconds | 3.102 | 2.178 |
| Of which no pending launch, seconds | 2.761 | 1.824 |
| Expert callback seconds | 7.614 | 5.969 |
| Attention callback seconds | 3.745 | 3.819 |

The larger groups cut expansion work and left more copies under
kernel execution even though upload volume grew. Summing only
kernel_partition cells with no copy, at least one active device,
and every active kernel an expert up or down GEMM gives 1.076 s
in win22ns. Including unpack, gather, activation and scatter raises
that exclusive interval to 1.510 s. Even removing this whole
interval under a frozen schedule would leave 9.68 s. Improving
only expert arithmetic cannot explain the entire gap to the
published Maya time.

The slowest one-window prompt took 12.70 s. It had 4,181 cudaFree
calls, 708 GPU 1 slot reuses and 1.88 s of GPU 1 eviction work.
The other five had 650–1,158 frees, 3,997–4,603 reuses and
0.22–0.54 s of eviction work. Exposed expert copies reached 3.24 s
versus 1.70–2.29 s. That prompt also recorded 1.52 GiB of process
reads and 13,898 major faults. Concurrent Maya checkpoint downloads
and variable allocation churn prevent attributing the wall delta
to window width alone. Use the unprofiled trials for rates.

## Matched prefill timelines against Maya · 16 December 2026

**Exposed expert transfers were almost identical in these two traces.**
The larger opportunity is in the kernel-active intervals and gaps
between submissions. Faster raw copies alone cannot account for
the observed difference under the same overlap pattern.

Use the [matched panel](inkling2-small-competitive-assessment.md#all-nine-shards-and-matched-three-round-prefill)
on core-1. Compare win22ns/extended with the separate Maya ef17e5a
trace build. Keep the same unmapped peer setting on both. In the
Maya raw root, trial3/timing.patch adds an NVTX range named
`maya_prompt` around the existing prefill timer. No changes inside
the timer. The instrumented build SHA-256 is
93457c7f939d5b3a8d927b0aba580ab134abc69d778a5c4824052f9cd7cbb485.
The first wrapper failed reading its child PID before collecting a
usable trace. Use trial4/run.sh, with the saved stdin trial3/once.in.
The postprocessor picked up an older local module after capture.
trial4/post.sh exported the existing trace with Python safe path
enabled. No inference rerun. Use the same Nsight Systems 2026.5.2
options on both builds, `--sample=none --cpuctxsw=none --trace=cuda,nvtx`.

```bash
python3 -B tools/analyze_small_maya.py "$RAW/win22ns/extended" \
    "$MAYA_ROOT/trial4/rotation" "$MAYA_ROOT/trial3/once.in" > timeline.json
```

The analyzer checks the exact seven-request input stream, all
first-token IDs, a pinned two-device startup, zero cached positions,
range count and elapsed time. It checks Inkleberry bytes against
per-device counters. Maya uses whole packed slots. The two slot
sizes must cover at least 99% of host uploads in each range.
Results under profmatch1/timeline.json. Average only the last six
requests, each a distinct 21,800-token prompt. The earlier Inkleberry
trace includes storage traffic and allocator churn. These are
diagnostic timelines, not a simultaneous A/B or a serving benchmark.

| Mean per fresh prompt | Inkleberry direct FP16 | Maya |
|---|---:|---:|
| Kernel only, s | 3.206 | 3.772 |
| Kernel and copy, s | 3.848 | 1.082 |
| Copy only, s | 2.270 | 2.215 |
| Neither kernel nor copy, s | 1.868 | 0.856 |
| Total wall, s | 11.192 | 7.924 |

Those four cells partition wall time across **both** devices.
The following quantities intersect those cells and each other.

| Mean per fresh prompt | Inkleberry direct FP16 | Maya |
|---|---:|---:|
| Kernels active on either device, s | 7.054 | 4.854 |
| Kernels active on both devices, s | 1.717 | 1.037 |
| Expert payload, GiB | 178.91 | 278.66 |
| Of which pinned, GiB | 58.41 | 278.66 |
| Expert DMA without any kernel, s | 2.178 | 2.189 |
| Expert DMA overlapping kernels, s | 3.845 | 1.077 |
| Concurrent uploads to both devices, s | 3.079 | 1.943 |
| Upload GiB per active DMA second, GPU 0 / 1 | 19.76 / 19.60 | 53.50 / 53.47 |

The last row averages per-request device payload divided by the
union of expert copy intervals on that device. The Maya total differs
from the independent counter run due to cache and schedule variation.
Its faster DMA and lower overlap leave almost the same exposed time.
The 3.268 s gap partitions into 2.200 s more kernel-active wall time,
1.012 s more without a kernel or copy and 0.056 s more copy-only time.
This does not prove that hiding or removing individual activities
would save their full measured duration. In particular, changing
copy speed also changes the amount of time kernels compete with DMA.

Across the six-request span, kernel short names containing mma, gemm
or splitK account for 4.83 vs 3.23 cumulative GPU seconds per request.
The 77.84 GiB of Inkleberry device-local copies versus 3.0 GiB in
Maya look expensive by volume, but the two dominant Inkleberry copy
sizes together consume only 82 ms of summed device work. The flash
kernel ran 7,440 vs 2,064 times per request. Test wider query groups
while holding the original arithmetic, KV layout and split count.

### Where the four-component profile spends time · 16 December 2026

On core-1, replay the grouped-attention 21,800-token panel with
`profile-extended` instead of `extended`. Use the same controls as the
[native integration run](inkling2-small-prefill.md#native-nvfp4x4-with-grouped-attention--16-december-2026).
In the campaign raw root the two trace / timing reference pairs are
flash512ns / flash512aba/wide and native512ns / native512scale/wide.
The FP16 capture used the pilot grouped build. For each pair run

```bash
python3 -B tools/analyze_small_long.py --tc \
  "$TRACE/extended/long21800.sqlite" "$REFERENCE/long21800" >break512.json
```

All seven first predictions, logit digests and per-device counts
matched each profile's timing run. The native trace checks eight
ordered launches per tile on one stream. It validates the full
UE4M3 kernel names and grids for 64×64×256 up and 128×32×256 down.
Short names truncate the K dimension. Scatter supplies the logical
row count. Require 6,976,000 assignments in the first 40 layers
and 1,395,200 in the final eight for every prompt. Multiple tiles
of one expert count separately.

Mean cumulative GPU seconds over prompts 2–7 across both devices.
These include overlapping work. Expert selections can differ between
profiles, and this is one capture per profile.

| Work | Expanded FP16 | Native NVFP4x4 |
|---|---:|---:|
| Gather and unpack, or pack and retile | 0.437 | 0.310 |
| Gate and up product | 1.939 | 2.446 |
| Activation including any component fold | 0.067 | 0.239 |
| Down product | 1.040 | 1.507 |
| Scatter including any component fold | 0.134 | 0.320 |
| First 40 layers, expert projections and preparation | 3.617 | 4.821 |
| Final eight MXFP8 layers, same categories | 0.723 | 0.865 |

For each native scatter of R logical rows the products use
16 × ceil(4R / 16) columns. This yields 167,886,768 physical columns
over 41,856,000 assignments across six prompts. At two operations
per multiply-add, 2 × 4,608 × (4,608 + 2,304) per column, the mean
work rises from 444.38 to 1,782.43 TFLOP. Dividing by the cumulative
product time gives about 149 versus 451 TFLOP/s per active device.
These are shape estimates, not hardware counters. The native products
execute roughly three times the arithmetic per second but require
four times the work. They account for 0.973 s of the 1.203 s extra
cumulative time in the first 40 layers. The four-plane arithmetic
preserves the experimental profile's activation accuracy.

Disjoint wall seconds from the same NVTX ranges, averaged over
the six changing prompts. Either device counts as active.

| Profile | Kernels alone | Copies alone | Both | Neither | Total |
|---|---:|---:|---:|---:|---:|
| Expanded FP16 | 3.054 | 1.475 | 3.740 | 1.589 | 9.857 |
| Native NVFP4x4 | 3.648 | 1.170 | 4.052 | 1.526 | 10.396 |

Exposed expert uploads fell from 1.384 to 1.079 s in the separate
timeline.json accounting. They are part of copy-only time. More
overlap hid some of the arithmetic cost. The unprofiled campaign
still favors FP16. Keep the FP32 reference and the current defaults.
For the next native experiment, target product geometry and FP32
intermediate traffic while keeping all four components and fold
order fixed. Dropping components requires a separate numerical decision.

### Native plan crossover on the same six fresh prompts

Reproduce the preceding timeline with nativeLtns and timing reference
nativeLtfull/wide. The two traces differ only in cuBLASLt plan policy.
Both use grouped flash attention and the same four-plane arithmetic.
The tool checks the full UE4M3 kernel names and launch grids against
the report. Through 128 logical rows use the two original kernels.
Above that limit both products must use 256×128×128 tiles. A replay
using an assumed K depth of 256 for the wide tile failed validation.
The full demangled name in the SQLite trace established depth 128.
The corrected analyzer passed the original capture.

| Mean seconds per 21,800-token request | Fixed | Adaptive |
|---|---:|---:|
| Gate and up, cumulative | 2.446 | 1.438 |
| Down, cumulative | 1.507 | 0.839 |
| First 40 layers, all expert stages, cumulative | 4.821 | 3.156 |
| Last eight layers, all expert stages, cumulative | 0.865 | 0.864 |
| Kernels alone, wall | 3.648 | 2.978 |
| Copies alone, wall | 1.170 | 1.523 |
| Kernels and copies together, wall | 4.052 | 3.694 |
| Neither, wall | 1.526 | 1.632 |
| Total profiled wall | 10.396 | 9.828 |

The 42.4% reduction in cumulative native GEMM time agrees in direction
with the isolated English replay. The same 1,782.43 TFLOP per prompt
now corresponds to about 783 TFLOP/s per active device, estimated from
physical matrix dimensions. Native products alone now beat the fixed
FP16 products on cumulative device time. Whole-prompt wall time still
includes the rest of the model and both devices.

Of the 1.523 s with copies alone, 1.433 s was exposed expert upload
time, up from 1.079 s. Removing expert compute also removed some
coverage for DMA. A useful next test is to identify exactly which
uploads strand both GPUs, by layer, cache tier and prefetch status.
The 1.632 s with neither activity needs separate attribution before
treating it as recoverable. See the [unprofiled comparison](inkling2-small-prefill.md#choosing-native-nvfp4x4-plans-by-routed-rows--16-december-2026).

#### Upload attribution

Run `PYTHONPATH=tools python3 -B ../nativeLtns/exposed.py` from each
trace directory under the raw root. The script reuses expert_events
and expert_uploads on each interval from the preceding expert
callback's end (prompt start for layer 0) to this callback's end.
This includes prefetch and reports time by execution interval.
A DMA event alone does not identify a demand miss versus a prediction.

Compute the union with no simultaneous kernels on either GPU,
first across both sources and then for each source individually.
Subtract the pinned union from the total for pageable-only time,
and vice versa. The residual is simultaneous use of both sources.
Mean seconds across the six changing prompts.

| Layers | Fixed exposed | Adaptive exposed | Pageable only | Pinned only | Both |
|---|---:|---:|---:|---:|---:|
| 0–23 | 0.217 | 0.474 | 0.474 | 0 | 0 |
| 24–39 | 0.118 | 0.211 | 0.178 | 0.025 | 0.008 |
| 40–47 | 0.745 | 0.747 | 0.676 | 0.056 | 0.015 |

The last eight layers account for 52% of exposed time after the
change, although the increase occurred almost entirely in the first
40 layers. Pageable-only intervals total 1.329 s. This does not imply
all that time can be saved by pinning. In particular the
[earlier MX-only experiment](inkling2-small-results.md#retest-mx-only-pinning-after-asynchronous-staging)
lost useful pinned hits. Keep the memory caps and placement unchanged.

## Two-position lookup verification · 18 December 2026

On core-1 at b265565, capture the second request of each fixed
suffix rotation. Mark the entire advance, from lookup through commit,
with `ifn_suffix_step`. The scratch build imported the same stage
decorator in the class body. The checked-in marker imports it at
module scope. No GPU or host binary change. One trace per family,
512 generated IDs including the first prediction from prefill. Both
requests in both processes matched the scalar controls on tokens,
prefill and final logit hashes and prompt picks. Use the untraced
[results](inkling2-small-results.md) for rates.

Time in ms per call. Hits commit two tokens. Other rows commit one.
Sum kernel union, exposed expert H2D, remaining copy time and idle
to obtain wall time. The unissued column is a subset of idle with no
recorded kernel or copy invocation pending on either board. It
includes necessary host work and instrumentation.

| Prompt | Step | Calls | Wall | Kernels | Exposed H2D | Other copy | Idle | Unissued | Expert MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Long 21,800 | Scalar | 101 | 31.32 | 16.94 | 4.05 | 0.60 | 9.73 | 6.04 | 188.93 |
| Long | Hit | 197 | 45.55 | 23.85 | 6.42 | 0.96 | 14.32 | 9.95 | 306.46 |
| Long | Reject | 16 | 49.29 | 24.01 | 9.13 | 0.94 | 15.22 | 10.66 | 435.51 |
| Repository 8,192 | Scalar | 385 | 36.36 | 15.19 | 9.03 | 0.62 | 11.52 | 7.37 | 432.89 |
| Repository | Hit | 55 | 78.69 | 22.06 | 33.42 | 1.02 | 22.20 | 15.76 | 1,692.03 |
| Repository | Reject | 16 | 67.54 | 21.83 | 25.21 | 1.00 | 19.51 | 13.63 | 1,260.27 |

These groups sample different parts of the output. Align the archived
dec17BlendTrace scalar steps by **committed token index** before
comparing traffic. For each proposal sum the corresponding one or
two scalar uploads. Both prompts, predictions, digests and prompt
picks matched. The earlier build and different cache histories limit
this comparison to a traffic diagnostic.

| Aligned events | Long scalar / lookup MiB | Repository scalar / lookup MiB |
|---|---:|---:|
| Fallback | 19,381 / 19,082 | 167,656 / 166,662 |
| Accepted | 58,838 / 60,373 | 94,770 / 93,061 |
| Rejected | 1,481 / 6,968 | 8,950 / 20,164 |

The repository hits were costly even on the scalar path. The
16 rejections explain more than the entire net increase in uploaded
bytes on that request. Rollback restores the history but cannot
undo PCIe traffic. For long hits the 9.95 ms unissued includes
4.72 ms across the 48 intervals before expert callbacks, 3.20 ms
inside them and 2.03 ms after the final callback. The corresponding
repository figures are 5.31, 8.37 and 2.08 ms. These are host range
boundaries. GPU work can spill across them.

One avoidable difference lies in attention. Long verification ran
10,224 launches of ifn_small_clip_queries totaling 270 ms, about
1.27 ms per two-position check. Scalar fallback ran 4,848 launches
of ifn_small_clip_one totaling 8 ms. Test sharing the scalar
parallel decomposition across the two positions before changing
any arithmetic. Kernel time alone gives an upper bound on savings.

### Reproduce the suffix trace

Under the [raw root](inkling2-small-results.md#reproduction),
dec18SuffixTrace/run.sh records the guarded environment and commands.
Use the b265565 CUDA build 42f0a8238d0d and decoder host 6c8862fed7a6
from the [live mask rotation](small-decode/PLAN.md#18-december--reuse-peer-residency-for-two-position-verification).
With the committed marker skip the scratch decorator insertion.
In each fresh output directory use PROFILE_WARM=1 REPEAT=7
TC_OUTPUTS=512 with the fixed suffix target, SUITE=dev LENGTH=21800
or SUITE=corpus LENGTH=8192. The profiler stops after the second
generation. Run from dec18SuffixTrace with the updated tools.

```bash
export PYTHONPATH=test:tools
python3 -B tools/analyze_small_suffix_trace.py Long/long21800.sqlite \
  ../dec18GainSolo/long/dots/long21800/generation.json
python3 -B tools/analyze_small_suffix_trace.py Code/long8192.sqlite \
  ../dec18GainSolo/code/dots/long8192/generation.json
```

The SQLite SHA-256 prefixes are b6f020b0b2af and c825cfbe26a1.
Raw Long.full.json, Code.full.json and aligned.py with aligned.log
remain alongside the captures. The analyzer recomputes proposals,
checks every scalar marker and 48 expert callbacks per step, reconciles
the staged copy histograms against device counters and correlates
CUDA submissions with device activity. Both boards returned idle at
2 / 26 MiB. Metrics remained active and inference inactive.
