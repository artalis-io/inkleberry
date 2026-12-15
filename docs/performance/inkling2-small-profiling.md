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
