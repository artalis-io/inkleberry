# Inkling 2 Small on core-1 · competitive assessment

Phase 0 baseline, 14–15 December 2026. Runtime and qualification sources
at [ab71c28](https://github.com/artalis-io/inkleberry/tree/ab71c28e81e50ab3d6dd935cb06456b4a9509024).
The [campaign tools](../../tools/benchmark_small_campaign.sh) are separate
from the engine. A prompt-softmax candidate already in flight at the
start of the campaign is excluded. No Mini or serving changes.

## What Maya actually does differently · 15 December

### Solo expert placement update · 16 December

The [one-row stripe experiment](inkling2-small-streaming.md#keeping-experts-on-their-prompt-gpu-through-solo-decode--16-december)
kept each expert on its prompt GPU during generation. The 8K C
request improved from 21.59 to 23.79 tok/s on first decode. Warm
decode fell from 24.37 to 23.36 tok/s even though the next full
prefill fell from 8.45 to 5.71 s. Both cards now serve experts
during a single continuation. This still leaves a large gap to
Maya's reported 42 tok/s at unmatched conditions. There is no
new 21.8K or independent batch measurement in this experiment.

### Comparison after the 16K window change

Both engines group prompt tokens by expert. The latest [Small trial](inkling2-small-results.md)
uses two windows per layer at 21,800 positions. [Collapsing redundant cache touches](inkling2-small-results.md#collapse-repeated-expert-touches-during-protected-scans)
raised warm repeated throughput from 1,622 to **1,880 tok/s**
through the first prediction (11.60 s). With [parallel first-use staging and experimental DMA](inkling2-small-results.md#parallel-staging-for-incomplete-ram-windows),
the first request took 31.62 s with no process storage reads.
Warm repeats reached **1,916 tok/s** (11.38 s) and three new 16K
inputs in a warm process pooled 1,678 tok/s. [Maya §6.1](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/docs/INKLING2.md#61-measured)
reports 7.25–7.8 s for a fresh 21.8K prompt, or roughly 2,795–3,007
tok/s. The apparent 1.46–1.57× warm-repeat gap compares different inputs,
precision and potentially different expert residency. Both exclude
prefix hits. Maya's UD-Q4_K_XL GGUF and FP16 KV differ from our
original NVFP4/MXFP8 checkpoint and FP32 KV. Those prefill-only
measurements stopped at the first prediction.

With [staged single-query products](inkling2-small-results.md#single-query-attention-with-staged-fp32-products)
the 21,800-token Hungarian request took 31.905 s to first prediction
on first use and averaged 12.343 s on two repeats (1,766 tok/s).
Subsequent decode advanced at 11.81 and 20.31 tok/s respectively
(63 steps each). The previous warm rate was 14.69. Maya’s 42 tok/s
is about 2.07 times the new warm result, with unmatched context and
residency. No paired baseline appears in its published Small table.

The solo control returns to one layer owner at a time for decode.
The [512-token run](inkling2-small-profiling.md) spent 43.94 ms per
late decode transition with no simultaneous device activity. At
42 tok/s the **entire** budget would be 23.81 ms. Even eliminating
the 8.46 ms of copy-only time would leave 35.48 ms. Maya starts
the remote GPU early and overlaps resident picks with uploads.
[Selective remote hits](inkling2-small-results.md#longer-continuation-on-the-same-c-prompt)
alone gave 18.19 versus 18.41 tok/s on the earlier attention build.
The [two-history comparison](inkling2-small-batching.md#where-the-second-card-helps-and-where-it-waits)
kept both cards active for 3.39 of 18.23 s with striped decode.
Yet the time spent uploading expert weights without concurrent kernels
grew from 6.08 to 7.40 s. This costs decode throughput on repeated
C and English despite improving cache locality for the next prompt.
Maya's separate copy stream, device events and fixed cache slots
remain important differences. The paired experiment cannot predict
a solo speedup.

The most relevant differences in the publication revision are in
[ik2_main.cu](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu).

| Decision | Maya | Small experimental path |
|---|---|---|
| Expert scheduling | Lines 1399–1531 count picks, group by expert and reserve each missing slot once. The compute stream waits at the first dependent expert on an event for up to 24 uploads. | [Striped staging](../../test/inkling2_small_text.py) issues resident work early. [Route publication](../../experimental/small/cuda/inkling2_small_cuda_projections.cu) fences each descriptor. The optional DMA path fences recycled slots at compute-wave boundaries. |
| Backing and slots | Lines 785–943 allocate fixed pools by slot size. Packed expert backing allows a single asynchronous copy in the contiguous case. The published run uses pinned host backing. | The device cache can recycle matching retired slots. Changes in size or free-space pressure can force frees and allocations. The experimental [DMA path](../../experimental/small/cuda/inkling2_small_cuda_projections.cu) queues four chunks for eligible reused slots. Other paths retain synchronous copies. Only part of the host backing is pinned. |
| Lookahead | Lines 1365–1398 and 2330–2401 start next-layer copies after submitting current experts. With history, the default threshold is 0.999 estimated probability of use. Deeper lookahead hurt upstream. | The selected predictor replays the previous window for this layer during attention and yields to demand. [Early MX and frequency filtering](inkling2-small-results.md) did not establish a win. |
| Ownership | Lines 248–266 keep attention, KV and dense weights on GPU 0 in EP mode. An optional warm routing profile balances expert ownership by frequency, otherwise a hash chooses the owner. | Attention and KV follow the 24/24 split. Experts alternate by ID. Moving owners can change the order of FP32 partial sums and requires a separate numerical check. |

### What still differs after porting the expert arithmetic

The [published Small expert loop](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L1442-L1517)
and [our experimental loop](../../experimental/small/cuda/project_maya/inkling2_small_tc.cuh)
both gather an expert's rows, expand weights, run two FP16-input
products with FP32 accumulation around SwiGLU, then scatter. Maya
adds weighted rows in expert order to one FP32 accumulator per token.
Our scatter writes one result per pick for subsequent combination.
Changing the sum order can change later routing. The newer
[Maya batch shortcut](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ik2/ik2_main.cu#L2986-L2998)
requires a single GPU and zero misses. It cannot explain the published
two-card result.

The outer loops differ. Maya [finishes all layers for one pass](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L3585-L3599)
before starting the next. [Borrowing expert cache for a larger pass](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L2244-L2250)
is disabled in dual mode. [Small](../../test/inkling2_small_text.c#L573-L601)
finishes both windows of a layer before advancing. Preserve this
locality. In the warm `dmans1/ns1.json` trace, group the last
`ifn_prompt` record's `expert_uploads` by offset across all 48 layers.

| Positions | Pinned GiB | Pageable GiB | Expert copy time with neither GPU executing kernels |
|---|---:|---:|---:|
| First 16,384 | 59.659 | 89.837 | 3.162 s |
| Remaining 5,416 | 0.250 | 0.882 | 0.011 s |

Attribution follows callback intervals, including speculative uploads.
The second window accounts for under 1% of upload bytes. Combining
windows might save repeated weight expansion and launches, with little
PCIe traffic left to save there. The 13.080 s trace has 8.024 s with
at least one active kernel, 3.986 s of copies alone and 1.070 s of
neither. The 55,040 expert GEMMs cost 4.020 cumulative GPU seconds,
which overlap other work. Maya's timing cannot be obtained by
subtracting that sum from wall time.

[Maya's single-token EP path](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L1880-L1986)
starts GPU 1 first to cover the return trip. Each GPU partitions
its picks into hits and misses, runs fused gate/up/SwiGLU and down
for the hits while transfers are under way, then waits for the misses.
GPU 0 combines the two sets of rows. This is a separate scheduling
experiment for decode. A prefill-only result gives no evidence that
the same policy improves multi-token execution or MTP rollback.

The warm 21.8K Nsight capture at `301e80c` (`asyncbase1/ns1.json`)
contains **27,520 expert groups and 55,040 expert GEMMs** for
8,371,200 picks. The 14.593 s trace includes 6.830 s of kernels
alone, 1.059 s of concurrent kernels and copies, 4.122 s of copies
alone and 2.582 s of neither. These are unions across both cards.
The 3.286 s of exposed expert uploads are already included in the
copy-only time. The last eight MXFP8 layers account for 1.822 s
of those uploads and 59.65 GiB of pageable traffic. The first 40
layers account for 1.465 s and 31.07 GiB. This attribution uses
the callback window containing the upload. The trace also records
2,901 CUDA allocations and 3,268 frees across the prompt.

At fixed kernel durations, eliminating every idle and copy-only
interval would still leave 7.889 s in this instrumented run. This
is a diagnostic bound for that timeline. Closing the gap likely
requires both better overlap and shorter device execution. Test
bounded upload groups with explicit slot lifetimes before changing
expert ownership. Moving the same pinned budget to the final layers
alone [failed its earlier control](inkling2-small-streaming.md#reassigning-the-pinned-budget-to-mxfp8-layers).

### Earlier comparison at the device-row milestone

At 21,800 tokens the [GPU-resident row experiment](inkling2-small-results.md#device-row-transport)
reached **946.71 tok/s** with warm expert caches (23.03 s median of
six repeats) against 736.43 and 742.40 using host transfers. No prefix
reuse. The first candidate request reached 368.71 tok/s in that run.
The handoff preserved the experimental control's measured outputs.
Earlier numerical changes still differ from the FP32 oracle.
[Maya reports](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/docs/INKLING2.md#61-measured)
7.25–7.8 s on two cards, **2.95–3.18× faster** than our warm repeats. One card
already takes only 7.7–8.0 s. Decode rises from 22 to 42 tok/s with
the second card. That asymmetry makes GPU placement a poor first
explanation for the prefill gap.

The publication revision's [CLI timer](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L3578-L3623)
starts after initialization, spans the prompt passes and requests a
final argmax when generating. The reported numbers are upstream only.
We lack the actual command, token IDs, cache state and benchmark binary.
They use UD-Q4_K_XL GGUF and FP16 KV. We use original safetensors and
FP32 KV. Neither the speed ratio nor this code review isolates the
impact of quantization.

| Stage | Maya at publication | Inkleberry at 69bbb93 before fused attention and larger windows |
|---|---|---|
| Scheduling | [Large layer passes](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L3054-L3064) can cover 16,384 or 4,096 tokens depending on available scratch. Attention runs in subchunks up to 512. | [Layer-major already](../../test/inkling2_small_text.c), with attention tiles up to 128 and a separate expert grouping every 2,048 rows. |
| Routing | [One router GEMM per layer/pass](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L2360-L2401), then compact top-eight IDs and weights cross to the host for grouping. One layer of lookahead after queueing experts. | 528 expert callbacks at 21.8K. Frame and activation transfers remain alongside routing. |
| Experts | [Per-expert gather, FP16 expansion and two GEMMs](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L1399-L1531), FP32 accumulation. No single cross-expert GEMM required. | [Similar grouping](../../experimental/small/cuda/project_maya/inkling2_small_tc.cuh) for layers 0–39, two activation components for precision. Layers 40–47 still use MXFP8 SIMT in this measurement. |
| Attention | [Fused FP16 path](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L1256-L1273) with tensor-core score and value products when eligible. | Separate FP32 score, state and value kernels. Dense projections also pay for residual components and split-K joins. |
| GPU exchange | GPU 0 sends normalized FP16 rows to GPU 1 and receives one weighted FP32 sum per row. At this length that implies 28.93 GB of expert payload. | 95.715 GB measured in expert intervals in the preceding trace. Combining by rank preserves a different addition order from summing GPU partials. |

### Replay with routing held fixed

Count each expert once per layer and window in the 8,192-token C trace.
All 3,145,728 selections stay fixed. Only the grouping changes.

| Rows per window | NVFP4 groups | MXFP8 groups | Mean rows per NVFP4 group |
|---:|---:|---:|---:|
| 2,048 | 38,963 | 8,048 | 67.3 |
| 4,096 | 21,295 | 4,370 | 123.1 |
| 8,192 | 11,658 | 2,374 | 224.9 |

Reproduce from the campaign raw directory on core-1 with

```sh
python3 - "$RAW/dense4/capture-dense/long8192/prompt-0.jsonl" <<'PYTHON'
import collections, json, sys
layers = collections.defaultdict(list)
with open(sys.argv[1]) as trace:
    for line in trace:
        layer, picks = json.loads(line)
        layers[layer].extend(picks)
assert set(layers) == set(range(48))
assert all(len(p) == 8192 * 8 for p in layers.values())
for width in (2048, 4096, 8192):
    step = width * 8
    groups = [sum(len(set(p[i:i+step])) for i in range(0, len(p), step))
              for p in map(layers.get, range(48))]
    nv = sum(groups[:40])
    print(width, nv, sum(groups[40:]), round(8192 * 8 * 40 / nv, 1))
PYTHON
```

The [preceding 21.8K trace](inkling2-small-profiling.md#split-k-and-wide-attention-at-21800-positions)
recorded 212,794 NVFP4 unpack launches, two per group. Each group writes
3 × 4,608 × 2,304 × 2 bytes of expanded weights, **6.78 TB** in total.
Two passes with one expansion per expert per pass would bound that at
40 × 384 × 2 groups, **1.96 TB**. These are logical scratch writes.
A compressed VRAM hit still incurs expansion. Neither figure measures
physical DRAM or PCIe traffic. Maya's actual pass size is unreported.

That trace spent 31.031 of 66.902 wall seconds in attention callbacks
including dense projections and convolution, and 30.727 in experts.
Even eliminating every copy-only and idle interval leaves 51.988 s
at the recorded kernel durations. First test wider expert unions with
bounded activation scratch and unchanged arithmetic. Separately test
fused attention against the FP32 reference. Recheck logits, routes,
KV and tail chunks before attributing any throughput gain. Keep changes
to KV precision and cross-device reduction order separately gated.

## Phase 0 executive summary

1. **Solo decode.** On strict FP32 with the original weights we measured
   21.59 tok/s at 128/128 and 17.32 at 512/512 on a repeating C workload.
   The 36.08 historical figure was a short zero-upload decode using the
   separate MMA profile. Maya reports 42 tok/s. No matched decode test.
2. **Prefill.** At 21,800 input tokens our FP32 long diagnostic took
   280.13 s cold and 256.58 s warm (~85 tok/s). Maya reports 7.25–7.8 s.
   That is a 32.9–35.4× difference against our repeats. Only the nominal
   prompt length and GPU family match. Precision, KV, prompt IDs, cache
   policy, implementation and timing boundaries differ. No locally
   reproduced Maya model rate.
3. **Paired decode.** Two independent requests deliver 23.66 tok/s
   aggregate against 17.70 serial with the same prompts, up 33.7%.
   Four deliver 20.33. All 5,376 overlapping output tokens and per-lane
   logit digests matched independent controls.
4. **Batching.** Real concurrency, little scaling. Stage overlap does
   not amortize expert math across requests. No matched external B=2
   data. A 9.11 s gap after a first token makes the barrier a poor
   interactive default.
5. **Bottleneck.** At 8K, expert projections (28.06 s) and attention
   (23.11 s) consume 88% of kernel time. At 21.8K the trace attributes 129.12 s
   to attention (93.48 s global) and 76.21 s to expert projections.
   Untraced warm expert uploads took 11.67 s of host calls. The cache and bus cannot explain most
   of this gap. See [measured overlap](inkling2-small-profiling.md).
6. **Highest return.** Tile global attention across queries without changing
   summation order, test grouped expert products with shared operand
   tiles, then overlap bounded staging with resident work.
   [A first attention experiment](inkling2-small-prefill.md) raised
   warm 2K throughput by 7% without altering the default.
7. **Ceilings.** At measured kernel costs, perfect hiding of copies
   and gaps gives ~142 tok/s for 8K and ~47 for 128/128 decode.
   These are schedule-specific upper bounds. The 500 prefill target
   needs new math throughput. 40 decode needs latency reduction in
   more than one component. No evidence yet supports a 3,000 claim.
8. **Borrow ideas.** Separate pass, attention and expert tile sizes
   (Maya), bound backing-store lifetimes (StreamLX), and budget
   concurrency against live memory (2fast2inkling).
9. **Review before redesign.** Preserve 24/24 as an oracle. Reconsider
   single-owner layer execution, inter-phase barriers and host-visible
   activation boundaries. Do not replace them or adopt lower-precision
   arithmetic based on these numbers.

## What we can compare

| Evidence | Inputs and execution | Reported rate | What it establishes |
|---|---|---:|---|
| Inkleberry historical solo, `groupagain.ZNVwWN/mix` | 128 input, 16 output, retained weights, dual-MMA experts | 178.65 prefill, 36.08 decode | The last 15 intervals had zero expert uploads. |
| Inkleberry historical pair, `grouppair.P4QNxt/mix` | Two distinct 16-in/16-out prompts, FP32 expert path, two pipeline stages | 146.80 prefill, 59.86 aggregate decode | 32 input and 30 post-first tokens. Median TTFT 140/218 ms. |
| Inkleberry long replay, `layers126.W92iAV/mix` | Repeated 8,192-token code prefix, sequence reset, frequency policy, dual MMA | 88.56 cold / 143.58 warm body | First prediction only. 333 GiB warm expert reloads, FP32 KV. |
| [Project Maya §6.1](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/docs/INKLING2.md#61-measured) | Two RTX PRO 6000, PCIe 5, UD-Q4_K_XL GGUF, FP16 KV, pinned experts, EP | 42 decode, 21.8K in 7.25–7.8 s (about 2,795–3,007 prefill) | Published. Exact input IDs, starting caches, power and decode length unavailable. |
| [2fast2inkling](https://github.com/thepiglab/2fast2inkling/tree/15202d56414d0bc84ef1c755672d3a6f4d6af9a7) | Eight 96 GB cards, TP8/EP8, 341 active requests | ~4,200 decode at 81 ms per step | About 12.35 tokens per active stream per second under equal progress. Their full text workload averages 1,963 generated tok/s. |

The historical numbers come from different workload sizes **and different
expert arithmetic**. Dividing 59.86 by 36.08 is not a scaling experiment.
The cited prefill gap also crosses a 170-fold difference in prompt length.
See the [original experiment log](../design/inkling2-small.md#group-temporal-convolution-and-kv-preparation)
and [raw summarized long-prompt evidence](../validation/inkling2-small-layer-major-2026-12-14.json).

## Machine and sources

SSH alias `core` resolves to `rtx-85b4`. Pop!_OS 24.04, kernel
7.2.15-76070215-generic, Threadripper 9980X, 64 cores / 128 threads,
TRX50 AERO D, one NUMA node. Linux reports 502 GiB of RAM, around
463 GiB available between processes. DIMM speed and ECC operation
were not independently established. Two RTX PRO 6000 Blackwell Max-Q
Workstation cards each expose 97,887 MiB at 300 W. Both negotiated
Gen5 ×16 under load, topology NODE, CPU affinity 0–127. Observed
2,272/2,287 MHz SM, 13,365 MHz memory, max SM 3,090 MHz. Driver
620.70.10, CUDA 13.5.37, GCC 13.3. NVMe0 CT4000T710SSD8 is Gen5 ×4.
The model is on NVMe1, Samsung 9100 PRO 8 TB negotiated **Gen4 ×4**,
2.7 TiB free on /data. Clocks, power and driver were unchanged.

Inventory commands on core-1 include `lscpu`, `free -h`, `lsblk -d -o NAME,MODEL,SIZE,ROTA`,
`df -h /data`, `cat /sys/class/nvme/nvme?/device/current_link*`,
`nvidia-smi topo -m`, `nvidia-smi -q` and `/usr/local/cuda-13.5/bin/nvcc -V`.
The inference unit was already inactive. Preserve its initial state.
Use the UUID checks and an exclusive operator reservation. The controller's
HS status request returned HTTP 302, so direct systemd checks establish
the local unit state only.

## Pipeline inventory

[Checkpoint hashes and formats](../design/inkling2-small.md#checkpoint-and-hardware-evidence)
were checked against the local Small directory ending in `885d78bfca61`.
A fresh safetensors header inventory gives the following layout.

| Zero-based layers | Expert storage | Packed bytes per expert | Packed bytes per layer | Active bytes per layer per token |
|---|---|---:|---:|---:|
| 0–39 | NVFP4 U8 packs and E4M3 scales | 17,915,904 | 6,879,707,136 | 143,327,232 |
| 40–47 | MXFP8 E4M3 values and U8 scales | 32,845,824 | 12,612,796,416 | 262,766,592 |

Each layer selects 8 of 384 experts. Each selected pair of matrices
has 31,850,496 coefficients. With the two additional NVFP4 scalars
in host backing, expert payload totals 350.26 GiB. Other text tensors
occupy 12.40 GiB, vision 0.61 GiB, independent MTP 3.19 GiB. Embedding
and unembedding are BF16, each 1,852,637,184 padded bytes. Q, O and
attention gate each account for 2,717,908,992 BF16 bytes, K and V
452,984,832 each, relative projection 339,738,624 and routers
169,869,312. 40 local layers and 8 global layers are interleaved
independently of expert precision.

- [Host assembly](../../test/inkling2_small_text.c) in
  `ifn_small_stage_forward` assigns layers 0–23 to GPU0 and 24–47 to
  GPU1. Within each stage a layer sees consecutive windows of at most
  1,024 positions. A long span retains activations across windows.
  The owner prepares each row's embedding, depth mixture, normalization
  and residuals on the CPU. OpenMP can parallelize independent rows.
  Every row still crosses the cut individually. The ordinary driver
  uses a 90 KiB host → GPU0 → GPU1 → host handoff. The pipeline uses
  a host memmove and switches the stage lock after the final frame.
- [Attention](../../experimental/small/cuda/inkling2_small_cuda_attention.cu) has a
  nonblocking stream per stage and lane. BF16 projections use 32-row
  callbacks and 16×16 tiled products with FP32 arithmetic. KV preparation
  and short convolutions group positions, preserving ordered histories,
  static/dynamic taps and six rewind slots. FP32 causal attention uses
  one block per head and query. Each key dot and value-channel sum is
  ordered. One thread handles clipping and softmax per block. Compact
  rings require a scalar fallback where grouped writes could overwrite
  live history. The long probe uses distinct positions. A synchronized
  download returns the result for CPU MLP preparation.
- [Expert dispatch](../../experimental/small/cuda/inkling2_small_cuda_projections.cu)
  groups eight router inputs per launch. Each token returns 8 IDs,
  coefficients and a miss mask. [DeviceExperts](../../test/inkling2_small_text.py)
  stages selected weights, updates device pointers and protects picks
  during the window. Ready projections can overlap missing-weight copies.
  Expert sorting and scatter operate on the current window. Repeat visits
  in another window may reload weights. Scalar decode uses one active row
  per request. In the opt-in MMA build the compressed weights expand to
  FP16 or BF16 for m16n8k16 instructions with FP32 accumulation. This is
  a separate numerical profile. The campaign FP32 build omits both MMA
  macros. Neither profile measures native Blackwell FP4 peak throughput.
- The GPU combines in routing order, updates post-convolution history,
  and returns rows to host frames. The vocabulary projection consumes
  just the final prompt position in greedy mode. Logits return to the
  host for validation, digest and greedy selection on each prediction.
  The Python qualification driver owns checkpoint access, expert caches
  and dispatch. The C11 forward and CUDA kernels are native. Small does
  not yet have the shipped Mini service lifecycle.
- [MTP](../../test/inkling2_small_verify.py) proposes up to seven
  tokens from one sequence. The target evaluates a bounded block and
  commits the agreeing prefix with a correction or bonus where available.
  The driver caps verification at 128 total positions. Accepted proposals
  and useful emitted tokens per target call have different denominators.

## Concurrency

[Lane.execute, run_pair and qualify](../../test/inkling2_small_pipeline.py)
give each request a private history and token stream. Nonblocking streams
do not remove the single owner lock on each stage. The ordinary overlap
mode interleaves separate forwards. A barrier precedes decode. The
optional `--compare-decode` arm instead uses `decode_with` for two
independent model rows, with scalar retirement tails. The `mixed` mode
has no common phase barrier. Neither is MTP. With four requests the
pipeline can repeat the two prompts in reverse order unless four distinct
prompts are supplied. The campaign supplies four. The subsequent
[turnover screen](inkling2-small-batching.md#independent-request-turnover-at-two-four-and-eight-lanes)
extends independent overlap to eight distinct requests. Dynamic
admission, slot recycling and prefix reuse remain unavailable in this driver.
The Mini service's published B=2 cohort contract does not qualify Small.

## External source audit

Clones are external to this worktree. Pin by SHA before inspecting or building.
No source, dependencies, weights or license text were imported. The license
inventory below records provenance for research. Check the exact file and
its dependencies separately before any future adaptation.

### Project Maya

- [Inspected tree](https://github.com/mw00/project-maya/tree/58ad9406b09306780e809c23f8ec70463f398b73)
  at `58ad9406b09306780e809c23f8ec70463f398b73`. The [implementation](https://github.com/mw00/project-maya/commit/1b31f77707cf3b24ddf4a733d769e27a196a53d3)
  introduced the two-GPU path. [Measurement publication](https://github.com/mw00/project-maya/commit/ef17e5a72d8a4435b59d478e23581a5132f50cf5)
  left `src/ik2` identical. The document does not identify a benchmark
  binary hash. Current HEAD has additional paths and gates the legacy
  two-GPU EP mode behind `IK2_UNSUPPORTED=1`. Its current Small setup
  offers smaller IQ mixes. Substituting those would change the experiment.
- [License map](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/LICENSES.md)
  and MIT root. The separate Qwen4 terms do not govern the ik2 path.
  No separate license marker found in the inspected ik2 main, kernel,
  tier, lane and draft files. Vendor tables and dependencies need
  individual review before reuse.
- [ik2_main.cu](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ik2/ik2_main.cu#L12357)
  `forward_prefill_sup` preserves an entire pass of normalized activations
  across consecutive causal attention subchunks. The router sees the
  full pass. Selection returns to the host with one synchronized route
  copy. `run_prefill_moe` groups rows by expert, gathers the permutation
  and chooses row or matrix paths by shape/format. Its FP16 GEMM path
  decodes weights into scratch. Weighted contributions can be scattered
  in expert order using a T×C accumulator. Events gate access to staged
  weights. This separates attention workspace, route union and expert
  tile sizes. Inspect the cache path separately from GPU1 offload and
  looped Mini branches.
- Automatic pass sizes are 4,096 to 16,384, limited by scratch and
  context. `ExpertCache` tracks size-specific pools, positions, recent
  evictions and a separate scan policy. `prefetch_layer` uses selection
  statistics. The report found deeper prefetch and premature copies
  counterproductive. Profile-based EP assigns experts within each layer
  across links while GPU0 owns attention/KV. The historical split needs
  approximately 323 GiB of pinned backing. Core's current shell limit
  is 65,928,864 KiB (62.9 GiB). No pin-limit or host changes attempted.
  Optional CPU work can consume a cold NVFP4 selection while the GPU
  works. A measured CPU/copy crossover is required here.
- [ik2_kernels.cu](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ik2/ik2_kernels.cu#L1010)
  has fused prompt attention with FP16 operands and FP32 accumulation,
  relative terms, sink and window handling. It also has packed E2M1
  decoding and specialized expert kernels. Packed NVFP4 storage alone
  does not establish a native FP4 hardware instruction. Maya's
  register-decode and FP16-limb paths are distinct from an FP4 activation
  contract. Short convolution history survives chunks. Attention
  residual block states live in the pass workspace. Optional long KV
  streaming to host is distinct from SSD expert streaming.
- The [drafter](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ik2/ik2_draft.cu)
  and block verification are single-sequence speculation. The historical
  run reported 2.4–2.7 tokens per step at roughly 260 ms for verification.
  Do not assign Mini's fast all-resident graphs, the DS4 SSD store or
  concurrent decoding to this Small result. Conversation slots and fair
  service slices do not demonstrate joint request GEMM.

### 2fast2inkling

[15202d56414d0bc84ef1c755672d3a6f4d6af9a7](https://github.com/thepiglab/2fast2inkling/tree/15202d56414d0bc84ef1c755672d3a6f4d6af9a7/patches/sm120)
is Apache-2.0 with third-party notices. Six diffs patch SGLang. The
scheduler, admission and expert execution machinery come from the base
image. `srt_models_inkling2.diff` replicates the output head to remove a
logit all-gather. `srt_models_inkling_common_inkling2_moe.diff` changes the
reduction group and offers BF16 combination. The attention patch adjusts
output dtype dispatch. PCIe IPC helps frequent small decode reductions.
The winning serving configuration budgets 0.88 static memory, 0.2
sliding/full ratio, 0.15 recurrent/full ratio, 384 admitted requests.
More KV capacity changed concurrency and retractions. Per-step throughput
and end-to-end goodput differ. On our 24/24 split there is no TP logits
all-gather to eliminate. Replication consumes expert space. Reject BF16
combination and any dtype relaxation for the current numerical contract.
Test memory-aware admission and shape-specific dispatch independently.

### StreamLX and other engines

[StreamLX 0c07c7f1ffa28ccac21e3951ca6b5936bd37adff](https://github.com/srcterm/streamlx/tree/0c07c7f1ffa28ccac21e3951ca6b5936bd37adff/streamlx)
is MIT. In `pool.py`, `StreamingSwitchMLP` protects selected slots,
submits slab reads, and can rank cold candidates by router ordering.
It checks that logits predict the routed set. `pipeline.py` separates
read completion, evaluation and speculative state snapshots. Its
`PipelinedDecoder` overlaps ready work with pending I/O. `session.py`
chunks prefill and `kvcache.py` implements persistent prompt pages.
Transfer the lifetime rules and trace-replay methodology. MLX unified
memory does not model PCIe copies. Keep LRU until rotating and unseen
prompts also win. Never use persistent prefix pages to inflate ordinary
prefill throughput.

The [official checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Small)
and [vLLM implementation report](https://vllm.ai/blog/2026/11/12/inkling2-small)
are additional numerical references. vLLM's high speculative rate uses
TP4 GB200. Its fused attention, launch overlap and draft acceptance
measurements suggest experiments, without a matching hardware result.
[llama.cpp PR 32187](https://github.com/ggml-org/llama.cpp/pull/32187)
is relevant for GGUF interoperability. The [dual Max-Q TensorFold deployment](https://github.com/ZReich/Inkling-2-Small-Blackwell-TensorFold)
uses 2.15 bpw EXL3 and changes residency. None supplies a matched original
checkpoint, equal-cache dual-card result for this comparison.

## Reproducing the external build

On core-1 use a fresh path. An archive of the inspected Git revision was
transferred without Git metadata. The system `/usr/bin/nvcc` mixed toolkit
components and failed on sm_52. Pinning the compiler fixed configuration.

```sh
export PATH=/usr/local/cuda-13.5/bin:$PATH
cmake -S src -B build135 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.5/bin/nvcc \
  -DCUDAToolkit_ROOT=/usr/local/cuda-13.5 -DCMAKE_BUILD_TYPE=Release \
  -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DMAYA_NATIVE_EXPERTS=OFF -DMAYA_BUILD_TESTS=OFF -DFETCHCONTENT_FULLY_DISCONNECTED=ON
cmake --build build135 --target maya-ik2 -j4
cmake -S src -B build135 -DMAYA_BUILD_TESTS=ON
cmake --build build135 --target ik2_kernels_test -j2
```

The optional ggml-cpu dependency is disabled. The ik2-specific kernels
still build. Binary SHA-256 `296fbe8a490cb7c1c47b9603788b3e65ae87a2763ec094e8dbcc695f22f7fc0f`.
No Small GGUF in the accessible model inventory. Available safetensors
are about 367 GiB on disk. A matching nine-shard UD-Q4_K_XL conversion
would requantize tensors. The vendor-layout converter in section 9
addresses a looped 24-layer model. No evidence of a numerically lossless
loader for our Small checkpoint was found in the inspected Maya engine.
No large download, conversion or end-to-end Maya measurement.

## Rerun on core-1

[Build commands and raw results](inkling2-small-results.md). The reference
here is the strict FP32 path on the original packed checkpoint. Expert
LRU budgets 74/80 GiB, host budget 352 GiB including up to 61,432 MiB
of pinned payload. No frequency admission, MTP or prefix reuse.

### Real independent requests

128 input and 128 generated tokens **per request**. C, then add English,
then TypeScript and JSON. Identical short and long weights, different
prompt scratch and output-head placement. Every repetition uses fresh
sequence state. The first trial fills empty application caches. Brackets
give min and max across the six subsequent trials. Rates are tokens/s.

| Requests | Cold TTFT by lane, s | Cold prefill / decode | Repeat prefill | Repeat decode | Repeat wall, s |
|---|---|---|---|---|---:|
| 1 | 27.74 | 4.61 / 8.64 | 41.24 [41.12–41.39] | 21.59 [21.55–21.60] | 8.99 |
| 2 | 26.56 / 32.82 | 7.80 / 15.94 | 29.25 [29.22–29.45] | 23.66 [23.65–23.72] | 19.49 |
| 4 | 29.83 / 38.99 / 33.09 / 42.44 | 12.06 / 17.58 | 36.49 [36.29–36.58] | 20.33 [20.29–20.42] | 39.02 |

| Requests | Repeat TTFT by lane, s | Per-lane output rate after first emission | ITL p50 / p95 / p99, ms | Worst gap, s |
|---|---|---|---|---:|
| 1 | 3.10 | 21.59 | 44.8 / 62.6 / 72.9 | <0.1 |
| 2 | 4.57 / 8.75 | 8.54 / 11.83 | 82 / 108 / 147 | 4.34 |
| 4 | 5.13 / 9.81 / 12.12 / 14.03 | 3.77 / 4.36 / 4.73 / 5.09 | 194 / 238 / 275 | 9.11 |

A cohort returns 256 or 512 real output tokens. Aggregate decode counts
254 or 508 tokens after the barrier. A user's clock keeps running while
other prompts finish. A pooled p99 misses multi-second second-token stalls.
The end-to-end output rates of the repeated cohorts are 13.14 and 13.12.
The independent control rotation C → English → TypeScript → JSON produced
TTFTs of 25.49, 9.05, 5.94 and 4.85 s and decode of 9.35, 15.35, 19.74
and 19.00 tok/s. That is one sample per transition. All seven pipeline
cohorts at each width matched independent greedy outputs and complete
logit digests (1,792 + 3,584 tokens). The forward checks cover these
inputs, without proving semantic quality or a stable tail under load.

### Memory and utilization

Medians over repeats for cache ratios and traffic. Sampled GPU peaks
and mean utilization cover whole processes including setup and teardown.
RSS covers resident mappings too. CPU is expressed in units of one core.

| B | GPU hits by count / bytes | Expert upload prefill / decode GiB | Expert host / locked GiB peak | RSS GiB / CPU | GPU0 / GPU1 MiB peak | GPU0 / GPU1 mean busy % |
|---|---|---|---|---|---|---|
| 1 | 94.97% / 94.75% | 56.80 / 40.83 | 177.90 / 59.98 | 189.06 / 133% | 85,726 / 89,108 | 14.4 / 23.7 |
| 2 | 90.48% / 90.17% | 186.41 / 179.58 | 244.03 / 59.97 | 254.72 / 172% | 85,840 / 89,108 | 22.4 / 35.7 |
| 4 | 89.54% / 89.32% | 332.28 / 462.93 | 281.74 / 59.97 | 288.21 / 180% | 86,068 / 90,856 | 27.0 / 39.1 |

The first sample charged 94.35 / 65.00 / 149.44 GiB of process storage
reads respectively. Repeat medians were zero. Expert uploads per useful
decode token rose from 0.322 to 0.707 to 0.911 GiB. Workload diversity,
order, the cache split and scheduling are confounded. The table cannot
isolate the price of one more lane. The [serial control](inkling2-small-batching.md) uses the same prompts
and two stage banks.

Solo expert peaks are 73.98/78.32 GiB. Each device owns approximately
5.06 GiB of dense attention matrices and 81 MiB of routers. The BF16
head (1.73 GiB padded) belongs to GPU1 in ordinary runs and GPU0 in long
runs. There are also constant buffers, transient expert groups, CUDA
context, history and scratch. Sampled process totals cannot isolate
each allocator. Per lane KV payload is 8,192 bytes per layer-position
(8 heads × 128 channels × two FP32 vectors). With capacity C, ordinary
execution needs 8,192 × (40 min(C,1024) + 8C) bytes. Long mode uses
all 48C positions to prevent aliasing during grouped writes, about 3 GiB
at 8K. Two nine-vector host frame arrays add 324 KiB per prompt token,
plus 18 KiB for the final vector. History cannot alias across lanes.

## What is actually batched

The path is already layer-major. Replacing a loop of singleton forwards
does not describe the remaining work. These are three different widths.

1. `ifn_small_device_bf16` uses genuine 16-row tiled products for aligned
   BF16 projections, two tiles per 32-position callback. A residual tile
   goes through the shared BF16 linear launcher. KV, causal attention and
   convolution are device operations. Each channel advances convolution
   taps in order. Relative projection, sink and dynamic temperature are
   part of the attention contract. Softmax and channel accumulations
   are still ordered within each query.
2. `ifn_small_begin_split` performs a stable host counting sort by
   availability and expert. `ifn_small_pack_tiles` and
   `ifn_small_project_prompt` issue separate 4, 2 and 1-row products
   in FP32, even when hundreds of tokens want one expert. Miss handling
   protects at most 1,024 positions. The prepared range overlaps refill
   on another stream. Output slots are disjoint until
   `ifn_small_accumulate_selected`. The current grouping saves copies
   but does not exploit a whole prompt as a GEMM dimension.
3. The two-stage pipeline overlaps requests under separate locks.
   The regular arm shares no expert product across requests. GPU-resident
   routing still synchronizes with the host for the expert table.
   Per-row mapped embedding reads, depth normalization, residual math,
   CPU-visible cut frames, returned projections, sampling and the
   per-miss memory check remain. An entirely device-resident hit path
   would require a new ownership protocol for the cache and a native
   stage boundary. Attention and convolution histories can stay on
   device under the current model.

## Bounds and confidence

Use [work(n)](../../tools/analyze_small_prefill.py) for useful matrix and
causal FLOPs. Count two operations per multiply-add. 4.713B dense, 0.085B
router and 12.231B selected expert coefficients give 17.028B per body
position before attention, excluding normalization, convolution and the
final-only head. The packed expert demand before reuse is 7,835,222,016
bytes per position. At 8K the body needs about 35.88 GFLOP/position.
500, 1,500 and 3,000 tok/s require respective sustained useful rates of
17.94, 53.81 and 107.63 TFLOP/s plus overhead. At 21.8K the requirement
rises to 37.26 GFLOP/position. A peak low-precision tensor-core rate
cannot certify any of those rates under FP32 semantics.

The earlier 8K [layer-major trace](../design/inkling2-small-prefill.md)
has 23.09 s attention, 4.79 s dense and 4.62 s expert MMA. Replaying
the interval union from `ltr126.dej9NC/trace8192.sqlite` gives 21.74 s
of GPU0 activity, 23.30 s of GPU1 activity and **zero** simultaneous
kernel/copy activity between GPUs. Even hiding all copies and eliminating
all gaps at fixed serialized kernel cost gives about 238 tok/s.
Attention alone exceeds the entire 16.38 s budget for 500 tok/s. This
ceiling applies to that MMA workload. The strict FP32 baseline needs
independent attribution.

With 40.83 GiB per 127 decode intervals, an ideal single 53.6 GiB/s link
needs 0.762 s just for uploads. At 28 GB/s pageable, about 1.57 s.
Actual generation took 5.88 s. A 40 tok/s target has 25 ms per step, of
which payload alone takes at least 6.0 ms at the pinned rate. Overlap
can hide part of that service time. A longer-context working set can
change it dramatically. Never add cumulative host API waits to GPU time.
The 107.1 GiB/s concurrent ceiling requires actual independent traffic.
Physical DRAM and tensor-pipe counters remain unverified. Device counters
require additional privileges on this host and passwordless sudo was
unavailable. The kernel trace does not measure either hardware counter.

## Decisions for the next experiment

- High confidence in real pipeline concurrency and exact matches on
  this panel. Low confidence in any cross-engine multiplier. The 42
  published vs 36.08 historical comparison implies 1.16×. The new
  21.59 result implies 1.95×. These ratios mix cache states, prompts,
  arithmetic and hardware settings. Neither estimates an engine effect.
- The initial 8K diagnostic has a
  static shared-memory assertion on the per-query score buffer, a
  host context cap and an explicit one-prediction contract. Simply
  increasing a CLI constant would not make it safe. The [extended probe](inkling2-small-results.md#bounded-extended-probe)
  supplies bounded scratch for the length-only comparison.
- First address the long attention critical path, preserving relative
  logits, clipping, temperature, sink, ordered accumulation and history.
  Second test grouped projections with shared input tiles. Third
  overlap bounded staging with resident computation and evaluate
  scan-resistant residency on fresh and rotating inputs. Treat joint request grouping and simultaneous two-link
  expert ownership as architectural decisions requiring evidence.
  Retain private histories and a fixed numerical profile per request.
- Adopt Maya's independent pass and workspace dimensions, StreamLX's
  explicit lifetime management and 2fast2inkling's admission accounting.
  Avoid assuming that replication or speculative verification is free.
  Measurements must separate layer scheduling from reductions, cache
  policy, attention precision and kernel changes.

### Independent Maya check

After the build run `build135/ik2_kernels_test` and separately
`IK2_TEST_TIME=1 build135/ik2_kernels_test` on an idle reserved GPU.
The normal test failed six bitwise comparisons in both the CMake and
direct builds. IQ3_XXS (N=1031) and IQ4_XS (N=513) failed at T=2,5,8
for `mv_blocks_rows` vs `mv_blocks`. See `ctest.log` and `test.log`.
Timing mode ran three times. Its synthetic Q8 planar 49,152-row single
column took 0.155, 0.154 and 0.155 ms for 240.6 MB, using the test's
own best-of selection. See `time-{1,2,3}.log`. These tests neither
reproduce nor disprove the published Small result.

### Live long-prompt results

[Fresh sequence measurements](inkling2-small-prefill.md) on the
strict path put median warm throughput through the first token at
82.63 / 96.28 / 95.87 tok/s on 2K / 4K / 8K C prefixes respectively.
Every warm pass reloaded the full expert union despite RAM hits.
[Backing and capacity analysis](inkling2-small-streaming.md) and
[request isolation](inkling2-small-batching.md) give the implications.

### Which Maya scheduling changes transfer to Small?

The [publication revision](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L2341-L2401)
queues the next layer's predicted misses after enqueuing the current
experts. With enough cache, [prefetch_layer](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L1365-L1397)
initially considers every owned miss. After 16 × expert count picks it
uses a smoothed estimate of the probability of at least one selection
in this pass, with default threshold 0.999. The compute stream waits
on events for groups of 24 copies as needed. Their source comments
report that deeper lookahead increased copies from 244 to 328 GiB and
time from 8.05 to 9.73 seconds. These are upstream observations.
Our 24-miss waves already overlap within a layer. Predictive lookahead
would require separate slot lifetime tracking across layers.

The [expert placement](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L2563-L2596)
defaults to hashing. With a frequency file Maya sorts by popularity
and assigns each expert to the less loaded device at equal shares.
The paper does not specify whether a frequency file was used.
On our fixed 8K C routing trace, use the first 2,048 positions for
counts and the next 6,144 for evaluation. At each layer count work
on the busier GPU and sum across layers. Divide by half the total
work. Count groups once per expert per layer in the evaluation slice.

| Placement | Worst layer's larger share | Picks vs ideal | Groups vs ideal |
|---|---:|---:|---:|
| Inkleberry alternating IDs | 68.04% | 1.1069× | 1.0220× |
| Maya default hash | 64.57% | 1.1230× | 1.0323× |
| Frequency split from first 2K | 55.33% | 1.0294× | 1.0206× |
| Hindsight split using evaluation counts | 50.00% | 1.0000× | 1.0025× |

This replay cannot predict elapsed time. It excludes migration, cache
capacity, transfer overlap, expert formats and group shape. The prior
comes from the same document. Moving weights during a prompt could
cost more than the gain. Even perfectly balancing these picks leaves
the expansion and [dense scratch traffic](inkling2-small-profiling.md#where-maya-avoids-intermediate-traffic)
largely intact. Keep the current placement until a cross-document
test justifies a change.

Reproduce from the raw root. Ascending ID breaks frequency ties in
this replay. The C++ sort in Maya does not specify tie order.

```bash
python3 - <<'PY'
from collections import Counter
import json
with open('lt2/trial/capture/long8192/prompt-0.jsonl') as f:
    rows = [[] for _ in range(48)]
    for line in f:
        layer, picks = json.loads(line)
        rows[layer].extend(picks)
assert all(len(p) == 8192*8 for p in rows)
for method in ('stripe', 'hash', 'prior', 'oracle'):
    total = peak = groups = distinct = 0
    for layer, picks in enumerate(rows):
        freq = Counter(picks[:2048*8] if method == 'prior' else picks[2048*8:])
        load, owner = [0, 0], {}
        for e in sorted(range(384), key=lambda e: -freq[e]):
            d = int(load[0] > load[1])
            if method == 'stripe':
                d = e % 2
            if method == 'hash':
                h = (e*2654435761 + layer*40503) & 0xffffffff
                d = int((h >> 8) % 10000 < 5000)
            load[d] += freq[e] + 1
            owner[e] = d
        test = picks[2048*8:]
        high = max(Counter(owner[e] for e in test).values())
        peak = max(peak, high / len(test))
        total += high
        groups += max(Counter(owner[e] for e in set(test)).values())
        distinct += len(set(test))
    print(method, round(peak,4), round(total/(48*6144*4),4), round(2*groups/distinct,4))
PY
```

### What still separates the two 21.8K runs?

The [published Small table](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/docs/INKLING2.md#61-measured)
puts one RTX at 7.7–8.0 seconds and two at 7.25–7.8. Decode rises
from 22 to 42 tok/s. The single GPU already achieves most of Maya's
prompt throughput. Prioritize work performed on each GPU during prefill.

Our [8K window return run](inkling2-small-results.md#comparing-8k-and-16k-expert-windows)
took about 22.46 seconds warm (970.49 tok/s) with the experimental
profile. The apparent 2.88–3.10× gap compares the same length only.
Maya used UD-Q4_K_XL, FP16 KV and pinned experts. Our original weights,
FP32 KV storage, partial pinning, input text and cache state differ.
Neither the warm replay nor its first pass establishes equivalence
to Maya's fresh prompt. No new decode comparison follows from this test.

- **Dense products.** Maya's [matrix path](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L461-L475)
  accepts a single FP16 input. [Our K8 path](../../experimental/small/cuda/inkling2_small_dense_tc.cuh)
  produces 3 BF16 components × 8 partial sums. At the previously
  traced 20,619,067,392 eligible outputs this implies 1.98 TB written
  and 1.98 TB reread for partial sums alone. These are logical bytes.
- **Expert products.** Both engines gather by expert and run gate/up
  and down GEMMs. [Maya](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L1488-L1503)
  uses one FP16 row per assignment. [Our residual profile](../../experimental/small/cuda/project_maya/inkling2_small_tc.cuh)
  sends two through each product. Doubling matrix rows does not imply
  double wall time. Compare single and residual operands independently
  with fixed routing before a full numerical replay.
- **Expert returns.** [Maya](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L1519-L1530)
  ships a 9 KiB FP16 input and returns one 18 KiB FP32 sum per position
  per layer. [Our striped implementation](../../experimental/small/cuda/inkling2_small_cuda_ep.cuh)
  ships 18 KiB and returns 18 KiB per remote selection to preserve
  rank order. At four remote selections out of eight, that is 90 vs
  27 KiB, or 89.8 vs 26.9 GiB over 48 layers and 21,800 positions,
  excluding metadata. This illustration assumes balanced routing.
  Local summation changes the floating-point reduction order.
- **Scratch lifetime.** At 8,192 rows the rank outputs occupy 1,152 MiB
  per GPU. Gate/up also reserves 1,152 MiB because it doubles as the
  full peer return buffer. The residual GEMM itself needs at most
  288 MiB there. An additional 576 MiB activation array serves the
  fallback path, which sees only one row with all-layer tensor cores.
  Shrinking the return buffer requires bounding peer transfers too.
  Allocation savings alone do not predict throughput.

[Window profiling](inkling2-small-profiling.md#wider-expert-windows)
shows 2.922 s of exposed expert uploads in the 23.831 s 8K trace.
Hiding all of those intervals alone still leaves about 20.91 s in
that trace. Neither deeper prefetch nor wider windows can account for
the observed difference on present evidence. Measure arithmetic and
reduction changes separately against the preserved FP32 reference.

### What remains after per-GPU sums?

At the [published revision](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L3585-L3600)
Maya separates the attention slice from the expert pass. Its default
512-position attention slice would invoke the layer attention routine
2,064 times at 21,800 positions with 16K passes (43 × 48). Its
[scratch loan](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L2244-L2249)
excludes dual GPUs. The exact benchmark flags are unknown. Maya
[still synchronizes routes on the host](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L2364-L2400)
once per layer per pass. It queues the next layer's prefetch after
submitting the current experts.

Second 21,800-position prompt, Nsight wall intervals on core-1
(`ifn_prompt.callbacks` in the raw reports). These intervals include
waiting. Never add cumulative kernel times to them.

| Experimental profile | Attention, projections and conv | Experts incl. routing and copies | Remaining | Total |
|---|---:|---:|---:|---:|
| Rank order, `bulkep2/bulkep2.json` | 6.968 s | 12.814 s | 1.760 s | 21.542 s |
| Per-GPU sums, `sum2/ns.json` | 7.112 s | 11.658 s | 1.378 s | 20.148 s |

Both issued 8,256 attention callbacks (172 × 48 at 128 rows) and
144 expert callbacks. Four times the attention calls does not imply
four times the arithmetic. Only 0.169 s inside the second profile's
attention callbacks had neither kernels nor copies running. Compare
matrix shapes, scratch traffic and history updates at 128 and 512
rows with expert scheduling held fixed. Check causal masking,
sliding-window boundaries and router selections before timing.

[Unprofiled warm medians](inkling2-small-results.md#per-gpu-reduction-trial)
were 20.40 and 19.35 seconds. The latter is 2.48–2.67× Maya's
published fresh-prompt time. This compares length only. The per-GPU
sum changed routing on the 8K regression. The earlier single-input
expert and dense trials saved 1.22 and 2.07 seconds independently
against an older control. These savings cannot be added to predict
a combined result. Neither changing cache policy alone nor eliminating
the attention stage alone explains the full observed difference.

### When does each engine move experts?

The [combined arithmetic trial](inkling2-small-results.md) takes
16.024 s for a warm 21,800-token replay. It already groups tokens by
expert, runs single-input tensor-core products on eligible matrices
and returns one partial sum per GPU. These changes narrowed the gap
without matching Maya's precision, residency or prompt. The remaining
difference includes **when transfers start**.

- In [Maya's layer loop](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L2337-L2398),
  each card queues predicted misses for the next layer on a copy
  stream after the current expert work is submitted. The initial
  layer is primed before attention. Both devices use GPU 0's routing
  history. The host still waits for actual top-k indices.
- [The predictor](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L1365-L1398)
  initially considers every owned, uncached expert. Once a layer has
  enough samples it uses the estimated chance of at least one selection
  in this pass (default threshold 0.999). Events fence groups of copies.
  Upstream comments report deeper lookahead increased traffic from 244
  to 328 GiB and time from 8.05 to 9.73 s. This is a separate experiment
  from the published 7.25–7.8 s benchmark.
- In [our prompt driver](../../test/inkling2_small_text.py),
  `project_prompt` gets this layer's actual picks before staging.
  `stage_stripes` submits to the GPUs concurrently only when **every**
  selected host entry is present. Otherwise one caller walks the
  selections while the reader manages RAM residency. The reader's
  checkpoint lookahead does not preload the next GPU layer.

A controlled scheduling experiment should record demand misses,
useful and unused prefetch bytes, displaced hits, and stall time
on each card. Keep the same expert capacity, activation arithmetic
and order of combination. Test unseen prompts and transitions as
well as repeats. Do not use the test prompt's future picks as input.

### What is still materially different after single-component GEMMs?

Separate the [published dual RTX run](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/docs/INKLING2.md#61-measured)
from the [later setup defaults](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/docs/INKLING2.md#10-inkling-2-small-through-the-setup).
The former uses UD-Q4_K_XL with FP16 KV. The latter offers IQ2_XXS-mix
with 133.8 GiB of experts and a smaller IQ1_S mix. Fitting the former
benchmark to the latter footprint would misstate the residency advantage.
The [later optional batch path](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ik2/ik2_main.cu#L2971-L2999)
requires a single GPU with all picks resident. It cannot explain the
published dual-card measurement. In the [published implementation](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L1484-L1515)
each active expert still expands weights into FP16 and runs two GEMMs.

For 21,800 positions, the [previous-window prefetch trial](inkling2-small-results.md)
gave 15.355 s warm (1,419.73 tok/s), 1.97–2.12 times Maya's published
7.25–7.8 s fresh. Different prompts, weights, host residency, cache histories
and precision prevent attributing that ratio to engine efficiency.
Neither measurement establishes output generation speed.

The separate demand-only control in `vcalc/scalar.json`, second
`ifn_prompt`, gives the following wall accounting. The 16.283 s trace
contains 10.382 s in expert callbacks, 4.575 s in attention callbacks
including dense and convolution, and 1.326 s elsewhere. Across these
same intervals 4.115 s had copies alone and 1.432 s had neither kernels
nor copies. Even deleting both entirely leaves 10.737 s at unchanged
kernel occupancy. Transfer overlap alone cannot close this gap.

| Difference | Evidence and consequence |
|---|---|
| Host source and timing | Of 149.157 GiB of expert uploads, 89.25 GiB came from pageable memory. Maya pins all expert backing and schedules one layer ahead. Our previous-window predictor gained about 4% on repeats. Test bounded pinned overlap on unseen prompts separately. |
| Expert temporary storage | Maya immediately scatters each product into one FP32 accumulator per token. Our [per-card reduction](../../experimental/small/cuda/inkling2_small_cuda_ep.cuh) still reads eight reserved output slots per token across both cards. Each [work area](../../experimental/small/cuda/inkling2_small_cuda_projections.cu) reserves 1,152 MiB each for up and output and 576 MiB for activation at 8K. |
| Pass count | Maya can use two 16K passes, subject to free memory. Scratch borrowing is disabled in dual mode. We use three 8K passes. Our earlier [width reversal](inkling2-small-results.md#comparing-8k-and-16k-expert-windows) found 975.36 vs 970.49 tok/s with less expert capacity at 16K. Width alone gave little benefit. |
| Attention | Maya's default 512-row slice and FP16 KV differ from 128 rows and FP32 KV. Our previous 512-row experiment remained close to the control. Changing KV precision would require a separate numerical decision. |

The most informative next comparison is compact expert scratch at
**fixed capacity and arithmetic**. Retain the current ascending expert
order on each card and compare all routes and logits before using the
freed space for residency or larger passes. Measure the effect of those
two uses separately. Immediate scatter adds launches and can regress
small groups. Record both wall time and peak allocations.

### Rechecking Maya after the 16K scan changes

Use the [revision introducing the benchmark](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/docs/INKLING2.md#L194-L221)
for attribution. The exact executable and flags are unavailable.
[Later source](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ik2/ik2_main.cu#L14193-L14199)
selects a different default for two cards. The reported run used
`IK2_EP=1`. Its 42 tok/s is single-request decode. There is no
corresponding independent-request throughput figure in that table.

At 21,800 positions Maya reports 7.25–7.8 s for a fresh prompt.
[Our experimental profile](inkling2-small-results.md#retaining-high-demand-pageable-experts-during-scans)
took 32.15 s on its first C prompt and 10.62 s median on six
replays with warm experts and no prefix reuse. The latter is 2.82–3.37 s
longer, even with repeat locality. The prompts, expert residency at
entry, checkpoint and KV precision differ. These timings do not
establish a normalized engine speed ratio.

| Decision | Maya at the reporting revision | Small experimental path on core-1 |
|---|---|---|
| Traversal | [Prompt passes](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L3585-L3598) each traverse all layers. | [Every window of a layer](../../test/inkling2_small_text.c#L580-L600) runs before the next layer. This lets the tail reuse that layer's experts. Both paths group tokens by expert. |
| Ownership | GPU 0 owns dense, KV and routing. [Expert assignment](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L2563-L2595) uses a hash or optional historical pick counts. | Dense ownership changes at layer 24. Expert ID parity assigns both cards work in every layer. Changing stripes changes FP32 partial sums and requires numerical qualification. |
| Overlap | [One layer ahead](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L2337-L2398) from fully pinned expert backing (~323 GiB). With insufficient history it can issue copies even on first use. | [PromptPrefetch](../../test/inkling2_small_text.py) uses past picks during attention and yields at routing. Mapped backing has a bounded pinned subset. First use has no pick history. |
| Compute | [Expand GGUF weights to FP16, gather rows, GEMM, scatter immediately](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L1485-L1529). Both GEMMs accumulate in FP32. | Original NVFP4/MXFP8 checkpoint, experimental tensor-core projections and FP32 KV. [Compact scratch](../../experimental/small/cuda/inkling2_small_cuda_projections.cu#L103-L135) still keeps eight output slots per row because waves can finish out of order. |
| Peer link | FP16 input and FP32 partial sum. | [FP32 input, route descriptors and FP32 partial sum](../../experimental/small/cuda/inkling2_small_cuda_ep.cuh). Extra input alone is 21,800 × 48 × 4,608 × 2 bytes, or 8.98 GiB. |

At 16,384 rows the eight output slots reserve 2,304 MiB per card.
One FP32 accumulator would use 288 MiB, saving at most 2,016 MiB
before reordering buffers. A direct scatter in arrival order would
break cache-independent accumulation. Test bounded ordered retirement
and measure the cost of waiting for missing experts first.

The [warm trace](inkling2-small-results.md#retaining-high-demand-pageable-experts-during-scans)
contains 7.994 s with a kernel active on at least one device. Simply
removing every interval with no kernel running still leaves a longer
trace than Maya's reported wall time if kernel scheduling is held
fixed. This is a diagnostic on an instrumented replay, not a hardware
limit. Separate first-use transfer delays from warm critical-path
work. Measure overlap between the two GPUs and time in expert unpack,
GEMM and combine before replacing the scheduler. No evidence here
supports pinning the whole model, deeper speculative lookahead or
changing KV precision.

### Which Maya scheduling choices apply to which phase? · 16 December

The most informative control in [Maya's measurements](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/docs/INKLING2.md#61-measured)
is its **single** RTX PRO 6000. At the same reported precision and
prompt length, one GPU took 7.7–8.0 s and two took 7.25–7.8 s.
Those ranges overlap. Decode rose from 22 to 42 tok/s. A second
GPU alone cannot explain Maya's prompt rate. The report gives no
decode context length or separate paired-request result.

* **Prefill.** [The prefill loop](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L1442-L1529)
  resolves slots, queues outstanding copies on a copy stream, and
  records a completion event per group of up to 24 misses. The compute
  stream can use hits and wait for each group at its first dependency.
  [The outer loop](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L2378-L2398)
  still synchronizes a route readback every layer. It submits next-layer
  prefetch after scheduling the current MoE. Moving that submission
  before routing increased traffic in Maya's own experiments.
* **One-token decode.** [The two-GPU overlap branch](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L1889-L1968)
  submits GPU 1 first to cover its extra activation and result transfers.
  Each GPU queues its selected misses before launching hits. A stream
  event guards only the missing group. GPU 0 combines returned rows
  using the route mapping. This branch requires overlap enabled and
  internal profiling disabled. The prefill group size does not apply.
* **Implication for Small.** Separate the benefit of earlier submission
  from that of keeping expert dispatch and dependency tracking in
  native code. An earlier copy can still leave the GPU waiting on
  host-side retirement and descriptor publication. For prompts, compare
  the time until the first dependent group can run with the time to
  finish the entire wave. Preserve deterministic combination order.

### Fresh text after initialization · 16 December

The [seven-prompt rotation](inkling2-small-prefill.md#fresh-21800-token-inputs-in-a-loaded-worker--16-december)
distinguishes a new prompt from a new process. No prefix reuse in
any local case. Time covers prefill through one prediction. Local
fresh-input rates are pooled across six equal-length inputs per control.

| 21,800 positions | Seconds | Input tok/s |
|---|---:|---:|
| Inkleberry, first C prompt, empty expert caches | 31.59–31.60 | 690 |
| Inkleberry, new text in loaded worker | 11.21–11.53 mean | 1,891–1,945 |
| Inkleberry, immediate C replays in separate controls | 10.48–10.58 | 2,060–2,081 |
| [Maya, published fresh prompt](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/docs/INKLING2.md#61-measured) | 7.25–7.8 | 2,795–3,007 |

The loaded-worker comparison leaves roughly 3.4–4.3 seconds to
investigate at matched length. The engines used different prompts,
weight formats and KV precision. Maya's exact initial residency
remains unknown. Removing all exposed expert transfers in our
loaded-worker trace would recover at most 1.74 seconds with the
remaining schedule fixed. The next comparison needs to account for
dense execution as well as data movement. These numbers give no
new evidence about decode, MTP or concurrent requests.

### Which multi-GPU Maya path are we comparing? · 16 December

Rechecked upstream at [f8cbd3e0](https://github.com/mw00/project-maya/tree/f8cbd3e0ba75bd661664dc146ea64ec5ea1017fb).
Three configurations matter for this comparison.

* The [published 7.25–7.8 s and 42 tok/s](https://github.com/mw00/project-maya/blob/f8cbd3e0ba75bd661664dc146ea64ec5ea1017fb/docs/INKLING2.md#L195-L206)
  still refer to UD-Q4_K_XL, FP16 KV, pinned experts and IK2_EP=1.
  The newer [setup defaults](https://github.com/mw00/project-maya/blob/f8cbd3e0ba75bd661664dc146ea64ec5ea1017fb/docs/INKLING2.md#L757-L783)
  use IQ2_XXS-mix with a reported 142 GiB resident footprint. That
  fits across these cards. Our original expert payload alone is
  350.26 GiB. Running that setup would answer a different question.
* [IK2_PF_GPU1](https://github.com/mw00/project-maya/blob/f8cbd3e0ba75bd661664dc146ea64ec5ea1017fb/src/ik2/ik2_main.cu#L4321-L4325)
  optionally computes GPU 1's resident misses from GPU 0's perspective
  and returns a partial sum. CUDA requires explicit opt-in and at least
  [32 rows](https://github.com/mw00/project-maya/blob/f8cbd3e0ba75bd661664dc146ea64ec5ea1017fb/src/ik2/ik2_main.cu#L4471-L4489).
* [PFX](https://github.com/mw00/project-maya/blob/f8cbd3e0ba75bd661664dc146ea64ec5ea1017fb/src/ik2/ik2_main.cu#L5598-L5608)
  is enabled on eligible offload splits by default. EP, TP and PF_GPU1
  exclude it. [pfx_plan](https://github.com/mw00/project-maya/blob/f8cbd3e0ba75bd661664dc146ea64ec5ea1017fb/src/ik2/ik2_main.cu#L5800-L5853)
  leaves resident experts on their cards. It assigns RAM experts in
  descending order of demand to minimize estimated layer finish time.
  It charges for input, expert copies, computation and returning FP32
  rows. GPU 0 combines individual results in expert order. Attributing
  the published EP speed to this newer scheduler would be incorrect.

The split 512/128 trial averaged 10.74 s per fresh 21,800-token input
after startup (2,031 tok/s). Maya's published rate is 1.38–1.48×
higher at that length. Different input, precision and initial residency
still prevent a controlled comparison. No local Maya timing is implied.

**Measured placement, modeled traffic.** In the seven captures under
`dense512routes/candidate/long21800`, for each [layer, picks] JSONL
packet let E and O count even and odd expert IDs respectively. The
sum of max(E,O) over the 96 packets per prompt exceeded half the
total picks by 8.45–11.51%. This is a row-count imbalance under a
uniform row-cost assumption. It cannot predict elapsed time with
unequal GEMM sizes, staging costs and cache hits.

Holding placement fixed, sum O in layers 0–23 and E in 24–47. Returning
that many full FP32 outputs at 4,608 channels costs 71.11–73.05 GiB per
prompt. A single FP32 partial per layer and token costs 17.96 GiB.
Both estimates exclude inputs and protocol overhead. These are payload
estimates for our traces, not measured Maya PCIe counters.

**Decision.** First investigate scheduling late RAM misses within
the current stripes. [Our reduction](../../experimental/small/cuda/inkling2_small_cuda_ep.cuh#L11-L23)
sums even and odd IDs separately. Moving experts between GPUs changes
those partial sums unless we also route their outputs back to the
original reduction slots. Any cross-stripe experiment must account
for those bytes and preserve the qualified arithmetic. The measured
row imbalance alone gives little reason to move every remote output.

### NVFP4 on disk versus NVFP4 arithmetic · 16 December

The 40 NVFP4 expert layers store packed weights. In the experimental
[Small TC path](../../experimental/small/cuda/project_maya/inkling2_small_tc.cuh#L31-L82)
each projection expands those weights to FP16. Both cuBLASLt input
layouts use CUDA_R_16F and the output and accumulation are FP32
([fixed GEMM](../../experimental/small/cuda/inkling2_small_fixed_gemm.cuh#L20-L24)).
The [Maya prefill expert loop at the reporting revision](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L1485-L1504)
also expands both projections to FP16. Its published time therefore
does not demonstrate native FP4 multiplication. A [block-scaled
FP4 GEMM](https://docs.nvidia.com/cuda/cublas/index.html#d-block-scaling)
would also require a numerical decision about activation precision.
Keep the original weights, FP32 oracle and TC qualification unchanged.

Reanalysis of the **128-row** rotating prompt trace, before the
split-tile improvement. Run `python3 -B bound-nv.py extended/long21800.sqlite`
in `turn218ns`. Across prompts 2–7, on each GPU in start order, pair
each ifn_tc_unpack or ifn_mx_expand with the following
nvjet_sm120_hss_mma_64x64x64 product. Counts match exactly for
262,940 NVFP4 and 51,504 MXFP8 projections. Merge concurrent
intervals across both devices, then divide by six.

| Event | Mean seconds active on either GPU |
|---|---:|
| NVFP4 expansion | 0.474 |
| Associated FP16 GEMMs | 2.228 |
| Union of those operations | 2.375 |
| All expert expansion and GEMMs including MXFP8 | 2.859 |
| Any kernel | 7.977 |

The [instrumented interval](inkling2-small-prefill.md#trace-of-the-loaded-worker)
averaged 11.579 s. Even deleting the complete 2.375 s union leaves
9.204 s at fixed remaining cost. This optimistic subtraction includes
overlap with unrelated work. It bounds the direct opportunity on
that schedule. Changes to scratch, dependency chains and overlap
can change the schedule. Never subtract these times from a different
unprofiled run or apply them to decode.

### Preparing the local reporting revision · 16 December

Raw root on rtx-85b4 is `/data/scratch/ifn-maya.1LqhQOpv/report-ef17`.
Archived upstream ef17e5a72d8a4435b59d478e23581a5132f50cf5 outside
Inkleberry. This revision uses STRATA CMake options. See build.sh
for CUDA 13.5, architecture 120, native CPU experts off, tests on,
disconnected dependency resolution. The unmodified maya-ik2 hash is
`29d60ee9d270cc30b9194d815e7dba4a84ab3632d2360af532b9e833e9ee6161`.
The first guard invocation used the wrong working directory and
launched no test. The corrected guarded ik2_kernels_test passed
on GPU 0 (kernel2.log).

The [dual setup](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L2614-L2624)
enables peer mappings automatically. Avoid this on the affected host.
The separate build-nomap.sh and nomap.patch disable only that branch.
The unmapped executable hash is
`d14d1c1df297e4e484e1054c956a5e57df9a99f5249aeb70087aa3b0e0fec8b7`.
The pinned [UD-Q4_K_XL shards](https://huggingface.co/unsloth/Inkling-2-Small-GGUF/tree/42593c63926d23380ea03d643ab2cde742427608/UD-Q4_K_XL)
total 329.83 GiB. get.sh verifies each partial file against the
revision's LFS SHA-256 before renaming. These are build and trace
results only. Full-model comparison awaits verified weights.

### Matched token replay for the reporting build

The [ef17e5a server statistics](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L3497-L3505)
read only dev_cache(0) for prefill copies and bytes. The one-shot CLI
instead sums both devices. Do not double the server number, since
expert placement and cache misses need not be symmetric.

The isolated `src-counters` variant adds cumulative bytes, hits and
misses at start, prefill completion and decode completion for each
GPU. See `counts.py`, `counters.patch` and `build-counters.sh` under
the Maya raw root above. SHA-256 of build-counters/maya-ik2 is
`bcfbade1a59849953e4125f68bb0c9e17e1a6d9c9446fd7fe4517ab2ef3b80fd`.
Use it for traffic only. Time the no-mapping build separately.
Snapshots count expert cache traffic, excluding dense and peer copies.

Run the reference build with `IK2_EP=1`, two GPUs, FP16 KV,
`--ctx 32768 --serve-ik2` and stdin generated below. Apply the
usual two-device reservation and memory guards first. Keep each
panel in its own process. With RAW pointing to the Inkleberry
campaign directory and the working directory at the checkout root:

```bash
panel="$RAW/dense512real2/extended/long21800/generation.json"
solo="$RAW/dense512solo/control/long8192/generation.json"
python3 -B tools/benchmark_small_maya.py "$panel" --rounds 3 >rotation.in
python3 -B tools/benchmark_small_maya.py "$solo" >decode.in
# After execution, use the same report and rounds as the input.
python3 -B tools/benchmark_small_maya.py "$panel" --rounds 3 --log rotation.log \
  --matched build-nomap/maya-ik2 rotation.in
python3 -B tools/benchmark_small_maya.py "$panel" --rounds 3 --log traffic.log --counter-devices 2 \
  --matched build-counters/maya-ik2 rotation.in
```

Capture stdout and stderr together (`>rotation.log 2>&1`) and preserve
the exact stdin file. Check the build hash before launching. The
`--matched` check verifies the supplied executable and input after the
run and requires context 32768, expert parallelism, FP16 KV across
48 layers, two nonempty device caches and portable mmap registration
without prewarming. A merged log is essential. Maya prints the
[pinned banner even after reporting partial registration failure](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L3005-L3018)
on stderr. The peer access banner describes hardware capability even
with the enable branch disabled. Verify the patch and binary identity
for mapping policy. Keep the command, log, executable and stdin together
since the protocol does not echo the input IDs. Both archived binaries
and both generated input files passed the identity check on core-1.
This verifies artifacts only.

Input generation passed on the actual panels. The rotation has 21
requests followed by QUIT (SHA-256 prefix 80837c1744b8). Report the
first request, the next six new prompts and the two later rotations
separately. Decode has one 8K C input and 512 outputs (9af86e0736cd).
Use fresh launches for repeated solo measurements. All runs request
greedy decoding without stop IDs. Reject any nonzero cached length,
incomplete request or missing counter. Decode counts only transitions
after the first prediction. These are engine-reported phase intervals,
not client TTFT. The server snapshots prompt state before its prefill
timer ends. For one output the decode rate is undefined. Validate
prompt counts and identical IDs, then report predictions separately
for the different quantizations. Full weight execution is pending.

### What UD-Q4_K_XL changes in the first expert layers

GGUF variant names do not establish expert precision. In the first
four verified splits of the pinned Maya checkpoint, split 1 holds
metadata. Splits 2–4 contain both banks of layers 0–19 and the down
bank of layer 20. All 41 tensors use [Maya type 40, NVFP4](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_kernels.cuh#L246).
For these complete layers a single expert has exactly 17,915,904
packed bytes in either engine (three 4608 × 2304 products, 36 bytes
per 64 values). Outer scaling metadata is separate. There is no
per-expert payload discount from that GGUF variant in these layers.

Use the existing target identity receipt and only finalized files
verified by get.sh. The sample reads split headers and small slices,
without staging a second checkpoint. From the Inkleberry root:

```bash
python3 -B test/inkling2_small_gguf.py "$MODEL" "$VERIFIED" \
  /data/scratch/ifn-maya.1LqhQOpv/report-ef17/weights --through 4
```

The initial raw check in ggscale1 found 120 different blocks out
of 492 at matching physical offsets. [The fused GGUF layout](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L2789-L2811)
stores all gates before all up rows, while Small consumes alternating
gate and up rows. After mapping logical rows and undoing the
[16-channel nibble packing](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_kernels.cu#L1449-L1455),
ggscale2/comparison.json found:

* 492/492 sampled blocks matched all 64 codes and four scale bytes,
  including the distinction between positive and negative zero.
  Each tensor sampled experts 0, 192 and 383, with blocks at the
  beginning, both sides of the midpoint and the end.
* 15,744/15,744 outer scales matched the FP32 representation of
  amax divided by the original denominator.

These findings constrain the traffic model for the sampled layers.
They do not establish checkpoint-wide equality, equivalent routing
or equal execution speed. In particular the original MXFP8 layers,
dense tensors and KV precision need separate treatment. The default
probe expects all nine splits and reports the tensor inventory by
type. It compares codes only for matching NVFP4 layers.

### Where the expert formats diverge

Repeat the pinned probe above with `--through 7`. In
`ggscale7/comparison.json`, finalized splits through 7 contain both
expert banks for layers 0–40. The probe groups complete layers by
their two GGUF types and original slot size. It uses the reporting
build's [packed block geometry](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_kernels.cu#L3627-L3634)
and [slot layout](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L2792-L2812).
Sizes exclude external scales and allocator overhead.

| Layers seen | GGUF gate/up · down | Original | Maya bytes/expert | Inkleberry bytes/expert |
|---|---|---|---:|---:|
| 0–39 | NVFP4 · NVFP4 | NVFP4 | 17,915,904 | 17,915,904 |
| 40 | Q5_K · Q6_K | MXFP8 | 23,307,264 | 32,845,824 |

All 960 sampled NVFP4 blocks matched including scales, as did
30,720 outer scales. Layer 40 alone has a 29.0% smaller GGUF
payload. A full scan of all 384 experts of this layer saves
3.41 GiB of transfer if every expert misses exactly once. Actual
traffic depends on routing, misses and speculative fills. The
different formats also need different expansion kernels. No
result for layers 41–47 follows from these seven splits.

### All nine shards and matched three-round prefill

All nine UD-Q4_K_XL shards passed the pinned LFS digests. The last
transfer resumed at byte 39,291,454,983 after a connection reset and
passed whole-file verification before admission. The complete
`ggscale9/comparison.json` scan with `--through 9` extends the Q5_K /
Q6_K result across all eight final layers. The first 40 layers use
256.29 GiB of packed expert slots on each side. The last eight take
66.68 GiB in Maya and 93.97 GiB in Inkleberry. That is a 27.29 GiB
difference for one complete scan of all expert slots. Sampling again
found zero differences in 960 NVFP4 blocks and 30,720 outer scales.
It establishes neither whole-model equivalence nor actual H2D bytes.

The first guarded Maya attempt in trial1 stopped before READY when
a synchronous nvidia-smi query exceeded 12 seconds during registration.
The CPU metadata probe had a different lock path. Discard that attempt.
The trial2 runner shares Inkleberry's reservation and samples memory
independently of nvidia-smi with one outstanding telemetry query. No
peer mappings on either side. Maya prints peer capability as enabled
even in this build. The pinned binary digest and nomap.patch identify
the disabled call site.

The matched Inkleberry driver at ef2f254 uses one process per profile.
Keep the win22build settings (22,016 expert rows, no peer mapping,
61,432 MiB pin budget) and the corresponding profile library. Run
from a clean output directory under the same reservation.

```bash
TC_TURNOVER=rounds REPEAT=7 LENGTH=21800 TC_OUTPUTS=1 SUITE=dev \
    bash tools/benchmark_small_campaign.sh extended
python3 -B tools/benchmark_small_maya.py "$OUT/long21800/generation.json" \
    --rounds 3 | cmp - "$MAYA_ROOT/rotation.in"
```

Each request resets sequence state. The first round contains one
cold expert cache and six distinct fresh prompts. Rounds two and
three measure revisits with intervening prompts and no prefix reuse.
Each reported rate pools prompt tokens divided by summed prefill
seconds. Maya uses its own @END prompt interval, ending before
the host greedy pick. Inkleberry times through the first prediction
including the logit digest. Both exclude process startup, subsequent
decode and HTTP. These are single-request rates.

Maya ef17e5a (unmapped build) reached READY with all 323.0 GiB
registered and no pageable warning. It reported 55.2 s load time
including 48.4 s of reads and 5.6 s of registration. Its two expert
caches held 4,247 and 4,943 slots (74.4 and 86.6 GiB). Sampled peak
GPU usage was 95,308 and 95,244 MiB. Capture under
`trial2/rotation/{args.json,run.log,samples.jsonl,results.json}`.
The raw runner passed an unsupported explicit zero counter argument
to the postprocessor after successful inference. Reprocess the
unchanged log with the timing command below. Only the instrumented
build uses `--counter-devices 2`.

```bash
python3 -B tools/benchmark_small_maya.py "$OUT/long21800/generation.json" \
    --rounds 3 --log "$MAYA_ROOT/trial2/rotation/run.log" \
    --matched "$MAYA_ROOT/build-nomap/maya-ik2" "$MAYA_ROOT/rotation.in"
```

All 21 timing requests reported 21,800 prompt tokens, zero prefix
hits and one generated token. The 2,821 tok/s fresh result reproduces
the approximate published range on the local panel with different
inputs. All 21 top-1 IDs agreed with native NVFP4x4. There are seven
distinct inputs. This test has no cross-engine logit or continuation
comparison.

Inkleberry's native replay used 9e6ff30 (CUDA library 3aa9f80b9f0a)
in `matchnat1/rotation/long21800`. It followed Maya's teardown.
The first prefill charged 260.18 GiB of process storage reads and
the next six charged 48.33 GiB in total. Maya loads ahead of its
timer. Comparing cold prompt timers alone would misattribute this
difference. Native used 90,850 and 89,310 MiB of sampled GPU memory.
Its two revisit rounds had zero process storage reads. Mean expert
upload was 184.45 GiB per prompt, including 37.04 GiB MXFP8.
Of that total, 58.76 GiB came from pinned backing and 18.90 GiB
were unused predictions. Those two subsets can overlap.

| 21,800 positions | First prompt s | Six fresh tok/s | 14 revisits tok/s | Revisit seconds median [min, max] |
|---|---:|---:|---:|---:|
| Maya UD-Q4_K_XL | 9.543 | 2,821 | 2,801 | 7.802 [7.466, 8.012] |
| Inkleberry NVFP4x4 | 87.094 | 1,731 | 2,095 | 10.268 [9.969, 11.010] |
| Inkleberry direct FP16 experts | 30.398 | 2,204 | 2,194 | 9.783 [9.376, 10.825] |

The FP16 control ran last in `matchifn1/rotation/long21800` with
CUDA 43d8bbaeb303. Its storage reads were 0.104 GiB on the first
request, 0.998 GiB across the next six and zero on revisits. Its
peak samples reached 89,124 / 89,314 MiB. All 21 top-1 IDs agreed
with Maya. Both Inkleberry builds reproduced their own seven-prompt
logit digests and per-GPU selection counts in all three rounds.

Use the 14 revisits for the least storage-sensitive comparison.
Maya delivered 1.28× the direct FP16 rate and 1.34× the native rate.
Native trailed direct FP16 by 4.5% with essentially identical mean
expert traffic (184.45 vs 184.19 GiB). The two profiles packed the
same checkpoint weights. Four-component activation packing and
four products still have to earn their cost. Keep native optional.
One process per arm, fixed order and seven inputs limit inference
about other workloads. These results do not measure decode speed.

### More bytes, less time

The separate trial2/traffic counter replay passed the same input,
binary and pinned-startup checks. Its 21 request hashes and output
IDs matched trial2/rotation and the decode phase charged zero expert
uploads. Sum the two [copy_in byte counters](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L914-L935)
by subtracting start from prompt, then average per request.
For Inkleberry sum expert_upload_bytes in prefill_expert_tiers.
The following includes unused speculative fills. Physical PCIe link
traffic, peer handoffs and other tensor copies are outside the counts.

| Mean expert uploads, GiB/request | First | Six fresh | 14 revisits GPU 0 + GPU 1 | Revisit GiB per wall second |
|---|---:|---:|---:|---:|
| Maya | 439.17 | 280.94 | 151.74 + 132.58 | 36.54 |
| Inkleberry direct FP16 | 283.33 | 180.06 | 92.74 + 91.45 | 18.54 |
| Inkleberry NVFP4x4 | 282.78 | 180.02 | 92.78 + 91.67 | 17.73 |

Maya uploaded more bytes on every corresponding request. Its
counter build measured 54% more expert payload on revisits than
native Inkleberry. The last column uses summed bytes divided by
the uninstrumented prefill times. It describes work per wall second,
not copy-engine bandwidth. Maya's two revisit rounds had different
per-GPU counters for all seven inputs. The instrumented run reported
58.9 s registering memory versus 5.6 s in the timing run. It is
unsuitable for estimating cold startup from the earlier timing.

The tested gap cannot be explained by Maya moving fewer expert bytes.
The next useful comparison is exposed transfer time versus concurrent
compute on both GPUs, with bounded host staging and matched warm
backing. Also separate attention and expert compute before attributing
the gap to registration alone. Do not copy the 323 GiB pin policy
into a shared service. Both GPUs returned to idle, metrics stayed
active and the inference service remained in its prior inactive state.

### Matched native NVFP4x4 rotation after prompt scan changes

Core-1, 16 December 2026. Reuse the [matched panel](#all-nine-shards-and-matched-three-round-prefill)
and the two original peer-unmapped CUDA devices. The first six
changing prompts and the 14 revisits require separate denominators.
For example, the older 2,095 tok/s measurement describes revisits.
Maya's corresponding fresh and revisit rates differ too.

Start from the 22,016-row native adaptive plan, grouped attention
and [same-size slot recycling](inkling2-small-streaming.md#apply-the-growth-margin-only-to-growth-in-a-prompt-scan).
Control driver d2eb72d, SHA-256 ef15b966ad31. The second driver
(f93711b1f81d) counts expert IDs once per layer after starting
the resident waves. Share those ordered keys across previous-window
accounting, RAM availability checks and both upload queues. Keep
the original pick order for tracing, last touches and reduction.
This removes redundant scans of 8,371,200 picks per request.
[Changing the order itself](inkling2-small-streaming.md#ordering-predicted-uploads-on-the-four-component-path)
gave little benefit. No kernel changes between arms.

Scripts and raw data under mxguardRotation22 and mxcountRotation22
in the campaign directory. Each run.sh uses the same nativeLtfull
library e42261697537 and host 2c1ac6dc7d38, a new process and
the win22a environment. Each core command after setup is

```bash
MAYA_TC=native-nvfp4x4-f32-v1 NO_PEER_ACCESS=1 SCAN_KEEP_ROWS=32 \
  SCAN_RECYCLE=1 EXPERT_PINNED_MIB=61432 TC_TURNOVER=rounds \
  LENGTH=21800 REPEAT=7 TC_OUTPUTS=1 SUITE=dev OUT="$PWD/wide" \
  bash tools/benchmark_small_campaign.sh extended
python3 -B tools/benchmark_small_campaign.py summarize wide/long21800/generation.json
```

Use the rotation field from 24d8baf or later. Each phase pools
tokens over total seconds. TTFT includes the first prediction
and excludes model initialization. All prompts reset sequence state.

| Native profile | First s | Fresh tok/s | Fresh TTFT median / max s | Revisit tok/s | Revisit TTFT median / max s |
|---|---:|---:|---:|---:|---:|
| Control | 30.111 | 2,289 | 9.511 / 9.978 | 2,290 | 9.545 / 9.840 |
| Shared counts | 29.718 | 2,344 | 9.291 / 9.735 | 2,335 | 9.329 / 9.656 |

Every prompt improved in this pair of processes. The relative gains
were 2.37% fresh and 1.96% on revisits. Both arms sampled 90,850 /
89,310 MiB GPU peaks and about 363.3 GiB peak host RSS. No process
storage reads or boundary swap. Mean expert uploads stayed at
179.03 GiB fresh and 183.63 vs 183.55 GiB on revisits. Each arm
matched matchnat1/rotation on tokenized inputs, 21 first predictions,
logit digests and per-GPU assignment counts. Seven distinct prompts
and one process per arm limit confidence beyond this panel.

Against the archived Maya run (2,821 fresh and 2,801 revisits), the
new rates are 16.9% and 16.6% lower respectively. Different weights,
KV precision, memory registration and timer endpoints still apply.
This comparison covers single-request prefill only.

#### Independent 8K histories

mxcountPair8/run.sh uses the nativeLtpair CUDA and host libraries
(e6cab98dece7 and 3fbad19eb6ed) with the shared-count driver.
Use native07/env.sh and the verified cktim1 corpus as in nativeLtpair.
Keep scan recycling off for this continuation test.

```bash
MAYA_TC=native-nvfp4x4-f32-v1 NO_PEER_ACCESS=1 TC_OUTPUTS=128 \
  DECODE_LOCAL_LRU=1 LENGTH=8192 REPEAT=3 SUITE=dev TC_TURNOVER=corpus \
  TC_PAIR=protected OUT="$PWD/protected" bash tools/benchmark_small_campaign.sh extended
python3 -B test/inkling2_small_tc_pair.py ../nativeLtpair/serial/pair8192/generation.json \
  protected/pair8192/interleaved.json
```

All three pairs including the 8,191-token tail matched independent
tokens (768 total), logit digests and dispatch counts. Over four warm
requests the protected pair delivered 1,045 prefill tok/s and 16.09
aggregate decode tok/s (508 transitions), versus 1,033 and 16.10
in the archived protected run. No process storage reads in the
warm sample. Peak GPU samples reached 90,870 / 89,312 MiB. Token
intervals were 119.9 / 183.5 / 248.8 ms at p50 / p95 / p99.
Admission still produced an 8.07 s maximum. Treat this as a
regression check only. No decode timing improvement established.
