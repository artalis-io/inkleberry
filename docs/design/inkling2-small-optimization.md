# Inkling 2 Small CUDA optimization roadmap

The goal is fast prompt processing and generation for one interactive user
and for concurrent users. Keep the existing Mini fast path intact. Small
currently runs through a qualification driver. Its results describe native
model execution, without HTTP, scheduling or tokenization.

## Where the time goes

[Matched Nsight traces](inkling2-small.md#mini-and-small-on-identical-prompt-ids-core-1-2026-12-14)
on core-1 used identical prompt IDs, greedy decoding and no prefix reuse.
The figures below are warm medians in tokens per second. Each model
generated its own continuation.

| Input / output | Small prefill | Small decode | Mini prefill | Mini decode |
|---|---:|---:|---:|---:|
| 16 / 16, selected experts resident | 47 | 30 | 1,078 | 253 |
| 96 / 128, repeated prompt | 33 | 17 | 2,798 | 237 |

At 16 / 16, Small made 914 asynchronous copies and 241 explicit stream
waits per decode step. Only 293 of 554 traced milliseconds had a GPU
kernel running. Even ideal removal of all other time at identical kernel
cost would yield about 51 tok/s (15 steps / 0.293 s). Reaching higher
rates also requires faster kernels or more useful work per target pass.

At 96 / 128, a replay still uploaded 99.7 GiB of expert data. With
sequential stages and the measured ~53.6 GiB/s pinned transfer rate,
66.69 GiB for 127 decode steps alone implies an optimistic copy-only
ceiling of 102 tok/s. Actual decode reached 16% of that ceiling.
Recompute the limit when placement or overlap changes. Adding the two
PCIe links assumes concurrent transfers, which this trace did not show.

The [long prompt replay](inkling2-small.md#small-expert-staging-and-demand-paging-on-core-1)
separates two cases. At 512 tokens with empty application caches, the
stage owner waited 48 s on the reader even with demand paging. At
1,024 tokens with the preceding request retained, it spent 20 s in
copy calls and waited 5.5 s on the reader. [Four parallel readers](inkling2-small.md#bounded-parallel-prompt-reads-on-core-1)
cut cold wait to 6.67 s and improved paired turnover prefill.
They left the second prompt close to the controls. Repeat solo
decode with stable host load and storage state before changing the
default. For the second case, [wide prefill with independent cache
scoring](inkling2-small.md#warm-wide-window-qualification) cut total
warm prefill uploads from 1,718 to 777 GiB and raised the median from
29.31 to 38.96 tok/s. Decode uploads rose 3.7%. Next check independent
paired requests, unequal lengths, first-token latency per lane and p95
decode intervals before recommending larger sweeps outside solo runs.

## Resident efficiency gate

Steps 1–4 have experimental implementations. Step 2 remains open.
[Real resident routes](inkling2-small.md#resident-expert-efficiency-relative-to-mini)
put Small at 74% of Mini’s matrix work per second in decode and 41%
in prefill. The [controlled resident benchmark](inkling2-small.md#matched-resident-experts)
confirmed a gap even at identical shapes. With native shapes, Small
reaches 62–67% on one row and 24–30% on eight fully shared rows.
Gate/up accounts for about two thirds of Small’s expert time.

The [gate/up MMA prototype](inkling2-small.md#small-tensor-core-gateup-experiment)
raises one-row efficiency to 76–83% and fully shared eight-row
efficiency to 30–41%. Warm 16/16 decode improves 3% end to end.
Keep the candidate opt-in. The first six greedy predictions and
routes match but the logits differ. [BF16 profiling and input reuse](inkling2-small.md#bf16-attention-input-reuse-and-prompt-routing)
removed 80 host uploads per decode step. The largest projections
already process about 1.53 TB/s of logical weights. [Reusing normalized depth rows](inkling2-small.md#reuse-normalized-depth-rows-between-cuda-launches)
reduced host work between CUDA launches and raised warm solo
prefill and decode to 70.82 and 36.06 tok/s, respectively. Paired
aggregate rates reached 92.78 and 57.60 tok/s. [Chaining attention convolution](inkling2-small.md#attention-convolution-after-depth-reuse-core-1-2026-12-14)
raised those warm rates to 73.64/36.74 solo and 97.09/58.61 paired.
The first paired prefill still took 38–47 seconds to process 32 input
tokens with 89.5 GiB of expert uploads. Profile cold reads, staging
and transfers separately before changing defaults.

[Parallel row preparation and host LTO](inkling2-small.md#parallel-row-preparation-around-cuda-launches)
raised warm solo rates to 100.65/38.16 and paired aggregate rates to
127.36/59.74. Keep these build flags opt-in. The paired p95 interval
rose from 44.10 to 45.26 ms and MTP still trails greedy decode.

[Scalar expert convolution](inkling2-small.md#chain-scalar-expert-reduction-and-convolution)
brought short solo decode to 38.92 tok/s with exact logit agreement.
Paired throughput was inconclusive. Keep it experimental.

[Warm prefill profiling](inkling2-small.md#why-warm-prefill-approaches-decode-speed)
shows two distinct limits. With 16 resident tokens, expert projections
took half the elapsed time. With 128 tokens, host copies ran alone for
over half of prefill, even on a repeated prompt with zero host-cache
misses. Track re-uploaded bytes and steady-state tile counts alongside
throughput. [Changing the eviction tie break](inkling2-small.md#reducing-cyclic-eviction-at-fixed-capacity)
reduced uploads from 72.97 to 12.60 GiB and raised warm prefill from
35.22 to 76.56 tok/s on the repeated 128-token prompt. Test changing
prompts before enabling it by default. [Both expert projections with MMA](inkling2-small.md#small-expert-mma-in-both-directions)
matched the six reference predictions with higher logit error. At 128
tokens, widening reuse from four to eight slowed prefill by about 2%
even though 56% of selections filled eight-row tiles. Keep four as the
control. Repeat the direct FP32 comparison on an idle host.

[Mini’s wide path](inkling2-small.md#what-mini-actually-runs-during-prefill)
groups queries and uses a separate expert GEMM. Applying the query
dimension to Small raised 128-token FP32 prefill from 75.39 to 82.13
tok/s with matching logit hashes and steady decode. [Packing MMA operands once](inkling2-small.md#pack-expert-operands-once-per-range)
raised dual-MMA prefill from 92.83 to 100.10 tok/s with matching
dual-MMA logit hashes. Keep FP32 as the default. On the recorded
routing mix, packed masked tiles took 135–136 ms against about
199 ms with packing and binary tails. [Real-weight replay](inkling2-small.md#masked-expert-tails-on-real-weights)
showed only 0.5% improvement from widening binary tiles. Masking the
tail raised prefill from 103.32 to 107.14 tok/s with matching MMA
hashes and steady decode. Keep this in the opt-in eight-row profile.
Defer sixteen rows until measurements justify the additional kernel.

[Targeted pinned RAM](inkling2-small.md#pin-the-sources-of-warm-expert-reloads)
covered 93% of warm refill bytes at the same memory limits, raising
128-token prefill from 103–105 to 142 tok/s. Decode stayed near
36 tok/s. Check whether coverage holds as prompts change. Even
eliminating the remaining 245 ms of copy calls from the 904 ms
median would only reach about 194 tok/s if all else stayed fixed.
[Wider dense projections](inkling2-small.md#wider-dense-attention-projections)
reused FP32 activations across four output channels. At 32 attention
positions per callback this improved the 128-token replay from
143–144 to 167 tok/s while maintaining decode near 36 tok/s. Reject
128-position callbacks because decode slowed in repeated comparisons.
The 32-position result is opt-in. The wider attention path also
matched the historical FP32 greedy and MTP digests on a short prompt.

[Grouped state updates](inkling2-small.md#group-temporal-convolution-and-kv-preparation)
cut 30,720 KV preparation and convolution launches to 816. Warm
solo prefill rose from 167 to 179 tok/s. Solo decode fell about
0.7%. Paired FP32 prefill rose from 140 to 147 tok/s. Keep the
flag experimental. Check whether specializing scalar launches
recovers the small decode loss.

In the 128-token trace, 153 ms of GPU gaps fell between activation
downloads and uploads for consecutive attention and MLP calls.
[Direct host timers](inkling2-small.md#host-preparation-and-output-placement-on-core-1)
accounted for about 125 ms of row preparation and residual work.
A further 237 ms was spent on exposed copies. With enough VRAM for
the active experts, the previous code prompt reached 317 tok/s.

The [uncached prompt audit](inkling2-small-prefill.md) supersedes
short-prompt tuning as the basis for priorities. At 512 tokens the
expert working set already exceeds both cards combined. At 8,192
tokens, the warm run moved 830 GiB of experts despite zero storage
reads. At 8K, attention alone took 158 of 216 traced seconds.
[Keeping queries parallel](inkling2-small-prefill.md#follow-up--retain-query-parallelism-past-position-1024)
reduced 8K attention to 23 seconds and raised warm prompt throughput
to 103 tok/s. [Processing successive windows in one layer](inkling2-small-prefill.md#layer-major-prefill-across-expert-windows)
reduced warm uploads from 830 to 333 GiB and raised 8K prefill to
144 tok/s. Test preventing repeat loads within a layer visit under
the same memory budget. Keep the 128-token fully resident case as
a control and check whether changing the eviction order harms decode
before adopting a new policy.

## Resident speed targets

Use the chained 16/16 solo medians (73.64 prefill, 36.74 decode)
as the starting point. The requested 10–15× prefill and 2–2.5× decode
translate to roughly 736–1,105 and 73–92 tok/s. Track larger prompts
and concurrent traffic separately. Results from other models motivate
these targets but do not establish achievable rates for Small.

[Grouping the final prompt row](inkling2-small.md#predict-from-the-last-grouped-prompt-row-core-1-2026-12-14)
reached 78.11 tok/s prefill and 36.74 decode on the short code prompt.
The separate resident trace on the first paired prompt gives the
following bandwidth model. Count each dense BF16 matrix once per
launch, including the 200,058-row head. Count one up/down pair per
expert tile, using 17,915,904 bytes for NVFP4 or 32,845,824 for MXFP8
including block scales. Derive tile counts from the two expert grids
per tile group, summing grid Y for each format and dividing by two.
Weighting by rows per tile must recover 384 selections per position.

| Phase | Dense GiB | Expert GiB | Nominal streaming rate |
|---|---:|---:|---:|
| 16-token prefill, separate last row | 28.53 | 66.51 | 281 tok/s |
| 16-token prefill, grouped last row | 19.59 | 61.57 | 329 tok/s |
| Decode, per token | 10.65 | 7.30 | 93 tok/s |

These are logical weights streamed once at 1,792 GB/s with sequential
stages. L2 reuse, rereads, synchronization, non-matrix work and
host transfers change actual rates. At the [measured device copy rate](inkling2-small.md#device-bandwidth-reference)
of 1,470 GB/s, the corresponding single-stage estimates for the new
grouping are 270 prefill and 76 decode tok/s. Reads and copies have
different bandwidth characteristics. At 17.95 GiB per decode step,
weight streaming alone takes about 10.8 ms against a 10.9 ms budget
at 92 tok/s. The two GPUs currently serve consecutive layers of a
single request. Adding their bandwidth would assume simultaneous work.

Prioritize removing host round trips around depth mixing, residuals
and routing. Measure progress against the roughly 15.3 ms per step
already spent in linear kernels. The upper decode target requires
reducing effective traffic or amortizing it across accepted tokens.
For prefill, benchmark larger row groups with more weight reuse and
separate cold loading from resident computation. A 16-token prompt
has little reuse across distinct experts. Compare actual longer
prompts before projecting any short-prompt result to them.

## Work in order

| Step | Experiment | Evidence to advance |
|---|---|---|
| 1. Keep intermediate results on the GPU | Chain attention and convolution on one stream. Retain immutable scales, bias and taps. Then keep the residual, normalization and expert input on device up to the routing decision. | Fewer copies and waits per step in Nsight. Exact logits on scalar, temporal, paired and speculative paths, including history rollback. |
| 2. Speed up dense and expert projections | Measure BF16 linear and FP32 expert time separately. Reuse Mini's tensor-core primitives where shapes and encodings permit. Start with one teacher-forced layer per format. | Compare intermediate results, route IDs, top-logit margins and logits against the pinned reference. Isolate the first divergence. Require an explicit numerical profile and task qualification for changed arithmetic. |
| 3. Scale prefill | Group prompt rows by expert across attention tiles. Sweep real prompt lengths and bounded workspace sizes. Exercise independent sequences with different lengths and cancellations. | Less uploaded data per prompt token and higher prefill throughput without harming queued decode latency. Validate 512, 2,048 and 4,096 positions within the driver limit, including tails and windows. |
| 4. Handle cold experts | Compare mandatory admission with executing infrequent experts from pinned RAM alongside resident work. Fit placement on separate traces and evaluate unseen prompts. Retain SSD fallback under tighter RAM budgets. | Show VRAM, RAM and SSD bytes, peak reservations, stalls and p95 token intervals. Include both turnover and repeated prompts. Reject wins caused by warming the file cache. |
| 5. Capture stable execution | After eliminating host dependencies, capture fixed device phases with stable storage. Keep cache publication, retirement and cancellation outside capture. | Confirm fewer host launches, safe slot reuse, clean failure recovery and speedups at B=1 and B=2. |
| 6. Requalify MTP | Time proposal, verification and commit separately. Sweep draft lengths on chat, code and tool calls. Keep per-lane accepted lengths, rejected tails and KV state independent. | Match the independent greedy control for the same profile. Measure committed tokens per target step and per second. Retain greedy where MTP loses. |
| 7. Release gate | Integrate qualified execution through the provider with explicit memory budgets. Re-run Mini singleton, batching and speculative controls before promoting shared changes. | Exact retrieval at half and full supported context, a concurrent full-context soak, cancellation and reset, installed-consumer checks and release hardware evidence. |

## Experiment contract

Follow the [inference optimisation skill](https://github.com/sybil-solutions/inference-optimisation-skill/tree/fda968e7fc1996aa23c67139c755fe541c9d4be0).
Keep the [experiment log](inkling2-small.md) and raw run configurations,
hashes, samples and failures together by evidence ID.

- Pin the checkpoint, source, binaries, CUDA stack, clocks, input IDs and
  output budget. Serialize GPU runs on idle hardware. Monitor available
  RAM, locked pages, swap, VRAM and other processes. Discard contaminated
  comparisons. Keep per-device and host budgets configurable.
- Estimate the limit for the actual workload before each change. Include
  dense, active expert, head and KV traffic, measured link bandwidth,
  and measured matrix throughput for the relevant precision and shapes.
  Check the estimate against the timeline before selecting the next step.
- Change one variable between controls. Collect at least six warm samples
  per arm, separate cold starts and repeat surprising wins. Report median,
  range and paired uncertainty. Count decode after first token. For a
  cohort divide useful tokens by elapsed wall time and report per-user
  latency and p95 intervals alongside aggregate throughput.
- Require improvement against both controls on the chosen metric, with
  no material regression (about 3%) elsewhere. Keep noisy wins experimental.
  Reject incorrect, incomplete or degenerate output even if timing improves.
- Share checked math and memory primitives across models. Model geometry,
  visit order and execution policy stay in model assembly. CUDA storage
  stays out of CPU code and transport concerns stay out of both backends.
