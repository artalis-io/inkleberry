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
Compare expert down projection and wider reuse separately. Repeat the wide
prefill test on unequal paired requests before changing any defaults.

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
