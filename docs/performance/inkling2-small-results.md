# Small measurement ledger on core-1

[Assessment](inkling2-small-competitive-assessment.md) · [Experiment contract](../design/inkling2-small-optimization.md#experiment-contract)

## Decode qualification · 18 December 2026

On core-1, two RTX PRO 6000 Blackwell cards hold a cache of Small's
experts. The original weights remain available in host memory. These
native development runs time committed tokens after the first token,
excluding prefill. Each row links to its controls, launch recipe and
limitations. Different prompts and output lengths make these separate
experiments. They cannot establish a batch scaling curve.

| Execution | Independent histories | Inputs / outputs per request | Decode tok/s, aggregate | Initial goal |
|---|---:|---|---:|---:|
| [Vector mixture, ordinary templates](small-decode/frame-mix.md) | 1 | 8,192 / 512 | 40.25 | 40 |
| [Vector mixture, automatic templates](small-decode/frame-mix.md) | 1 | 8,192 / 512 | 60.75 | 50 |
| [Vector mixture, ordinary repository](small-decode/frame-mix.md#repository-workloads) | 1 | 8,192 / 512 | 29.54 | 40 |
| [Vector mixture, automatic repository](small-decode/frame-mix.md#repository-workloads) | 1 | 8,192 / 512 | 32.40 | 50 |
| [Scalar, repository](small-decode/PLAN.md#18-december--scalar-frame-preparation-crossover) | 1 | 8,192 / 512 | 29.05 | 40 |
| [Scalar, long prompts](small-decode/PLAN.md#18-december--scalar-frame-preparation-crossover) | 1 | 21,800 / 512 | 35.96 | 40 |
| [Scalar, short rotation](small-decode/PLAN.md#18-december--two-position-dispatch-at-the-local-window) | 1 | 2,050 / 128 | 35.49 | 40 |
| [Four-ID suffix lookup, window dispatch](small-decode/PLAN.md#18-december--two-position-dispatch-at-the-local-window) | 1 | 2,050 / 128 | 42.02 | 50 |
| [Four-ID suffix lookup](small-decode/PLAN.md#18-december--parallel-query-clipping-for-temporal-checks) | 1 | 21,800 / 512 | 43.29 | 50 |
| [Consensus suffix lookup, long](small-decode/PLAN.md#18-december--only-draft-an-unambiguous-continuation) | 1 | 21,800 / 512 | 45.23 | 50 |
| [Consensus suffix lookup, repository](small-decode/PLAN.md#18-december--only-draft-an-unambiguous-continuation) | 1 | 8,192 / 512 | 31.23 | 50 |
| [Consensus with parallel preparation, long](small-decode/PLAN.md#18-december--parallel-preparation-for-consecutive-verification-rows) | 1 | 21,800 / 512 | 45.89 | 50 |
| [Consensus with parallel preparation, repository](small-decode/PLAN.md#18-december--parallel-preparation-for-consecutive-verification-rows) | 1 | 8,192 / 512 | 31.68 | 50 |
| [Four-position consensus, long](small-decode/PLAN.md#18-december--four-positions-against-repeated-pair-controls) | 1 | 21,800 / 512 | 51.90 | 50 |
| [Automatic width, long](small-decode/PLAN.md#18-december--choose-verification-width-from-committed-predictions) | 1 | 21,800 / 512 | 51.64 | 50 |
| [Automatic width, repository](small-decode/PLAN.md#18-december--choose-verification-width-from-committed-predictions) | 1 | 8,192 / 512 | 31.64 | 50 |
| [Automatic width, new template passages](small-decode/PLAN.md#18-december--choose-verification-width-from-committed-predictions) | 1 | 8,192 / 512 | 59.22 | 50 |
| [Overlapped stages](small-decode/PLAN.md#longer-output-check) | 2 | 8,192 / 512 | 34.55 | 65 |
| [Two pairs, unpinned controls](small-decode/PLAN.md#should-the-heavier-owner-get-the-entire-pin-allowance) | 4 | 8,192 / 128 | 35.85–36.32 | 90 |
| [Four pairs, second-stage overlap](small-decode/PLAN.md#separate-score-release-from-second-stage-overlap) | 8 | 8,192 / 128 | 32.71 median | 120 |

Suffix lookup checks two or four consecutive positions of **one** request.
It benefits from repeated text. Consensus selects earlier continuations
only when all longest matches in the window agree. Its higher aggregate
rate comes with longer p99 emission gaps on the long rotation. These
are qualification options. The other multi-row entries advance
separate histories. Eight active requests reached a median gap of
237 ms between tokens in the second-stage overlap experiment. The
[offline two-wave schedule](inkling2-small-batching.md#offline-scheduling--18-december)
achieved higher throughput but made half the requests wait about
15 seconds for token two.

[Measured transfer stalls](small-decode/PLAN.md#what-sets-the-sustained-decode-tail)
and [per-device bandwidth requirements](small-decode/PLAN.md#how-much-pcie-traffic-can-phase-specific-memory-reuse-remove)
explain why more requests can hurt aggregate throughput. The Small
driver still needs held-out qualification and serving lifecycle tests
before deployment.

### When should the verifier widen?

[Automatic width](small-decode/PLAN.md#18-december--choose-verification-width-from-committed-predictions)
waits for 15 correct predictions in the last 16 attempts on the same
request. The new template passages reached **59.22 tok/s**, compared
with 39.05 scalar and 50.21 pair. They still reward repetition. On
repository code, automatic width matched pair throughput and raised
the p99 gap between bursts from 91 to 108 ms. All 21 automatic
generations across the three panels matched the scalar tokens and
logit hashes. Keep pairs for latency-sensitive code and test automatic
width for repetitive workloads. Neither policy changes the shipping
engine.

### Does verifying four positions beat two?

[Native four-position experiment](small-decode/PLAN.md#18-december--native-four-position-suffix-verification)
on 21,800-token inputs. The measured four-row policy replaced
1,233 pair calls with 653 larger checks. All 21 generations across
three builds matched the scalar control, including logit hashes.
The initial runs reached 38.78 tok/s under changing host load.
[Repeating with identical binaries and a return control](small-decode/PLAN.md#18-december--four-positions-against-repeated-pair-controls)
gave **45.80 → 51.90 → 45.98 tok/s**. All 21 generations again
matched. More useful tokens per call improved throughput, though
p99 time between bursts rose from 59 to 91 ms. This clears 50 tok/s
for repetitive long outputs with opt-in suffix drafting. Ordinary
decode and prefill still trail Maya's published figures under
different conditions.

[Repository code](small-decode/PLAN.md#18-december--repository-code-challenges-wider-drafting)
gave only 265 full advances in 591 four-position checks. Expert
uploads grew 15.7%. All 21 generations matched, but host contention
changed across the 31.66 → 22.65 → 29.53 tok/s rotation. The quiet repeat in dec18FixedCodeQuiet recovered to 31.29 tok/s
with a 135 ms p99 burst gap. Pairs still gave the shortest gaps.

### Was Maya's 42 tok/s speculative?

The [original table](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/docs/INKLING2.md#L172-L199)
reports 42 tok/s on two GPUs with expert parallelism. At that
revision the [expert-parallel path required two GPUs](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L2612)
and [the drafter required one](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L3024-L3029).
Use ordinary single-request decode as the comparator for that result.
The [later automatic policy](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/docs/INKLING2.md#L781-L783)
can choose MTP, prompt lookup or plain decode. For a new comparison,
record the mode actually selected on each host. Maya's published
UD-Q4_K_XL weights and FP16 KV differ from this checkpoint and FP32
history. The 42 figure comes from upstream. Its exact decode prompt,
output count and initial cache state are unknown.

### How much would a faster base decoder buy us?

The [scalar](small-decode/PLAN.md#18-december--scalar-frame-preparation-crossover)
and [consensus](small-decode/PLAN.md#18-december--only-draft-an-unambiguous-continuation)
runs produced identical tokens on each of six warm requests per
panel. Drafting improved all twelve. Each rate pools 3,066 useful
transitions, with prefill excluded.

| Panel | Ordinary → lookup tok/s | Gain | Accepted / proposed | Mean check | Check budget for 42 tok/s |
|---|---:|---:|---:|---:|---:|
| Long | 35.96 → 45.23 | 25.8% | 1,288 / 1,361 | 41.35 ms | 45.19 ms |
| Repository | 29.05 → 31.23 | 7.5% | 813 / 1,067 | 54.31 ms | 30.73 ms |

For a target rate R, subtract total fallback seconds from 3,066 / R
and divide by the number of proposals. A rejection still consumes
a check. Measured fallback time was 11.499 s on long prompts and
40.209 s on repository inputs. See dec18TemporalLong/parity.py
under the raw campaign root for the per-request comparison.

If ordinary decode reached 42 tok/s and verification and fallback
accelerated proportionally, these ratios would imply 52.83 and
45.16 tok/s respectively. These are sensitivity calculations.
Speeding up only the scalar path can shrink the benefit of drafting.
An engine comparison still needs matched inputs and separate
ordinary and drafted results on both engines.

## Four-component NVFP4 at a glance

These are Small qualification runs on two RTX PRO 6000 Blackwell
GPUs. The experimental `native-nvfp4x4-f32-v1` path uses four
activation components for routed expert projections during prefill.
The checkpoint stays unchanged. Decode uses the existing target.
The FP32 reference, Mini library and public provider API stay separate.

| Workload | Result | What was timed |
|---|---|---|
| [Single prompt](inkling2-small-competitive-assessment.md#matched-native-nvfp4x4-rotation-after-prompt-scan-changes) | 2,344 prefill tok/s | Six fresh 21,800-token inputs after warm-up, no prefix reuse. First process request separately took 29.7 s. |
| [Independent pairs](inkling2-small-batching.md#reverse-order-and-the-first-decode-pause) | 1,231 prefill and 23.49 aggregate decode tok/s | Six warm 8K pairs, across both requests. Experimental stage-local frequency retention. LRU delivered 20.35 decode tok/s and remains the default. |
| [Single-request MTP1](#four-component-native-prefill-into-mtp1-16-december-2026) | 14.68–20.43 decode tok/s | Warm medians on four 128-token inputs with 128 outputs. Grouped verification advances one history. Three cases beat greedy. |
| [Longer MTP1](#mtp-past-the-local-attention-window--16-december-2026) | 10.70–11.99 decode tok/s | Two 1,920-token inputs with 128 outputs. Both favored greedy at 14.61–15.24 tok/s. |

Each row uses a different panel or allocation. Compare within each
experiment. The closest external prefill run reached 2,821 tok/s
with Maya on different weights and KV precision. Native Small
trailed by 16.9% on that rotation. No production scheduler or
automatic profile selection follows from these trials.

## Reproduction

Use an isolated checkout of `d1da89672e8137ad8211f2d59dd04294c85afea3`
for the original trials. It adds tooling to engine `ab71c28`. Replays with
NVTX markers use `8e6c7e136a53171df1e853e7fd57788f199b3613`.
Both use the same compiled libraries. Additional control modes and the
trace reader can be run from this branch. Host vLLM was already inactive.
Acquire the operator reservation before any test, verify both UUIDs
and restore the previous service state on exit. The local advisory
lock only serializes cooperating experiments.

Raw root on core-1 is
`/data/scratch/ifn-small-cuda-expert.w5A5zpgX/profile-src/campaign-1797288641400`.
Controller copies of small receipts are outside Git under
`~/artalis.io/data/ifn-small-research.ieWWwZaf`. Maya build and logs
are in `/data/scratch/ifn-maya.1LqhQOpv`. Keep profiler captures off Git.
Within each run directory see `hashes`, `*.cmd`, `*.time`, `gpu.csv`,
`*/generation.json`, `*/device-tiers.json` or `*/pipeline.json`.
Raw reports include all repetitions, token IDs, intervals and logit hashes.
The launch scripts check for idle GPUs, at least 432 GiB available RAM
and a 60 GiB pin allowance. Do not drop host page caches.

```bash
set -euo pipefail
export PATH=/usr/local/cuda-13.5/bin:$PATH
export MODEL=/data/models/safetensors/inkling-2-small-885d78bfca61 VERIFIED=/data/scratch/ifn-small-stream.ZItDaVgo/verified-identity.json HOST=$PWD/layerhost.so CUDA=$PWD/fp-tile-linked.so GPU0=GPU-5a215cb3-57b0-0a6e-d511-e90bb05c0e05 GPU1=GPU-e5f713d1-46ae-9f99-c16d-65de9e9df32a
# Reuse a verified receipt only on the same files. Otherwise run once.
if [[ ! -f $VERIFIED ]]; then
    python3 -B tools/inkling2_small_reference.py verify "$MODEL" "$VERIFIED" --throughput-mib 768
fi
# Use tokenizers==0.22.1 in an isolated environment for preparation.
for suite in dev held; do
    python3 -B tools/benchmark_small_campaign.py prepare "$MODEL" "$suite" "$suite" 8192
done
cc -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fPIC -mavx2 \
  -Iinclude -Isrc -Isrc/core -Isrc/model -c src/cpu/avx2.c -o small-avx2.o
set -eu
cc -DIFN_SMALL_LONG_PROMPT -DIFN_SMALL_WIDE_PROMPT -DIFN_SMALL_WIDE_DENSE -std=c11 -O2 -flto -DIFN_SMALL_PARALLEL_ROWS -fopenmp -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -DIFN_CPU_HAVE_AVX2 \
  -fPIC -ffunction-sections -fdata-sections -fvisibility=hidden -shared \
  -Wl,--gc-sections -Wl,--no-undefined -Iinclude -Isrc -Isrc/core -Isrc/model \
  -DIFN_SMALL_ROW_LIMIT=8 test/inkling2_small_text.c test/inkling2_small_moe.c src/cpu/attention.c \
  src/cpu/decoder_math.c src/cpu/forward.c src/cpu/weights.c \
  src/cpu/weight_decode.c src/cpu/simd.c src/core/foundation.c small-avx2.o -lm -o layerhost.so
/usr/local/cuda-13.5/bin/nvcc -DIFN_SMALL_WIDE_PROMPT -DIFN_SMALL_WIDE_DENSE -DIFN_SMALL_GROUP_STATE -std=c++20 -O3 --Werror all-warnings --fmad=false \
  -gencode arch=compute_120a,code=sm_120a -Xcompiler=-fPIC -shared \
  -Itest -Icuda -Isrc test/inkling2_small_cuda_attention.cu \
  test/inkling2_small_cuda_projections.cu cuda/kernels_gemv.cu -Xlinker=--no-undefined -o fp-tile-linked.so
/usr/local/cuda-13.5/bin/nvcc -DIFN_SMALL_LONG_PROMPT -DIFN_SMALL_WIDE_PROMPT -DIFN_SMALL_WIDE_DENSE -DIFN_SMALL_GROUP_STATE -std=c++20 -O3 --Werror all-warnings --fmad=false \
  -gencode arch=compute_120a,code=sm_120a -Xcompiler=-fPIC -shared \
  -Itest -Icuda -Isrc test/inkling2_small_cuda_attention.cu \
  test/inkling2_small_cuda_projections.cu cuda/kernels_gemv.cu -Xlinker=--no-undefined -o long-fp-linked.so
bench=tools/benchmark_small_campaign.sh
OUT=$PWD/fast1 bash "$bench" 2>&1 | tee fast1.log
CUDA=$PWD/long-fp-linked.so OUT=$PWD/long1 bash "$bench" long 2>&1 | tee long1.log
LENGTH=512 GENERATE=512 OUT=$PWD/solo512 bash "$bench" solo
OUT=$PWD/nsfast bash "$bench" profile
CUDA=$PWD/long-fp-linked.so OUT=$PWD/nslong bash "$bench" profile-long
OUT=$PWD/serial1 bash "$bench" serial
python3 -B test/inkling2_small_pipeline.py fast1/reference2/generation.json serial1/serial/pipeline.json
SUITE=held OUT=$PWD/held1 bash "$bench" rotation
OUT=$PWD/agent1 bash "$bench" agent
python3 -B tools/benchmark_small_campaign.py summarize fast1/{solo/generation,pair/pipeline,four/pipeline}.json
for n in solo pair; do python3 -B tools/analyze_small_campaign.py nsfast/$n.sqlite fast1/$n; done
for n in long2048 long8192; do python3 -B tools/analyze_small_campaign.py nslong/$n.sqlite long1/$n; done
```

Early builds `fast` and `long` omitted the GEMV translation unit and
failed dynamic linking before measurement. Retain the no-undefined check.
The host, short CUDA and long CUDA SHA-256 values are respectively

```
05194e55ccd52ea3d0659ce5ca044247cd0a433333eb3f84c4a4d9236c1f380c
02198782ea496f6da759ee53f504af8ec78c2627ca46df944bb76ecaeb47c342
195ba68c08d8e0a85c7b88e5910ec88b7cb1d21e51f60041cae934fba879e63e
```

## Measurement boundaries

- Fresh process with empty application caches on repetition 1. Linux
  may still hold pages. Device and RAM caches fill lazily during the
  timed calls. No separate eager checkpoint load exists. The first
  prediction timer starts with a prepared lane and includes lazy reads,
  target logits and hashing. Process launch, indexing and setup are
  outside that timer. The time utility covers the entire process.
- Ordinary prefill rate divides total input by wall time through the
  last first prediction. Long diagnostics additionally report body
  time up to the head callback. Decode divides the **actual** sum of
  outputs after each first prediction by decode phase time. Solo
  duration sums measured calls. Cohort duration includes the barrier
  and bookkeeping. Per-lane ITL begins at first emission so the second
  token can incur a substantial wait for peers. Medians use repetitions,
  pooled ITL uses nearest ranks. Do not add host calls to GPU durations.
- All runs are greedy. Every request starts with empty sequence state.
  No prompt KV reuse. Only expert and constant residency persists.
  The count hit rate uses 384 routed picks per position. Byte avoidance
  compares expert upload bytes with demand if every pick needed a copy.
  Linux process read bytes include filesystem readahead and exclude
  page-cache hits. The 500 ms GPU samples can miss transient peaks.
- Quick check uses `solo` at 128/128. Development compares the full
  short panel and the long diagnostic. Numbered raw continuation
  templates exercise workload shapes. They cannot establish semantic
  quality or production traffic representativeness. Reserve held prompts
  for qualification. Release runs should include all supported lengths,
  EOS-aware 128/512/2048 output budgets, multiple fresh processes,
  workload transitions, serial controls and mixed-length cohorts.
  Mark unsupported cells rather than extrapolating them.

## Promotion gates

For fresh 8K–32K prefill aim for 500 / 1,500 / 3,000+ tok/s. For
independent B=1/2/4/8 decode the first gates are 40/65/90/120 tok/s,
the strong gates 50/80/130/180 and stretch gates 60/100/180/250.
Always publish per-lane latency and useful output counts. Compare
like precision, cache state, request IDs, power and output budgets.
Retain existing pins and tolerances. Gate a candidate on exact paired
and independent predictions and full logit digests within its profile,
the pinned tensor oracle, cancellation, rollback, memory guards and
boundary tests before promoting. Between profiles require separate
numerical review. Keep LRU and the existing 24/24 control.

## Additional runs

- `solo512` completed seven 512-in/512-out C continuations with identical
  tokens and logit hashes. Cold TTFT 33.39 s, prefill 15.33 tok/s,
  decode 14.20. Repeat TTFT 8.78 s, prefill 58.33 [58.18, 58.38],
  decode 17.32 [17.28, 17.33], ITL 55.6 / 79.8 / 91.8 ms. Repeat
  expert uploads 275.42 GiB per request. Active time 38.27 s.
- `held1` rotates four 128-in/128-out inputs in a single process.
  Hungarian cold starts at 24.72 s and 11.01 decode tok/s. After that,
  math, extraction and legal continuations have TTFT 5.71 / 6.57 / 3.86 s
  and decode 17.75 / 16.11 / 20.09. Each transition occurred once.
- `agent1` is a synthetic tool-result continuation, 128/128. Cold TTFT
  23.20 s and decode 9.95. Six repeats give TTFT 2.19 s, prefill
  58.48 [58.30, 58.69] and decode 25.88 [25.84, 25.89]. ITL
  37.4 / 49.3 / 65.0 ms. Uploads 47.04 GiB. Repeated predictions
  and logit hashes agree. No held-out sample is an optimization input.
- The [profile breakdown](inkling2-small-profiling.md) uses separate
  passes. The [concurrency control](inkling2-small-batching.md) uses
  the serial and overlapped pipeline driver on identical IDs.

## Bounded extended probe

Revision `e9d86066e6434fce02a1d051ee8dcbadfd7ff8f4`. Add
`-DIFN_SMALL_EXTENDED_PROMPT` to **both** long host and CUDA builds above.
Keep the same device budgets, LRU and FP32 instructions. The probe
allocates 32 × 48 × C FP32 scores per device and uses separate rows for
global heads. Local queries retain bounded shared scores. At 21,800
input tokens, per-GPU score scratch is about 128 MiB plus other
workspace, KV about 4 GiB per device. This is a measurement extension,
not evidence of long-generation support. Rebuild in a fresh directory.
An initial manual overlay (`check1`) missed `inkling2_small_ranges.py`
and failed on import. The complete checkout includes that helper.

```bash
python3 -B tools/benchmark_small_campaign.py prepare "$MODEL" dev dev 32768
export CUDA=$PWD/long-fp-linked.so
LENGTH=2048 OUT=$PWD/check2 bash tools/benchmark_small_campaign.sh extended
# Compare all tokens and logit hashes against long1/long2048 before continuing.
LENGTH=21800 OUT=$PWD/ext1 bash tools/benchmark_small_campaign.sh extended
```

## Coverage boundary

This is an assessment campaign. It includes 38 passing local Python
tests, guarded CUDA executions, deterministic cross-lane checks and a
focused Compute Sanitizer check. The model tests exercised B=1/2/4,
128 and 512 outputs and long first predictions through 21,800. The
32,768 attention fixture is not a full model run. Full 16K/32K,
64K/128K, 2,048 outputs, B=8, MTP timing, fault injection, fresh
layer-by-layer reference capture, Mini performance requalification,
continuous admission and full mixed workloads remain open. The 64K+
and B=8 cells exceed the current probe. No change to model precision,
automatic admission, serving code or the public ABI. GPU reservation
ended with 2/26 MiB used and both devices at 0% utilization. The HS
metrics unit remained running and the previously inactive inference
unit remained inactive.

## Short-context speculation and independent requests

The [held-out concurrency results](inkling2-small-batching.md#short-held-out-qualification-after-the-prefill-changes)
cover independent B=1/2/4. The following temporal width-two test
serves one request at a time. The verifier's 128-position bound
permits 64 prompt tokens and 64 outputs here. Do not extrapolate
these timings to long contexts or to general request batching.

Use the environment at the top of this ledger, the same candidate
and held prompts as the concurrency run, and the isolated checkout
`qual2`. Build the draft from `6f07946`. The initial greedy and MTP
arms used that revision (`qual2/run.sh`, `heldmtp`). A second greedy
control used the candidate CUDA library (`qual2/after.sh`,
`heldafter`). The combined recipe in `acf43b3` runs all three arms
in order and writes the two comparisons under a single fresh OUT.

```bash
/usr/local/cuda-13.5/bin/nvcc -std=c++20 -O3 --Werror all-warnings --fmad=false \
    -gencode arch=compute_120a,code=sm_120a -Xcompiler=-fPIC -shared \
    -Itest -Icuda -Isrc test/inkling2_small_cuda_draft.cu cuda/kernels_inkling.cu \
    test/inkling2_small_cuda_projections.cu cuda/kernels_gemv.cu \
    -Xlinker=--no-undefined -o draft.so
CONTROL=$PWD/../fp-tile-linked.so CUDA=$PWD/../expertch/nv.so DRAFT=$PWD/draft.so \
    SUITE=held OUT=$PWD/verify bash tools/benchmark_small_campaign.sh mtp
```

Alternate Hungarian and math prompts seven times each per process.
Exclude each prompt's first encounter from the warm summaries. Every
request generated 64 tokens, of which 63 count toward decode.
Width two proposes at most one draft token per verification and
commits an accepted token plus bonus, a correction, or a budget tail.
The last Hungarian step needed only the target. Rejected rows are
excluded from useful output. Timings include proposal and verification.

| Prompt | Original greedy tok/s | MTP tok/s [range] | Same-library greedy tok/s [range] | Accepted / proposed | Useful / verification |
|---|---:|---|---|---:|---:|
| Hungarian | 23.02 | 18.90 [18.89–18.91] | 23.01 [22.82–23.02] | 24 / 38 | 63 / 39 = 1.615 |
| Math | 28.16 | 28.52 [28.47–28.54] | 28.27 [28.26–28.35] | 31 / 32 | 63 / 32 = 1.969 |

All 14 verification runs matched both independent controls on tokens
and logit digests. Hungarian discarded 14 of 77 target rows per
request. Median draft calls totaled 400 ms and expert uploads rose
from 19.37 GiB in the original greedy run to 25.23 GiB. Math discarded
one of 64 rows, spent 336 ms proposing, and uploaded 10.49 GiB versus
10.12 GiB. These are expert payload counters. GPU usage sampled
during the original greedy and MTP arms peaked at 89,148 / 89,108 MiB.
Block times do not establish streaming token latency.

**Decision.** Keep greedy as the control. Against the matching library,
MTP lost 17.85% on Hungarian and gained only 0.88% on math even with
31 of 32 proposals accepted. These two examples support continued
correctness testing and investigation of target verification costs.
They do not justify enabling speculation by default. This test checks
the committed prediction sequence through repeated rejections. It
does not inspect every intermediate KV or convolution element.

## Maya and Strata prefill follow-up on core-1

[Experiment details and numerical review](inkling2-small-prefill.md#project-maya-expert-scheduling-and-cuda-port).
Signed commits `d125d04`, `0179227` and `8e65fe3`. Under the same
campaign raw directory see `wave1`, `maya1` and `maya2`.
The FP32 Maya port at 8,192 tokens achieved 175.46 warm tok/s
versus 170.63 and 170.56 on its matched scheduling controls.
No default changed. Both `wave1/check.log` and `maya1/check.log`
ended with zero Compute Sanitizer memcheck errors on the 128-row
split/refill suite. The 1,023-row test ran without the sanitizer.
The local Small Python discovery suite passed all 82 tests.
The alternate BLAS reduction requires a separate numerical decision.

## Live expert parallelism on core-1

For the experimental residual profile, the 8K C prompt reached
228.23 warm tok/s with [concurrent striped uploads](inkling2-small-prefill.md#placement-reversal)
and 263.59 with [layer-protected eviction](inkling2-small-streaming.md#protecting-a-layer-during-striped-prompt-scans).
The neighboring layer controls measured 192.86 and 193.27.
The scan trial's cold request achieved 127.90 tok/s. All figures
measure input tokens through first prediction for one request.
No decode, multi-user or matched Maya speed claim follows from them.
Both switches remain off by default. Raw directories are
`stripe1` through `stripe5` under the campaign root.

### Pinned transfer placement

On the same 8K C input, [delaying pinning](inkling2-small-streaming.md#delayed-pinning-on-the-two-device-scan)
raised median warm prefill to 276.17 tok/s versus 263.75 and 264.46.
First-request throughput was 124.56 tok/s. All 21 complete logit
hashes matched the experimental residual control.
[Callback timing](inkling2-small-profiling.md#where-the-striped-8k-pass-stalls)
accounts for 9.015 s of inactivity on the instrumented warm request.
The raw timing and profile directories are `pinstripe1` and `pinstripe2`.

### CUDA frame arithmetic

[Frame qualification](inkling2-small-prefill.md#frame-qualification-on-core-1)
passed on both RTX GPUs for the 2K exact and residual profiles and
the 8K residual profile. All nine CPU-driven requests matched their
corresponding control logits. The device computation ran in shadow
mode. The last measured warm end-to-end prefill remains 276.17 tok/s.

### Persistent GPU frame history

[The 8K reversal](inkling2-small-prefill.md#resident-frame-results-on-core-1)
at `938a977` reached 315.80 tok/s warm versus 277.06 and 274.12
with host history. First request throughput was 132.52 tok/s.
All 21 full logit hashes matched within the experimental residual
profile. The 2K checked builds separately matched the original FP32
and residual controls. No change to Mini, decode or default arithmetic.
The [21.8K follow-up](inkling2-small-prefill.md#extended-resident-frame-screen)
reached 187.30 tok/s first and 284.80 warm. The six full logit digests
matched within that profile. See `resident3` for builds, commands and
individual measurements.

### Grouped attention values

[Two heads per value read](inkling2-small-prefill.md#two-head-full-model-reversal)
reached 325.04 warm tok/s at 8K against 317.71 and 315.01. The 28
synthetic shapes matched scalar attention, and all 21 model outputs
and logits matched the experimental residual profile. See `value1`
and `value2` in the raw directory. No decode or batching rates were
measured here. The 21.8K full-model screen above predates this option.

### Split-K dense numerical experiment

[Operator and full-model results](inkling2-small-prefill.md#split-k-dense-tensor-core-profile)
at `f4d29d0` reached 335.06 warm tok/s at 8K versus 323.65 and
324.31. See `dense1` through `dense4`. All three profiles retained the
same five leading predictions on the held-out panel and 8K C prompt.
[Long-prompt routing](inkling2-small-prefill.md#long-prompt-routing-drift)
showed 86.4% expert selection overlap with FP32 for both experimental
profiles. Neither is qualified as a replacement. No serving changes.

### Wider attention tiles on core-1

[128-row prefill](inkling2-small-prefill.md#wider-committed-attention-tiles)
at `409b5a1` reached 361.03 warm tok/s on 8K C input, up 8.08–8.34%
against surrounding 32-row split-K controls. Peak GPU 0 usage rose
376 MiB. The [FP64 router replay](inkling2-small-prefill.md#router-replay-at-the-first-two-switches)
reproduced both first switches between numerical profiles. Changing
tile width preserved routes and logits within each tested profile.
See `router1` and `width1` through `width4` under the raw directory.

### 21,800-token C prefill after the tile correction

The [four-query screen](inkling2-small-prefill.md#share-full-attention-values-across-adjacent-queries)
at `69bbb93` reached 342.95 warm tok/s, 63.57 s median TTFT, against
303.24 and 304.18 tok/s in the two original 32-row controls. The
first request reached 218.15 tok/s. All three next-token predictions
and full logits matched that split-K control. These are experimental
Small measurements on core-1 with fresh sequence state. The original
FP32 profile and Mini remain unchanged. See `width5`, `width6`,
`pairw1`, `rowv1` and `rowv2`. No new decode or serving results.

### Experimental fused attention, core-1

[Operator and full prompt measurements](inkling2-small-prefill.md#fused-attention-with-fp32-history)
for `36769c7` live in `$RAW/flash{1,2,3,4}`. Fused attention
retains FP32 KV history and packs temporary FP16 operands. On 21,800
C tokens the first request reached 244.34 tok/s and two warm expert
cache requests averaged 425.86 tok/s (51.19 s), up 24.2% from the
earlier 342.95 tok/s control. The first prediction matched. At 8K,
548,065 of 3,145,728 expert selections differed from the residual
control. Keep the experiment out of the default profile. No new
generation, decode, batching or Mini claims.

### Fixed expert GEMM at 21,800 tokens

Core-1, `57f19f4`, `$RAW/ltlong/run.sh`. Compare the fixed 2K
fixture from `lt2` with the [8K scratch build](inkling2-small-prefill.md#fixed-expert-arithmetic-and-larger-routing-windows)
from `lt8`. Both use fused attention, FP32 history and a single final
prediction. With the campaign variables set, choose the matching
`HOST` and `CUDA` pair from the script for each arm and a fresh OUT.

```bash
MAYA_TC=maya-nvfp4-residual-f32-v1 PROMPT_EP=parallel PROMPT_SCAN=1 \
PROMPT_PIN_AFTER_MIB=157696 DENSE_TC=1 FLASH=1 FIXED_GEMM=1 \
LENGTH=21800 REPEAT=3 bash tools/benchmark_small_campaign.sh extended
```

| Expert rows | History | Seconds to prediction | Prefill tok/s | Expert upload GiB | Windows | Peak MiB GPU 0 / 1 per process |
|---:|---|---:|---:|---:|---:|---:|
| 2,048 | First | 88.801 | 245.49 | 282.877 | 528 | 90,876 / 89,292 |
| 2,048 | Warm 1 | 52.582 | 414.59 | 143.732 | 528 | |
| 2,048 | Warm 2 | 52.348 | 416.44 | 145.041 | 528 | |
| 8,192 | First | 86.681 | 251.50 | 282.877 | 144 | 90,868 / 89,300 |
| 8,192 | Warm 1 | 45.713 | 476.89 | 149.371 | 144 | |
| 8,192 | Warm 2 | 45.555 | 478.54 | 150.662 | 144 | |

The same C prompt starts with fresh sequence history every time.
Warm refers only to the initialized worker and its expert tiers.
The first request excludes model startup. No prefix reuse or routing
capture. The final window covers 5,416 rows at 8K. Both devices used
algorithm 67 for both projections. All six full logit digests matched
(prefix `1c2ae5c0ccb4`), prediction 150497. This compares only the
two experimental window sizes.

Warm median increased 15.0% from 415.52 to 477.72 tok/s despite
5.63 GiB more expert uploads per request. The first request improved
2.4%. This supports amortizing projection setup across more rows.
A paired trace would be needed to split that effect between expansion,
GEMM efficiency and launch overhead. No held-out mix, latency tails,
decode or batching qualification. Keep the wide build experimental
pending launch-bound checks and independent numerical review.

### Eight-part dense prefill on core-1

Use the [guarded 8K experiment](inkling2-small-prefill.md#8k-launch-boundary-and-dense-projection-study)
at `32d522d` for the control and the opt-in `628fb4a` kernel for
the candidate. Both use the same safetensors, fused attention with
FP32 history, 128-position tiles, striped fixed expert GEMMs and
8,192-row routing windows. Only the dense split changes. The first
control used the same CUDA code before committing the grid guard.
The candidate build preceded a metadata validation change in the
offline comparison script. Raw directories retain the build scripts,
libraries and hashes. Use `gridlong` and `dbf4` respectively. From
the same environment as the previous 21.8K trial, set HOST and CUDA
to the corresponding pair and choose a new OUT for each run.

```bash
export MAYA_TC=maya-nvfp4-residual-f32-v1 PROMPT_EP=parallel PROMPT_SCAN=1
export PROMPT_PIN_AFTER_MIB=157696 DENSE_TC=1 FLASH=1 FIXED_GEMM=1
# Set DENSE_PARTS to 8 for dbf4 or 32 for gridlong.
export DENSE_PARTS
LENGTH=21800 REPEAT=7 bash tools/benchmark_small_campaign.sh extended
```

All requests used identical C token IDs, fresh sequence history, no
prefix reuse and one next-token prediction. The screen ran control,
candidate, control in separate processes (`gridlong`, `dbf4`,
`dbback`, each with REPEAT=3). Warm medians were 475.89, 553.30
and 472.52 tok/s. First requests reached 251.48, 255.41 and 223.34.
The follow-up `dbgate/run.sh` used the same binaries in candidate
then control order. Exclude initialization. GPU memory is sampled
every 500 ms, host RSS from GNU time.

| Dense parts | First tok/s | Warm tok/s in order | Median ± sample SD | Median warm TTFT | Peak MiB GPU 0 / 1 | Host peak GiB |
|---|---:|---|---:|---:|---:|---:|
| 8 | 286.34 | 551.83, 566.81, 563.46, 559.71, 556.29, 554.21 | 558.00 ± 5.70 | 39.07 s | 90,872 / 89,302 | 300.0 |
| 32 | 243.31 | 466.54, 478.78, 476.73, 474.34, 471.45, 470.04 | 472.89 ± 4.52 | 46.10 s | 90,868 / 89,300 | 305.8 |

Warm throughput rose **18.0%**. The 7.03 s median reduction is
close to the 7.06 s operator estimate. The median gain pairing by
repetition index was 18.10% (descriptive 95% bootstrap interval
17.95–18.33%, resampling six pairs 10,000 times with Python
`Random(44).choices`). Adjacent repetitions share a process and
cache. This interval excludes between-process and workload variation.
Cold timings varied and OS caches were not flushed. Major faults were
8,626 and 13,312 in the two longer processes. No cold speedup claim.

Both predicted 150497. Each profile reproduced its own complete
logit hash across the screen and follow-up. Digests differ between
profiles (`c273c67b7fa9` vs `1c2ae5c0ccb4` prefixes). Warm expert
uploads ranged from 148.84 to 150.13 GiB vs 149.37 to 150.66 GiB.
Changed routes therefore also changed the downstream workload.
No attribution of the entire time difference to a single kernel.
There is no decode or inter-token tail measurement in a one-token test.

### Held-out routing and prediction checks

In `dbhold/run.sh`, run `SUITE=held bash tools/benchmark_small_campaign.sh tc-panel`
with each configuration above and new output paths. The four
512-position inputs were each evaluated twice. Token IDs match
`dense4/exact/panel` and each arm reproduced its own route packets
and final logits. The fused attention flag is enabled but the 512
positions are below its activation threshold. Compare both experimental
profiles with the archived FP32 reference. Report lost expert IDs
out of 196,608 selections per prompt and total variation at the final
position. All three profiles agree on the winner in all four cases.

| Prompt | Winner | FP32 probability | Lost at 32 | Lost at 8 | TV at 32 | TV at 8 |
|---|---:|---:|---:|---:|---:|---:|
| Hungarian | 4509 | 0.999987 | 13 | 9,856 | 3.02e-8 | 4.29e-6 |
| Math | 149880 | 0.999829 | 1 | 1 | 2.45e-8 | 2.48e-8 |
| Extraction | 156313 | 0.998874 | 1 | 1 | 5.51e-8 | 3.71e-8 |
| Legal | 74537 | 0.992842 | 869 | 0 | 1.07e-4 | 1.23e-7 |

The Hungarian final logit relative L2 increased from 0.00110 to
0.12486. Legal decreased from 0.00297 to 0.00000459. These are
high-confidence next tokens in templated inputs. Four matches cannot
establish continuation quality. Keep 8 parts diagnostic only.

Repeat with `INKLEBERRY_SMALL_ROUTE_PROBE=0:243,25:269` in
`dbprobe/run.sh`. Compare with `python3 -B tools/compare_small_tc.py gridlong/panel dbf4/panel`.
All 16 probe traces and logit files matched their respective unprobed
captures byte for byte. The FP64 replay uses each arm's actual input
and the checkpoint weights. Exclude these probes from timing.

* Hungarian first differed at layer 0, position 243. Router input
  RMS delta was 1.59e-7. At 32 parts the replay chose 26 over 103
  by 5.14e-8 and agreed with the GPU. At 8 parts it still chose 26,
  by 7.20e-9, while the GPU chose 103. The two replay scores
  (0.18464257191289118 and 0.18464256471361060) both round to
  0.18464256823062897 in FP32. We did not record the actual device
  scores before selection. This identifies a sensitive cutoff without
  establishing whether device arithmetic reversed the order or tied.
* Legal first differed at layer 25, position 269. Router input RMS
  delta was 8.85e-6. The FP64 replays chose 317 over 6 by 6.79e-6
  and 6 over 317 by 4.42e-6 respectively. Each agreed with its GPU.
* Math and extraction had identical sets across the two split counts.

The performance screen clears 500 tok/s for this warm 21.8K prompt.
The numerical evidence rules out treating the faster build as an
exact replacement. Capture the pre-selection FP32 ranks and evaluate
lower-margin continuations before making a profile decision. Mini,
ordinary decode, MTP and serving were unchanged and not requalified.

### Grouped expert prefill across all 48 layers

At `e3143df` the diagnostics admit the [MXFP8 expansion](inkling2-small-prefill.md#mxfp8-final-eight-layers-on-tensor-cores)
alongside fixed expert GEMMs and fused attention. Keep the 8K
windows and eight-part dense profile constant. Only the last eight
layers change. Instead of the exact expert linear path, gather each
selected expert's rows and feed the same residual GEMM as the first
40 layers. The weight encoding in storage and the cache stays
unchanged. The FP16 expansion includes a reversible power-of-two
shift. Activation rounding and reduction still differ from FP32.
The older 2K-window MXFP8 screen had shown only a noisy 5.9% gain.

Use `$RAW/mxwide/run.sh` for the CUDA build and operator test,
`mxlong/run.sh` for isolated timings. Use the preceding campaign
environment, the same `dbf4/layerhost.so`, and the same CUDA compile
command from `dbf4/build.sh`, adding `-DIFN_SMALL_MX_TC` only for
the candidate. In a reserved scratch checkout, set a fresh OUT for
each arm and run the candidate followed by the control.

```bash
export DENSE_PARTS=8 FIXED_GEMM=1 DENSE_TC=1 FLASH=1
export MAYA_TC=maya-nvfp4-residual-f32-v1 PROMPT_EP=parallel PROMPT_SCAN=1
export PROMPT_PIN_AFTER_MIB=157696 HOST="$RAW/dbf4/layerhost.so"
MX_TC=1 CUDA="$RAW/mxwide/nv.so" OUT="$PWD/mxwide" LENGTH=21800 REPEAT=7 \
    bash tools/benchmark_small_campaign.sh extended
MX_TC=0 CUDA="$RAW/dbf4/nv.so" OUT="$PWD/dbf4" LENGTH=21800 REPEAT=7 \
    bash tools/benchmark_small_campaign.sh extended
```

Core-1, CUDA 13.5, 21,800 C tokens, fresh history, no prefix reuse,
one prediction, no tracing. First request excludes worker startup.
Median warm rates and sample standard deviations use the remaining six.

| Grouped layers | First tok/s | Warm tok/s in order | Median ± SD | Warm median TTFT | Peak MiB GPU 0 / 1 |
|---|---:|---|---:|---:|---:|
| 48 | 286.36 | 617.04, 657.24, 655.48, 647.66, 661.57, 664.28 | 656.36 ± 17.38 | 33.21 s | 90,872 / 89,294 |
| 40 | 249.41 | 552.66, 568.16, 564.04, 561.56, 554.97, 554.61 | 558.26 ± 6.18 | 39.05 s | 90,872 / 89,302 |

Warm median gain **17.6%**. The pre-change six-repeat median was
558.00. Gains paired by warm repetition index span 11.65–19.77%
(median 15.95%, descriptive bootstrap 13.49–19.49% with the previous
method). This does not measure between-worker variation. First-request
rates vary with host caching. Peak process RSS was 304.7 vs 305.6 GiB.
Each GPU's expert upload byte count matched exactly at every index.
The first request uploaded 282.77 GiB combined, warm 148.84–150.13 GiB.
Dispatch counters recorded 8,371,200 grouped picks per candidate request
vs 6,976,000 per control. Both predicted 150497. Each profile was
repeatable with a distinct full logit digest (prefixes `151f971f3ac3`
and `c273c67b7fa9`). No decode, MTP, batch or tail latency claims.

In `mxwide`, Compute Sanitizer memcheck passed both expansion banks
for 254 finite codes and nine admitted exponents. The traced 8K C
comparison against `dbf3` changed 23 of 3,145,728 selections, first
at layer 43 position 514 (173 to 246). The earlier layers matched
as required by the diagnostic. Relative L2 in final logits was
3.38e-5, maximum absolute difference 0.000480, total variation
2.78e-10. Both chose 9. This isolates MXFP8 relative to an already
experimental numerical profile. It does not repair earlier FP32 drift.

The 512-position held-out panel (`mxhold/run.sh`, `SUITE=held`,
`tc-panel`) matched the eight-part control (`dbhold/dbf4/panel`)
on all 786,432 selections and all four predictions, twice. Final
total variation ranged from 1.44e-10 to 3.65e-8. These cases are
below the fused attention threshold. Keep the experiment isolated.

### Tiled prompt router

At `d7b296d` compile with `-DIFN_SMALL_ROUTER_TILE` in addition to
the 48-layer settings above. `$RAW/rtile/build.sh` builds the CUDA
fixture. `operator.sh` builds the [bitwise test](../../test/inkling2_small_router_tile.cu).
The [shared Small tile](../../experimental/small/cuda/inkling2_small_dense_tile.cuh)
was moved verbatim from the Small attention fixture. Each warp
retains the original dot order and reduction. The router now covers
all full 16-row tiles of a window in one grid. The existing dispatcher
handles any remainder. Single-row decode and Mini are unchanged.

The CUDA fixture and Compute Sanitizer memcheck passed 13 shapes
from 2 to 8,192 rows, including 5,416 and 8,191. Every logit matched
the original BF16 dispatcher. Three traced 8K C requests in `rtile`
matched all route packets and logits byte for byte against `mxwide`.
The two warm rates were 606.63 and 635.01 vs 545.10 and 577.81 tok/s.
This is agreement with the all-layer experimental arithmetic.

Use the same 21.8K command as above with MX_TC=1 on both arms.
Set CUDA to `$RAW/rtile/nv.so` then `$RAW/mxwide/nv.so`, each with
a fresh output directory. See `$RAW/rtlong/run.sh`. Compare each
request with `mxlong/mxwide`. All 14 predictions, final logit hashes,
grouped selection counts and per-device expert upload bytes matched
the earlier run. The longer runs did not capture individual route IDs.

| Router | First tok/s | Warm tok/s in order | Median ± sample SD | Median warm TTFT |
|---|---:|---|---:|---:|
| Tiled | 325.43 | 702.32, 735.08, 727.84, 737.78, 738.63, 740.52 | 736.43 ± 14.43 | 29.60 s |
| Prior | 301.40 | 630.79, 660.17, 661.59, 663.96, 662.89, 665.40 | 662.24 ± 13.19 | 32.92 s |

The earlier control reached 656.36 tok/s. Warm median improvement
against the return control was 11.2%. Per-index gains ranged from
10.01% to 11.43% with median 11.31% (descriptive bootstrap interval
10.57–11.39% using the previous method). Both peaked at 90,872 and
89,300 MiB. Host RSS was 306.2 vs 301.2 GiB. First-request timings
are sensitive to page-cache state and both processes had fewer major
faults than the earlier screen. No sustained cold-start claim.
Retain the opt-in tile for further tests. It preserves the measured
experimental profile, including its limitations relative to FP32.

### Device row transport

Using the [borrowed frame tile](inkling2-small-prefill.md#gpu-resident-row-handoff)
at 5a60b73, repeat the preceding 21,800-token C workload without
prefix reuse. Compare to the preceding tiled control, then return to
the host transport with the same CUDA library as the candidate.
The new arms use the same GPU settings, checkpoint, cache sizes and
arithmetic. Each process starts with empty expert caches and runs one
initial and six warm requests. Each request ends with one prediction.

| Transport | First tok/s | Warm tok/s in order | Median ± sample SD | Median warm TTFT |
|---|---:|---|---:|---:|
| Host, preceding | 325.43 | 702.32, 735.08, 727.84, 737.78, 738.63, 740.52 | 736.43 ± 14.43 | 29.60 s |
| Device | 368.71 | 762.38, 939.06, 946.20, 947.23, 950.41, 953.32 | 946.71 ± 75.62 | 23.03 s |
| Host, return | 317.71 | 711.38, 741.61, 741.39, 744.31, 743.20, 746.31 | 742.40 ± 13.18 | 29.36 s |

Median warm ratios were 1.286 [1.184, 1.300] and 1.275 [1.171,
1.279] with descriptive paired bootstrap 95% intervals. The slowest
warm device sample took 28.60 s and recorded 2.26 GB process storage
reads despite zero expert RAM misses. Six warm observations do not
establish tail percentiles. Keep the first repeat in the sample.
Peak GPU memory was 90,872 / 89,296 MiB vs 90,872 / 89,294 on
return. Peak RSS was 301.4 vs 306.2 GiB. All 21 prediction and
logit hashes matched. Per-repeat grouped expert counts and upload
bytes matched. The device transport remains opt-in for long prompt
qualification. No change to decode, batch scheduling or MTP.

Use `$RAW/dlong/run.sh` for the two new runs. With the preceding
environment, select `CUDA=$RAW/drows1/nv.so`, use the device host
library from `drows1` then the original host library from `dbf4`.
Use a fresh output directory per arm. Recheck the recorded runs
with the comparator at 081bfb3.

```bash
python3 -B tools/benchmark_small_campaign.py compare-prefill --device-rows \
  "$RAW"/{rtlong/rtile,dlong/drows1,dlong/rtile}/long21800/generation.json
```

### Comparing 8K and 16K expert windows

Use the [wide grid experiment](inkling2-small-prefill.md#16k-expert-window-experiment)
at fixed prefill length 21,800. Both widths produce the same next token,
logit digest and per-device tensor-core pick counts. Data below use
the existing 8K controls in `pinmx/control` and `widelong/drows1`.
The trial was rerun after the controls, so both comparison intervals
are descriptive. The replacement run does not have a later control.

| Expert window | First tok/s | Warm tok/s in order | Warm median tok/s |
|---|---:|---|---:|
| 8K | 336.64 | 903.04, 968.01, 968.85, 973.05, 974.69, 977.16 | 970.95 |
| 16K, swap observed | 271.64 | 786.59, 959.69, 963.31, 961.72, 899.08, 902.63 | 931.16 |
| 8K return | 366.05 | 921.51, 967.75, 969.86, 971.13, 974.65, 977.16 | 970.49 |
| 16K repeat | 377.22 | 964.20, 992.65, 992.32, 986.52, 923.53, 927.00 | 975.36 |

Exclude `widelong/wide16` from performance conclusions. We observed
12,734,936 KiB in process swap and 1,126,231 major faults over the
run. The new driver samples Linux VmSwap before and after each long
prompt and the comparator rejects observed swap. Boundary samples can
miss transient paging. Earlier controls lack these fields. The repeat
in `wideclean/wide16` had 14 zero samples and two major faults.

The repeat's median ratios were 1.005 [0.949, 1.031] and 1.005
[0.949, 1.026]. The last two samples were both slower than their 8K
counterparts. Peak GPU use was 90,870 / 89,304 MiB vs 90,872 / 89,302
on the return arm. Warm expert uploads increased by 7.49–7.51 GiB per
request. Retain the 8K control. The wider diagnostic does not establish
a speedup at this length or a benefit for tail latency.

See `$RAW/{widelong,wideclean}/run.sh`. With the same settings as
the device-row benchmark, use either `wide16` or `drows1` for both
libraries and a new output directory per process.

```bash
export HOST="$RAW/$arm/layerhost.so" CUDA="$RAW/$arm/nv.so"
LENGTH=21800 REPEAT=7 OUT="$PWD/$arm" bash tools/benchmark_small_campaign.sh extended
```

### Single-component expert trial

[Build and measurement procedure](inkling2-small-prefill.md#isolating-activation-arithmetic).
On core-1, `$RAW/singlelong1/run.sh` ran the trial then the control
with independent processes, one 21,800-position C prompt, no prefix
reuse, one prediction per request. Each warm median uses six samples.
MAD is median absolute deviation in tok/s.

| Expert activations | First tok/s | Warm tok/s in order | Median ± MAD | Median s | Peak MiB GPU0 / GPU1 |
|---|---:|---|---:|---:|---:|
| FP16 | 349.06 | 1021.47, 1021.53, 1028.63, 1026.90, 1028.93, 1029.50 | 1027.76 ± 1.45 | 21.21 | 90880 / 89296 |
| FP16 plus residual | 343.59 | 896.16, 954.94, 970.91, 972.61, 975.05, 977.84 | 971.76 ± 4.68 | 22.43 | 90872 / 89300 |

The 5.76% improvement saves 1.22 s. Earlier residual controls
were 970.49–970.95 tok/s. Warm uploads were 148.71–150.03 GiB
and 148.84–150.13 GiB respectively. All 28 swap samples were zero.
Both chose 150497. Each repeated its own logit digest seven times
(`1176f077700638` vs `151f971f3ac348` prefixes). No decode, ITL or
concurrent-request measurements follow from these single predictions.

In the 8,192-position trace (`singleexp1/review.json` against
`drows1/capture`), the first changed selection occurred at layer 1,
position 2533, replacing 83 with 94. In total 658,247 of 3,145,728
selections changed. Against `dense4/capture-exact` the residual and
single-component paths lost 584,313 and 671,511 selections respectively.
Final-position total variation against FP32 was 2.48e-6 and 5.99e-6.
All chose 9. Small final distribution differences on a confident
prediction coexist with material internal differences. Keep isolated.

### Held-out numerical comparison of single-component variants

Use the [oracle command](inkling2-small-prefill.md#isolating-activation-arithmetic)
on `$RAW/singlehold1/{drows1,singleexp1,directbf1}/panel` against
`$RAW/dense4/exact/panel`. Each arm reproduced its own logits and route
packets twice on each 512-position prompt. All predicted the FP32
winner. Below, each cell gives missing expert IDs out of 196,608
and final-position total variation against FP32.

| Prompt | FP32 winner | Residual control | Single expert input | Direct dense BF16 |
|---|---:|---:|---:|---:|
| Hungarian | 4509 | 9,856 / 4.29e-6 | 18,150 / 1.17e-6 | 29,279 / 2.40e-6 |
| Math | 149880 | 1 / 2.43e-8 | 13,915 / 1.91e-5 | 20,092 / 1.29e-5 |
| Extraction | 156313 | 1 / 5.54e-8 | 25,180 / 1.56e-4 | 34,748 / 4.47e-4 |
| Legal | 74537 | 0 / 1.10e-7 | 24,422 / 1.51e-3 | 37,621 / 3.47e-3 |

The single expert input panel encountered up to 18,590,466,048 bytes
of process swap. Exclude its timings. This panel probes confident
next tokens below the fused-attention threshold. It leaves long
generation and ambiguous next-token decisions unqualified.

In `$RAW/directbf1/capture/long8192`, warm trace speeds of 857.98
and 861.20 tok/s included diagnostic I/O. Against the 8K residual
control the first divergence was layer 0 position 44 (71 to 326).
Against FP32 752,873 of 3,145,728 selections differed. Top five
IDs matched, total variation was 9.61e-6 and max absolute logit
difference was 1.52. Preserve the FP32 reference and the separate
residual control. Neither single-component experiment is eligible
for a default change on these results.

### Direct dense projection timing

`$RAW/directlong1/directbf1/long21800` used the same 21,800 input
IDs and configuration as `$RAW/singlelong1/drows1/long21800` apart
from `dense_profile`. Expert inputs retained their residual component.
First pass 385.51 tok/s, then 1055.93, 1070.46, 1069.36, 1077.22,
1080.47 and 1070.95 tok/s. Warm median 1070.71 tok/s, MAD 3.93.
Median time fell from 22.43 to 20.36 s, a 10.18% throughput gain.
All runs selected 150497 with logit digest prefix `f490b30fa515ae`.
No swap was observed at the 14 prompt boundaries. Peak memory was
90,870 / 89,302 MiB. Warm uploads were 148.99–150.28 GiB.
The control preceded the trial. A later reversal and independent
generations would be necessary for promotion. No combined gain
can be inferred by adding the two arithmetic experiments.

The direct path still takes 2.61–2.81 times Maya's reported time.
The 8K-window residual trace (`$RAW/pinmxns/base.json`, last
`ifn_prompt`) recorded 97,690,315,680 bytes of peer traffic,
4.771 s with copies alone and 4.272 s with neither copies nor
kernels. Of that idle duration, 3.275 s fell outside traced CUDA
runtime calls. Separate host gaps from serialized transfer and
per-device compute before considering a reduction-order change.

### Native route handoff reversal

[Execution change](inkling2-small-prefill.md#reuse-native-route-selections)
and [Nsight evidence](inkling2-small-profiling.md#route-handoff-and-peer-returns).
Use the same 8K-window residual experiment and 21,800-position C
prompt. Seven independent prompt resets per process, no prefix reuse.
The first control is the earlier residual run. A separate dense trial
intervened before this change. The return arm reused both archived
libraries and the previous Python driver. The offline Nsight analysis
ran on CPU 4 during part of the return arm's cold pass.

| Arm | First tok/s | Six warm tok/s in order | Warm median tok/s |
|---|---:|---|---:|
| Original | 343.59 | 896.16, 954.94, 970.91, 972.61, 975.05, 977.84 | 971.76 |
| Native snapshot | 385.60 | 1009.98, 1064.27, 1067.65, 1069.42, 1069.24, 1072.88 | 1068.45 |
| Return | 353.15 | 866.89, 966.71, 969.95, 972.31, 972.34, 975.63 | 971.13 |

Median ratios 1.0995 and 1.1002. Paired bootstrap 95% intervals
[1.0966, 1.1206] and [1.0997, 1.1312] describe these repetitions.
All three arms agree on tokens, complete logit hashes, per-device
pick counts, hits, misses, evictions, upload bytes and pinned upload
bytes for each corresponding request. No swap at any sampled prompt
boundary. Native snapshot peak 90,872 / 89,298 MiB. No new GPU
buffers. No claim for decode or concurrent-request tail latency.

```bash
python3 -B tools/benchmark_small_campaign.py compare-prefill \
  "$RAW/singlelong1/drows1/long21800/generation.json" \
  "$RAW/bulkep2/bulkep1/long21800/generation.json" \
  "$RAW/bulkep3/return/long21800/generation.json"
```

All three 8,192-position captures in `bulkep1/capture` match
`drows1/capture` byte for byte on route packets and logits. Both
expert formats passed CUDA memcheck for local, remote and mixed
selections after an injected staging failure. Keep the native
handoff in the private diagnostic. It preserves the residual
profile, including its previously measured deviations from FP32.

The three held-out 16,384-position replays in `bulkep4/capture`
also matched `wideheld/drows1` across the window boundary on all
6,291,456 expert selections per request, complete logits and the
same per-device counters. These were traced correctness runs.

### Per-GPU reduction trial

[Build flags and commands](inkling2-small-prefill.md#optional-per-gpu-sums)
at `c5b3303`. Compare the previous rank-ordered arm in
`$RAW/bulkep2/bulkep1` with `$RAW/sum2/trial`. Both ran the same
21,800 input IDs and settings apart from the reduction. Each process
replayed the full prompt without prefix reuse. The trial's first
pass achieved 382.36 tok/s. Warm samples were 1035.70, 1121.44,
1127.56, 1127.77, 1125.54 and 1131.40 tok/s.

| Metric | Rank order | Per-GPU sums |
|---|---:|---:|
| Warm median tok/s | 1068.45 | 1126.55 |
| Median absolute deviation tok/s | 2.58 | 3.04 |
| Warm median seconds through prediction | 20.40 | 19.35 |
| Peak device MiB | 90872 / 89298 | 90876 / 89300 |
| Warm expert uploads GiB | 148.84–150.13 | 148.82–150.14 |
| Prediction | 150497 | 150497 |
| Logit SHA-256 prefix | 151f971f3ac348 | 19ba77ec96e0e2 |

The trial was 5.44% faster. It reproduced its own full logit digest
seven times. [Peer-copy accounting](inkling2-small-profiling.md#one-peer-result-per-token)
explains most of the time difference. There was no later timing
reversal, decode or tail-latency measurement. The timing and Nsight
runs had zero swap at all sampled prompt boundaries.

- `sum1/check.log` records clean CUDA memcheck for synthetic NVFP4
  and MXFP8, both owners, all-local, all-remote, mixed and abort
  recovery. The mixed oracle independently projects each stripe
  padded with zero experts and adds the FP32 partial sums on CPU.
- `sumhold/held.json` reports zero changes among 786,432 selections
  versus the rank-ordered control across four 512-position prompts.
  Every prompt repeated twice and all predictions matched FP32.
  Maximum final total variation was 9.11e-9 against rank order and
  4.29e-6 against FP32. These short prompts skip fused attention.
- `sumhold/prefix.json` records zero changed selections in the first
  2,019 positions and 10,597 changed selections after replacing the
  last 29 tokens. Process swap reached 12,425,691,136 bytes in this
  correctness test. Exclude its timings.
- `sum2/drifts.json` compares the 8K traces in `bulkep1` and `sum1`.
  Layer 3 position 2244 switched 83 to 168. The trial lost 471,878
  of 3,145,728 picks versus rank order. Both retained the same top
  five final IDs. Total variation was 5.70e-6. Against the FP32
  reference the trial lost 574,375 selections with 7.83e-6 total
  variation (`sum2/oracle.json`).

Keep this a numerical experiment. The 8K divergence prevents an
exact-equivalence claim. The rank-ordered path remains the default.

### Projection width on identical operands

See the [wide projection protocol](inkling2-small-prefill.md#wide-projections-with-bounded-attention-scratch).
At `$RAW/tile512op/dense.log`, arms 3 and 4 time four consecutive
128-row K8 products bracketing arm 1, one 512-row K8 product. Each
median uses 12 CUDA event measurements after three warm-ups on GPU 0.
The fixture excludes matrix transfer and checks every output against
both control passes and sampled rows against FP64.

| Matrix rows × columns | Four 128s before, µs | 512, µs | Four 128s after, µs | 512 relative L2 vs FP64 |
|---|---:|---:|---:|---:|
| 768 × 4608 | 84.576 | 63.104 | 84.080 | 4.53e-7 |
| 1024 × 4608 | 99.024 | 81.552 | 99.024 | 4.48e-7 |
| 6144 × 4608 | 518.896 | 561.136 | 516.688 | 4.52e-7 |
| 4608 × 6144 | 447.776 | 474.416 | 446.384 | 6.20e-7 |

All four shapes matched across widths. The two large projections
regressed even with fewer calls. The largest K8 partial output now
occupies 288 MiB, up from 72 MiB. This makes cache pressure a
candidate explanation. Cache counters were not collected.

`tile512c/check.log` passed CUDA memcheck and the sequence fixture.
Three traced 8,192-position prompts in `tile512c/capture` matched
`bulkep1/capture` byte for byte for all expert selections and final
logits. No process swap at sampled boundaries. Both selected token 9.
These are checks against the experimental K8 control. They do not
establish FP32 equivalence or generation quality.

In `tile512long/tile512c/long21800` the first no-prefix pass reached
367.95 tok/s. Warm replays reached 1055.39, 1017.25, 1078.76,
1080.01, 1080.62 and 1082.04 tok/s (median 1079.38, MAD 1.95).
The earlier `bulkep2/bulkep1` median was 1068.45 tok/s. Both
kept the same 8 GiB reserve and expert budget ceilings. No swap
at the sampled boundaries. Peak GPU MiB were 90874 / 89294 vs
90872 / 89298.

The launch script stopped before Nsight on the strict cache comparison.
All seven logit digests, tokens and tensor-core pick counts matched
on separate inspection. Each GPU evicted 15 extra experts every
pass and uploaded 268,738,560 extra bytes per warm prompt. Peak
expert allocation fell by 271,724,544 and 268,738,560 bytes. A
nearly unchanged total peak concealed pressure on the expert cache.
The observed +1.02% is descriptive. Reject the uniform 512-row
setting for promotion. Test keeping large products at 128 and
widening only smaller products under a bounded workspace.

The separate held-out 16,384-token replay (`tile512held/capture`)
also matched all three archived route and logit pairs in
`wideheld/drows1`. Its no-swap assertion failed at 21,303,951,360
bytes of process swap. Exclude all of its timings. In the model-free
`tile512att` fixture both global and sliding score kernels matched
the unfused scalar check at all 14 tested lengths through 32,768.
This tests score kernels separately from the fused model run.

### Bound projection partials by output size

The `ee841b9` uniform 512-row experiment above used up to 288 MiB
of K8 partials. Repeating the fixture with a 72 MiB ceiling
(`tilebound1/dense.log`) gave these CUDA event medians in µs.
The 128-row control uses the same operands and K8 reduction.

| Matrix rows × columns | Four 128s before | Bounded | Four 128s after |
|---|---:|---:|---:|
| 768 × 4608 | 83.424 | 61.296 | 83.296 |
| 1024 × 4608 | 99.664 | 81.616 | 98.960 |
| 6144 × 4608 | 526.112 | 525.616 | 522.944 |
| 4608 × 6144 | 445.200 | 444.992 | 443.872 |

Both large shapes now follow the same 128-row split in all three
arms. All outputs matched the control. These isolated times exclude
routing, attention, weight traffic from the host and inter-GPU copies.

CUDA memcheck passed the bounded sequence test (`tilebound1/check.log`).
All three bounded 8K runs in `tilebound8/capture` matched the full
`bulkep1/capture` route and logit files. No process swap was sampled
in any arm below. Identical cold expert upload volume on both cards.

| Traced width | First tok/s | Warm tok/s | Extra evictions per GPU per pass | Extra bytes per GPU per warm pass |
|---|---:|---|---:|---:|
| 128 | 178.14 | 861.75, 881.08 | 0 | 0 |
| Uniform 512 | 174.25 | 856.47, 892.24 | 15 | 268,738,560 |
| Bounded 512 | 166.96 | 892.10, 884.99 | 3 | 53,747,712 |

The cap recovers 12 expert slots per GPU relative to uniform 512.
Keep the cap in the optional 512 build. Retain the 128-row control.
Two warm observations with tracing and no reversal do not establish
a speedup. No bounded 21.8K timing, decode or tail-latency claim.

### Combined dense and expert activation trial

See the [combined trial](inkling2-small-prefill.md#combined-one-component-trial).
Memcheck passed local, remote and mixed selections for NVFP4 and
MXFP8 on both owners after an injected abort (`combo1/check.log`).
The traced 8K run repeated all logits and route packets three times.
Against direct BF16 with residual experts, layer zero agreed. Layer 1
at position 317 switched expert 364 to 134. Across the prompt
741,678 selections changed. Top five final IDs agreed with both that
control and the FP32 oracle.

| Input | Matched FP32 winner | Missing picks vs FP32 | Final total variation vs FP32 |
|---|---:|---:|---:|
| C, 8192 | 9 | 749826 / 3145728 | 6.45e-6 |
| Hungarian, 512 | 4509 | 29871 / 196608 | 1.71e-6 |
| Math, 512 | 149880 | 20711 / 196608 | 1.51e-5 |
| Extraction, 512 | 156313 | 33433 / 196608 | 1.59e-4 |
| Legal, 512 | 74537 | 36258 / 196608 | 1.83e-3 |

The four held-out prompts repeated twice with exact self-agreement.
See `combo1/{oracle,drifts}.json` and `comboheld/{oracle,held}.json`.
Changing the last 29 IDs of 2048 changed 10,548 suffix selections
and zero selections in the first 2019 positions (`comboheld/prefix.json`).
Exclude prefix timings due to 17,008,615,424 bytes of sampled swap.
The panel and traced 8K runs sampled zero swap. Predicting five
confident next tokens leaves multi-token accuracy unresolved.

### Combined trial at 21,800 positions

Compare the earlier summed residual control `sum2/trial` and
`combolong/trial`. Both ran the same C input without prefix reuse,
8K expert windows, 128-row projections, two GPU owners split 24/24,
even/odd expert placement, per-GPU sums and fixed expert algorithm
67 on both GPUs. Change only the activation profiles as a bundle.
For timings run in the [combined environment](inkling2-small-prefill.md#combined-one-component-trial).

```bash
LENGTH=21800 REPEAT=7 OUT="$PWD/trial" bash "$bench" extended
LENGTH=21800 OUT="$PWD/ns" bash "$bench" profile-extended
```

| Measurement | Summed residual | Combined |
|---|---:|---:|
| First pass tok/s | 382.36 | 416.91 |
| First pass seconds | 57.015 | 52.290 |
| First pass process storage reads, bytes | 141845942272 | 118578139136 |
| Warm median tok/s ± MAD | 1126.55 ± 3.04 | 1360.42 ± 8.23 |
| Warm median seconds through prediction | 19.351 | 16.024 |
| Warm expert H2D GiB | 148.82–150.14 | 149.14–150.44 |
| GPU peak MiB | 90876 / 89300 | 90866 / 89300 |
| Final logit SHA-256 prefix | 19ba77ec96e0e2 | 600d8bb3bddb6e |

Combined warm samples in order were 1311.95, 1358.47, 1371.99,
1371.40, 1362.37 and 1354.95 tok/s. All seven predictions were
150497 and all seven logit digests matched within the profile.
Prompt boundary swap samples were zero. Expert pread bytes were
zero on all warm replays. The process still recorded 18,837,504
storage bytes on the first warm replay. The cold processes had
different storage traffic and the OS page cache was left intact.

The warm improvement was 20.76% against the earlier summed control.
There was no subsequent control reversal. Expert selections and
logits changed. Keep this a diagnostic. At the same length, 16.024 s
is 2.05–2.21 times Maya's published fresh-prompt time. Checkpoints,
KV precision, inputs and cache conditions differ. No generation,
inter-token latency, MTP or concurrent-request result follows from
these single-prediction runs.

### Previous-window staging at 21,800 positions

[Method and reproduction](inkling2-small-prefill.md#previous-window-ram-prefetch)
and [profile](inkling2-small-profiling.md#staging-during-attention).
Experimental diagnostic only. Both library binaries are unchanged from
the combined trial. Source base `e7eb505`, signed implementation
`18013e3`. The timing arm predates the short-prompt guard in that
commit. With 21,800 positions the guard is inactive.

- `pfatt1/capture` matched `combo1/capture` byte for byte for all
  three 8192-token routing traces and logit vectors. On the first
  request there was no prediction history. All 11,901 uploads selected
  ahead of the subsequent two passes were used immediately.
- `pfatt2/trial` reproduced the full logit digest, winner 150497 and
  tensor-core selection counts in all seven runs against
  `combolong/trial`. Both sampled zero swap. Both peaked at
  90,866 / 89,300 MiB and transferred the same expert bytes per
  request. The trial prefetched 820.13 GiB over six repeats, of
  which 33.08 GiB were unused in the immediate window. Waiting for
  both uploaders before routing cost 1.81–2.00 s per repeat.
- Before the guard, `pfattheld/capture` matched all eight routing
  traces and logit vectors in `comboheld/capture`. Cycling Hungarian,
  math, extraction and legal prompts twice at 512 positions increased
  expert H2D over the seven transitions from 615.81 to 820.36 GiB
  (+33.2%). Reject this strategy on short prompts. With the guard,
  `pfshort/capture` matched the demand-only per-device byte counts,
  routes and logits on all eight requests. Speculative bytes were zero.
  Do not use capture timings. The guarded panel also recorded up to
  4,223,238,144 bytes of process swap.
- Reject `pfattreturn/trial` for timing. The first prompt ended with
  17,119,674,368 bytes of process swap. A subsequent preflight
  refused to start under memory pressure. No system settings changed.

The trial recorded 377.84 tok/s on startup and warm rates of 1366.19,
1418.89, 1420.56, 1410.17, 1433.45 and 1431.49 tok/s. The warm
median was 1419.73 ± 10.66 MAD (15.355 s through prediction). The
first prompt did no prefetch. Its 124,428,357,632 storage bytes
differ from the original control's 118,578,139,136. Do not infer
a cold benefit or regression from these single starts.

The clean reversal is `pfreverse3/trial` at `18013e3`. All 21
predictions across the retained three arms reproduced the full logit
digest and sampled zero swap. The reversal recorded 385.67 tok/s on
startup and 1368.54 warm (1329.07–1373.35). Against demand-only
controls before and after, warm median throughput rose 4.36% and
3.74%. Paired bootstrap 95% ranges over six repeat indices were
+3.14–5.51% and +2.99–4.42% (`pfreverse3/comparison.json`).
These describe repeat variability on one fixed input. Different
prompts, cold performance and generated-token latency remain open.

Keep the guarded strategy opt-in for further experiments. Check
long unseen transitions before adopting it. The small gain and
limited observed overlap give no reason to extend lookahead depth.

### Vector stores on the combined path

At `5191a09`, use the [combined trial environment](inkling2-small-prefill.md#combined-one-component-trial)
without prompt prefetch. Add only `-DIFN_SMALL_VECTOR_UNPACK` to
the CUDA build (`vcombo1/build.sh`, binary SHA-256
`02e03e7f921fd6fc10bcb086eef1f3ee5826407617c77f737bd617d13e80bcf8`).
The striped projection memcheck passed after an abort on both GPU
owners. All three 8K routing traces and logits matched the scalar
store control byte for byte (`vcombo1/capture` versus `combo1/capture`).
See the [kernel breakdown](inkling2-small-profiling.md#vector-expansion-with-single-component-activations).

```bash
python3 -B tools/benchmark_small_campaign.py compare-prefill \
    "$RAW"/{pfreverse3,vcombo2,vreturn}/trial/long21800/generation.json
```

| Demand-only stores | First tok/s | Warm median | Warm min–max tok/s |
|---|---:|---:|---:|
| Scalar before | 385.67 | 1368.54 | 1329.07–1373.35 |
| Vector | 249.20 | 1395.65 | 1286.85–1426.17 |
| Scalar after | 356.66 | 1366.29 | 1308.83–1379.60 |

All arms reproduced the same token and logit digest with zero sampled
process swap. Vector expert upload bytes matched the first control on
both GPUs in all seven runs. Peak GPU MiB were 90,866 / 89,300 versus
90,866 / 89,296. During the initial vector load the host's 10-second
full memory pressure average reached 38%. Process storage reads were
157,850,742,784 bytes versus 165,220,585,472 in the first control.
One cold sample per arm cannot separate host stalls from the change.

The two warm gains of 1.98% and 2.15% have paired bootstrap 95%
ranges of −1.28% to +3.59% and −0.75% to +3.59% over six repeat
positions (`vreturn/comparison.json`). Keep vector stores optional.
Faster unpack alone fails to establish a repeatable wall-time win.
No decode, tail latency or multi-request claim.

### Compact scratch and expert capacity

The [projection scratch trial](inkling2-small-prefill.md#compact-projection-scratch-for-all-layer-tensor-cores)
tests two separate hypotheses. Reducing the allocation should lower
peak memory at fixed cache capacity. Allowing extra residency might
reduce transfer volume enough to shorten prefill. Both use the scalar
weight expansion, single-component operands, 8K expert passes, 128-row
attention, per-card sums and mapped pageable backing. No prompt prefetch
or prefix reuse. Benchmark one 21,800-token C input through prediction.
Keep the first process request separate from six warm repeats.

Use the combined profile exports and exclusive guards in the raw
`compactfix1/run.sh` and `compactgain1/run.sh`. With the compact
CUDA library selected, the first arm increases the reserve by the
rounded savings to hold residency fixed. The second keeps the normal
reserve. Each arm uses a new output directory and process.

```bash
export CUDA="$RAW/compact1/nv.so" MAPPED_PAGES=1 LENGTH=21800 REPEAT=7
sed 's/--reserve-vram-mib 8192/--reserve-vram-mib 9776/' tools/benchmark_small_campaign.sh >"$OUTSIDE/fixed.sh"
OUT="$OUTSIDE/fixed" bash "$OUTSIDE/fixed.sh" extended
OUT="$OUTSIDE/gain" bash tools/benchmark_small_campaign.sh extended
```

| Raw run | First tok/s | Warm median tok/s ± MAD | Median warm s | Peak MiB GPU 0 / 1 |
|---|---:|---:|---:|---:|
| maptrial1 control | 501.71 | 1368.97 ± 2.45 | 15.924 | 90866 / 89296 |
| compactfix1, fixed capacity | 516.60 | 1368.24 ± 3.13 | 15.933 | 89282 / 87710 |
| compactgain1, normal reserve | 529.85 | 1374.42 ± 1.43 | 15.861 | 90866 / 89296 |

The fixed-capacity arm matched every per-GPU upload count in bytes
and saved 1,584 / 1,586 MiB of sampled peak usage. Its six warm
rates were 1372.22, 1365.96, 1364.24, 1369.60, 1366.88 and 1379.01.
At the normal reserve the cache took the space back. Warm rates were
1373.11, 1373.89, 1374.94, 1366.00, 1375.97 and 1377.21. Warm uploads
fell by 2.94 GiB per prompt. All 21 predictions matched token 150497
and the full logit digest. All sampled zero process swap. The first
control read 4.14 GB from storage and both compact starts read zero.
These starts cannot isolate cold-cache performance.

Keep compact scratch optional for memory headroom. The 0.45% warm
difference between reserve settings on one repeated prompt without a
return arm does not establish a speed win. The panel cannot estimate
tail latency or decode speed. Saving even the entire remaining 1,152
MiB rank buffer per card solely to enlarge residency looks unlikely
to close the multi-second gap. Prioritize overlap and useful compute.

### Yielding to the router during previous-window prefetch

[Hypothesis and protocol](inkling2-small-prefill.md#yield-speculative-transfers-when-attention-finishes).
At 8K, all three `pfyieldcap1` runs matched `combo1` byte for byte
on route traces and final logits. The first request had no predictions
to prefetch. The two repeats deferred 2,452 and 2,587 expert uploads.

Use the same combined scalar build in all three processes. Under the
campaign guards run the following with the combined arithmetic exports.
Each arm uses mapped pageable backing, no prefix reuse and the same
21,800-token C prompt. Raw per-process commands are in each run.sh.

```bash
export MAPPED_PAGES=1 PROMPT_PREFETCH=1 LENGTH=21800 REPEAT=7
for arm in pfmap1 pfyield1 pfmapreturn1; do
    export PREFETCH_YIELD=0
    if [[ $arm = pfyield1 ]]; then export PREFETCH_YIELD=1; fi
    OUT="$RAW/$arm/trial" bash tools/benchmark_small_campaign.sh extended
done
python3 -B tools/benchmark_small_campaign.py compare-prefill --prefetch-yield \
    "$RAW"/{pfmap1,pfyield1,pfmapreturn1}/trial/long21800/generation.json
```

| Warm metric, six repeats per arm | Wait before | Yield | Wait after |
|---|---:|---:|---:|
| Median tok/s ± MAD | 1416.17 ± 3.83 | 1423.13 ± 6.64 | 1414.71 ± 5.14 |
| Minimum–maximum tok/s | 1412–1421 | 1377–1437 | 1402–1424 |
| Median seconds through first prediction | 15.394 | 15.318 | 15.409 |
| Median seconds waiting at router | 1.957 | 0.022 | 1.953 |
| Median prefetched GiB | 136.60 | 79.49 | 136.60 |
| Median GiB unused in predicted window | 5.55 | 0.75 | 5.55 |
| Median total expert H2D GiB | 149.68 | 149.68 | 149.68 |
| Sampled peak MiB per card, including startup | 90866 / 89108 | 90866 / 89300 | 90866 / 89290 |

All 21 requests produced token 150497 and the same full logit digest.
First requests measured 528.98, 529.80 and 528.42 tok/s. Warm repeats
recorded zero process storage reads and all requests sampled zero swap.
The candidate deferred a median 2,890 predicted uploads. The sum of
demand misses and predicted uploads stayed identical at every warm
repeat index. Fewer unused predictions within the current window did
not reduce total PCIe bytes across the request.

The paired bootstrap 95% intervals for the two throughput ratios were
0.988–1.010 and 0.994–1.009. Both include parity. The slowest warm
candidate request also took longer than either control's slowest.
Leave the cutoff off by default. Six observations do not support
p99 conclusions. No decode timing follows from a single prediction.

### Next-layer MXFP8 staging

The [earlier upload experiment](inkling2-small-prefill.md#stage-the-next-mxfp8-layer-in-later-attention-windows)
failed the sustained activity requirement. Keep it off. All 14
predictions and logit hashes matched, including both starts. Warm
repeats issued zero process storage reads and sampled zero swap.
A first warm repeat alone substantially overstates the available work.

| Warm repeat | Control tok/s | Candidate tok/s | MX uploads control / candidate | Candidate MX uploads moved earlier | Candidate recycled slots / uploads |
|---|---:|---:|---:|---:|---:|
| 1 | 1416.13 | 1418.60 | 2158 / 2158 | 1371 | 5946 / 7140 |
| 2 | 1419.44 | 1332.10 | 1812 / 1617 | 942 | 4141 / 7657 |
| 3 | 1423.77 | 1428.02 | 1468 / 1069 | 533 | 7540 / 8084 |
| 4 | 1428.44 | 1431.51 | 1152 / 530 | 245 | 8035 / 8503 |
| 5 | 1433.13 | 1429.96 | 848 / 62 | 62 | 8803 / 8867 |
| 6 | 1429.70 | 1292.32 | 545 / 0 | 0 | 4468 / 8915 |

Control median 1,426.10 tok/s (MAD 5.13), trial 1,423.31 (MAD 7.42).
Both peaked at 90,866 / 89,300 MiB. On repeats 2 and 6
cumulative eviction time across both cards increased from 0.327 and
0.326 seconds to 2.239 and 2.695 seconds. These times overlap. The
slowest candidate repeat took 16.87 s vs 15.39 s for the slowest
control. Six repeats cannot estimate p99. The altered victim order
changed residency across repeats. In the last repeat every physical
upload was NVFP4. The absence of early MX uploads there is consistent
with the lack of MX misses. Review slot turnover before extending this
approach across formats.

For these one-prediction requests, physical upload count N is reported
demand misses plus completed prefetch uploads. The two fixed payload
sizes uniquely determine the split. Compute MX count from total expert
bytes B as (B − N × 17,915,904) / (32,845,824 − 17,915,904).
Every observed result was integral and in [0,N].

Raw runs are `mxctrl1` and `mxcand1` on core-1. Use the same
exports as the router cutoff, including `PREFETCH_YIELD=1`. No
prefix reuse. The second command completes all repetitions. The
subsequent activity check in `mxcand1/run.sh` rejects zero early
bytes on the last warm request, preventing the queued return arm
and promotion comparison. No reversal or statistical gain claimed.

```bash
PREFETCH_NEXT_MX=0 OUT="$RAW/mxctrl1/trial" bash tools/benchmark_small_campaign.sh extended
PREFETCH_NEXT_MX=1 OUT="$RAW/mxcand1/trial" bash tools/benchmark_small_campaign.sh extended
```

### Eight-row convolution tiles

The [temporal tile experiment](inkling2-small-prefill.md#parallel-convolution-over-prompt-positions)
changes only the grouped convolution launch and history ownership.
For the 21,800-token development replay, keep mapped pages, prompt
prefetch, router cutoff and the one-component experimental tensor-core
profile. Disable next-layer MXFP8 staging. Use the same combined build
as `combo1` and add only `-DIFN_SMALL_TILE_CONV` for the candidate.
Each process computes one prediction per prompt without prefix reuse.

| core-1 run | First prefill s | Six warm tok/s median ± MAD | Warm range | Median / slowest warm s | Peak MiB by GPU |
|---|---:|---:|---:|---:|---:|
| Earlier control mxctrl1 | 41.183 | 1426.10 ± 5.13 | 1416–1433 | 15.286 / 15.394 | 90866 / 89300 |
| Tiled tconv3 | 40.263 | 1499.03 ± 2.74 | 1496–1509 | 14.543 / 14.571 | 90866 / 89296 |
| Return tconv5 | 41.260 | 1426.84 ± 5.17 | 1415–1434 | 15.279 / 15.407 | 90866 / 89108 |

Warm throughput rose 5.1% against each control. All 21 predictions
were 150497 with matching logit digests and tensor-core pick counts.
The first request includes population of the expert caches with an
uncontrolled filesystem cache. Six repeats cannot characterize p99.
Retain as an opt-in Small experiment pending qualification across
workloads. These are prefill measurements only.

For the second prompt under Nsight Systems (`pfyns1/ns1` vs
`tconv4/ns1`), sum kernel end minus start for short name
`ifn_small_state_conv` within the final `ifn_prompt` NVTX range.
The same 24,912 launches took 1.097 vs 0.118 cumulative GPU seconds.
Grid Y reached 1,024 on full MLP windows. Prompt wall time was
15.761 vs 14.907 s. Wall and device durations overlap.

Three 16,384-token routing captures and full logit files matched
byte-for-byte (`mxcap0` vs `tconv2`). The FP32 state suite passed
with odd-width rollback cases in `tconv4`. Both tensor-core builds
fail the unchanged exact scalar comparison in the synthetic attention
test at start 36, width 16, with identical first mismatch
0.03955078125 vs 0.03947357088327408 (`tconv5/probe-*.log`).
The difference remains open for that numerical profile.

Use `tconv1/build.sh` for the tiled library and `tconv2/exact.sh` for
the state test. With the router-cutoff exports and the corresponding
library selected, run from the campaign checkout under reservation.

```bash
python3 -B test/inkling2_small_cuda_state.py "$EXACT" --wide-dense --long-prompt
export PREFETCH_NEXT_MX=0 MAPPED_PAGES=1 PROMPT_PREFETCH=1 PREFETCH_YIELD=1
LENGTH=16384 REPEAT=3 OUT=$PWD/capture INKLEBERRY_SMALL_TRACE_PROMPT=1 bash tools/benchmark_small_campaign.sh extended
LENGTH=21800 REPEAT=7 OUT=$PWD/trial bash tools/benchmark_small_campaign.sh extended
LENGTH=21800 OUT=$PWD/ns1 bash tools/benchmark_small_campaign.sh profile-extended
```

Compute Sanitizer memcheck on the tiled FP32 state suite reported
zero errors using `--kernel-name kns=ifn_small_state_conv`
(`tconv7/check.log`). The earlier `tconv6` invocation rejected an
invalid filter before launching the test.

### Window width after tiled convolution and vector expansion

At `16f930a` on core-1, repeat the 21,800-token development workload
from the [convolution trial](#eight-row-convolution-tiles) with the
same prefetch, arithmetic and GPU budgets. A 16K expert window can
avoid a second expansion of an expert chosen in both halves. Compact
scratch recovers some of the space that the wider window would
otherwise take from the expert cache.

| Run in time order | Window | Vector stores | Compact | First s | Warm tok/s median ± MAD | Warm range | Median / slowest s | Warm uploads GiB |
|---|---:|---|---|---:|---:|---:|---:|---:|
| tconv3 | 8K | off | off | 40.263 | 1499.03 ± 2.74 | 1496–1509 | 14.543 / 14.571 | 149.68 |
| tv2 | 8K | on | off | 39.966 | 1580.30 ± 11.43 | 1546–1607 | 13.795 / 14.099 | 149.68 |
| tvc16 | 16K | on | on | 39.603 | 1622.32 ± 9.17 | 1613–1688 | 13.438 / 13.518 | 151.18 |
| tvc8 | 8K | on | on | 40.202 | 1576.70 ± 16.48 | 1549–1610 | 13.826 / 14.072 | 146.75 |

All 28 predictions, logit digests and per-GPU tensor-core pick
counts matched across builds. Each arm ran six warm repeats after
its first request. No swap was sampled at the prompt boundaries.
Peak sampled GPU use across arms was 90,882 / 89,298 MiB. GPU
occupancy by allocations includes caches that grow to the reserve.
No prefix reuse. The OS page cache was uncontrolled.

Vector stores gained 5.4% over the earlier tiled control. Compact
scratch alone changed the vector median by −0.2%. Holding compact
scratch fixed, 16K gained 2.9% despite 4.43 GiB more median uploads.
Median unused prefetch grew from 0.32 to 1.69 GiB. The two owners
each dispatched 48 expert windows instead of 72 per prompt. These
are single-process samples per build. The earlier tiled control
was in another session, and the 16K arm preceded the compact 8K
control. Avoid attributing the entire combined gain to window size.

Reproduce with the tiled build plus `-DIFN_SMALL_VECTOR_UNPACK`
(`tv1/build.sh`, used in `tv2`). Add `-DIFN_SMALL_COMPACT_TC` for
`tvc8/build.sh`. Replace `-DIFN_SMALL_PASS_8K` with
`-DIFN_SMALL_PASS_16K` on both CUDA and host for `tvcap1/build.sh`
and `wide16/host.sh`, used in `tvc16`. Keep the prior `extended`
commands for timing and capture. Check the smaller 16,384-token
C capture before the long comparison. The stored traces contain
one packet per layer and expert window. Comparing the complete
ordered positions in each layer preserves the exact gate across
different packet boundaries.

```bash
python3 -B tools/compare_small_tc.py --windows \
  "$RAW/tvc8/capture/long16384" "$RAW/tvcap1/capture/long16384"
```

All four untraced 21,800-token processes reported zero major faults
and zero filesystem inputs in GNU time. The following qualification
uses different prompts and writes routing traces.

### Alternating 16K prompts

Use the compact builds above. With the pinned tokenizer, create the
same four prompts for each run. Each process sees Hungarian, math,
extraction and legal in order, then repeats the sequence. Run one
process per window size with the corresponding host and CUDA builds.
Only the expert cache and host backing carry across requests.

```bash
python3 -B tools/benchmark_small_campaign.py prepare "$MODEL" held held 16384
SUITE=held PANEL_LENGTH=16384 OUT="$PWD/$arm" bash tools/benchmark_small_campaign.sh tc-panel
python3 -B tools/compare_small_tc.py --window-panel \
  "$RAW/tvheld1/tvc8/panel" "$RAW/tvheld1/tvcap1/panel"
```

The comparator in `a64debe` checks the same numerical profile, inputs,
per-device pick totals, window dispatch counts, routing selections,
winning token and exact logits. Every pair passed across both repeats.
Count each distinct expert once per layer and dispatch from those
selections. These are grouped computations, independent of residency.
The group count measures neither PCIe transactions nor bytes.

| 16,384-token input | Two 8K windows | One 16K window |
|---|---:|---:|
| C development | 27,281 | 14,697 |
| Hungarian | 26,670 | 14,437 |
| Math | 23,791 | 13,119 |
| Extraction | 26,591 | 14,457 |
| Legal | 26,180 | 14,215 |

Raw comparisons live in `tvaudit1/{window,held}.json`. The alternating
panel timed runs include trace collection. Rates below divide total
positions by summed prefill seconds. The first request populates the
expert cache. The next three prompts are new to this process. The
last four revisit prior prompts after intervening workloads.

| Capture | First tok/s | Next three tok/s | Last four tok/s | All seven after first tok/s | Major faults |
|---|---:|---:|---:|---:|---:|
| tvheld1/tvc8 | 370.19 | 1129.78 | 1366.07 | 1253.70 | 9963 |
| tvheld1/tvcap1 | 451.94 | 1385.21 | 1388.38 | 1387.02 | 0 |
| tvrev1/tvc8 | 445.37 | 1300.70 | 1319.02 | 1311.11 | 0 |

Exclude the initial 8K arm from attribution. It incurred 104,195,504
filesystem input blocks. Both subsequent processes reported zero.
The return control reproduced all eight raw logit and routing files
byte-for-byte. These are diagnostic timings only. Route serialization
and file writes fall inside the timer and differ with the number of
packets. The observed 5.8% difference after startup includes that
work. Each family has only one sample per pass. Use the timing-only
panel below for performance comparisons.

The wider build eliminates 45–46% of grouped computations on
these prompts while retaining every selected row. On the first
math request, however, unused prefetch grew from 7.97 to 16.55 GiB.
On its revisit this rose from 13.16 to 21.19 GiB. Keep 16K as a
candidate for long prompts. The next comparison should isolate
prefetch usefulness at this width on workload changes. The longer
window alone does not establish a general optimum, task quality,
decode performance or a tail latency guarantee.


### Timing and validating an alternating panel

Run the capture first. Keep both runs on the same host and GPU
builds, prompt files, memory budgets and numerical profile. Use
different output directories. Each process starts without cached
experts. The default `tc-panel` behavior still captures all routes.

```bash
export SUITE=held PANEL_LENGTH=16384
PANEL_TRACE=1 OUT="$PWD/captured" bash tools/benchmark_small_campaign.sh tc-panel
PANEL_TRACE=0 OUT="$PWD/timed" bash tools/benchmark_small_campaign.sh tc-panel
python3 -B tools/compare_small_tc.py --timing captured/panel timed/panel
```

The timing run keeps full logit digests and per-GPU selection
counts. The comparator checks these and every prediction against
the repeated capture, rejects configuration drift, active route
capture or nonzero sampled swap in the timing arm, then reports
pooled rates separately for the initial request, three subsequent
unseen prompts, and four revisits. Compare the host and CUDA hashes
in each run's `hashes` separately. Inspect `panel.time` and process
storage counters before interpreting changes in latency.

### Does previous-window prefetch pay for unused transfers?

On core-1 use the compact 16K expert window, eight-row convolution,
vector unpack, mapped backing, scan eviction and the same alternating
16K panel as above. Demand-only disables both `PROMPT_PREFETCH` and
`PREFETCH_YIELD`. The two controls set both to 1. A separate trial
kept the cutoff and predicted only experts selected at least twice
in the previous window, preserving first-selection order. This filter
affects only future uploads. All actual picks still run, including
singletons. The trial was motivated by the four prompt captures,
so its evaluation on the same panel is exploratory.

| Timing only | First tok/s | Next three tok/s | Revisits tok/s | Seven after first tok/s | Slowest warm s | Upload GiB | Unused GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous window | 452.93 | 1409.63 | 1436.58 | 1424.90 | 12.112 | 178.49 | 12.61 |
| Demand only | 454.39 | 1164.07 | 1316.07 | 1246.32 | 14.463 | 164.42 | 0 |
| At least twice | 452.14 | 1383.97 | 1424.59 | 1406.89 | 12.100 | 177.03 | 11.20 |
| Previous window return | 455.43 | 1413.97 | 1419.36 | 1417.04 | 12.183 | 178.50 | 12.62 |

Upload and unused volumes are per-request means after the first
request. Upload sums physical expert bytes across both devices once,
including predictions. Unused counts completed speculative transfers
absent from the destination window. Total traffic can also change
through eviction. Both controls gained 13.7–14.3% over demand-only
after initialization. The filter saved less than 1% of total upload
traffic and was slower than both controls. Retain the previous-window
predictor for experiments and reject the filter. Seven observations
per arm do not establish p99 or general workload behavior.

Raw captures are `pf16/pf1`, `pf16/pf0` and `pfr16/pf1`. The
timing-only runs are `pftime1/{before,demand,frequent,after}` in
that order. Use the commands in `pftime1/run.sh` and the timing
checker above. The rejected trial can be reconstructed by applying
`pftime1/repeated-only.patch` to `c6e0f7f` in a disposable checkout
and setting `PREFETCH_REPEATED=1` with prefetch and yield enabled.
Patch SHA-256 is
`1c7823aad53a653f480ad3930f7c0274e0f036248683cce94fb5715372f1f766`.

**Untimed qualification and timing-only cross-check.** The 8K compact
control in `pf8tim1/widecontrol` used the same predictor and panel as
the 16K controls. Compare to `tvrev1/tvc8` with the timing checker.
Its pooled rates were 450.82 initially, 1319.98 on three new prompts,
1352.55 on four revisits and 1338.40 across all seven after startup.
The 16K controls gained 5.9–6.5% after startup despite higher mean
upload volume (178.49–178.50 vs 167.06 GiB). Their slowest warm
request took 12.11–12.18 s vs 12.84 s. The 8K process ran last.

All 40 untraced results matched their captured configurations,
predictions, logit digests and per-device pick counts. Host, CUDA
and checkpoint file hashes in each manifest matched its capture.
See `pfcheck1/{before,demand,frequent,after,widecontrol}.json` and
`pfcheck1/run.sh`. All five processes recorded zero major faults,
filesystem input blocks, process storage reads and sampled swap.
Peak sampled GPU use was 89,116 / 89,298 MiB on the 16K controls,
90,878 / 89,298 MiB for demand-only and the filter, and 89,116 /
89,292 MiB on the 8K control. Maximum RSS including mapped files
was about 345 GiB in each process. These are isolated single-request
prefills with one prediction. They do not measure subsequent decode
or concurrent sessions.

## Collapse repeated expert touches during protected scans

Maya [counts selections and visits distinct experts](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L1399-L1477).
Our striped path already grouped the GEMMs but replayed every cache
access, including 8,371,200 picks at 21.8K. Host work could outlast
the GPU waves even on windows with no missing experts.

In `50a7aa5`, only for parallel scan windows with every selected
expert backed by RAM, stage in first-use order and touch host and
device queues in last-use order. Charge duplicate hits to the owning
device. Active-layer slots cannot be evicted during the scan. Host
entries cannot be inserted or evicted while the two uploaders run.
This adds temporary host dictionaries bounded by the 384 experts.
Partially backed windows, speculative upload cancellation, the
CUDA binaries and numerical profile stay unchanged.

### Timing and correctness

Use the 16K compact vector configuration from `tvc16/run.sh` with
`MAPPED_PAGES=1 PROMPT_PREFETCH=1 PREFETCH_YIELD=1`. Reproduce the
three timing arms from `tvc16`, `agglong1` and `aggreturn1` under the raw
root, each with its own `run.sh`. Controls use the previous cache
path. The return checkout is `e537851`. All processes generate a
single prediction per fresh sequence with no prefix reuse.

```bash
LENGTH=21800 REPEAT=7 OUT="$PWD/trial" bash tools/benchmark_small_campaign.sh extended
python3 -B tools/benchmark_small_campaign.py compare-prefill \
    "$RAW"/{tvc16,agglong1,aggreturn1}/trial/long21800/generation.json
```

| Arm | First tok/s | Warm median ± MAD tok/s | Warm range | Median / slowest warm s | Peak GPU MiB |
|---|---:|---:|---:|---:|---:|
| Original | 550.46 | 1622.32 ± 9.17 | 1613–1688 | 13.438 / 13.518 | 90882 / 89298 |
| Distinct touches | 550.19 | 1879.87 ± 17.62 | 1860–1910 | 11.597 / 11.720 | 90882 / 89296 |
| Return | 550.51 | 1622.32 ± 5.67 | 1590–1642 | 13.438 / 13.710 | 90882 / 89294 |

All 21 predictions, logit digests and per-GPU counts matched.
With six warm repetitions the gain was 15.9% against each control.
Descriptive paired bootstrap ratio intervals were 1.124–1.171 and
1.150–1.172 (`aggreturn1/comparison.json`). Median warm expert
uploads were 151.176 GiB in each arm. The [trace](inkling2-small-profiling.md#distinct-expert-staging-at-21800-positions)
attributes the gain to reduced idle time. No measurable cold benefit.

### Alternating 16K workloads

`aggcap1/pf1` reproduced all eight raw route files and logits from
`tvheld1/tvcap1` byte for byte. `aggtim1/trial` repeated the panel
without trace writes. See both run scripts for the exact environment.

```bash
PANEL_TRACE=0 OUT="$PWD/trial" bash tools/benchmark_small_campaign.sh tc-panel
python3 -B tools/compare_small_tc.py --timing "$RAW/pf16/pf1/panel" trial/panel
```

| Pooled tok/s | Previous controls | Distinct touches |
|---|---:|---:|
| First | 452.93–455.43 | 453.69 |
| Next three previously unseen | 1409.63–1413.97 | 1412.84 |
| Four revisits | 1419.36–1436.58 | 1646.92 |
| Seven after first | 1417.04–1424.90 | 1537.73 |

The slowest post-first request took 11.893 s. Peak GPU use was
90,878 / 89,302 MiB vs 89,116 / 89,298 in the two earlier timing
controls. Preserve the observed 1,762 MiB increase on GPU 0 in
capacity planning. This test does not isolate its cause. Maximum
RSS was 361,701,484 KiB including mapped files. Zero process reads
from storage, major faults or sampled swap. Retain the protected
scan change for repeat workloads. The first visits still need
a solution for windows with incomplete host residency. These
short panels cannot support p99 claims.

## Recycled-slot DMA experiment

See [ownership and Nsight results](inkling2-small-profiling.md#bounded-asynchronous-recycled-slot-uploads).
Build the previous 16K vector profile with the additional flag in
`dmacap1/build.sh`. SHA-256 of the resulting shared object is
`98d95a4af1a72e1e79547d888e03615c67d4ad90e3e521df5156c0ed424cc2cd`.
Eight 16K captures in `dmacap1/pf1` matched all routes and logits
in `tvheld1/tvcap1`. Reproduce the 21.8K timing test with
`agglong1`, `dmalong1`, `dmareturn2` and each directory's `run.sh`.
Use the following command on core-1.

```bash
python3 -B tools/benchmark_small_campaign.py compare-prefill \
    "$RAW"/{agglong1,dmalong1,dmareturn2}/trial/long21800/generation.json
```

| Arm | First tok/s | Six warm median ± MAD tok/s | Range | Median / slowest warm s | Peak GPU MiB |
|---|---:|---:|---:|---:|---:|
| Original | 550.19 | 1879.87 ± 17.62 | 1860–1910 | 11.597 / 11.720 | 90882 / 89296 |
| Async | 550.56 | 1920.17 ± 19.96 | 1884–1947 | 11.353 / 11.570 | 90882 / 89300 |
| Return | 514.90 | 1861.55 ± 17.85 | 1824–1882 | 11.711 / 11.950 | 90882 / 89298 |

All 21 first predictions, logits hashes and per-GPU pick totals
agreed. Warm speed ratios were 1.021 and 1.031, with descriptive
paired bootstrap intervals of 1.016–1.022 and 1.028–1.036.
The first return request read 19,222,458,368 bytes from storage.
Exclude it from cold attribution. No warm request incurred process
storage reads or sampled swap. Median warm upload volume remained
151.176 GiB, including 59.756 GiB from pinned buffers. Peak process
RSS including mappings was about 308 GiB. Keep async opt-in for
further tests. The improvement on a repeated prompt is modest.

The initial memcheck harness in `dmasan1` restricted CUDA visibility
to GPU 0 and failed opening ordinal 1. The corrected `dmasan2/run.sh`
checks each idle UUID individually and exposes both for the test.
Both the 24-slot build and a two-slot build forcing an intermediate
wave passed Compute Sanitizer memcheck with zero errors. The test
compares NVFP4 and MXFP8 projections on recycled destinations with
synchronous results, including mixed stripes. Host tests separately
inject a copy failure and verify both workers drain before abort.

## Parallel staging for incomplete RAM windows

At `0934cfc` the full-capacity reader resolves missing views once in
first-use order. The GPU workers borrow them only during the sweep.
Previously, one missing RAM bank forced a serial traversal of all
picks. A constrained host budget still uses the original serial
eviction path. No new pinned budget or model copy is required.

The preliminary version in `primecap1` charged a host hit when
looking up each newly prepared bank a second time. Discard its
counter results. Passing resolved views directly fixed that
accounting. The corrected `readycap2/{sync,dma}` runs recorded
14,437 misses and zero hits in the first request, followed by
1,514, 900 and 264 misses for the next three and none on revisits.
Both repeated all eight reference routing and logit files exactly.
The capture processes incurred storage reads. Use the separate
timing runs below for comparisons.

Reproduce with `readycap2/run.sh` and `readytim2/run.sh` on core-1.
The panel length is 16,384, the suite is `held`, the prompt order is
Hungarian, math, extraction and legal twice. Keep the compact vector
configuration, mapped backing, previous-window prefetch and yield.
The sync library is `tvcap1/nv.so`, the async library is
`dmacap1/nv.so`. Check each timing arm against its own capture.

```bash
for d in sync dma; do
    python3 -B tools/compare_small_tc.py --timing \
        "$RAW/readycap2/$d/panel" "$RAW/readytim2/$d/panel"
done
```

| Timing only | First tok/s | Three unseen tok/s | Four revisits tok/s | Seven after first tok/s | Slowest after first s |
|---|---:|---:|---:|---:|---:|
| Previous, sync | 453.69 | 1412.84 | 1646.92 | 1537.73 | 11.893 |
| Prepared, sync | 557.48 | 1651.37 | 1623.41 | 1635.28 | 11.032 |
| Prepared, async | 560.68 | 1677.64 | 1779.75 | 1734.51 | 10.844 |

Rates pool input positions over prefill time including the first
prediction. All 16 new timing outputs matched captured logits hashes,
tokens and per-GPU projection counts. Both processes peaked at
89,124 / 89,314 MiB sampled GPU use and approximately 345 GiB host
RSS including mappings. Both recorded zero storage reads, major
faults and sampled swap. The earlier baseline is `aggtim1/trial`.

Resolving missing views raised synchronous unseen throughput by
16.9% and reduced revisit throughput by 1.4%. With both changes
the corresponding differences were +18.7% and +8.1%. Async had
a slower worst unseen request than prepared sync (10.844 versus
10.103 s). Mean expert uploads after the first request changed
from 178.55 GiB to 174.46 GiB between the prepared arms. Predicted
uploads fell from 147.39 to 102.09 GiB and unused predictions
from 12.66 to 8.93 GiB. Yield timing changes which transfers become
demand work. This comparison includes those scheduling effects.
These are exploratory results on a reused panel with one sample per
family per pass. Keep the synchronous build available for comparisons.

**Combined 21.8K check.** Reproduce with `readylong1/run.sh` at
`0934cfc` and the same async binary. First request 31.615 s
(689.54 tok/s), down from 39.596 s with async alone. Six warm
repetitions reached 1,915.97 ± 18.88 tok/s (median ± MAD), range
1,876.55–1,941.20. Median / slowest warm times were 11.378 /
11.617 s. All seven outputs, logits hashes and per-device picks
matched both preceding implementations. First request 14,917
host misses and zero hits, followed by zero misses. No process
storage reads or sampled swap. Peak sampled GPU use 90,882 /
89,314 MiB. This first request starts with empty expert caches
and a populated OS page cache. It does not measure SSD startup.

## Does separating expert slots pay off?

At `690bfe2`, compare the [two-class scan experiment](inkling2-small-profiling.md#slot-reuse-versus-descriptor-publication)
with the shared cache using identical prepared views, async
uploads, 16K expert windows and a four-family panel of 16K inputs.
Percentages are MXFP8 shares of each configured device cache.
The allocator also honors the free-space reserve. Peak expert
payload reached only about 68–71 GiB under 74/80 GiB limits.
A second experiment fixes both budgets at 66 GiB, leaving headroom
to isolate the effect of eliminating almost all slot churn.

| GiB limits | MX share | First tok/s | Three unseen | Four revisits | Pooled seven | Slowest warm s | Peak device MiB |
|---|---|---:|---:|---:|---:|---:|---|
| 74/80 | Shared, earlier | 560.68 | 1677.64 | 1779.75 | 1734.51 | 10.84 | 89124 / 89314 |
| 74/80 | 27% | 577.50 | 1758.08 | 1673.54 | 1708.75 | 10.56 | 90868 / 89282 |
| 74/80 | 50% | 578.85 | 1792.55 | 1773.39 | 1781.55 | 9.38 | 90236 / 89268 |
| 74/80 | Shared, return | 571.65 | 1712.04 | 1852.72 | 1789.69 | 10.65 | 89126 / 89310 |
| 66/66 | 27% | 577.26 | 1753.08 | 1715.27 | 1731.27 | 9.81 | 87640 / 87052 |
| 66/66 | 50% | 578.52 | 1790.87 | 1776.40 | 1782.57 | 9.40 | 87132 / 86544 |
| 66/66 | Shared | 569.09 | 1788.12 | 1842.13 | 1818.59 | 9.24 | 88094 / 87510 |

After the first request, average the following over seven requests.
The counts cover both devices. Uploads include unused predictions.
Eviction seconds sum host work across two threads and can overlap.

| GiB limits | MX share | NVFP4 GiB | MXFP8 GiB | Fresh allocations | Frees | Eviction s |
|---|---|---:|---:|---:|---:|---:|
| 74/80 | Shared, earlier | 126.68 | 47.79 | 1396.7 | 1600.7 | 0.72 |
| 74/80 | 27% | 128.09 | 48.65 | 1333.0 | 1410.6 | 0.66 |
| 74/80 | 50% | 149.69 | 22.01 | 137.1 | 178.1 | 0.25 |
| 74/80 | Shared, return | 126.62 | 47.78 | 848.3 | 1052.3 | 0.54 |
| 66/66 | 27% | 132.54 | 47.25 | 0 | 0 | 0.23 |
| 66/66 | 50% | 157.22 | 18.65 | 6.9 | 0 | 0.21 |
| 66/66 | Shared | 131.50 | 45.66 | 371.9 | 579.4 | 0.34 |

With 66 GiB per device the 27% split eliminated all fresh warm
allocations and still lost 4.8% of throughput. The 50% split shifted
almost as many bytes to NVFP4 as it saved on MXFP8. At 74/80 the
pooled 50% result is between controls. At 66/66 it trails shared by
2.0%. Retain shared allocation. The sample is too small to select
a default capacity or claim a tail percentile. Skip an eager arena
rewrite based on these results.

**Reproduction.** Use `poolcap1` (27, 50), `pooltim1` (27, 50,
shared), `poolcap66` (shared, 27, 50) and `pooltim66` (27, 50,
shared) under the raw root. See each `run.sh` for preflight, exact
commands and environment. Use the same `dmacap1/nv.so` and
`wide16/layerhost.so` in all arms. The shared capture for the first
budget is `readycap2/dma`. For example, with the panel environment
and suite from `poolcap66/run.sh` use the following in a new directory.

```bash
export EXPERT_VRAM_MIB=67584 SECOND_VRAM_MIB=67584 SCAN_MX_PERCENT=50
OUT="$PWD/capture" bash tools/benchmark_small_campaign.sh tc-panel
PANEL_TRACE=0 OUT="$PWD/timing" bash tools/benchmark_small_campaign.sh tc-panel
python3 -B tools/compare_small_tc.py --timing capture/panel timing/panel
```

Unset `SCAN_MX_PERCENT` for shared slots. Unset both VRAM variables
for the original limits. All 40 new captures reproduced the control
routing and FP32 logit files byte for byte. All 48 timing-only runs
matched the corresponding predictions, hash and per-device picks.
None recorded process storage reads or sampled swap. These checks
are against the experimental arithmetic profile.

### Repeated 21.8K prompt

Use the same 21.8K configuration as `readylong1`. Set
`SCAN_MX_PERCENT=50` for `poollong1`. For `shared66long1`, unset
that variable and set `EXPERT_VRAM_MIB=67584 SECOND_VRAM_MIB=67584`.
For `poolreturn1` leave all three unset. Each run script includes
the guards and the identical CUDA library. All 28 outputs match
on token ID, logit digest and per-device projection counts. All
process storage reads and sampled swap were zero.

| Raw arm | First tok/s | Six warm median ± MAD tok/s | Range | Median / slowest s | Upload / pinned GiB | Peak GPU MiB |
|---|---:|---:|---:|---:|---:|---:|
| readylong1 | 689.54 | 1915.97 ± 18.88 | 1877–1941 | 11.378 / 11.617 | 151.18 / 59.76 | 90882 / 89314 |
| poollong1 | 694.52 | 1867.09 ± 23.78 | 1841–1912 | 11.676 / 11.844 | 150.82 / 32.50 | 90860 / 89102 |
| shared66long1 | 691.88 | 1916.21 ± 18.96 | 1705–1938 | 11.377 / 12.786 | 151.52 / 59.74 | 89674 / 89108 |
| poolreturn1 | 690.10 | 1916.43 ± 18.22 | 1875–1945 | 11.376 / 11.627 | 151.18 / 59.76 | 90882 / 89312 |

The 50% split saved 0.36 GiB of median traffic but shifted roughly
27 GiB away from pinned sources. Retiring a different set of slots
changes which host pages are on the transfer path. A fixed pinning
threshold can be poorly aligned with a different residency policy.
The 66 GiB shared arm matched median performance but its first warm
request took 12.786 s with 3,242 frees and 1.51 s of summed host
eviction time. Keep that observation. The other five repeats had
530–587 frees and 0.31–0.33 s of eviction work.

**Decision.** Leave shared slots and the existing budgets as defaults.
The smaller shared budget merits a broader fresh-input test. The next
transfer experiment should measure pinned coverage and exposed copy
time together under a fixed byte budget. Neither hit counts nor the
number of allocations predicts performance reliably on its own.

### Retest MX-only pinning after asynchronous staging

At `1eaa346` the hypothesis was that pinning layers 40–47 would
hide more of the 1.735 exposed seconds in those layers on the warm
`dmans1` timeline. Keep the 61,432 MiB limit, mapped backing, original
weights, 74/80 GiB expert caches, 16K windows and the same experimental
tensor-core binaries as `poolreturn1`. Set `PROMPT_PIN_MX=1` only for
`mxlong1`. Each arm starts a new process and evaluates one prediction
on the same 21,800 positions seven times with no prefix reuse. First
timings exclude process setup. Raw commands are in each arm's
`run.sh` under the campaign root.

| Arm | First s | Warm tok/s median ± MAD | Slowest warm s | Median pinned upload GiB | Peak MiB GPU 0 / 1 |
|---|---:|---:|---:|---:|---:|
| poolreturn1 | 31.590 | 1916 ± 18 | 11.627 | 59.76 | 90882 / 89312 |
| mxlong1 | 31.689 | 1870 ± 42 | 12.163 | 40.09 | 90872 / 89322 |
| pinreturn1 | 32.205 | 1898 ± 22 | 11.745 | 59.76 | 90882 / 89314 |

```bash
python3 -B tools/benchmark_small_campaign.py compare-prefill --pin-mx \
  "$RAW"/{poolreturn1,mxlong1,pinreturn1}/trial/long21800/generation.json
```

All 21 predictions, full logit hashes and tensor-core pick counts
agreed. No process storage reads or sampled prompt-boundary swap.
Median warm uploads were 151.18 GiB throughout. Pinned upload volume
in the trial fell from 58.86 to 16.67 GiB over six repeats even though
the allocation limit was fixed. Pinning weights that remain in VRAM
cannot help subsequent uploads. The trial/control throughput ratios
were 0.976 and 0.985, with paired bootstrap 95% intervals of
0.932–1.014 and 0.941–1.027. Keep the existing placement. This test
does not measure fully pinned backing or multi-token decode.

### Upload newly allocated slots on the scan stream

At `aca05e4` test whether the same [Maya-style upload overlap](inkling2-small-competitive-assessment.md#what-still-differs-after-porting-the-expert-arithmetic)
that covers recycled slots also helps fresh allocations. Add
`-DIFN_SMALL_SCAN_FRESH` to the `dmacap1` build with
`-DIFN_SMALL_SCAN_DMA`. Only the protected parallel scan submits
fresh copies this way. Keep ordinary cudaMalloc, the retirement
rules, pageable fallback, DMA depth, four chunks and synchronous
non-scan path unchanged. Allocation can still synchronize work.
No extra slot pool or pinned memory was requested. The host's hard
locked-memory limit was 65,928,864 KiB. No limit changes.

Raw scripts and logs on core-1 under the campaign root:

- `freshsan1/run.sh` built wave depths 2 and 24. Compute Sanitizer
  memcheck reported zero errors for both. The two-GPU fixture now
  empties both stripes after the recycle check and repeats the
  projection on fresh slots in NVFP4 and MXFP8. Wave 24 CUDA SHA-256
  was `133a706c49b38acfc6494db8f632cd99dae1fa8c92dcc0dc6348c500f8287917`.
- `freshcap1/run.sh` used that build and `wide16/layerhost.so`.
  All eight 16K held-out prompt route traces and full logits matched
  `tvheld1/tvcap1/panel` byte for byte. Host injection checks that
  failed submissions leave neither stripe published, drain both
  uploaders and allow a retry.
- `freshtim1/run.sh` and `freshreturn1/run.sh` ran the same
  `tc-panel` with `PANEL_TRACE=0`, then checked each timing run
  against `freshcap1/dma/panel` via `tools/compare_small_tc.py --timing`.
  The return used the previous `dmacap1/nv.so`. Both timing arms
  reported zero major faults and zero filesystem inputs.

| Build | First tok/s | Three unseen pooled | Four revisits pooled | Seven warm pooled | Slowest warm s |
|---|---:|---:|---:|---:|---:|
| Earlier control pooltim1/shared | 572 | 1712 | 1853 | 1790 | 10.65 |
| freshtim1/dma | 563 | 1780 | 1800 | 1791 | 9.75 |
| freshreturn1/dma | 572 | 1690 | 1789 | 1745 | 10.67 |

Rates are total input tokens divided by total prefill seconds to
one prediction. The earlier control ran in a separate session.
The unseen prompts improved against both controls but the pooled
warm rate was within the observed control variation. Keep this
build opt-in. One sequence of eight inputs cannot establish tail
percentiles or a throughput gain. Recovered GPU samples after SSH access resumed. Peaks in MiB on
GPUs 0 and 1 were 90,878 / 89,312 in `freshtim1` and 89,124 /
89,310 in `freshreturn1`. Expert peaks were 68.59 / 70.88 GiB
in both arms.

### Independent double-buffered uploaders

**Reject staging as a default.** On core-1 at `5c0e010` the
[independent 32 MiB slots](inkling2-small-streaming.md#independent-staging-rings-for-parallel-scans)
cut warm prefill throughput by 16.3% against both direct controls.
The four held-out 16,384-token prompts ran twice per process, with
no prefix reuse. Each produced one prediction. Pooled rates use
total input tokens over summed prefill time, including the first
prediction. Slowest covers all seven requests after the first.

| Arm | First s | Three unseen tok/s | Four revisits tok/s | Warm tok/s | Slowest s | Peak MiB GPU 0 / 1 |
|---|---:|---:|---:|---:|---:|---:|
| ringctl1 | 28.50 | 1755 | 1862 | 1814 | 10.01 | 90878 / 89312 |
| ringtim1 | 32.16 | 1499 | 1535 | 1519 | 11.08 | 89124 / 89310 |
| ringreturn1 | 28.50 | 1756 | 1862 | 1815 | 9.98 | 90878 / 89312 |

The middle arm staged 115.71 GiB per warm request, with another
57.31 GiB coming directly from pinned backing. Both GPUs used their
rings. No pageable transfers bypassed them. This introduced a host
read and write for each staged byte. Combined upload-call time across
the two workers increased from 8.93 s to 12.95 s despite slightly
lower mean H2D traffic (173.02 versus 174.12 GiB). This includes
host packing, slot waits and CUDA API time, so it cannot isolate
memcpy cost or be added to wall time. Peak RSS was 344.94, 345.07
and 344.94 GiB respectively, including mapped pages. Expert peaks
were 68.59 and 70.88 GiB on all arms. No observed process storage
reads or prompt-boundary swap. These timings do not characterize
decode or independent requests in a batch.

Use the campaign root on core-1. `ringsan1/run.sh` built wave depths
2 and 24, both with zero Compute Sanitizer memcheck errors. The
24-wave CUDA library SHA-256 was
`4a2296b43f0fda277193614c220c30932080c2893eab27b11aa74d2002dd2653`.
Both capture arms matched all eight `tvheld1/tvcap1` route traces
and logit files byte for byte. All 24 timed predictions and logit
hashes matched their corresponding captures. The same CUDA and
`wide16/layerhost.so` binaries served all three timing arms.
Each directory's `run.sh` records its guarded launch. To recheck:

```bash
for pair in ringctlcap1:ringctl1 ringcap1:ringtim1 ringctlcap1:ringreturn1; do
    python3 -B tools/compare_small_tc.py --timing \
        "$RAW/${pair%:*}/dma/panel" "$RAW/${pair#*:}/dma/panel"
done
```

### Retaining high-demand pageable experts during scans

At `eddd6e6`, `SCAN_KEEP_ROWS=32` gives lower eviction priority to
pageable experts selected at least 32 times in their layer's last
completed window. Cheap pinned sources, unused predictions and
less popular experts become candidates first. Break ties by most
recently ranked layer and then increasing expert ID. If this list
runs out, fall back to the existing scan policy. Never evict from
an active or protected layer. Decisions use past routing only.
The hypothesis is that retaining the same costly weights across
workload changes reduces demand transfers. This does not change
ordinary LRU, Mini or the numerical profile.

The four 16K inputs from the held suite were used in exploratory
route replay to choose the threshold. Treat them as development
evidence for this experiment. Each process runs all four twice.
The first request starts with empty expert caches. Subsequent
rates pool positions over wall time through one prediction, with
no prefix hits. Slowest covers all seven warm requests. Upload
volumes are per-request warm means across both GPUs, including
speculation. Prefetched and unused bytes are subsets of total.

| Arm | First tok/s | Next three | Revisits | Warm | Slowest s | Upload / prefetched / unused GiB | GPU peaks MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| ringreturn1 | 575 | 1756 | 1862 | 1815 | 9.98 | 174.11 / 96.38 / 8.59 | 90878 / 89312 |
| ranktim1 | 571 | 2010 | 1971 | 1988 | 8.46 | 166.13 / 111.66 / 17.88 | 89124 / 89314 |
| rankreturn1 | 572 | 1755 | 1861 | 1814 | 9.97 | 174.12 / 96.26 / 8.61 | 89124 / 89310 |

The warm gain was 9.5–9.6%. Mean demand uploads fell from about
77.8 to 54.5 GiB while unused transfers doubled. Mean cumulative
eviction time across workers rose from 0.60 to 1.05 s. Peak payload
on GPU 0 increased from 68.59 to 68.94 GiB within the same budget.
GPU 1 remained at 70.88 GiB.

The 21,800-position C workload crosses a window boundary. The last
5,416 rows set each layer's priority for its next visit. Medians
and MAD use six repeats after the initial prediction.

| Arm | First s | Warm tok/s ± MAD | Warm median / worst s | Median upload / prefetch GiB | GPU peaks MiB |
|---|---:|---:|---:|---:|---:|
| pinreturn1 | 32.20 | 1898 ± 22 | 11.48 / 11.75 | 151.18 / 77.54 | 90882 / 89314 |
| ranklong1 | 32.15 | 2053 ± 34 | 10.62 / 11.10 | 156.67 / 101.85 | 90868 / 89312 |
| ranklongreturn1 | 31.56 | 1916 ± 22 | 11.38 / 11.61 | 151.18 / 78.87 | 90882 / 89314 |

Warm throughput improved 7.1–8.1% even as overall upload traffic
increased. Neither experiment demonstrates a first-request gain.
No process storage reads or prompt-boundary swap were observed.

Use the campaign root on core-1. Each arm contains its guarded
`run.sh`. The timing panels use the same `ringsan1/nv.so` and
`wide16/layerhost.so`, with staging disabled. `rankcap1/dma/panel`
matched all eight previous route and logit files byte for byte.
Run the following checks on the capture and timing data.

```bash
for pair in ringctlcap1:ringreturn1 rankcap1:ranktim1 ringctlcap1:rankreturn1; do
    python3 -B tools/compare_small_tc.py --timing \
        "$RAW/${pair%:*}/dma/panel" "$RAW/${pair#*:}/dma/panel"
done
```

All three long arms use `dmacap1/nv.so` with the same host binary.
All 21 predictions, full logit digests and tensor-core pick counts
agreed. Keep this policy experimental until a new panel checks
generalization. This test does not qualify subsequent decode or MTP.

**Overlap check.** Compare the second `ifn_prompt` from
`ranknsctl1/ns1.json` and `rankns1/ns1.json` at the same revision.
Both `profile-extended` runs used the same binaries and 27,520 expert
groups. Each directory includes its guarded `run.sh`, Nsight export
and `submit.json`. Durations are seconds. The first four columns
partition the union timeline across both GPUs.

| Scan | Kernel only | Copies only | Both | Neither | Exposed expert copies within copies only |
|---|---:|---:|---:|---:|---:|
| Previous layer | 6.816 | 3.993 | 1.184 | 1.109 | 3.179 |
| Keep 32 | 5.257 | 2.037 | 2.737 | 0.749 | 1.234 |

Total time with a kernel active was nearly identical (8.000 vs
7.994 s). The new policy shifted pageable upload traffic from the
last eight layer intervals (59.65 to 32.52 GiB) into the first 40
(31.07 to 57.33 GiB). The synchronous CUDA memcpy call count fell
from 12,399 to 2,111. These instrumented runs support better overlap
as an explanation. The trace perturbs the host submission schedule,
so use the smaller uninstrumented gain above for throughput.

### Frozen retention threshold on repository excerpts

Keep the threshold of 32 from `eddd6e6` unchanged. The new panel
uses the first 16,384 tokens of four separate inputs from `5b63624`
(C, documentation, Python and CUDA, twice in order). No templated
repetitions or KV reuse. This tests warm expert retention across
workload changes through one prediction, without measuring decode.
Use the same experimental arithmetic as the previous scan test.

On core-1 each directory contains the exact guarded `run.sh` and
`input.sha256`. All five manifests matched. The binaries are
`wide16/layerhost.so` and `ringsan1/nv.so` as before. Prepare a new
directory per arm and use the panel settings from those scripts.

```bash
python3 -B tools/benchmark_small_campaign.py prepare "$MODEL" corpus corpus 16384
export SUITE=corpus PANEL_LENGTH=16384 PANEL_TRACE=1
# Leave SCAN_KEEP_ROWS unset for controls. Set it to 32 for the trial.
bash tools/benchmark_small_campaign.sh tc-panel
# In separate fresh directories, set PANEL_TRACE=0 for timed runs.
for pair in ccap1:cctl1 ckcap1:cktim1 ccap1:creturn1; do
    python3 -B tools/compare_small_tc.py --timing \
        "$RAW/${pair%:*}/dma/panel" "$RAW/${pair#*:}/dma/panel"
done
```

All eight pairs of captured route files and binary logits matched
byte for byte. All 24 timed predictions matched their captures,
including logit hashes and tensor-core picks. All timed prompt storage
read counters were zero. First prompt times exclude initialization.
Rates divide total input tokens by total prefill seconds for each
subset. Unseen covers requests 2–4 and revisit covers 5–8.

| Arm | First s | Unseen tok/s | Revisit tok/s | All warm tok/s | Worst warm s | Mean warm H2D / unused prediction GiB | GPU peaks MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| cctl1 | 30.86 | 1614 | 1663 | 1641 | 10.44 | 194.47 / 3.52 | 89122 / 89314 |
| cktim1 | 30.89 | 1680 | 1719 | 1702 | 9.91 | 195.23 / 5.42 | 90880 / 89312 |
| creturn1 | 30.94 | 1614 | 1565 | 1586 | 11.92 | 194.24 / 3.29 | 90880 / 89312 |

Use the lower 3.7% gain against the first control for planning.
The last CUDA revisit in the return arm was unusually slow during
a period of changing host load. Keeping requests 2–7 across all
three arms gives 1,633 / 1,710 / 1,627 tok/s. Expert payload peaks
were 68.73 / 71.78 GiB on both configurations. Peak host RSS was
about 362.5 GiB including mapped pages. Mean warm eviction handling
summed across devices rose from 0.35–0.37 to 0.82 s. The policy
increased unused traffic and did not improve first use. Retain the
opt-in trial for warm prefill only. One sequence of four inputs
cannot establish a general default for dispatch.

### Disabling expert pinning during mapped prefill

The [overlap analysis](inkling2-small-profiling.md#results-for-the-retained-expert-trial)
found 10.79 seconds of GPU idle time coincident with pinned allocations
on first use. Check whether eliminating those calls improves time through
the first prediction. At `482407b` use the `ranklong1` settings and
libraries, including `SCAN_KEEP_ROWS=32`. To switch from the delayed
pinning control to entirely mapped expert sources use:

```bash
unset PROMPT_PIN_AFTER_MIB
EXPERT_PINNED_MIB=0 LENGTH=21800 REPEAT=7 bash tools/benchmark_small_campaign.sh extended
```

All four runs on core-1 used identical compiled library and model
manifest hashes. The first control comes from the earlier experiment.
Raw directories contain the guarded scripts. Rates are median ± MAD
over six complete prefills after the first request. No KV reuse.

| Arm | First s | Pin time s | First / subsequent process storage GiB | Warm tok/s | Worst warm s | Peak MiB GPU 0 / 1 |
|---|---:|---:|---:|---:|---:|---:|
| ranklong1 | 32.149 | 10.967 | 0 / 0 | 2053 ± 34 | 11.097 | 90868 / 89312 |
| nopin1 | 32.006 | 0 | 15.36 / 0 | 1838 ± 15 | 12.847 | 89116 / 89304 |
| pinback2 | 32.919 | 11.398 | 0 / 0.90 | 1700 ± 139 | 13.987 | 90868 / 89312 |
| nopin2 | 32.282 | 0 | 16.25 / 0 | 1826 ± 10 | 12.895 | 90850 / 89296 |

Both unpinned trials avoided all expert pin allocations. First expert
H2D payload was 283.33 GiB throughout. Warm median uploads were 156.67
GiB with pinning and 155.94 GiB without. Peak RSS including mappings
was 308–309 GiB throughout. All 28 predictions, full logit digests
and tensor-core selection counts matched across corresponding runs.
No swap was observed at prompt boundaries.

The first post-run comparison rejected the change in the nested
delayed-pin setting. Rechecked the completed output (`nopin1/pincheck.ok`)
and verified `(expert_pinned_mib, cache.pin_after_mib)` exactly equals
`(61432, 157696)` or `(0, 0)` as appropriate. All other configuration
fields matched. The dependent `pinback1` stopped before inference.
The corrected comparison ran inline in `nopin2/run.sh`.

Keep the pinned default. Host workload and storage traffic varied,
including memory pressure during the return control. The controls
bracket the warm trial rates. No consistent first-use gain survived
the extra storage reads. A clean test of allocation overhead requires
matching page residency and a quiet host. This experiment provides
no evidence for an improvement in decode or batched generation.

### Revisit next-layer expert prefetch after retention changes

At `aa8e7a6` retry [next-layer staging](inkling2-small-prefill.md#stage-the-next-mxfp8-layer-in-later-attention-windows)
with 16K windows, asynchronous scan uploads, tiled convolution and
`SCAN_KEEP_ROWS=32`. [Maya](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L2337-L2398)
issues next-layer copies after submitting current experts.
Here the second attention window of layers 39–46 is the opportunity
to stage the following layer's known MXFP8 misses. This requires
a prior visit and stable RAM backing. One-window prompts have no
such opportunity.

The warm `partition55/candidate.json` trace exposed 0.749 s of
expert transfers in the first windows of layers 40–47. Sum
`expert_uploads[].exposed_s` where layer ≥ 40 and window = 0.
Even eliminating that interval at no cost yields only 7.5% more
throughput on the 10.780 s trace at fixed surrounding costs.

On core-1 use the `ranklong1` settings. Keep the same 24/24 split,
expert stripes, checkpoint, mapped RAM, delayed pinning, Direct BF16
dense profile, FP16 expert products and FP32 KV. Each raw directory
contains a guarded `run.sh`. Set `PREFETCH_NEXT_MX` to 0, 1, 0
in order. All timed prompts go through their first prediction with
no reused prefix. Warm rates are medians ± MAD over six repetitions.

```bash
LENGTH=21800 REPEAT=7 bash tools/benchmark_small_campaign.sh extended
python3 -B tools/benchmark_small_campaign.py compare-prefill --prefetch-next-mx \
    "$RAW"/{mxra1,mxrb1,mxrc1}/trial/long21800/generation.json
```

| C prompt, 21,800 | First s | Warm tok/s | Worst warm s | Median H2D / early GiB | GPU peaks MiB |
|---|---:|---:|---:|---:|---:|
| mxra1 | 32.603 | 2033 ± 27 | 11.217 | 156.67 / 0 | 90868 / 89312 |
| mxrb1 | 31.797 | 2097 ± 28 | 10.653 | 157.06 / 7.37 | 90868 / 89314 |
| mxrc1 | 31.862 | 2057 ± 33 | 11.062 | 156.67 / 0 | 90868 / 89314 |

The trial moved 6.76–8.17 GiB earlier on every warm request. This
traffic is included in H2D. Median gains were 3.14% and 1.94%, with
paired bootstrap 95% ratio intervals [0.996, 1.048] and [0.984,
1.038]. Both include parity. All 21 predictions, logit digests and
tensor-core pick counts matched. No process storage reads or swap
at the sampled prompt boundaries. First visits had no early uploads.

Repeat on the templated Hungarian library records from `held`.
This family has been used at 16K. The 32K test exercises two full
expert windows at each of 48 layers. It does not measure typical
Hungarian prompts. Use separate checkout directories for each run.

```bash
python3 -B tools/benchmark_small_campaign.py prepare "$MODEL" held held 32768
export SUITE=held LENGTH=32768
# Capture first in mx32cap0 and mx32cap1 with PREFETCH_NEXT_MX=0 and 1.
INKLEBERRY_SMALL_TRACE_PROMPT=1 REPEAT=3 bash tools/benchmark_small_campaign.sh extended
# Then run mx32a, mx32b and mx32c with PREFETCH_NEXT_MX=0, 1 and 0.
INKLEBERRY_SMALL_TRACE_PROMPT=0 REPEAT=7 bash tools/benchmark_small_campaign.sh extended
python3 -B tools/benchmark_small_campaign.py compare-prefill --prefetch-next-mx \
    "$RAW"/{mx32a,mx32b,mx32c}/trial/long32768/generation.json
```

| Hungarian prompt, 32,768 | First s | Warm tok/s | Worst warm s | Median H2D / early GiB | GPU peaks MiB |
|---|---:|---:|---:|---:|---:|
| mx32a | 35.606 | 2263 ± 10 | 14.801 | 159.21 / 0 | 90864 / 89312 |
| mx32b | 35.955 | 2258 ± 3 | 14.538 | 163.73 / 19.13 | 90864 / 89314 |
| mx32c | 35.602 | 2263 ± 11 | 14.811 | 159.21 / 0 | 90864 / 89312 |

First use achieved 911–920 tok/s before any prior expert history.
All 21 timed runs recorded zero process storage reads and no swap
at the sampled boundaries. Peak host RSS including mappings was
310.8 GiB. Each of six captures had identical route packets and
binary logits. `compare_small_tc.capture` checked 12,582,912 expert
selections and 200,058 finite logits per configuration. Greedy
token 60732, full logit digests and tensor-core pick counts matched
the timed runs. This establishes scheduling equivalence within the
experimental profile only.

- Input SHA-256 `959e3a252172a5d528d669221b204b12755e4ac7293cb32af921e769f07b0f32`
- Routes SHA-256 `1db6778d4e58eb2e6bf46fc7e1e5da7a4d71a84b50f8896c4496680b7471cd7c`
- Logits SHA-256 `f2459ba8bb2c79576ddce4cdc6cb745574fe023423cd14ce053bc52a1b214092`

The warm ratio was 0.997 against both controls. Paired bootstrap
95% intervals were [0.9884, 1.0245] and [0.9878, 1.0248].
Median unused predictions rose from 6.20 / 6.25 to 7.36 GiB.
The slowest of six repeats improved by 0.26–0.27 s. This sample
cannot establish tail latency. Leave next-layer staging disabled
by default. Moving more bytes earlier failed to improve throughput
consistently and increased total transfers. The scope ends with the
first predicted token, before any decode or MTP verification.

### Selecting expert GEMM tiles by group size

The [Maya prefill loop](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu#L1485-L1529)
and our experimental path already run two matrix products per
expert group. The question here is whether fixing the cuBLASLt
plan at 128 columns wastes compute on large groups. No precision,
weight, accumulation, cache or scheduling changes are part of this test.

Use the second prompt in `rankns1/ns1/long21800.sqlite`. In
`CUPTI_ACTIVITY_KIND_KERNEL`, join `shortName` to `StringIds.id`,
filter `value='ifn_tc_gather'` and launches contained in that
`ifn_prompt` NVTX range on either GPU. Write ascending `gridX count`
pairs, grouped by gridX. See `ltReplay3/run.sh` under the raw root.
The resulting `sizes` SHA-256 is
`6153a9a2549ffb4d223ea849dfbbf7549b57420505a7a96464c1ef74a72ca445`.

At `3933e13`, replay the 2,288 distinct sizes with synthetic FP16
operands (seed 8543) and FP32 output. Check every element against
the corresponding prefix of the 16,384-row control product. Repeat
on each reserved GPU, with only that device visible. For timing,
replay the full frequencies on GPU 0. Use the existing idle guard.

```bash
/usr/local/cuda-13.5/bin/nvcc -std=c++20 -O3 --Werror all-warnings --fmad=false \
    -arch=sm_120a -lcublasLt test/inkling2_small_gemm_replay.cu -o replay
for gpu in "$GPU0" "$GPU1"; do
    INKLEBERRY_TEST_GPU_UUID=$gpu python3 -B tools/run_cuda_smoke.py \
        /usr/local/cuda-13.5/lib64 ./replay --check < sizes
done
INKLEBERRY_TEST_GPU_UUID=$GPU0 python3 -B tools/run_cuda_smoke.py \
    /usr/local/cuda-13.5/lib64 ./replay < sizes > timings
```

All five plans (128, 512, 1024, 2048 and 4096 columns) matched
bitwise on both cards for both products. Algorithm ID 67 alone
cannot identify the tile. The 128 and 1024 plans selected tiles
15 and 412 respectively, both with stages ID 35, no split-K and
zero workspace. The trial requires these settings and switches
only above 512 rows. This cutoff was chosen on the development trace.

Median CUDA event milliseconds over five passes from
`ltReplay1/timings`. The timing run predates stricter plan checks
and tile reporting. Final check logs are under `ltReplay3`.

| K | Plan columns | 1–64 rows | 65–512 | 513–16,384 |
|---:|---:|---:|---:|---:|
| 4608 | 128 | 508.7 | 698.2 | 1574.4 |
| 4608 | 1024 | 1420.1 | 1092.2 | 1122.6 |
| 2304 | 128 | 283.3 | 369.9 | 840.4 |
| 2304 | 1024 | 737.4 | 569.1 | 588.5 |

Only 4,165 of 27,520 groups exceed 512 rows. They account for
6,001,674 of 8,371,200 selections and 382.3 TFLOP of matrix work
at two operations per multiply-add. The sum of their median times
fell 29.1%, equivalent to 158 → 223 TFLOP/s in isolation. Reusing
synthetic buffers omits unpack, transfers, scatter and inter-device
imbalance. At an even split with no overlap the observed 704 ms
saving would be about 352 ms per request on two GPUs.

For the integrated test at `0f60917`, repeat the 16K expert window
configuration above with `SCAN_KEEP_ROWS=32`, `PREFETCH_YIELD=1`,
`MAPPED_PAGES=1`, `PROMPT_PREFETCH=1` and `PREFETCH_NEXT_MX=0`.
Use `wide16/layerhost.so` throughout. Add only `-DIFN_SMALL_WIDE_LT`
to `dmacap1/build.sh` in the trial. Use separate output directories.

```bash
# Control, trial, control. Set CUDA to the corresponding build.
WIDE_LT="$trial" LENGTH=21800 REPEAT=7 bash tools/benchmark_small_campaign.sh extended
python3 -B tools/benchmark_small_campaign.py compare-prefill --wide-lt \
    "$RAW"/{lta1,ltb1,ltc1}/trial/long21800/generation.json
```

The measured trial binary in `ltcap1` predates the final compile-time
guard. The rebuild in `ltverify1` had a different ELF hash. Host
`.text` matched byte for byte and `cuobjdump -sass` matched after
normalizing anonymous namespace hashes (`GLOBAL__N__[[:xdigit:]]{8}_`).
The common normalized SASS digest was
`f33c3dfab836bd5e07abaa35cdd6e958eda0dbf476e3a7e91b9d8512ec48bfb9`.

For 21,800 C tokens each process starts with empty expert caches.
Every request recomputes the full prompt through the first prediction.
The six repeats in each timing arm reuse expert weights. No prefix
reuse, decode, MTP or concurrent requests. `ltcap0` and `ltcap1`
record three separate route captures each. All six matched byte for
byte, including all 200,058 logits. All 21 untraced predictions were
150497 with matching logit digests and tensor-core selection counts.

| Arm | First s | Warm tok/s ± MAD | Warm median / worst s | GPU peaks MiB |
|---|---:|---:|---:|---:|
| lta1 | 31.800 | 2061 ± 36 | 10.581 / 11.036 | 90868 / 89314 |
| ltb1 | 31.715 | 2082 ± 41 | 10.474 / 10.858 | 90868 / 89312 |
| ltc1 | 31.851 | 2058 ± 32 | 10.592 / 11.044 | 90868 / 89314 |

The trial beat both controls at every corresponding warm position.
Warm median rate ratios were 1.0102 and 1.0113. Paired bootstrap
95% intervals were [1.0076, 1.0212] and [1.0105, 1.0220]. These
describe one prompt and six paired positions. They cannot establish
a general tail latency improvement. Two queued arms initially reached
their prerequisite checks out of order. Both exited before inference.
See `retry.log` in ltb1 and ltc1 for the sequential runs.

First-use expert transfers were 283.33 GiB in every arm, with
59.97 GiB from pinned buffers. Warm median transfers were 156.67 GiB
with 55.92 GiB pinned. No process storage reads or boundary swap
were recorded. The trial spent 10.907 s allocating pinned sources
and recorded 4.974 s of read calls on first use. These timers can
overlap other work. Replays recorded zero for both. The measured
wall improvement of 107–118 ms leaves most of the gap unexplained
by tile choice.

- Route capture SHA-256 `785641f0f687076520f0413c40843ae03bc1780941ca3a45849a5d59a4a9d250`
- Logits SHA-256 `600d8bb3bddb6e217718df0e4c9a8c51439637f5a2d891345487d2f2674a4bf3`

### Peer transfer integrity incident on core-1

On December 15–16, 2026, the 32,768-token Hungarian cross-check
failed. Reject the direct-peer 32K results from this session.
Keep the wide tile policy experimental. The earlier 21,800-token
records agree with prior captured outputs but predate peer sentinels.
Requalify before any promotion.

| Raw run | Transfer path | Observed result |
|---|---|---|
| lt32cap | Wide, direct | Two exact matches followed by token 150220 instead of 60732. All 32,768 routes changed at layer 1 after identical layer 0 selections. |
| lt32ref2 | Original, direct | Seven different route hashes, one identical incorrect logit hash and token 150220 across seven generations. |
| lt32rep | Wide rebuild, direct | Same failure pattern in a new process. |
| ltpeer1 | Standalone CUDA, no weights | Every 32-bit word differed on eight 288 MiB copies, two each per direction and sync/async mode. CUDA calls returned success. |
| ltstandalone | Existing C transport check | 90 KiB staged handoff passed at 13.390 µs mean across 1,000 copies. Direct handoff failed its payload check. |
| ltstg2 | Stage expert traffic only | First difference moved to layer 24, exactly at the separate resident frame transfer. Token 63 all three times. |
| ltstg3 | Stage both, original plan | All three route files and final logits matched mx32cap0 byte for byte. Token 60732. |

The large-copy test seeded each source word with
`index * 215633u + 77 + iteration` and filled the destination
with byte `0x40 + iteration`. The first GPU 0 → 1 word read
`0xbad0fb00` and GPU 1 → 0 retained the destination fill. See
`ltpeer1/check.cu` and `session.log`. Driver 620.70.10 reported
peer reads supported, with both GPUs at 32 GT/s ×16.
The cause below the CUDA copy interface remains undetermined.

Reproduce the smaller transport test on reserved idle devices in
the same physical order as the campaign. Stop on either failure.

```bash
cuda=/usr/local/cuda-13.5
cc -std=c11 -O3 -Wall -Wextra -Werror -I"$cuda/include" \
    test/inkling2_small_cuda_handoff.c -L"$cuda/lib64" \
    -Wl,-rpath,"$cuda/lib64" -lcudart -o handoff
./handoff --staged && ./handoff --p2p
```

At `ad228e7` the summarizer hashes each prompt route file and
compares repetitions by prompt. It rejected lt32ref2 despite
identical logits and accepted ltcap0, ltcap1 and mx32cap0.
At `3c266aa` rebuild the private CUDA attention library. The Small
driver exercises both directions before capture and after each
ordinary generation outside the measured interval. The first
bad direction aborts the run. `ltverifyguard2` detected forward
corruption on the real device. This samples the link at boundaries.
It cannot guarantee integrity between probes. Continue comparing
against independent known-good captures.

For isolation only, `ltstaged1/run.sh` built a synchronous 16 MiB
pinned host bounce buffer in the scratch checkout. `ltstg3/run.sh`
also rebuilt the resident frame library with this transport.
These diagnostic binaries are excluded from all performance
comparisons. No automatic fallback or production transport change.

The corresponding wide-plan isolation build (`ltstg4`) passed
all three 32K captures with both transfers staged. All six staged
captures across the two plans matched the original Hungarian route
and logit hashes above. Keep direct peer qualification suspended
until both directions pass data checks and the pinned traces reproduce.

### Explicit Small transport without peer mapping

On December 16 at `62f5bae` we isolated the copy failure by varying
one CUDA call in fresh processes. core-1 reported driver 620.70.10,
CUDA 13.5 for the build, identity mappings for both IOMMU groups
and peer capability in both directions. No relevant Xid appeared
in the kernel journal for the incident. Capability alone failed
to predict payload integrity.

Use `ltpeer1/check.cu` for direct access. For `ltpeer2/check.cu`
omit only `cudaDeviceEnablePeerAccess(0,0)` on GPU 1. Each process
tests eight 288 MiB copies split evenly between directions and
synchronous and asynchronous APIs. In `ltpeer3` alternate the two
executables twice with fresh CUDA contexts. All 16 copies with
explicit mapping failed every word. All 16 without mapping passed
every word. This isolates an activation condition on this host.
The physical cause and the transport CUDA chooses internally
without mapping remain unknown.

The private Small driver now accepts `--no-peer-access`. This skips
explicit mapping at creation. Both model libraries continue to use
the same CUDA copy calls. Start a fresh process for every arm.
Never retry a failed request in another mode. Both transport
choices require bidirectional payload checks and matching reference
outputs. The independent request pipeline already passes a private
host frame between stages and rejects this option. Mini and the
public provider are unchanged.

Use the earlier Small 16K expert window setup and rebuild both
CUDA libraries from the current sources with the flags in
`np32a/build.sh` and `np32b/build.sh`. Keep `wide16/layerhost.so`
and its frame library. Set CUDA to the corresponding build and
use separate output directories.

```bash
export NO_PEER_ACCESS=1 SUITE=held INKLEBERRY_SMALL_TRACE_PROMPT=1
export PREFETCH_NEXT_MX=0 SCAN_KEEP_ROWS=32 MAPPED_PAGES=1
export PREFETCH_YIELD=1 PROMPT_PREFETCH=1
WIDE_LT="$trial" LENGTH=32768 REPEAT=3 bash tools/benchmark_small_campaign.sh extended
python3 -B tools/benchmark_small_campaign.py summarize "$OUT/long32768/generation.json"
for i in 0 1 2; do
    cmp "$OUT/long32768/prompt-$i.jsonl" "$RAW/mx32cap0/trial/long32768/prompt-0.jsonl"
    cmp "$OUT/long32768/logits-$i.f32" "$RAW/mx32cap0/trial/long32768/logits-0.f32"
done
```

All six Hungarian captures in `np32a` (original) and `np32b` (wide)
matched the original 12,582,912 expert selections and 200,058 final
logits byte for byte. All predicted 60732. These are traced
correctness checks through one prediction. They are excluded from
throughput comparisons.

For temporal verification, set `NO_PEER_ACCESS=1` and repeat the
[short-context test](#short-context-speculation-and-independent-requests).
Rebuild both the greedy control and the verification CUDA library
with the handoff guard. See `npmtp1/run.sh` for the two build
commands and reuse the pinned `qual2/draft.so`. The two greedy
controls and MTP replay each matched all 14 original cases, 896
tokens and every logit digest. MTP committed 882 tokens after
the first predictions over 497 steps, accepting 385 of 490 proposals.
Every proposal, accepted length, correction and discard matched.
This covers short speculative decode and rollback only.

The initial post-run script compared entire blocks, including the
elapsed time of each step, and failed. The corrected comparison
`npmtp1/check-outcomes.sh` requires positive elapsed times and
compares every other block field for equality with `qual2`.
Both built-in greedy comparisons also passed. System memory PSI
full avg10 reached 29.95% during this experiment. Exclude these
timings from performance claims.

For 90 KiB layer handoffs, build the existing standalone C transport
test as above. In `np90`, alternate `./handoff --unmapped` and
`./handoff --staged` five times in fresh processes. Median of five
1,000-copy means was 12.085 µs (12.060–12.178) without mapping and
13.243 µs (13.207–13.294) with explicit host staging. The program
compares the final destination payload after each loop.

In `npdev1` use the 21,800-token development command above with
`NO_PEER_ACCESS=1 WIDE_LT=1 CUDA=$RAW/np32b/nv.so`, tracing off.
All seven runs matched ltb1 on predictions, logit digests and
tensor-core selection counts. The first request took 50.211 s
(434 tok/s) with 61.53 GiB of process storage reads and 283.33 GiB
of expert uploads. The next six recorded zero storage reads and
156.67 GiB median expert uploads. Warm median was 2,048 ± 42 tok/s
(MAD), worst warm time 11.041 s. Peak device usage was 90,868 /
89,312 MiB. The earlier mapped run had zero first-use storage reads,
so these first requests cannot isolate the cost of the transport.

For 16,384-token workload transitions, use the same environment with
`SUITE=held PANEL_LENGTH=16384 PANEL_TRACE=0 NO_PEER_ACCESS=1`.
Run `bash tools/benchmark_small_campaign.sh tc-panel` with
`WIDE_LT=0,1,0` in sequence, selecting the matching library and
new OUT for each call. The exact commands and comparison against
`rankcap1/dma` are in `nppanel1/run.sh`. Inputs are Hungarian, math,
extraction and legal, followed by revisits in that order. Treat
these previously exercised prompts as development data. All 24
predictions, tensor-core selection counts and logit digests matched
the saved captures. No prefix reuse or sampled boundary swap.

| Plan | First tok/s | Three unseen | Four revisits | Pooled warm | Worst warm s | Storage GiB | GPU peaks MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original before | 530 | 1718 | 1866 | 1799 | 9.879 | 20.34 | 90880 / 89314 |
| Wide | 562 | 1963 | 1901 | 1927 | 9.127 | 0 | 89124 / 89310 |
| Original after | 561 | 2004 | 1866 | 1923 | 9.354 | 0 | 90880 / 89310 |

Divide positions by summed prefill seconds for each cohort. Only
the last two arms had zero process storage reads throughout. Wide
improved revisits by 1.9% but lost 2.1% on unseen prompts against
that control. Legal took 8.549 s versus 7.842 s. The warm aggregate
gain of 0.2% is too small to justify a default change. Each arm
contains just one transition of each kind. No tail claim.

In `npbw1` the unmapped 288 MiB isolated probe measured six
transfers per direction and API, checking every destination word
on every run. All 24 passed. Time from copy submission to device
completion, excluding source initialization and readback. Discard
the first sample per cell. Median async rates were 40.95 / 40.88
GiB/s for 0 → 1 and 1 → 0. Sync rates were 40.97 / 40.78 GiB/s.
At that rate the input and partial sum alone for 21,800 positions
(35.93 GiB, both FP32) take about 0.88 s of cumulative transfer time.
This estimate excludes routes, frame handoff and concurrent expert
uploads. It is not additive to wall time.

Retain the explicit unmapped option for guarded experiments on this
machine. Direct mapped operation remains unqualified. The most
important remaining comparisons are first-use storage and allocation
cost versus warm-model fresh prompts, and overlap of expert delivery
with useful work. Revisit the wider tile decision only with repeated
workload transitions under controlled storage conditions.

### Preparing pinned expert sources for the first prompt

At `a14cefa`, the 32K Hungarian control spent 10.985 s in pinned
allocation on its first 36.030 s prefill. Even removing that entire
interval with no downstream cost would yield about 1,308 tok/s on
first use. Warm throughput has a different limit.

Run scripts under the raw root on core-1 with the same reservation
and guards as above. Each directory contains its own `run.sh`.
Use a fresh output directory and preserve relative library paths.

* `pinprobe1` allocated 256 NVFP4 payloads of 17,915,904 bytes each.
  Over five passes, reversing order on alternate passes, median
  allocation times for groups of 1, 8, 32 and 64 were 0.878, 0.727,
  0.880 and 0.899 s. Larger slabs have no consistent advantage.
* Both devices reported zero for `cudaDevAttrHostRegisterReadOnlySupported`.
  Leave the checkpoint mapped privately and avoid registering file pages.
* `regprobe2/read.c` compared 128 payloads (2.136 GiB) from a warmed
  file mapping. Each arm ran five times in rotating order. Median time
  to allocate and fill portable pinned buffers was 0.591 s. Copying
  first into anonymous buffers with `MADV_HUGEPAGE`, then registering,
  took 0.203 s. Both sustained about 53.6 GiB/s on each card tested
  separately. Direct pageable copies sustained about 24.5 GiB/s.
  The probe checked the last transferred payload on each GPU.
  These numbers exclude teardown.

The actual loader needs a stable destination **before** its read workers
submit `preadv`. Test registration before filling at the real pin budget.
Use `np32a`'s library, `NO_PEER_ACCESS=1`, no prefix reuse, three traced
prefills per process. Each first prompt starts with empty expert caches.
The warm columns are two observations, insufficient for a tail estimate.

| Run | Allocation strategy | First s | Owner pin s | Reader wait s | First storage GiB | Warm s | Peak MiB GPU 0 / 1 |
|---|---|---:|---:|---:|---:|---|---|
| np32a | CUDA control | 36.030 | 10.985 | 0.369 | 0 | 14.681 / 15.105 | 90864 / 89314 |
| reg32a | Register, huge pages requested | 37.273 | 11.667 | 0.450 | 0.240 | 15.112 / 14.672 | 90876 / 89310 |
| reg32b | Register, ordinary pages | 34.399 | 8.371 | 0.505 | 1.451 | 14.636 / 14.657 | 90876 / 89312 |
| reg32c | Background CUDA allocation | 38.244 | 4.627 | 2.148 | 0 | 14.681 / 15.175 | 90864 / 89314 |
| reg32d | CUDA control | 36.498 | 10.946 | 0.413 | 0 | 14.675 / 15.154 | 90864 / 89314 |
| reg32e | Register after each expert read | 37.510 | 3.475 | 8.959 | 0 | 14.671 / 14.700 | 90876 / 89312 |

The owner column measures synchronous time inside the allocator. Work
moved to another thread can still delay CUDA submissions or expose
reader waits. Never add these columns to wall time. The huge-page arm
coincided with system memory pressure (full avg10 reached 24.90%)
and read another 0.123 GiB from storage on repeats. Reject it. The
ordinary-page arm improved first time by 4.5–5.8% with different
storage traffic. In `reg32c`, one worker started 2,048 allocations
(34.17 GiB within the pin limit) at the first expert request. The
smaller owner wait masked a slower overall result. Reject this too.

In `reg32e`, each of four readers registered its ordinary-page
destination after filling both banks and before publishing the expert.
Reader waits grew by 8.55 s relative to `reg32d`. Reject this change.
Across `reg32a` through `reg32e`, maximum RSS ranged from 309.6 to
310.7 GiB. Every run passed the before/after transport checks and all
15 prefills matched `mx32cap0` byte for byte on the 12,582,912 expert
selections and 200,058 final logits per prompt. No boundary swap was
observed. These are one-output-token prefill checks. They say nothing
about sustained decode. Leave allocation unchanged. No warm speedup
here justifies adding another buffer owner or changing the CUDA API.

#### How much of the 32K prefill traffic can eviction policy avoid?

On `reg32a`, union the expert IDs across both windows **within each
layer** in `trial/long32768/prompt-0.jsonl`. Split each set by expert
ID parity and multiply by the packed payload size (17,915,904 bytes
before layer 40 and 32,845,824 thereafter). Subtract each device's
observed peak expert bytes from `device-tiers.json` for an optimistic
warm floor at that capacity. This assumes perfect foresight, fixed
placement, unchanged weights and no transfers between expert caches.
Compare with `runs[].prefill_expert_tiers[].expert_upload_bytes` in
`generation.json`.

| GPU | Distinct bytes | Peak expert bytes | Warm floor | Second prefill | Third prefill |
|---|---:|---:|---:|---:|---:|
| 0 | 149,376,835,584 | 69,203,165,184 | 80,173,670,400 | 82,344,480,768 | 84,849,721,344 |
| 1 | 149,896,396,800 | 70,499,082,240 | 79,397,314,560 | 84,778,057,728 | 84,733,267,968 |

Each first-use transfer total matched its distinct bytes exactly.
Even an oracle could eliminate at most 4.5% and 5.9% of the respective
warm uploads at these observed peaks. The configured 74/80 GiB limits
are ceilings. Scratch, weights, sequence state and free-space reserves
also compete for GPU memory. On this prompt, improving overlap or
reducing live scratch has more room than changing eviction order.
This bound applies to prompt scans only. Decode has a different reuse
distance and expert distribution.

### Sending expert inputs while routing on core-1

[Project Maya](https://github.com/mw00/project-maya/blob/ef17e5a72d8a4435b59d478e23581a5132f50cf5/src/ik2/ik2_main.cu)
sends half inputs to its expert peer. The experimental single-component
profile already rounds each activation with `__float22half2_rn` in
`ifn_tc_gather`. Test moving that rounding across the link. Restrict
the experiment to single-component TC for **both** expert formats,
with routing still on the original FP32 inputs. Residual limbs would
need the low component too.

Two isolated builds from `a210eca` on core-1. The raw `run.sh` scripts
contain the temporary source changes, compilation and comparison.
Use the same guarded `np32a` configuration and library flags. Both
use `NO_PEER_ACCESS=1`. No new mapping or larger device workspace.

1. `routeep1` submitted the FP32 expert input copy on the peer stream
   after the owner recorded an input-ready event. The router and its
   host validation can execute during that transfer. Route descriptors
   still wait for validated picks.
2. `routeep2` first packed the rows into idle TC scratch. The peer
   received 16-bit values into its own scratch and expanded them to
   FP32 for the same gather. An event after the copy ordered the
   owner's subsequent scratch reuse. The input payload fell from 27
   to 13.5 GiB across 48 layers at 32,768 positions. At the measured
   40.9 GiB/s link rate, this saves about 330 ms of copy time before
   conversion overhead or overlap. Peer partial sums remain FP32.

| Traced 32K Hungarian | First s | Warm 1 s | Warm 2 s | Warm route s | Warm stage s |
|---|---:|---:|---:|---:|---:|
| np32a control | 36.030 | 14.681 | 15.105 | 0.292 | 6.083 |
| reg32d control | 36.498 | 14.675 | 15.154 | 0.294 | 6.104 |
| routeep1 early FP32 | 36.388 | 14.473 | 14.942 | 0.369 | 5.839 |
| routeep2 early FP16 | 36.290 | 14.317 | 14.780 | 0.327 | 5.705 |

The last two columns average host intervals over the two replays,
summing disjoint layer owners. Initiating the copy is charged to
routing in both trials. The stage includes waiting for the peer.
All processes reported zero storage reads for prefill and exactly
278.720 / 155.692 / 157.934 GiB of expert uploads. Both trials matched
the saved routes and full logits on all three prefills. A 2.4% warm
gain on one traced prompt warrants a separate untraced check.

At 21,800 positions use the development C prompt with tracing off,
`LENGTH=21800 REPEAT=7 NO_PEER_ACCESS=1 WIDE_LT=0`. Run the original
`np32a` library in `route21a`, then use the isolated `routeep2` library
and matching driver in `route21b`. Both matched all seven predictions,
logit digests and TC pick counts from `lta1`. No sampled boundary swap.
Identical expert upload bytes for corresponding passes. Both reached
90,868 / 89,312 MiB on the GPUs.

| Trial | First s | First storage GiB | Warm median ± MAD tok/s | Worst warm s |
|---|---:|---:|---:|---:|
| Original | 33.265 | 0.604 | 1,939 ± 82 | 12.219 |
| Early packed | 32.632 | 0 | 1,967 ± 56 | 11.639 |

All six warm passes had zero process storage reads in both arms.
The 1.5% difference is smaller than either MAD. First-use storage
differs. Keep the existing implementation. These isolated prototypes
borrow scratch and events under exclusive ownership and do not test
cancellation. No evidence for changing the arithmetic of another
profile or for a production speed claim.

### Scalar decode from a striped TC prompt

The 2K+ tok/s figures above measure time through one prediction. They
exclude the cost of switching from expert stripes to layer ownership.
`01703eb` adds an opt-in measurement of that boundary in the private
Small qualification driver. It keeps the actual FP32 KV and convolution
history on each layer owner. The first token uses the experimental
TC path. Subsequent tokens use the existing scalar forward, including
the normal host frame callback across the layer cut. No speculative
tokens, prefix reuse or independent request batching.

Use the same guarded development C inputs, checkpoint receipt, no-peer
mapping option, libraries and environment as `route21a`. In separate
empty OUT directories with tracing disabled:

```bash
LENGTH=2048 TC_OUTPUTS=32 REPEAT=3 bash tools/benchmark_small_campaign.sh extended
LENGTH=8192 TC_OUTPUTS=64 REPEAT=3 bash tools/benchmark_small_campaign.sh extended
```

Set `DECODE_LOCAL_LRU=1` for the candidate. At the start of the first
scalar step, reorder only eviction metadata. On GPU 0 the entries for
layers 24–47 go first, on GPU 1 those for layers 0–23. Preserve relative
recency within each group. Those remote layers cannot produce a local
scalar hit. No extra expert storage, uploads, changes to layer ownership,
or math. The first inter-token interval includes sorting the cache.
The first prediction remains part of TTFT. Decode rate divides the
remaining committed tokens by their summed intervals. Check
`prefill_logits_sha256` for the boundary and `logits_sha256` over the
entire generation. The driver requires one 90 KiB scalar frame per
decode step and checks both transport directions after each generation.

The 2,048-position comparison uses `transdev1` (isolated initial
control with the scalar post callback), `transdev2` (separate
convolution), `transdev3` (policy prototype) and `transdev4` (policy
in `c38c66c`). The 8,192-position reversal uses `trans8a/b/c` with
the same library. All times include any sorting and each phase's
synchronous model work, excluding model initialization and teardown.
Each warm row pools the last two repetitions in that process.
Upload is mean expert GiB per decode phase. ITL percentiles use
nearest ranks over 62 or 126 intervals. These are development
measurements on one C prompt per length.

| Arm | First decode tok/s | Warm prefill tok/s | Warm decode tok/s | Upload | Warm ITL p50 / p95 / p99 ms | GPU peaks MiB |
|---|---:|---:|---:|---:|---|---|
| 2K control | 6.81 | 327.5 | 9.25 | 38.86 | 106 / 134 / 146 | 89132 / 89318 |
| 2K separate convolution | 6.83 | 330.7 | 9.22 | 38.86 | 106 / 134 / 146 | 91026 / 91150 |
| 2K remote first prototype | 7.32 | 325.8 | 12.44 | 21.19 | 80 / 97 / 115 | 91020 / 91150 |
| 2K remote first | 7.32 | 326.0 | 12.44 | 21.19 | 80 / 98 / 115 | 91020 / 89314 |
| 8K control | 6.67 | 973.3 | 7.77 | 67.83 | 126 / 150 / 202 | 89132 / 89318 |
| 8K remote first | 7.32 | 979.1 | 9.69 | 38.18 | 102 / 122 / 145 | 90866 / 89316 |
| 8K control after | 6.91 | 1005.9 | 7.87 | 67.83 | 125 / 148 / 202 | 89130 / 89318 |

The remote-first policy reduced mean warm uploads by 45% and 44%
respectively. The first 8K decode still needed 79.73 GiB versus
94.16 GiB. First-use performance remains a concern. Warm 8K prefill
plus decode averaged 14.87 s versus 16.52 and 16.15 s for the two
controls. Prefill alone was within the range of controls. Sampling
caught higher peak device use in the candidate. Keep the 8 GiB
free-space guard. No process storage reads or sampled boundary swap
were reported. `transdev1` predates the separate decode swap field.

All 12 generations at 2K matched across variants (first logit hash
prefix `c3a9118015d9`, full generation `a0c4f2f89fe3`). All nine at
8K matched (`22f1e25f11b6`, `86f62a604e70`). Compare full hashes,
token arrays and per-device TC dispatch counts in the per-run JSON,
including the earlier `first_digest` name in `transdev1`. No
independent model-quality or speculative verification conclusion.
The prompt and decode profiles differ. Keep remote-first opt-in
pending fresh workloads. The 2K control used the same C excerpt
generator and checkpoint as 8K.


### One-query attention after a long prompt

The original scalar kernel serializes the maximum, exponentials and
denominator on channel 0 of each head. It also recomputes each
normalized weight per output channel. `c8a840a` reuses the existing
parallel maximum and exponentials with the same causal FP32 denominator
order and a single division per score. Above 8,192 positions, reuse
the tiled key loads and grouped value path as well. A single query
cannot enter the 64-query fused path. Require contiguous long-prompt
KV. Paired lanes retain the original dispatch. The original build
and Mini remain unchanged.

On GPU 0 the `attstep1` scratch fixture used the same deterministic
inputs and resets for all arms. Three warm-ups and twelve timed
CUDA-event samples per cell. Medians in microseconds per layer.
Every timed output matched the original scalar bytes.

| Global end | Original before | Parallel softmax | Prompt path | Original after |
|---:|---:|---:|---:|---:|
| 4,096 | 1113 | 432 | 422 | 1112 |
| 8,192 | 2216 | 848 | 831 | 2216 |
| 8,193 | 2220 | 850 | 522 | 2219 |
| 16,384 | 7804 | 2142 | 1896 | 7804 |
| 21,800 | 10675 | 2878 | 2590 | 10673 |
| 32,768 | 16619 | 4838 | 4489 | 16633 |

Sliding heads at 21,800 took 287 / 119 / 90 / 287 µs. Multiplying
the isolated difference by 40 local and eight global layers gives
about 73 ms per token at this length. This is a sensitivity estimate.
Actual clock rates, KV strides, input distributions and cache state
differ in the model.

For the reproducible single-query comparison, add
`-DIFN_SMALL_DECODE_TILE -DIFN_SMALL_BENCH_SINGLE_QUERY` to the
`np32a` CUDA flags, compile `test/inkling2_small_attention_bench.cu`
and `cuda/kernels_gemv.cu` as an executable with the same link flags.
See `attstep2/operator.sh`. Run `./att` then
`compute-sanitizer --tool memcheck --error-exitcode 19 ./att`.
All 28 cases passed on core-1, including 8,192/8,193, uneven ends
and 32,768. Zero reported memory errors in that fixture.

For actual generations rebuild `np32a` with only
`-DIFN_SMALL_DECODE_TILE` added. Use the same command as the preceding
section with `DECODE_LOCAL_LRU=1 TC_OUTPUTS=64 REPEAT=3`. Both 8K C
arms use `LENGTH=8192`. For Hungarian use `SUITE=held LENGTH=21800`
with the first 21,800 positions of the 32K Hungarian file. This
excerpt was previously used for routing checks. The first attempted
Hungarian script (`trans21ctrl`) stopped before inference because it
looked for an earlier 8K receipt under the wrong length. Corrected
scripts are in the raw directories below.

Each row covers one first request and two full prompt repeats.
Prefill includes the first prediction. Decode counts 63 subsequent
steps per request. Warm rates pool both repeats and the percentiles
use nearest rank across 126 intervals. Uploads count only the
decode expert payload, averaged across warm requests.

| Run | First prefill tok/s | First decode tok/s | Warm prefill tok/s | Warm decode tok/s | Warm ITL p50/95/99 ms | Warm upload GiB | Peak MiB GPU 0 / 1 |
|---|---:|---:|---:|---:|---|---:|---|
| 8K C original `trans8b` | 301.3 | 7.32 | 979.1 | 9.69 | 102 / 122 / 145 | 38.18 | 90866 / 89316 |
| 8K C tiled `trans8tile` | 302.9 | 10.19 | 986.6 | 15.41 | 63 / 84 / 107 | 38.18 | 89130 / 89312 |
| 21.8K HU original `trans21a` | 684.9 | 5.49 | 1766.5 | 6.82 | 144 / 164 / 195 | 26.31 | 92750 / 94274 |
| 21.8K HU tiled `trans21b` | 682.4 | 9.57 | 1758.0 | 14.69 | 65 / 86 / 117 | 26.31 | 92752 / 94274 |

The tiled continuation improves warm decode by 59% and 115%.
The warm Hungarian request averaged 16.69 s including prefill,
down from 21.58 s. First use still took 38.53 s. All three
64-token outputs per arm matched the corresponding control,
including prompt and generation logit hashes and TC pick counts.
Hungarian hash prefixes were `5f9ffcca3937` and `380b947bcd42`.
No process storage reads or boundary swap observed. Keep the
experimental build for further tests. These are two repeated
inputs, with no evidence yet on MTP, mixed workloads or paired
decode for this combination.

### Memory at the next prompt

The 8 GiB reserve applies at expert allocation. It does not cover
future frame allocations. In `trans21b/trial/gpu.csv` at 01:01:33.296
and 01:01:51.310 CET both devices briefly exceed that target at the
start of the second and third prompts. GPU 1 rises from 89,094 to
94,274 MiB, leaving 3,613 MiB. GPU 0 rises by 3,648 MiB.
[`ifn_small_frames_create`](../../experimental/small/cuda/inkling2_small_resident.cuh)
requests 3,646 and 5,179 MiB respectively for 21,800 rows, depths
5 and 9 and a 16,384-row scratch tile. The prompt frees the frames
before scalar continuation, allowing the expert cache to grow into
that space. Sampling every 500 ms can miss these excursions.

A scratch control (`trans21cap2/run.sh`) temporarily limited each
cache's byte budget to its resident expert bytes at the end of
prefill and restored the original budgets after scalar generation.
`trans21cap1` failed a script anchor check before inference. The
corrected run matched all three control token sequences, both logit
hashes and dispatch counts. Warm decode reached 14.40 tok/s with
29.23 GiB of uploads per request and 68 / 88 / 102 ms intervals.
Warm prefill reached 1,735 tok/s. GPU 1 peaked at 89,312 MiB but
GPU 0 still reached 91,294 MiB at 01:04:18.516. Reject this as
a reserve guarantee. Account for all outstanding allocations before
admitting another prompt, including temporary buffers beyond frames.
No cap change retained in the driver.

### Which GPU should execute a decode expert?

[Maya dispatches experts on both devices](inkling2-small-competitive-assessment.md#what-still-differs-after-porting-the-expert-arithmetic).
We tested the traffic implications of keeping Small's prefill
ownership through decode. The replay in `2b08609` uses each device's
ordered resident keys immediately before scalar continuation and the
actual 48 × 8 expert choices per step. Each run starts from its own
measured snapshot. The warm snapshots reflect **earlier layer-local
decode**. This measures a policy switch at the boundary. Sustained
striping could produce a different distribution.

Repeat the preceding tiled runs with
`INKLEBERRY_SMALL_TRACE_CONTINUATION=1` and replace the timing
summary with `python3 -B tools/replay_small_continuation.py trial/long21800`
(or `trial/long8192`). Raw scripts, private traces and generation
reports on core-1 are under `eptrace21c` and `eptrace8b`. Use the
committed replay on the generation directory to obtain all three
policies. The scripts used the earlier stripe-only analysis and
checked output parity. No tokens or trace data are committed.

* Measured is the sum of actual expert payload bytes on both cards.
  The replay checks each card against the generation counters.
* All simulations fix each LRU budget at its post-prompt occupancy.
  The live decoder can use space released by the prompt. The
  difference between measured and local estimates shows the scale
  of this and other allocator effects.
* Local moves remote layers to the eviction front and fills on the
  layer owner. Stripe retains even/odd ownership without reordering.
  Peer hits uses the same eviction order as local and delegates only
  if the local card misses and the other already holds the weights.
* Exchange counts one 4,608-element FP32 input per delegated layer
  and one FP32 output per delegated expert to preserve ordered sums.
  This is a payload estimate excluding metadata and synchronization.

| Input and run | Measured GiB | Local GiB | Stripe GiB | Peer hits GiB | Stripe exchange MiB | Peer hits exchange MiB |
|---|---:|---:|---:|---:|---:|---:|
| C 8K first | 79.73 | 80.29 | 48.85 | 50.10 | 263.3 | 170.1 |
| C repeat 1 | 37.52 | 41.60 | 72.86 | 38.44 | 263.3 | 6.9 |
| C repeat 2 | 38.84 | 41.97 | 69.05 | 39.77 | 263.3 | 4.2 |
| Hungarian 21.8K first | 70.48 | 70.84 | 40.13 | 41.62 | 269.5 | 178.0 |
| Hungarian repeat 1 | 24.60 | 29.01 | 53.94 | 26.34 | 269.5 | 13.7 |
| Hungarian repeat 2 | 28.02 | 31.21 | 49.64 | 30.18 | 269.5 | 9.1 |

Across 63 steps per continuation, the observed route, projection
and fused post callbacks plus scalar fallback consumed 4.284 of
6.175 s and 3.831 of 6.516 s on first use. Warm shares were
4.468 of 8.221 s (54%) and 3.240 of 8.580 s (38%). These include
host waits and instrumentation. They do not measure pure GPU work.
Even removing these callbacks entirely at unchanged remaining
times would cap warm decode at about 33.6 and 23.6 tok/s.

The peer-hit policy reduced modeled first-use uploads by 38% and
41% versus equal-budget local, with 6% lower warm traffic in both
cases. On first use it required 2,264 and 2,287 remote layer calls
out of 3,024. Latency per call matters even with small payloads.
On warm inputs it delegated only 94–290 layers. Test that policy
before replacing the layer split. Keep the local control. No live
throughput, repeated policy feedback or numerical claim for either
alternative follows from replay.

All six captures matched control tokens, prompt and generation
logit hashes and prompt TC counts. Earlier `eptrace21a` shadowed a
RAM counter in diagnostic code. `eptrace21b` and `eptrace8a` omitted
scalar fallback transfers, detected by per-device reconciliation.
Discarded all three. The corrected captures include every fallback.
133 Small tests and the repository audit passed. Both cards returned
to idle with the initial service state unchanged.

### Live selective peer decode on core-1

The experiment in `57aedc3` tests the peer-hit policy above. On
mixed routes the layer owner launches local resident work and
delegates resident misses to the other card. The peer uses the
original host input and existing single-row FP32 projection kernels.
It copies individual 18 KiB results into the original output slots
and drains its stream before local refill. All eight contributions
are summed on the owner in the original order. All-hit and all-miss
routes retain their existing handling. The experiment reuses prompt
storage. No additional expert pools, changed weights, new public
API, Mini or MTP changes.

Use `peerd1/build.sh`, the `trans8tile` build plus
`-DIFN_SMALL_DECODE_PEER`. Shared library SHA-256
`f7c8247510567f3c73034ce8a61182bf1a6cd6b4b920d0d7bd0db3e700f7af3d`.
Use the tiled 64-output commands above with that CUDA library and
`DECODE_PEER=1` or `DECODE_PEER=0` for the same-binary control.
Keep `NO_PEER_ACCESS=1` for both. It disables explicit mapping and
retains checked CUDA copies. Run scripts include exact paths and
the idle-device guard. All runs used both cards exclusively under
the campaign lock. Each arm started in a fresh process, with three
requests and no prefix reuse.

The table reports time through the first token, useful decode rate
and ITL for the remaining steps, expert payload uploaded during
decode, and total measured time including prefill. Repeats pool
the last two runs for throughput and latency percentiles and use
per-request means for seconds and GiB. First requests include
building the expert cache and exclude process initialization.

| Input / condition | TTFT s | Decode tok/s | ITL p50/95/99 ms | Upload GiB | Total s |
|---|---:|---:|---|---:|---:|
| C 8K first, local | 26.67 | 10.17 | 89/156/247 | 79.73 | 32.86 |
| C 8K first, peer | 26.67 | 13.68 | 72/87/104 | 47.27 | 31.28 |
| C 8K repeats, local | 8.30 | 15.41 | 63/84/107 | 38.18 | 12.39 |
| C 8K repeats, peer | 7.29 | 14.34 | 66/104/144 | 41.79 | 11.68 |
| Hungarian 21.8K first, local | 31.91 | 9.66 | 92/163/271 | 70.48 | 38.44 |
| Hungarian 21.8K first, peer | 31.86 | 12.90 | 77/93/119 | 35.92 | 36.75 |
| Hungarian 21.8K repeats, local | 12.36 | 14.69 | 65/86/117 | 26.31 | 16.65 |
| Hungarian 21.8K repeats, peer | 11.24 | 13.64 | 72/92/133 | 29.23 | 15.86 |

The 8K candidate (`peerd8a`) and 21.8K candidate (`peerd21a`)
each preceded their same-binary controls (`peerd8ctrl` and
`peerd21ctrl`). The earlier local tiled runs exhibit the same trend.
All 12 generations matched their respective earlier control token
arrays, first and full logit digests and prompt TC selection counts.
No observed process storage reads or boundary swap. Peak sampled
VRAM on GPUs 0/1 changed from 89,128/89,316 to 91,538/92,116 MiB
for C and from 92,750/94,274 to 92,758/94,288 MiB for Hungarian.
The workspace reserve issue above remains open.

Unlike replay, each live continuation influences the next prompt.
The number of remote expert rows in the first C repeat was 2,873
versus the replay's 252. The first Hungarian repeat used 5,752
versus 489. Warm prefill benefited from **fewer** uploads in both
workloads, averaging 171.86 vs 194.84 GiB for C and 174.98 vs
205.28 GiB for Hungarian. Warm decode moved in the opposite direction
and p95 intervals increased. With 64 outputs total request time
still decreased by 5.7% and 4.7% on repeats. The experiment covers
two prompts. Use independent inputs and longer generations before
any general recommendation.

Recheck using `968822c` from the repository root, with `RAW`
pointing at the campaign directory on core-1.

```sh
python3 tools/benchmark_small_campaign.py compare-peer \
    "$RAW/peerd8ctrl/trial/long8192/generation.json" \
    "$RAW/peerd8a/trial/long8192/generation.json"
python3 tools/benchmark_small_campaign.py compare-peer \
    "$RAW/peerd21ctrl/trial/long21800/generation.json" \
    "$RAW/peerd21a/trial/long21800/generation.json"
```

#### Longer continuation on the same C prompt

Change only `TC_OUTPUTS=512` from the 8K steps above. The control
preceded the peer run. Run the same `compare-peer` command with
`peerd512ctrl` and `peerd512b`. Both completed all three requests
of 512 tokens each. The 64-token prefix matched the short control
and every full sequence, prompt and generation logit digest and
TC selection count matched between arms (generation digest prefix
`334f4600e5ad`).

| Condition | TTFT s | Decode tok/s | ITL p50/95/99 ms | Upload GiB | Total s |
|---|---:|---:|---|---:|---:|
| First, local | 26.75 | 17.08 | 53/97/138 | 211.64 | 56.66 |
| First, peer | 26.74 | 17.17 | 56/78/87 | 176.58 | 56.51 |
| Repeats, local | 8.59 | 18.41 | 53/72/82 | 168.11 | 36.35 |
| Repeats, peer | 7.78 | 18.19 | 53/75/101 | 168.46 | 35.87 |

On first use the first 63 decode steps accelerated from 10.17
to 13.56 tok/s. The next 448 slowed from 18.89 to 17.83 tok/s.
The peer arm delegated 54,792 expert rows in 18,366 layer calls
on that request. This points to testing whether repeated remote
access should trigger local admission. A fixed token cutoff would
need independent qualification. The first local decode also reported
16,297,984 process storage read bytes versus zero for the peer arm.
There was no measured swap at phase boundaries. Peak sampled GPU
usage rose from 90,872/89,312 to 91,558/92,122 MiB.

**Decision:** retain the opt-in experiment. Do not select it by
default. The full 512-output differences in wall time are small
enough to need additional independent samples, and warm tail
latency regressed. Neither profile is a speculative or paired run.
The 134 Small tests, 62 refill tests, shell syntax and audit checks
passed. Full-model CUDA sanitizers remain outstanding for peer
execution. The new path is confined to the Small qualification
driver and build. After the runs both cards were idle with 2/26 MiB
used, metrics active and the previously inactive inference service
unchanged.

### Single-query attention with staged FP32 products

See the [Nsight attribution and fixture sweep](inkling2-small-profiling.md#single-query-value-distribution).
Commit `6fd8303` adds an opt-in Small CUDA version 2. Repeat the
local `peerd21ctrl` and `peerd512ctrl` runs above with the
`products2` build and peer delegation off. Use the same host
library, inputs, checkpoint and flags. No prefix reuse. The only
change in the generation metadata apart from per-run observations
is `decode_attention` moving from `contiguous-query-tile-v1` to
`contiguous-query-tile-v2`. Exact scripts and JSON are in
`prod21hu` and `prod512c` under the campaign root.

| Input / output | Arm | First decode tok/s | Warm decode tok/s | Warm ITL p50/95/99 ms | Warm prefill tok/s | Warm total s |
|---|---|---:|---:|---|---:|---:|
| 21,800 Hungarian / 64 | v1 | 9.66 | 14.69 | 65/86/117 | 1763 | 16.65 |
| 21,800 Hungarian / 64 | v2 | 11.81 | 20.31 | 46/67/98 | 1766 | 15.44 |
| 8,192 C / 512 | v1 | 17.08 | 18.41 | 53/72/82 | 954 | 36.35 |
| 8,192 C / 512 | v2 | 20.40 | 22.29 | 43/62/72 | 954 | 31.51 |

Each arm used a fresh process. Warm rates pool two full prompt
repeats. Times through first prediction for v2 were 31.905 /
12.235 / 12.451 s for Hungarian and 26.746 / 8.682 / 8.495 s
for C. Decode intervals summed to 5.336 / 3.043 / 3.160 and
25.052 / 22.927 / 22.926 s respectively. Count only the 63
or 511 steps after the first token. The warm improvements of
38% and 21% save roughly 18.8 and 9.5 ms per token.

All six v2 generations matched v1 exactly for token arrays,
first and full logit digests, tensor-core dispatch counts and
per-device decode expert upload bytes. No observed process storage
reads or swap changes in v2. First C control decode reported
16,297,984 bytes of process reads. The Hungarian sampled peaks
stayed at 92,750 / 94,274 MiB, and C changed from 90,872 / 89,312
to 91,568 / 92,120 MiB. The kernel uses 8 KiB per block on-chip,
with no additional persistent buffers. The temporary reserve issue
remains. Retain v2 for further testing. No claim for paired,
speculative, Mini, server or untested workload performance.

### Fixed-budget layer cut replay

A 24/24 split gives equal layer counts and very unequal transfer
volumes in [sustained decode](inkling2-small-profiling.md#scalar-decode-gaps-and-bf16-projections).
Test whether moving layers to the first card alone avoids reloading
experts. Run the following in a fresh campaign directory. Raw outputs
are in `localcuts1` on core-1. Each row gives the modeled sum of
expert uploads in GiB at each cut. The default cut reproduced the
previous local replay on all six traces.

```sh
for path in peercost512a/trial/long8192 eptrace21c/trial/long21800
do
  python3 -B tools/replay_small_continuation.py "../$path" --local-cut 24 25 26 27 28 29 30
done
```

| Request | 24 | 25 | 26 | 27 | 28 | 29 | 30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| C 511 steps, first | 229.14 | 220.10 | 215.01 | 219.24 | 218.92 | 220.42 | 229.44 |
| C repeat 1 | 205.62 | 200.54 | 195.40 | 203.27 | 204.12 | 206.76 | 331.27 |
| C repeat 2 | 194.02 | 190.61 | 187.51 | 191.53 | 193.66 | 197.20 | 323.03 |
| Hungarian 63 steps, first | 70.84 | 71.41 | 71.88 | 73.05 | 73.73 | 74.50 | 75.58 |
| Hungarian repeat 1 | 29.01 | 28.02 | 26.26 | 24.91 | 29.51 | 34.16 | 38.90 |
| Hungarian repeat 2 | 31.21 | 30.71 | 29.73 | 28.74 | 33.33 | 37.94 | 42.33 |

Keep 24/24 for now. Moving two layers cuts repeat C bytes by 4.2%
pooled, yet raises first Hungarian traffic. Moving six increases
repeat C traffic by 64%. No cut in this sweep consistently addresses
the bottleneck. This model fixes each device's post-prompt occupancy,
initial keys and actual expert choices. It changes only local eviction
priority and expert ownership. It cannot predict timing, KV, dense
placement costs, reallocation headroom or the next prompt's residency.
Measured bytes always reconcile against the recorded 24/24 split.

[Maya's two-device single-token scheduler](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ik2/ik2_main.cu#L11849-L11932)
partitions each layer's experts, starts remote work first, processes
hits while misses copy and returns rows in pick order for combination.
The key opportunity is concurrent expert **computation**, including
resident experts. Delegating only local misses that hit on the peer
does little once the local cache fills. Keep this distinction in a
future controlled test. The earlier parity replay already shows why
blindly striping every expert can sacrifice too much locality.

### Scalar decode controls after staged attention

The [callback trace](inkling2-small-profiling.md#scalar-decode-gaps-and-bf16-projections)
identified two bounded experiments. Each changes one factor from
the `prod512c` and `prod21hu` controls above, using their original
three-run commands and CUDA v2 product kernel. Controls were recorded
earlier, so small changes may include timing noise. No prefix reuse,
no paired or MTP results.

* Softcap. [Maya's argmax path](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ik2/ik2_main.cu#L3612-L3635)
  can return just the selected ID. Small qualification hashes every
  post-softcap FP32 logit and resolves ties in order. Preserve this
  check and divide the independent scalar tanhf calls across the
  existing bounded OpenMP team. Add `-DIFN_SMALL_PARALLEL_SOFTCAP`
  to the `wide16/host.sh` parallel rows build and set HOST to its
  layerhost.so. Raw directories are `soft1b` and `soft2`. The first
  build attempt in `soft1` stopped before inference because the
  shell expanded an unset ORIGIN. Preserve literal `$ORIGIN` for ld.
* Slot search. To reduce allocator churn in mixed-format refills,
  set each cache's existing `slot_window` to 16 immediately after
  `prefer_decode_layers`, then back to 1 after the decode loop.
  This scratch-only change in `slot16d1/run.sh` and `slot16hu/run.sh`
  never changes prompt scan policy. Do not combine the regular
  `--slot-window` CLI option with prompt scan.

| Input / output | Arm | First decode tok/s | Warm decode tok/s | Warm ITL p50/95/99 ms | Warm decode uploads GiB/request | Peak MiB GPU 0/1 |
|---|---|---:|---:|---|---:|---|
| C 8192 / 512 | Control | 20.40 | 22.29 | 43/62/72 | 168.11 | 91568/92120 |
| | Softcap | 20.86 | 22.72 | 42/61/71 | 168.11 | 90872/89312 |
| | Slot search | 20.90 | 22.95 | 42/60/71 | 168.97 | 91562/92132 |
| Hungarian 21800 / 64 | Control | 11.81 | 20.31 | 46/67/98 | 26.31 | 92750/94274 |
| | Softcap | 11.97 | 20.75 | 45/66/100 | 26.31 | 92750/94274 |
| | Slot search | 11.80 | 20.39 | 46/67/100 | 26.33 | 92764/94274 |

All 12 experimental runs matched control tokens, first and full
logit hashes and prompt tensor-core counts. Softcap also matched
per-device decode upload bytes exactly. No measured process storage
reads or swap changes. No change in allocated GPU buffers for
softcap. Peak differences reflect sampling and allocation timing.
Keep parallel softcap opt-in. The 1.9–2.2% warm gains do not
justify a default change. The slot experiment raises traffic and
the Hungarian improvement is below 0.5%, so retain ordinary LRU.
Hungarian first TTFT was 32.758 s with softcap and 31.907 s with
slot search. Neither is evidence of improved prefill.

### Demand ranking on the solo continuation

The [striped pair replay](inkling2-small-streaming.md#prompt-demand-as-a-decode-eviction-signal--16-december)
suggested testing the same prompt ranking on the original single
request. The solo experiment first orders slots by prompt demand,
then preserves that order within each half when it moves off-stage
layers to the eviction front. Both operations are timed inside the
first decode interval. No expert moves between devices.

Use `prod512c/run.sh` with `DECODE_LOCAL_LRU=ranked` in place of
`DECODE_LOCAL_LRU=1` for the same C 8,192 input and 512 predictions.
The candidate script in `ranksolo1` checks all three runs against
`prod512c`, including identical settings except for the eviction
policy, first and full logits, TC picks, tokens and zero process swap.
Both used the same staged-attention CUDA binary. This is a historical
control comparison, with two warm repetitions per process.

| Policy | First decode s | Warm decode s | Warm tok/s | ITL p50 / p95 / p99 ms | Warm decode uploads GiB |
|---|---:|---|---:|---|---|
| Off-stage first | 25.052 | 22.927 / 22.926 | 22.29 | 43.08 / 61.91 / 72.26 | 167.70 / 168.52 |
| Prompt rank within stage | 24.970 | 22.359 / 22.348 | 22.86 | 42.34 / 58.79 / 70.37 | 158.38 / 159.13 |

Warm prefill rates were 953.87 and 955.08 tok/s. The longest warm
interval increased from 136.38 to 141.49 ms. Sampled peaks on GPU 0 /
1 were 91,568 / 92,120 and 89,132 / 89,310 MiB. The candidate recorded
17,195,008 process storage bytes in the first decode. Neither arm
recorded storage reads in warm decode. The 2.6% warm rate increase
and 5.6% traffic reduction warrant retaining the qualification switch.
Leave ordinary solo LRU as the default. No MTP was used here.

A fixed-capacity replay of hit protection alone on `eptrace8b` and
`eptrace21c` showed no change in upload bytes over the short
continuations (`stripehist1/solo.py`). Keep hit protection separate
from the solo experiment.

## Solo scratch and decode residency · 16 December

The first long solo test used the same 16K expert workspace for every
length. On a prompt of 8,192 rows, both 8K and 16K run one expert
window per layer. Can we recover decode capacity without splitting a
single window? Replaying the three 511-step routes from
`peercost512a` with local LRU and 1,536 MiB more space per GPU
projected 11.53 / 11.43 / 10.68 GiB fewer uploads. That model used
different initial eviction order and fixed budgets. It does not
predict elapsed time.

On core-1, `ranksolo8k1/run.sh` repeats `ranksolo1` with
`IFN_SMALL_PASS_8K` replacing `IFN_SMALL_PASS_16K` in the matching host
and CUDA builds. The smaller build also uses narrow grid indexing.
Keep the same 8 GiB reserve per card, demand ranking, 24/24 decode,
original checkpoint, TC profile, FP32 history and no prefix reuse.
Both use `NO_PEER_ACCESS=1` and `DECODE_PEER=0`. Reproduce with the
[ranked solo setup](#demand-ranking-on-the-solo-continuation)
and `LENGTH=8192 REPEAT=3 TC_OUTPUTS=512 DECODE_LOCAL_LRU=ranked bash tools/benchmark_small_campaign.sh extended`.
Raw generation files are under each run's `trial/long8192`.

| C prompt, 512 outputs | 16K control | 8K |
|---|---:|---:|
| First prefill / decode s | 25.996 / 24.970 | 25.942 / 24.051 |
| Warm prefill tok/s | 955.08 | 968.05 |
| Warm decode s | 22.359 / 22.348 | 21.548 / 21.570 |
| Warm decode tok/s | 22.86 | 23.70 |
| Warm output/s including prefill | 16.55 | 17.05 |
| Warm ITL p50 / p95 / p99 ms | 42.34 / 58.79 / 70.37 | 40.97 / 56.36 / 66.75 |
| Warm decode uploads GiB | 158.38 / 159.13 | 147.65 / 149.53 |
| Sampled peak GPU 0 / 1 MiB | 89132 / 89310 | 89134 / 89312 |

All three runs matched every generated token, prompt and continuation
logit digests and TC pick counts. Neither process swapped. The first
control recorded 17,195,008 storage bytes. Both warm arms recorded zero.
The warm rates pool two repeats after the first generation, counting
511 intervals per repeat. Warm decode upload volume fell 6.4% and
throughput rose 3.7% at essentially unchanged peak allocation. First
maximum gap increased from 246.06 to 251.52 ms. Keep 8K as a short
prompt benchmark option. These separate processes with a historical
control do not establish a general launch policy for longer prompts.

## Parallel clipping for a single attention row · 16 December

The [8K trace](inkling2-small-profiling.md#accounting-for-solo-time-outside-expert-dispatch--16-december)
found 1.195 ms per token in a one-block clip launch repeated 48 times.
`IFN_SMALL_DECODE_CLIP` adds a version 3 continuation option on top
of version 2. Each query head and its relative vector have separate
blocks. Each thread multiplies its channel by a BF16 weight and
stores its squared product in shared memory. One thread adds those
squares in channel order, then the block applies the same scale.
The two barriers include threads outside the 16-channel relative
vector. The existing path still handles multi-row calls. A single
row at a prompt tail can take the new path.

### Qualification

On core-1 with CUDA 13.5, add `-DIFN_SMALL_DECODE_CLIP` to
`products2/operator.sh` (single-query fixture) and
`ranksolo8k1/build.sh` (8K library). Retain `--fmad=false`.
The first scalar build is `clipone1/nv.so`, SHA-256
`cc93acd1e774bd7e3cac95318eb982f1f4080f35c2f7ce6c93360995813bbb3e`.
Raw commands are in the campaign's `clipone1`, `clipchecks1` and
`clipchecks2` directories.

```sh
compute-sanitizer --tool memcheck --error-exitcode 19 ./att
for mode in synccheck racecheck; do
    compute-sanitizer --tool "$mode" --kernel-name kns=ifn_small_clip_one \
        --error-exitcode 19 ./att || exit 1
done
```

All 28 local and global cases matched scalar attention bitwise,
including 8192/8193 and 32768 positions. The expanded fixture also
compared the clipped vectors directly at 1024, 8192, 8193 and 32768,
including zero norm and amplified inputs. Memcheck passed. The first
synccheck invocation used an unsupported filter spelling and the
dependent `clipb1` run stopped before inference. With the corrected
filter both synccheck and racecheck passed on the expanded binary.
Measured median µs for one complete attention call, 12 samples per
case after three warmups (`clipone1`).

| Positions | v2 before | v3 | v2 after |
|---|---:|---:|---:|
| Local 8192 | 53.2 | 33.8 | 54.3 |
| Global 8192 | 221.2 | 201.7 | 221.2 |
| Global 21800 | 693.7 | 670.2 | 693.2 |
| Global 32768 | 1637.4 | 1613.3 | 1636.4 |

### C 8192 / 512 screen

Repeat `ranksolo8k1` with only the new CUDA binary (`cliprank1`).
Across the first and both warm requests, all 512 predictions,
first and full FP32 logit hashes, TC pick counts and each GPU's
decode upload bytes matched. No recorded storage reads or swap.
Each rate pools the two warm repeats. Controls ran earlier.

| Measure | v2 | v3 |
|---|---:|---:|
| First prefill / decode s | 25.942 / 24.051 | 25.954 / 23.666 |
| Warm decode s | 21.548 / 21.570 | 20.954 / 20.978 |
| Warm decode tok/s | 23.70 | 24.37 |
| Warm prefill tok/s | 968.05 | 969.48 |
| Output/s including prompt | 17.05 | 17.41 |
| ITL p50 / p95 / p99 ms | 40.97 / 56.36 / 66.75 | 39.84 / 55.17 / 65.64 |
| Sampled peak GPU 0 / 1 MiB | 89134 / 89312 | 90688 / 91268 |

Observed 2.8% higher decode throughput. One sample per GPU in the
candidate exceeded the control peak. The next highest samples were
89,132 / 89,310 MiB. Expert payload high water marks matched exactly
(78,743,384,064 and 81,024,675,840 bytes). The kernel adds 516 bytes
of static shared memory per block and no persistent buffers. Sampling
does not establish the cause of the higher peak.

### Hungarian 8192 / 128 reversal

On the separate Hungarian input, `cliphu1/run.sh` used the same
8K reservation and ranked local eviction. From the campaign root
use the same launch environment as `cliprank1` with `SUITE=held`,
`REPEAT=7`, `LENGTH=8192`, `TC_OUTPUTS=128`. Use the 8K
`pairwindow8k1/layerhost.so` in all three processes. Run
`bash tools/benchmark_small_campaign.sh extended` in order with
`CUDA` pointing to `ranksolo8k1/nv.so`, `clipone1/nv.so` and
`ranksolo8k1/nv.so` and separate OUT paths. Binary hashes and
full argument vectors are in each arm's `hashes` and `long8192.cmd`.
From the maintained checkout, run

```bash
python3 -B tools/benchmark_small_campaign.py compare-decode-clip \
  "$RAW"/cliphu1/{before,candidate,after}/long8192/generation.json
```

| Measure | v2 before | v3 | v2 after |
|---|---:|---:|---:|
| First prefill tok/s | 322.21 | 317.51 | 323.14 |
| First decode tok/s | 16.89 | 17.35 | 16.91 |
| Warm decode median [range] | 25.56 [24.94–26.52] | 26.29 [25.70–27.40] | 25.59 [24.97–26.57] |
| Warm prefill median tok/s | 1045.60 | 1045.35 | 1045.70 |
| Warm median output/s including prompt | 10.00 | 10.11 | 10.00 |
| Warm ITL p50 / p95 / p99 ms | 37.35 / 54.10 / 66.82 | 36.24 / 52.67 / 65.94 | 37.22 / 53.86 / 66.70 |
| Sampled peak GPU 0 / 1 MiB | 90678 / 91270 | 90692 / 91270 | 90696 / 91270 |

All 21 requests produced 128 outputs and matched on tokens, full
and first logit hashes and prompt pick counts. Corresponding per-GPU
decode uploads were identical. No warm process storage reads or
sampled swap. The six warm samples per arm each count 127 intervals.
Paired bootstrap of median decode rates by repeat index gives +2.86%
[+2.47%, +3.20%] versus before and +2.75% [+2.01%, +3.07%] versus
after (95%, 10,000 resamples). These intervals describe repeated
runs of this one prompt. First prefill was 1.5–1.7% slower. Warm
prefill changed by less than 0.04%. Retain the opt-in v3 path for
Small qualification. No default changes. See also the
[two-history screen](inkling2-small-batching.md#single-row-clipping-with-two-independent-histories--16-december).

### First-use allocation versus GPU work at 21,800 positions · 16 December

On core-1, `d0b1c92`, test whether a smaller pinned pool improves
first-use prefill when the host page cache is already warm. Use the
original checkpoint, experimental single-component tensor-core profile,
FP32 KV, 24/24 split and striped experts. The C prompt traverses two
windows per layer (16,384 and 5,416). Each new process starts with
empty expert caches. Two repeats reuse expert residency, with no prefix
reuse. Time to the first prediction excludes process and device setup.

| Trial | Pin limit MiB | First s | Pin allocator s | First tok/s | Replay s | Replay tok/s | Peak GPU MiB |
|---|---:|---:|---:|---:|---|---|---|
| fresh218b | 61432 | 31.597 | 10.969 | 690 | 10.580 / 10.476 | 2060 / 2081 | 90868 / 89312 |
| fresh218pin16 | 16384 | 25.200 | 3.041 | 865 | 11.183 / 11.288 | 1949 / 1931 | 90866 / 89312 |
| fresh218ret | 61432 | 31.680 | 11.007 | 688 | 10.565 / 10.504 | 2063 / 2075 | 90868 / 89314 |

All three processes uploaded 283.325 GiB of expert data initially.
Of this, 59.970 GiB was pinned in the controls and 15.985 GiB in
the trial. Replay uploads increased from 149.802 / 151.435 GiB to
153.618 / 154.761 GiB. Maximum process RSS was 323,501,492 KiB.
Zero measured process storage reads and zero boundary swap in all
nine runs. A smaller pinned pool changes which experts stay resident
as well as allocation time. The 7.93 s allocator reduction yielded
6.40 s less first-use wall time against the initial control.

**Trace.** A separate Nsight Systems process at the control setting
recorded these mutually exclusive wall seconds across both GPUs.

| Request | Kernels only | Copies only | Both | Neither | Wall |
|---|---:|---:|---:|---:|---:|
| First | 6.200 | 9.150 | 1.980 | 14.504 | 31.834 |
| Replay | 5.252 | 1.372 | 2.690 | 1.681 | 10.995 |

Of the first request's idle time, 10.863 s coincided exclusively
with CUDA host allocation. Expert transfers without an active kernel
occupied 8.421 s initially and 1.259 s on replay. Within these
intervals, 8.333 and 1.124 s respectively had no pending or running
kernel launch. Do not add these subsets to the table. The first
request spent 8.180 s running kernels on at least one device versus
7.942 s on replay. Most of the extra time is outside compute.
Even perfect overlap at this replay kernel schedule yields about
2,745 tok/s. Closing the remaining gap to Maya's published range
also needs less kernel time or more concurrent GPU work.

**Reproduction.** Under the core-1 campaign root
`campaign-1797288641400`, each trial retains its guarded `run.sh`,
input commands, hashes, GPU samples and output. Use the same
`wide16/layerhost.so`, `np32a/nv.so`, `NO_PEER_ACCESS=1`,
`SCAN_KEEP_ROWS=32`, `PROMPT_PIN_AFTER_MIB=157696`,
`LENGTH=21800 REPEAT=3 TC_OUTPUTS=1` and the table's
`EXPERT_PINNED_MIB`. Run `bash tools/benchmark_small_campaign.sh extended`.
In the control also run `profile-extended` with its own output directory.
Use the updated analysis tools from this commit on the saved trace.

```bash
cd "$RAW/fresh218b"
python3 -B "$SRC/tools/analyze_small_long.py" --tc profile-extended/long21800.sqlite extended/long21800 >ns2.json
python3 -B "$SRC/tools/analyze_small_submit.py" profile-extended/long21800.sqlite >submit.json
```

The initial `fresh218a` preflight stopped because a continuation-only
decode tile was loaded for one prediction. The corrected control
completed inference and export, then the original direct-peer analyzer
rejected the transfer count. Reanalysis validated both physical legs
by CUDA call, payload, order and GPU ownership across 96 expert
callbacks per prompt. Logical peer traffic was 40,654,732,800 bytes
per prompt. Durations use the physical timeline. All eleven predictions,
selection counts and full logit digests matched
`600d8bb3bddb6e217718df0e4c9a8c51439637f5a2d891345487d2f2674a4bf3`.

**Decision.** Keep the current default for persistent execution.
The 16 GiB setting improved first-use rate by 25% but slowed replay
throughput by about 6%. Two replays give no reliable tail estimate.
The next scheduling experiment should measure whether ready experts
can run while outstanding groups transfer. Preserve deterministic
combination order. This test covers prefill through one prediction only.

### Split attention tile, 8K solo continuation · 16 December

On `rtx-85b4`, `4af15f1`, raw `dense512solo/run.sh` and
`{control,candidate}/long8192/generation.json` in the
[direct trace campaign](inkling2-small-prefill.md#split-direct-products-independent-routing-check--16-december).
The control uses `clipb2/nv.so` and `pairwindow8k1/layerhost.so`.
The candidate uses `dense512pair/{nv.so,layerhost.so}`. Both supply
the pair kernels but run one request at a time. Use separate OUT
directories with the archived environment and GPU guards.

```bash
NO_PEER_ACCESS=1 DECODE_PEER=0 DECODE_LOCAL_LRU=ranked SUITE=dev \
  LENGTH=8192 REPEAT=3 TC_OUTPUTS=512 bash tools/benchmark_small_campaign.sh extended
```

| C prompt | Control 128/128 | Split 512/128 |
|---|---:|---:|
| First prefill / decode s | 25.947 / 23.650 | 25.583 / 23.344 |
| Repeat prefill tok/s | 968.53 | 969.34 |
| Repeat decode tok/s | 24.35 | 24.37 |
| Repeat output incl. prefill tok/s | 17.39 | 17.40 |
| Repeat ITL p50 / p95 / p99 ms | 39.92 / 54.78 / 65.29 | 39.90 / 55.86 / 65.14 |
| Repeat decode upload MiB/transition | 299.64 | 300.38 |
| Sampled peak MiB per GPU | 89,128 / 89,314 | 90,700 / 91,248 |

Both arms matched the original `ranksolo8k1` tokens, prompt and
continuation logit digests and TC counts on every run. Zero process
storage reads and zero recorded prompt swap. Rates pool two repeats
of the same C input after first use, with 511 decode transitions
per run. At this length the observed differences are below 0.1%
for both throughput measures. Retain the split as experimental.
The 21.8K improvement does not generalize to this workload.
[Independent pairs](inkling2-small-batching.md#split-direct-products-with-two-independent-requests--16-december)
also matched. The existing 128-position MTP fixture cannot exercise
a 512-row prompt tile. This trial supplies no MTP evidence.

### Small draft context reuse (mtpctx1)

Hypothesis: consecutive speculative steps repeat the five draft layers'
context projections for every committed position. Keep the unrotated
FP32 keys and values for complete eight-row tiles. Reproject partial
tiles to preserve the original launch shape, overwrite all speculative
suffixes and repeat normalization and RoPE. The verifier owns the
append-only tap array. A different array, non-increasing length or
failed step invalidates reuse. The cache adds 5.3125 MiB on GPU 0.
This is a short-context draft experiment independent of the four-component
NVFP4 prompt profile. It does not extend the 128-position verifier.

Use the short-context build command above for draft.so and the two
unmapped target libraries from npmtp1. The raw campaign directory is
`mtpctx1/verify`. Run with fresh OUT in the guarded environment.

```bash
HOST=$PWD/../layerhost.so CONTROL=$PWD/../npmtp1/fp-tile-linked.so \
  CUDA=$PWD/../npmtp1/nv.so DRAFT=$PWD/draft.so NO_PEER_ACCESS=1 \
  SUITE=held MTP_DRAFT_REUSE=1 OUT=$PWD/verify bash tools/benchmark_small_campaign.sh mtp
```

The two MTP arms matched the original npmtp1 run on all 896 tokens,
target logit digests and 497 block dispositions including every rejected
proposal. Both accepted 385/490 proposals. The stricter proposal comparator
was replayed after capture. Rates below use six warm observations per
prompt, 63 useful transitions each. Proposal time excludes target-only
tails. Individual proposal p95 pools the six warm runs.

| Prompt | Projected context rows per run | Median total proposal ms | Proposal p95 ms | Decode tok/s, uncached → cached (ranges) |
|---|---:|---:|---:|---|
| Hungarian | 3465 → 249 | 396.7 → 299.0 | 11.76 → 8.19 | 18.95 (18.76–18.99) → 19.45 (19.40–19.46) |
| Math | 3011 → 243 | 335.3 → 250.0 | 11.66 → 8.11 | 28.34 (28.28–28.39) → 29.60 (29.51–29.64) |

Row counts follow from the observed accepted lengths and tile rule.
They count positions processed per layer. The five layers also project
the eight draft positions each step. These p95s measure proposal calls
only. The harness does not capture streaming latency. Sampled GPU peaks
through the MTP arms were 89,148 / 89,108 MiB. Cache state, background
I/O and fixed arm order limit timing attribution.

Both greedy controls matched every output and logit digest. The
same-library control after MTP measured 23.03 and 27.94 tok/s
respectively. Keep reuse optional. Hungarian still loses to greedy
with 14 rejected proposals per request, while math benefits from
31 of 32 proposals accepted. Rejection cost remains material.

The separate `mtpctxcheck1` replay compared the archived uncached
draft library with the new cached one. All 38 calls matched every
byte of the five layer observations and raw logits, and every proposal
ID. CUDA memcheck reported zero errors. The test tiles two real target
tap captures to exercise boundaries through 128, repeated and shortened
histories and a new array. This qualifies cache behavior, without
establishing long-context model quality.

```bash
guard /usr/local/cuda-13.5/bin/compute-sanitizer --tool memcheck --error-exitcode 7 \
  python3 -B test/inkling2_small_draft_reuse.py "$MODEL" "$VERIFIED" \
  ../../../mtp-prefix.hg76i4/live-2 ../qual2/draft.so ../mtpctx1/draft.so
```

### Parallel keys inside Small draft attention

On core-1, `draftprof1` replayed the positions and anchors of
`mtpctx1/verify/mtp/verification.json` run index 2 five times with
one proposal per draft call and context reuse. Each pass started
at position 64. Input taps are the first live-2 prompt repeated to
fill 128 slots. This isolates execution cost and cannot test acceptance.
The five attention calls per proposal accounted for 1.038 ms of the
7.570 ms mean interval between first and last kernels (total span
divided by 190 proposals). Eliminating them entirely would save at
most 13.7% of that span with other costs fixed.

The old kernel assigned one warp per head, with a 136-float private
score array per thread. The new block uses four warps for disjoint
keys and a single 544-byte shared array. Each dot keeps the same
warp sum. The softmax denominator and value accumulation still visit
positions in order. All eight draft rows retain mutual attention.
No change to the target, checkpoint representation or Mini kernels.

Rebuild draft.so as above. In the archived profile directories use
`guard nsys profile --trace=cuda --sample=none --cpuctxsw=none --export=sqlite -o trace python3 -B replay.py`
with a fresh output name and PYTHONPATH=test. Verify the loaded
library paths in each replay. The traces include startup copies,
excluded from the kernel interval. To reproduce the device times
in microseconds per proposal from each trace.sqlite:

```sql
SELECT s.value, COUNT(*), SUM(k.end-k.start)/190000.0
FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
GROUP BY s.value;
```

| Replay | Attention launches | Attention µs | All kernels µs | Span µs |
|---|---:|---:|---:|---:|
| draftprof1, one warp | 950 | 1038 | 5918 | 7570 |
| draftprof2, four warps | 950 | 272 | 5133 | 6957 |

The equivalent replay saved 766 µs in attention. Launch count stayed
at 20,965 across the five passes. The full span dropped 8.1%.
Afterward, BF16 projections alone accounted for about 4.57 ms per
proposal. The vocabulary projection averaged 1.121 ms for a
200,058 × 4,608 BF16 matrix, or 1.64 TB/s of logical weights.
This estimate does not measure physical DRAM traffic.

`mtpctx2` repeated the mtpctx1 campaign using draftprof2/draft.so
with the same Python embedding expansion. Compare the cached arms.
Both matched the archived target tokens, logit digests and complete
proposal dispositions. For six warm requests per prompt:

| Prompt | Total proposal ms, median | Proposal p95 ms | Useful decode tok/s, median | New range |
|---|---:|---:|---:|---:|
| Hungarian | 299.0 → 268.7 | 8.19 → 7.21 | 19.45 → 19.70 | 19.48–19.72 |
| Math | 250.0 → 227.4 | 8.11 → 7.27 | 29.60 → 29.54 | 29.45–29.58 |

The cached processes reported 65,695,304 and 89,900,184 filesystem
input units respectively (GNU time), zero swap and unchanged sampled
peaks of 89,148 / 89,108 MiB through these arms. One uncached Hungarian
decode took 4.245 s. The per-process counters cannot attribute that
outlier to a specific cause. Retain the attention change for the
consistent reduction in proposal cost. No broad decode speedup claim.

Both greedy controls matched all 14 cases. Repeating the direct
draft replay with `--tool racecheck` against qual2/draft.so produced
38 exact calls and zero hazards, errors or warnings. The four-warp
library SHA-256 is
`e5d34993057f63d1f9126e822e381e00e82914e985991314f5f06cafea14ad22`.

### Anchor embedding expansion in the verifier

In draftprof2, the median interval between the last device-to-host
logits copy and the next mix kernel was 1.612 ms. This includes
host processing and other transfers. The Python harness used a loop
over 4,608 BF16 words per anchor. A strided memoryview copy into
the high halves of zeroed FP32 words preserves all 65,536 bit
patterns. The buffer size is unchanged. This improvement applies
only to the qualification harness.

In draftprof3, run `guard python3 -B replay.py` with PYTHONPATH=test.
The replay loaded both Python adapters against the same draftprof2
library and alternated which ran first. All 266 matched calls agreed
on hidden states, raw scores and tokens. Excluding one warmup pair,
the median total for 38 proposals fell from 246.65 to 228.69 ms.
The comparison of returned arrays ran outside each timed interval.

In mtpctx3, `bash cached.sh mtp` reran only the cached arm with
the mtpctx2 archived controls. To reproduce independently run the
full mtpctx1 recipe with the four-warp draft library. The 14 new
requests matched both greedy controls and all archived draft
dispositions. Sampled peaks were 89,136 / 89,108 MiB.

| Prompt | Total proposal ms, median | Proposal p95 ms | Useful decode tok/s, median | New range |
|---|---:|---:|---:|---:|
| Hungarian | 268.7 → 242.3 | 7.21 → 6.56 | 19.70 → 19.85 | 19.78–19.89 |
| Math | 227.4 → 204.2 | 7.27 → 6.51 | 29.54 → 30.07 | 30.00–30.16 |

Keep the copy. The two changes together improved draft time by
about 19% versus cached mtpctx1. Hungarian remains slower than
same-library greedy (23.03 tok/s), while math is faster (27.92
tok/s greedy). No change to default decoding.

### Wider FP16 plans at 22,016 expert rows · 16 December 2026

Does the earlier 16K crossover survive the larger window? This is
a control for the Small experiments. Four-component NVFP4 uses
different operands and plans. Keep the two measurements separate.

On core-1, use the replay commands above with
`-DIFN_SMALL_PASS_22016`. Build the two-column input from the
second `ifn_prompt` range of flash512ns/extended/long21800.sqlite.
Count launches of `ifn_tc_gather` by gridX on both GPUs and sort by
ascending gridX. See lt22screen/run.sh and sizes (SHA-256
`99b6deb34b48e32558d2e9443b332a2c691639ab5543e1acf7017068577ce3d0`).
On the English prompt, 4,131 of 14,666 groups exceeded 512 rows,
accounting for 7,320,760 of 8,371,200 selections (87.5% rounded).
All five plans produced bitwise identical synthetic projection
outputs for both K dimensions and all 2,550 observed row counts
on each GPU. Maximum group size was 21,117.

GPU 0 replay, sum of five-pass median CUDA event milliseconds
per bucket and projection, using the observed frequencies.

| Plan columns | Up and down through 512 rows | Above 512 rows |
|---:|---:|---:|
| 128 | 838 | 2,945 |
| 512 | 953 | 2,167 |
| 1,024 | 1,728 | 2,048 |
| 2,048 | 1,775 | 2,039 |
| 4,096 | 1,777 | 2,044 |

Keep the existing 128 / 1,024 crossover for this trial. The larger
groups save 30.5% of isolated product time. Doubling the wider plan
again would save under 0.5% on those groups. Neither projection
replay includes weight preparation, cache misses or interleaved DMA.

For full-model timing on the same host, start with the flash512qual
build and add `-DIFN_SMALL_WIDE_LT` only for the middle process.
Use `WIDE_LT=0`, then 1, then 0, with `NO_PEER_ACCESS=1 TC_TURNOVER=solo
LENGTH=21800 REPEAT=7 TC_OUTPUTS=1` and the extended campaign.
See wide22scale/run.sh. The control library was 8a7850d4c107,
the wider one bc91facf37cf and the host 2c1ac6dc7d38.
Peak memory is sampled across the entire process.

| Arm | First s | Six fresh tok/s | Median / worst s | Mean upload GiB | GPU peaks MiB |
|---|---:|---:|---:|---:|---:|
| Fixed before | 30.04 | 2,264 | 9.53 / 10.09 | 179.74 | 89,124 / 89,314 |
| Wider | 29.94 | 2,292 | 9.53 / 10.11 | 179.40 | 90,872 / 89,310 |
| Fixed after | 30.03 | 2,249 | 9.68 / 10.32 | 179.56 | 90,872 / 89,310 |

All 21 first predictions, final logit digests and per-GPU selection
counts matched flash512qual. Zero sampled swap and zero process
storage reads during the six changing prompts in each arm. The
wider plan won four of six prompts versus the first process and
all six versus the last. Pooled gains of 1.2% and 1.9% are small.
Keep the wider plan optional. One process per arm gives limited
evidence of repeatability.

The separate wide22trace/capture run also matched win22build/one
byte for byte for each of the three 21,800-token C route files and
FP32 logit files. Use the same candidate with `TC_TURNOVER=0 REPEAT=3
INKLEBERRY_SMALL_TRACE_PROMPT=1` for this check.

### Small MTP with device-side token selection · 2026-12-16

On core-1, the cached one-proposal draft copied five hidden tensors and
the entire FP32 score vector back to the CPU. The opt-in device reduction
returns just the earliest maximum ID, reducing these copies from 1,537,512
bytes to four per proposal. One extra integer lives in draft scratch.
A nonfinite score anywhere fails the proposal. The full capture path
remains available for numerical checks. The target verifier still uses
two successive positions from one request.

Run the regular campaign with the held prompts, draft and control
libraries configured as in mtpctx3, using a fresh OUT directory.

```sh
SUITE=held MTP_DRAFT_REUSE=1 MTP_TOKEN_ONLY=1 NO_PEER_ACCESS=1 \
    bash tools/benchmark_small_campaign.sh mtp
```

The measured run used fresh cached arms and archived greedy and
uncached controls from mtpctx2. Both greedy comparisons passed.
Each arm alternated two 64-token prompts seven times, generating
64 tokens each. Medians exclude each prompt's first encounter.
Useful decode counts 63 tokens per run after the first prediction.

| Held prompt | Draft ms per run, capture → ID | Proposal p95 ms | Useful tok/s, capture → ID | ID range | Same target greedy tok/s |
|---|---:|---:|---:|---:|---:|
| Hungarian | 242.09 → 212.02 | 6.56 → 5.80 | 19.756 → 20.069 | 19.992–20.108 | 23.033 |
| Math | 203.44 → 180.29 | 6.48 → 5.80 | 30.287 → 30.409 | 30.315–30.500 | 27.922 |

All 896 generated tokens, target logit digests and 490 proposal
decisions matched, including 385 accepts and 105 discarded rows.
Hungarian accepted 24/38 proposals per run and math 31/32. The
verifier dominates total time. Keep this option experimental.
The small end-to-end gains (1.6% and 0.4%) come from one process
per arm with different filesystem input counts. Across the two arms
sampled GPU peaks reached 89,136 and 89,108 MiB and host RSS reached
208,481,976 KiB. No swaps were recorded.

Raw evidence under core-1
`/data/scratch/ifn-small-cuda-expert.w5A5zpgX/profile-src/campaign-1797288641400`
uses parent 4ccc7e6 plus this change.

- `draftChoice2/replay.py` alternated control order on fixed taps.
  All 266 IDs agreed. Six warm 38-proposal totals had medians
  237.27 ms and 205.70 ms. Draft library SHA-256
  `33c342305bb006e6469ffbe6acdefdf02bf087daa5b8295afd0df76ec8560bb2`.
- `mtpchoiceQual/run.sh` checked 38 proposals with full capture
  and ID-only replay against the uncached implementation. Compute
  Sanitizer memcheck passed on replay. The standalone picker passed
  memcheck and racecheck for ties, nonfinite scores and recovery.
- `mtpchoice1/run.sh`, `verify/mtp_token.json` and `check-after.json`
  record the live comparisons. The second greedy check ran separately
  and is now part of the campaign script.

### What width-two verification costs by disposition

The grouped verifier now records elapsed target evaluation and
disposition/commit (including the committed logit digest), plus
each device's expert upload delta per block. The comparison matches
that block to the greedy steps for exactly the tokens committed.
For example, a correction pays for two evaluated rows and competes
with one greedy step. The three timed intervals share no wall time.
Payload counters are independent of timing and must reconcile per GPU.

Core-1 campaign directory `mtpblock1/run.sh` used parent 1633379
with these counters. Only the token arm ran again. Use the same
campaign command above or replay the recorded breakdown from this
checkout with R pointing at mtpblock1/verify.

```sh
python3 -B tools/benchmark_small_campaign.py compare-mtp \
    "$R/greedy_after/generation.json" "$R/mtp_token/verification.json" \
    --captured "$R/mtp_cached/verification.json"
```

All 14 runs matched predictions, logit digests and proposal
dispositions. Median totals in milliseconds over six warm runs per
prompt are independently rounded. Each row covers all blocks of that
kind in one 63-token decode. MTP includes proposal, target and commit.

| Prompt | Blocks | Committed tokens | Greedy ms | MTP ms | MTP expert MiB |
|---|---:|---:|---:|---:|---:|
| Hungarian accepted | 24 | 48 | 2,021 | 1,847 | 13,805 |
| Hungarian corrected | 14 | 14 | 664 | 1,253 | 11,559 |
| Hungarian budget tail | 1 | 1 | 50 | 55 | 470 |
| Math accepted | 31 | 62 | 2,221 | 1,997 | 10,289 |
| Math corrected | 1 | 1 | 36 | 69 | 467 |

Hungarian spent 2,923 ms evaluating targets, 211 ms proposing and
21 ms committing. Math spent 1,867 / 179 / 21 ms respectively.
Unattributed time was below 1 ms on both median runs. The Hungarian
corrections cost 586–591 ms above the matched greedy steps in every
warm run. Even a free draft would leave target evaluation alone
above the greedy budget. At these observed per-block costs a win
needs roughly 85% acceptance on Hungarian or 82% on math, ignoring
the tail. Those thresholds depend on routing and cache state.
A changed schedule needs a fresh measurement because a discarded
row can also affect subsequent expert residency.

#### Rejected experiment · pause four steps after two corrections

The Hungarian trace contained eight consecutive corrections. Test a
request-local pause to avoid paying for a second row in low-acceptance
regions. Under core-1 campaign directory `mtpback1`, `run.sh` applies
the temporary patch to 656d4f5. After two consecutive corrections it
resets the streak and runs four ordinary one-row target evaluations
through the verifier, then resumes speculation. An accepted proposal
resets the streak. No prompt or token identities enter the decision.
The harness checks independent greedy logits on every request.
Run `PYTHONPATH=tools python3 -B inspect_run.py` there to check
both controls, the pause schedule and all 518 block dispositions.
All 896 tokens and committed logit digests agreed. Compare with
mtpblock1 under the same two held prompts and warm-up rules.

| Prompt | Fixed MTP tok/s | Pause tok/s [range] | Greedy tok/s | Expert GiB fixed → pause | Block p95 ms fixed → pause |
|---|---:|---:|---:|---:|---:|
| Hungarian | 19.96 | 21.25 [20.66, 21.38] | 23.03 | 25.23 → 23.54 | 111.6 → 117.0 |
| Math | 30.48 | 30.17 [28.87, 30.31] | 27.92 | 10.50 → 10.45 | 90.8 → 89.6 |

Block p95 is nearest rank across all warm proposal + target + commit
intervals, including single rows. A block can deliver two tokens.
Hungarian went from 24/38 to 21/29 accepted and ran 12 extra
single-row steps. Math never triggered the pause. The different
preceding Hungarian decode still changed math expert residency.
Peak sampled VRAM stayed at 89,136 / 89,108 MiB and max RSS was
208,478,096 / 207,199,296 KiB for the two processes. Neither swapped.
Different filesystem input counts and one process per arm limit
attribution. Reject the pause for integration. It recovered some
Hungarian throughput but failed to beat greedy, and the block tail
worsened. The next useful target is reducing the cost of processing
two rows together on the same committed histories.

### Group the two temporal target rows for Small MTP

The original width-two verifier already batches attention and the
head. Its expert dispatch runs one row at a time. Reuse the prompt
router, expert staging, projection and post-convolution callback for
exactly two consecutive positions of one request. Preserve both
head outputs and the existing explicit commit. A final one-row bonus
still follows the original verifier. No changes to the draft, CUDA
kernels, independent request pairing, Mini or public ABI.

Build the campaign host with the current test sources and the same
layerhost.sh flags. The CUDA and draft libraries are unchanged from
mtpblock1. Run with the previous campaign environment and fresh OUT.

```sh
SUITE=held MTP_DRAFT_REUSE=1 MTP_TOKEN_ONLY=1 MTP_GROUPED=1 \
    NO_PEER_ACCESS=1 bash tools/benchmark_small_campaign.sh mtp
```

Core-1 campaign root, parent 33baf7b plus this change. The first
scratch setup (mtpgroup1) failed before compilation due to quoting.
The corrected pilot (mtpgroup2) reached 21.60 / 32.48 tok/s versus
19.96 / 30.48 in mtpblock1. A separate experiment (mtpstage1)
tried the fused scalar decode callback. CUDA rejected it during
expert projection. In ifn_small_cuda_mlp_post, a count-one callback
requires attention through position + 1. Both rows of attention
have already advanced the cursor to position + 2. Reject this
schedule and retain the position check. Both original and scalar
paths already support resident expert work during missing-weight
staging.

The integration run mtpgroupQual/run.sh built host
`9ddb0a9c87343dab638ff49315711979e89fa20033367be7d35ff5dfb8f5f94b`.
It ran separate and grouped arms with that same host, reusing
archived greedy controls from mtpctx2 and draft controls from
mtpctx2 and mtpchoice1. Each arm alternated the same two prompts
seven times with 64 input and 64 output tokens. Rates count the
63 committed tokens after the first prediction. Ranges cover six
warm runs. Block p95 uses the same nearest-rank definition as above.

| Prompt | Separate tok/s | Grouped tok/s | Gain | Target ms | Block p95 ms | Greedy tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Hungarian | 20.15 [20.11–20.19] | 21.71 [21.65–21.76] | 7.8% | 2,895 → 2,670 | 109.6 → 101.5 | 23.03 |
| Math | 30.33 [29.24–30.41] | 33.13 [33.06–33.22] | 9.2% | 1,876 → 1,702 | 90.6 → 84.9 | 27.92 |

The 14 requests matched both greedy controls on all 896 tokens
and committed logit digests. All 490 proposals, 385 accepts and 105
discards agreed. The per-device expert upload bytes were identical
for every one of the 497 blocks. Warm payloads remained 25.23 and
10.50 GiB per decode. The improvement comes with the same traffic.
Peak sampled GPU use across both arms was 89,136 / 89,108 MiB.
Peak RSS was 208,480,208 / 208,481,848 KiB with zero swaps.
Filesystem input counts differed (1,503,880 / 28,781,592).
One process per arm, fixed order and just two distinct prompts
limit generalization. See verify/mtp_grouped_after.json and
verify/mtp_token_after.json. Keep the new path opt-in, especially
since Hungarian still trails greedy.

The host fixture checks a rejected second row followed by replay,
both softcapped scores, tap agreement with scalar execution, invalid
widths, undersized scratch, a pending commit and a failed second
stage. Its 128-row workspace assertion correctly failed against the
1,024-row performance build. Rebuild without IFN_SMALL_WIDE_PROMPT
as in fixture.sh for this test. It passed normally and with ASan
and UBSan (sanitize.sh, Python process leak checking disabled).
The sanitizer run covered the host schedule only.

### Wider speculative verification on Small · 16 December 2026

The 64-input, 64-output trial stops before the shortest ordinary
128-input, 128-output turnover case can exercise a draft. Can cached
context projections and grouped expert verification still save time
at twice that budget, including when the draft makes mistakes?

Use `-DIFN_SMALL_DRAFT_256` for the C qualification host and CUDA draft
only. The shared capacity covers tapped states, projected keys and
values, attention scores and the eight extra candidate positions.
Rotated keys share scratch with the later MLP expansion. At 256
positions they require 264 × 1,024 floats, exceeding the previous
8 × 18,432 buffer. Size that field for the larger use. Compared with
the short build, the draft adds 31.5 MiB for taps and mixed states,
1 MiB for temporary K/V, 0.47 MiB for the shared field and 5 MiB for
the five persistent K/V pairs. The default stays at 128. No change
to Mini, public headers, the target arithmetic or the CUDA rewind
limit of 1,024 positions. This remains a short FP32 verification
exercise, separate from four-component NVFP4 prompt execution.

The first wider run (mtp256a) paired a larger draft with an older
128-position host and failed at target commit. Reject either mismatched
capacity before running the extended trial. Both negative launches
returned argument errors. The host now tests both lengths through
their final positions, including rejection, replay and over-capacity
failure. mtp256host ran the 128-row workspace fixture at both context
sizes with and without ASan/UBSan, disabling Python leak checks. All
four passed. In mtp256mem, 38 short calls matched the original draft
and 62 extended calls matched recomputation byte for byte for five
layer observations, raw logits and proposals. CUDA memcheck reported
zero errors on the extended replay. It uses tiled reference taps for
boundary coverage. The complete model runs below use real target taps.

Reproduce with mtp256b/build.sh and host.sh under the campaign raw root.
Use the same held or corpus inputs as the corresponding run.sh with a
fresh OUT. Host a708686d8221, draft 1c5fafaea686, control d43ba5678457
and target 9400a83d3c37. The corpus comes from cktim1/input.sha256.
Use unmapped peer transfers throughout.

```bash
MTP_LENGTH=128 MTP_DRAFT_REUSE=1 MTP_TOKEN_ONLY=1 MTP_GROUPED=1 \
    NO_PEER_ACCESS=1 SUITE=held bash tools/benchmark_small_campaign.sh mtp
# Repeat with SUITE=corpus and a fresh output directory.
guard /usr/local/cuda-13.5/bin/compute-sanitizer --tool memcheck --error-exitcode 7 \
    python3 -B test/inkling2_small_draft_reuse.py "$MODEL" "$VERIFIED" \
    ../../../mtp-prefix.hg76i4/live-2 "$DRAFT" "$DRAFT" --extended
```

Each panel alternates two independent prompts seven times, without
prefix reuse. Report median useful decode tokens/s across six warm
samples per prompt, excluding the first prediction. Two temporal rows
belong to one request. A successful proposal and bonus can commit
at most two outputs per verification. Even with perfect predictions
127 transitions require 64 target steps, before charging draft cost.
Use verify/mtp_grouped_after.json to compare against the same-library
greedy run, with verify/mtp_grouped.json as the other control.

| Input | Greedy before | Plain draft | Reuse tiles | Token only | Grouped experts (min–max) | Greedy after | Accepted / proposed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hungarian | 26.21 | 27.37 | 29.73 | 30.10 | 32.48 (32.43–32.57) | 26.15 | 63 / 63 |
| Math | 27.86 | 29.35 | 32.09 | 32.51 | 35.07 (34.99–35.14) | 27.90 | 63 / 63 |
| C | 20.42 | 19.79 | 21.18 | 21.38 | 22.88 (22.83–22.91) | 20.35 | 58 / 68 |
| Documentation | 18.98 | 16.44 | 17.52 | 17.71 | 18.96 (18.94–18.99) | 19.01 | 49 / 77 |

mtp256b (first two) and mtp256corp (last two) passed on core-1.
The four verifier arms matched both controls on all 28 requests
and their committed logit digests, 3,584 output tokens per arm.
Grouped verification discarded 266 speculative rows and committed
127 transitions per request in 64, 64, 69 and 78 steps respectively.
The first two repetitive continuations contained just 45 and 31
distinct output IDs. Avoid generalizing their near-25% decode gain.

For C the median accepted-block duration was 4,514 ms versus
5,580 ms for the corresponding greedy steps. Rejections cost 984
vs 607 ms. For documentation the accepted-block advantage (4,459
vs 5,271 ms) disappeared in corrections (2,194 vs 1,366 ms).
Draft time alone was 401 and 455 ms respectively. The target still
consumed 5,106 and 6,200 ms. These are medians of separate sums.
The grouped target uploaded about 454 and 645 MiB of expert weights
per committed transition on the first warm C and documentation runs.

Median warm TTFT for grouped vs return control in seconds was
3.44 vs 3.37, 3.36 vs 3.34, 4.54 vs 4.53 and 5.41 vs 5.39.
Peak GPU samples across the two campaigns were 89,186 / 90,866
MiB. Maximum process RSS was 276,552,716 KiB with zero reported
process swaps. Single process per arm, fixed order, four unique
prompts. Retain the wider build for qualification. Keep speculative
execution explicit. No claim about longer prompts, mixed arrivals,
streaming tail latency or the NVFP4 handoff.

## Four-component native prefill into MTP1 (16 December 2026)

Can the striped NVFP4x4 prefill feed the existing draft without
replaying the prompt, and can two temporal positions share expert
work? Tested the Small qualification driver on core-1, two RTX PRO
6000 Blackwell Max-Q GPUs, from 43ddc88 plus this change. Mini and
the default scalar reference are unchanged.

The opt-in 256-position build reads seven hidden states after layers
4, 10, 16, 22, 28, 34 and 40 (zero based). After layer 47 it returns
the hidden state and eight normalized blocks for the last depth mix.
This adds 36 MiB of D2H per 128-row prompt, charged to TTFT. The
readback reuses device scratch. Two temporal verification positions
use the decode attention and expert arithmetic with one ordered
convolution history. Only the prefill uses four-component NVFP4.
This is one request per step, including speculative correction.

Reproduce with the existing campaign environment and matched 256
host, frame and draft builds. Add `-DIFN_SMALL_DRAFT_256` to both
the resident-frame and device-row host builds. Use a fresh output
path per suite and the verified corpus token files for `corpus`.

```sh
unset SCAN_KEEP_ROWS PREFETCH_YIELD PROMPT_PREFETCH
export MAYA_TC=native-nvfp4x4-f32-v1 NO_PEER_ACCESS=1 EXPERT_PINNED_MIB=61432
export PROMPT_EP=parallel PROMPT_SCAN=1 PROMPT_PIN_AFTER_MIB=157696 MAPPED_PAGES=1
export FLASH=1 DENSE_TC=1 EP_SUM=1 FIXED_GEMM=1 DENSE_PARTS=1 MX_TC=1
export OPENBLAS_NUM_THREADS=6 OMP_NUM_THREADS=6 TC_OUTPUTS=128 DECODE_LOCAL_LRU=1
export LENGTH=128 TC_TURNOVER=0 TC_VERIFY=1 MTP_GROUPED=1
for suite in dev corpus; do
    SUITE=$suite OUT="$PWD/verify-$suite" bash tools/benchmark_small_campaign.sh extended
done
```

Per arm, one process alternates two 128-token inputs seven times
each, no prefix reuse. Warm medians exclude the first encounter of
each prompt. Decode counts 127 committed transitions after the first
token. MTP includes draft, verification and correction. The middle
column groups temporal attention only. The last throughput column
also groups target experts. Draft acceptance is per generation.

| Prompt | Greedy tok/s | MTP tok/s | MTP grouped tok/s (range) | vs greedy | Accepted | Greedy / grouped TTFT s |
|---|---:|---:|---:|---:|---:|---:|
| Dev A | 17.345 | 17.799 | 18.952 (18.944–18.963) | +9.3% | 63/63 | 5.12 / 5.15 |
| Dev B | 18.653 | 19.161 | 20.426 (20.412–20.438) | +9.5% | 63/63 | 3.41 / 3.42 |
| C | 18.767 | 18.527 | 19.837 (19.823–19.858) | +5.7% | 59/67 | 5.27 / 5.35 |
| Documentation | 15.876 | 13.760 | 14.675 (14.654–14.683) | −7.6% | 48/78 | 3.93 / 4.06 |

Scalar attention in the initial MTP pilot reached 16.430 and
17.576 tok/s on the development inputs. Sharing expert work in
addition to attention improved verifier throughput another 6–7%
across all four inputs. On documentation, accepted blocks saved
about 723 ms while corrections cost an extra 1,379 ms compared
with the same greedy transitions. Expert uploads rose from 787 to
922 MiB per committed transition. Keep speculation opt-in. This
short test cannot predict long-context prefill or concurrent service.

All 28 grouped runs matched independent same-profile greedy output
(3,584 tokens), prefill and committed logit digests, including 266
discarded draft positions. Both MTP arms agreed on proposals and
dispositions. The prefill counted all 49,152 routed selections per
request with matching per-device totals. Split and unsplit resident
capture matched for 5, 127, 128 and 129 rows. Compute Sanitizer
memcheck reported zero errors on 128 versus 126+2. Sampled grouped
peaks were 89,184 / 89,982 MiB on the GPUs. Grouped process RSS
peaked at 278,517,292 KiB with zero reported swaps.

Raw artifacts under core-1 campaign-1797288641400 include
`tcTap3/{host,frame}.sh`, `tcTapMem`, `tcMtp1` (scalar pilot and
greedy), `tcMtp3` (attention), `tcMtpCorpus` (both controls),
`tcMtpGroup1` and `tcMtpGroupCorpus` (grouped). Each grouped
directory links completed controls under `verify/` and records the
final comparison in `reviewFinal.json`. These links reuse evidence
only. Trials shared neither process state nor prompt caches across
arms. Host, frame, expert and draft binary SHA-256 prefixes were
761322d0e554, 10fdd80287c5, e6cab98dece7 and 1c5fafaea686.

### Native MTP at the 1,024-position rollback limit · 16 December 2026

Can grouped verification still improve decode when the prompt is
seven times longer and cache turnover is higher? Run the original
four-component Small profile on 896 input and 128 output tokens.
No prefix reuse. The verifier reserves 1,024 positions. Generating
the last output requires 1,023 committed target input positions.
The host fixture separately exercises commit at the exact limit.

Build the C host, frame library and CUDA draft with
`-DIFN_SMALL_DRAFT_1024` in place of `-DIFN_SMALL_DRAFT_256`.
Keep the target CUDA library and checkpoint unchanged. Reject a
mixed host/draft pair. The two macros are mutually exclusive.
The default build still uses 128 positions. The 1,024 build adds
228 MiB of draft scratch and projected K/V capacity compared with
256 (768 extra positions of 14 × 4,608 + 13 × 1,024 floats) and
108 MiB of host tap storage for the longer request. Attention
scores add 3 KiB of shared memory per draft attention block.

Raw artifacts on core-1 under campaign-1797288641400:

- tcWindowBuild1 contains frame.sh, host.sh and build.sh.
  Host, frame, draft and target SHA-256 prefixes are b71eb4e3ebec,
  481de5bf0ec4, 39a18ef66023 and e6cab98dece7.
- tcWindowHost1 exercised the host schedule, one-row rejection,
  replay, failed second stage and capacity boundary both directly
  and with ASan/UBSan (Python leak checks disabled).
- tcWindowFrames1 compared all 48 layers and taps across 1,024 and
  1,022+2 rows. Earlier 128 and 126+2 also matched.
- tcWindowBuild1 compared cached draft execution to the prior
  256 build on 62 calls. Another 86 calls through 1,024 positions
  matched full recomputation on states, logits and proposals under
  Compute Sanitizer memcheck with zero errors. The boundary fixture
  tiles captured taps. The generation runs use real target histories.
- tcWindowDev1/negative.sh checks rejection of an old host, old
  draft, mismatched window and an unsupported generation length.
  Each failed with argument status 2 before creating output.

Use the preceding native recipe with the new HOST and DRAFT, the
same CUDA, `LENGTH=896`, `TC_OUTPUTS=128` and `MTP_GROUPED=1`.
Run both suites in separate output directories. The harness
requires the matching 1,024-row prefill width and counts 344,064
expert selections per prompt. Check the two MTP arms against
independent greedy runs and check every grouped block against
the separate-expert verifier for proposal and rollback agreement.

Raw panels tcWindowDev1 and tcWindowCorpus1 contain run.sh,
trial.log and verify/ with command receipts, captures, comparison
JSON and telemetry. Run `bash ../tcWindowDev1/report.sh` inside
either directory. Each arm alternates two prompts seven times per
process. Report the six warm medians per prompt, excluding the first
encounter. Decode counts 127 committed transitions. Total output/s
includes the first prediction and prompt time, excluding startup.

| Prompt | Greedy tok/s | MTP tok/s | Grouped MTP tok/s (range) | vs greedy | Accepted | Greedy / grouped TTFT s | Greedy / grouped total output/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dev A | 14.925 | 15.497 | 16.337 (16.330–16.352) | +9.5% | 63/63 | 5.89 / 5.99 | 8.89 / 9.30 |
| Dev B | 15.042 | 15.597 | 16.402 (16.394–16.424) | +9.0% | 63/63 | 6.00 / 6.10 | 8.86 / 9.25 |
| C | 13.673 | 13.685 | 14.430 (14.413–14.445) | +5.5% | 61/66 | 7.63 / 7.12 | 7.56 / 8.04 |
| Documentation | 13.985 | 13.298 | 14.082 (14.073–14.085) | +0.7% | 54/73 | 7.33 / 7.46 | 7.80 / 7.77 |

Each MTP arm matched every same-profile greedy output and both
logit digests (28 histories, 3,584 output tokens per arm). The
verifiers agreed on proposals and dispositions, including 168
discarded rows. On documentation, accepted blocks saved 1,108 ms
while corrections cost 1,045 ms. Grouped expert uploads rose from
865 to 926 MiB per committed transition versus greedy. On C the
corresponding savings and penalty were 769 and 278 ms. Keep MTP
opt-in. These four fixed continuations give no general acceptance
guarantee. The 896-token timing does not measure large-prompt
throughput.

Peak samples across all arms reached 90,048 / 90,870 MiB GPU and
327,795,140 KiB RSS. No swaps. Warm greedy process storage reads
were zero. Whole-process file input counts on the corpus were
34,480 for greedy, 256 for separate verification and zero grouped.
Do not infer a prefill benefit from the C TTFT difference.

The next boundary is `ifn_small_cuda_sequence_commit`. It currently
enforces a 1,024-position end limit even though IFN_SMALL_LONG_PROMPT
reserves distinct slots through the full context on each layer.
Before going further, prove that accepted rows remain addressable
after rejection on every layer, bound rewinds by retained convolution
history and keep compact rings protected. Test scalar versus grouped
attention across the 1,024-position dispatch change. No rollback
guard was relaxed in this experiment.

### MTP past the local attention window · 16 December 2026

The 1,024-position sliding attention span and the allocated number
of KV slots differ in long-prompt builds. Those builds already store
one slot per position for every layer. Extend speculative commit only
in the separate IFN_SMALL_DRAFT_2048 build with IFN_SMALL_LONG_PROMPT.
Validate all layers' KV capacities and all three cursors before
advancing any of them. Preserve the three-row rejection limit, six
convolution slots, strict forward progress and 1,024-position ceiling
for compact banks. No additional KV slots or changes to query math.
Only the matching extended CUDA target declares the new limit.

Reproduce under the same core-1 campaign root:

- tcRewindBuild1/frame.sh, host.sh and build.sh use the earlier
  recipe with IFN_SMALL_DRAFT_2048. target.sh adds the same define
  to nativeLtpair/build.sh. Frame, host, draft and target SHA-256
  prefixes c36724516f03, 7f003558215c, 1e137e320e8c and f9350f090921.
  The subsequent test-only compact compile in run.sh failed because
  the shorthand architecture also emitted a generic sm_120 pass.
  tcRewindTest1/run.sh uses explicit
  `-gencode arch=compute_120a,code=sm_120a` for compact.so.
- tcRewindHost1 passed the 2,048-position host boundary test
  normally and with ASan/UBSan, Python leak checks disabled.
  tcRewindMem1 compared 86 calls to the 1,024 build. All matched.
  Another 104 calls including sizes 1,025, 1,920 and 2,048 matched
  uncached execution under CUDA memcheck with zero errors.
- tcRewindCorpus1/run.sh uses the earlier native MTP recipe with
  `LENGTH=1920 SUITE=corpus TC_OUTPUTS=128 TC_VERIFY=1 MTP_GROUPED=1`.
  Run negative.sh after the command receipts exist. It verified that
  an old target, compact target, short host, short draft, inconsistent
  prefill width and excess generation length each fail before output
  creation. Run report.sh to summarize the captures.
- tcRewindTest2/run.sh ran test/inkling2_small_cuda_state.py with
  `--rewind-boundary compact` and `--rewind-boundary full`. Compact
  rejected both a rolled-over rewind and a rolled-over full commit.
  For layers 0 and 5, reject one input at end 1,025 and three at end
  2,048, change the inputs and replay through the next position.
  Attention and post-convolution samples exactly matched the clean
  scalar continuation. Reopening committed history and committing
  position 2,049 failed. Full replay passed CUDA memcheck.

Alternate two independent 1,920-token prompts seven times per
process. Each request emits 128 tokens. Warm medians exclude the
first encounter of each prompt. The decode timer counts 127 committed
transitions. The last column includes the prompt and all outputs.

| Prompt | Greedy tok/s | Separate MTP tok/s | Grouped MTP tok/s (range) | Accepted / proposals | Steps | Greedy / grouped output/s |
|---|---:|---:|---:|---:|---:|---:|
| C | 14.612 | 11.374 | 11.994 (11.986–12.002) | 45/82 | 82 | 7.66 / 6.72 |
| Documentation | 15.242 | 10.082 | 10.701 (10.699–10.703) | 21/105 | 106 | 7.56 / 6.21 |

Each MTP mode matched all 1,792 greedy tokens and prompt and
committed logit digests. Both modes agreed on all proposals and
dispositions, including 847 discarded rows. Each prefill dispatched
737,280 expert selections. GPU peaks reached 90,146 / 90,862 MiB,
RSS 342,377,120 KiB. No reported swaps. Whole-process file input
counts were 704 for greedy and zero for both MTP arms.

Grouped verification improved over separate verification but lost
17.9% and 29.8% to greedy. C saved 204 ms on accepted blocks and
spent 2,098 ms extra on corrections. Documentation saved 265 ms
and spent 3,790 ms extra. Draft time alone was 984 and 1,249 ms,
already included in those block comparisons. Expert traffic rose
from 926 to 1,068 and from 837 to 1,044 MiB per transition. Median
TTFT rose from 8.02 to 8.47 s and from 8.60 to 8.75 s. These
continuations start at different source offsets from the 896-token
test. The different acceptance rates cannot be attributed to context
length alone. Keep the extra capacity for qualification. Keep
speculation opt-in. The next performance question is whether a
request-local decision to stop proposing after poor early acceptance
can limit correction losses without penalizing high-acceptance runs.

### Stop drafting after a poor start · 16 December 2026

**Hypothesis.** Eight MTP1 proposals give a cheap early signal of
whether correction costs will dominate. Replay of the two C and
documentation traces above showed 3/8 early successes on both
1,920-token inputs and 7/8 and 5/8 on the 896-token inputs. This
suggests a single decision with no further state to synchronize.
The same traces informed the threshold and the evaluation.

On core-1 use f335793 and the two earlier build recipes. Run only
the grouped verification arm of the extended command with its
original independent greedy reference. Raw directories tcLatch1920a
and tcLatch896a contain run.sh, trial.sh, verify and audit.py.
Each run.sh generates a scratch copy of the experiment. The only
schedule change in `test/inkling2_small_verify.py:grouped` precedes
the existing count calculation inside the loop.

```python
if len(blocks) == 8 and sum(b["accepted"] for b in blocks) < 4:
    width = 1
```

This changes a local variable for the rest of that request. Each
remaining step verifies one real input and commits one output.
There is no resumption with stale draft history. No profile,
kernel, cache or prefill changes. Mark these runs `first8-under4`
and check with `python3 audit.py` in each directory. The audits
compare the two fixed controls from tcRewindCorpus1 and
tcWindowCorpus1. Controls are archived, so small time differences
can reflect run order. All rates count 127 transitions, with six
warm samples per input after dropping the first visit.

| Input | Greedy tok/s | Fixed grouped tok/s | Switch rule tok/s (range) | Fixed / rule p95 block ms | Fixed / rule MiB per transition |
|---|---:|---:|---:|---:|---:|
| 1,920 C | 14.612 | 11.994 | 13.782 (13.774–13.798) | 223 / 164 | 1,068 / 967 |
| 1,920 documentation | 15.242 | 10.701 | 14.324 (14.317–14.338) | 211 / 201 | 1,044 / 882 |
| 896 C | 13.673 | 14.430 | 14.442 (14.439–14.453) | 230 / 230 | 968 / 968 |
| 896 documentation | 13.985 | 14.082 | 14.107 (14.087–14.112) | 208 / 208 | 926 / 926 |

Block times pool draft, target and commit durations for each step
across the six warm runs, using nearest-rank p95. A block can emit
two tokens. These durations do not measure client inter-token gaps.
Traffic counts uploaded expert bytes. On the two longer prompts the
switch recovered 14.9% and 33.9% over fixed MTP. It still trailed
greedy by 5.7% and 6.0%. Including prefill, the switch delivered
7.34 and 7.27 output/s versus greedy at 7.66 and 7.56. On both
shorter prompts it left the schedule intact and rates within 0.2%
of fixed MTP.

All 28 requests matched independent greedy and fixed MTP on 3,584
output IDs, prompt and committed logit digests and per-GPU selection
counts. Proposal IDs, corrections and retained rows matched fixed
MTP until switch or completion. Every subsequent row was a target
step. Discarded rows fell from 847 to 70 on the longer panel and
stayed at 168 on the shorter one. Peak GPU samples across the two
trials reached 90,146 / 90,252 MiB. Maximum RSS 342,048,952 KiB.
Zero reported process swaps and file inputs. Scratch verifier and
audit SHA-256 prefixes 2ed714397e47 and 3eecf8e5ec53.

**Decision.** Leave this as a scratch experiment. Late recovery in
draft accuracy could make an early switch costly. Qualify against
unseen continuations with changing acceptance before adopting a
policy. Keep greedy as the control and MTP explicit.

### Cost-aware suffix verification · 18 December

[Width economics and offline replay](small-decode/PLAN.md#18-december--price-width-by-expected-committed-tokens-per-millisecond).
Keep 15/16 as the automatic control. The experimental cost policy
reached 59.43 tok/s on template passages, 51.42 on long prompts
and 31.30 on code. On code the p99 gap was 88 ms versus 107 ms
on the returning 15/16 control. Width selection alone could reach
61.16 tok/s on templates with hindsight at fixed average prices.
The next targets require reducing ordinary and verification step time.

[Fresh Nsight breakdown by width](small-decode/width-critical-path.md)
accounts for 511 transitions per warm request. Exposed expert copies
take 10.83 ms per ordinary token in the repository trace and 3.00 ms
in the held template trace. BF16 projections alone occupy about 6.3 ms
in both. No production settings or numerical profiles changed.

[Shared QKV qualification](small-decode/shared-qkv.md) reached
39.89 ordinary and 59.86 speculative tok/s on held templates,
29.40 and 31.99 on repository inputs. The ordinary gain was
1.22–1.57% against bracketing controls. Smaller speculative gains,
the code p99 and prefill measurements argue against promotion.
[Whole-expert transfer accounting](small-decode/width-critical-path.md#how-much-can-reassignment-of-whole-experts-recover)
also shows why balancing the same misses alone is insufficient.
