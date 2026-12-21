# Experimental Small · P1 persistent greedy worker

Implementation `fe2d7243a4b6272602b91465a6d9be5a7dfd59db` on top of
[P0](provider-preflight.md), 18 December 2026. Linux x86-64, core-1,
two RTX PRO 6000 Blackwell Max-Q GPUs, CUDA 13.5.37. The qualification
profile uses the pinned original checkpoint, FP32 history, accelerated
BF16 dense and four-component NVFP4 arithmetic, and the 24/24 attention
split. Existing FP32 controls remain available separately. No provider ABI,
Mini source, golden or production serving change is required.

## What stays loaded

- **Model.** The loader verifies metadata and hashes the same 24 read-only
  mappings that supply immutable weights. The operating system backs
  those mappings with file cache. Keep the files immutable until unmap.
  File-backed RSS can approach the full 363 GiB. Memory pressure can
  cause disk faults. The executor does not pin the checkpoint.
- **Worker.** One synchronous caller owns both CUDA devices, dense banks,
  router weights, head, scratch, upload teams and expert directories.
  Even and odd experts use separate devices across all 48 layers. Each
  device holds a fixed slab for each encoding. Both uploaders have to
  finish before reduction. A failed operation invalidates the worker.
- **Sequence.** A completed request has equal positions for attention and
  both convolution branches at every layer. Retirement checks those
  positions, synchronizes the lane streams and resets cursors. The next
  forward overwrites live residuals and can only read its own causal
  prefix. This is logical isolation, without secure memory erasure.
  No prefix, sampler RNG or speculative draft is active. The slots
  containing immutable expert weights survive retirement.
- **Request.** The private greedy entry point borrows distinct input and
  output buffers until return. It validates IDs and lengths before
  evaluation. An execution or retirement failure invalidates output and
  blocks further use. An ordinary request consumes the whole fixed output
  budget. Text parsing, EOS policy and cancellation belong to
  [P2](../../design/inkling2-small-streaming.md).

The host driver and CUDA adapters remain qualification-only under
`test/small_persistent/`. The standalone executable uses native C11 and
CUDA throughout generation. Building the historical research host still
requires Python and the checked-in transformations. Fixture preparation,
GPU guards and reporting are separate tools. No Python interpreter,
external engine or inference server is invoked by the executable.

## Reproduction

Use an exclusive reservation on core-1 with the two GPUs in PCI order,
the same CPU placement as the pinned driver and the archived inputs.
Build in a fresh directory. From a clean checkout run

```bash
export CUDA_ROOT=/usr/local/cuda-13.5
export GPU0=GPU-5a215cb3-57b0-0a6e-d511-e90bb05c0e05
export GPU1=GPU-e5f713d1-46ae-9f99-c16d-65de9e9df32a
export MODEL=/data/models/safetensors/inkling-2-small-885d78bfca61
lab=/data/scratch/ifn-small-cuda-expert.w5A5zpgX
campaign=$lab/profile-src/campaign-1797288641400
export GPU_LOCK=$lab/post.lock
export HELD=$campaign/p0-replay/Held-plain/long8192/generation.json
export CODE=$campaign/pr159-check/Code-plain/long8192/generation.json
make small-admission-check
bash test/small_persistent/build.sh qualified
bash test/small_persistent/qualify.sh qualified result
```

Qualification binary SHA-256
`1e9bee363be7701bdfa638b94145bcffd479b3bd0cd5283432190c3189c5f51e`.
Serialized requests SHA-256
`25f431371c17529e130f35d3595281687d6264d79628cefe01b50a297f6e07b6`.
The actual lab wrapper set the shared lock path locally before acquiring it.
The two earlier development runs used a different lock file. The idle guard
passed for each device. No service state changes were made.

Raw evidence lives under `$campaign/p1-1797629154664`. See
`qualified/SHA256SUMS`, `result/results`, `result/time`, `samples` and
`check.log`. The two development logs are `smoke.log` and `ref.log`.
The first rejected the default one-row reuse before generation. The selected
two-GPU kernels require four. The next reproduced the oracle but exceeded
the GPU 1 budget by 920.6 MiB. The qualification build frees 200 NVFP4 slots
on that device and reserves another 2 GiB for its fixed and transient costs.

## Long-request results

The model took 92.58 seconds to map and verify. The OS already held
checkpoint pages. This measures a cold process with warm filesystem
cache. No system cache was dropped. The first preparation attempt also
initialized CUDA and is included in the fault campaign. A successful
empty worker after those checks took 0.13–0.15 seconds to prepare.
Dense projections, gates and the output head load lazily on the first run.

Each long request processed 8,192 input IDs and produced 512 greedy IDs.
The first output belongs to prefill. Decode is 511 committed predictions
over the sum of step times including greedy selection. The measurement
probe excludes SHA-256 verification from step times. Wall time includes
the digest work through the final output. No prefix reuse or drafting.

| Workload | TTFT (s) | Decode (tok/s) | Wall (s) | Prompt upload (GiB) | Decode upload (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Isolated A, empty worker | 12.72 | 42.80 | 25.76 | 257.27 | 62.95 |
| Isolated B, empty worker | 14.68 | 30.87 | 32.34 | 309.88 | 250.61 |
| Shared worker first A, empty | 12.67 | 42.97 | 25.61 | 257.27 | 62.95 |
| Warm, six unseen templates | 7.40 | 43.02 | 20.31 | 129.64 | 57.61 |
| Shared worker A | 7.46 | 43.13 | 20.30 | 131.97 | 63.73 |
| A → B, repository code | 9.26 | 31.03 | 26.76 | 178.76 | 250.89 |
| B → A | 8.11 | 42.73 | 21.17 | 149.17 | 64.73 |
| A → A | 6.71 | 42.76 | 19.76 | 112.20 | 63.22 |

A is Held-plain prompt 0 and B is Code-plain prompt 1. The six warm
templates use prompts 1–6 in order. Their rate is aggregate steps over
total step time. Other columns are arithmetic means for that row.
Per-request warm decode ranged from 40.88 to 45.81 tok/s, with 7.01–7.57 s
TTFT. This is one pass per prompt. The comparable P0 panel measured 39.33
tok/s. The observed 9.4% increase meets the five-percent regression gate.
The measurements include differences in placement, cache policy and
runtime overhead. They do not isolate the effect of replacing Python.

All 13 long requests reproduced the existing token IDs, first prediction
logit hashes, full logit hashes and per-device tensor-core pick counts.
The sequence reset leaves immutable weights resident. Uploads count
physical expert payloads copied into GPU slots. Rereading the same prompt
still costs over 112 GiB of expert transfers. Fast retirement alone cannot
guarantee low TTFT.

## Failure boundaries

Host injection failed the second scratch allocation and checked that
the first was returned. Two simulated preparation failures followed
device setup on GPU 0 and GPU 1 respectively. The worker released the
partially acquired resources. The terminal fault was injected after
stripe selection at layer 24. Affected output was invalidated, another
run and a reset were rejected, and the next control used a new worker.
No hardware fault, driver reset, physical out-of-memory condition or
process replacement was induced. Real fatal errors still require the P3
process boundary. This test never unloads a model out from under a device.


## Transition cost and memory

One checkpoint mapping served two isolated workers and a worker that
completed 111 consecutive requests. The last 100 alternated templates
and repository code, with 32–35 input tokens and four greedy outputs.
All repeats matched their first digest across 12 short variants. These
short cases check state retention and replay. Only the 13 long requests
have independent oracle outputs.

Across 113 successful requests, retirement took 1.45 µs median, 1.97 µs
p95, 2.26 µs p99 and 2.31 µs maximum. This times the completed-sequence
retirement function after the final output, with telemetry outside the
timer. It excludes next-request prefill and any future cancellation
drain. No reset changed device free bytes or the expert upload count.
The maximum observed anonymous RSS increase across retirement was 4 KiB.
The warm panel processed 1,108 prompt tokens/s through first prediction.
Switching workloads still affects first-token latency substantially.

| Resource | Plan ceiling | Observed peak | Steady, last 97 requests |
| --- | ---: | ---: | ---: |
| GPU 0 | 91.72 GiB | 89.75 GiB | 89.75 GiB |
| GPU 1 | 92.16 GiB | 91.06 GiB | 91.06 GiB |
| Anonymous process RSS | 8 GiB host allowance | 578.03 MiB | 578.03 MiB |
| Explicit pinned buffers | 16 MiB | 12.21 MiB | 12.21 MiB |
| Total RSS including mappings | Separate mapped extent | 364.25 GiB | 364.25 GiB |

Device observations use CUDA free-memory queries including context and
other device users. External sampling also peaked at 91,908 and 93,250
MiB. Neither technique excludes shorter transient peaks. Host measurements
use Linux process counters. Anonymous RSS is a proxy for private memory.
Pinned accounting totals successful live staging, route and gate buffer
allocations (12,805,768 bytes). Linux VmPin reported zero, so driver-private
pinning and page rounding remain unmeasured. Avoid adding these rows
together. The process did not swap.

From short request one to four anonymous RSS grew by 484 KiB, then
remained flat through request 100. VRAM and explicit pins stayed flat
throughout. All seven closes succeeded, including partial initializations.
After each fully prepared worker closed, explicit pins returned to zero
and device usage fell to 592,707,584 and 617,938,944 bytes with contexts
alive. After unmap RSS was 824,200 KiB. After exit both GPUs returned to
the initial 2 and 26 MiB idle readings.

## Regression checks

The CUDA contract runner passed KV and convolution isolation, grouped
route ordering, abort and refill, causal prefix and accelerated arithmetic
checks. The plain report matched P0 except for library identity. QKV
matched completely. The plain library came from the P1 build. The exact,
Maya and fused QKV control libraries were reused from P0. This preserves
the existing accelerated contract and its limits on decision equivalence.

Linux GCC and Clang host sanitizer checks passed. macOS host, admission,
preflight, install, consumer contract, formatting and release checks
passed. The Homebrew LLVM sanitizer retry passed after an earlier linker
stall. No fresh Mini GPU benchmark, hosted P1 CI, device sanitizer sweep
or long-duration soak is claimed. This is a private single-request
qualification milestone.

## Reopen control

In a separate CPU process, verify and map all shards twice. Call unmap
twice per cycle to check idempotence. Use the same generated headers
and static library as the host tests.

```bash
gcc -O2 -Wall -Wextra -Werror -fopenmp -Iinclude -Isrc/model -Isrc/core \
  -Isrc/platform -I.build test/small_persistent/load.c src/model/small/*.c \
  libinkleberry.a -lm -o load2
OMP_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= /usr/bin/time -v nice -n 15 ./load2 "$MODEL"
```

Both cycles completed successfully in 195.80 seconds combined.
The first mapped RSS was 390,061,367,296 bytes and fell to 4,087,808
after teardown. The second fell from 390,061,518,848 to 4,452,352
bytes. See `reopen.log`. Two cycles test repeatability, without
establishing a long-term leak bound.
