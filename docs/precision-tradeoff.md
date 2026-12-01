# RTX precision versus held-out task quality

This benchmark compares the existing `IFN_WEIGHT_NVFP4`, `IFN_WEIGHT_FP8` and
`IFN_WEIGHT_EXACT` profiles without modifying runtime, kernels, defaults or token
goldens. It uses public engine generation with the existing synchronized prefill
observer. It is not an HTTP throughput benchmark or a whole-model BF16 reference.

## Frozen workload and settings

The four new tasks are held out from previous qualification prompts, not claimed
absent from training data. Each runs at its natural short length, approximately
8K and approximately 32K real prompt tokens:

- A 24-record typed JSON transformation, requiring every value and record.
- Twelve exact identifiers distributed throughout the input, retrieved in reverse
  key order. All values and ordering must match; no heading or commentary.
- Four portable C11 array/clamping functions, including empty arrays, duplicates
  and extreme integers. Code must have the requested signatures, compile with
  warnings as errors, and pass an independent harness.
- Six coastal-scene paragraphs in a specified topic order, 70–100 words each.
  Automated checks assess structure, bounds, completion and repetition. They do
  not prove coherent writing; review representative prose separately.

Prompts and graders are frozen before generation. Padding is calibrated through
the actual tokenizer without exceeding its input budget. The manifest contains
file hashes and exact input-token hashes. Every profile uses the same files.

Each case has one excluded warm-up and five measured fresh-cache repetitions:
12 cases × 6 runs × 3 profiles = 216 generations. Context capacity is 65,536,
global KV FP8, graphs on, greedy AR, temperature zero, top-p .95, seed zero, MTP
off, and an output budget of 1,536. Responses end naturally; truncated responses
fail quality. There is no artificial 512-token minimum or forced EOS extension.
Generated lengths can differ across profiles.

**These profiles are not a fully isolated dense-precision experiment.** NVFP4 mode
also stores all 24 expert layers as NVFP4. FP8 and exact keep the first 20 expert
layers in NVFP4 and the last four in FP8. Thus FP8 versus exact shares expert
policy, while either versus NVFP4 changes more than dense representation. Exact
stores dense weights in BF16 but retains mixed experts; prefill prepares FP16
GEMM operands as before.

## Measurement and interpretation

Prefill duration is the existing synchronized prompt-progress phase, including
its final forward/head work. Post-prefill decode rate is `(generated-1)/decode`.
TTFT runs from generation-API entry with already-tokenized input to the first
token callback. Generation-call wall latency includes stream processing;
tokenization, the caller's cache reset, model loading and subsequent grading are
outside these timers. Inter-token latencies use callback timestamps after the
first token, including EOS. Streaming/callback measurement overhead is identical
across profiles; no server or network latency is measured.

Report minimum, median, maximum and sample CV over five measured requests.
Per-case inter-token p50/p95/p99 pools their token intervals, without mixing
unrelated tasks. Output hashes establish repeatability. Compare pure decode work
only when both profiles pass and generated token sequences match. Prose and code
can have different output lengths despite valid answers; their latency/rates
remain workload-specific, not controlled throughput speedups.

RSS and device memory are sampled at a nominal 0.5-second interval (plus query overhead), including loading. The
reported peak is a **sampled peak**, which may miss shorter transients. Steady
state starts after the first warm-up response. The GPU guard requires an approved
idle UUID, and periodic compute-process checks reject foreign workloads without
terminating them. No clocks, power limits, drivers or services are changed.
Profiles run in fixed NVFP4 → FP8 → exact order; thermal/order effects are not
counterbalanced. Retain telemetry and variability when interpreting differences.

The primary controlled speed view is 8K retrieval, provided token outputs match
and all relevant tasks pass. If they do not, report no controlled speed ratio
rather than substituting a favourable case. VRAM reflects a fixed 65,536-token
session capacity, not separately right-sized allocations for each prompt length.

Quality and execution completeness are separate. A completed study may contain
failed tasks. Failures retain diagnostic timings but receive no qualified decode
rate. Do not rank a short refusal or truncated answer as a speed improvement.
Repeated greedy responses are not independent quality samples.

## Bounded order/thermal control

The measurement client also accepts one narrow selector after `tradeoff`:
`copy-8192`. Under the same guard, the Python collector accepts
`--child --spot-check --mode exact|fp8|nvfp4`. It reuses a completed study's
`cases/` directory and validates exactly six records for this case; ordinary
validation still requires all 72 records. The actual follow-up used reverse
profile order and waited for an idle GPU temperature of at most 55°C before each
profile, with a bounded 180-second wait. It records SM/memory clocks and both
thermal-slowdown flags. It changes no clocks, power limits or cooling settings.

For an individual guarded control, create a fresh output directory with a `cases`
symlink to the completed study's absolute `cases/` path, then create its `exact`
subdirectory and run (repeat with `fp8` and `nvfp4` after cooling):

```sh
INKLEBERRY_TEST_GPU_UUID="$GPU" INKLEBERRY_TEST_TIMEOUT_SECONDS=600 \
python3 tools/run_cuda_smoke.py /usr/local/cuda/lib64 \
  python3 tools/precision_tradeoff.py --child --spot-check --mode exact \
  --binary "$PWD/.build/phase-benchmark" --counter "$PWD/.build/context-tokens" \
  --model /external/inkling-model --output /external/new-control/exact \
  --gpu "$GPU" --source-revision FULL_COMMIT_SHA \
  --code-image sha256:EXISTING_COMPILER_IMAGE_ID
```

This records a capture, not a new task score. Require its token hashes to match
the completed main study before treating it as a matched-output control. Recorded
controllers and receipts retain the exact cooldown sequence used for the report.

## Reproduction

Keep checkpoints and all raw artifacts external to the checkout. Use the same
pinned Inkling checkpoint/tokenizer hashes enforced by the runner, a clean pinned
checkout or attested source archive, and a pre-existing offline compiler image:

```sh
make CUDA_ARCH=120a .build/phase-benchmark .build/context-tokens
python3 tools/precision_tradeoff.py \
  --binary "$PWD/.build/phase-benchmark" \
  --counter "$PWD/.build/context-tokens" \
  --model /external/inkling-model \
  --output /external/new-precision-tradeoff \
  --gpu GPU-APPROVED-UUID \
  --source-revision FULL_COMMIT_SHA \
  --code-image sha256:EXISTING_COMPILER_IMAGE_ID
```

Archived sources also require `--source-manifest`. Public image preparation is
separate; the benchmark uses `--pull=never` and records the actual image ID.
Normal CPU checks require no Docker or GPU. The optional benchmark keeps the old
`phase-benchmark MODEL ar|fixed|adaptive CASES` interface unchanged; its new
measurement-only form adds `WEIGHT_MODE tradeoff`.

Generated C is compiled/tested only in disposable containers: no network or GPU,
read-only root and inputs, unprivileged user, dropped capabilities, no new
privileges, bounded resources, and writable temporary storage. The trusted test
harness is a separate translation unit. Signature declarations are checked in the
answer's translation unit. Successful execution must produce a per-run marker;
combined compiler/program output is bounded to 65,536 bytes on the controller;
overflow fails the code check. Container cleanup runs even on timeout or output
overflow. Positive and deliberately wrong reference
implementations exercise the oracle before inference.

All native children run through `run_cuda_smoke.py` and the process-tree
supervisor. Source, binary, model, input, content and token identities are checked.
Do not overwrite failed output directories. Retain collection failures separately
from task-quality failures. Keep production defaults unchanged until candidate
profiles have also passed the real serving workload and broader quality coverage.
The provider exposes MTP-free `fp8-ar`/`exact-ar` as well as MTP-loaded
`fp8-mtp`/`exact-mtp`. These MTP-disabled native measurements do not directly
qualify HTTP behavior or the additional memory/work of an MTP-loaded profile.
