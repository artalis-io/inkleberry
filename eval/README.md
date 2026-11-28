# Held-out task assessment

The independent [tool-use regression suite](tool_use/README.md) lives in the same
evaluation stack, with its own design, worker, cases, tests and optional RTX run.
Use `make -C eval tool-use-check`; it does not run or modify this assessment.

This optional directory owns the corpus generator, scoring, sandbox and reports.
Its thin C adapter consumes an **installed public inference ABI**. It does not
compile/include engine internals, add model logic, import reference backends or
run from the engine's normal `make all`, `make check` or source-package targets.
The independent CI workflow tests this harness with a public-ABI mock; that is
not GPU or task-quality qualification.

## Scope and freezing

The first cohort has 100 fresh synthetic instances: 20 arithmetic, 20 typed JSON,
20 C11/Python generation tasks, 20 document-retrieval tasks and 20 exact instruction
contracts. Retrieval documents range from 64 to 768 synthetic records; actual
input-token counts are recorded. This is not a standardized intelligence benchmark
or an automated assessment of free-form prose coherence. Repetition and completion
checks cannot replace human review of subjective writing.

Twenty-five separate reserve instances are generated outside Git but never fed
by default. They are additional instances of the same declared task families,
not proof of arbitrary out-of-distribution generalization. A seed, generator hash
and split hashes make the cohort reproducible. Preserve the corpus directory;
creation refuses an existing destination. The seed and reserve must not be published
or used to tune inference. Once assessment answers are inspected, that cohort is
regression data; a later held-out claim needs fresh instances or the untouched reserve.

`profile.json` is the single versioned setting source. The build emits an
adapter-only header from it and the receipt identifies its exact hash. It fixes
NVFP4+MTP, FP8 KV/graphs, adaptive seven-token speculation, lookup, threshold 0.8,
greedy seed 42, 32K context and 2,048 output tokens. No per-task tuning knobs exist.
Tasks use independent chat contexts with cross-request cache reuse disabled;
persistent-cache correctness is qualified separately by the worker-lifetime suite.

## Build and validate

Linux native execution is the initial target (AMD64 and ARM64 installed SDKs).
This first assessment runs on RTX only; GB10/ARM64 model execution remains pending.
No CUDA headers, engine sources, Torch or Zig are needed to build the adapter.
The installed provider still needs its normal NVIDIA runtime dependencies.

```sh
# In the engine checkout, install normally into an isolated absolute prefix.
make -j8 CUDA_ARCH=120a install-infer-backend PREFIX=/external/ifn-sdk
make -C eval PREFIX=/external/ifn-sdk
make -C eval check
```

The mock tests copy only public installed-header fixtures and link a tiny fake
provider. They cover malformed input, profile drift, request/cleanup failures,
truncation, answer isolation, receipt identity, sealed reserve and scorer types.
Their outputs must never be reported as model-quality results.

Build the code-check image from public base packages; pin the resolved base digest
and record the final local image ID. Docker builds see only `eval/sandbox/`, never
corpus, model or customer data. No application/inference image is rebuilt.

```sh
docker pull python:3.12-slim-bookworm
SANDBOX_BASE=$(docker image inspect python:3.12-slim-bookworm --format '{{index .RepoDigests 0}}')
docker build --build-arg BASE="$SANDBOX_BASE" -t ifn-eval-sandbox:local eval/sandbox
SANDBOX_IMAGE=$(docker image inspect ifn-eval-sandbox:local --format '{{.Id}}')
python3 eval/check_sandbox.py --image "$SANDBOX_IMAGE"
```

The explicit preflight runs known-correct C/Python fixtures and rejects writes,
timeouts and an ASan-detected bounds error; it checks owned-container cleanup.
The image's GCC version is recorded through its immutable ID/build evidence.

## Run explicitly

Complete harness and sandbox validation **before** generating the real cohort.
Do not edit profile/scorers based on the first model outputs and rerun those cases
as if they were still held out. Corpus and output paths must be outside the checkout.

```sh
python3 eval/corpus.py --output /external/new-cohort
python3 eval/run.py \
  --corpus /external/new-cohort \
  --client eval/build/client \
  --provider /external/ifn-sdk/lib/libinkleberry_backend.so.1 \
  --model /external/inkling-model \
  --engine-revision EXACT_40_CHARACTER_SOURCE_SHA \
  --gpu GPU-EXPLICITLY-APPROVED-ID \
  --sandbox-image "$SANDBOX_IMAGE" \
  --output /external/new-run
```

A local corpus seed can be supplied with `--seed` for reproducibility. Default
creation uses fresh random entropy. The runner reads only the assessment split;
reserve requires **both** `--split reserve --consume-reserve`. Do not automate it.

The UUID/idle guard refuses allocated GPUs. It is a preflight, not a reservation
against another scheduler. Never stop unrelated services. The model loads once;
one prepared session serves the cohort and clears its independent context between
tasks. A fixed warm-up is excluded from task scoring. Unexpected request errors
fail the run; workers are not silently restarted or failed tasks skipped.

## Scoring and safety

Exact/JSON tests enforce declared values, schema and types (including bool versus
integer), duplicate-key rejection and finite JSON. EOS completion, valid UTF-8,
no cache contamination and output bounds are checked independently. Output-limit
termination fails the task rather than being treated as a valid short answer.

C/Python code is compiled/executed only in a disposable container: no network/GPU,
read-only root and inputs, non-root user, no new privileges, dropped capabilities,
bounded PID/CPU/memory/tmp/output and a deadline. C uses ASan/UBSan in non-PIE sandbox test executables. Repeated known-correct
PIE fixtures exposed an intermittent sanitizer startup failure on the test host;
this setting stabilized that preflight and does not affect engine hardening. Only test inputs
enter the container; expected results remain in the host scorer. Cleanup targets
only the exact container ID created by the check. There is no host execution fallback.

`report.json` separates execution completeness, per-category task correctness,
truncation and individual reasons. Exit codes: 0 = complete and all tasks pass;
2 = complete with quality failures; 1 = incomplete/infrastructure failure.
A low task score must not be hidden behind a successful process exit or by
relaxing the scorer after seeing outputs.

`manifest.json` fingerprints corpus, profile, evaluation sources, client, installed
provider, model files, sandbox image and GPU UUID. The engine revision is
operator-attested and the binary separately hashed, not a signed build association.
`prompts.jobs` contains only IDs/prompts; `receipts.jsonl` contains responses,
completion metadata, per-request latency and host peak RSS. `device.jsonl` samples
device-wide allocation/utilization/power every five seconds during inference.
These samples are not an exact per-request VRAM peak or a throughput benchmark;
there is one measured generation per task and no performance speedup claim.

Keep full outputs, failed receipts and build/run logs externally. Commit only
aggregate findings and artifact checksums if sharing an execution report. No
production behavior, kernels, defaults or goldens are changed by this tooling.

## First frozen RTX assessment — 2026-11-28

The first assessment completed all 100 requests through the installed public ABI,
with **81/100 correct** and no incomplete outputs:

| Family | Passed |
| --- | ---: |
| Arithmetic | 1/20 |
| Generated C/Python code | 20/20 |
| Structured JSON | 20/20 |
| Retrieval/copying | 20/20 |
| Instructions | 20/20 |

This is a failed all-tasks quality gate, not a blanket model qualification.
Arithmetic failures include wrong numerical values, not only formatting. This
run does not attribute the errors to model capability, quantization or engine
arithmetic; that requires a separate reference comparison. Generated code passed
isolated compilation/execution tests. Production profile v1 disables thinking.
No scorer, profile or task was revised after viewing this result.

The [pre-run commitment](records/rtx-cohort-2026-11-28.json) was pushed before
execution. The [assessment record](records/rtx-assessment-2026-11-28.json) preserves
aggregate/per-case outcomes, artifact hashes and build/profile provenance.
Raw prompts, answers, receipts and reserve remain outside the checkout under the
operator's external `inkleberry-eval-2026-11-28` directory. The 25 reserve tasks
remain unevaluated. GB10 was explicitly deferred; neither Spark was touched.

Validation: 17 CPU/mock tests passed, installed-SDK native probe passed, and real
Docker sandbox preflight passed (correct code, bounds failure, timeout, read-only
filesystem and cleanup). Before corpus freezing, intermittent sanitizer startup
failures in generated C test executables were resolved by disabling PIE for those
sandbox test binaries only. Inference kernels and engine build policies were
unchanged. These small synthetic families are not a broad intelligence benchmark.
