# Cache-enabled serving release qualification

This combines existing mixed HTTP qualification and isolated packaged service
recovery. Runtime/provider code, scheduling, Keel/pins, kernels, defaults and
goldens are unchanged. Qualify an exact source/artifact/device/profile; passing
tests validates the exercised engine/serving contracts for that configuration.

## Persistent mixed HTTP

The existing `tools/qualify_mixed_http.py` accepts `--prefix-cache` and an explicit
`--host-budget-mib` (2,048 by default). These add two episodes to each seeded cycle:

- Cancel visible native output, then require a ~32K tool request to miss; an
  identical SSE request must hit. Change only the requested record in the suffix,
  require reuse with the new correct record, then replay the original request and
  require its correct record and reuse. Cache-mode calibration targets 33,024
  tokens, placing the changed record after the existing 32,768-token checkpoint.
  Every response is independently counted
  and validated; caller-supplied cache keys are never used.
- Start a tool-call stream, reduce its receive buffer, verify another request
  queues, then pause reading for two seconds. Require the complete valid streamed
  result, queued request and deterministic recovery. Native work may finish while
  its HTTP response remains unread; this is valid progress, not a test failure.

The cache-probe episode ends every cycle so resource checkpoints compare the
same populated-cache workload. The other six episodes are shuffled.

The other five original episodes retain long/short contention, tool-result histories,
saturation/429, active cancellation, queued cancellation without native work,
and deterministic recovery. Delayed reading does not prove a specific TCP/CUDA
phase or that a stall timeout fired. Deterministic transport backpressure tests
remain separate. All clients share the configured credential/trust domain;
this is not native multi-user authentication qualification.

Run a short rehearsal with `--repetitions 1 --prefix-cache`, then a measured
eight-hour campaign with `--seconds 28800 --prefix-cache`. Duration starts after
one complete warmup cycle. Complete cycles continue until the requested duration
is reached; the worker is never recreated and ordinary errors fail the campaign.
The outer guard allows 30 minutes for loading, validation and cleanup beyond the
requested duration (maximum requested duration: 20 hours).

```sh
BACKEND=epoll make -j8 CUDA_ARCH=120a serving-native .build/context-tokens \
  install-infer-backend PREFIX="$PWD/.build/sdk"
export INKLEBERRY_TOKENIZER_SHA256='<independently verified tokenizer hash>'
export INKLEBERRY_WEIGHTS_SHA256='<independently verified model hash>'
python3 tools/qualify_mixed_http.py \
  --server "$PWD/.build/inkleberry-serve" \
  --provider "$PWD/.build/sdk/lib/libinkleberry_backend.so.1" \
  --counter "$PWD/.build/context-tokens" --model /external/inkling-model \
  --source-revision FULL_COMMIT_SHA --source-manifest /external/source-manifest.json \
  --gpu GPU-APPROVED-UUID --seed 5090 --prefix-cache --host-budget-mib 2048 \
  --seconds 28800 --output /external/new-endurance-receipt
```

A Git checkout does not require `--source-manifest`. Run only on an approved idle
GPU. The sampler refuses foreign compute processes without stopping them. This
point-in-time guard/monitor is not an external device reservation. Use an owned
controller session so losing an SSH client does not silently abandon the run.
No existing service, system configuration, clocks or power limits are changed.

`progress.json` contains compact cycle/resource progress. `history.jsonl`, wire
receipts and lifecycle logs preserve order for failure diagnosis; a seed replays
the workload recipe, not OS scheduling. Log admissions are consumed incrementally
and distinct request shapes are independently recounted once during final grading,
avoiding repeated full-log scans and repeated tokenization over long campaigns.
The final report includes all episodes, samples and latency/queue distributions,
including hourly latency distributions for equivalent workload labels. Decode
throughput is reported only when valid provider timing exists in the metrics;
HTTP wall latency must not be relabeled as isolated decode throughput.
The private temporary credential is removed at cleanup, including failed runs.

The grader requires full seeded coverage, requested measured duration, one worker,
valid content/tool arguments, usage, IDs, cache counters, complete cleanup and
reconciled jobs. Zero ordinary provider/deadline/backpressure/output-limit errors
are allowed. Idle checkpoints must stay within 256 MiB RSS, 64 MiB dedicated GPU
memory, four descriptors and no additional threads relative to warmup. These are
qualification tolerances, not leak proofs or production quotas. Report equivalent
workloads over time, sampled peaks and queue/first-output latency distributions;
model-loading allocation peaks are not sampled. Model/harness task assessment is tracked separately from engine lifecycle acceptance.

## Packaged recovery

Use `tools/qualify_service.py --prefix-cache --host-budget-mib 2048` through the
existing idle-GPU guard, following [the serving package guide](serving-package.md).
Build a fresh pinned serving archive using existing `make serving-package`, verify
and extract it externally, and supply its trusted `SHA256SUMS` hash. Do not copy
ad-hoc binaries into an installed production release.

The existing isolated user-systemd drill verifies initial generation, SIGKILL and
automatic restart with a new PID, checksum refusal without replacing the serving
worker, failed startup with automatic rollback, valid upgrade, explicit rollback,
and clean stop/start. The renewed drill requires an observed HTTP readiness outage
during crash/restart and the same deterministic response after each recovery.
It checks cache policy remains enabled in each recovered process. The JSON report
must include all recovery events and successful cleanup to pass independent
receipt validation. Only private test artifact copies are deliberately corrupted.

A unique unit, port, release root, credentials and independent cleanup timer isolate
the drill. No persistent service is installed. Actual host reboot, driver reset,
GPU device loss and host provisioning are outside this drill. User lingering must
already be configured by the host administrator for boot operation; the tool never
changes it. A passing test does not qualify an unavailable GPU driver as recoverable.

## CPU regression checks

```sh
make mixed-http-qualification-check service-recovery-qualification-check
```

Mutation tests reject incomplete duration, worker recreation, wrong cache behavior,
changed-suffix contamination, missing reader pause, invalid telemetry, wrong
responses/usage, missing cancellations, missing readiness transition and incomplete
service cleanup. CPU receipt tests do not establish native GPU correctness.

Completed eight-hour RTX evidence, independent regrade and remaining scope limits are recorded in the
[RTX qualification report](validation/serving-endurance-2026-12-01.md).
