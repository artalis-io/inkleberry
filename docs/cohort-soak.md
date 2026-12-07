# Persistent mixed HTTP qualification with bounded prefill

`tools/qualify_cohort_http.py --soak` extends the existing owned cohort campaign;
it does not change runtime, provider, kernels, numerical profiles or Keel.
Throughput/refill are selected explicitly while PREFILL_SLICES is left unset,
so the production default must resolve to ID7. Prefix caching and tools remain off.
One model and worker stay loaded throughout the campaign.

Each cycle shuffles six episodes using the recorded seed and cycle number:

- Two short chats, then a deterministic recovery probe.
- A real 16K newcomer while a long copy stream remains active.
- Repeated short admissions while that stream runs, exercising slot reuse.
- Disconnect after a completed partial prefill slice; zero generated tokens and
  the complete unchanged peer are required.
- Pause a long-stream reader for two seconds while a short peer succeeds.
- Let a real long generation reach the configured 20-second request deadline;
  require a truncated SSE response without `[DONE]`, a classified native deadline
  with clean retirement, an intact short peer and recovery. This follows the
  existing streaming-error contract; it does not invent an SSE error frame.

Every episode ends with a complete deterministic probe. No ordinary errors or
retries are accepted. Injected cancellation/deadline deltas must match exactly;
provider errors, unexpected backpressure/shutdown and missing terminal observations
fail qualification. A delayed reader exercises pause/resume, not proof of a
particular kernel/TCP-backpressure phase. Existing deterministic backpressure
socket and lifecycle tests remain separate evidence.

The initial complete cycle warms all shapes. Run `--repetitions 1` for the short
regression (one warmup plus one measured cycle), or `--seconds 28800` for eight
measured hours after warmup. Complete cycles finish before stopping. The model
is never recreated or its history forcibly reset by the client. A seed replays
request recipes/order, not operating-system scheduling.

```sh
# Supply the independently verified tokenizer/weights SHA256 environment.
python3 tools/qualify_cohort_http.py \
  --server .build/inkleberry-serve --provider /external/libinkleberry_backend.so.1 \
  --counter .build/context-tokens --model /external/inkling-model \
  --gpu GPU-APPROVED-UUID --source-revision FULL_COMMIT_SHA \
  --source-manifest /external/source-manifest.json \
  --output /external/new-smoke --soak --seed 5090 --repetitions 1
# Same inputs, fresh output, replace --repetitions 1 with --seconds 28800.
make cohort-soak-check prefill-fairness-check
```

The existing GPU guard, package/source fingerprints, paired server/provider,
private temporary key, process-group supervision and clean shutdown are reused.
The outer guard permits 30 minutes beyond the requested duration for loading,
grading and cleanup. Maximum requested duration is 20 hours. The test only uses
its private loopback endpoint. Any service pause/resume must be separately
operator-authorized and use hsctl; the test never stops a production service.

`soak/progress.json` is atomically published with worker PID, cycle, last completed
episode and measured duration. `history.jsonl`, wire/request/metadata receipts,
`soak/resources.jsonl` and lifecycle logs preserve a failure sequence. Resources
are sampled every half-second, including CPU time and GPU residency; foreign GPU
processes fail the campaign rather than being stopped. Idle checkpoints retain
existing 256 MiB RSS / 64 MiB GPU / four-FD / no-additional-thread growth gates.
Sampled active peaks are distinct from warmed idle drift and model-loading peaks.

The grader rereads wire responses, independently recounts each distinct request
shape, checks identities/usage/native terminal records, verifies deterministic
baselines and every recovery probe, and reconciles the complete job inventory.
Comparable workload labels are summarized overall and by measured hour.
A started overnight run is not a passing result; final `summary.json` must say
`passed: true` after independent grading and clean worker shutdown.

The corrected RTX campaign has a [passing recorded receipt](validation/cohort-endurance-2026-12-07.md)
with exact source, artifact and configuration identities. Historical failures
remain in the [timeline](mini-release-checklist.md#endurance-and-revision-reconciliation).
