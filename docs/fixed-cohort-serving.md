# Fixed-cohort HTTP serving

The optional throughput policy connects the existing HTTP coordinator and bounded
FIFO scheduler to the discovered provider batch and incremental lifecycle tables. Keel remains behind the
transport interface. No kernels, numerical profiles or singleton goldens change.
HTTP jobs can retire independently; cohort membership stays fixed by default.
Explicit `INKLEBERRY_SERVE_REFILL=1` enables [bounded lane refill](design/http-lane-refill.md)
through the same FIFO scheduler. Bounded sequential prompt slices are implemented
as described below; concurrent GPU prefill remains deferred.

## Policy and numerical contract

`INKLEBERRY_SERVE_POLICY=latency` is the default. It preserves the existing
`INKLEBERRY_SERVE_PROFILE=ar|fixed|adaptive` singleton path, including explicitly
configured speculation and prefix caching. It adds no cohort wait.

`INKLEBERRY_SERVE_POLICY=throughput` opts into physical B2 `grouped-mma-v1`.
It requires the `ar` weight profile, greedy sampling (`temperature=0`) and disabled
prefix caching. Incompatible configuration fails before startup; incompatible
HTTP sampling returns 400. Both provider tables must negotiate successfully before readiness; a provider
without the incremental lifecycle cannot serve this throughput policy. Unsupported providers cannot silently fall back to singleton.

The composition root gives every admitted request an explicit immutable MMA
extension. Cohort membership never chooses arithmetic. A solo throughput request
retains padded B2 execution. A worker uses one policy for its entire lifetime;
mixed numerical profiles in one worker are deliberately unsupported. Clients can
check the `X-Inkleberry-Execution-Profile: grouped-mma-v1` success-response header
and `ifn_serving_throughput_enabled` metric. `active_jobs` counts requests (up to
two), not GPU execution owners (one).

Set `INKLEBERRY_SERVE_COHORT_WAIT_MS` to 1..100 (default 2). The scheduler waits
only for the oldest request's bounded window, dispatching immediately when a
second FIFO request is available. Transport tick granularity also affects the
actual wake time. Expired queue entries cannot start conversion/generation.

```sh
# Existing model paths, verified artifact hashes and private credentials remain
# external. This changes neither public routing nor an existing service.
INKLEBERRY_SERVE_POLICY=throughput \
INKLEBERRY_SERVE_COHORT_WAIT_MS=10 \
  .build/inkleberry-serve "$MODEL" "$PROVIDER" 18088 ar
```

Packaged `--serve` / `--check-config` accept the same policy fields. The existing
private credential-file and artifact-identity requirements still apply.

## Ownership, cancellation and output

The loop owns FIFO selection, principal quotas, retained slots and HTTP state.
The worker owns provider preparation/execution/physical cleanup. Each member keeps
its own immutable envelope, generation ID, cancellation gate, SPSC output ring,
deadline, callback context, usage and terminal record.

Callbacks copy bounded events and return promptly. A full ring cancels that member
instead of waiting for its client; it cannot stall a peer's native callbacks.
The HTTP pump independently handles socket backpressure and disconnects. Routine
member cancellation does not make the worker unready. Provider/notification
failure does. Admission accounting includes active and completed-but-retained
members, preserving total and per-principal limits.

A finished member now publishes its result, retires through the provider lifecycle
and closes its request independently. Its HTTP response can finish and its input
job slot can be reused while a peer still runs. This is not GPU-lane refill: the
new request remains queued until the existing cohort owner is physically closed.

The worker masks a released cohort entry before publishing `done` and never visits
that job slot again, including error cleanup and retry. The loop may then reclaim
its ring/envelope and admit another generation into that slot. The existing active
owner/worker guards block dispatch until shared cleanup succeeds. `active_jobs`
counts members whose individual cleanup is incomplete; it can reach zero while
the shared owner is still closing. That count is not dispatch authority.

Failed member retirement or request close retains its envelope until cleanup is
proved. Failed shared close retains the owner and blocks new cohorts; it does not
rewrite results or revisit storage belonging to already-retired members. Cleanup
retry never reruns inference. Unknown handle loss remains fail-closed. Existing
bounded process supervision handles unrecoverable provider failures.

Per-request queue/run/first-output timings remain wall-clock observations. A
cohort's wall time must not be summed and advertised as singleton decode time:
cohort records deliberately leave `decode_valid` clear. Client-side qualification
reports end-to-end/first-output distributions separately from native decode rates.

## Verification

```sh
make serving-batch-check serving-batch-http-check
make serving-sanitize serving-thread-sanitize
make formal-serving-cohort-check  # existing pinned IFN_TLA_JAR / IFN_JAVA
make check install-check install-contract-check
```

CPU tests use the real lifecycle/HTTP implementation and an explicitly labelled
public-provider double. They cover FIFO wait/solo dispatch, two distinct streams,
independent cancellation and deadlines, rejection, stalled-writer isolation,
shutdown, exact usage/SSE terminals, and retained failed close. The double cannot
qualify GPU arithmetic or performance.

`ServingCohort.tla` extends the existing provider/native retirement models. It
checks per-member close/done before input release, stale-worker exclusion after
slot reuse, and separate owner-release authority before dispatch. Negative early-release, stale-visit and premature-dispatch models must fail;
early HTTP retirement/reuse, a retained owner with zero live jobs, and failed
cleanup recovery must be reachable. Existing per-request cancellation/seal and per-ring SPSC proofs retain
their scope. This is bounded protocol verification, not a proof of arbitrary C,
CUDA, TCP scheduling or future dynamic slot reuse.

`tools/qualify_cohort_http.py` provides the separate, guarded native gate: one
loaded server, solo-versus-cohort signatures, five measured repetitions after
warmup, independent SSE disconnects, recovery, usage, lifecycle observations,
resource stability and clean termination. `--long-output --long-cases copy extraction`
adds strict sustained-output checks; `--tools` pairs tool-call streams with ordinary
text and checks tool-result continuation. The
[RTX evidence](validation/fixed-cohort-http-2026-12-05.md) records executed cases and
a separate strict JSON baseline failure. Earlier M1/M2 results do not qualify HTTP.

## Bounded prompt slices with refill

When throughput and refill are enabled, bounded prompt slices are enabled by
default and require provider ID7. Missing or incomplete ID7 fails readiness; there
is no silent fallback. Set `INKLEBERRY_SERVE_PREFILL_SLICES=0` before startup to
explicitly select synchronous ID6 admission for compatibility or debugging.
Explicit `=1` remains supported. Default latency/singleton serving and fixed
cohorts without refill are unchanged. Direct lifecycle-library callers still
select `ifn_serving_config.prefill_slices` explicitly.

The GPU worker advances ready decode before at most one existing bounded prompt
slice per boundary, alternating pending lanes. Queue selection remains FIFO on
the caller loop. Prompt slices are at most 2048 tokens, not a wall-clock guarantee.
Cancellation and request deadlines still apply to pending prompts; slow readers
retain independent bounded output rings and cannot retain a released HTTP input.
Shutdown drains or cancels pending requests before releasing the shared owner.

`ifn_serving_prefill_slices_enabled` reports the selected mode and
`ifn_serving_prefill_slices_total{slot="0"|"1"}` counts completed slice calls,
including a cancellation observation. These are operation counts, not prompt-token
counts or per-user labels. The existing synchronous refill mode remains available
for controlled comparison. No kernels, provider arithmetic or Keel changes.

## Explicit MTP1 serving

Set `INKLEBERRY_SERVE_POLICY=throughput` and
`INKLEBERRY_SERVE_PROFILE=mtp1` to select `grouped-mma-mtp1-v1` with verified
`nvfp4-mtp` weights and exactly one learned proposal per lane. Supply
`INKLEBERRY_MTP_SHA256` as well as target/tokenizer hashes. Keep
`INKLEBERRY_SERVE_REFILL=0`, `INKLEBERRY_SERVE_PREFILL_SLICES=0` and
`INKLEBERRY_SERVE_PREFIX_CACHE=0`; unsupported combinations fail configuration.
The existing `ar` throughput and latency defaults remain unchanged.

The lifecycle accepts a copied, bounded opaque execution-profile identity and
checks it against provider capabilities before binding. HTTP reports that same
identity in its response header. Only the composition root maps `mtp1` to model
weights and the explicit provider selector; generic scheduling and transport do
not interpret MTP, quantization or draft acceptance. One/two active members use
the same numerical profile. ID5 retirement, independent cancellation, deadlines
and bounded output rings are reused. Dynamic MTP admission/prefill is not enabled.

Native executor evidence is recorded in
[the MTP1 qualification report](validation/mtp-executor-2026-12-08.md).
Integrated provider/HTTP qualification is a separate promotion requirement.

## Persistent MTP1 qualification

The existing owned-process runner also supports a fixed-cohort MTP1 soak:

```sh
# Supply the existing verified tokenizer/target/MTP hashes externally.
python3 tools/qualify_cohort_http.py \
  --server /external/build/inkleberry-serve \
  --provider /external/build/libinkleberry_backend.so.1 \
  --counter /external/build/context-tokens --model /external/model \
  --gpu APPROVED_GPU_UUID --source-revision FULL_COMMIT_SHA \
  --profile mtp1 --soak --repetitions 1 --output /external/new-short-run
# For endurance, replace --repetitions 1 with --seconds 28800.
# Attested source archives additionally require --source-manifest PATH.
```

`tools/fixed_cohort_soak.py` owns fixed-mode workload generation/regrading;
`tools/cohort_soak.py` retains AR sliced-prefill coverage and shares its telemetry
and canonical wire/task validation. Neither modifies execution or scheduling.
MTP1 automatically enables the existing tool adapter and keeps refill, sliced
prefill and prefix reuse off. The manifest records a 100ms maximum cohort wait,
20s request deadline, 5s queue wait and 5s stalled-writer limit. These are explicit
qualification settings, not new production defaults or resource quotas.

One loaded worker runs seeded complete cycles of solo JSON, concurrent copy and
extraction, tool round-trips with a peer, active cancellation with observed live
peer continuation, a two-second reader pause, and an intentionally long deadline
stream. Cancellation follows visible output on both lanes, not a guessed sleep.
The deadline input and remaining output budget are checked with the canonical
counter against the 32K reservation; missed/incorrect injections fail the run.
No pending-prefill, refill or concurrent-prefill coverage is claimed in this mode.

Every episode checks its recovery probe and clean idle accounting. The independent
regrader also checks task/tool oracles, usage, unique identities, native terminal
records, complete seeded coverage and requested duration. Ordinary request errors
never count as successful injections. Resource checkpoints compare equivalent
post-warmup cycles; raw half-second samples and hourly per-workload latency
summaries are retained. The known free-form JSON-compliance failure remains in
[the earlier report](validation/mtp-serving-2026-12-08.md); the solo JSON here
means HTTP JSON framing, not a new constrained-generation guarantee.

Run only on an approved idle GPU. Retain the seed, manifest, wire/history/logs and
all failures externally. An owned controller must restore any hsctl-paused service
on completion/failure. A short regression is not eight-hour evidence; a running
campaign is not a pass. Existing runtime numerical profiles and kernels remain
unchanged.
