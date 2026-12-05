# Fixed-cohort HTTP serving (M3)

The optional throughput policy connects the existing HTTP coordinator and bounded
FIFO scheduler to the discovered provider batch v-table. Keel remains behind the
transport interface. No kernels, numerical profiles or singleton goldens change.
Continuous admission, slot reuse during execution and concurrent/chunked prefill
remain M4 work.

## Policy and numerical contract

`INKLEBERRY_SERVE_POLICY=latency` is the default. It preserves the existing
`INKLEBERRY_SERVE_PROFILE=ar|fixed|adaptive` singleton path, including explicitly
configured speculation and prefix caching. It adds no cohort wait.

`INKLEBERRY_SERVE_POLICY=throughput` opts into physical B2 `grouped-mma-v1`.
It requires the `ar` weight profile, greedy sampling (`temperature=0`) and disabled
prefix caching. Incompatible configuration fails before startup; incompatible
HTTP sampling returns 400. The provider extension must negotiate successfully
before readiness. Unsupported providers cannot silently fall back to singleton.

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

M3 intentionally has a completion barrier. A short member can stream its output
but its terminal result waits for the cohort run to return. Native close happens
before either request may close; all cleanup must succeed before envelope release
or new dispatch. Failed cleanup preserves both members and retries cleanup only,
never generation. Published terminal records remain immutable. A provider that
loses a handle while reporting failed close cannot establish retirement and
remains fail-closed. Existing bounded process supervision handles unrecoverable
provider failures; no unsafe resource release is introduced.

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
checks that transport detachment or one member's terminal state cannot authorize
input release before shared physical retirement. A negative early-release model
must fail; peer progress during cancellation and cleanup-failure recovery must be
reachable. Existing per-request cancellation/seal and per-ring SPSC proofs retain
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
