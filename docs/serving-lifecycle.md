# Serving lifecycle core (experimental POSIX)

The later [HTTP/transport stage](serving-transport.md) now composes this core
with a replaceable network table; the stage-1 evidence below remains scoped to
the lifecycle itself.

`libinkleberry-serving.a` is an optional, independent C11 library consuming the
negotiated public inference provider table. It has no HTTP, JSON, Keel, CUDA,
model mathematics, evaluation dependency or thread creation. The existing inference
libraries, numerical defaults and amalgamation are unchanged.

The caller supplies one serialized loop and one worker, bootstraps the pinned model
and prepared session on that worker, then binds borrowed handles. The table and
provider remain loaded until the worker is joined and the core destroyed. Binding
requires ABI 1.1, ready model/session handles, text-chat capability and nonzero run
limits. Lack of capability fails before admission.

## Ownership and scheduling

These steps describe singleton dispatch. For two requests under one
execution owner see [cohort serving](fixed-cohort-serving.md).

1. Configure an injected aligned allocator, thread-safe monotonic clock and bounded
   nonblocking notification hook. This core does not choose resource defaults.
2. Construct an immutable **owned** envelope: every input/message/stop/extension span
   must survive until retirement. `owned_bytes` is a caller attestation, not pointer-
   graph validation. The transport must enforce parsing/body/envelope budgets first.
3. `submit` atomically reserves a registry slot, principal charge, FIFO queue entry
   and fixed-size output ring before transferring envelope ownership. Principal
   bytes are copied. Failure leaves the envelope with the caller.
4. The loop calls `dispatch`; the worker calls `worker_step`. Only one job can occupy
   the native slot. Native tokenization/request creation occurs on the worker.
5. Notifications are hints. The loop drains chunks with `read`, observes the reserved
   result with `result_get`, and uses clear-and-recheck `ack` until caught up.
6. `retire` detaches the transport and cancels unfinished computation. `poll` releases
   the ring/envelope only after native cleanup. The envelope `release` receives
   `(owner, owner)` and runs exactly once on the loop; it must not reenter the core.

Completed-but-draining jobs remain charged to their principal and global registry.
A new generation ID is assigned on every admission; stale IDs cannot affect a
reused slot. Callers leave cache scopes empty. When [prefix reuse](http-prefix-cache.md)
is enabled, the worker derives the scope from the verified principal.
The core accepts chat input with text output or token IDs with raw token
output. Model adapters handle tool framing and image attachments.

Copied chunks use one producer and one consumer with release/acquire publication.
They preserve provider kind, sequence and UTF-8 bytes. Small-buffer reads do not
consume data. A full ring cancels the job without waiting for the reader or losing
its separate terminal result. Output payloads never borrow provider callback memory.

## Cancellation, failure and shutdown

Cancellation pins the published native request under a short private mutex, preventing
close/free races. Before publication, a stop flag prevents generation after creation.
Native `TOO_LATE` cannot rewrite a successful completion. If the callback already
observed the stop and cancelled generation before native cancellation returned
`TOO_LATE`, the cancellation cause is retained. Copied run, close and cancellation
errors survive native handle destruction.

Queue and total deadlines are absolute; dispatch never refreshes them. The worker
also checks the total deadline before and after request creation. A queued
cancellation never enters the provider.

Readiness is bound, healthy and not draining; `submit` and `dispatch` share the
gate. A stopping active job does not make the core unready, with or without a
cohort policy: while a cancelled run unwinds, new work is admitted (subject to
the queued, retained and per-principal limits) and waits in the queue, and
`dispatch` answers `BUSY` until the slot is free. If the unwinding leaves the
session unusable (a failed native cancel, or a run that ends in anything but a
cooperative cancellation), healthy is cleared before the slot is released, so
queued work fails closed at the next tick without entering the provider
(formal/admission).

| Outcome | Disposition |
| --- | --- |
| EOS/stop/output limit, close succeeds | Slot reusable; response remains retained until retired |
| Invalid/unsupported/over-budget request or request-allocation failure before run | Rejected terminal, no replay, healthy session remains reusable |
| Cooperative cancellation, successful cleanup | Same session reusable; cancelled work is not resumed |
| Unexpected BUSY, native run/result error, poisoned/pending-cleanup error, malformed event/result or broken notification | Admission/readiness fails; no automatic replay or recovery |
| Failed native close with retained handle | Slot remains occupied; subsequent step retries **close only**, preserving original errors |
| Failed close without a recoverable handle, unresponsive provider | Slot cannot be reused; external bounded supervisor must fence the whole process |

After poison, queued jobs fail closed when the loop ticks/polls. A caller may unbind
only after active work ends; recovery must reinitialize/verify the pinned native
handles explicitly. Rebinding is not evidence that a broken GPU context recovered.

`shutdown` stops admission and cancels queued/active work. The HTTP coordinator
calls it only when its drain cancels (the drain limit or a second stop); until
then a stop closes admission at the HTTP layer and admitted work keeps
dispatching. An unusable session is not shut down: the core fails what it holds
with reason `provider`, and `ifn_serving_failed` (bound and not healthy) lets the
coordinator end its loop for a process restart. Continue loop pumping,
worker cleanup and notification retirement, then join/unbind the worker, retire all
jobs, acknowledge hints and destroy. Never force-free a live request/session or
cancel a native thread. A process supervisor owns the finite cleanup grace; the
library deliberately does not kill processes or create a watchdog thread.

The loop's transport must separately enforce stalled-output timeouts, socket/write
budgets, header/body limits and retirement of external watchers/callbacks. This
stage does not qualify Keel, network streaming, GPU inference or Windows serving.

## Build and validation

```sh
make serving serving-check
make serving-sanitize SAN_CC=clang
make serving-thread-sanitize SAN_CC=clang
make serving-install-check
```

`check` includes lifecycle tests and a bounded unresponsive-worker shutdown drill on
POSIX. Linux sanitizer CI also runs them; thread-sanitizer CI includes the focused
TSan target. Windows inference builds remain unchanged; this adapter is not built
there. `install-serving` explicitly installs the separate archive and header; it
is not silently added to the inference runtime or its ABI/amalgamation.
`uninstall-serving` removes only the optional archive/header at the configured paths.

The deterministic fake provider uses condition-variable barriers, not sleeps, for
create/run/result/close/cancel/notification ordering. Regression coverage includes:

- FIFO, single active slot, global queued/retained limits and principal charges
  while responses drain; unsupported capability/configuration rejection.
- Queued cancellation without native calls; cancellation/disconnect/deadline on
  both sides of request publication; deadline expiry during preparation.
- Late cancellation against success and cancellation racing completion/close;
  stale IDs after slot reuse; no close while cancellation holds the pointer.
- Ring saturation with reserved completion, copied UTF-8/sequence/kind, small reads,
  wake coalescing and clear-and-recheck races.
- Every core allocation failure, request-creation OOM/rejection, native run/result
  errors, notification failure, cleanup retry and preserved error records.
- Shutdown during preparation, execution and draining. The isolated hung-provider
  drill proves the slot remains retained until process fencing; its supervisor
  kills owned descendants while preserving an unrelated sentinel process.

These are lifecycle/ownership tests. Real sockets, model-backed parity/performance
and a compatible external harness are the next two stages in
[the serving contract](serving-contract.md).

## Executed validation — 29 November 2026

- Controller/macOS ARM64: focused lifecycle and supervisor checks, ASan/UBSan,
  TSan, installed C consumer, full host/ABI/install regressions and lint.
- core-1/Linux AMD64: GCC lifecycle and supervisor checks, installed consumer,
  Clang 18 ASan/UBSan and TSan. No GPU or inference services were touched.
- Existing inference/provider ABI, numerical defaults, kernels and goldens unchanged.
- Real HTTP/SSE, GPU-backed serving and external-harness integration are not executed
  at this stage; they remain separate acceptance gates.

The [machine-readable validation record](validation/serving-lifecycle-2026-11-29.json)
identifies tested source inputs and separates executed checks from pending stages.

## Optional fixed cohorts

[Fixed-cohort serving](fixed-cohort-serving.md) adds explicit throughput-policy
admission, independent member retirement and a shared owner-close barrier before
dispatch. Released job slots may be reused by the loop; the worker masks them
before done and never visits their new generation. Existing latency behavior is
unchanged. Per-request cancellation and per-ring ownership stay independent.

Explicit `INKLEBERRY_SERVE_REFILL=1` enables [HTTP lane refill](design/http-lane-refill.md)
through ID6. The loop may dispatch FIFO work into worker-offered vacancies during
an active owner. The worker claims only bounded handoffs, never the loop queue.
Each handoff is closed or consumed before owner cleanup; request retirement and
HTTP input release remain independent of provider owner lifetime.
