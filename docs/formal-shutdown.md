# Graceful shutdown and teardown ownership: fifth formal lifecycle

**Question:** can stop, shutdown expiry, destroy retry or a delayed callback free
job, HTTP, transport or provider state while another actor can still use it?

The covered production paths pass. No production source, public ABI, Keel code,
CUDA, numerical default or golden changes. Tests reuse the previous HTTP-flow
fixture through an injected transport table; no second coordinator is introduced.

## Existing behavior and ownership boundaries

| Transition | Authoritative source |
| --- | --- |
| Request stop | `ifn_http_stop`, `src/serving/http/server.c`: counted request (at most two) plus nonblocking wake; not synchronous drain application |
| Apply drain | `ifn_http_pump`: the first stop, or an unusable session (`ifn_serving_failed`), sets closing; readiness/admission close on loop application while admitted work keeps dispatching |
| Cancel queued/active | `ifn_http_pump` calls `ifn_serving_shutdown` only at the drain limit (`shutdown_ns` after the stop) or on a second stop; an unusable core fails its own jobs. Queued work then ends without provider execution; active work is cancelled or allowed to finish cleanup |
| Drain response | Accepted transport bytes remain independent of native completion; wait for drain/close or the cancel grace, min(`shutdown_ns`, 5 s) after cancellation |
| Deadline | Pump stops the network loop and reports incomplete shutdown (or an unusable session); it does not fabricate native completion or authorize force-free |
| Retire payload | Closed connection, or explicit destroy after loop exit, requests core retirement. Reclamation waits for native done, not merely a terminal result |
| Unbind | `ifn_serving_worker_unbind` rejects active/busy work and clears borrowed provider references; it does not join a thread |
| Destroy core | `ifn_serving_destroy` refuses bound, worker-busy, retained or pending state |
| Destroy HTTP | Refuses a running loop; can make retirement progress before returning BUSY. After core destruction, transport destroy retires its callbacks while HTTP context/jobs array remain alive; only then are those contexts freed |
| Join/unload | `apps/serve/serve.c`: worker unbind and provider closes; join; HTTP destroy; module unload. Failed provider/native teardown retains the mapped module until process fencing |

Stop is an asynchronous request. Admission may still occur before the loop applies
it; tests do not invent an immediate cross-thread admission barrier. Repeated stop
on a live handle and destroy on a NULL handle are safe. A freed non-NULL pointer is
not a valid handle.

BUSY is not a transaction rollback: destroy can retire already-completed jobs
before a later guard prevents final destruction. What must remain alive is the
storage still required by workers and callbacks.

Job payload lifetime and callback-context lifetime are different. After loop exit,
explicit destroy may retire a completed job even while an abort-close callback is
still queued. That callback uses an ID and HTTP context, not a borrowed frame.
Transport destruction must quiesce callbacks before the HTTP context is freed.
A deterministic fake delivers a queued close during transport destroy to exercise
this ordering under sanitizers.

**Join is a caller precondition.** The core owns no thread and cannot infer that
`pthread_join` happened from its flags. The model and C consumer enforce that
obligation; the finite API proofs do not pretend it is an internal API guard.
The generic transport's no-callback-after-destroy/quiescence contract is assumed,
not proved for Keel.

## Graceful drain (2026-12-10)

The first stop no longer cancels: it closes admission at the HTTP layer and
admitted running and queued work keeps being dispatched and answered (with a
cohort policy, a running fixed cohort or refill keeps admitting queued work as
before, since the core is not draining). The coordinator cancels, through
`ifn_serving_shutdown`, only when `shutdown_ns` has elapsed since the stop or a
second stop arrives. A bound worker whose session is unusable
(`ifn_serving_failed`: bound and not healthy) closes admission, lets the core fail
what it holds with reason `provider` (no shutdown call) and, once every response
is retired, ends the loop with a failure; `ifn_http_unusable` reports it and
`inkleberry-serve` exits 1. After cancellation the remaining jobs have
min(`shutdown_ns`, 5 s) to retire, or the loop ends failed. This ports Jev Bush's
serving 0.5.1 drain (artalis-io/jev-bush#43) onto this coordinator.

The C driver exports the coordinator's decisions from one admitted, not yet
dispatched job over 16 states (bits: 1 first stop, 2 second stop, 4 drain limit
reached, 8 unusable session): `drain_close` (admission closed), `drain_dispatch`
(the job dispatched) and `drain_cancel` (the job cancelled with reason shutdown or
provider). The model reads them as `DrainClose`, `DrainDispatch` and
`DrainCancel`.

## TLA+ protocol and assumptions

`formal/shutdown/Shutdown.tla` keeps stop-requested, drain-applied, loop-running,
job done/detached/closed, worker-busy, final wake, binding, provider-close, worker
exit/join, core destruction, transport quiescence and HTTP/module release separate.

`draining` is the coordinator's closed admission and `cancelling` its cancellation:
`SecondStop`, `Limit` and `Fault` (an unusable session) set the drain mask,
`Escalate` cancels when the C-exported `DrainCancel` table says so, and
`FinishQueued` lets an admitted queued job complete after the stop while
`DrainDispatch` allows it. `Escalations` turns second stops and the limit off for
the liveness configurations that must finish queued work without them.

Positive runs cover one active request, active plus queued requests (finishing
the queued job after the stop), active plus queued requests with escalations
(`cancel`), an unusable session (`fault`), one native request-close failure
followed by retry, and a permanently paused provider. Safety
checks no admission after drain, no job free before cleanup/detach, no core free
with live guards, joined teardown, HTTP context after transport quiescence,
provider/module ownership ordering, no cancellation before the limit, a second
stop or a failure (`NoCancelBeforeLimit`), and a failed loop after an unusable
session (`UnusableFails`).

Conditional release progress assumes fair loop/caller retries, eventual client
close/drain, successful native/provider cleanup and worker join. The permanently
paused run instead requires loop exit with failure **and retained state**; it does
not require successful release. Process termination and GPU/host recovery are not
modeled. The CLI's restart policy is distinct from a library consumer explicitly
retrying cleanup.

Four faulty variants must fail named invariants: ignoring caller join, treating a
deadline as cleanup permission, reopening admission during drain, and freeing the
HTTP context before transport quiescence. `MC_Buggy_Cancel` restores the old
cancel-on-first-stop rule and must violate `NoCancelBeforeLimit`;
`witness-finish` must reach a queued job finished after the stop. Negated witnesses reach timeout with an
unfinished worker, successful cleanup retry, post-drain rejection, and a late close
after core/payload retirement but before HTTP context release. Parse errors,
timeouts or unrelated failures never count as successful negative tests.

This is one bounded shutdown cohort, with one active worker and up to one queued
request. New requests are represented by their admission decisions, not a second
unbounded queue. Native mathematics and the complete C weak-memory model are
outside scope. This is not a full implementation/refinement proof.

## Seven Lean proofs over actual C entry points

The exporter includes canonical core/HTTP implementations and uses the real APIs.
Synthetic state setup is confined to the exported finite guard domains:

- Core destroy: bound, worker-busy, retained, pending — all 16 combinations.
- HTTP destroy on an empty job registry: loop-running and bound — all 4 combinations.
- Worker unbind: active and busy — all 4 combinations.
- Admission with otherwise valid empty/healthy configuration: bound and draining — all 4 combinations.
- HTTP drain from one admitted job: first stop, second stop, drain limit and unusable session — all 16 combinations, three outputs each.

Theorems check independent complete domains, one row per input, both destroy
policies, unbind policy, admission freeze, matching release/decision outcomes and
the drain policy (`drainPolicy`).
No project axioms or placeholders. A removed core-success row must fail coverage.
Compiled C mutants remove bound, draining or HTTP-running guards, cancel on the
first stop, stop dispatching once admission closes, or ignore an unusable
session; they must run normally but fail their corresponding named decision
oracle (the oracle checks cancellation before dispatch). These proofs cover 44
finite inputs, not arbitrary malformed server states or external join tracking.

## Deterministic C schedules

`test/formal_shutdown.c` reuses the registered HTTP callbacks and fake transport
from `test/formal_http_flow.c`. A single caller-owned worker binds, steps, retries,
unbinds and exits on explicit commands with bounded condition-variable waits.

1. Completed native output remains accepted-but-undrained during shutdown; repeated
   stop/tick preserves it, and successful drain/close completes without abort.
2. Stop twice while RUN is barrier-paused (the second stop cancels): destroy during
   actual run returns BUSY without freeing context; queued work is cancelled without
   native entry; post-drain HTTP
   and direct core admissions are rejected without transferring ownership.
3. Stop during CLOSE with one cleanup failure and deferred abort-close delivery:
   cleanup retry finishes before retirement, unbind and join. The failed close left
   the session unhealthy for good, so the loop reports an unusable session and
   failure even after the retry.
4. Shutdown expiry while RUN is paused: run reports failure; repeated destroy keeps
   native state alive. After explicit cleanup, payloads may retire while the worker
   remains bound; final destruction still waits for unbind and join. A deferred close
   is delivered inside transport destruction while its HTTP context is still valid.

Assertions cover original-pointer preservation on BUSY, required live allocations,
exactly one native run, close attempt counts, final observations, one transport
destruction, late callback safety and balanced allocation teardown. A repeated
abort request may be issued while a close callback is pending; the fake transport
handles that idempotently. No exactly-once abort-call guarantee is invented.

Existing core shutdown-at-CREATE/RUN/CLOSE, socket shutdown and intentionally
unresponsive subprocess tests remain enabled. The fake provider borrows stack
model/session handles: real CUDA session/model-close failure and dynamic module
unload are not fault-injected here. Module ordering is modeled from and pinned to
the existing composition root; no hardware recovery claim is made.

## Reproduction and maintenance

```sh
make formal-shutdown-data-check serving-http-check
IFN_LEAN=/path/to/lean-4.19.0/bin/lean \
IFN_JAVA=/path/to/java \
IFN_TLA_JAR=/path/to/tla2tools.jar \
IFN_FORMAL_OUTPUT=/absolute/new/evidence-directory \
make formal-shutdown-check
make serving-http-sanitize serving-http-thread-sanitize
```

Ordinary POSIX checks need neither Java nor Lean. Existing HTTP sanitizer targets
include this suite; mutation builds inherit compiler/linker flags. Tool pins reuse
`formal/cancellation/tools.json`. No Windows serving support is introduced.

Whole mapped sources/contracts are pinned in `formal/shutdown/source-map.json`.
Any edit requires explicit ordering/ownership review before manual hash update,
even if guards export identical constants. `tools/formal/shutdown.py --generate
--driver .build/formal-shutdown` regenerates decisions without refreshing hashes.
[The dated receipt](validation/formal-shutdown-2026-12-02.json) records executed
checks, bounds, states, timings, hashes and the external raw evidence location.
[The graceful-drain receipt](validation/formal-shutdown-2026-12-10.json) records
the same for the drain tables, model and mutants.

Self-review covered repeated/interrupted teardown, independent lifetime dimensions,
caller join versus internal guards, late callbacks, source/export/model mapping
and retained-state failure disposition. No independent reviewer was used. No
production defect was found in the covered paths; no lifecycle rewrite was needed.
