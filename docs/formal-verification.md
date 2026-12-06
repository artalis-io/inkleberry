# Formal verification coverage

Reviewed 2 December 2026. Sixteen host protocols have source-pinned TLA+/Lean
verification, actual-C regressions and executed negative variants. Each guide
records exact bounds, fairness/ownership assumptions and its dated receipt.
This index describes those scopes; it does not extend an old GPU result to a
new build or claim a whole-program/compiler proof.

| Protocol | Main property | Scope and evidence |
| --- | --- | --- |
| Cancellation and sealing | Accepted cancellation and completion have one authoritative disposition | [Cancellation](formal-cancellation.md) |
| Retirement and slot reuse | Cleanup precedes release; old generations cannot affect a new owner | [Retirement](formal-retirement.md) |
| Notification acknowledgement | Coalesced hints cannot hide durable work across clear/recheck | [Notification](formal-notification.md) |
| HTTP output flow | Bounded retries preserve frames; partial errors cannot replay bytes | [HTTP flow](formal-http-flow.md) |
| Shutdown | Admission freezes; native cleanup and join precede destruction | [Shutdown](formal-shutdown.md) |
| Provider startup | Partial setup cannot publish a ready worker or release a live module | [Startup](formal-startup.md) |
| Admission and handoff | Queue/principal limits, deadlines, cancellation and dispatch agree | [Admission](formal-admission.md) |
| Prefix reuse | Trusted scope and reset state control reuse; failed reset fences the session | [Prefix cache](formal-prefix.md) |
| Provider handles | Parent charges and cleanup ownership survive failures and retries | [Handles](formal-handles.md) |
| Deferred preparation | Owned input survives prepare/create/run/close and interrupted publication | [Preparation](formal-preparation.md) |
| SPSC output ring | Complete payload publication, safe reclamation, FIFO and counter fence | [Ring](formal-ring.md) |
| Allocator budgets | Header-inclusive CAS reservation, exact rollback and retained free charge | [Budgets](formal-budget.md) |
| Streaming filter | Terminal/reset state, callback ownership and selected buffered-byte partitions | [Streaming](formal-stream.md) |
| Deadline settlement | Deadline/native seal arbitration, retained cleanup and absolute clock bounds | [Deadlines](formal-deadlines.md) |
| Tool framing | Pending-output guards, finish/drain ordering, fragments and call IDs | [Tool framing](formal-tools.md) |
| Artifact extents | Checked arithmetic, validated spans and admission/cleanup ownership | [Artifact extents](formal-extents.md) |

## What the checks establish

TLC explores the enabled finite configurations to completion and separately checks
conditional progress. Named buggy configurations must fail the intended invariant
with the required ordered events; witnesses establish important paths are reachable.
Lean proves independent policy/coverage propositions over actual C observations,
with proof dependencies printed and checked. Removing a critical row must fail
coverage. Compiled C mutations must execute and fail the named oracle: a compile
failure, crash or timeout is not successful detection. Whole-source hashes require
manual mapping review when production code changes.

The ordinary host suite and HTTP sanitizer suites retain the C/source checks.
`Lifecycle protocols (TLC and Lean)` runs the proof targets separately with shared
checksum-pinned tools. Commands and raw-evidence locations are in the individual
guides and `docs/validation/formal-*-2026-12-02.json`. Proofs assume the documented
caller topology and external-operation contracts. CPU provider doubles establish
lifecycle behavior, not native CUDA execution or numerical fidelity.

The [eight-hour RTX receipt](validation/serving-endurance-2026-12-01.md) complements
these proofs with real HTTP/native execution at its exact measured revision.
Later changes retain their own regressions and do not inherit that run merely
because the protocols are verified. The notification acknowledgement fix and the
subsequent source-layout changes are later than the measured endurance source.

## Closeout and further verification

The planned pass and [coverage closeout](formal-closeout.md) are complete. The
closeout maps proof/test/assumption boundaries and records CI timings and three
historical maintenance findings, now [resolved](formal-maintenance.md). The
existing `cancellation` status is required by branch protection alongside the
original five checks; strict checking and administrator enforcement remain enabled.

No new model is scheduled automatically. Further work should start with a concrete
risk or a changed owning boundary. Preserve fuzz, sanitizer, real-device and
installed-consumer evidence alongside these bounded models; they are not a
whole-program C/compiler or CUDA numerical proof.

### HTTP scheduler lane refill (M4.6)

`make formal-serving-refill-check` extends `ProviderRefill` with FIFO loop-to-worker
mailboxes, independent HTTP input generations, released-lane masks and shared-owner
closure. TLC checks 168,796 reachable states; deliberate dropped-handoff and stale-visit
mutants violate their safety invariants. Witnesses exercise active-peer admission
and final owner retirement. Existing native/provider Lean guard proofs remain in
their original scope; this new scheduler refinement is TLC-only. The bounded model
does not prove arbitrary C11 execution, fairness, transport behavior or numerics.
C/socket and sanitizer tests provide the implementation connection.

### Private bounded prefill (M4.7)

`make formal-prefill-slices-check` refines the existing `LaneRefill` domain with
pending prompt ownership, two abstract slices and synchronized decode activation.
TLC checks 18,422 reachable states. Premature terminal publication is detected by
a mutant; interleaved peer decode and failed-owner cleanup have witnesses.
This extension is TLC-only; existing Lean guard proofs retain their own scope.
It does not prove model arithmetic, arbitrary C11 execution or latency fairness.
The [RTX report](validation/prefill-fairness-2026-12-06.md) records the CPU/native
implementation connection and remaining provider/HTTP gate.


### Bounded provider prefill (M4.8)

`make formal-provider-prefill-check` refines `PrefillSlices` with provider borrows
and publication. Its 71,214 bounded states retain both pending prompts, prevent
successful premature publication and retain native borrows during failure
publication and cleanup. A negative premature-publication mutant is detected;
witnesses reach two partial prompts and failed-owner cleanup. This is TLC-only;
existing Lean ticket and cancellation proofs retain their scopes. Installed
C/C++ consumers, host failure tests and model-backed qualification provide the
implementation connection. HTTP interleaving policy remains outside this model.


### HTTP worker slice policy (M4.9)

`make formal-serving-prefill-check` refines ProviderPrefill with the worker's
round-robin cursor and decode-opportunity debt. TLC checks 66,444 bounded states;
mutants skipping decode opportunity or selecting the wrong pending lane fail.
A witness reaches two partial prompts. Existing ServingRefill separately retains
HTTP handoff/slot ownership scope. Real pending-disconnect and socket/sanitizer
checks supply the implementation connection; no wall-clock fairness or arithmetic
proof is claimed. See the [RTX report](validation/http-prefill-2026-12-06.md).

The [continuous-lifecycle coverage pass](formal-continuous-lifecycle.md) extends
this same model to 132,858 bounded states with drain fencing and reachable stale
actions. Its dated receipt supersedes the earlier slice-only state count for the
expanded model, without adding liveness or numerical claims.


### Diagnostics logger (separate follow-up scope)

The [logger protocol](formal-logger.md) has its own TLA+ state machine, Lean
modular-arithmetic/actual-C observations and C write/shutdown schedules. It is not
the serving output-ring proof and does not change the historical sixteen-scope
closeout counts. It distinguishes accepted, dequeued, confirmed written,
queue-flushed and discarded records; durable persistence is outside the interface.
The [dated receipt](validation/formal-logger-2026-12-06.json) records executed
checks. A fresh mixed-cohort endurance pass remains mandatory.
