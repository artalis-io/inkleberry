# Formal verification coverage

Reviewed 2 December 2026. Twelve host protocols have source-pinned TLA+/Lean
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

## Useful next scopes

These are opportunities for additional formal evidence, not reported defects.
Audit the existing tests before adding another model; keep one scope per milestone.

1. **Streaming filter lifecycle.** `src/model/stream.c` is outside these twelve
   models. Pin finish idempotency, sticky-error/reset behavior, callback stop and
   rejected reentry, then relate buffered UTF-8/overlapping stop prefixes to emitted
   bytes and counters. Reuse the existing 90 independent Unicode/stop fixtures,
   partition fuzzing and public stream tests; add only missing formal/actual-C
   cases. See [the stream contract](conversation-streaming.md).
2. **Artifact extent arithmetic.** A focused Lean proof could connect validated
   tensor dimensions, element sizes and file offsets to bounded reads/uploads.
   Reuse existing malformed-checkpoint, allocation-fault and parser fuzz tests.
   Check the actual reader/decoder paths before selecting a finite policy domain.

Neither requires changing kernels, numerical defaults, Keel or production services.
Broad model capability and operator-owned machine recovery are separate concerns;
engine-introduced numerical regressions and error/resource handling remain engine
responsibilities.
