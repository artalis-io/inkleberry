# Deadline settlement and cleanup verification

This sixteenth host scope closes a composition gap between existing admission,
native cancellation and retirement checks. It adds no runtime policy, public API,
Keel, CUDA or numerical changes. It verifies the serving core against the public
provider contract; the earlier models remain separate obligations, not imported
whole-program theorems.

## What was already covered

[Admission](formal-admission.md) checks queue expiry, sampled dispatch eligibility,
stop checks around creation/run and stale IDs. [Cancellation](formal-cancellation.md)
checks the native cancellation/seal race. [Retirement](formal-retirement.md) checks
cleanup-before-release and generation reuse. [Preparation](formal-preparation.md)
checks owned deferred inputs and interruption. Host clock tests independently check
monotonic samples and tick conversion. This scope reuses admission/retirement test
targets instead of copying their suites.

The missing evidence was settlement at their boundary: a deadline can publish a
provisional stop while the native provider has already sealed success, or a
callback can observe that stop and cancel before `request_cancel` returns
`TOO_LATE`. Those cases require different outcomes.

## Contract and source mapping

`formal/deadlines/source-map.json` pins `src/serving/core.c`, the public serving and
provider headers, lifecycle contract and HTTP caller context. Hashes never refresh
automatically. The reviewed source boundaries are:

| Model action | Existing source operation |
| --- | --- |
| QueueEnd / Dispatch | `queued_end`, `tick`, sampled `dispatch` eligibility |
| CheckCreate / Create / Publish / CheckRun | worker deadline checks, provider call and published-pointer mutex |
| LoopLock / LoopRead / LoopStop / LoopReply / LoopUnlock | cancellation gate, prior reason load, first-cause CAS, provider disposition and unlock |
| Callback / NativeSeal / NativeReturn | serving emit deadline check and assumed native cancellation/seal contract |
| SealResult | worker unpublishes the request and resolves the provisional late reason under the gate |
| Close / Terminal / RetryClose / Finish | close result, terminal publication, retained cleanup and final job access |
| DetachClient / Release | detached envelope and cleanup-gated poll release |

A successful native terminal discards a provisional reason only when native
cancellation lost the race. A callback-cancelled run retains its actual stop cause,
even if native cancellation subsequently reports `TOO_LATE`. Stops otherwise retain
the first cause. A close failure can still report provider failure and hold the
handle; it never grants early ownership release or starts generation again.

An expired queued request never starts native work. A clock advancing after a
successful worker check can precede a provider call; deadlines are cooperative,
not hard preemption. A hung provider does not become safe to free merely because
the HTTP client timed out. Native success sealed before a late deadline can remain
a success. These are existing semantics, not new timeout policy.

## Executable evidence

`test/formal_deadlines.c` includes the canonical core and drives public APIs with
the existing provider fixture. No runtime hook or duplicate scheduler is added.

- **64 barrier schedules:** stop during create, run, result fetch or close; deadline
  versus manual cancel; one close failure versus success; attached versus detached;
  one stop versus a second competing cause. The loop and worker are separate
  threads. Observations include final cause, whether native ran/cancelled, cleanup,
  live envelope ownership, no repeated run on close retry, and stale deadline
  isolation after reusing the physical slot. Replacement deadlines advance from
  the current clock; fake time never moves backwards.
- **Two callback races:** cancellation holds the gate while the worker callback
  sees its stop and the provider seals cancellation. Native cancel then returns
  `TOO_LATE`; the final result must retain deadline/cancel, not success or a
  fabricated provider error.
- **147 admission boundaries:** zero, ordinary and near-`UINT64_MAX` clocks; three
  queue budgets; expired/exact/adjacent/maximum absolute cutoffs. The actual submit
  API must reject overflow before addition and cap queue expiry at the total
  deadline. Rejected envelopes stay caller-owned. Private inspection reads only
  the accepted queue cutoff; it does not fabricate reachable worker states.
- **Seven compiled negatives:** strict instead of inclusive expiry, missing overflow
  rejection, missing queue cap, overwriting the first reason, retaining a late
  successful stop, clearing a callback cancellation, and ignoring generation.
  Every variant must compile and exit successfully, then fail its named independent
  Python oracle. Crashes, timeouts and compiler failures do not count as detection.

Seven Lean theorems independently require all rows and column widths and check
settlement, cleanup/reuse, callback cause and absolute arithmetic. Five finite
proofs have no axioms; two general natural-number bounds use only `propext` and
`Quot.sound`. Deleting a critical schedule row must fail coverage. General bounds
also justify checked arrival-plus-budget arithmetic when its subtraction guard
holds; this is not a new proof of the HTTP parser or transport adapter.

TLC explores six positive configurations: deadline/manual causes, successful/failed
close, callback/no-callback execution and attached/detached completion. Four faulty
variants must violate the named first-cause, cancelled-cause, late-settlement or
cleanup-ownership invariant with ordered traces. Five witnesses establish late
success, callback cancellation followed by late disposition, detached failed-close
retention, queued expiry and accepted active deadline cancellation.

## Bounds and reproduction

The model has one job, one serialized loop, one worker, one explicit cancellation
attempt and at most one failed close before successful retry. The relative clock
ranges from 0 to 3, with queue cutoff 1 and total cutoff 2; 0 means admission time,
not the invalid absolute clock value 0. Gate acquisition, prior observation,
first-cause CAS and native disposition are separate actions. Worker check/call and
native seal/return remain separate where another actor can intervene.

Native run results in this model are success or cancellation; other provider-run
errors retain their existing failure/cleanup tests. Provider health is assumed
until the modeled close failure.

Detach is modeled after the explicit stop completes; repeated cancellation and
slot reuse rely on earlier models plus the new C schedules. Progress assumes
returning provider calls, continued polling/retry and weak fairness of enabled
steps. It does not prove OS scheduling, recovery from process/device failure,
monotonic-clock implementations, arbitrary provider violations or native numerical
behavior. The unmodified HTTP tests retain timeout-to-response integration.

```sh
make formal-deadlines-data-check
IFN_LEAN=/path/to/lean IFN_JAVA=/path/to/java \
IFN_TLA_JAR=/path/to/tla2tools.jar \
IFN_FORMAL_OUTPUT=/absolute/new/evidence make formal-deadlines-check
```

Proof tools reuse `formal/cancellation/tools.json`; versions/checksums are checked.
The output directory must be new. Raw logs and a JSON summary stay there; the
maintained receipt is
[formal-deadlines-2026-12-02.json](validation/formal-deadlines-2026-12-02.json).
Normal host, HTTP sanitizer, source-package and mandatory proof CI checks retain
these regressions.

Five-question self-review: first-cause and provisional native settlement remain
separate; exact clocks and overflow have independently stated rules; timeout and
detachment preserve worker ownership until cleanup; model steps follow the actual
mutex/atomic boundaries and compiled faults fail independent oracles; runtime
policy remains solely in the existing core. No independent reviewer was used.

## Closeout

This completes the currently planned lifecycle-model pass. The next step is one
coverage review of the sixteen scopes and their shared assumptions, not another
open-ended series of models. Further proofs should be driven by a concrete risk
or a change to an owning boundary. Existing fuzzing, sanitizer, installed-consumer
and native qualification checks continue alongside these bounded host proofs.
