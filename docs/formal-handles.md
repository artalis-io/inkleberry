# Provider handle ownership verification

The ninth lifecycle covers model → session → request ownership in the public
inference facade. Production code, kernels, numerics, ABI and Keel are unchanged.

## Contract

A parent cannot close while it has children. Child creation commits its parent
charge before publishing the child pointer. Session creation unlocks the model
before publishing its output; request creation publishes before unlocking the
session. Both preserve the parent across publication. Child close decrements its
parent charge while holding the relevant parent lease and frees owned payloads
before releasing that lease.

Native session/weights destruction can fail. The facade then retains its handle,
CLOSING state and parent charge, and permits close retry. It cannot admit new work
through that closing handle. Session preparation distinguishes BUSY without a
native handle (retryable CREATED) from a failed attempt (FAILED, possibly retaining
a native resource). A budget rejection before native creation leaves CREATED.
Saturated child counters reject new children without wrapping.

Operation leases do not make freed pointers safe. The host must coordinate pointer
lifetime and must not race arbitrary API entry against close. Tests invoke close
only while a barrier establishes that another operation already holds a live lease.
NULL owner pointers can be closed repeatedly after successful teardown.

## C evidence and finite proofs

`test/formal_handles.c` invokes the real negotiated public provider table with the
existing native double and `formal_infer_fixture.h`. The fixture bootstraps mock
weights, not real model artifacts. The 68 exported cases cover:

| Operation | Domain | Observations |
| --- | --- | --- |
| Model close | busy × children × native failure (8) | status and pointer retention |
| Session close | session busy × children × model busy × native failure (16) | status, pointer and parent charge |
| Request close | session busy × running (4) | status, pointer and parent charge |
| Prepare | five valid states × busy × four native outcomes (40) | status, state, native ownership and parent charge |

Private guard combinations are isolated unit inputs, not claims that all are
reachable in a running engine. After recording a guard result, the exporter clears
its synthetic flags/counts solely to dispose the fixture; that is not a production
recovery procedure. Normal API scenarios do not reconcile counters this way.

Seven Lean `decide` theorems check independent complete domains, full row coverage,
close precedence, child conservation and preparation dispositions. All report no
axioms. Removing a critical row must fail coverage. Three executed C mutants omit
the model child guard, omit a session's parent decrement, or omit the running
request guard. The named independent oracle must reject each; a compilation error,
crash or hang never counts as detecting the intended defect.

Normal scenarios cover an allocation barrier before session child commitment
(model close must return BUSY even with zero published children), saturated child
counters, budget-rejection retry, concurrent native execution, child/parent BUSY,
BUSY preparation retry, multiple prepared requests, failed session/weights
destruction, ordered retry and idempotent NULL close.
Existing facade tests continue to cover malformed input, allocation faults, poisoned
execution and native-error propagation. The native double adds only default-off
preparation fault controls, including failure that retains a native handle.

## TLA+ correspondence

`formal/handles/Handles.tla` separates allocation, child commitment, output
publication, parent/session leases, native resources, preparation state, execution,
uncharge and free. Constructor rejection and caller-coordinated shutdown are
explicit. One model/session and one or two sequential request lifetimes form the
bounded instances; no stale freed-pointer calls are admitted by the model.

| Actions | Canonical boundary |
| --- | --- |
| BeginS / SAlloc / SCommit / SUnlock / SPublish | session_create: model lease, allocation, child increment, unlock, output |
| Prepare / Prepared | session_prepare: state check, native call and failure disposition |
| BeginR / RAlloc / RCommit / RPublish / RUnlock | request_create: session lease, validation, child increment, output, unlock |
| Run / RunDone | request_run's session lease and running flag, abstracting already-verified cancellation/seal |
| CloseR / RUncharge / RFree / RFinish | request_close: no live run, parent decrement, payload free and unlock |
| CloseS / SDestroy / SUncharge / SFree | session_close: both leases, retained native errors, parent charge, facade free |
| CloseM / MDestroy / MFree | model_close: child guard, retained weights error and facade free |

Five positive instances cover four preparation outcomes plus bounded cleanup
failures and request reuse. Safety checks parent/native/request lifetime, exact
child conservation, publication validity, active-run ownership and allocation
balance. Conditional progress after stop assumes returning native calls, at most
the configured failed destructions, and fair completion/close steps. It does not
promise recovery from a hung GPU or progress without caller pumping/retrying close.

Three deliberately unsafe variants must violate the named parent-lifetime,
native-retention and child-conservation properties with ordered event traces.
Run, failed destruction and committed-but-unpublished child each have reachability
witnesses. Native allocation/free correctness and arbitrary C execution are not
proved by the bounded model; the actual API/sanitizer tests supply separate evidence.

## Maintenance

Whole-file hashes in `formal/handles/source-map.json` pin the actual facade modules,
private/public ABI and ownership contract. Review changed mappings manually before
updating hashes. `--generate` refreshes only exported tables and refuses source
drift. Tests also reject Lean placeholders.

```sh
make formal-handles-data-check
IFN_LEAN=/path/to/lean-4.19.0/bin/lean \
IFN_TLA_JAR=/path/to/tla2tools.jar \
IFN_FORMAL_OUTPUT=/absolute/new/evidence-directory \
make formal-handles-check
```

Proof tools reuse `formal/cancellation/tools.json`; ordinary host checks need no
Java or Lean. POSIX lifecycle CI, ASan/UBSan and TSan run the real API driver and
compiled mutants. Existing Windows inference checks remain unchanged. The dated
[receipt](validation/formal-handles-2026-12-02.json) records executed evidence.

## Self-review

The five local questions checked repeated/failed closes, enum/state decisions,
constructor publication gaps, caller lifetime preconditions, and model/source
atomicity. No production defect or interface change was needed. This is self-review,
not independent review. Allocator/native operations must obey their documented
ownership contracts; neither a mock nor a state-machine model establishes GPU safety.
