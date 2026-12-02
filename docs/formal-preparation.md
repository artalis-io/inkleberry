# Deferred preparation and request publication verification

The tenth lifecycle verifies the handoff from an admitted owned envelope through
materialization, public-provider request creation, publication, execution and
cleanup. It composes the actual serving core with the real inference facade;
only native execution is mocked. Production code, kernels, ABI and Keel are unchanged.

## Observable rules

- Admission owns the envelope until retirement. Its optional prepare callback may
  materialize worker-local input, and must finish successfully before provider
  creation. A rejected or cancelled preparation must not submit incomplete data.
- Cancellation/deadline state is checked before preparation, before creation and
  before execution. The check and the later call are distinct: a stop arriving
  after a check can still be followed by the authorized call. Existing request-local
  cancellation/seal guarantees apply; there is no instantaneous interruption claim.
- Only success with a non-NULL request can publish/run. Error with a retained
  handle is cleanup-owned, never executable. Success without a handle is fatal
  provider-contract failure, not a valid empty result. These malformed outcomes
  make serving unready even when the underlying native session remains ready.
- A valid rejection such as LIMIT retains a usable session. Cancellation/expiry
  before native execution releases queue/worker ownership normally and can be
  followed by a fresh request, subject to shutdown and health policy.
- Terminal publication is not cleanup completion. A failed close retains its
  request and envelope. Detaching a client must not free that envelope; close-only
  retry completes cleanup before poll can release the owner exactly once.

## Real API evidence

`test/formal_preparation.c` includes canonical `src/serving/core.c` and reuses the
public-ABI fixture from handle verification. Model/session bootstrap is mock-only,
not model-artifact or GPU evidence. There is no fake serving provider or network
adapter in this test: wrappers forward to the real provider except for deliberately
injected rejection/malformed responses.

The 32 exported cases combine pre-cancellation, prepare rejection, expiry during
preparation, and four provider outcomes: success/handle, error/NULL, success/NULL,
and error/handle. They report prepare/create/run/close calls, invalid-publication
observations, final reason and readiness. Native request child counts and envelope
release/metrics are checked through teardown for every case. The real facade
validates and copies the materialized raw-token input.

Seven Lean `decide` theorems check independent complete domains, full coverage,
prepare/create/publication/cleanup gates, reason precedence and readiness. All
print no axioms. Removing a critical row must fail coverage. Three executed C
mutants remove the prepare-error guard, stop guard or publication-status guard;
each must fail its named independent oracle. Compilation/crash/hang never count.

Additional normal scenarios use atomic barriers rather than sleeps:

- Cancel, expire or shut down while the callback is materializing input; no
  provider creation or generation occurs. After cancellation/expiry, a fresh
  request on the same core/session completes successfully. Shutdown stays closed.
- Return BUSY once from close while preserving a real provider request. Observe
  terminal with incomplete cleanup, detach without releasing the envelope,
  retry close only, then observe one release and zero remaining native children.
  Serving remains fail-closed; successful cleanup is not automatic health recovery.
- Fail each request-construction allocation until success; failures leave NULL
  output, no child charge and unchanged live budget. On success, change the
  caller's token array and verify the request retains its own original copy,
  then execute and close it. Existing tests retain rich text/stop/extension coverage.

## TLA+ correspondence

`formal/preparation/Preparation.tla` starts after admission/dispatch with one owned
work item. Earlier models supply queue, handle lifetime, cancellation seal and
retirement protocols. Materialization-in-progress, materialized input, sampled
stop state, create authorization, owned provider handle, valid publication,
execution, terminal, cleanup completion, detach and physical release are separate.

| Action | Canonical boundary |
| --- | --- |
| CheckPrepare / CallPrepare / PrepareReturn | worker stop read and returning prepare callback |
| CheckCreate / CallCreate / CreateReturn | second deadline/stop check, provider creation and output validation |
| Publish / CheckRun / Run | guarded handle publication, later stop check, returning execution |
| Seal | remove executable publication and seal cancellation before close |
| CloseFailed / Retry / CloseSuccess | preserve and retry cleanup-owned request |
| Finish | terminal/cleanup-complete publication after successful close or no handle |
| Retire / Release | detach, request cancellation if still open, release only after done |

Seven positive configurations cover provider outcomes, failed preparation and
one failed close with valid/error handles. Safety rejects creation after an
observed stop, incomplete-input creation, invalid publication/execution, dangling
provider/preparing owners, duplicate release and premature completion. Conditional
progress assumes returning callbacks/provider calls, bounded close failures and
fair worker/poll steps; it does not force client retirement or recover a hung GPU.

Four deliberate model defects must violate the named prepare, observed-stop,
publication and owner-lifetime invariants with ordered traces. Run, malformed
partial ownership, retained cleanup and final release have reachability witnesses.
The stop counterexample requires a stop observed at the create check, rather than
assuming that a later cancellation can undo an earlier authorization.

A native call may begin after a valid stop read but before a newly arriving stop
is observed; no invariant mistakes current stop state for sampled authorization.
Native run quality, full parser correctness, arbitrary C execution and behavior
outside the public provider contract are not proved by this bounded model. Malformed
provider responses are explicitly fault-injected at the serving boundary.

## Maintenance

`formal/preparation/source-map.json` pins whole core/facade/header/contract files.
Review changed mappings manually; `--generate` refreshes exported decisions only
and refuses source drift. Tests also reject Lean placeholders.

```sh
make formal-preparation-data-check
IFN_LEAN=/path/to/lean-4.19.0/bin/lean \
IFN_TLA_JAR=/path/to/tla2tools.jar \
IFN_FORMAL_OUTPUT=/absolute/new/evidence-directory \
make formal-preparation-check
```

Proof tools reuse `formal/cancellation/tools.json`. Ordinary host checks need no
Java or Lean. POSIX lifecycle CI, ASan/UBSan and TSan run the real integration driver
and mutants. Existing Windows checks stay unchanged. See the
[receipt](validation/formal-preparation-2026-12-02.json) for executed evidence.

## Self-review

The five local review questions checked overlapping interruption, copied input
ownership, malformed provider outputs, done versus terminal, sample/call atomicity,
and repeatable cleanup. No production defect or new public interface was required.
This is self-review, not independent review. The previous nine lifecycles and native
qualification remain separate evidence; the model does not replace them.
