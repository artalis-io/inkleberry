# Provider startup ownership verification

The sixth formal lifecycle covers the POSIX serving composition root, from a
validated provider table through boot, HTTP publication, worker binding and
provider cleanup. It complements [shutdown verification](formal-shutdown.md).
No production code, provider ABI, CUDA kernels, defaults or goldens change.

## Observable rules

- Defaults (model, session, request), model creation/loading and session
  creation/preparation form a short-circuit chain. The first failure prevents
  later startup stages and readiness.
- `booted` reports completion of that chain; it does not mean ready. `published`
  hands the HTTP object to the worker. `bound` in the host is a handshake
  completion flag; the accompanying status must also be checked. Core readiness
  requires successful provider capability validation and binding.
- A stop observed before publication skips binding. A separate deterministic
  test pauses inside provider capability validation and requests stop after the
  handoff snapshot; binding can complete before the worker observes that stop. Startup calls themselves
  have no cancellation token: a stop during a call waits for that call and the
  remaining successful setup to return. No bounded shutdown is claimed for a
  hung provider call.
- Successful cleanup closes the session before the model. A failed stage, bind,
  unbind or native close leaves an error disposition. The composition root does
  not retry uncertain cleanup or unload the module on those paths; process exit
  is the fence. Partially created resources can remain allocated until exit.
- On clean completion the caller joins the worker and destroys HTTP before
  `dlclose`. Join and module ownership are caller obligations, not hidden core
  flags. Neither test fixture teardown nor a stopped worker proves GPU recovery.

## Source correspondence

Whole-file hashes in `formal/startup/source-map.json` pin the canonical worker,
main, core/HTTP bind and readiness logic, public ABI and lifecycle contracts.
There is no automatic hash-refresh command. Review a mapped change against the
following boundaries before updating a hash and rerunning all checks.

| Model action | Actual boundary |
| --- | --- |
| Advance | `ifn_serve_worker`: each returning defaults/create/load/prepare call |
| Boot | host gate publishes `status` and `booted` |
| Publish / Stop | caller changes `published` / `stop` under the same gate |
| Handoff | worker snapshots stop under the gate; request and observation differ |
| Bind | `ifn_serving_worker_bind` validates table, handles and capabilities |
| Ready | successful binding before the caller can enter HTTP run/listening |
| Unbind / CloseSession / CloseModel | worker exit loop and ordered close guards |
| Exit / Join / Unload | worker return, caller join, clean HTTP destroy, `dlclose` |

The TLA+ model begins with the module mapped and table validated. Actual CLI
subprocess tests cover missing module, missing entry symbol, rejected ABI,
invalid table, and failure after model creation. A test-local wrapper records
actual `dlclose` calls and forwards them to the real loader. Invalid tables are
unloaded; failed model loading retains the mapping and never announces a port.
The model abstracts HTTP creation failure as stop before publication and clean
HTTP destruction as the existing shutdown lifecycle's caller precondition.
It does not model OS signal delivery during startup: the signal waiter is
created after binding. Worker stop schedules are explicit controller writes to
the real gate, not evidence that SIGTERM interrupts a blocked native call.

## Executable evidence

`test/formal_startup.c` includes the canonical composition root (renaming only
its CLI entry and wrapping `dlclose`) and runs its actual worker. It uses the
existing HTTP fixture and public provider double. A condition-variable barrier
forces stop during each of the seven stages or at the unpublished boot boundary.
A separate post-handoff stop schedule confirms clean unbind and close ordering.
There are 99 exported cases: 11 failure choices × 9 stop choices. A stop beyond
an earlier failed stage is observed at boot because that callback is unreachable.
An intentionally failing bind is skipped when stop was already observed.

Five Lean theorems check independent finite input coverage, short-circuit calls,
readiness, ordered closes and terminal disposition against those C exports.
They use `decide` and report no axioms. Removing a critical row must fail the
coverage theorem. This is finite decision evidence, not a proof of arbitrary C.

TLC exhausts 11 returning-provider cases with weak-fairness progress, plus a hung
provider safety case without progress. Three deliberately unsafe variants must
produce the named invariant failure with ordered triggering events: readiness
before binding, unload after failed startup, and model close after failed session
close. Four reachability witnesses prevent vacuous safety. No progress claim
assumes that a hung external call eventually returns.

The Python oracle compiles and executes the original worker and three mutated
copies. Losing a startup error, skipping binding, and bypassing the model-close
guard must fail the named decision check. Compilation failure, a crash or a hang
never count as detecting the intended mutant. Separate tests reject source drift
and Lean placeholders. Existing package tests continue to exercise clean ready,
watchdog withdrawal and process termination.

## Run

```sh
make formal-startup-data-check
IFN_LEAN=/path/to/lean-4.19.0/bin/lean \
IFN_TLA_JAR=/path/to/tla2tools.jar \
IFN_FORMAL_OUTPUT=/absolute/new/evidence-directory \
make formal-startup-check
```

Tool versions/checksums reuse `formal/cancellation/tools.json`. Ordinary host
checks need no Java or Lean. The lifecycle CI runs all six models separately;
HTTP ASan/UBSan and TSan targets also execute the startup driver and mutations.
Only `--generate` refreshes exported decisions; it refuses source-hash drift.
Raw proof logs stay outside the source tree. The committed receipt is
[formal-startup-2026-12-02.json](validation/formal-startup-2026-12-02.json).

## Review

Self-review (no independent reviewer):

1. **Is the model the actual policy?** Yes: startup failures retain native owners
   rather than inventing cleanup retries; stop is observed at the gated handoff.
2. **Are independent facts separate?** Stage, failure, handles, publication,
   binding, readiness, stop, exit, join and module mapping are separate variables.
3. **Can assertions pass vacuously?** Full finite domains, deleted-row rejection,
   reachable ready/failure/stop/unload witnesses and executable mutants check this.
4. **What is assumed?** Returning public-ABI calls, valid ownership contracts,
   caller joins and clean HTTP destruction; no GPU or signal-interruption proof.
5. **Is production behavior changed?** No. Only tests, models, build integration
   and documentation change. Keel remains untouched.
