# Admission, queue and worker-handoff verification

The seventh lifecycle verifies `src/serving/core.c` admission and scheduling.
It complements cancellation/seal, retirement, notification, HTTP flow, shutdown
and startup verification. No production code, Keel, kernels, defaults or goldens
change in this milestone.

## Contract and atomic boundaries

The caller serializes loop operations (`submit`, `cancel`, `tick`, `dispatch`,
`retire`, `poll`). These are not competing concurrent loop writers. One worker
consumes the active job with release/acquire publication. Cancellation may run
concurrently with that worker, including inside native creation.

- Admission transfers envelope ownership only after allocating the output ring
  and reserving the retained slot, principal charge and queue entry. Rejection
  clears the returned ID and keeps ownership with the caller.
- Queue charge ends once, on queued cancellation/expiry or dispatch. Retained
  and principal charges last until retirement; cancelling a queued request does
  not immediately free those separate budgets.
- Dispatch sweeps queued deadlines and selects the smallest admitted generation,
  not the smallest physical slot. Shutdown rejects admission and ends queued
  work. Repeating cancellation, ticks or shutdown cannot end a queue entry twice.
- A stale generation cannot affect a replacement occupying the same slot.
- A request ended while queued never reaches native creation or execution.
  Cancellation after dispatch is different: the worker checks stop/deadline state
  before preparation, creation and run. A cancellation between a check and a
  provider call can still allow that call to begin. Existing provider cancellation
  and completion-seal guarantees apply; this milestone does not promise immediate
  interruption or reinterpret a successful late cancellation race.
- Queue deadlines apply while queued; total deadlines continue after dispatch.
  Dispatch's tick samples the clock before selection. Clock advancement after
  that sample is not equivalent to already being expired at that sample. Worker
  total-deadline checks provide the later boundary; queue time is not refreshed.

## Implementation evidence

`test/formal_admission.c` drives the canonical core and existing public provider
fixture. Normal scenarios use public APIs and deterministic barriers/fake time:

1. Cancel and retire an older request, reuse its slot, reject its stale ID and
   dispatch an older live generation ahead of the replacement.
2. Exercise exact queue and total deadlines, queue-deadline expiry after dispatch,
   and repeated ticks without duplicate queue release.
3. Pause native creation, enqueue a successor, cancel both at their respective
   boundaries; while the cancelled active job unwinds the core stays ready
   (dispatch is `BUSY`, not `NOT_READY`) and admits a third request, which runs
   after the slot is free. No cancelled generation runs.
4. Exercise allocation rejection, full queue, principal charges retained after
   cancellation, full retained registry despite spare queue capacity, and recovery
   of admission after retirement. Rejected envelopes remain caller-owned.
5. Shut down a full queue twice; reject new work, preserve ownership, retire all
   terminal jobs and verify zero native calls.

The `--export` path separately supplies private stack guard inputs to the real
`dispatch` and `cancel` functions. These synthetic combinations are finite guard
unit evidence, not a claim that every combination is reachable during serving.
The 128 dispatch inputs exhaust bound/healthy/draining/active/worker-busy/
queue-expired/active-stopped bits. Readiness is bound, healthy and not
draining: the active-stopped bit never yields `NOT_READY`, so work arriving while
a cancellation unwinds is admitted and queued. Eight cancellation inputs exhaust used,
generation-match and terminal bits. The exporter reports disposition, queue
balance and terminal state; it contains no copied production decision function.

Six Lean theorems check independent complete domains, full row coverage, dispatch
precedence, queue balance, terminal policy and cancellation/stale-ID behavior.
All use `decide` and report no axioms. A deleted critical row must fail coverage.
The Python oracle compiles and executes five actual C mutants: a strict deadline
comparison, omitted queue decrement, omitted shutdown readiness guard, omitted
generation match, and the former rule that made a stopping active job unready
(`stopping-unready`). Each must fail its named decision check; compilation failure, a crash or a hang never count.

## Bounded interleaving model

`formal/admission/Admission.tla` keeps queue, retained slots, principal charges,
terminal publication, cleanup completion, active ownership, worker tail, stop
observations and provider calls separate. Its dispatch and stale-ID guards consume
C-exported decisions. Request IDs are monotonic within the configured finite bound;
physical slots may be reused. Release counts and queue balance are independent
tracked facts so duplicate effects can violate an invariant.

| Action | Source boundary |
| --- | --- |
| Admit | successful `ifn_serving_submit`, serialized loop ownership transfer |
| CancelQueued / RepeatCancel | `ifn_serving_cancel` terminal and queued branches |
| Scan | `ifn_serving_tick` clock sample and queued endings within dispatch |
| Claim / Return | dispatch selection and active release publication |
| WorkerStart / CheckCreate / Create | worker busy acquisition, stop read, provider creation |
| CheckRun / Run | post-creation stop read followed by native call |
| Complete / Tail | active release and cleanup publication, then worker-busy release |
| Shutdown / Reject | shutdown queue sweep and subsequent admission rejection |
| Retire | cleanup-complete queued/worker payload release; earlier models cover its full guards |
| StaleCancel | old generation versus current owner of reused slot |

Only clock and worker actions may intervene between Scan and Claim: serialized
loop cancellation/admission/shutdown cannot. A deadline reached after Scan may
therefore be followed by Claim; the invariant rejects expiry *at the sampled
queue check*, not retrospective expiry. The model fixes the provider bound/healthy
for interleavings; unhealthy/unbound guards are exercised in the exported domain.
Complete abstracts the intermediate successful cleanup/terminal writes already
verified by the retirement lifecycle. Worker-busy remains true through its tail,
so this abstraction cannot make dispatch reuse the native slot earlier.
Model inputs admit at time 0, queue cutoff 1 and total cutoff 2. Source time is an
injected monotonic nanosecond clock; these values model ordering, not real latency.
The model abstracts native calls as returning and cleanup as successful. Earlier
lifecycles cover failed cleanup, cancellation seals and late notification ownership.

Four positive instances increase requests (1–3), slots (1–2), queue capacity (1–2)
and principal capacity (1–2). Safety covers queue accounting, capacity, unique slot
ownership, one release, no native creation/run for queued-ended work, expiry, stale isolation,
active ownership and the busy tail. Conditional progress requires fair dispatch
completion and a returning worker: after shutdown, queued and active work become
quiescent. It neither assumes nor proves that every input is admitted or that an
unresponsive provider returns. Four deliberate variants must violate the named
shutdown admission, expiry, queue-accounting and stale-ID properties with ordered trigger traces.
Run, stale-slot reuse, shutdown rejection, a principal blocked despite spare
global capacity and admission while the active job is stopping have explicit
reachability witnesses. Admit reads readiness from the exported table, and
`ReadyWhileStopping` requires it whenever the core is not draining. The principal-quota instance
uses two requests sharing one principal; other instances alternate two principals.

## Maintenance and execution

Whole-file hashes in `formal/admission/source-map.json` pin the actual core,
public ABI and lifecycle contract. Review changes manually against the action map;
no automatic hash refresh exists. `--generate` refreshes exported decisions only
and refuses mapped-source drift. Regression tests reject drift and Lean placeholders.

```sh
make formal-admission-data-check
IFN_LEAN=/path/to/lean-4.19.0/bin/lean \
IFN_TLA_JAR=/path/to/tla2tools.jar \
IFN_FORMAL_OUTPUT=/absolute/new/evidence-directory \
make formal-admission-check
```

Tools reuse `formal/cancellation/tools.json`. Ordinary host checks need no Java or
Lean. CI runs all seven lifecycles; HTTP ASan/UBSan and TSan targets include this
actual core driver and compiled mutants. Raw logs remain external; the maintained
receipt is [formal-admission-2026-12-02.json](validation/formal-admission-2026-12-02.json).
No GPU qualification is claimed or needed for unchanged native execution code.

## Self-review

No independent reviewer was used. The five review questions were checked locally:
repeated cancellation/deadlines cannot duplicate queue release; generation mismatch
cannot affect a replacement; owned envelopes survive until retirement; model
atomicity follows serialized loop and separate worker/clock steps; and no runtime
framework, duplicate production rule or new public interface was introduced.
The important limitation remains cooperative provider execution: a cancelled
active request can still be inside a provider call until it returns or the process
is fenced. That is distinct from a request cancelled while still queued.
