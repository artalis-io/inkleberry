# Continuous batching lifecycle coverage

This verification pass extends the existing retirement family. It adds no
runtime, ABI, transport, model, quantization or kernel code and does not change
the GPU qualification already running. The implementation remains two physical
lanes with bounded prompt slices; this is not a new scheduling policy.

## Coverage review

| Required guarantee | Existing coverage | This pass |
| --- | --- | --- |
| Cancellation does not authorize immediate reuse | LaneRetirement, ProviderRefill, ServingRefill; retirement C guards and Lean tables | Caller retires a cancelled, still-in-flight prompt; its owner stays live and a new submission uses a different HTTP slot |
| Old identities do not affect a replacement | Retirement/Admission and provider ticket generations | Exercise stale actions in ServingPrefill after refill, plus stale result/cancel/retire calls while the original peer keeps running; native cancel count stays unchanged |
| Pending prefill preserves decode opportunity | ServingPrefill debt and round-robin invariants; provider double asserts ordering | Retain those checks while adding drain/reuse interleavings |
| Shutdown stops fresh admission and preserves cleanup | Shutdown model, ServingRefill handoff-close model and C shutdown modes | Compose a worker-observed drain fence with pending-prefill ownership and generations; witnesses reach pending drain, reused-lane drain and cleanup recovery |
| Request numerical profile is stable | ProviderCohort explicit compatibility gate; native provider validation | Inspect the request extension at every native request creation, including refill and single-member cohorts; require the unchanged explicit grouped-MMA profile |

A callback after native request retirement violates the provider ABI. These tests
exercise permitted late loop-side operations carrying an old generation, not an
illegal provider invocation through freed callback storage. Notification
acknowledgement/watcher ownership retains its separate existing model.

## Model-to-code relationship

`formal/retirement/ServingPrefill.tla` still extends ProviderPrefill → PrefillSlices
→ LaneRefill → LaneRetirement → Cohort. It adds:

- `ObserveShutdown`: the worker observes drain at a synchronized boundary after
  execution starts. `stopGeneration` snapshots the lane generations at that
  boundary. This maps to `ifn_serving_worker_step`'s drain observation and
  `ifn_serving_refill_admit`'s shutdown checks. An already-started provider call
  racing shutdown is not retroactively prohibited.
- `NoAdmissionAfterDrain`: neither lane gains a fresh generation after that
  observation. The mutant bypasses only the enqueue drain gate.
- Existing `StaleAction` is now reachable within this refinement. The stale-ticket
  mutant must violate `StaleRejected` after generation reuse, rather than passing
  because the action was absent.

The model does not force both requests to cancel atomically. Cancellation,
prompt completion, terminal publication, release, failure and cleanup retain
separate transitions. HTTP handoff ownership is still checked separately in
ServingRefill; this pass does not pretend the two models form a complete C
implementation equivalence proof.

The fixed bound is two lanes, two generations, two abstract prompt slices,
two refills, two peer decode ticks, four allocations and two cleanup failures.
No fairness assumptions or liveness properties are enabled. Decode-opportunity
and round-robin are safety properties conditional on worker progress, not a
wall-clock bound or proof against arbitrary thread starvation. Witness checks
establish reachability, not inevitable recovery if the provider hangs.

## Executed evidence

The checked-in [receipt](validation/continuous-lifecycle-2026-12-06.json) records
source hashes, model inputs and exact results. The expanded ServingPrefill fixed
configuration explored **132,858 distinct states**. All nine configurations had
the expected disposition: fixed invariants; four named negative mutations
(decode, turn, drain admission, stale generation); and four witnesses (partial
prompts, drain during prefill, drain recovery, drain after reuse).

The existing serving-retirement check was rerun: six Lean theorems over exported
C decision rows, no axioms, rejected missing-row mutation, compiled early-release
and stale-generation C mutations, and its TLC cases. The provider-refill check
was rerun: two Lean ticket-guard theorems, no axioms, missing-row rejection and its
TLC cases. ServingRefill's five existing handoff/close configurations were rerun.

C regressions are in `test/serving_refill.c` and run under the existing
`serving-refill-check` / full `check`, ASan/UBSan and TSan targets. Both lanes,
synchronous refill and bounded-prefill refill retain their existing cases.
The profile assertion uses a public-provider double, not GPU arithmetic evidence.
The full local check/install/installed-contract suite and lint passed. Linux
sanitizer execution is tracked by PR CI separately from these local results.

## Reproduction

Use the existing pinned TLC 1.7.4 and Lean 4.19.0 toolchain configuration in
`formal/cancellation/tools.json`; no second tool inventory is introduced.
Set `IFN_JAVA`, `IFN_TLA_JAR` and `IFN_LEAN` to those installed tools. Each proof
output directory must be fresh.

```sh
make serving-refill-check
make -j4 check install-check install-contract-check
IFN_FORMAL_OUTPUT=/external/new-slices make formal-serving-prefill-check
IFN_FORMAL_OUTPUT=/external/new-handoff make formal-serving-refill-check
IFN_FORMAL_OUTPUT=/external/new-retirement make formal-retirement-check
IFN_FORMAL_OUTPUT=/external/new-provider make formal-provider-refill-check
make lint
# Linux, independently of any running GPU qualification:
make serving-refill-sanitize serving-refill-thread-sanitize
```

Self-review: shutdown observation has an explicit linearization boundary; stale
mutations are reachable; pending ownership survives caller retirement; rejected
submission ownership returns to its caller; numerical assertions stay in tests.
No production defect was found and no runtime correction was required.
