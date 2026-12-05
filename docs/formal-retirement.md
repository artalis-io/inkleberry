# Serving retirement and slot reuse: second formal lifecycle

**Question:** can retirement release borrowed input or output storage while the
worker still uses it, release it twice, or let an old request ID reach a new job?
This wave checks only the serving core. Inference, CUDA, Keel, network transports,
notification delivery and numerical defaults are unchanged.

## Ownership and atomic boundaries

| Model action | Production owner and operation in `src/serving/core.c` |
| --- | --- |
| Admit | Serialized `ifn_serving_submit`: reserve a free slot/ring, increment the nonwrapping server generation and transfer the envelope |
| Dispatch | Serialized `ifn_serving_dispatch`: publish one active worker slot |
| Detach | Serialized `ifn_serving_retire`: mark detached, cancel unfinished work; queued cancellation publishes terminal and done without a native request |
| CloseFailure | Worker `ifn_serving_worker_step`: failed `request_close` retains the handle, publishes terminal/result, leaves done false and readiness failed |
| CloseSuccess | Initial or retry `request_close` clears the native handle; terminal result may exist while done remains false |
| Finish | `ifn_serving_worker_finish`: clear active, then release-store done as the final job access |
| Poll | Serialized `ifn_serving_poll`: acquire-load done before accounting, retired callback, ring release, slot invalidation and envelope release |
| Stale | `ifn_serving_lookup`: used slot **and** matching generation required by result, cancellation and retirement entry points |

The loop serializes admission, retirement, reads and polling. All callbacks are
non-reentrant under the existing header contract. Poll is therefore one ownership
transition in the model, although its callbacks execute sequentially in C. The
worker's final job access is distinct from its later server-level wakeup. That
wakeup must not require the released job. The model represents the release/acquire
handoff, not the complete C weak-memory semantics.

Independent dimensions remain independent: used, detached, terminal, cleanup done,
and native handle ownership. Terminal **does not** mean cleanup completed. An
unexpected provider cleanup failure retains the slot, input, output ring and
principal charge, fails readiness and permits cleanup retry; it never replays
inference. Persistent failure intentionally retains ownership rather than freeing
live storage. Duplicate retire/poll calls before cleanup are harmless; after
release, an old ID is stale. The monotonic generation does not wrap: admission
refuses `UINT64_MAX`.

## What the checks establish

- **TLC:** one slot with one and two successive generations; up to two cleanup
  failures. Safety checks exact-once paired ring/envelope release, cleanup before
  release and stale-generation isolation. Repeated no-op loop calls are stuttering
  steps. Progress is conditional on eventual successful provider close, worker
  finish and polling, expressed as weak fairness. Permanent provider failure is
  outside that progress assumption. Completed finite workloads have an explicit
  idle transition, rather than disabling deadlock checking. Admission readiness,
  queue budgets and clock-based cancellation are abstracted away; re-admission
  after a provider fault assumes explicit recovery/rebinding. Allowing admission
  in more states overapproximates ownership interleavings.
- **Lean:** six finite theorems over actual C entry-point exports. The exporter
  calls unchanged production `poll` on all eight independent used/detached/done
  guard inputs, and `result_get` on all four used/generation-match inputs with a
  terminal result. Synthetic guard states are not claimed to be full reachable
  provider histories. Full input domains are independently specified, so missing
  rows cannot shrink the proof domain. No project axioms or placeholders.
- **C regressions:** public admission/dispatch/worker/retirement entry points with
  the existing fake provider. `ifn_serving_test_retire_during_close` pauses real
  provider close, repeats retirement, resumes cleanup, reuses the slot and rejects
  stale read/cancel/retire. `ifn_serving_test_detached_cleanup` injects two close
  failures, checks retained allocation/input ownership, then successful cleanup,
  one inference run, three close attempts and exactly-once retirement. Existing
  retirement accounting/callback coverage remains enabled.
- **Sensitivity:** `MC_Buggy_Early.cfg` replaces done with terminal and must violate
  `CleanupBeforeRelease` after CloseFailure → Poll. `MC_Buggy_Stale.cfg` ignores
  generation and must violate `StaleIsolation` after retirement → reuse. Witness
  runs establish reuse and retirement following failed cleanup. Compiled temporary
  C mutants independently remove the same guards; they must run successfully but
  fail the corresponding named decision oracle. A removed Lean row must fail the
  completeness proof, not compilation/import. Whole-file source/contract drift
  and proof-placeholder guards have their own tests.

This is bounded protocol evidence plus finite exported-decision proofs and observed
implementation regressions. It is not a proof of complete model/C equivalence,
GPU memory safety, multi-slot scheduling, HTTP watcher lifetime or host recovery.
No production defect was found in the covered path; no production code changed.

## Reproduction and maintenance

Ordinary Linux/macOS `make check` runs C exports, source drift checks, compiled
mutations and serving regressions without Java or Lean. Serving is currently POSIX;
this wave adds no Windows serving claim or requirement.

```sh
make serving-check formal-retirement-data-check
make serving-sanitize serving-thread-sanitize
IFN_LEAN=/path/to/lean-4.19.0/bin/lean \
IFN_JAVA=/path/to/java \
IFN_TLA_JAR=/path/to/tla2tools.jar \
IFN_FORMAL_OUTPUT=/absolute/new/evidence-directory \
make formal-retirement-check
```

Proof tools reuse `formal/cancellation/tools.json` (Lean 4.19.0 and checksum-pinned
TLC); no second pin inventory. The existing lifecycle CI job checks each model
separately. Full runs write raw logs, source/model hashes, tool versions, states
and timings to a new external evidence directory. Existing evidence is not
silently overwritten. [The dated receipt](validation/formal-retirement-2026-12-02.json)
records executed results; a historical pass applies only to its recorded inputs.

`formal/retirement/source-map.json` pins the entire core, public header and lifecycle
contract. Any edit requires explicit review of threading, callback ordering,
cleanup retries, generation validation and caller ownership before a manual hash
update. `tools/formal/retirement.py --generate --driver .build/formal-retirement`
regenerates decision exports only, and refuses unreviewed source drift.

## Review

Self-review against five questions: can terminal precede cleanup (yes, modeled and
regressed); can polling interleave worker cleanup (yes, done handoff); can callbacks
reenter retirement (contract forbids it); can an old ID alias a fresh slot (generation
check, mutant and regression); can the tests pass without reaching failure/reuse
(no, named mutation traces and witnesses required). No independent reviewer was
used. Keep notification acknowledgement as a separate future lifecycle.

## Fixed-cohort provider attachment

`ProviderCohort.tla` extends the native `Cohort.tla` model: all members remain
attached across terminal publication and cleanup failures until physical close.
`formal-provider-cohort-check` also rejects early detach and profile bypass
mutations. See [the provider contract](provider-batching.md). No dynamic reuse,
GPU arithmetic or liveness claim is added.
