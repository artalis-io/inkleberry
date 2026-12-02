# Cancellation versus completion: first formal lifecycle

**Question:** can a cancellation reported ACCEPTED later become normal successful
completion? The externally observable failure would be a caller receiving ACCEPTED
while `request_run` / its terminal result reports success for the same live request.

This wave covers one alive, one-shot public inference request. It does not model
serving slots, retirement, HTTP, notification delivery, handle destruction or GPU
arithmetic. Caller-coordinated handle lifetime and a single successful run are
existing API preconditions. No production C, CUDA, ABI, Keel or defaults change.

## Production mapping

| Model action / value | Authoritative source operation |
| --- | --- |
| Read / Decide | `ifn_infer_request_cancel` acquire load and SEALED-before-CANCEL tests, `src/infer/infer_request.c` |
| TryAccept | Weak acq_rel compare/exchange setting only `IFN_INFER_CANCEL`; failed comparison reloads the observed word |
| Retry | Failed/spurious weak CAS, then the actual branch checks are repeated |
| NativeReturn | Native return, callback result or pre-cancelled short circuit; separate from the seal |
| Seal | `request_run` acq_rel fetch-or of `IFN_INFER_SEALED`; the returned old word fixes cancellation classification |
| Cleanup | Reset/invalidation after cancellation or error; failure remains a failed outcome |
| Publish | Result prepared, then terminal phase published with release ordering |
| Control domain | `0`, CANCEL, SEALED, CANCEL|SEALED; initialized once, flags never cleared on a request |

`formal/cancellation/source-map.json` pins the whole mapped source/header files and public ABI contract.
Any edit requires an explicit mapping review, even if the exported values do not
change. Review atomic boundaries, memory ordering, error precedence, callers and
API wiring before refreshing hashes; record the reason in that file. There is no
automatic hash-refresh option.

## C bridge and implementation regression

`test/formal_cancel.c --export` calls the real versioned public ABI cancellation
function for the complete reachable four-state domain. The driver compiles the
unaltered production request implementation with a test-only CAS wrapper; production
builds have no wrapper or new hook. Mock native execution supplies no GPU numerics.

The same executable deterministically pauses the cancellation thread immediately
before CAS, runs the actual public `request_run` to completion on the other thread,
then releases the stale CAS. It requires TOO_LATE. It also checks prepared ACCEPTED,
repeat ALREADY_REQUESTED and cancellation completion. A test-only blind-OR mutation
must fail **AcceptedNeverSuccess**, not merely crash or fail compilation. Cleanup
still runs in that negative test. Existing `infer-check` additionally covers normal
concurrent races, cleanup/reset errors, poisoning and stale cancellation.

The bridge generates `CancelData.lean` and `CancelData.tla`. Normal `make check`
re-exports and compares them, checks mapped source hashes, and runs the positive
and negative C regression. No Java, Lean, CUDA, model weights or network access is
needed for these normal checks.

## TLC model and assumptions

The model splits loads, branch decisions, CAS attempts, API replies, native return,
seal, cleanup and publication. A successful RMW compares the current atomic word;
initial acquire loads may observe any historically written value. This does not
assume sequential consistency of unrelated C data. Failed comparison refreshes its
expected value, as in the actual loop. The model overapproximates terminal failures:
backend/callback/reset failures can make the request FAILED; they cannot turn an
accepted cancellation into normal success.

Three positive configurations complete with one or two cancellation invocations,
and zero or two permitted spurious failures. Invocations may overlap or occur
sequentially, including after publication. Safety properties are:

- **AcceptedNeverSuccess:** accepted cancellation never becomes COMPLETED.
- **AtMostOneAccepted:** later cancellation invocations cannot claim another first acceptance.
- **PublishedOnce:** one-shot execution publishes at most one terminal result.
- **TerminalRequiresSeal:** a terminal result requires the seal.
- **TypeOK:** values stay in the declared finite domains.

`EventuallyDone` is a conditional progress check: weak fairness for the runner and
each cancellation invocation, eventual native/callback/cleanup return, and the
configured finite spurious-failure bound. It is not a proof of wait-freedom or
unbounded C weak-memory progress. Handle lifetime, one-shot run admission and
release/acquire publication of the full result structure rely on the documented
API and existing implementation tests; they are not proved by this small model.

The blind-CAS mutant must fail AcceptedNeverSuccess with a trace containing a read
and seal before acceptance. Separate negated reachability invariants intentionally
find accepted-cancelled, successful-then-too-late and CAS-retry witnesses in the
correct model. Only the exact expected invariant/exit code is accepted; syntax
errors, timeouts and another violation fail the harness.

## Lean statements

Lean checks the actual C-exported rows against independently stated rules:

1. `fullDomain`: the declared input domain is all four reachable states.
2. `complete`: exactly one row exists for every `Fin 4` input.
3. `decisionPriority`: SEALED wins over CANCEL; otherwise first cancellation is ACCEPTED.
4. `preservesFlags`: cancellation cannot clear either existing bit.
5. `acceptedUnsealed`: ACCEPTED sets CANCEL on an unsealed word.
6. `sealedTooLate`: a sealed word is unchanged and returns TOO_LATE.

All six use kernel-checked finite proofs with no axioms. A disposable exported-table
mutation deletes state zero and must falsify `complete`. The proof output and
`#print axioms` results are retained. The exporter and runtime wiring remain trust
boundaries: these are finite-decision proofs plus bounded interleaving checks and
C regressions, not a proof of the complete C program or model/implementation equivalence.

## Reproduce

```sh
make formal-cancel-data-check infer-check
# Existing operator-supplied tools; do not install anything globally.
IFN_LEAN=/external/lean-4.19.0/bin/lean \
IFN_TLA_JAR=/external/tla2tools.jar IFN_JAVA=/external/jdk/bin/java \
IFN_FORMAL_OUTPUT=/external/new-cancellation-evidence \
make formal-cancel-check
```

Output directories must be new so earlier evidence is preserved. Tool versions,
release URLs and checksums are pinned in `formal/cancellation/tools.json`. The
Linux CI job fetches those archives only into runner temporary storage, verifies
checksums before extraction, and runs this one lifecycle. Normal host checks keep
the C/data/source-drift guard. Lean is optional tooling, never a library dependency.

After an intentional reviewed C decision change, regenerate data with:

```sh
python3 tools/formal/cancellation.py --driver .build/formal-cancel --generate
```

Then rerun proofs, mutations and implementation tests; regenerating data alone
cannot establish the independent rules. Source-map changes require separate review.

## First executed result

On macOS ARM64, Lean 4.19.0 and checksum-pinned TLC 1.7.4:

| Configuration | Distinct states | Result |
| --- | ---: | --- |
| One invocation, no spurious failure | 233 | Safety and conditional progress passed |
| Two invocations, no spurious failure | 2,830 | Safety and conditional progress passed |
| Two invocations, up to two spurious failures | 19,607 | Safety and conditional progress passed |
| Blind-CAS mutant | 1,329 before counterexample | AcceptedNeverSuccess violated as required |

All three reachability witnesses were found, all six Lean theorems passed with no
axioms, and the missing-row Lean mutation was rejected. The seven TLC checks took
about eight seconds total locally (tool downloads excluded). No inference code
bug was demonstrated; no production fix was necessary. The first implementation
wave was self-reviewed against source/atomic mappings, rejected events, failure
outcomes, mutation specificity and ownership boundaries. Broader lifecycle models
remain unstarted; this wave stops at cancellation versus completion.

[Machine-readable execution receipt](validation/formal-cancellation-2026-12-02.json)
records model/source hashes, bounds, state counts, mutation results and timings.
The C namespace check permits the standard atomic macro interception only in this
exact test file and only when bound to `ifn_test_cas`; other names remain guarded.
