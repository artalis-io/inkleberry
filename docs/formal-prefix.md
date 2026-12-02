# Prefix-cache scope and invalidation verification

The eighth lifecycle covers the provider facade's prefix-cache scope policy.
It preserves the existing runtime, serving policy, kernels, defaults and ABI.

## Ownership and behavior

Serving copies a verified principal into its admitted envelope and derives the
provider request scope from that copy. Client-supplied scopes remain forbidden.
The existing serving/HTTP tests cover this boundary; this model starts with an
already-authorized, immutable scope. Scope identifiers must not be reassigned to
another trust domain during the session's lifetime.

`ifn_infer_request_local_scope_begin` compares the complete, length-qualified
scope. Equal nonempty scopes may retain cached computation. Empty or different
scopes disable the native cache first. A nonempty replacement is published only
after enabling succeeds. Scope bytes are cleared even if disable fails.

`request_run` owns the session busy lease through native execution, cancellation
seal, invalidation and terminal publication. A pre-cancelled request skips scope
preparation and execution but still invalidates an existing warm cache. Accepted
cancellation or an error resets a still-ready session and clears its scope. Reset
failure poisons the session. A native execution error may poison immediately,
leaving old scope metadata present but unusable; a zero scope length is not the
only safety fence. A successful explicit clear removes scope metadata; a failed
explicit clear reports failure and does not publish a successful clear.

Clear and request creation during an executing request return BUSY. These are
operation-lease guarantees, not safe concurrent use of a freed handle. Child and
handle lifetime is a separate verification wave.

## Actual-C and API evidence

`test/formal_prefix.c` includes canonical `infer_request.c` for a narrow static
policy export, and otherwise uses the negotiated public inference table. Native
execution is mocked; no cache mathematics or GPU quality is inferred.

The 48 exports cover four stored scopes × four requested scopes × three native
failure choices (success, disable failure, enable failure). Scope examples include
an empty scope, equal-length unequal scopes and embedded zero bytes. Five Lean
`decide` theorems check independent complete domains, full row coverage, disable
precedence, enable/error disposition and scope publication. All print no axioms.
Deleting a critical row must fail coverage. Three executed C mutants omit the
byte comparison, ignore disable failure, or retain a stale owner. The independent
oracle must reject their named decisions; compile errors/crashes never count.

Public-ABI scenarios cover warm equal scope, a different-length scope, empty
scope, pre-cancellation, disable/enable errors, reset failure, immediate native
poisoning and reuse after successful invalidation. An atomic barrier pauses native
execution, verifies concurrent clear/create return BUSY, accepts cancellation,
then verifies invalidation and successful execution under another scope. Explicit
clear failure and subsequent successful clear are checked separately. Model and
session bootstrap uses mock native weights, not artifact-loading evidence.

## TLA+ correspondence

`formal/prefix/Prefix.tla` keeps the facade owner, native cached owner, enabled
flag, ready/poisoned state, session lease, cancellation, seal and execution phase
separate. Native operations are returning boundary contracts. It assumes correct
native disable/reset invalidate their cache; existing model-backed cache suites
remain the evidence for native implementation behavior.

| Action | Canonical boundary |
| --- | --- |
| Acquire / Scope | session busy acquisition and full scope comparison in request run |
| Disable / Enable | returning native cache operation, then facade owner publication |
| Generate / NativeFinish | cancellation check followed by returning generation |
| Cancel / Seal | cancellation bit versus atomic completion seal |
| Reset / Release | successful invalidation or poisoning before releasing session lease |
| Clear | `ifn_infer_session_clear` under the same busy lease |

Five failure configurations and a larger three-request instance check safety and
conditional progress. Three deliberately faulty variants must violate cross-scope
isolation, failed-reset fencing and exclusive-clear ownership with ordered traces.
Reuse, poisoning and cancellation each have a reachability witness. Progress assumes
returning provider calls and weakly fair worker steps; no timeout or hardware
recovery is claimed. Native cache allocation/content is abstracted, and a request's
scope remains trusted input to the provider rather than an authentication service.

Whole-file hashes pin the request/session facade, private/public ABI, serving core
and relevant contracts. Hash refresh requires manual review; `--generate` updates
only C-derived tables and refuses source drift. Tests also reject Lean placeholders.

```sh
make formal-prefix-data-check
IFN_LEAN=/path/to/lean-4.19.0/bin/lean \
IFN_TLA_JAR=/path/to/tla2tools.jar \
IFN_FORMAL_OUTPUT=/absolute/new/evidence-directory \
make formal-prefix-check
```

Tools reuse `formal/cancellation/tools.json`. Ordinary host checks need no proof
tools. POSIX lifecycle CI and sanitizer targets run the new driver. Existing
Windows inference checks remain unchanged. The mock adds only default-off fault
controls and operation counters; production code and numerical policy are untouched.
The [execution receipt](validation/formal-prefix-2026-12-02.json) records results.

## Self-review

The five local review questions found no production defect: failed transitions
cannot publish a new scope; cancellation/reset finish while holding the lease;
unknown native failures prevent execution or poison; stale metadata on a poisoned
session is unusable; and the models distinguish native contents from facade scope
labels. Faulty models and compiled mutants check non-vacuity. This is self-review,
not independent review. It does not replace native cache/kernel qualification.
