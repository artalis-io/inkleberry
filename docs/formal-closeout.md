# Lifecycle verification closeout

Reviewed **2 December 2026**, source `1354ea07695e098a856e7b7fc309e7d281339c26`.
The planned sixteen-scope pass is complete. No new model or runtime change is
recommended by this review. The three historical maintenance findings below
were subsequently [resolved](formal-maintenance.md): formal CI is now required,
legacy mutant flags are forwarded, and default proof paths are disjoint.

## Evidence and classification

All sixteen current source guards passed across 32 distinct mapped source/contract
files. Model/proof-data hashes match their successful checked-in receipts: **105 Lean
theorems; 200 TLC configurations (87 positive, 54 deliberate faults, 59 witnesses)**.
Fault and witness runs intentionally fail their named invariant; the runner checks
that disposition rather than counting a tool error as success. Retirement preserves
its original source-map snapshot; the later reviewed mapping and successful rerun
are recorded in the notification receipt’s `retirement_recheck`, which matches
the current map. Live sixteen-scope CI also passed.

This review checked those receipts, current source hashes, runner/tool pins,
package membership, Make dependency graphs and live Linux CI metadata. It did not
rerun native inference or all proofs locally. The recorded Linux CI runs execute
all sixteen scopes at the unchanged model/source inputs. Raw observations and the
[machine-readable review](validation/formal-closeout-2026-12-02.json) retain the basis.

- **Covered:** finite/bounded proof plus actual-C regressions, within the linked bounds.
- **Tested only:** executable evidence, without the corresponding mathematical guarantee.
- **Assumed:** a caller, provider, compiler or environment precondition.
- **Outside scope:** not a guarantee of this host-lifecycle pass.

## Coverage matrix

All sixteen rows are **Covered**, within their individual scopes. Counts are
Lean theorems / TLC positive–fault–witness configurations. The C bridge links to
maintained regressions; each scope guide maps actions to canonical source and its
normal/negative tests.

| Scope and guarantee | C bridge | Counts | Main limit |
| --- | --- | --- | --- |
| [Cancellation](formal-cancellation.md): accepted stop versus native seal | [formal_cancel.c](../test/formal_cancel.c) | 6 / 3–1–3 | One live request; lifetime comes from other scopes |
| [Retirement](formal-retirement.md): cleanup before free/reuse | [formal_retirement.c](../test/formal_retirement.c) | 6 / 2–2–2 | Serialized loop; provider cleanup contract |
| [Notification](formal-notification.md): acquire coalesced work before recheck | [formal_notify.c](../test/formal_notify.c) | 6 / 5–2–3 | Abstract atomic visibility; no OS wake guarantee |
| [HTTP flow](formal-http-flow.md): bounded retries and no partial-error replay | [formal_http_flow.c](../test/formal_http_flow.c) | 6 / 4–3–4 | Transport contract and eventual writable/drain events |
| [Shutdown](formal-shutdown.md): freeze, cleanup, join, destroy | [formal_shutdown.c](../test/formal_shutdown.c) | 6 / 4–4–4 | Safety while hung; progress needs returning work |
| [Startup](formal-startup.md): readiness and ordered partial teardown | [formal_startup.c](../test/formal_startup.c) | 5 / 12–3–4 | Model begins after module/table validation; CLI tests cover that entry |
| [Admission](formal-admission.md): quotas, FIFO, sampled expiry and handoff | [formal_admission.c](../test/formal_admission.c) | 6 / 4–4–4 | A stop after an authorization read cannot undo that read |
| [Prefix scope](formal-prefix.md): ownership, invalidation and poisoning | [formal_prefix.c](../test/formal_prefix.c) | 5 / 6–3–3 | Starts with an authorized immutable scope; not cache mathematics |
| [Handles](formal-handles.md): child charges and cleanup ownership | [formal_handles.c](../test/formal_handles.c) | 7 / 5–3–3 | Valid live handles/allocators; not arbitrary stale-pointer safety |
| [Preparation](formal-preparation.md): owned input through deferred execution | [formal_preparation.c](../test/formal_preparation.c) | 7 / 7–4–4 | Sampled stop boundaries and conforming provider calls |
| [SPSC ring](formal-ring.md): complete publication, FIFO, safe reclamation | [formal_ring.c](../test/formal_ring.c) | 7 / 3–4–3 | One producer/consumer; release/acquire semantics assumed |
| [Budgets](formal-budget.md): CAS reservation and exact rollback | [formal_budget.c](../test/formal_budget.c) | 7 / 3–4–4 | Bounded actors/retries; valid frees and upstream callbacks |
| [Streaming](formal-stream.md): terminal/reset state and buffered bytes | [formal_stream.c](../test/formal_stream.c) | 6 / 4–4–4 | Selected byte partitions; not every decoder input |
| [Artifact extents](formal-extents.md): checked spans and atomic admission | [formal_extents.c](../test/formal_extents.c) | 9 / 9–4–4 | Host reader bounds; no GPU upload proof |
| [Tool framing](formal-tools.md): pending output, finish, fragments, IDs | [formal_tools.c](../test/formal_tools.c) | 9 / 10–5–5 | Caller drains after successful finish; no full JSON-parser proof |
| [Deadline settlement](formal-deadlines.md): late stop, callback cause, retained cleanup | [formal_deadlines.c](../test/formal_deadlines.c) | 7 / 6–4–5 | Success/cancelled native runs; one explicit stop and bounded close retry |

## Shared assumptions and composition

These scopes are separate models, not mechanically linked Lean refinement proofs
of the entire C application. Sharing a source hash does not itself prove that two
models' assumptions compose.

| Boundary | Classification | Evidence or obligation |
| --- | --- | --- |
| Native seal → serving deadline disposition | Covered, bounded | Cancellation + deadline scopes; public barrier schedules distinguish accepted cancellation, late success and callback-cancelled/late disposition |
| Worker cleanup → retirement, reuse and HTTP detach | Covered, bounded | Retirement + preparation + shutdown + deadlines; `done` is distinct from terminal publication; failed close retains ownership |
| Native slot handoff → queue/output lifetime | Covered, bounded | Admission + ring + retirement/notification; full registry/principal charge is distinct from queue charge |
| Principal → prefix-cache scope | Assumed identity, covered byte policy | Core copies scope bytes and rejects client cache scopes. The authorize callback must assign stable identities and never reassign one to another trust domain. HTTP tests cover rejection/wiring |
| Loop/worker/SPSC topology and callback lifetime | Assumed | Public contracts require serialized loop calls, one worker, correct producer/consumer ownership and non-reentrancy. Tests/TSan exercise valid topology; they cannot make an invalid external consumer safe |
| Transport acceptance → HTTP retry policy | Assumed contract, tested adapter | HTTP model assumes whole-buffer OK / no-byte BLOCKED / possibly-partial ERROR. Fake/real HTTP tests exercise it. Keel internals were not audited or modified |
| Provider/allocator calls and fair scheduling → progress | Assumed | Safety retains pending resources; eventual completion needs returning calls, appropriate retries/polling and transport progress. A timeout does not establish that GPU work stopped |
| C11 atomics, compiler and OS primitives | Assumed semantics, tested use | Ring/notification models abstract visibility. Sanitizers and real-thread tests supplement them; no exhaustive C11 memory-model/compiler proof |
| Full application composition, lexical parsers, arbitrary byte streams | Tested only | Public HTTP, malformed input, installed-consumer, fuzz and failure tests bridge selected paths. Finite models do not enumerate all C execution |
| Actual GPU execution, device-specific arithmetic and engine-induced numerical regressions | Tested only where qualified | Existing device/profile-specific receipts and native tests; no new GPU run here. The eight-hour receipt predates the notification fix and does not qualify every later build |
| Broad model capability and operator host/disaster recovery | Outside scope | Keep model assessment and machine recovery separate. Engine error reporting, cancellation and resource ownership remain engine responsibilities |

## Maintenance and CI findings

**R1 — Medium: formal status is not branch-required.** Live `main` protection
requires GCC host, Clang host, sanitizers, lint and thread-sanitizer; strict checking
and administrator enforcement are enabled. The proof job's status is
`cancellation`, and it is absent from that required list. The agent's all-green
merge policy has checked it manually; GitHub does not enforce it. Recommend a
separately authorized settings change adding this status while preserving the
existing five checks and enforcement. **No repository settings changed here.**

**R2 — Low: legacy mutant instrumentation differs.** All sixteen C/data targets
are in `make check`, so general ASan/UBSan exercises their drivers. Fourteen are
also in both HTTP sanitizer graphs. Cancellation retains separate inference tests;
notification has dedicated `formal-notify-sanitize` and `formal-notify-thread-sanitize`
checks through the serving sanitizer targets. The retirement and notification
Python mutant compilers accept `--cc` but do not inherit sanitizer flags. Their
successful logic-oracle runs must not be described as instrumented mutant runs.
A future tooling-only change can forward/test flags; existing direct-driver and
threaded evidence remains valid.

**R3 — Low: thirteen default proof output paths collide with their C executable.**
Omitting `IFN_FORMAL_OUTPUT`/`--output` in those runners fails closed at fresh-directory
creation. The documented explicit fresh output paths and CI commands avoid this.
Use those commands now; distinct fallback proof directories are an optional
small tooling cleanup. No reproduction command or runner changed in this review.

All sixteen model trees are in the source-package allowlist. Every runner checks
Lean 4.19.0 and the same checksum-pinned TLC artifact from
`formal/cancellation/tools.json`; generation never refreshes reviewed source hashes.
The TLC download release is v1.7.4; its jar banner identifies TLC2 2.19. These are
two labels for the pinned artifact, not two downloaded toolchains.

The Make graph deduplicates shared prerequisites within one invocation. Separate
proof invocations intentionally repeat some C checks (for example deadlines reuses
admission/retirement). Host/general sanitizer and HTTP targets overlap too. This
is test-layer overlap, not duplicate runtime policy. Keep it until measured cost
justifies a focused tooling change; do not remove integration evidence merely
because a finite model exists.

## CI timing and closeout decision

Three successful sixteen-scope Linux jobs at unchanged inputs took **5m53s,
6m04s and 7m44s**. Proof-step times were 338, 347 and 452 seconds; checksum-pinned
tool fetching took 4–5 seconds. The configured job timeout is ten minutes, leaving
**2m16s** against the slowest observed run. This three-run sample is not a worst-case
or percentile guarantee. Current headroom is adequate; monitor it before adding
work rather than increasing limits speculatively.

Sources: [latest reviewed main job](https://github.com/artalis-io/inkleberry/actions/runs/46960707532/job/143747601435),
[PR job](https://github.com/artalis-io/inkleberry/actions/runs/46957887167/job/143737252914),
[slowest observed job](https://github.com/artalis-io/inkleberry/actions/runs/46957872866/job/143737196773).

The planned formal expansion stops here. No uncovered runtime defect was
established by this closeout. Prioritize R1, handle R2/R3 as small optional tooling
work, and return to normal serving/product work. Add another model only for a
concrete changed boundary or newly demonstrated risk. This review used the existing
state-machine verification checklist as a reference and was self-reviewed; it
changed no runtime, ABI, Keel, kernels, defaults, CI workflow or repository settings.
