# Coalesced notification acknowledgement: third formal lifecycle

**Question:** can the loop clear a coalesced wake and then miss buffered output,
an unobserved terminal result or newly completed cleanup?

This wave covers the POSIX serving core only. Keel, CUDA, inference arithmetic,
public ABI and notification callback semantics are unchanged. It builds on the
separate [retirement lifecycle](formal-retirement.md).

## Finding and minimal fix

`ifn_serving_wake` release-publishes a hint with an acquire/release exchange on
`pending`; it calls the notifier only when the previous hint was false. Previously,
`ifn_serving_ack` cleared that flag with a sequentially consistent **store** before
acquire-loading the durable work fields. That store is not an acquire operation.
It therefore does not establish a synchronizes-with edge from a worker exchange
whose notification was suppressed because `pending` was already true.

The bounded weak-read model permits Publish → WakeCoalesced → Clear → ScanEmpty →
Return with no remaining external hint. The pre-change C-exported clear capability
is false, and TLC violates `NoLostWake` on this trace. This is a missing portable
C11 handoff, **not an observed hardware stall** or a complete C11 execution proof.
Hardware barriers and the current HTTP adapter's periodic ticks can mask it.

The fix changes only the clear from `atomic_store_explicit` to
`atomic_exchange_explicit`, retaining `memory_order_seq_cst`. Its acquire side reads
the immediately preceding pending modification. If the worker already coalesced
its wake, that acquires its release publication; if the worker has not exchanged
yet, it sees the cleared flag and issues a new notification. A nonzero scan result
rearms pending and tells the caller to keep pumping immediately.

The language-level reasoning uses [C11 draft N1570](https://www.open-std.org/jtc1/sc22/wg14/www/docs/n1570.pdf),
§5.1.2.4 (release/acquire synchronization and coherence), §7.17.3 (memory ordering)
and §7.17.7.3 (exchange). A seq_cst store remains a store; it does not gain an
acquire read merely by being sequentially consistent. The model explicitly assumes
these particular RMW/coherence consequences, not the entire C memory model.

## Source mapping

| Action / dimension | Source operation in `src/serving/core.c` |
| --- | --- |
| Publish | `ifn_serving_emit` release-store of written; worker release-store of terminal; `ifn_serving_worker_finish` release-store of done |
| Wake | `ifn_serving_wake` pending exchange; old true coalesces, old false calls the nonblocking notifier |
| Begin | Serialized caller enters acknowledgement after pumping and consuming the prior external hint |
| Clear | `ifn_serving_ack` acquire/release-capable seq_cst exchange to false |
| Scan | Used slot, unread output, terminal observation, and cleanup observation predicate |
| Return | Work found: pending true and return nonzero; empty: leave false and return zero |
| Notification failure | Notifier nonzero makes readiness unhealthy without freeing the ring, envelope or result |

Loop-owned used/observed/read state is distinct from worker publication. The shared
pending hint is distinct from durable work and from an external delivered wake.
A pending flag alone is **not** counted as a delivered notification in the model.
Caller loop operations remain serialized and callbacks remain non-reentrant.

## Executed checks and limits

TLC checks output, terminal and cleanup separately with one slot, one acknowledgement
cycle and one worker. Output also uses two successive publications to exercise
coalescing. A scan can read a historical publication no older than the clear's
acquired wake version; publications not yet followed by a wake may still be read
historically. `NoLostWake` requires an awake caller, a delivered hint, or failed
readiness once both actors settle. Progress assumes fair worker publication/wake
and loop clear/scan/return, and a bounded nonblocking notifier. Permanent transport
failure is surfaced as unhealthy, not claimed to recover automatically.

`MC_Buggy_Acquire.cfg` removes the acquire handoff and must fail `NoLostWake` on an
ordered coalesced-publication trace. `MC_Buggy_Cleanup.cfg` omits cleanup rechecking
and must fail the same invariant. Separate negated witnesses reach a coalesced scan,
a delivered wake after an empty scan, and notification failure. Positive model
checks retain deadlock detection and an explicit settled idle transition.

Six Lean theorems use all 64 C-exported input combinations of used, terminal,
observed, done, observed_done and unread output. This deliberately includes
unreachable combinations, preventing a missing row from shrinking coverage. The
proofs check the full domain, unique decisions, the independently specified rule,
unused-slot rejection, newly completed cleanup and the instrumented acquire clear.
No project axioms or proof placeholders. A removed cleanup row must fail the
completeness proof. These are finite exported-decision proofs, not C equivalence.

`test/formal_notify.c` includes production core code with one exact test-only
exchange wrapper; production has no test hook. Real public submit/dispatch/read/
result/ack APIs run against the existing fake provider. Barriers place output
before clear, between clear and scan, and after an empty scan. Checks confirm one
coalesced notification still exposes every ordered UTF-8 output chunk, terminal
observation, eventual cleanup observation, and repeated empty acknowledgements.
A cleanup retry completes between clear and scan. Notification failure fails
readiness while retaining ownership until normal retirement. ASan/UBSan and TSan
exercise the same schedules. No sleeps or probabilistic race success criteria.

Compiling the original store-only clear into a disposable driver must fail the
named `AcquireHandoff` decision oracle; dropping the cleanup predicate must fail
`DurableWorkVisible`. Compilation errors and crashes do not count as detection.
The store-only mutant is not claimed to reproduce a physical stale read in C.
Whole-file source/contract drift and Lean placeholder guards have regressions.

Multi-slot scans, repeated full event-loop cycles, HTTP watcher scheduling,
reactor delivery and native numerical behavior remain outside this bounded model.
The HTTP pump currently uses periodic transport ticks and does not directly loop
on ack's return value; this wave does not redesign its backpressure scheduling or
qualify the replaceable network adapter. No Keel source was audited or changed.

## Reproduction

```sh
make formal-notify-data-check serving-check
make serving-sanitize serving-thread-sanitize
IFN_LEAN=/path/to/lean-4.19.0/bin/lean \
IFN_JAVA=/path/to/java \
IFN_TLA_JAR=/path/to/tla2tools.jar \
IFN_FORMAL_OUTPUT=/absolute/new/evidence-directory \
make formal-notify-check
```

Proof-tool versions/checksums reuse `formal/cancellation/tools.json`. Ordinary
POSIX `make check` needs neither Java nor Lean. Windows serving is not introduced.
The existing lifecycle CI job checks each lifecycle separately.

`formal/notification/source-map.json` pins the complete core, public header and
lifecycle contract. Any change requires explicit review before manual hash update.
Decision export regeneration is `tools/formal/notification.py --generate --driver
.build/formal-notify`; it cannot silently refresh source hashes. The retirement
mapping is reviewed and updated only because the whole core hash changed; its
cleanup/ownership/generation decisions are unchanged and its proofs are rerun.

See the [dated evidence receipt](validation/formal-notification-2026-12-02.json) for
executed tool versions, bounds, states, timings, hashes and external raw logs.

Self-review: duplicate hints cannot substitute for durable work; no enums or IDs
change; cancelled/cleaned jobs retain discoverable terminal state; model steps map
to the real pending RMW and publication order; the only production change is the
acquire handoff. No independent reviewer was used. Transport scheduling remains a
separate lifecycle rather than being folded into this core model.
