# Diagnostics logger protocol verification

This scope belongs to `apps/serve/serve_log.c`, not the inference output ring.
There is one serialized HTTP-loop producer, one writer, a 64-record SPSC queue,
unsigned modular counters and best-effort descriptor writes. Queue acceptance is
not a durable log acknowledgement. A fresh integrated endurance run remains a
mandatory release gate after the observation-drop fix; formal results do not
replace it.

## Disposition vocabulary

| State | Meaning and C boundary |
| --- | --- |
| Accepted | The observer copied the complete record and release-published `written`; it returned zero. |
| Dequeued | The writer acquired publication, copied the record into private storage and release-published reclamation through `read`. Slot reuse is now legal; writing may still be pending. |
| Written | Every byte of the formatted line was accepted by successful `write` returns. Partial writes and EINTR retry; partial output followed by failure is not a written record. |
| Queue-flushed | The writer exited naturally after the queue became empty. This is the existing successful-stop boolean, not a count of successful writes. A failed write or invalid formatted record may already have been discarded. |
| Discarded | Formatting/write failure or shutdown disposes of a record without a confirmed complete write. After cancellation/join, the copied in-flight record and all queued unwritten records are shutdown discards. |
| Durable | Not established: there is no fsync, durable sink acknowledgement or ledger in this interface. A descriptor can be a pipe, file or journal. No proof upgrades `write` success to persistence. |

A cancelled write can have external side effects before its return is observed.
Discard means delivery was not confirmed, not proof that no bytes reached the
sink. There is no retry/deduplication or exactly-once persistence guarantee.

Shutdown discard is a logical ownership disposition at the pre-free boundary,
not an extra production drain, hidden write or per-record delivery API. The C
fixture observes successful join before free and partitions accepted records into
complete lines and unwritten discards. Write errors remain best effort; the HTTP
metric counts rejected observations, not downstream delivery failures.

## TLA+ protocol

`formal/logger/Logger.tla` separates reserve, record copy, publication, consumer
observation, private copy/reclamation, partial writes, write completion/error,
wait arming, notification and timeout, quiescent stop, cancellation request and
acknowledgement, join, pre-free disposition and destruction. Two abstract write
units distinguish untouched, partially acknowledged and fully acknowledged lines;
this is not a two-byte constraint on production JSONL records.

Safety checks cover capacity and modular counter identity, complete publication,
no overwrite while copying, exact FIFO dequeues, uniqueness, no rejection while
capacity is available, conservation of accepted records, disjoint write/discard
outcomes and destruction only after join and complete disposition. Rejected full
submissions are never silently reclassified as accepted or written.

Notifications are coalescible hints. A publication between the empty predicate
and wait may lose its signal; the modeled timed recheck must eventually discover
queued work. Fair, returning writers eventually settle accepted records and exit.
A stalled but cancellable write permits bounded-flush escalation and shutdown
without falsely marking unwritten lines as written. A writer that neither returns
nor acknowledges cancellation retains resources: safety is checked, but eventual
destruction is deliberately not required. Time is abstract: this is not a proof of
a 10ms or 100ms wall-clock bound, OS scheduling or killability of every descriptor.

The executable configurations use capacities 2/4, moduli 4/8 and an initial
counter immediately before rollover, up to four submissions, returning/error,
healthy-flush, cancellable-stall and unresponsive-writer cases. Negative variants
must fail named publication, reuse, capacity, modular-distance, false-drop,
missed-wake liveness and destruction properties. Separate witnesses require
rollover, a missed notification, partial write failure, flushed-with-discard,
cancelled join and retained unresponsive ownership to be reachable.

## Lean and actual C correspondence

`Logger.lean` checks a complete 650-row C observation domain: five counter boundary
positions, all 65 occupancy depths and both stopped states. The C driver includes
the canonical logger exactly once. It observes admission, actual counter updates,
slot binding, FIFO copies and all four release/acquire edges. At the reclamation-store seam, a conservative probe overwrites the source slot;
the writer must already possess its private record copy before publishing reuse.
This instrumentation is not an extra production access or a claim that a real
producer can write the slot before reclamation.

General arithmetic theorems prove modular occupancy for any valid bounded depth,
slot identity when capacity divides the counter modulus, distinct live slots within
a bounded span, and capacity preservation.
A separate theorem establishes 64 divides 2^32; the C export checks the actual
unsigned width. There are no added axioms or placeholders. The runner reports
Lean's standard theorem dependencies, rather than describing every theorem as
axiom-free. A missing C row must fail the coverage theorem.

Actual C schedules drop every condition signal while exercising the timed recheck;
exercise EINTR and short-write completion, partial output followed by EIO,
zero-length writes and formatter rejection,
failed-join retention/retry, and cancellation of a full pipe with one dequeued
plus 64 queued records. Queue-flushed-with-write-error is tested explicitly.
Compiled C mutations weaken each atomic edge, publish/reclaim too early, weaken
the full guard and widen subtraction so rollover breaks. Each must execute and
fail a named independent oracle; compile errors, crashes and timeouts do not
count as valid negative evidence.

The source map pins the logger, its header and observation contract. Generation
cannot silently refresh those hashes. Model abstraction assumes release/acquire
visibility and one producer/consumer; it is not an exhaustive C11/compiler proof.
The producer must be quiescent before stop. The modeled pre-free disposition does
not promise externally observable or recoverable per-record discard accounting.

## Reproduction

```sh
make formal-logger-data-check
IFN_LEAN=/path/to/lean IFN_JAVA=/path/to/java IFN_TLA_JAR=/path/to/tla2tools.jar \
  IFN_FORMAL_OUTPUT=/absolute/new/evidence make formal-logger-check
```

The runner reuses `formal/cancellation/tools.json` pins. Ordinary host CI runs C
observations, schedules, mutation/source guards and generated-data checks without
Java or Lean. The existing lifecycle workflow adds the separate logger proof;
serving sanitizer targets include the actual C logger schedules. Raw proof and
schedule logs stay external; the compact receipt is linked after execution.

## Executed qualification — 6 December 2026

The [machine-readable receipt](validation/formal-logger-2026-12-06.json) records
11 Lean theorems, the deliberately missing-row coverage rejection, and 19 TLC
configurations: five positive, seven fault variants and seven witnesses. Their
bounded state counts sum to 6,217 (overlapping runs, not unique global states).
The 650-row C export and eight compiled mutations pass independent oracles on
macOS ARM64 and Linux AMD64; the normal implementation is a separate control.

The TLA+ contract abstracts join failures as ownership-retaining stutters; actual
C injects a failed join and verifies retained state followed by a successful retry.
Eventual destruction assumes eventual successful join, in addition to the stated
writer/cancellation and scheduling assumptions. Infinite EINTR or an unreturning
uncancellable write is not a returning writer. Unconfirmed cancelled output may
already have reached an external sink; discard is not proof of no side effects.

Raw evidence is preserved at
`core:/data/scratch/ifn-formal-logger-20261206/proofs-final-2/`; package, sanitizer
and CI execution results are recorded in the PR. The fresh endurance gate remains
open and must exercise the selected integrated candidate independently.
