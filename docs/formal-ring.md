# SPSC output ring verification

The serving worker publishes copied events to one serialized loop consumer.
`ifn_serving_emit` owns `written`; `ifn_serving_read` owns `read`. Publication
is release/acquire in both directions: the worker copies the header and payload
before publishing `written`, and the loop copies to caller storage before
reclaiming through `read`. An empty read and a small-buffer retry consume nothing.
The producer rejects a full ring and `UINT64_MAX`; physical slot reuse does not
mean wrapping the monotonic counter. Terminal results use separate storage and
remain accessible with a full ring.

## Evidence and reproduction

```sh
make formal-ring-data-check
IFN_LEAN=/path/to/lean IFN_JAVA=/path/to/java IFN_TLA_JAR=/path/to/tla2tools.jar \
  IFN_FORMAL_OUTPUT=/absolute/new/evidence make formal-ring-check
```

The proof tool versions/checksums are shared with `formal/cancellation/tools.json`.
Raw logs and `summary.json` go to the requested fresh directory. Ordinary host
checks need no Java or Lean. CI runs both proofs; ordinary and HTTP sanitizer
checks run the actual C schedules and compiled mutations. Source-package and
reference-free checks retain this evidence machinery.

- **Actual C export:** 264 complete combinations: capacities 2/4/8, every physical
  slot plus counters MAX-1/MAX, all reachable occupancy depths, and both adequate
  and inadequate read buffers. The canonical core is included, not translated.
  Test-only typed atomic seams record the four memory orders and inspect the
  payload/caller buffer immediately before the two publication stores. Export
  observations are checked against independent Python and Lean rules.
- **Actual public-entry schedules:** a worker and loop exchange 32 UTF-8 events
  through two slots with a small-buffer retry on every event. A bounded test-only
  notifier barrier supplies scheduling; production callbacks remain nonblocking.
  A full-ring schedule checks ordered buffered data, terminal result access,
  post-cleanup generation reuse, stale IDs and an empty new generation.
- **Lean:** complete input coverage, admission/counter guards, consumption,
  copied bytes, observed slot indexing and publication boundaries. General
  arithmetic proves index bounds and that the accepted final counter increment
  cannot overflow. The five finite C-derived proofs have no axioms; the two
  general arithmetic proofs report Lean's standard `propext`/`Quot.sound`.
  A deleted C row must fail the intended coverage theorem.
- **TLC:** capacities 2/4, up to six events and two quiescent generations.
  Header writes, payload writes, publication, observation, copying and reclamation
  are separate actions. Checks cover FIFO, no overwrite during copying, complete
  published payloads, bounded occupancy and conditional progress. Deliberately
  broken publication/reclamation/full/empty rules must produce named, ordered
  counterexamples; witnesses require wrap, a full-ring terminal and reuse.
- **Compiled C mutations:** relaxed cross-thread edges, early publish/reclaim,
  weakened full-ring bound and removed counter fence must run the export and fail
  a named independent oracle. Compilation errors, crashes or timeouts do not pass.

## Mapping and limits

`formal/ring/source-map.json` pins the reviewed whole production source and
contract bytes. A production edit blocks this verification until the mapping and
model are reviewed manually. Data generation cannot refresh source hashes.

The model abstracts release/acquire visibility; it is not an exhaustive C11
memory-model or compiler proof. The public contract requires one producer and one
serialized consumer. Invalid multi-producer use is outside this proof. Reuse
requires worker cleanup/quiescence; retirement, notification and shutdown remain
separate models. Cancellation may leave an already-authorized callback in flight.
Progress assumes fair scheduling and returning provider/caller operations; a
full ring is a terminal backpressure outcome, not a blocking queue. No GPU,
HTTP, inference quality or performance claim follows from these host checks.

## Review

Self-review: overlapping publication/reclamation cannot reclaim a borrowed slot;
small buffers neither consume nor change output metadata; stale generation and
counter exhaustion cannot expose old payloads; cancellation/terminal state is
independent of buffered output; models match the observed C boundaries and every
negative variant must execute its named failure. No runtime owner or algorithm
was replaced, and no production code, kernels, Keel or ABI changed.
