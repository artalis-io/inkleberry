# HTTP backpressure and disconnects: fourth formal lifecycle

**Question:** can a blocked or disconnected HTTP client lose/replay a frame,
starve another client, or release its job before native cleanup?

The covered production paths pass the new checks. **No production source, API,
Keel dependency, CUDA code, numerical default or golden changed.** This wave adds
verification around the existing generic transport boundary.

## Existing coverage and the added gap

`test/serving_transport_fake.c` already checks block/retry, partial-write and
partial-begin failure, stalled producers and accepted-but-undrained responses.
`test/serving_http.py` already covers socket disconnects and tool-turn isolation.
Those suites remain enabled. The new deterministic transport adds two clients,
callback ordering, connection reuse and native cleanup barriers; it does not
replace existing tests or introduce a second server implementation.

## Production mapping

| Model action | Source boundary |
| --- | --- |
| Visit / Write | `ifn_http_pump`, `src/serving/http/server.c`: bounded 16-batch visit per retained job; keep a refused frame, clear it only after whole-buffer acceptance |
| BLOCKED | Generic transport promises zero bytes copied; leave frame unchanged and yield to the next job |
| Fatal write | Non-OK/non-BLOCKED, including unknown status: fail and abort; an error may already have copied a prefix, so never replay |
| Finish / Drain / Close | Final frame accepted → finish pending; `closed(1)` follows transport drain, not merely write acceptance |
| Disconnect | `ifn_http_closed`: generation-scoped lookup; mark closed once; do not write to that connection again |
| Retire | Later pump detaches/cancels the core job; HTTP bookkeeping remains retained |
| Cleanup / Reclaim | Core publishes done and retires; only a STALE core ID permits HTTP final observation and memory release |

Loop callbacks serialize. Abort may deliver `closed` synchronously or in a later loop callback;
the coordinator's pump guard prevents recursive pumping. Writable callbacks are
hints: even a stale writable ID may prompt bounded work for other valid jobs, but
an old closed callback cannot close a recycled generation.

## TLA+ interleavings

`formal/http-flow/HttpFlow.tla` keeps connection closure, frame ownership, transport
acceptance/drain, native cleanup and retirement separate. It checks:

- `NoLoss`: an open, nonfailed frame is either buffered or accepted, never silently dropped.
- `NoReplay` and `NoReordering`: no duplicate frame or write after partial failure; accepted frames stay ordered.
- `NoFalseSuccess`: successful close requires all final frames accepted and drained.
- `CleanupBeforeRelease`: release exactly once, after disconnect/retirement and native cleanup.
- `EventuallyReleased`: conditional progress under fair visits, eventual writable/drain events and native cleanup completion.

Positive runs cover one client/one frame, two clients/one frame, two clients/two
frames, and a one-client error run. Three faulty variants must violate the exact
named invariant: dropped BLOCKED frame, replay after partial failure, and release
before cleanup. Four negated reachability witnesses establish block→unblock→
delivery, a healthy client progressing while another remains live and blocked,
retirement waiting for native cleanup, and a failed response waiting for a deferred
abort-close callback. Parse errors, timeouts and unrelated
violations never count as successful negative tests.

A modeled visit handles one pending frame, abstracting a bounded real visit; it
is not an exact scheduler refinement. Native queueing and arrival of output are
abstracted: frames are available, and cleanup can complete independently. The
actual C tests exercise one serialized native slot with two HTTP requests. Model
progress assumes eventual writability/drain and cleanup; permanently blocked
clients and hung providers are outside that temporal guarantee. Existing C stall
and deadline tests cover finite failure policies. This model does not prove a
universal CPU bound, native queue fairness, network delivery or full C equivalence.

## Lean and real C decisions

The exporter includes the unchanged production HTTP coordinator and calls its real
pump after ordinary JSON admission. Only `--export` installs a prepared one-byte
frame with no additional native output, isolating the write disposition. Both
terminal flag values cross the six declared transport statuses plus unknown `99`:
14 cases, with full independently stated domains. It exports frame retention,
finish, abort and write-attempt counts.

Six Lean theorems check domains, complete unique coverage, lossless BLOCKED,
fatal abort/default handling, finishing only an accepted terminal frame, and one
attempt for this pending-frame case. Theorems have no project axioms/placeholders.
Deleting the ERROR row must fail completeness. Compiled temporary C mutants drop
a blocked frame, treat ERROR as retryable, or continue spinning on BLOCKED; each
must run without a crash but fail its named decision oracle. This proves finite
exported rules, not that every HTTP state is represented by those fourteen rows.

## Deterministic implementation regressions

`test/formal_http_flow.c` drives registered request/writable/closed/tick callbacks
through the injected transport vtable and a public fake inference provider:

1. One client remains BLOCKED while a second queued request executes and completes.
   Repeated ticks attempt the blocked frame at most once per visit. A writable
   callback resumes the exact refused bytes; role, content/reasoning order and
   final marker occur correctly without duplication.
2. A transport copies a three-byte prefix and fails. It receives one write and
   one abort, never a replay or successful finish; the other client still completes.
   Both synchronous and deferred abort-close callbacks are exercised; repeated
   writable/tick callbacks while awaiting closure cannot replay or reclaim it.
3. A 32-event stream exceeds a single pump budget, yields, then resumes over bounded
   turns and emits every event in order plus exactly one final marker.
4. Disconnect during a barrier-paused native run triggers cancellation. Duplicate
   close/writable callbacks do not write to the invalid ID or free retained storage.
5. Disconnect during native close, followed by one cleanup failure and retry,
   retains allocations and HTTP bookkeeping until cleanup completes.
6. A recycled connection rejects an old closed generation; stale writable hints
   cannot close it. Native executions and final observations remain exactly once.

Final observations require cleanup complete; disconnected/error responses cannot
be reported as completed. Injected allocation counters must balance at teardown.
These are coordinator/provider-double tests, not GPU quality or socket qualification.
The existing socket suite supplies independent adapter integration coverage.

## Reproduction and maintenance

```sh
make formal-http-data-check serving-http-check
IFN_LEAN=/path/to/lean-4.19.0/bin/lean \
IFN_JAVA=/path/to/java \
IFN_TLA_JAR=/path/to/tla2tools.jar \
IFN_FORMAL_OUTPUT=/absolute/new/evidence-directory \
make formal-http-check
make serving-http-sanitize serving-http-thread-sanitize
```

Ordinary POSIX checks run the C schedules, exports, source guard and compiled
mutants without Java or Lean. Existing HTTP sanitizer targets include this suite;
mutation builds inherit compiler/linker sanitizer flags. Proof tools reuse the
existing checksum/version pins in `formal/cancellation/tools.json`. No Windows
serving support is added.

`formal/http-flow/source-map.json` pins the whole coordinator, core, public HTTP/
transport headers and transport contract. Edits require explicit review before
manual hash refresh, even if exported constants remain identical. Regeneration is
`tools/formal/http_flow.py --generate --driver .build/formal-http-flow`; it cannot
refresh source hashes. The reference-free and source-package builds include the
mapped contract and models.

See the [dated receipt](validation/formal-http-flow-2026-12-02.json) for executed
commands, tool versions, bounds, states, hashes and raw evidence location.
Self-review covered repeated/interrupted writes, unknown statuses and recycled IDs,
cleanup after disconnect, model/action/export mapping and preserved ownership.
No independent reviewer was used. The coordinator still uses periodic transport
ticks; this wave does not redesign ack-driven rescheduling or audit/change Keel.
