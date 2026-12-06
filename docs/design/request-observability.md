# Request correlation and lifecycle observations

The provider ABI, model arithmetic, request scheduling and concrete transport are
unchanged. Observability has three separate responsibilities:

1. The serving core optionally publishes a typed retirement result on its existing
   serialized loop, after cleanup/accounting and before owner release. It creates
   no thread, performs no logging/I/O and retains no observer-owned storage.
2. HTTP assigns correlation IDs, classifies HTTP/protocol outcomes and emits a
   payload-free `ifn_http_observation`. It copies only scalar fields from native
   results. Final observations wait for both HTTP detachment and native retirement,
   including late cleanup following disconnect. A caller-supplied core retirement
   callback is preserved. Cancellation/detach/reclamation order is unchanged.
3. The executable selects a replaceable sink. Its JSONL implementation uses a
   fixed 64-record single-producer/single-consumer queue and a diagnostics writer.
   The serialized request loop copies and release-publishes a bounded record
   without taking the writer's wait mutex; only a full/stopped queue rejects
   valid records. Writer contention does not consume queue capacity.
   Another embedding can supply an unrelated sink without changing HTTP, Keel,
   the scheduler or provider.

## Identity and privacy

Every fully parsed chat request receives a server-generated `X-Request-ID`, even
if authentication, parsing or admission fails. Incoming correlation headers are
not trusted or echoed. IDs combine the configured namespace and a monotonic
request counter. Counter exhaustion refuses new identities rather than wrapping.
The CLI obtains a fresh 128-bit namespace from the OS at startup. Embedders must
supply a distinct namespace for cross-instance uniqueness; the default `local`
namespace provides only instance-local correlation.

Build/model labels are copied and validated as bounded safe ASCII configuration.
The CLI uses its version by default, optionally `INKLEBERRY_SERVE_BUILD_ID` for an
operator-supplied release/commit label. That label is not a build attestation; use
the existing artifact manifest for verification. Model identity is the configured,
startup-verified weights checksum, or `unverified` in legacy usage without hashes.

The observation type contains no principal, credentials, headers, prompt/messages,
output, tool arguments or native diagnostic text. JSON schema v1 uses an explicit
whitelist. Tests reject payload leakage and label/header/log injection. IDs never
become metric labels. `ifn_http_observation_dropped_total` counts records rejected
by the sink; it is not a guarantee of downstream log delivery.

## Events and measurement

`admitted` records acceptance by the serving queue. `rejected` records a decision
before admission and therefore has no native usage or completion claim. `finished`
is emitted once after native cleanup and HTTP detachment. Repeated polling and
reused connection/job slots cannot duplicate or redirect the record. A process
crash or unresponsive provider may leave an admitted event without a finished one;
logs must not fabricate successful cleanup.

Outcomes distinguish completed requests, rejection, cancellation, deadlines,
output limits, incomplete generations, backend failures, disconnects, generic
HTTP/protocol failures and shutdown. Stable error codes are also returned in JSON
errors; actual native reason/status/finish and close status remain separate scalar
fields. An HTTP status is the status selected for a response, not proof that a
peer received it. A successfully delivered SSE error still has HTTP status 200.

Times are monotonic nanoseconds. `elapsed_ns` runs from request head arrival to the
observation. Queue/run/first-output times come from the existing serving result.
`first_response_ns` measures the first complete body frame accepted by the
transport, not peer receipt. Native first-output may precede visible text in raw
model protocol. These must not be advertised as client-measured token latency or
decode throughput. Missing measurements/token usage serialize as `null`, not zero.
A zero native run duration is left unknown rather than claiming execution occurred
when request creation failed.

## Sink lifetime and pressure

The sink callback is optional, loop-only, nonblocking and cannot reenter the
server. Its context outlives HTTP destruction; copy the borrowed record if needed
later. A failing sink never changes request admission, generation or HTTP outcome.

The CLI serializes JSONL on stderr on a dedicated diagnostics thread, never the
inference worker. It does not change inherited descriptor flags or global signal
handling. Shutdown permits a 100ms best-effort flush, then cancels only the owned
logging thread at its `write` cancellation point and joins before freeing state.
Cancellation is disabled while it owns the wait mutex or consumes queue state.
The producer release-publishes after copying; the writer acquire-loads publication,
then release-publishes reclamation after copying into private storage. The producer
acquire-loads reclamation before reusing a slot. The writer condition variable is
only a wake hint: a 10ms timed recheck prevents a lost hint from stranding records.
The 64-slot ring uses unsigned modular counters; at most 64 slots are outstanding.
Stop is called only after the producer is quiescent. No provider/request handle
enters this thread. Unsent logs can be lost; this is diagnostics, not an audit
ledger or delivery guarantee. Inference threads are never pthread-cancelled.

The native provider ABI is unchanged. Experimental serving config structs gain
optional callbacks/labels, so static-library consumers must rebuild against the
matching headers. CPU tests cover core callback ownership/exactly-once delivery,
real HTTP correlation/concurrency/cancellation/deadlines, privacy, sink failure,
metadata copies and blocked-writer shutdown. Architecture mutation guards forbid
logging I/O/owned threads or the CLI sink above the composition root.
