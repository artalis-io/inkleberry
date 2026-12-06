# Architecture axis audit — 6 December 2026

Reviewed Inkleberry main `ecae39fe3876546bacfd248cbda90fb56ad9e346`.
Method: the earlier Inkleberry/Jev Bush audit map and the read-only checklist in
`../keel/.claude/skills/axis-audit/SKILL.md`, inspected at Keel checkout
`10fad338355998829987d9dd51244799fd4ef087`. The target is Inkleberry only; no Keel
source, vendored code, backend selection, service or GPU workload was changed.
The runtime dependency remains pinned Keel 3.6.0.

## Axis map and assessment

| Owner | Actual seam | Assessment |
| --- | --- | --- |
| Model/quantization | Model geometry/layout/weight recipes; engine forward and retained CUDA | Separate from queues, HTTP, transport and worker creation. Engine-private state is legitimately model-specific. |
| Native numerical execution | Private batch executor with per-lane histories/activations; `ifn_batch_forward` | Executor owns fixed width and numerical profile, admission predicates and synchronized device retirement. It receives active membership; it does not parse HTTP or pick a serving policy. |
| Provider lifecycle | `ifn_infer_api_v1`, optional batch tables 4/5/6/7 | Versioned public tables, explicit acceptance/tickets, request-owned cancellation/result and safe release. No network types. |
| Scheduler | `src/serving/core.c`, injected provider/clock/allocator/notify | Loop-owned admission/FIFO, worker-owned execution, bounded rings and generation-tagged handoffs. Uses public provider API, not CUDA/model internals. POSIX lifetime mutex is explicit. |
| HTTP/model tools | `server.c` / separate `ifn_tool_api` codec | Bounded JSON/SSE, copied inputs, finite deadlines; model template/tool encoding is injected separately. |
| Generic transport | `ifn_transport_api_v1` | Opaque response IDs, request spans, copied all-or-none writes, truthful progress/pending, cancellation and loop callbacks. No Keel, fd, CQE, socket or graph types leak. |
| Concrete network adapter | `src/serving/transports/keel/transport.c` | Keel async/body/response objects, wake source and timer stay here. No scheduling, model loading or numerical policy. |
| Process composition | `apps/serve/*` | Chooses tables, owns worker threads, provider loading, authorization and diagnostics. |

No new blocking cross-axis leak was confirmed. One concrete policy-ownership
inconsistency is C1206-1 in the [C audit](2026-12-06-c-audit.md): model, session
and request each reconstruct capability information; request validation omits the
configured artifact-verification restriction. Share only the appropriate model
support predicate or add the narrow guard; do not collapse distinct supported and
enabled semantics into a global feature mask.

## Representative traces

1. **Input / admission:** the Keel adapter captures method/path/content-type/auth
   before a fragmented body; `ifn_keel_body_data` bounds growth by body maximum.
   `ifn_keel_request` allocates a generation-tagged response slot and suspends the
   connection before the generic request callback. `ifn_http_request` validates
   authorization, copies bounded owned input and submits the envelope. Only loop
   dispatch assigns a FIFO job to the worker or a vacant handoff. No socket/read
   readiness state reaches the provider.
2. **Pending prefill / decode:** `ifn_serving_refill_step` collects only unreleased
   members, claims posted work through atomic handoffs, and closes admission on
   observed drain. `cohort_prepare_job` publishes a native handle under its gate,
   including cancellation arriving during creation. Optional ID7 enqueue owns a
   pending prompt; ID7 step advances decode first, then at most one round-robin
   prompt slice. The private executor binds the selected lane's history, advances
   its cursor, synchronizes and publishes readiness separately from terminal
   completion. Model mathematics does not inspect queue or HTTP state.
3. **Output / backpressure:** `ifn_serving_emit` validates events and copies into a
   preallocated SPSC ring. HTTP pumps a bounded number of events per loop turn,
   constructs one frame, and keeps it intact if generic write says BLOCKED.
   `ifn_keel_write` translates accepted/blocked/limit/closed/error. Errors abort;
   previously progressed writes are never replayed. Accepted queue bytes do not
   refresh the stall clock: adapter progress subtracts current pending bytes from
   accepted wire bytes. This counts departure to the transport/kernel, not peer
   receipt or model token generation.
4. **Disconnect / stale IDs:** adapter retirement invalidates its slot before
   `closed`; HTTP marks detachment and cancels using the associated serving ID.
   Core lookup checks generation; the request gate excludes cancellation racing
   close. Native terminal publication does not free unresolved physical resources.
   Released cohort records are not visited again after HTTP storage reuse.
5. **Finish / shutdown:** adapter finish waits for queued data and terminal chunk
   drain before async completion. The process requests HTTP stop; loop pump closes
   admission and requests native cancellation. A finite shutdown budget does not
   imply kernel preemption. Failed close retains the owner for retry or explicit
   process recovery rather than manufacturing successful retirement.

The fresh full host suite includes generic fake-transport conformance and real
kqueue loopback tests. UBSan additionally exercised both sliced and synchronous
refill, stale IDs, pending cancellation, failure/cleanup and shutdown cases.

## Portability, completion and intentional limits

Readiness accept/receive/send is delegated to the pinned Keel adapter and uses
its ordinary HTTP connection/body/stream API. Inkleberry's upper layers see only
the generic request/writable/closed/tick contract. No event-model rearming,
platform socket error translation or kernel-op buffer ownership is duplicated in
its scheduler or protocol.

A native completion path was **not executed or newly qualified** here. Previous
AX44-1/2 pollcomp recovery/observation failures remain tracked in the
[1 December audit](2026-12-01-axis-audit.md). Per operator direction, do not use
pollcomp. Do not silently interpret the replaceable interface as proof that
io_uring, IOCP or every third-party transport already conforms. There is no fresh
claim about late CQEs, Windows serving or completion-specific progress granularity.
Keel implementation inspection/fixes and backend qualification are separate work.

The current throughput path intentionally requires two physical lanes and the
explicit grouped-MMA profile (`core.c:585`–590); HTTP advertises that same profile.
This is an honest current compatibility limit, not a general model-independent
batch scheduler ABI promise. Generalizing width/profile negotiation belongs in a
separate design when another qualified provider needs it; no speculative v-table
hierarchy or kernel rewrite is warranted now. The legacy singleton path remains
separate. Model tool IDs/templates also stay in the model codec.

The adapter's wire-byte accounting is specifically HTTP/1.1 chunk framing.
HTTP/2/3 must implement its own honest progress semantics before qualification;
that framing assumption is contained below the generic transport seam. A new
transport must preserve borrowed request spans, copied writes, generation safety,
exactly-one closure, independent native cleanup and caller-owned thread affinity.
No platform/network type needs to be added to the inference API.

## Result and next action

Architecture remains orthogonal enough for the current model/provider contract.
Fresh lexical guards, Clang analysis and host integration passed; their limitations
are listed in the companion C audit. No application rebuild/deployment, GPU run,
Keel change, completion test or new runtime fix was made. This was self-review,
not an independent second review.

Fix the two reproduced C/API metadata findings with focused regression tests.
Keep the resource/latency campaign pending a clean card reservation; audit results
do not replace its hardware evidence. No broad structural refactor is recommended.

Follow-up in the same PR implements the narrow capability guard and one stored
completion identity, with public-ABI and real-socket regressions. No axis,
transport implementation, scheduling policy or numerical contract is changed.
The read-only findings above describe the original audited revision.
