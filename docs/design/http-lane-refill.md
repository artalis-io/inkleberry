# M4.6 — HTTP scheduler lane refill

## Scope and separation

Opt in with `INKLEBERRY_SERVE_REFILL=1` under throughput policy. Default latency
and existing fixed throughput remain unchanged. Bind requires provider extension
ID 6 with checked extent/version/methods. Never substitute arithmetic or silently
fall back. HTTP/protocol/transport, scheduler and native mathematics keep their
existing boundaries; no model, quantization, kernel or Keel change is required.

The serialized loop owns FIFO selection, queue state, principal/retained limits,
input storage and transport. One caller-owned worker owns provider handles and
execution. A physical provider lane may receive a new job only after its former
member has retired and its request closed. Public generation tickets identify
provider occupants; serving IDs independently identify reusable HTTP job storage.

## Bounded handoff

Each provider lane has one atomic handoff: CLOSED, VACANT, or a dispatched job
slot. The worker publishes VACANT only after release. The loop selects the oldest
queued job, updates its loop-owned phase/counts, then release-CAS publishes the
job. A failed CAS rolls those loop-only changes back. The worker acquires the job
at a synchronized boundary; it never reads the loop-owned queue or changes FIFO
membership. Two claimed jobs are prepared in serving-generation/FIFO order.

When idle/failed/draining, the worker atomically closes vacancies and claims any
already posted jobs before releasing the shared owner. Thus a racing dispatch
has one outcome: the worker owns its handoff, or the loop retains it queued.
There is no reserved-but-unpublished interval. Shutdown/error handoffs are sealed
without native admission; no dispatched job can be orphaned during owner close.

The shared-owner active sentinel remains separate from live job count. Released
job slots may be freed/reused immediately, but the worker's lane map/mask never
visits a released job again unless a new handoff explicitly transfers that new
occupant. Cleanup/retry scans only current retained lanes. Provider generations
are never inferred from HTTP slot numbers or stale original member indices.

## Execution, cancellation and timing

Use existing prepare/create/cancellation-gate/result/cleanup helpers. Check queue
and request deadlines before expensive refill preparation, and again before
native admission. Cancellation arriving between create and publication uses the
existing gated cancellation path. Unsupported input creation can reject a single
job without harming its peer. An accepted provider admission error is fatal and
retains ownership until physical cleanup; never retry a partially executed input.

Each boundary claims at most two new jobs, then advances existing native work.
No unbounded refill-drain loop may starve a live peer. Sequential prefill still
pauses peers; this milestone does not promise chunked prefill or latency fairness.
A new request's elapsed run time starts at its own admission, not cohort creation.
Elapsed cohort/member time is not isolated GPU decode time.

Output rings, disconnect/deadline cancellation, independent terminal responses,
per-principal quotas and bounded host storage keep their existing contracts.
The wake/ack predicate includes queued work with an available refill lane so a
coalesced vacancy notification cannot strand ready FIFO work.

## Required evidence

- Barrier-controlled real serving core with public provider doubles: active-peer
  refill, both lanes, stale HTTP/provider identities, reused input storage,
  producer-versus-owner-close races, FIFO, cancellation/deadlines/backpressure,
  shutdown and admitted-failure/cleanup retry. Run ASan/UBSan and TSan.
- Real socket JSON/SSE tests: short/late arrivals finish while the original long
  peer continues; rejection/disconnect cannot poison peers; exact terminal/usage
  accounting, bounded admission and clean shutdown. Defaults stay covered.
- Extend the existing provider/serving retirement verification with the atomic
  handoff, input generation reuse and owner-close race. Mutants must expose lost
  posted work and stale accesses. No parallel verification framework.
- Native persistent public HTTP qualification against solo/frozen task signatures,
  repeated refill in both slots, tool/text streams, cancellation/recovery and
  source/model/artifact identities. Restore temporarily paused services via hsctl.

This enables bounded continuous admission, not concurrent/chunked prefill,
speculative batching, adaptive scheduling or additional numerical profiles.
