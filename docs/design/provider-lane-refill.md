# M4.5 — Provider lane refill

## Additive interface

Discover `IFN_INFER_EXT_BATCH_REFILL_API` (ID 6), version 1. Leave the base ABI,
batch table (ID 3), request profile record (ID 4), and immutable-index lifecycle
(ID 5) layouts/contracts unchanged. The new table has four operations:

- `begin(child, tickets, capacity, error)`: opt a created/prepared child into refill
  mode, returning tickets for the original member order. Capacity must cover that
  order. Sequential prefill and synchronized return use the existing executor.
- `step(child, error)`: advance at most one synchronized decode tick.
- `admit(child, slot, member, ticket, error)`: admit one prepared request into a
  vacant slot, selected by the caller. No scheduler or queue lives here.
- `retire(child, ticket, error)`: detach a published terminal occupant after native
  retirement. The request/context may then be freed while peers continue.

A ticket is a frozen 16-byte primitive: uint64 generation, uint32 slot, uint32
reserved (zero). Generation is nonzero and scoped to this live child. Tickets do
not outlive child close; every handle still requires caller-coordinated lifetime.
Neither an old ticket nor an original array index may name a later occupant.

Use the existing batch create/prepare/plan/info/close functions. ID 5 and ID 6
begin/step/retire may not mix on a child. Synchronous run is also mutually exclusive.
An idle refill child may receive new work without releasing the parent lease.
In refill mode, info.member_count reports currently attached requests; fixed-mode
info continues reporting the immutable original count. TERMINAL means all attached
results are published, not physical retirement or the end of admission capability.

## Validation and acceptance

Admission validates state, slot, member record, same-session ownership, prepared
phase, callbacks, explicit numerical profile, unsupported sampling/cache options,
and generation space before mutating any request or invoking native work.
Output tickets are cleared on rejection (for begin, after valid buffer capacity).
Rejected admission retains no new request/context and executes no native work.

After validation, reserve the next public generation, attach/copy the member and
start its existing request lifecycle. Publish its ticket before native admission.
Every subsequent failure is an accepted failure: retain the attachment, poison
further execution/admission and require child close/retry. Do not restore PREPARED
or undo concurrent cancellation. Native tickets stay private and separate from
public identity, including unexpected native preflight rejection.

Request cancel/progress/result continue using the existing request ABI. Completion
seals each request once; a later peer/admission/close failure never rewrites an
already published result. Cancellation during admission is ordinary request-owned
cancellation. Callback contexts and all input/control borrows survive until
successful retirement or shared close; cancellation/progress callers must keep
their request alive. Mutable callback reentry returns BUSY.

## Boundaries

The provider delegates execution to native begin/admit/step/retire. It adds no
model geometry, quantization rules, CUDA launches, precision choice, scheduling,
threads, HTTP or Keel dependency. Numerical profiles remain explicit and request
owned. Existing singleton behavior and fixed-cohort clients remain unchanged.
Preparation reserves device storage once; admission allocates no provider/native
owner storage. Request creation remains separately budgeted through existing
allocators. Sequential prefill pauses peers; chunked prefill/fairness are later.

## Verification

- Real provider with labelled native doubles: both slots, repeated refill, stale
  and reserved tickets, profile/state/duplicate/session/record rejection, reentry,
  concurrent cancellation, failed native admission/retirement/close, immutable
  terminal peers and request release after successful retirement only.
- Installed C11/C++11 consumers: table discovery/extent/version, frozen old layouts,
  new ticket/table layout, both lifecycle families and refill/recovery schedules.
- Extend native LaneRefill in the existing retirement tooling with provider
  attachment/generation/publication/close composition. Mutants must detect stale
  ticket effects and detach before native retirement. Bind C ticket lookup to Lean;
  retain existing cancellation, native guard and generation proofs.
- Native public-ABI short/long frozen corpora, repeated admission/cancellation,
  early detach and peer-output isolation. Expected tokens stay offline. Pin source,
  model, client and provider artifacts. CPU proofs do not qualify GPU arithmetic.

HTTP still uses fixed membership in this milestone. No production service is
reconfigured and no performance improvement is claimed without measurement.
