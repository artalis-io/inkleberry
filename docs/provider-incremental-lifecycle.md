# Incremental provider batch lifecycle

Discover `IFN_INFER_EXT_BATCH_LIFECYCLE_API` version 1 through the existing base
provider table. Check the returned table version, extent and method pointers.
This adds no fields or functions to the base ABI or original batch-v1 table.
Legacy `prepare`/`run`/`close` behavior is unchanged.

## Fixed child, independent completion

Create and prepare a child through `ifn_infer_batch_api_v1` using the existing
explicit `grouped-mma-v1` request/session profile. Choose either synchronous `run`
or the new `begin`/`step` lifecycle; they cannot be mixed on a child.

- `begin` executes sequential prefill/first-token work once and returns at a
  synchronized boundary. `step` advances at most one synchronized decode tick.
- Existing `request_result` becomes readable independently for each finished
  member. Existing cancellation, progress, output filtering, usage and atomic
  completion sealing are reused. Cancellation of one member does not stop peers.
- `retire(child, index)` succeeds only for a published terminal member after its
  native lane retirement succeeds. It detaches the request and clears all copied
  request, callback, input and cancellation-control references. The caller may
  then close that request and release its callback context while a peer continues.
- Indices name the original immutable member array, scoped to this live child.
  Duplicate retirement returns INVALID_STATE. There is no refill/rebind operation,
  so an index cannot silently name a new request. Handles remain subject to the
  existing caller-coordinated lifetime rules, including after child close.

No callback executes between begin/step calls. Mutation methods serialize on the
session operation lease; callback reentry returns BUSY. Cancellation/progress keep
their existing concurrent lifetime rules. The scheduler decides when to step and
which requests belong together; no HTTP, network stack, threads, queue or scheduling
policy enters the provider or executor.

`info.state` becomes TERMINAL when all member results are published. It does not
mean all requests are detached or shared device allocations are freed.
`info.member_count` is the original member count, including retired indices.
`info.cleanup_pending` remains true while the native owner exists. Shared history,
activation storage and the parent lease stay owned until successful child close.
A new child cannot take the session lease merely because one request detached.

## Failure and close

A member that is not terminal returns NOT_READY from retire. Invalid indices return
INVALID_ARGUMENT; unavailable state or a retired index returns INVALID_STATE.
A native retirement failure leaves its request attached and blocks further
execution. Unexpected native result failures and begin/step execution failures
publish errors for unfinished members and retain their attachments for cleanup.
Previously published results are never rewritten by a later peer or close error.

Closing a partially executed incremental child first drains and closes the native
owner. On success it cancels/seals any unfinished attached requests and detaches
all remaining members. It does not flush additional content or rerun generation.
A failed close retains the child and attachments for retry; no caller may infer
retirement from a logical terminal result. Retired members may already have been
freed, and close never dereferences their former request pointers.

## Scope and verification

This is M4.2 provider integration, following the internal
[incremental executor](design/incremental-lane-retirement.md). HTTP still uses its
M3 synchronous completion barrier. Dynamic admission, slot refill, continuous
batching and mixed prefill/decode scheduling remain later work.

CPU tests exercise early close while peers run, repeated children, cancellation
races in begin/step, stop filtering, partial close/abort, failed retirement,
unexpected native result failure, immutable published snapshots and retained
cleanup. Installed C11/C++11 consumers exercise both legacy and incremental tables.
`ProviderLanes.tla` refines the existing native lane model with provider publication,
detachment and request close; an unsafe-detachment variant must fail and independent
close, abort and recovery witnesses must be reachable. Existing native guard Lean
and cancellation/seal proofs retain their own scopes.

```sh
make infer-batch-check infer-batch-consumer-check
make formal-provider-lanes-check  # existing pinned IFN_TLA_JAR / IFN_JAVA
```

Native qualification uses the existing frozen short/long B2 corpora through
`tools/run_batch_executor.py --provider --lifecycle`, with the guarded GPU runner.
The client closes finished requests before advancing peers. Expected tokens stay
in the offline validator. Record exact model, source, client and provider-library
hashes; neither CPU doubles nor prior executor results qualify a new provider path.

See [the executed RTX report](validation/provider-lifecycle-2026-12-05.md) for native
results, sanitizer/formal checks, identities and explicit verification limits.
`run_ns` is elapsed time from begin to terminal publication, including time between
ticks; it is not isolated GPU decode time.
