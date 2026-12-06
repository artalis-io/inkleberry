# M4.7 — Bounded prefill and decode fairness

## Objective and frozen behavior

A late prompt must not monopolize the GPU for its complete prefill while a peer
is already streaming. Keep the singleton runner, kernels, quantization, numerical
profile and Keel untouched. Preserve the existing prefill call geometry first:
2,048-token aligned chunks, followed by the existing small temporal tail/head.
Yield between existing calls before considering smaller numerical tiles.

Baseline: `tools/qualify_cohort_http.py --refill --prefill-fairness`. Actual chat
adapter token counts calibrate 128/2,048/8,192/16,384-token newcomers. After 128
visible content frames of a strict exact-copy anchor, inject a newcomer. Compare
both complete output signatures and usage to solo executions. Record visible SSE
frame gaps spanning admission, newcomer TTFT, ordinary pre-arrival gaps and
interleaved solo controls; these frame gaps are not necessarily token intervals.
Warm all prompt geometries before steady-state resource sampling; keep the
existing growth gates unchanged after each trial. One warm-up and five measured
panels are required. No prefix reuse or forced
cache/session reset. Report failures and incomplete outputs, never a fast error.

## Ownership and interfaces

The HTTP loop still owns FIFO admission and bounded handoffs. The single worker
owns all provider/native mutations. Scheduling chooses a bounded work operation;
execution owns the numerical step. Never put timers, HTTP, queue policy, threads
or Keel concepts into the engine.

The existing ID6 contract and synchronous admission remain available unchanged.
A separate discovered bounded-prefill extension will eventually expose accepted
but not yet prefilled members. Do not silently reinterpret ID6 admission or
publish a terminal result merely because a lane is not decoding yet.

Start with a private native cursor and a late-admission feasibility consumer,
then negotiate the provider extension and connect the existing serving worker.
No experimental switch reaches production until native and serving qualification
pass. Each stage has separate evidence and retains the old path as a control.

## Native cursor

Represent a lane as vacant, prefilling, decoding or terminal. Keep its immutable
input borrow, ticket generation, cumulative prompt offset, private history,
position and request cancellation control until physical retirement. A pending
prefill owns its lane and is not terminal or eligible for reuse.

One bounded slice processes one existing prefill invocation, at most 2,048 prompt
tokens (or the existing at-most-eight-token tail). At a synchronized return, the
cursor contains the committed offset and position. Only the final head emits the
first token and enables decode. No first token or full-prefill progress can be
reported from a partial prompt. Reject overflow, stale tickets and incompatible
state before changing ownership. Accepted failures retain the lane and poison
further work until close/retry.

Use the existing inventory to bind the lane's history, with shared scratch only
within a GPU operation. Inventory and prefill scratch lifetimes must be audited:
recurrent rings, KV/scales and controllers survive a yield; transient prefill
intermediates must not be needed after the invocation returns. Restore session
bindings/control/position at every boundary. No full-history copy per decode token.
No allocation, recapture or precision-policy change per slice.

Cancellation before/during a slice is request-local. After synchronization mark
that lane terminal and inert; an unrelated decoding peer must remain usable.
GPU/scope restore failure poisons the owner and forbids retirement until physical
cleanup. Close handles pending prefills, partially committed prompts and retry.

## Scheduling contract

While a peer is decoding, schedule a decode tick between prompt slices. At most
one bounded prefill invocation runs before reconsidering peer decode and pending
cancellation/deadlines. Caller policy selects operations; the executor does not
select request membership. This bounds interference by an operation's measured
duration, not a hard wall-clock guarantee. Tokenization and input preparation are
also measured; chunking GPU work does not bound those CPU phases automatically.

When no peer decodes, process prompt slices without artificial sleeps. Deferred
prompt completion must not count as an idle owner: shutdown and cleanup retain
all pending inputs. Request numerical profiles stay immutable through admission,
prefill, decode and refill. Prefix caching, speculation and mixed profiles remain
unsupported for this initial throughput path.

## Promotion gates

- Exact chunk-call trace and greedy output/usage agreement against unchanged
  synchronous admission; heterogeneous prompt lengths, lane positions and tails.
- Private-history/activation isolation, cancellation at every boundary, pending
  result NOT_READY, stale ticket rejection, close/restore failure and retry.
- CPU failure injection and ASan/UBSan/TSan; installed provider consumers once the
  public extension exists; existing singleton/native throughput controls.
- Extend the existing lane/provider protocol models: partial prefill is live,
  terminal publication follows synchronization, no early slot reuse, and shutdown
  drains pending work. Do not build a parallel proof framework.
- RTX control/candidate/control latency trials: lower maximum/p95 visible peer
  stalls for large newcomers, complete identical outputs, no more than 3% steady
  singleton regression, and explicit prefill-throughput/TTFT trade-offs.
- Real HTTP/SSE streaming, disconnect, deadlines and bounded backpressure before
  enabling the provider extension in the serving stack.

Smaller chunks, chunk-size tuning, concurrent GPU streams, adaptive scheduling,
wider cohorts and batched HTTP speculation are separate changes.

### M4.8 — provider boundary

ID7 adds a distinct bounded-prefill lifecycle, preserving ID6's synchronous
admission. Initial requests can both be pending; no dummy bootstrap generation is
needed. One native slice returns only after synchronization, with an explicit
handoff/cancellation flag. The provider retains requests, callbacks, inputs and
controls through partial progress and failures. Callers own slice/decode ordering.
`ProviderPrefill.tla` refines the existing pending-lane model with public attachment
and publication invariants. HTTP scheduling remains the next integration step.

### M4.9 — opt-in HTTP worker integration

`INKLEBERRY_SERVE_PREFILL_SLICES=1` requires throughput policy and refill. Binding
requires the complete version-1 ID7 table; there is no silent fallback to ID6.
The caller loop continues to own bounded FIFO handoffs. The single GPU worker
owns per-lane pending flags and a round-robin cursor. After collecting terminal
results and accepting at most two handoffs, it offers ready decode one step,
then advances at most one pending prompt slice. A synchronized pending lane is
not terminal. Only provider publication permits physical retirement and input
release. Cancellation/deadlines/backpressure/shutdown use existing request gates;
pending cancellation is observed at the next selected slice or owner close.

The immutable arithmetic profile and physical B2 remain unchanged. No concurrent
CUDA streams, adaptive batching, chunk-size tuning, HTTP speculation or transport
changes are introduced. Slice counters use fixed slot labels. The existing
ServingRefill model retains handoff ownership scope; ServingPrefill refines the
provider pending-lane model with decode-opportunity and round-robin policy.


Default selection: the application enables sliced prefill whenever throughput
refill is enabled and PREFILL_SLICES is absent. Explicit 0 selects synchronous
ID6; explicit 1 selects ID7. Singleton/latency and fixed cohorts without refill
remain unchanged. The lifecycle library's explicit boolean configuration and the
worker/provider contracts do not change. Configuration regressions assert all six
resolved policy/refill/slice combinations, rather than only parser exit status.
