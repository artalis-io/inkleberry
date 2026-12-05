# M4.4 — Native lane refill

## Boundary

Add `ifn_batch_executor_admit(executor, input, ticket)` to the private executor.
It admits exactly one explicit-profile input into an unoccupied physical lane at
a synchronized boundary. The caller chooses when and where to admit; the executor
does not choose queue order, fairness, deadlines or HTTP policy. Provider and
serving contracts remain unchanged in this milestone.

The operation contains no model geometry, quantization rules or new launches.
It validates through the existing input validator, clears only the destination's
activation slice, and calls the existing sequential first-token prefill path.
Existing private history, grouped forward phases and physical B2 arithmetic stay
unchanged. No kernels, weight formats, precision choices, goldens, graphs or
singleton execution paths change. The ownership protocol can support another
executor; the current prefill/forward adapters remain specific to Inkling.

## Admission and ownership

Require prepared, incremental, quiescent, healthy ownership, a vacant destination,
a valid explicit numerical profile and remaining generation space. A terminal
but unretired occupant is not vacant. Rejection changes no lane, ticket, callback,
GPU state or cancellation flag. `begin` retains its empty-cohort-only contract;
`admit` requires a preceding successful `begin`.

Once accepted, increment the destination generation and retain its input/control/
callback borrows. Return the new ticket even if a later device failure poisons the
operation: accepted work is not rolled back into an apparently empty slot. A
cancelled input is an ordinary terminal occupant that requires explicit retirement.
A prefill/clear/synchronization/device-restore failure retains all live borrows,
poisons the owner and requires explicit close/retry. It cannot authorize slot reuse.
Already published peer results remain immutable.

Prefill uses the parent's original scratch/history, then copies the new history
into the destination's already allocated private history. It never writes the
peer's private history or activation slice, position, input, output counters,
terminal result or generation. Shared temporaries may change; the existing next
forward binds/reinitializes them. Session-wide cancellation must not be reset by
refill. Cancellation of either input remains request-owned.

Publication follows successful synchronization and device restoration, as in
`begin`/`step`. All methods serialize under the executor lock; callback reentry
returns BUSY. No allocation occurs during admission. Parent resources remain
leased until shared-owner close; terminal publication never frees them.

## Scheduling consequence

The active peer pauses during sequential prefill. This milestone establishes safe
refill, not latency fairness or uninterrupted decoding. Chunked prefill and mixed
prefill/decode scheduling require a later explicit policy and qualification.
Numerical profiles belong to requests; admitting a peer never selects a different
quantization or arithmetic profile.

## Qualification

- CPU device double: both destination lanes, repeated generations, active and
  terminal peers, stale tickets, malformed/busy/profile/exhaustion rejection,
  prefill cancellation, peer/global cancellation, callback reentry, no allocation,
  destination-only clears and failure retention at copy/sync/device restoration.
- Extend the existing retirement model with bounded partial-cohort refill,
  generation advancement, failure/cleanup and peer-state preservation. Negative
  occupied-slot, unsynchronized admission and peer-clobber mutations must fail.
  Export the C admission guard for finite Lean completeness/safety checking.
- Model-backed native tests: frozen profile outputs for both lane positions,
  unequal lengths, repeated refill and cancellation, immutable results, stale
  tickets and post-owner singleton replay. Expected tokens stay in the offline
  validator; no expected-answer data enters production execution.
- Keep existing one-shot, incremental, provider and HTTP regression checks.
  Report native results separately from CPU/protocol evidence. No throughput
  improvement is claimed without a controlled performance experiment.
