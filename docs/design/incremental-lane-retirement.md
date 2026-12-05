# M4.1 — Incremental lane retirement

This is the internal lifecycle foundation for continuous batching. It does not
change the installed provider ABI, HTTP scheduler, singleton path or CUDA kernels.
Dynamic admission into a vacant lane while a peer runs is deferred.

## Ownership and boundary

One prepared executor owns two history allocations, shared activation/head
storage and the exclusive parent lease. Inputs, controls and callback contexts
belong to individual occupants. `begin` accepts an empty executor, validates the
entire cohort before mutation, assigns nonzero generation tickets, sequentially
prefills and returns at a synchronized boundary. `step` advances at most one
decode tick and returns at another synchronized boundary.

`result(ticket)` returns BUSY while the occupant is active, then an immutable
terminal snapshot. `retire(ticket)` requires a matching live generation, a
terminal occupant, a quiescent boundary and a healthy owner. It clears every
input/control/callback borrow for that occupant. The peer may continue with its
own history; the retired lane cannot emit again. Shared device storage is retained
until owner close, rather than freed beneath a peer.

Once all occupants retire, `begin` may reuse the same allocations. Each admitted
slot increments its generation; UINT64_MAX rejects admission before mutation.
A stale or retired ticket cannot read or release a later occupant. No new request
may join a partially occupied executor yet. No GPU allocation occurs in decode,
retirement or reuse.

## Failure and compatibility

All methods require serialized caller access. Callback reentry returns BUSY;
cancellation uses the existing per-request control. Terminal publication follows
successful stream synchronization and device restoration. Failed boundaries
poison the owner, retain borrows and require explicit close; neither another
step nor retirement may guess that GPU work finished. Close retries preserve
existing resource-retirement and parent-lease guarantees. A previously published
terminal snapshot remains unchanged if a later peer operation fails.

The existing one-shot `run` remains separate. It shares the extracted prefill and
one-tick operations in their existing order, without changing its synchronous
contract. Numerical profiles remain explicit and request-owned. There is no
implicit singleton arithmetic fallback or change to weights, kernels or goldens.

## Qualification

- Real owner/CPU GPU double: early retirement, peer progress, 100 reuse cycles,
  generation exhaustion, stale tickets, callback reentry, immutable terminal
  results, allocation counts, cancellation and synchronization/restore failures.
- Frozen native B2 corpus: both paths, solo/reversed lanes, cancellation of either
  member, reuse across cohorts and released singleton replay. Expected tokens
  enter only the offline validator.
- `LaneRetirement.tla` extends the existing shared-owner retirement domain with
  bounded lane generations, release and stale effects. Negative early-release and
  stale-ticket models must fail; independent retirement, reuse and cleanup
  recovery must be reachable.
- Lean checks the complete finite C release/lookup decision tables and basic
  generation arithmetic. A missing-row mutation must fail. These are bounded
  protocol/guard proofs, not a proof of CUDA, arbitrary C or future dynamic admission.

Run `make batch-executor-check formal-lanes-check` with the repository's existing
pinned TLC/Lean environment. `tools/run_batch_executor.py --incremental` uses the
same frozen corpus and guarded device admission as the one-shot qualification.
No performance promotion claim is made for returning at every token boundary.
