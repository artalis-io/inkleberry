# Promoting qualified speculation into serving

Keep promotion separate from client/gateway integration. Native profile work
starts from the v0.2.0 runtime; no released singleton arithmetic, CUDA kernels or
frozen token references change. A successful prototype is evidence to reuse, not
an HTTP implementation dependency.

## Ownership and placement

- `src/engine/batch_mtp.h` owns checked canonical draft-state binding. Both the
  qualification client and executor consume it; the test wrapper contains no
  second binder or model geometry.
- `src/engine/batch_row_attention.h` owns the already qualified temporal-row
  launch policy. Shared convolution preparation and existing per-row attention
  kernels retain their mathematics. AR still uses its existing attention call.
- `src/engine/engine_batch*` owns proposals, target verification, per-lane state,
  checked reservations, output truncation and synchronized retirement. No HTTP,
  queue policy or network types enter these files.
- `src/infer/` will expose an explicit optional request profile through existing
  batch extension contracts after native qualification. Legacy singleton calls
  and `grouped-mma-v1` remain unchanged; requests never inherit arithmetic from
  other cohort members.
- The lifecycle owns membership, backpressure and deadlines. The composition root
  selects a worker policy/profile; generic HTTP never implements acceptance or
  accesses private history, draft weights or quantization policy.

## Native MTP1 contract

The new private profile is explicit, fixed physical B2, greedy, one learned
proposal per lane. It preserves padded grouped arithmetic for a lone member.
Each lane owns target history, draft KV/rings/taps, activations, position, pending
anchor and request controls. Immutable weights and the GPU execution owner are
shared. Prefill uses the existing owned generation driver with explicit draft
options; no released singleton entry point changes.

One step proposes, verifies with the existing GPU verifier, synchronizes, checks
the verified prefix/position, then publishes at most two tokens independently per
member. Cancellation is checked at each token boundary. EOS, callback stop and
output budget can truncate publication; an uncommitted suffix is never published.
A terminal lane cannot resume without fresh admission/prefill. Failed device
retirement retains the entire owner and borrows for explicit close retry.

The reservation includes two private complete target/draft histories, temporal
activation rows, grouped head rows and a position buffer. Five device allocations
are retired by enumerating the actual pointer array. The existing Cohort model
now overapproximates both four-buffer AR and five-buffer MTP ownership; its
safety scope remains resource retirement, not CUDA arithmetic or model quality.
CPU tests cover all five allocation/free failures and verified-prefix truncation.

Graphs and sliced MTP prefill are excluded initially. Unsupported combinations
must fail explicitly; no fallback to another arithmetic profile. Synchronous
fixed-cohort lifecycle support is qualified before any refill or prefill extension
advertises MTP support.

## Promotion gates

1. Existing AR owner/fault tests, launch/numerical baselines and singleton replay
   remain valid. No golden regeneration to accommodate a change.
2. New owner tests cover acceptance/rejection, EOS in either temporal row, odd
   output budgets, callback cancellation, peer continuation and corrupt verifier
   refusal. Independent test oracles remain outside implementation.
3. Native short and long frozen corpora match across lane order, solo occupancy,
   cancellation and incremental boundaries. Record model/draft/binary/source
   hashes, resource use and all failed attempts.
4. Only then add provider profile/capability advertisement and installed C/C++
   consumer qualification, with request attachment and cleanup failures retained.
5. HTTP opt-in follows provider qualification, using existing scheduler/lifecycle
   interfaces and independent stream/deadline/backpressure tests. Defaults remain
   unchanged until fresh integrated qualification supports promotion.

Historical prototype speedups do not establish production executor/HTTP speed.
Measure the promoted path against frozen AR controls with the same model, prompts,
context, output budget and hardware. Keep aggregate output rate and per-request
latency separate; do not widen cohorts or alter kernels in this integration task.
