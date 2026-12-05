# Batched speculative decoding: greedy verification frontier

Status: private B=2 one-proposal prototype. The initial greedy frontier passed
100 native trials; learned DSpark ownership/execution is a separate qualification
mode. CPU tests/builds alone are not native qualification. No public/provider/
serving feature or production default changes. Sampled speculation and speculative
graphs are not implemented.

## Why a separate temporal dimension

Existing singleton speculative rows are consecutive tokens from one history.
The qualified cohort rows are independent histories. For B=2 and one proposal,
use four projection rows ordered `[lane0-anchor, lane0-draft, lane1-anchor,
lane1-draft]`. Dense/controller/expert/head operations can share those rows;
attention, convolution/recurrent history, position and publication remain lane-owned.
The initial proposal budget is two temporal rows per lane, not two users sharing
one temporal attention call.

The private cohort planner now accepts a checked temporal extent. Per-token
activation slices grow by that extent. Scalar positions/configuration and bounded
expert-group scratch retain their distinct layouts. Default AR/graph qualification
still plans one temporal row. CPU sentinels verify flattened token boundaries,
scalar position stride and unchanged history bindings. Production kernels and
model geometry are untouched.

## Native correctness gate before learned drafts

`make CUDA_ARCH=120a .build/batch-spec` builds the isolated client. Its only mode is
`--spec-frontier`. For the frozen eight-request short corpus it performs:

1. Capture the ordinary grouped-MMA autoregressive reference and check those
   tokens against the previously published frozen MMA sequences.
2. Verify one proposal per lane using existing grouped projections and the
   existing per-lane temporal attention/state kernels.
3. Exercise matching, deliberately wrong and alternating oracle proposals,
   plus actual prompt-lookup proposals from the existing lookup implementation.
   Oracle proposals establish controlled acceptance/rejection only; they cannot
   be used to advertise a speedup. Lookup misses use a valid deterministic Dirac
   proposal, which remains subject to ordinary verification.
4. Check the existing GPU acceptance kernel against an independent CPU acceptance
   oracle. Emit only the verified prefix, truncated by EOS, output budget or the
   lane cancellation boundary. Positions/anchors and outputs remain per lane.
5. Reverse execution and swap physical lanes; stop either lane after four output
   tokens while the other completes; replay the released singleton afterward.

Four panels each contain one AR reference and 24 proposal/order/cancellation
trials: 100 native trials and eight final legacy replays when fully executed.
The validator requires the complete schedule, frozen reference identity, exact
committed tokens and consistent work counters. No tolerance or golden change is
used to conceal a divergent verification frontier.

Rejected temporal rows may occupy future KV/ring slots, as in the existing
singleton verifier. They are never published; a continuation must overwrite them
before they can become visible at its committed position. Exact continuation after
forced rejection is a required native gate, not established by CPU policy tests.
After terminal EOS/budget truncation the lane is retired and its activation rows
cleared; this prototype exposes no resumable speculative session API.

Capture-free target execution is intentional for the first gate. The target stays
in the existing grouped-MMA arithmetic family; temporal verification must first
match the one-row-per-lane reference. Any divergent token stops qualification for
operator/state diagnosis. Do not silently adopt a different numerical profile.

## Next implementation gates

- **Learned DSpark drafts (adapter implemented):** the separate checked lane inventory includes all three draft
  KV/scales/capacities, convolution history, taps, workspace, anchor, proposals,
  acceptance outputs and probability/correction buffers. Immutable draft weights
  remain shared. The current AR inventory explicitly rejects MTP; do not bypass
  that guard or bind only the target history and assume draft state is isolated.
  The adapter reuses the canonical arena planner to validate every binding,
  then the existing draft/commit launches. `--learned` additionally compares every
  observed learned proposal with the proposal from an independent one-token AR
  continuation at the same own-lane prefix. This tests draft isolation and rejected
  future state, not just target outputs that could hide poor/corrupted drafts.
- **Fixed one-draft learned execution (qualification gate):** independent per-lane acceptance/position,
  asymmetric rejection, EOS/cancel boundaries, and overwritten speculative future
  state. Preserve the grouped AR baseline and qualify full natural outputs/tasks.
- **Measurement:** matched monitored AR/candidate/AR runs, at least six samples,
  separate prefill and preparation, aggregate decode and per-request TTFT/ITL,
  accepted proposals per verification and transferred/resident bytes. Measure real
  lookup/learned drafts separately; never use oracle acceptance as throughput data.
- **Depth and graphs:** widen temporal verification only within checked row and
  workspace capacities; independently qualify speculative graph keys, mask/slot
  retirement and mixed accepted lengths. Preserve the existing singleton graphs.
- **Sampling:** proposal probabilities, target residual correction, lane-local RNG
  and independent distribution tests before exposing non-greedy execution. The CPU
  greedy oracle in this milestone does not validate sampled acceptance.
- **Provider/serving:** additive ABI, output ownership, backpressure and real HTTP
  concurrency remain governed by the [batching design](batched-decode.md).

## Reproduction and safety

```sh
make batch-spec-check batch-width-check cohort-graph-check
python3 tools/run_batch_spec.py "$MODEL" --gpu "$GPU_UUID" \
  --baseline "$FROZEN_B2_ISOLATION" --out "$NEW_OUTPUT"
# An explicitly reviewed idle-resident process snapshot can additionally use:
# --resident-pids PID_A PID_B
# Add --learned to include mtp.safetensors and learned proposal-state comparisons.
```

The runner pins model/source/binary and raw-output hashes, validates the frozen
reference and serializes GPU jobs. It retains the existing shared-residency
admission guard: at least 32 GiB free before loading, with exact reviewed PIDs.
It never stops workloads or force-kills live CUDA execution on a timeout. Failed
synchronization/retirement retains the private owner until process exit, rather
than proceeding through another inference or freeing referenced memory.

During implementation, both core-1 cards had a new vLLM deployment holding about
72.7 GiB per card and only about 24 GiB free. Native execution was not admitted;
those processes and the 32 GiB guard were left unchanged. The reservation later
became empty/idle with about 95 GiB free, so qualification used the normal idle-GPU
guard without admitting or stopping resident processes. The initial 100 native
frontier trials passed; the short corpus produced zero prompt-lookup hits, so
those results do not establish useful speculative throughput.

## Executed implementation checks

The private native target compiles and links on core-1 with CUDA 13.5 / sm_120a,
without loading weights or launching inference. Host state/layout, greedy policy
and receipt regressions passed, as did installed consumers, reference-free and
extracted release checks. These establish build/host behavior only. GPU acceptance,
state continuation, token equivalence, learned drafts and performance remain
unqualified until the native gate is actually executed.

## Correctness checkpoint and performance hold

The initial frontier passed 100 native trials and the learned extension passed
124, including independent per-prefix draft proposal checks. Exact frozen target
outputs were preserved. See the [recorded evidence](../validation/batch-speculative-frontier-2026-12-04.md).
No valid performance run has been collected. Further measurement explicitly awaits
the user's command; no GPU benchmark or inference job from this task is running.


## Long-output gate (2026-12-05)

Short native timing measured a repeatable 26.5% aggregate gain, with worse tail
inter-token gaps; see the [timing evidence](../validation/batch-speculative-timing-2026-12-05.md).
The following [long-output gate failed](../validation/batch-speculative-long-2026-12-05.md)
at output index 30 on the copying task, despite exact full grouped-AR references.
Learned drafts, long timing, graphs and serving promotion remain blocked pending
first-divergence analysis. Kernels and goldens remain unchanged.


The [first-divergence diagnosis](../validation/batch-speculative-trace-2026-12-05.md)
attributes the observed first difference to temporal attention partitioning, not
different KV contents. Exact-token qualification remains blocked. Test a narrowly
scoped per-row attention policy with existing kernels before considering a
separate numerical-profile contract.


## Per-row attention follow-up

The private [per-row variant](../validation/batch-speculative-row-attention-2026-12-05.md) now passes 62/62 long-output trials
with exact frozen outputs and measured short/long gains of 14.2% / 28.2%.
The original temporal-attention failure is retained as historical evidence.
Provider/HTTP integration, graphs and broader context/sampling qualification remain
separate gates; this is not production promotion.


## Fixed B2 target/head graph ownership

The private `--spec-graphs --learned --row-attention` qualification variant captures
only the existing target forward, lane-norm gathering and grouped LM head. Draft
execution, acceptance verification, committed-output publication and cancellation
remain eager. No kernel mathematics, goldens, singleton graphs, public ABI or
serving defaults change.

One trial owns the graph cache, stream, fixed model/activation/history arenas and
per-row attention positions. Every capture has temporal width two, MTP commit
enabled and the same grouped greedy numerical profile. Keys distinguish active
lane mask, execution order and physical row mapping. Tokens and positions are
mutable device inputs uploaded before capture/replay; they are not graph keys.
Temporal-one AR references always remain eager.

Graph replay has no host pointer-binding side effects. The wrapper explicitly
restores grouped-head bindings before D2H reads, preserving the eager return
invariant on both capture and cache-hit paths. Capturing restores host-only MoE
counters because a capture records work rather than executing the forward.

The existing graph owner handles begin/body/end/launch errors and poisoning.
There is no silent eager fallback. Synchronization and physical graph retirement
precede freeing lane arenas, histories or the model. Unproved retirement retains
the owner until diagnostic process exit. The B2 fault suite enumerates all twelve
mask/order/mapping keys and verifies failures, poisoned-cache behavior and retained
ownership, in addition to the native output/cancellation gate.

Timing compares eager speculation / graphed speculation / eager speculation, with
two warm-up rounds covering both lane orders and six measured repetitions in each
of two campaigns. Measured candidates must create zero graphs, match frozen output
tokens and perform the same proposals, acceptances and target steps as both
neighboring controls. Graph creation records remain retained. Throughput and
per-request token gaps are separate qualification dimensions.


The [executed graph qualification](../validation/batch-speculative-graphs-2026-12-05.md)
passes 124 short and 62 long trials, with exact outputs and repeated monitored
short/long timing. Incremental throughput gain is only 0.24–0.28%; retain this as a
qualified fixed-B2 prototype, not a major speedup or serving promotion. Draft,
verification and publication remain eager.
