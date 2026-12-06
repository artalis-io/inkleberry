# From qualified batching to a serving product

Native optimization is frozen. Kernel mathematics, singleton goldens and the
released singleton execution policy remain unchanged. The next work integrates
the qualified machinery rather than opening another optimization campaign.

| Milestone | Scope and exit gate |
| --- | --- |
| M1 — Native executor | Reusable internal fixed-B2 greedy MMA AR executor, explicit profile, checked memory plan, owned histories/activations, independent cancellation and retryable physical cleanup. Exact frozen outputs, failure injection, solo/peer isolation and singleton replay must pass. |
| M2 — Provider | Additive discovered ABI extension with retained request attachments, typed capability/profile discovery, memory reservation, terminal results and cleanup retry. Installed C/C++ consumers, concurrent cancellation and formal cohort-lifecycle checks. |
| M3 — Fixed-cohort serving | Bounded membership selected by the existing scheduler. Independent JSON/SSE streams, backpressure, deadlines, disconnects, usage and admission. Real persistent mixed HTTP qualification before opt-in rollout. |
| M4 — Continuous batching | Safe independent retirement, dynamic admission and slot reuse, then chunked prefill and latency-aware scheduling. Extend the existing protocol models before enabling reuse. |

The scheduler owns cohort membership. The executor owns numerical execution.
HTTP, principal limits, queue fairness and transport policy never enter model
mathematics. Keel remains behind the existing replaceable transport interface.

## Numerical and serving policy

Profiles are chosen explicitly per request and remain invariant when peers join,
finish or cancel. Legacy requests keep the released singleton path, including
speculation. MMA requests keep their qualified physical row geometry even when
alone. Reject incompatible profiles before execution; never silently substitute
arithmetic or replay a partially executed cohort through another path.

The initial operator-facing policies will be **Latency** (singleton speculation)
and **Throughput** (fixed-cohort execution). These are M3 configuration contracts,
not settings implemented by M1. An eventual adaptive scheduler may select only
within a request's explicitly admitted numerical profile. Whether both policies
can share one prepared weight/session configuration must be established by
provider capability checks, not assumed. M1 intentionally rejects MTP-enabled,
prefix-enabled and graphed parents; no released feature is silently disabled.

## M1 internal boundary

`src/engine/engine_batch.h` is private, not an installed ABI. Its one-shot owner
leases an already prepared parent until explicit close. Conflicting session
generation/reset/prefix/destruction operations return BUSY during that lease;
thread-safe cancellation remains available. Inputs, controls and callback contexts
remain borrowed until successful close, including after a failed run. No callbacks
occur after run returns. Accepted-run results are then readable; rejected calls
leave result storage untouched. Results do not authorize freeing device resources.
Callbacks cannot reenter mutable executor operations. Cross-thread cancellation uses each request's borrowed cancellation
control; the later provider supplies lifetime guards for those controls.

Planning includes the existing resident weights and parent session once, two
private histories, row-contiguous activation scratch, grouped-head storage and
host owner bytes. An explicit additional-device budget and free-headroom check
precede acquisition. No GPU allocation occurs in decode. Partial acquisition
retains its handle for explicit close. A failed synchronization cannot release
referenced allocations or the parent lease; successful frees are recorded so a
retry cannot double-free. Device errors poison the owner/parent rather than
falling back to another numerical path.

Plan totals cover owned arenas, not total VRAM. CUDA/cuBLAS/driver workspace is
not claimed as exactly known; headroom must account for it. M2 must preserve the
provider's unknown/vendor-allocation flags when exposing combined reservations.

The canonical layout helpers move from test headers into the engine; historical
qualification includes remain thin compatibility wrappers. All maintained runners
pin the canonical helpers as well as their wrappers. The executor calls the same
shared forward phases and existing grouped expert/head launches. Diagnostic
instrumentation and benchmark switches stay in tests. Sequential first-token
prefill reuses the released runtime under the already-owned parent lease, retaining
its chunking/head policy. There are no cloned kernels or alternate converters.

M1 starts with physical B2, greedy AR and NVFP4/FP8 target state. Wider profiles,
graphs and one-proposal speculation remain preserved in the qualification harness;
they are not implicitly enabled in the provider. This narrow first integration
reduces the number of simultaneous lifecycle changes.

## Verification sequence

1. Real-owner CPU fault tests: explicit profiles, full bounds/overflow checks,
   allocator failures, partial acquisition, independent cancellation, reentry,
   synchronization/free failure and cleanup retry.
2. Native short and long frozen corpus: normal/reversed slots, solo padding in
   either slot, cancellation of either member, immutable profile and released
   singleton replay after restoring bindings. CPU doubles do not prove numerics.
3. Before M2 attachment publication: extend the existing preparation/retirement
   protocol models for a cohort retaining multiple request attachments. Reuse the
   repository's pinned TLC/Lean tools, model runners, source maps and negative
   mutation/witness checks. Do not establish a second verification framework.
4. Before M3: composition tests across queue admission, native cancellation,
   output rings, deadlines, disconnect and shutdown; existing per-job limits and
   charges remain authoritative.
5. Before M4: model and test that terminal publication is distinct from physical
   retirement, and no slot can be reused while a former owner can still write.

M1 adds no public batch endpoint, new scheduler, network dependency or automatic
deployment. Qualification results belong in versioned validation receipts; the
existing native performance reports do not qualify a new provider or HTTP path.

## M1 qualification checkpoint

The [native executor report](../validation/native-batch-executor-2026-12-05.md) records
36 final cohorts, 60 exact member results and six singleton replays on core-1, plus
CPU ownership/failure tests and the bounded retirement-model extension. The optional
[M2 provider extension](../provider-batching.md) is now implemented and
[qualified](../validation/provider-batch-2026-12-05.md).

## M3 integration checkpoint

[Fixed-cohort serving](../fixed-cohort-serving.md) connects bounded FIFO dispatch
to the public provider extension, with independent HTTP/SSE lifecycles and a
shared physical-retirement barrier. The default latency policy stays singleton;
throughput explicitly selects grouped MMA even when only one request is active.
[RTX evidence](../validation/fixed-cohort-http-2026-12-05.md) records persistent
HTTP, long-output and failure-path results, including unsuccessful campaigns.
Continuous admission, slot reuse and mixed prefill/decode remain M4 work.

## M4.1 internal lifecycle checkpoint

[Incremental retirement](incremental-lane-retirement.md) introduces synchronized
bounded advancement, independent terminal/borrow retirement and generation-checked
reuse between empty cohorts. [Qualification](../validation/incremental-lanes-2026-12-05.md)
records lifecycle and frozen native-corpus results.

## M4.2 provider checkpoint

The [incremental provider lifecycle](../provider-incremental-lifecycle.md) is
implemented and [qualified](../validation/provider-lifecycle-2026-12-05.md).
Published members can detach and close while peers continue, with no change to
the original synchronous table.

## M4.3 HTTP integration

The throughput coordinator drives begin/step and retires members independently.
It masks released cohort entries before done; HTTP input slots can be reused
without the worker visiting a new generation during peer execution or cleanup.
A separate shared-owner guard still blocks new dispatch. Dynamic GPU admission,
slot refill and mixed prefill/decode scheduling remain next.

## M4.4 native lane refill

[Native admission](native-lane-refill.md) and its
[RTX qualification](../validation/native-lane-refill-2026-12-05.md) establish
vacant-lane refill while a peer remains attached, with synchronized sequential
prefill, fresh generations and retained failure ownership. Numerical execution
and singleton paths are unchanged. This is private native capability; provider
and HTTP membership still stay fixed. Chunked prefill/fairness follow later.

## M4.5 provider refill

[Generation-scoped provider admission](provider-lane-refill.md) and its
[RTX qualification](../validation/provider-lane-refill-2026-12-05.md) add optional
table ID 6 without changing old ABI tables. Accepted failures retain requests;
retirement checks the current public generation before releasing native borrows.
Provider and native capability are now available; HTTP scheduling remains fixed
membership until its separate integration. Sequential prefill still pauses peers.

## M4.6 HTTP scheduler refill

[Opt-in lane refill](http-lane-refill.md) transfers FIFO requests through two bounded
atomic handoffs into retired provider slots while peers continue. The serialized
loop retains queue/admission ownership; the worker retains all provider execution
and safe retirement. Default fixed throughput and singleton latency stay unchanged.
Sequential prefill can pause peers; chunking, fairness and batched HTTP speculation
remain separate milestones.

## M4.7 native bounded-prefill checkpoint

The [private cursor design](chunked-prefill-fairness.md) and
[RTX evidence](../validation/prefill-fairness-2026-12-06.md) establish resumable
existing prefill invocations with caller-selected decode interleaving. Pending
prompts retain ownership and cannot publish terminal results early. Public ID6
and HTTP keep synchronous admission until an additive provider contract and
serving policy are separately qualified.
