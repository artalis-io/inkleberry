# Bounded batched decode

Status: **native feasibility qualified; product integration in progress**.
The [M1–M4 product integration plan](batch-product-integration.md) freezes native
optimization and separates internal execution, provider, serving and continuous batching.
Original design reviewed 3 December 2026.
Provider/serving batching is not implemented. See the [phase foundation](../validation/batch2-forward-phases-2026-12-03.md)
and [grouped projection evidence](../validation/batch2-grouped-projections-2026-12-03.md)
for executed results. The [numerical profile contract](numerical-execution-profiles.md)
supersedes cross-profile exact-token gating: legacy keeps its goldens; experimental
grouped MMA requires independent numerical/task/isolation qualification.
Baseline: [`v0.1.0`](https://github.com/artalis-io/inkleberry/releases/tag/v0.1.0),
commit `2c79ad335af83dd68e7a3fd365bdadfa65e8a531`.
This change adds documentation only. No runtime, ABI, kernels, goldens, dependency,
launch policy or deployed service changes are part of this design pass.

## Decision

Build an opt-in, fixed-cohort decode executor before continuous batching. Load the
model once; keep one GPU worker/execution owner. Share eligible matrix operations
across independent sequences, while each sequence owns its history and outcome.
Preserve the released singleton execution path and keep batching disabled by default.

First target: Linux RTX PRO 6000 Blackwell, NVFP4 AR without MTP, FP8 global KV
and the existing BF16 local-cache representation, greedy decoding. Prototype
cohorts contain 2, 4 or 8 requests; ordinary singletons use the existing runner.
These are proposed qualification widths, not capabilities available today.
Memory planning can reject a width/context combination that does not fit.

Do not start by removing BUSY checks, opening multiple providers, introducing one
GPU worker per client, changing quantization, or treating speculative rows as users.
Do not introduce a model registry, scheduler framework, paged KV allocator or
second network stack to deliver this milestone.

## Read-only execution audit

The existing `batch`/`B` dimension is primarily consecutive tokens of **one**
sequence. It is not evidence that independent-request batching already works.

| Existing boundary | Evidence and consequence |
| --- | --- |
| Process/session ownership | [engine_runtime.c](../../src/engine/engine_runtime.c) has one live-session atomic gate; preparation, reset and destruction own stream/graph/arena resources. Retain the gate; a batch child must not prepare N public sessions. |
| Mutable execution state | [engine_internal.h](../../src/engine/engine_internal.h) puts position, KV/scales, convolution rings, graphs, sampling configuration, prefix and draft state on one session. Separating output buffers alone cannot isolate sequences. |
| Temporal rows | [engine_forward.c](../../src/engine/engine_forward.c) passes one `d_pos` and cache/ring set through the whole forward pass. [kernels_inkling.cu](../../cuda/kernels_inkling.cu), including static/dynamic convolution and fused local-store kernels, uses `pos0 + b` and earlier rows as prior token history. Independent users would corrupt each other. |
| Capacity | [engine_layout.c](../../src/engine/engine_layout.c) has one KV/ring set, one `d_pos`, eight token/scratch rows and a separate 2,048-token prefill workspace. Eight rows are not eight allocated sequence histories. |
| Sampling | [kernels_gemv.cu](../../cuda/kernels_gemv.cu) uses one sample configuration/seed and position `*d_pos + b`. Independent sampled sequences require different addressing; slot number must never change a sequence's random stream. |
| Draft verification | [engine_spec.c](../../src/engine/engine_spec.c) calls the target with `drafts + 1` rows and shared draft/commit state. Leave speculative verification and adaptive graphs unchanged. |
| Prefix checkpoints | [engine_prefix.c](../../src/engine/engine_prefix.c) saves recurrent/local state and a bounded global-KV shield. These host checkpoints are not complete independent device contexts. Do not reuse a checkpoint as a sequence without a complete state inventory. |
| Facade requests | [infer_request.c](../../src/infer/infer_request.c) already owns copied tokens, stream filtering, scope, cancellation and result state per request; the session busy lease serializes execution. Reuse these contracts rather than inventing HTTP-owned inference requests. |
| Terminal publication | [ifn_infer.h](../../include/ifn_infer.h) exposes content/reasoning/token events, not a terminal callback. [infer_request.c](../../src/infer/infer_request.c) publishes immutable results before a release-store terminal phase. Do not invent a finish event or treat the last token as safe resource retirement. |
| Public discovery | [ifn_infer.h](../../include/ifn_infer.h) already provides `query_extension` and bounded capability records. Independent request streams do not advertise simultaneous execution. |
| Serving | [core.c](../../src/serving/core.c) and the [lifecycle contract](../serving-lifecycle.md) have a single dispatch lease. Cohorts require an explicit additive handoff contract, not concurrent calls into the old worker. |

This audit identifies reuse candidates and hazards. It does not qualify existing
multi-row arithmetic for a new purpose or establish a batching speedup.

## Architecture and ownership

```text
HTTP/SSE and model-tool adapters       Embedded C caller
                │                           │
       Serving admission/cohort policy     │
                └─────────────┬─────────────┘
                       Public provider ABI
                     optional batch v-table
                              │
                     One native GPU executor
                 ┌────────────┴─────────────┐
          Existing singleton path    New cohort execution
                                     shared immutable weights
                                     private sequence state
                                     bounded shared workspace
```

HTTP authentication, principals, queue policy and cohort formation stay in the
serving layer. Keel remains behind `ifn_transport_api_v1`; no Keel changes or
network types enter batch/provider/kernel interfaces. The native executor receives
an explicit cohort and never waits for more users or creates an admission queue.
The model contract remains the owner of dimensions, visits, tensor roles and
quantization policy. Reuse `ifn_ar_schedule`, admitted weight views and checked
CUDA adapters; do not copy model geometry or create a generic execution DSL.

| Resource | Owner |
| --- | --- |
| Loaded tensors/tokenizer | Existing model; borrowed by its prepared session and batch child, never duplicated per lane. |
| Legacy arena/stream/graphs | Existing session; retain its exclusive process lease and destruction rules. |
| Extra sequence/device state and grouped scratch | Optional batch child of that session; explicit plan/prepare/close. |
| Tokens, output filter, cancellation/seal, callback sequence, result/error | Original request, retained while attached to a cohort. |
| Per-sequence KV/scales, convolution history, position and continuation metadata | Distinct lane storage; no overlapping writable spans between requests. |
| Per-token activations/controller/loop scratch | Either distinct lane regions or explicitly serialized scratch; no accidental aliasing across a pending operation. |
| Output ring, deadlines and principal charge | Existing serving job; remain per job through response drain and retirement. |

One prepared batch child per session initially. It is not another public native
session and does not acquire a second process execution owner. Do not byte-copy an
`ifn_session`: that would duplicate atomics and owned CUDA/resource handles.

## Native execution plan

### Singleton protection

The serving dispatcher selects the ordinary `request_run` when only one job is
selected, without a cohort dwell timer, batch allocation or different kernels.
The optional C batch entry must also support a one-member cohort by delegating
to the existing singleton run implementation. Its prepare stage allocates no
additional device state for width one.

Request attachment must not introduce recursive session locking. Implementing
that delegation may require a small, reviewed ownership helper around the existing
facade run entry; the numerical generation loop and CUDA launch order stay intact.
No alternate one-row GEMM, new sampling path or replacement CUDA graph is permitted.

A prepared multi-lane child must not redirect later ordinary requests through its
new forward driver. Test singleton operation both before and after a cohort, and
with an otherwise idle child still prepared. Batch-disabled applications pay no
extra device reservation. Any registration/host-bookkeeping overhead must still
pass the performance gate; source similarity is insufficient evidence.

### Independent sequences

1. Validate the whole cohort and compatibility before native execution: unique
   prepared requests, one parent session, supported settings, bounded extents and
   complete memory reservation. No partial subset is silently accepted.
2. Prefill members sequentially initially, preserving the released prompt/template
   and prefill arithmetic. Include cancellation/progress checks. This is not
   batched prefill and must be timed honestly.
3. Materialize each complete AR continuation state into its device-owned lane.
   Audit KV, scales, local history, **all four convolution-ring families**, position
   and the first predicted token/frontier. Preserve visit/controller scratch where
   its lifetime crosses a phase boundary. A prefix checkpoint alone is insufficient.
4. Perform one decode step for each live lane. Group only proven row-independent
   operators. Run sequence-dependent operators with that lane's state and absolute
   position, initially using existing B=1 launches where possible.
5. Copy/filter/publish each lane's output independently; settle its EOS, stop,
   output budget or cancellation without stopping healthy peers.
6. Finish after all members settle and CUDA work/cleanup retires. Do not admit
   replacements into this cohort or move live contexts to new slots.

The native prototype must first prove the prefill-to-decode state handoff. Reuse
the existing checked device-copy mechanisms and state accounting where valid;
do not create an on-disk checkpoint format. A bounded **one-time D2D transfer at
prefill handoff** is acceptable as a measured prototype cost. Repeated full-KV or
host round trips per decode token are not. Prefer addressed direct prefill later
only if it can be introduced without a broad legacy-engine refactor.

The first-token barrier waits for the selected cohort's prefills before publishing
its initial tokens. Report the resulting TTFT cost. Fixed cohorts deliberately
trade some latency and idle tail slots for a smaller, testable ownership model.

### Kernel reuse and isolation

| Family | First implementation / audit requirement |
| --- | --- |
| Embedding, normalization, dense/controller projections | Reuse unchanged row-capable launches only after row independence, strides, scale layout and visit ordering are tested. Controller `n_streams` can mean Q/K/V paths, not users. |
| MoE routing/grouping and expert projections | Verify route/slot mapping, repeated experts, scales and reduction ownership across users. A matching matrix shape alone is not sufficient. |
| KV stores, convolution, attention and fused post operators | Existing multi-row temporal launches cannot represent independent histories. Start with per-lane B=1 calls and explicit bounded activation packing where layout requires it. Do not pass an offset pointer while ignoring a different block/row stride. |
| LM head | Greedy row reuse is conditional on confirming the selected path has no position/sampling coupling. Per-lane B=1 is the correctness fallback; measure its bandwidth cost. |
| Sampled LM head and DSpark | Remain singleton-only initially. Later work needs per-sequence seed/config/absolute position and independently committed draft state. |

A new C cohort driver may implement a different execution schedule, but must use
the existing model/visit/representation policy and emit an operation trace checked
against the singleton semantics. Do not hand-copy hundreds of lines of model
policy or route singleton generation through a new generic interpreter to avoid
having two specialized executors.

First prove state isolation with a serial/reference lane runner; label it as such,
not as a throughput feature. Then demonstrate **actual grouped matrix execution**.
Per-lane stateful calls and small activation transfers can be expensive: retain
profiling evidence before replacing them with new device code.

Existing CUDA bodies, numerical defaults, namespace-reconstruction maps and goldens
stay unchanged. If profiling justifies an independent-sequence kernel, add a narrow
new translation unit/bridge surface with attribution and tests. Do not disguise an
algorithm edit as an upstream hash refresh. Add sources through the existing build
inventory and generated bridge machinery, not wildcard compilation or another build.

### Cohort shape and graphs

Qualify B=2 first, before allocating or implementing B=4/B=8 infrastructure.
Counts 1, 2, 4 and 8 are initial qualification buckets, not a permanent ABI or
scheduler restriction. Other widths require their own layout/numerical evidence
rather than an API redesign. Three queued jobs initially select two,
leaving one queued; do not invent an unqualified padded width. Once a cohort has
started, its width/slot identities stay fixed. Completed/cancelled lanes remain
allocated and masked until the cohort drains. Stateless work on inactive rows
requires proven independence and safe finite inputs; never let those rows write
KV/rings, emit output, sample, or contaminate active expert results.

Prototype N>1 eagerly first, selected by an explicit batch execution profile. Do
not inherit a singleton `fp8-graph` label while executing an eager cohort: report
the actual batch profile in discovery, preparation and each request result. A
caller requiring unsupported cohort graphs gets UNSUPPORTED, not a downgrade.
A legacy singleton delegation still reports and uses the existing singleton profile.
An explicitly selected grouped-MMA profile must instead retain its pinned arithmetic
with a padded row when alone; occupancy never selects the numerical profile.

Qualify fixed-width graph capture separately: stable
owned pointer tables, per-lane positions/masks, bounded graph storage and cleanup.
Do not recapture every token or compact/migrate a live lane. Keep existing singleton
graphs unchanged. A remaining single survivor of an N>1 cohort does not silently
switch kernels or move into the legacy session mid-generation.

## Optional public interface

Use a new typed header such as `include/ifn_infer_batch.h`, discovered through the
existing `query_extension`. Names below are design-level; allocate extension IDs
and freeze record layouts only after the native feasibility gate.

Proposed operations on an opaque, one-shot batch child:

| Operation | Contract |
| --- | --- |
| `info` | Supported widths, profiles, features and limits. |
| `create` | Parent session, copied request/emit/context bindings and configuration. |
| `plan` | Additional/combined live and peak memory before acquisition. |
| `prepare` | Explicit resource acquisition. |
| `run` | Synchronous execution using existing per-request events/results. |
| `close` | Cleanup before releasing attachments/resources; retry if pending. |

The eventual typed table can be named `ifn_infer_batch_api_v1`; this document does
not reserve numeric IDs, publish C declarations or promise a final binary layout.

No new exported dynamic symbol is necessary. Preserve ABI-major-1 table layouts,
existing record values and the baseline installed consumer. Use the existing
size/version/reserved-field and array count/stride rules. `max_active_runs=1`
continues to mean one process executor; do not set it to eight and trick an old
caller into launching eight concurrent `request_run` threads. Sequence capacity
belongs in batch-specific discovery, separate from prepared-session/run capacity.

Creation copies binding records and retains member lifetimes; callback contexts
remain caller-owned through `run` completion. Duplicate/foreign/invalid requests
fail without attachment. Attached requests cannot be run or closed independently;
those operations return BUSY. Cancellation/progress remain request-local through
the existing thread-safe functions. Close cannot detach live work or reuse a lane
before its final device operation and output callback have completed.

Preparation failure retains the batch handle for cleanup, following existing
prepare/close contracts. Cleanup-pending attachments/resources remain owned until
close succeeds. The parent session/model cannot close while a child remains.
Member result publication follows the existing release/acquire phase contract:
finish filter/seal/result writes before making that member terminal, and never
mutate its published result afterward. Progress/result queries must document their
concurrent-read guarantee explicitly; a terminal phase does not release attachments.
There is no new terminal callback in the first extension. The caller collects all
final results after `run` returns and cleanup completes. An executor-healthy return
is not proof every member succeeded: inspect each result, including cancellation
or request-local failures.

Initial N>1 compatibility rejects sampling, speculation, nonempty cross-request
cache scopes and unsupported weight/KV profiles **before execution**. Never silently
turn them off. The legacy runner retains all released features. A serving adapter
may select legacy before native entry when batch compatibility is absent, but it
must not replay a partially executed cohort through the legacy runner.

Use the existing session as prefill staging only under its exclusive lease.
Invalidate native prefix state **and** facade scope metadata before/after N>1 work;
a failed reset poisons/fences the session. Do not leave an old scope pointing at
another lane's overwritten KV. A singleton delegated to the legacy path keeps its
existing prefix behavior. Enabling multi-request prefix reuse is a later milestone.

Memory plans must include the already prepared legacy session, additional lane
histories, staging overlap, grouped scratch, host/request buffers and graphs.
Honor existing model/session limits and an explicit additional batch budget;
check combined session reservations without charging shared weights repeatedly.
Retain unknown vendor-allocation flags. Do not estimate N-sequence memory from
the old eight-row scratch size or assume eight 64K histories fit on a 96 GB GPU.

## Cancellation, completion and failures

| Event | Required disposition |
| --- | --- |
| Cancellation before attachment/native work | No lane execution; retain one authoritative cancelled result. |
| Accepted cancellation during prefill/decode | Finish already queued shared work safely, mask that member before its next step; healthy peers continue. No kernel-preemption claim. |
| EOS/stop/output cap | Seal that member once; retain its slot storage until safe cohort cleanup. |
| Callback stops / output ring fills | Stop the affected request without blocking the GPU worker on its client. |
| Late cancellation after success | Preserve existing TOO_LATE/seal semantics; no rewritten result. |
| Shared CUDA/stream/graph failure | Fail/fence the entire executor/session and fail unsealed members. Preserve already sealed results; record cohort/cleanup failure separately, abort affected unfinished HTTP streams, and never replay output or send a false successful terminal. |
| Cleanup failure or unresponsive provider | Retain handles, reservations and lane generations; retry cleanup only or let the external supervisor fence the process. |

Per-request sequence numbers, UTF-8/stop filters, usage and exactly-once terminal
publication remain independent. Callback spans are borrowed; callbacks must return
promptly. Use the existing request seal semantics rather than another cancellation
state machine. A stale cancellation or row ID cannot affect a later cohort.

## Serving integration follows the native gate

Extend the existing lifecycle core with an explicit bounded cohort handoff; do
not fork it or add a hidden queue. One worker consumes one cohort at a time.
Each admitted job keeps its existing envelope, generation ID, principal charges,
output ring, deadline and transport attachment. The loop retains cancellation
lifetime guards while the worker publishes multiple native request handles.

Keep ordinary HTTP requests independent: their authorization, IDs, SSE streams
and usage do not merge. No new batch endpoint or `n > 1` response semantics are
needed. Cohort capacity is operator policy, not an arbitrary client JSON option.

Form the largest supported compatible cohort that fits the explicit memory plan
from the FIFO head using already admitted jobs. Do not skip incompatible head jobs indefinitely: dispatch them
through legacy first. A smaller cohort may be selected before native work while
preserving original queue timestamps and ownership; never retry an executing
cohort after OOM or partial output. Do not wait to fill a cohort on the singleton path. Keep
principal/global limits unchanged; the built-in per-principal default of two does
not become eight just to improve benchmarks. Wider single-principal tests require
an explicit isolated test configuration or direct ABI callers.

Stream each member's chunks while peers continue, but retain its final HTTP
finish/`[DONE]` until the worker has safely completed the cohort and native cleanup.
The current token callback does not mean a member can close its request or release
its ring. Keep the cohort lease and per-job retention charges until cleanup is
established. Early native completion, final wire completion and resource retirement
are distinct; do not add an unreviewed completion callback to hide that difference.

This first fixed-cohort mode has a response-completion barrier: a short member can
wait for a longer peer even after its own EOS. Measure that tail latency and keep
the feature opt-in. Safe independent member retirement belongs to the later
continuous-batching contract. Original per-job output/drain
and absolute deadlines stay in force. No member joins an in-flight cohort yet.
Initial server batching configuration must reject incompatible prefix/speculation
combinations or explicitly select legacy before dispatch; no silent feature loss.

Keep logical job metrics per request and add bounded cohort-width/occupancy
metrics separately. Shared decode wall time is counted once for aggregate GPU
throughput: summing overlapping per-request durations is the wrong denominator.
Report real TTFT/ITL/queue time per member, not cohort latency divided by N.
Do not change the transport interface or put CUDA allocation policy in HTTP.

## Optimization methodology and concurrent prefill

Use the user-selected [inference optimisation skill](https://github.com/sybil-solutions/inference-optimisation-skill/blob/fda968e7fc1996aa23c67139c755fe541c9d4be0/skills/inference-optimisation/SKILL.md),
pinned at `fda968e7fc1996aa23c67139c755fe541c9d4be0`, as experimental
methodology. Its recommendations are hypotheses to validate for Inkling, not
permission to change precision, sampling, kernels or host configuration. The
skill and its four helper scripts were inspected before use; none were executed
for this design. Reuse Inkleberry's qualification tooling rather than introduce
a second benchmark or deployment system.

### Measurement contract

- Establish measured device bandwidth and representative matrix throughput before
  estimating ceilings. Record GPU UUID, clocks under load, driver, toolchain,
  model/tokenizer/checkpoint hashes, cache state and the actual execution profile.
  Nominal bandwidth is not a measured roofline.
- Account for Inkling's actual repeated visits, active-expert union, LM head,
  local/global KV precision and recurrent state. Dense weight traffic can be
  amortized across independent rows; KV and recurrent state remain per sequence.
  The generic helper's concurrency ceiling formula contains an additional factor
  of N; do not use its printed ceiling as evidence. Validate units and a simple
  dense-model case before using any adapted formula.
- Change one variable at a time. Use control → candidate → control blocks,
  identical seeded prompt panels and at least ten measured ordinary repetitions
  after warmup. A candidate must satisfy the agreed gates against both controls.
  Keep failed and rejected trials in an append-only experiment ledger with their
  commands, configuration and source identities; do not cherry-pick repeats.
- Reserve one otherwise idle GPU using an ownership-aware experiment lock. Agree
  the memory cap, required context and headroom before execution. Track host and
  device memory independently, including persistent state and scratch outside
  the allocator; a missing telemetry probe invalidates memory qualification.
  Cancel and drain owned work before bounded shutdown on a cap breach. Never
  stop unrelated processes or change global power/driver settings.
- Count actual tokenizer/provider tokens, never SSE chunks. Report **both**
  shared decode-phase aggregate throughput and end-to-end aggregate throughput:
  total completion tokens divided by first submission to last completion wall
  time. Report per-member TTFT, queue time and ITL separately. HTTP prompt tokens
  divided by TTFT is a labelled proxy, not a direct prefill-kernel measurement.
- Keep output budgets and natural EOS behavior explicit. Repeated filler or
  allocated KV alone does not establish usable long context. Require retrieval
  at multiple positions and concurrent full-length contexts before claiming
  N-user context support. Recheck a clean packaged build with the same workload
  after a measured optimization wins.

The inspected generic runner lacks Inkleberry's authentication, token-event,
terminal-result and owned-process cleanup contracts. Its concurrent case runs
only once, its prefill loop is sequential, and it does not enforce the required
control/candidate sequencing. Its queue helper does not fail closed on a failed
benchmark; its memory helper assumes a container/cgroup layout. These scripts
are reference material, not accepted qualification evidence without adaptation
and tests. Do not copy launch/stop commands or publish secrets or credential
paths in reports.

### Concurrent prefill is a separate qualification target

Distinguish simultaneous HTTP arrivals, multiple independent prefill contexts,
and actual overlapping or grouped GPU execution. Serially staging the first
cohort remains the correctness reference and makes **no concurrent-prefill
speedup claim**. The existing 2,048-token workspace is a temporal chunk of one
sequence, not a multi-user context or a scheduling policy.

Before promoting a concurrent-prefill implementation:

1. Measure c1/c2/c4/c8 at real prompt lengths 512, 2K, 8K, 16K and 32K where the
   agreed memory/context budget permits. Use distinct deterministic prompts,
   disable prefix reuse for the cold panel, record actual token counts and
   synchronize client arrivals. Include equal-length and mixed-length cohorts.
   Report cache-enabled warm workloads separately with verified hit counters.
2. Compare decode-only, prefill-only and mixed arrivals: introduce a long prefill
   while other users decode. Record actual prefill phase durations, total prompt
   tokens per shared prefill window, request queue time, TTFT and p95/p99 decode
   stalls. End-to-end throughput alone must not hide a starved short request.
3. Evaluate bounded prefill chunks against the serial reference with the same
   weights, precision, context, output budget and total memory cap. Chunk size
   trades throughput against existing users' stalls; tune it only after tracing
   where time goes. Do not silently enlarge buffers or rely on parallel CUDA
   streams as a substitute for scheduling and isolation.
4. Prove per-sequence positions, KV/scales and recurrent state remain independent
   across chunks. Grouped attention needs explicit segment ownership and causal
   masks; no attention or ring dependency may cross sequence boundaries. Test
   chunk tails, different lengths, cancelled lanes, context exhaustion and MoE
   routing/padding boundaries against independently prefilling each sequence.
5. Verify cancellation, deadlines, output backpressure and bounded fairness under
   mixed load, then run the full N-context retrieval/soak within the measured
   memory cap. Profile actual overlap/grouped operations before describing them
   as concurrent GPU execution. Keep graphs, speculation and precision changes
   separate so the source of a gain or regression remains attributable.

This qualification belongs to the batching roadmap, but concurrent-prefill
implementation follows the independent-state feasibility gate and a separate
review of chunk scheduling. It does not expand this design PR into kernel work.
No device ceiling, memory limit or performance result is asserted here; those
remain measured inputs and review gates for the experimental implementation.

## Qualification and regression gates

Use the actual v0.1.0 release package as baseline on the same reserved RTX,
checkpoint/tokenizer hashes, CUDA/toolchain, precision and sampling settings.
All results retain commands, seeds, requests, source/binary/kernel identities,
measured repetitions and failure histories. Do not reset between every request
when qualifying a persistent worker.

| Gate | Required evidence |
| --- | --- |
| Singleton correctness | All 28 frozen workload/profile groups still match. Eager/graph, AR/fixed/adaptive/sampled, prefix hit/miss and cancellation/recovery remain covered. |
| Singleton dispatch | Batch disabled and one-member dispatch use the original generation loop, kernel family and graph path; no batch wait or new per-token allocation. Test with child absent, idle/prepared, and after N>1 work. |
| Singleton performance | Paired interleaved baseline/candidate runs after warmup: propose <=3% median TTFT increase or decode-rate loss, and <=5% p95 ITL increase with enough intervals. At least ten measured ordinary repetitions; disclose fewer expensive long-context runs. Review gates before collecting results. |
| Measurement validity | Hold prompt/output workload, cache state, source/model/profile and device load constant. Record variability/confidence intervals; inconclusive/noisy comparisons do not pass by rerunning only favorable samples. Separate cold preparation, steady state and end-to-end HTTP. |
| Batch correctness | Widths 2/4/8; identical and mixed prompt/output lengths; distinct sentinel content; no cross-sequence attention/ring writes. Exercise positions 0–4, 15/16/17, 1023/1024, 1279/1280 and context-cap boundaries independently per lane. Compare every lane with independent AR baseline and teacher-forced logits at the same preceding tokens. |
| Numerical agreement | Legacy retains exact frozen tokens. Grouped MMA follows the [separate contract](numerical-execution-profiles.md): independent teacher-forced references, profile-local lane/occupancy consistency and external task tests. Cross-profile differences are investigated, not automatically rejected. No legacy golden refresh or silent arithmetic fallback. |
| Resource ownership | Checked sum/stride arithmetic; actual per-lane KV/scales/ring sentinels, OOM at each acquisition, retained failed cleanup, stale IDs, mixed legacy/cohort transitions and no leaked parent charges. |
| Lifecycle | Cancel first/middle/last member during prefill and decode; simultaneous completion, one slow reader, disconnect, output saturation, deadlines, shutdown and subsequent recovery. Cancellation of one member must not cancel another. |
| Actual batching | Profile shared multi-row matrix operations and weight traffic/launches; a serial loop of N singleton forwards is only a reference. Measure aggregate/per-member tokens/s, TTFT, p50/p95/p99 ITL, memory, occupancy, power and end-to-end duration. |
| Product benefit | Publish gains only with a matched comparison and a confidence interval excluding no gain. Propose at least one agreed representative B=2 or B=4 workload with >10% aggregate improvement before promoting beyond experimental; do not promise linear speedup or improvement for every context. |
| Installed serving | Public-extension C/C++ consumers, real JSON/SSE and replacement-transport tests; per-member usage/accounting and rejection behavior; bounded repeated mixed traffic on one loaded worker. |

The singleton performance gate applies to one-member submissions. One survivor
of an originally larger fixed cohort remains on that cohort's measured execution
path; tail occupancy is reported rather than disguised as singleton performance.
Compare equivalent warm/cold cache states and report any intentional N>1 cache
eviction separately, including the first subsequent singleton's TTFT.

The existing 16 formal scopes remain the singleton baseline. Changed handoff and
multi-member ownership assumptions require a focused source-map/composition review
and actual-C race/fault tests. Add a bounded cohort ownership model only for a
newly identified boundary; do not claim the old single-slot proof covers it or
restart the entire formal campaign as a substitute for native qualification.

## Approved B=2-first milestone order

| Milestone | Evidence before proceeding |
| --- | --- |
| M0 — State inventory | Checked device-state accounting and complete prefill handoff; identify scratch versus continuation state. |
| M1 — B=2 serial reference | Two private histories, one loaded model/executor, exact singleton equivalence and restoration. Not a throughput claim. |
| M2 — B=2 grouped decode | Actual shared matrix execution, measured packing/stateful-launch overhead and memory, exact tokens/logit diagnostics. |
| M3 — Wider cohorts | B=4/B=8 scaling, occupancy, mixed lengths and cancellation only after the B=2 gate. |
| M4 — Cohort graphs | Separately qualified fixed-width graphs; existing singleton graphs unchanged. |
| M5 — Provider/serving | Freeze additive ABI after feasibility; bounded handoff and independent streaming. |
| M6 — Continuous batching | Independently safe retirement, dynamic admission and slot reuse. |
| M7 — Concurrent/chunked prefill | Mixed-load fairness and the concurrent-prefill qualification above. |
| M8 — Speculative batching | Private drafts and per-sequence verification/commit semantics. |

The 10% aggregate promotion gate applies to the **combined meaningful grouped
execution path**, never to each individual operator. Retain individually useful
operators when they pass their own correctness and matched non-regression checks;
a small end-to-end contribution is not a reason to reject them. This is a minimum
experimental admission criterion, not a long-term optimization target. Set subsequent targets from measured weight
traffic, expert overlap and packing/launch overhead; no illustrative speedup model
is an Inkleberry measurement. Native B=2 feasibility is authorized; public ABI,
serving integration, speculation and changes to the released singleton path are
outside that authorization. CRust integration is not a prerequisite.

## Implementation sequence and review gates

1. **This PR: design/audit only.** Review the state inventory, additive child ABI,
   compatibility limits and performance acceptance thresholds.
2. **Native feasibility prototype, no public ABI freeze.** Prove complete state
   handoff with independent contexts, a serial oracle, grouped row-independent
   operations and per-lane legacy stateful launches. Measure setup/copy cost and
   logits before deciding which new kernels are necessary. Keep it explicitly
   experimental and keep the released path unchanged.
3. **Provider extension.** Freeze typed records only after feasibility; add CPU
   doubles, installed consumers, overflow/OOM/retirement tests and B=1 delegation
   qualification. No serving behavior change yet.
4. **Fixed-cohort serving.** Add bounded handoff, per-job streaming/cancellation,
   metrics and isolated RTX mixed-load qualification. Default remains singleton
   until correctness and performance gates pass; an eager-path slowdown requires
   the optimization gate before any promotion.
5. **Optimization, then continuous batching.** Profile before adding narrow new
   stateful kernels or fixed-width graphs. Dynamic joins, compaction, paged KV,
   concurrent/chunked prefill (with the qualification above), sampled batching
   and speculative batching each need
   their own ownership/numerical review; they are not implicit in this milestone.

Do not implement the next gate, change existing CUDA bodies, weaken golden checks
or make a batching claim based only on compilation. This document proposes the
review contract; it does not report executed batch benchmarks or tests.
