# Inkling 2 Small as a persistent inference provider

**Design for review · 18 December 2026 · no implementation yet**

[PR #159](https://github.com/artalis-io/inkleberry/pull/159) qualified an experimental research driver. The first product milestone is a C application that loads Small once, streams several independent requests, cancels one during prefill, and safely serves the next request without reloading weights. A separate failure drill must demonstrate containment and replacement after an incomplete two-device commit.

## Recommended decisions

1. Build Small as an optional provider behind the [existing inference ABI](../inference-abi.md), using its own artifact and explicit backend identity. Keep Mini the default. Start on Linux x86-64 with two RTX PRO 6000 Blackwell Max-Q devices and the pinned Small checkpoint.
2. Ship the first qualification harness with one execution owner, one prepared session and one active greedy text request. Retain immutable weight caches between requests. Reset all sequence state. Enable neither prefix reuse nor speculative execution initially.
3. Put process replacement outside the library. One worker process owns both devices. A supervisor replaces the whole worker on poison. In-process embedders retain responsibility for process lifetime.
4. Qualify independent B=2 requests and safe retirement before admitting replacement requests into a running cohort. Keep speculative verification and multi-request batching separate.

These are proposed boundaries. New public extension IDs, configuration names, performance gates and deployment changes require review.

## Starting point and reuse

The [checkpoint inventory](inkling2-small.md#checkpoint-and-hardware-evidence) describes 24 shards and 363.27 GiB of tensor payload. The 48 decoder layers use 40 NVFP4 and eight MXFP8 expert banks. Attention layout is a separate property. The initial 24/24 split assigns layers 0–23 and 24–47 to different devices. Their memory requirements differ.

The [accelerated numerical contract](../performance/small-decode/accelerated-numerical-contract.md) qualifies specific BF16 attention and four-plane NVFP4 operations. Its name identifies a test contract. A runtime profile must additionally specify the checkpoint, KV representation, attention path, dense and expert plans, QKV variant, device layout and decode policy. Preserve the FP32 reference. No silent precision change, fallback, or change in arithmetic when a neighbour enters or leaves. Do not promise identical greedy decisions across arithmetic profiles.

| Existing component | Use in the provider |
|---|---|
| [Research driver](../../test/inkling2_small_text.py) | Keep as an oracle. Port shard checks, allocation planning, cache ownership, step and commit control into C11. No Python or patch application in the packaged runtime. |
| [CPU provider](../../src/infer/cpu/provider.c) | Follow the separate provider-table pattern. Share qualified input, filtering and lifetime helpers where their semantics match. Leave Mini model discovery and its budgets alone. |
| [Native Small driver](../../test/inkling2_small_text.c) and CUDA experiments | Promote only the measured configuration into canonical build sources. Freeze build flags, tensor geometry and plan fingerprints. Test the packaged objects against the oracle before tuning. |
| [Serving lifecycle](../serving-lifecycle.md) | Reuse bounded queues, deadlines, ownership, terminal records and per-client backpressure. Keep HTTP, Keel and HS policy outside the executor. |
| [Batch extension](../../include/ifn_infer_batch.h) | Discover and test each capability independently. Return unsupported until each implementation passes its gates. |

### Ownership

| Owner | Owns | Releases when |
|---|---|---|
| Model | Verified shard descriptors, mappings, tokenizer, immutable tensor metadata | All sessions are closed and backing reads retired |
| Session | Both CUDA contexts or retained runtime references, streams, events, dense weights, expert tiers, staging and scratch | All work has retired, or the poisoned process exits |
| Request | Copied input, stop state, cancellation token, progress, terminal result | Caller closes the detached request |
| Lane | Private KV, convolution rings, residuals, positions, generated history and any verifier checkpoint | Completion is proven on every participating stream and the lane is detached |
| Serving scheduler | Queue, admission accounting, deadlines, membership and output rings | Transport and provider each release their own references |
| Supervisor | Worker identity, device reservation, readiness, drain and restart policy | Old process exit and device reclamation are verified |

Suggested placement is model geometry and tensor checks under `src/model/`, execution under `src/engine/small/`, CUDA adapters under `src/cuda/`, and provider handles under `src/infer/small/`. Keep policy in the existing serving layer. Share math with Mini through explicit dimensions and scratch spans. No global maximum-sized stack frames. The serving layer must never select a CUDA kernel.

## Admission and memory planning

Validate checkpoint manifest, shard coverage, tokenizer and template before readiness. Reject incompatible formats, duplicate devices, unsupported plans and unqualified profile combinations. Resolve stable device UUIDs and test required copy paths. Do not assume peer access. Include any pinned host relay in the plan.

Use the existing model and session limits and `session_plan` totals. The base plan cannot describe asymmetric GPU or pinned-memory limits. Propose a versioned, optional typed session extension for the ordered UUID pair, per-device budgets, pinned bytes, RAM backing budget, backing mode, scratch ceiling and lane count. Require a matching plan query for per-device peaks and estimates. Review the extension before allocating IDs. Keep all existing v1 records and exports unchanged.

For each device, count resident tensors, expert slots by encoding, lane histories, scratch, handoff buffers, outstanding copies, temporary load peaks and vendor headroom. Compute maxima over simultaneous lifetimes. Check every multiply, addition and alignment before allocation. Report mapped bytes separately from owned host memory. Count pinned pages within the host budget and enforce the pinned sublimit independently.

For FP32 K and V with eight KV heads and 128 elements per head, one layer position costs 8,192 bytes. With compact local rings the aggregate lane estimate at capacity C is

```text
8192 × (40 × min(C, 1024) + 8 × C)
```

At 8,192 positions this is 832 MiB before scratch and alignment. The distinct-position long-prompt variant needs 3 GiB. Charge the layout actually selected, using each device's own layer counts. Include tile overlap and verifier reservations separately. Never use the compact estimate to admit a wide layout.

* Reserve the two devices and host budgets as one transaction before preparation. Partial initialization unwinds in reverse dependency order. A free-memory snapshot is advisory. Unknown required peaks fail closed unless a validated conservative bound is available.
* Start with bounded RAM and mapped SSD backing, bounded pinned staging, and the qualified VRAM cache policy. Permit RAM-resident mode when provisioned. GPU-resident mode requires actual fit. Track physical storage reads separately from page-cache hits.
* Key expert slots by checkpoint fingerprint, layer, expert, encoding and generation. Publish only after successful copy completion. Hold read references through the last GPU consumer. Evict only retired slots. A cancelled prefetch must finish safely or discard its unpublished entry before reuse.
* Charge queue and ring bytes before accepting an envelope. Before GPU dispatch, validate actual tokenized input plus output reservation against context. Exact fit succeeds. Overflow returns `IFN_INFER_CONTEXT_LIMIT`. Use `IFN_LIMIT` for policy limits, `IFN_BUSY` for transient execution contention and `IFN_UNSUPPORTED` for absent features. Keep completed but draining requests charged until retirement.

## Streaming, cancellation and commit

The executor is the sole writer of the two device histories. At each safe boundary, finish dependent copies and kernels, validate both devices, commit both device cursors, then seal host state. Publish only committed output. Treat the first irreversible update as the point after which failure poisons the worker. A partial commit is never a successful token.

1. Prepare a one-shot request. Bind cancellation to its generation. Queued cancellation consumes no GPU work. A late cancellation of an old generation cannot touch a successor.
2. Check cancellation before dispatch, between bounded prompt slices, around blocking transfers and before each decode or verification step. Track processed prompt tokens only at completed boundaries. A blocked kernel cannot be preempted by a cancellation flag.
3. Use ABI event ordering, borrowed callback spans, stop filtering, UTF-8 assembly and reasoning separation. Copy into the existing per-request SPSC ring. A full ring cancels its request without blocking peers. Reserve terminal delivery separately. Never expose draft tokens or retract a delivered prefix.
4. Race completion and cancellation at one atomic seal. Accepted cancellation precludes normal success. Device failure can still produce failure. Keep the session lease and request attachments until draining and physical retirement succeed. Do not let a terminal result alone enable slot reuse.
5. For later suffix drafting, preserve an independent verifier checkpoint per lane. Verify rollback of KV, convolution, residuals, positions and output counters across sliding-window boundaries. Rejected proposals must never affect committed usage.

## Device failure and replacement

Follow the [existing Small failure contract](inkling2-small.md#gpu-failure-and-retirement-contract). A process boundary is the recovery unit for the dual-GPU owner.

| Event | Required disposition |
|---|---|
| Invalid request or rejected reservation before mutation | Release tentative charges and leave the healthy session usable |
| Cancellation, deadline, slow client or ordinary draft rejection | Drain or rewind at a proven boundary. Retire only affected work. Escalate if cleanup fails |
| Failed copy, synchronization, rewind, partial commit, device loss or failed teardown | Mark session poisoned, stop admission and publication, fail all attached work on that owner, drop readiness and require process replacement |
| Stalled worker without reliable completion | Supervisor withdraws readiness, fences output, enforces a bounded shutdown deadline and reaps only its own worker. If device reclamation is uncertain, quarantine the pair |
| Repeated startup or probe failures | Stop automatic retries after a configured budget. Alert with worker generation, device IDs, failure stage and last committed position |

For initial serving, let the existing service manager supervise the entire server process. This avoids adding an IPC protocol to the library. On abrupt death clients may receive a broken connection. Never synthesize successful completion or replay a request automatically. A gateway must discard the old connection generation. An in-process caller gets a poisoned handle and must replace its worker process. No library-initiated exit, device-wide reset or restart of unrelated services.

A replacement starts only after the previous process has exited and GPU access and memory are available again. Assign a fresh worker generation, reopen verified artifacts, build empty mutable state, run a deterministic warm-up and a second independent probe, then publish readiness. Bound retries with backoff. Keep liveness, readiness and actual inference progress separate. HS owns placement, routing and service policy.

## Continuous batching after singleton qualification

The scheduler chooses members and time slices. The executor receives compatible tickets and computes a bounded step. First qualify independent greedy B=2 with different prompts, unequal lengths and both lane positions. Keep the same numerical profile at one active member. Independent request batching, temporal verification and prompt rows have separate counters.

Use the [incremental lifecycle](../provider-incremental-lifecycle.md) for fixed members. For refill, use generation-qualified tickets through the existing optional refill and prefill extensions where supported. Respect their mutually exclusive modes. A stale completion, output event or cancellation is rejected before touching a recycled lane.

Prioritize ready decode work, then admit a bounded prefill slice under an explicit latency budget. Ensure queued work ages into service. Check the memory plan before every insertion. Measure long-prefill interference with a short live stream. If safe interleaving is unavailable, advertise fixed cohorts only. Defer B=4 and B=8 until measured per-request latency, fairness and memory justify them.

## Implementation and review gates

| Stage | Deliverable | Evidence required to advance |
|---|---|---|
| P0 | Native build manifest, model validator and resource planner | Reproduce the pinned oracle from a clean checkout. Cover malformed shards, arithmetic overflow, one-byte budget boundaries, asymmetric devices, pin failure and partial allocation rollback |
| P1 | Persistent private C executor, greedy singleton | Load once. Alternate real code and prose. Check FP32 controls, accelerated contract, per-layer probes, causal state, cache eviction and RAM versus SSD output. Confirm no request history survives |
| P2 | Optional installed provider and streaming | C and C++ consumers, capability rejection, correct token accounting, stops, UTF-8, concurrent cancellation, late cancel, backpressure and deterministic post-cancel probes |
| P3 | Failure containment before any persistent deployment | Inject faults before and after each device commit and host seal, during copies, retirement and teardown. Kill or stall an isolated worker. Prove no stale publication, no reuse after poison, bounded replacement and quarantine when reclamation fails |
| P4 | Fixed B=2 then continuous admission | Match independent executions. Exercise unequal completion, cancellation, stale tickets, refill, pressure and mixed prefill/decode. Verify admission, cancellation, retirement and shutdown invariants using existing protocol models and C schedules |
| P5 | Optional speculative mode and packaged serving | Compare ordinary and suffix-assisted runs separately. Validate both HTTP APIs through the packaged provider, then run a fresh eight-hour mixed workload with stable memory, terminal accounting and recovery checks |

At every stage run Mini regressions and keep its serving defaults unchanged. Track cold load, TTFT, prefill, useful decode, time between delivered tokens or bursts, cancellation-to-retirement, queue delay, per-device peaks, pinned memory, expert misses and transfer stalls. Report distributions per workload and active request count. Use the qualified 8,192-input and 512-output replay plus the 21,800-token rotation as controls. Agree on latency and resource limits using P1 measurements before promoting dynamic scheduling.

**Review requested.** Approve the separate provider artifact, the typed resource-plan extension direction and whole-process recovery boundary. Begin with P0 only after design review. No production HS configuration changes are part of this proposal.
