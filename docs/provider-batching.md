# Optional provider batch extension

M2 exposes the native fixed-cohort executor through the existing inference
provider discovery entry point. The base ABI 1.x tables and singleton numerical
profiles remain unchanged. HTTP scheduling belongs to M3, outside this extension.

## Discovery and explicit arithmetic

Include `ifn_infer_batch.h` and call the base table's
`query_extension(IFN_INFER_EXT_BATCH_API, 1, &table, &error)`. Unsupported backends
return `IFN_UNSUPPORTED`; callers must handle that explicitly.

Create an `nvfp4-ar` model and a session with execution profile
`grouped-mma-v1`. Each request must also carry a version-1
`IFN_INFER_EXT_BATCH_REQUEST` payload explicitly selecting `grouped-mma-v1`.
The ordinary request defaults are deliberately insufficient for this opt-in.
A request's arithmetic never changes because a neighbour joins or leaves.

The initial capabilities are one or two members, physical width two, greedy
AR, FP8 KV, eager execution and one GPU execution owner. A single member keeps
the same padded MMA arithmetic. Sampling, speculation, prefix-cache scopes and
mixing legacy profiles are rejected before attachment. This is additive provider
integration of M1, not promotion of the experimental graph/speculation paths.

## Explicit one-proposal profile

`IFN_INFER_BATCH_PROFILE_MMA_MTP1_V1` (`grouped-mma-mtp1-v1`) selects
one learned proposal per lane with `nvfp4-mtp` weights. Select it in both session
and request records. The request selector supplies draft count one when no
Inkling tuning extension is provided; when that extension is present it must
explicitly specify one. Extension ordering does not affect validation. The
session remains FP8 KV, greedy, eager, physical B2, including lone occupancy.
The base ABI and all extension table layouts stay unchanged.

This profile supports one-shot batch execution and ID5 fixed-cohort independent
retirement. ID6 refill and ID7 sliced prefill reject it before execution. Graphs,
prefix-cache reuse, sampling, adaptive drafts and prompt lookup are unsupported.
No API silently substitutes AR or singleton arithmetic. Provider capability,
child info and terminal results identify the selected immutable profile.

## Ownership and execution

1. Prepare the session and create independent requests through the base API.
2. Initialize batch config and member records with `IFN_INFER_INIT`. Obtain
   defaults through the extension. Supply a callback/context for each non-discard
   request and pass a sized, strided member array to `create`.
3. `create` validates every member before attaching any. It copies binding records
   and retains all requests and the parent. Input arrays may then be released;
   callback contexts and request handles must remain valid until successful close.
4. Inspect the checked memory `plan`; call `prepare`, then `run` once.
5. Use existing per-request progress/cancel/result calls. Cancellation or a stop
   string in one stream does not cancel the others. Callbacks must return promptly;
   slow callbacks stall this synchronous executor. Backpressure policy is M3 work.
6. Inspect **each** terminal request result. A successful cohort run means the
   executor completed safely, not that every member succeeded. Member callbacks,
   cancellation, stop filters and terminal publication use the existing provider
   implementation.
7. Close the batch before closing attached requests or their session. The parent
   lease is held through physical retirement, even after terminal publication.

`prepare` failure and `run` failure still require `close`. A failed close retains
its handle, allocations and all attachments for retry. A poisoned session cannot
run another cohort; close it after cleanup and recreate it. Terminal member
results are immutable: later cleanup failure is returned by close/info rather
than overwriting those results. No retry silently reruns partially executed work.
Cancel/progress follow the base API's caller-coordinated lifetime rules. Concurrent
close and arbitrary use of an unretained pointer remain invalid.

`info.cleanup_pending` means a native child remains to be physically closed; it
is also true for an ordinary prepared child. A failed prepare/run can poison the
session. Additional close errors retain the cleanup-pending error flag.

## Memory and validation

The plan reports additional batch-owned bytes and combined model/session/batch
bytes, with shared weights counted once. Host charges include allocator metadata
and nested allocator headers. Vendor workspace remains explicitly unknown.
Additional host/device caps and the parent session device cap are checked before
attachment; native prepare separately checks actual free-memory headroom. There
is no scheduler reservation against unrelated processes and no allocation during
decode. Inputs must use valid record extents, zero flags/reserved fields and zero
unsupported tails. Future extensions require explicit negotiation.

## Checks

```sh
make infer-batch-check infer-batch-consumer-check
make formal-provider-cohort-check # existing pinned IFN_TLA_JAR / IFN_JAVA
```

The first command exercises the real provider with native CPU doubles, including
independent cancellation, stop filtering, cleanup failure/retry, terminal
immutability and installed C/C++ consumers. Those tests do not establish GPU
numerical correctness. `test/infer_batch_native.c` calls the actual provider table
and emits token receipts; `tools/run_batch_executor.py --provider` validates the
normal/reversed cohorts, solo members and independently cancelled streams against
the frozen B2 MMA corpus. The validator owns expected outputs, not the executor.

The provider attachment TLA+ model extends the existing native cohort retirement
model. It checks explicit profile admission and retention until physical close,
including negative variants for early detachment and bypassed profile validation.
Existing cancellation/seal Lean/TLA+ checks remain applicable because the provider
shares their C implementation. These bounded protocol checks do not prove CUDA
arithmetic, C memory safety, liveness or dynamic slot reuse.

See [the executed RTX qualification](validation/provider-batch-2026-12-05.md).

## Opt-in incremental lifecycle

The separately discovered [incremental lifecycle table](provider-incremental-lifecycle.md)
allows per-member terminal publication and safe detachment before peers finish.
The original table and synchronous ownership contract above remain unchanged.
There is no dynamic admission or refill within a child.

## Bounded prompt admission (optional ID7)

Discover `IFN_INFER_EXT_BATCH_PREFILL_API` version 1 and check table extent before
reading methods. Existing tables and base ABI layouts are unchanged. Select one
lifecycle for each child; ID7 cannot mix with synchronous run, ID5 or ID6.

Use the existing batch `create`, `plan`, `prepare`, `info` and `close`. ID7 `begin`
accepts the original one or two requests without executing their prompts. Both
may remain pending simultaneously. `enqueue` attaches a replacement to a vacant
slot without prompt execution. A nonzero returned ticket means accepted ownership,
including after an execution failure; do not close its request independently.

Call `prefill(child, ticket, &done, error)` to advance at most one existing native
invocation: no more than 2048 prompt tokens, with the original wide/scalar geometry
and a synchronized return. `done=1` means the prompt has handed off to decode or
observed cancellation. It does **not** mean the request is terminal. Progress and
terminal results retain their base API meanings. A completed prompt cannot be
advanced again. A pending prompt cannot publish a successful result or retire.

The caller chooses interleaving: alternate prompt slices and ID7 `step` calls.
`step` advances ready lanes only; it never runs pending prompt work. Cancellation
of a pending prompt is observed on its next `prefill` or shared `close`. No thread,
queue, scheduling or wall-clock fairness guarantee is hidden in the provider.
Tickets, immutable terminal results, physical-before-public retirement and failed
close retention match ID6. Read every request result, then retire its current ticket.

This extension does not enable HTTP sliced admission. The serving scheduler must
opt in separately. Singleton speculation, quantization, numerical profiles, CUDA
kernels and Keel are unchanged.
