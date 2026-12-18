# P2 proposal · Small streaming and cancellation

**For review.** Keep Small experimental and single-request. P1 accepts
token IDs and produces a complete greedy result. P2 would adapt that
executor to the [installed inference table](../../include/ifn_infer.h).
There is no new HTTP handler, scheduling policy or kernel in this proposal.

## Interface

Ship a separate opt-in provider artifact. Discover one prepared session
and one active sequence. Expose the exact arithmetic profile, checkpoint
identity and ordered GPU UUIDs. Reject a second active run with `IFN_BUSY`.
Reject prefix reuse, speculative decoding, sampling other than greedy,
vision, tools and cohort extensions until each has its own qualification.
Mini stays the default provider.

| Existing ABI operation | Small behavior |
| --- | --- |
| model_create / model_load / model_close | Own verified mappings, tokenizer and template. Hold the model while a session references it. |
| session_create / session_plan | Bind an ordered GPU pair and resolve a checked resource plan. Fail before allocation if the requested prompt plus reserved output exceeds the qualified capacity. |
| session_prepare | Reserve all budgets in one transaction. Prepare the worker, warm every lazy device allocation and verify the actual peak before readiness. |
| request_create | Copy caller data and stop strings, assign a generation, initialize an independent cancel flag and snapshot the profile. |
| request_run | Borrow the session exclusively. Emit committed IDs through the existing callback, or route them through the current UTF-8, reasoning and stop filters. Never pass a device pointer to a callback. |
| request_cancel | Return ACCEPTED, ALREADY_REQUESTED or TOO_LATE via a request-local atomic transition. No blocking, CUDA calls or session-wide flag. |
| request_progress / request_result | Publish monotonic committed counts. Make final results available only after the terminal seal. |
| request_close / session_close | Reject active closure. Release detached output records independently of the worker. Drain device work before releasing session storage. |

Use the [P0 design](inkling2-small-provider.md) for a typed optional
resource configuration and plan query. Review extension ID and layouts
before changing headers. Include host mapped extent, owned and pinned
peaks, both devices' ceilings and dynamic scratch limits. Device names
and ordinal indices alone cannot identify a reserved pair.

## Output and lifecycle

1. Validate input and reserve the complete output allowance before
   dispatch. Pre-cancelled work terminates without a GPU call.
2. Keep the existing layer-major prompt. Poll before each layer, after
   both uploaders join, before decode and after a target token completes.
   Never interrupt a copy by freeing its buffers. A partially advanced
   prompt requires full lane invalidation. The P1 equal-position reset
   accepts only completed sequences. Initially rebuild the private lane
   on partial cancellation while retaining immutable weights when safe.
3. Publish one committed token at a time. Raw events include control IDs.
   Text events contain only complete UTF-8. Buffer possible stop suffixes.
   Emit independent content and reasoning events with increasing sequence
   numbers. The receiver must copy borrowed bytes before returning.
4. Allow CONTINUE, STOP and CANCEL. A synchronous callback holds the
   owner. Serving must use a bounded queue and cancel on overflow or
   disconnect. A blocked callback or driver call cannot be preempted by
   the cancellation flag.
5. Completion and cancellation race at the existing atomic seal. Accepted
   cancellation rules out later normal success. Preserve previously
   delivered output and account for committed tokens even if bytes were
   filtered. A failed drain overrides cancellation with failure. Hold
   the lease through retirement and terminal publication.
6. On uncertain device state, poison both stages. Reject further work,
   preserve the first error and prohibit automatic retry of any partially
   emitted response. Process replacement belongs to P3.

## Review and acceptance

Start with installed C and C++ raw-token consumers, then add text/chat
after tokenizer and template parity. Preserve P1 digest and performance
controls for discard and immediate callbacks. Compare EOS, split UTF-8,
stop text across callbacks, callback stop, slow consumers and cancellation
before dispatch, midway through each GPU stage, during decode, at the last
token and after completion. A delayed cancel against A must leave B intact.
Replay the isolated probe after every recoverable interruption. Check
progress from another thread and reject concurrent close or reentrant run.

Measure callback delay, cancel-to-last-emission and cancel-to-safe-reuse
separately. Reuse existing cancellation and retirement verification models
and exercise the same interleavings in C. Require explicit review of the
typed extension and cancellation latency envelope before implementation.
