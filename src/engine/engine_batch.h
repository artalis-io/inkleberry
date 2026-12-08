/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_ENGINE_BATCH_H
#define IFN_ENGINE_BATCH_H
#include "engine_control.h"

/* Private executor contract, not an installed ABI or scheduling interface.
 * Fixed physical B2, greedy AR or explicit one-proposal MTP. Profile selection is mandatory;
 * a lone MMA request keeps physical B2. Legacy requests use the released runner.
 * No graphs, prefix reuse, admission policy, HTTP or implicit fallback. MTP
 * owns its draft history, uses the qualified temporal-row attention path and
 * rejects sliced prefill; AR retains its existing launch/arithmetic contract. */
enum { IFN_BATCH_PROFILE_MMA_V1 = 1, IFN_BATCH_PROFILE_MMA_MTP1_V1 = 2, IFN_BATCH_WIDTH = 2 };
typedef struct ifn_batch_executor ifn_batch_executor;

typedef struct {
    uint32_t profile;
    size_t additional_device_limit, free_headroom;
} ifn_batch_config;

typedef struct {
    size_t host_bytes, history_bytes, activation_bytes, head_bytes;
    size_t additional_device_bytes, combined_device_bytes;
    size_t parent_device_bytes;
} ifn_batch_plan;

typedef struct {
    uint32_t profile, slot;
    const int32_t *tokens;
    size_t token_count, max_new;
    ifn_token_callback emit;
    void *context;
    const ifn_run_control *control;
} ifn_batch_input;

typedef struct {
    uint32_t profile;
    ifn_status status;
    ifn_generate_stats generation;
} ifn_batch_result;

/* create borrows and exclusively leases an already prepared parent until close.
 * Parent destruction/generation returns BUSY. Inputs and callback records remain
 * immutable and borrowed until successful close, including after a run error.
 * No callbacks occur after run returns. Accepted-run results are then readable;
 * validation/BUSY rejection leaves result storage untouched. All methods require
 * exclusive caller access; cancellation is through each borrowed request control.
 * Mutable callback reentry returns BUSY. No child/parent may be freed concurrently.
 * Failed prepare/run retains the handle and lease for explicit close/retry. */
/* Allocation-free description, without retaining a parent lease. */
ifn_status ifn_batch_executor_describe(ifn_session *, ifn_batch_plan *);
ifn_status ifn_batch_executor_describe_profile(ifn_session *, uint32_t, ifn_batch_plan *);
ifn_status ifn_batch_executor_create(ifn_session *, const ifn_batch_config *,
                                     ifn_batch_executor **);
ifn_status ifn_batch_executor_plan(const ifn_batch_executor *, ifn_batch_plan *);
ifn_status ifn_batch_executor_prepare(ifn_batch_executor *);
ifn_status ifn_batch_executor_run(ifn_batch_executor *, const ifn_batch_input *, size_t,
                                  ifn_batch_result *);

/* Incremental lifecycle, internal and opt-in. Unlike run, begin/step return at
 * synchronized host boundaries. begin admits only an empty executor, prefills
 * sequentially and emits first tokens. step advances at most one decode tick.
 * admit refills one vacant lane at a boundary; its sequential prefill pauses peers.
 * Poll result for each ticket: BUSY until terminal, then immutable until retire.
 * retire forgets all input/control/callback borrows for that member. Shared device
 * storage and parent lease stay owned until close; no per-token allocation.
 * A new empty-cohort begin reuses storage with monotonically increasing tickets.
 * Stale tickets never address a new occupant; generation exhaustion fails closed.
 * Device/restore errors poison the owner and forbid further retirement/reuse;
 * retry close, never inference. Methods serialize, callbacks may not reenter.
 * Neither entry point changes the legacy one-shot runner or public provider ABI. */
typedef struct {
    uint64_t generation;
    uint32_t slot;
} ifn_batch_ticket;

ifn_status ifn_batch_executor_begin(ifn_batch_executor *, const ifn_batch_input *, size_t,
                                    ifn_batch_ticket *);
/* Deferred begin accepts original members without executing any prompt. */
ifn_status ifn_batch_executor_begin_deferred(ifn_batch_executor *, const ifn_batch_input *, size_t,
                                             ifn_batch_ticket *);
/* Requires a preceding begin. Rejections leave ticket and live occupants untouched.
 * Accepted admission retains borrows and returns a fresh ticket even on subsequent
 * device failure; then close is required. No allocation or global-cancel reset. */
ifn_status ifn_batch_executor_admit(ifn_batch_executor *, const ifn_batch_input *,
                                    ifn_batch_ticket *);
/* Private bounded-prefill experiment. enqueue retains a vacant lane without
 * running its prompt. prefill_step runs one existing <=2048-token invocation.
 * Caller chooses interleaving with decode step; no queue/scheduling policy here.
 * A pending prefill is BUSY to result/retire. Neither method changes ID6. */
ifn_status ifn_batch_executor_enqueue(ifn_batch_executor *, const ifn_batch_input *,
                                      ifn_batch_ticket *);
ifn_status ifn_batch_executor_prefill_step(ifn_batch_executor *, ifn_batch_ticket);
/* done is true only after a successful synchronized handoff or cancellation. */
ifn_status ifn_batch_executor_prefill_advance(ifn_batch_executor *, ifn_batch_ticket, bool *done);
ifn_status ifn_batch_executor_step(ifn_batch_executor *);
ifn_status ifn_batch_executor_result(ifn_batch_executor *, ifn_batch_ticket, ifn_batch_result *);
ifn_status ifn_batch_executor_retire(ifn_batch_executor *, ifn_batch_ticket);
/* NULL handle is idempotent. Failed physical retirement retains resources and
 * the parent lease; retry close. Never retry inference on a poisoned executor. */
ifn_status ifn_batch_executor_close(ifn_batch_executor **);
#endif
