/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_INFER_BATCH_H
#define IFN_INFER_BATCH_H
#include "ifn_infer.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Optional backend-qualified tables/records. Core ABI 1.x is unchanged. */
#define IFN_INFER_EXT_BATCH_API UINT64_C(3)
#define IFN_INFER_EXT_BATCH_REQUEST UINT64_C(4)
#define IFN_INFER_EXT_BATCH_LIFECYCLE_API UINT64_C(5)
#define IFN_INFER_EXT_BATCH_REFILL_API UINT64_C(6)
#define IFN_INFER_EXT_BATCH_PREFILL_API UINT64_C(7)
#define IFN_INFER_BATCH_PROFILE_MMA_V1 "grouped-mma-v1"
#define IFN_INFER_BATCH_PROFILE_MMA_MTP1_V1 "grouped-mma-mtp1-v1"
typedef struct ifn_infer_batch ifn_infer_batch;

typedef struct {
    ifn_infer_in hdr;
    ifn_infer_bytes execution_profile;
} ifn_infer_batch_request_v1;

typedef struct {
    ifn_infer_in hdr;
    uint64_t max_additional_owned_host_bytes, max_additional_owned_device_bytes;
    uint64_t free_device_headroom;
} ifn_infer_batch_config_v1;

typedef struct {
    ifn_infer_in hdr;
    ifn_infer_request *request;
    ifn_infer_emit_fn emit;
    void *context;
    uint64_t reserved;
} ifn_infer_batch_member_v1;

typedef struct {
    ifn_infer_out hdr;
    uint32_t min_members, max_members, physical_width, max_active_runs;
    uint64_t context_tokens;
    ifn_infer_bytes execution_profile;
} ifn_infer_batch_capabilities_v1;

typedef struct {
    ifn_infer_out hdr;
    uint64_t additional_owned_host_bytes, additional_owned_device_bytes;
    uint64_t combined_owned_host_bytes, combined_owned_device_bytes;
    /* Existing IFN_INFER_MEMORY_UNKNOWN_* masks, including vendor workspace. */
    uint64_t unknown_fields;
} ifn_infer_batch_memory_plan_v1;

enum {
    IFN_BATCH_CREATED = 0,
    IFN_BATCH_READY = 1,
    IFN_BATCH_RUNNING = 2,
    IFN_BATCH_TERMINAL = 3,
    IFN_BATCH_FAILED = 4,
    IFN_BATCH_CLOSING = 5
};

typedef struct {
    ifn_infer_out hdr;
    uint32_t state, member_count, physical_width, cleanup_pending;
    ifn_infer_bytes execution_profile;
} ifn_infer_batch_info_v1;

/* One-shot child. create copies member records and retains requests/parent.
 * Callback contexts remain borrowed until successful close. Request cancel and
 * progress remain thread-safe under the existing caller lifetime rules. Attached
 * requests cannot run/close independently, including after terminal publication.
 * run returns cohort execution status; inspect EACH existing request_result.
 * Results are immutable after their release-published terminal phase. Cleanup
 * failure is reported by close/info, never by rewriting published member results.
 * A failed prepare/run still requires close. Failed close retains the handle and
 * all attachments; retry. No implicit legacy fallback or partially executed retry.
 * Mutable operations serialize on the parent lease; callbacks must not block.
 * No new terminal callback, scheduling policy, HTTP behavior or dynamic admission. */
typedef struct {
    uint32_t struct_size, version, reserved[2];
    ifn_status(IFN_INFER_CALL *capabilities)(ifn_infer_session *, ifn_infer_batch_capabilities_v1 *,
                                             ifn_infer_error_v1 *);
    ifn_status(IFN_INFER_CALL *defaults)(ifn_infer_batch_config_v1 *, ifn_infer_error_v1 *);
    ifn_status(IFN_INFER_CALL *create)(ifn_infer_session *, const ifn_infer_batch_config_v1 *,
                                       ifn_infer_array, ifn_infer_batch **, ifn_infer_error_v1 *);
    ifn_status(IFN_INFER_CALL *plan)(ifn_infer_batch *, ifn_infer_batch_memory_plan_v1 *,
                                     ifn_infer_error_v1 *);
    ifn_status(IFN_INFER_CALL *info)(ifn_infer_batch *, ifn_infer_batch_info_v1 *,
                                     ifn_infer_error_v1 *);
    ifn_status(IFN_INFER_CALL *prepare)(ifn_infer_batch *, ifn_infer_error_v1 *);
    ifn_status(IFN_INFER_CALL *run)(ifn_infer_batch *, ifn_infer_error_v1 *);
    ifn_status(IFN_INFER_CALL *close)(ifn_infer_batch **, ifn_infer_error_v1 *);
} ifn_infer_batch_api_v1;

/* Additive opt-in lifecycle for an existing create/prepare child. Discovery and
 * table-extent checks are required; the base ABI and batch v1 table are unchanged.
 * begin prefills once, step advances at most one synchronized decode tick. Each
 * existing request_result becomes readable as soon as its member finishes.
 * retire detaches a terminal member only after native retirement succeeds; that
 * request may then close while peers continue. It clears all callback/input
 * borrows for that member. Indices refer to the immutable original member array:
 * retired indices cannot be refilled/rebound. No dynamic admission or slot reuse
 * within a child, no additional scheduler, threads or terminal callbacks.
 * begin and v1 run are mutually exclusive. Cancel/progress keep existing rules;
 * all child mutations serialize. No callbacks occur between begin/step calls.
 * v1 close drains an incremental child and cancels unfinished attached members;
 * failed close retains its handle/attachments for retry. Already published results
 * never change on later peer/cleanup failure. Successful retire can release a
 * member's borrows while shared device allocations/parent lease remain owned.
 * As with all handles, member indices are scoped to this live child, never a
 * closed/recreated child. Borrowed callback contexts survive until retire or close. */
typedef struct {
    uint32_t struct_size, version, reserved[2];
    ifn_status(IFN_INFER_CALL *begin)(ifn_infer_batch *, ifn_infer_error_v1 *);
    ifn_status(IFN_INFER_CALL *step)(ifn_infer_batch *, ifn_infer_error_v1 *);
    ifn_status(IFN_INFER_CALL *retire)(ifn_infer_batch *, uint32_t member_index,
                                       ifn_infer_error_v1 *);
} ifn_infer_batch_lifecycle_api_v1;

/* Frozen primitive, never append fields. Scoped to one live child; reserved = 0. */
typedef struct {
    uint64_t generation;
    uint32_t slot, reserved;
} ifn_infer_batch_ticket_v1;

/* Optional refill mode; do not mix with the immutable-index lifecycle table.
 * Create/prepare/plan/info/close still use batch_api_v1. begin outputs tickets in
 * original member order; capacity must cover that count. admit selects one vacant
 * slot. Outputs clear on validation rejection (begin after capacity validation).
 * A nonzero admit ticket means the request was accepted and remains attached,
 * even if native admission fails: close/retry is then required, never rollback.
 * Published results remain immutable. retire requires the current generation and
 * native retirement before detaching; stale/retired tickets return INVALID_STATE.
 * All mutations serialize; cancel/progress use existing request lifetime rules.
 * An idle TERMINAL child can admit again; info.member_count counts attachments.
 * No callbacks between operations; contexts survive retire or shared close.
 * No scheduler, numerical-policy change, HTTP behavior or implicit fallback. */
typedef struct {
    uint32_t struct_size, version, reserved[2];
    ifn_status(IFN_INFER_CALL *begin)(ifn_infer_batch *, ifn_infer_batch_ticket_v1 *,
                                      uint32_t capacity, ifn_infer_error_v1 *);
    ifn_status(IFN_INFER_CALL *step)(ifn_infer_batch *, ifn_infer_error_v1 *);
    ifn_status(IFN_INFER_CALL *admit)(ifn_infer_batch *, uint32_t slot,
                                      const ifn_infer_batch_member_v1 *,
                                      ifn_infer_batch_ticket_v1 *, ifn_infer_error_v1 *);
    ifn_status(IFN_INFER_CALL *retire)(ifn_infer_batch *, ifn_infer_batch_ticket_v1,
                                       ifn_infer_error_v1 *);
} ifn_infer_batch_refill_api_v1;

/* Bounded-prefill mode, mutually exclusive with run/ID5/ID6. Use batch v1
 * create/prepare/plan/info/close. begin accepts original members without GPU work;
 * enqueue accepts a vacant slot without running its prompt. Nonzero tickets mean
 * retained acceptance, including subsequent failure. Each prefill advances at most
 * one existing native slice (<=2048 prompt tokens), with a synchronized boundary.
 * done is cleared on entry; 1 means successful handoff to decode OR cancellation,
 * not request completion. Inspect request_result/progress for that distinction.
 * A completed prefill cannot be advanced again. step decodes only ready lanes;
 * it does not implicitly prefill. The caller owns interleaving and fairness.
 * Retire requires terminal publication and physical native retirement. Pending
 * prompts remain attached; cancellation is observed on their next prefill call or
 * close. Generation, immutable results, borrows and failed-close rules match ID6.
 * No wall-clock bound is promised; the token bound preserves native geometry. */
typedef struct {
    uint32_t struct_size, version, reserved[2];
    ifn_status(IFN_INFER_CALL *begin)(ifn_infer_batch *, ifn_infer_batch_ticket_v1 *,
                                      uint32_t capacity, ifn_infer_error_v1 *);
    ifn_status(IFN_INFER_CALL *step)(ifn_infer_batch *, ifn_infer_error_v1 *);
    ifn_status(IFN_INFER_CALL *enqueue)(ifn_infer_batch *, uint32_t slot,
                                        const ifn_infer_batch_member_v1 *,
                                        ifn_infer_batch_ticket_v1 *, ifn_infer_error_v1 *);
    ifn_status(IFN_INFER_CALL *prefill)(ifn_infer_batch *, ifn_infer_batch_ticket_v1,
                                        uint32_t *done, ifn_infer_error_v1 *);
    ifn_status(IFN_INFER_CALL *retire)(ifn_infer_batch *, ifn_infer_batch_ticket_v1,
                                       ifn_infer_error_v1 *);
} ifn_infer_batch_prefill_api_v1;
#ifdef __cplusplus
}
#endif
#endif
