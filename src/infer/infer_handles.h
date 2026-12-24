/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_INFER_HANDLES_H
#define IFN_INFER_HANDLES_H
#include "infer_executor.h"
#include "ifn_infer_batch.h"
#include <stdatomic.h>
#include <string.h>

#define IFN_INFER_CANCEL 1u
#define IFN_INFER_SEALED 2u

/* Provider owners embed these records first. The shared lifecycle knows
 * the complete allocation size, never the trailing provider fields. */
typedef struct {
    ifn_options upstream;
    atomic_uint_fast64_t live;
    uint64_t limit;
} ifn_infer_budget;

struct ifn_infer_model {
    ifn_options allocator;
    ifn_infer_budget budget;
    ifn_infer_log_fn log;
    void *log_context;
    atomic_flag busy;
    uint32_t state, children;
    uint64_t device_budget;
};

struct ifn_infer_session {
    ifn_infer_model *model;
    ifn_options allocator;
    ifn_infer_budget budget;
    atomic_flag busy;
    uint32_t state, children;
    uint32_t context_tokens;
    const char *profile;
    ifn_infer_batch *batch;
    uint64_t device_budget;
};

/* A provider prepares owned input under the session gate. Install a static
 * renderer only after its state is owned. Finish precedes cancellation seal,
 * describe follows it and must preserve errors. Release also handles rollback. */
typedef struct {
    int (*push)(ifn_infer_request *, int32_t);
    ifn_status (*finish)(ifn_infer_request *);
    void (*describe)(ifn_infer_request *);
    void (*release)(ifn_infer_request *);
} ifn_infer_renderer;

typedef struct {
    size_t max_input;
    uint32_t vocabulary;
} ifn_infer_input_limits;

typedef ifn_status (*ifn_infer_prepare_fn)(ifn_infer_request *, const ifn_infer_input_v1 *,
                                           const ifn_infer_request_config_v1 *,
                                           ifn_infer_input_limits);
ifn_status ifn_infer_request_build(ifn_infer_session *, const ifn_infer_input_v1 *,
                                   const ifn_infer_request_config_v1 *, ifn_infer_request **,
                                   ifn_infer_error_v1 *, ifn_infer_input_limits, size_t owner_bytes,
                                   ifn_infer_prepare_fn);
ifn_status ifn_infer_request_reserve_tokens(ifn_infer_request *, size_t *);
ifn_status ifn_infer_request_copy_tokens(ifn_infer_request *, const ifn_infer_input_v1 *, size_t,
                                         uint32_t);
int ifn_infer_request_text_event(ifn_infer_request *, uint32_t, const char *, size_t);

struct ifn_infer_request {
    ifn_infer_session *session;
    ifn_infer_batch *batch;
    uint32_t batch_profile;
    ifn_options allocator;
    atomic_uint control, phase;
    atomic_bool running;
    atomic_uint_fast64_t generated, processed;
    int32_t *tokens;
    size_t token_count;
    void *input_storage; /* Optional request-owned buffer using allocator. */
    ifn_infer_request_config_v1 config;
    const ifn_infer_renderer *renderer;
    void *render_state;
    ifn_infer_emit_fn emit;
    void *context;
    uint64_t sequence, started;
    ifn_status callback_status;
    uint32_t callback_action;
    ifn_infer_result_v1 result;
    ifn_infer_error_v1 terminal_error;
};

ifn_status ifn_infer_input(const void *, size_t);
ifn_status ifn_infer_output(void *, const void *, size_t);
ifn_status ifn_infer_error(ifn_infer_error_v1 *, ifn_status, uint32_t, const char *);
void ifn_infer_log_error(const ifn_infer_model *, const ifn_infer_error_v1 *);
ifn_status ifn_infer_model_native_error(ifn_infer_model *, ifn_infer_error_v1 *, ifn_status,
                                        uint32_t);
ifn_status ifn_infer_native_error(ifn_infer_error_v1 *, ifn_status, uint32_t);
bool ifn_infer_span(ifn_infer_bytes, size_t);
bool ifn_infer_equal(ifn_infer_bytes, const char *);
ifn_infer_bytes ifn_infer_text(const char *);
void ifn_infer_budget_init(ifn_infer_budget *, const ifn_options *, uint64_t, ifn_options *);
void ifn_infer_free(const ifn_options *, void *);
void *ifn_infer_alloc(const ifn_options *, size_t);
bool ifn_infer_lock(atomic_flag *);
void ifn_infer_unlock(atomic_flag *);
ifn_status ifn_infer_no_extensions(ifn_infer_array);
uint64_t ifn_infer_now(void);
ifn_status ifn_infer_defaults(uint32_t, void *, ifn_infer_error_v1 *);
ifn_status ifn_infer_request_cancel(ifn_infer_request *, uint32_t *, ifn_infer_error_v1 *);
ifn_status ifn_infer_request_progress(const ifn_infer_request *, ifn_infer_progress_v1 *,
                                      ifn_infer_error_v1 *);
ifn_status ifn_infer_request_result(const ifn_infer_request *, ifn_infer_result_v1 *,
                                    ifn_infer_error_v1 *);
ifn_status ifn_infer_request_close(ifn_infer_request **, ifn_infer_error_v1 *);
ifn_status ifn_infer_nested_charge(size_t, uint64_t *);
void ifn_infer_request_start(ifn_infer_request *, ifn_infer_emit_fn, void *);
ifn_status ifn_infer_request_publish(ifn_infer_request *, bool, ifn_status, ifn_infer_error_v1 *,
                                     ifn_infer_reset_fn);
#endif
