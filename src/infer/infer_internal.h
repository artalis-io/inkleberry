/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_INFER_INTERNAL_H
#define IFN_INFER_INTERNAL_H
#include "infer_executor.h"
#include "ifn_infer_inkling.h"
#include "ifn_infer_batch.h"
#include "ifn_infer_vision.h"
#include "engine_vision_session.h"
#include "engine_batch.h"
#include "ifn_chat.h"
#include "engine_control.h"
#include "internal.h"
#include "sha256.h"
#include <stdatomic.h>
#include <string.h>
#define IFN_INFER_FEATURES                                                                         \
    (IFN_INFER_CAP_TEXT_CHAT | IFN_INFER_CAP_RAW_TEXT | IFN_INFER_CAP_RAW_TOKEN_IO |               \
     IFN_INFER_CAP_REASONING_OUTPUT | IFN_INFER_CAP_REASONING_HISTORY |                            \
     IFN_INFER_CAP_PREFIX_CACHE | IFN_INFER_CAP_SPECULATION | IFN_INFER_CAP_MEMORY_PLAN |          \
     IFN_INFER_CAP_ARTIFACT_VERIFY | IFN_INFER_CAP_PREFILL_PROGRESS | IFN_INFER_CAP_IMAGE_INPUT)
#define IFN_INFER_CANCEL 1u
#define IFN_INFER_SEALED 2u
#define IFN_INFER_MAX_INPUT (32u * 1024u * 1024u)
#define IFN_INFER_UNKNOWN_VENDOR UINT64_C(16)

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
    bool verify_artifacts;
    char artifact_fingerprint[65];
    atomic_flag busy;
    uint32_t state, children;
    ifn_weight_config weights_config;
    ifn_gpu_weights *weights;
    ifn_tokenizer *tokenizer;
    uint64_t device_budget;
    size_t vision_tokens, vision_images;
    struct ifn_vision_patch_owner *vision;
};

struct ifn_infer_session {
    ifn_infer_model *model;
    ifn_options allocator;
    ifn_infer_budget budget;
    atomic_flag busy;
    uint32_t state, children;
    ifn_session_config config;
    ifn_session *native;
    const char *profile;
    ifn_infer_batch *batch;
    uint64_t device_budget;
    unsigned char cache_scope[64];
    size_t cache_scope_bytes;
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
                                   ifn_infer_error_v1 *, ifn_infer_input_limits,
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
    ifn_decode_options decode;
    bool has_image;
    ifn_vision_request vision;
    float *vision_pixels;
    ifn_infer_request_config_v1 config;
    unsigned char scope[64];
    size_t scope_bytes;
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
ifn_status ifn_infer_backend_info(ifn_infer_backend_info_v1 *, ifn_infer_error_v1 *);
ifn_status ifn_infer_model_create(const ifn_infer_model_config_v1 *, ifn_infer_model **,
                                  ifn_infer_error_v1 *);
ifn_status ifn_infer_model_plan(ifn_infer_model *, const ifn_infer_source_v1 *,
                                ifn_infer_memory_plan_v1 *, ifn_infer_error_v1 *);
ifn_status ifn_infer_model_load(ifn_infer_model *, const ifn_infer_source_v1 *,
                                ifn_infer_error_v1 *);
ifn_status ifn_infer_model_info(ifn_infer_model *, ifn_infer_model_info_v1 *, ifn_infer_error_v1 *);
ifn_status ifn_infer_model_close(ifn_infer_model **, ifn_infer_error_v1 *);
ifn_status ifn_infer_session_create(ifn_infer_model *, const ifn_infer_session_config_v1 *,
                                    ifn_infer_session **, ifn_infer_error_v1 *);
ifn_status ifn_infer_session_plan(ifn_infer_session *, ifn_infer_memory_plan_v1 *,
                                  ifn_infer_error_v1 *);
ifn_status ifn_infer_session_prepare(ifn_infer_session *, ifn_infer_error_v1 *);
ifn_status ifn_infer_session_info(ifn_infer_session *, ifn_infer_session_info_v1 *,
                                  ifn_infer_error_v1 *);
ifn_status ifn_infer_session_clear(ifn_infer_session *, ifn_infer_error_v1 *);
ifn_status ifn_infer_session_close(ifn_infer_session **, ifn_infer_error_v1 *);
ifn_status ifn_infer_request_options(ifn_infer_request *, const ifn_infer_request_config_v1 *,
                                     ifn_chat_options *);
ifn_status ifn_infer_request_create(ifn_infer_session *, const ifn_infer_input_v1 *,
                                    const ifn_infer_request_config_v1 *, ifn_infer_request **,
                                    ifn_infer_error_v1 *);
ifn_status ifn_infer_request_create_bounded(ifn_infer_session *s, const ifn_infer_input_v1 *input,
                                            const ifn_infer_request_config_v1 *config,
                                            ifn_infer_request **out, ifn_infer_error_v1 *e,
                                            size_t max_input);
ifn_status ifn_infer_request_run(ifn_infer_request *, ifn_infer_emit_fn, void *,
                                 ifn_infer_error_v1 *);
ifn_status ifn_infer_request_cancel(ifn_infer_request *, uint32_t *, ifn_infer_error_v1 *);
ifn_status ifn_infer_request_progress(const ifn_infer_request *, ifn_infer_progress_v1 *,
                                      ifn_infer_error_v1 *);
ifn_status ifn_infer_request_result(const ifn_infer_request *, ifn_infer_result_v1 *,
                                    ifn_infer_error_v1 *);
ifn_status ifn_infer_request_close(ifn_infer_request **, ifn_infer_error_v1 *);
extern const ifn_infer_vision_api_v1 ifn_infer_vision_api;
ifn_status ifn_infer_vision_options(const ifn_infer_vision_model_v1 *, size_t *);
void ifn_infer_vision_identity(ifn_sha256 *);
ifn_status ifn_infer_vision_verify(const ifn_infer_source_v1 *, const ifn_options *);
ifn_status ifn_infer_vision_create(ifn_infer_request *, const ifn_infer_input_v1 *,
                                   const ifn_infer_request_config_v1 *);
extern const ifn_infer_batch_api_v1 ifn_infer_batch_api;
extern const ifn_infer_batch_lifecycle_api_v1 ifn_infer_batch_lifecycle_api;
extern const ifn_infer_batch_refill_api_v1 ifn_infer_batch_refill_api;
extern const ifn_infer_batch_prefill_api_v1 ifn_infer_batch_prefill_api;

#if !defined(IFN_AMALGAMATION_INTERNAL) || defined(IFN_ENABLE_CUDA)
static inline bool ifn_infer_batch_ticket_matches(bool attached, uint64_t live, uint64_t wanted) {
    return attached && wanted != 0 && live == wanted;
}
#endif

uint32_t ifn_infer_batch_profile_kind(const ifn_infer_session *);
bool ifn_infer_batch_compatible(const ifn_infer_session *);
ifn_status ifn_infer_nested_charge(size_t, uint64_t *);
void ifn_infer_request_start(ifn_infer_request *, ifn_infer_emit_fn, void *);
ifn_status ifn_infer_request_publish(ifn_infer_request *, bool, ifn_status, ifn_infer_error_v1 *,
                                     ifn_infer_reset_fn);
ifn_status ifn_infer_request_complete(ifn_infer_request *, ifn_decode_stats *, ifn_status,
                                      ifn_infer_error_v1 *);
#endif
