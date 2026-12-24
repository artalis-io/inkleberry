/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_INFER_INTERNAL_H
#define IFN_INFER_INTERNAL_H
#include "infer_inkling_io.h"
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
#define IFN_INFER_UNKNOWN_VENDOR UINT64_C(16)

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
ifn_status ifn_infer_request_create(ifn_infer_session *, const ifn_infer_input_v1 *,
                                    const ifn_infer_request_config_v1 *, ifn_infer_request **,
                                    ifn_infer_error_v1 *);
ifn_status ifn_infer_request_run(ifn_infer_request *, ifn_infer_emit_fn, void *,
                                 ifn_infer_error_v1 *);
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
ifn_status ifn_infer_request_complete(ifn_infer_request *, ifn_decode_stats *, ifn_status,
                                      ifn_infer_error_v1 *);
#endif
