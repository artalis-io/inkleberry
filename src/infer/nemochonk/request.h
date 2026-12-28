/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_EXECUTOR_H
#define IFN_NANO_EXECUTOR_H
#include "infer_lifecycle.h"
#include "model/nemochonk/checkpoint.h"
#include "model/nemochonk/tekken.h"

/* Immutable after admission. Only a chat model owns a decoded vocabulary.
 * The model budget covers it once for all attached sessions. */
typedef struct {
    ifn_infer_model base;
    ifn_nano_checkpoint checkpoint;
    ifn_nano_vocab *vocab;
} ifn_nano_model_owner;

/* First member of each private session. The embedded executor is fixed
 * at attachment. The synchronous token step borrows the active request. */
typedef struct {
    ifn_infer_session base;
    ifn_infer_executor executor;
    ifn_infer_session_cleanup cleanup;
    ifn_status (*step)(ifn_infer_request *, uint32_t, float *);
    float logits[262144];
} ifn_nano_session;

const ifn_nano_checkpoint *ifn_nano_admitted(const ifn_infer_model *);
/* Caller holds the model gate. No fallback to a different profile. */
ifn_status ifn_nano_session_options(const ifn_infer_model *, const ifn_infer_session_config_v1 *,
                                    const char *profile);
ifn_status ifn_nano_generate(ifn_infer_request *, ifn_infer_generation *);

/* Internal qualification owners. These functions take only
 * handles created by this adapter. No installed backend is registered. */
ifn_status ifn_nano_model_open(const char *, size_t, ifn_infer_allocator, uint64_t,
                               ifn_infer_model **);
ifn_status ifn_nano_chat_model_open(const char *, size_t, ifn_infer_allocator, uint64_t,
                                    ifn_infer_model **);
ifn_status ifn_nano_model_close(ifn_infer_model **);
ifn_status ifn_nano_session_close(ifn_infer_session **);
ifn_status ifn_nano_request_create(ifn_infer_session *, const ifn_infer_input_v1 *,
                                   const ifn_infer_request_config_v1 *, ifn_infer_request **,
                                   ifn_infer_error_v1 *);
ifn_status ifn_nano_request_run(ifn_infer_request *, ifn_infer_emit_fn, void *,
                                ifn_infer_error_v1 *);
#endif
