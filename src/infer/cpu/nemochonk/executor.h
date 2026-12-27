/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_EXECUTOR_H
#define IFN_NANO_EXECUTOR_H
#include "infer_lifecycle.h"

/* Internal token-only CPU qualification owner. These functions take only
 * handles created by this adapter. No installed backend is registered. */
ifn_status ifn_nano_model_open(const char *, size_t, ifn_infer_allocator, uint64_t,
                               ifn_infer_model **);
ifn_status ifn_nano_model_close(ifn_infer_model **);
ifn_status ifn_nano_session_open(ifn_infer_model *, uint64_t, ifn_infer_session **);
ifn_status ifn_nano_session_close(ifn_infer_session **);
ifn_status ifn_nano_request_create(ifn_infer_session *, const ifn_infer_input_v1 *,
                                   const ifn_infer_request_config_v1 *, ifn_infer_request **,
                                   ifn_infer_error_v1 *);
ifn_status ifn_nano_request_run(ifn_infer_request *, ifn_infer_emit_fn, void *,
                                ifn_infer_error_v1 *);
#endif
