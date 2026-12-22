/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_SYNTHETIC_EXECUTOR_H
#define IFN_SYNTHETIC_EXECUTOR_H
#include "infer_executor.h"
#define IFN_SYNTHETIC_VOCAB 262147u

ifn_status ifn_synthetic_create(ifn_infer_session *, const ifn_infer_input_v1 *,
                                const ifn_infer_request_config_v1 *, ifn_infer_request **);
ifn_status ifn_synthetic_run(ifn_infer_request *, ifn_infer_emit_fn, void *);
#endif
