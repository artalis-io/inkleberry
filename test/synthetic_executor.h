/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_SYNTHETIC_EXECUTOR_H
#define IFN_SYNTHETIC_EXECUTOR_H
#include "infer_executor.h"
#define IFN_SYNTHETIC_VOCAB 262147u

/* Borrowed under the session gate for one call. No prompt or callback storage. */
typedef struct {
    uint32_t *coefficients, *initial;
    uint32_t scratch;
    unsigned runs, resets;
} ifn_synthetic_state;

extern const ifn_infer_executor ifn_synthetic_executor;
ifn_synthetic_state *ifn_synthetic_prepared(ifn_infer_request *);
ifn_status ifn_synthetic_generate(ifn_infer_request *, ifn_infer_generation *);
#endif
