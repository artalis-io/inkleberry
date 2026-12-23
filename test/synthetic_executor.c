/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "synthetic_executor.h"

/* A cancelled sequence leaves its scratch for the shared reset path.
 * Never accept a second sequence with unfinished state. */
ifn_status ifn_synthetic_generate(ifn_infer_request *r, ifn_infer_generation *run) {
    ifn_synthetic_state *prepared = ifn_synthetic_prepared(r);
    if (prepared->scratch)
        return IFN_INFER_INVALID_STATE;
    ++prepared->runs;
    prepared->scratch = prepared->initial[0];
    for (size_t i = 0; i < run->token_count; ++i) {
        if (ifn_infer_request_cancelled(r))
            return IFN_CANCELLED;
        prepared->scratch = (prepared->coefficients[0] * prepared->scratch +
                             prepared->coefficients[1] * (uint32_t)run->tokens[i]) %
                            prepared->initial[1];
        ifn_infer_request_prefilled(r, i + 1);
    }
    for (size_t i = 0; i < run->max_output_tokens; ++i) {
        if (ifn_infer_request_cancelled(r))
            return IFN_CANCELLED;
        run->eos = prepared->scratch == 0;
        if (!ifn_infer_request_token_event(r, (int32_t)prepared->scratch) || run->eos)
            break;
        --prepared->scratch;
    }
    if (!ifn_infer_request_cancelled(r))
        prepared->scratch = 0;
    return IFN_OK;
}
