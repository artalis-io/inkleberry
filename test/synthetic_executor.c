/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "synthetic_executor.h"

/* A recurrent checksum followed by a countdown. The whole state belongs
 * to this call, so interrupted runs have nothing to retire or reset. */
static ifn_status ifn_synthetic_generate(ifn_infer_request *r, ifn_infer_generation *run) {
    uint32_t state = 0;
    for (size_t i = 0; i < run->token_count; ++i) {
        if (ifn_infer_request_cancelled(r))
            return IFN_CANCELLED;
        state = (3u * state + (uint32_t)run->tokens[i]) % IFN_SYNTHETIC_VOCAB;
        ifn_infer_request_prefilled(r, i + 1);
    }
    for (size_t i = 0; i < run->max_output_tokens; ++i) {
        if (ifn_infer_request_cancelled(r))
            return IFN_CANCELLED;
        run->eos = state == 0;
        if (!ifn_infer_request_token_event(r, (int32_t)state) || run->eos)
            break;
        --state;
    }
    return IFN_OK;
}

ifn_status ifn_synthetic_create(ifn_infer_session *s, const ifn_infer_input_v1 *input,
                                const ifn_infer_request_config_v1 *config,
                                ifn_infer_request **out) {
    return ifn_infer_request_create_tokens(s, input, config, IFN_SYNTHETIC_VOCAB, out, NULL);
}

ifn_status ifn_synthetic_run(ifn_infer_request *r, ifn_infer_emit_fn emit, void *context) {
    const ifn_infer_executor executor = {.generate = ifn_synthetic_generate};
    return ifn_infer_request_execute(r, emit, context, NULL, &executor);
}
