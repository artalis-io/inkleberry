/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "request.h"

ifn_status ifn_nano_generate(ifn_infer_request *request, ifn_infer_generation *run) {
    ifn_nano_session *owner = (ifn_nano_session *)request->session;
#ifdef IFN_DEVICE_GREEDY_CONTROL
    unsigned winner = 262144;
    unsigned *result = &winner;
#else
    float *result = owner->logits;
#endif
    for (size_t i = 0; i < run->token_count; i++) {
        bool last = i + 1 == run->token_count;
        ifn_status status = owner->step(request, (uint32_t)run->tokens[i], last ? result : NULL);
        if (status)
            return status;
        ifn_infer_request_prefilled(request, i + 1);
    }
    for (size_t i = 0; i < run->max_output_tokens; i++) {
        if (ifn_infer_request_cancelled(request))
            return IFN_CANCELLED;
#ifdef IFN_DEVICE_GREEDY_CONTROL
        if (winner >= 262144)
            return IFN_FORMAT;
        int32_t best = (int32_t)winner;
#else
        int32_t best = 0;
        for (int32_t id = 1; id < 262144; id++)
            if (owner->logits[id] > owner->logits[best])
                best = id;
#endif
        run->eos = best == 2;
        if (!ifn_infer_request_token_event(request, best) || run->eos ||
            i + 1 == run->max_output_tokens)
            break;
        ifn_status status = owner->step(request, (uint32_t)best, result);
        if (status)
            return status;
    }
    /* Publication owns cancellation and callback error cleanup. Let it
     * preserve the primary status if resetting the session also fails. */
    if (request->callback_status || ifn_infer_request_cancelled(request))
        return IFN_OK;
    return owner->executor.reset(request->session);
}

ifn_status ifn_nano_request_run(ifn_infer_request *request, ifn_infer_emit_fn emit, void *context,
                                ifn_infer_error_v1 *err) {
    if (!request || !request->session)
        return IFN_INVALID_ARGUMENT;
    const ifn_nano_session *owner = (const ifn_nano_session *)request->session;
    return ifn_infer_request_execute(request, emit, context, err, &owner->executor);
}

ifn_status ifn_nano_request_create(ifn_infer_session *session, const ifn_infer_input_v1 *input,
                                   const ifn_infer_request_config_v1 *cfg, ifn_infer_request **out,
                                   ifn_infer_error_v1 *err) {
    return ifn_infer_request_create_tokens(session, input, cfg, 262144, out, err);
}
