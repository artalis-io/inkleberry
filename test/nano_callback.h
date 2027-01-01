/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_CALLBACK_H
#define IFN_NANO_CALLBACK_H
#include "infer/nemochonk/request.h"
#include "nano_prefix.h"
#include <stdio.h>

typedef struct {
    uint32_t action, calls;
} ifn_callback_trial;

static uint32_t IFN_INFER_CALL ifn_callback_once(void *ctx, const ifn_infer_event_v1 *event) {
    ifn_callback_trial *trial = ctx;
    trial->calls++;
    if (event->kind != IFN_EVENT_TOKENS || event->sequence || event->token_count != 1 ||
        !event->tokens || event->tokens[0] != IFN_PREFIX_FIRST)
        trial->calls++;
    return trial->action;
}

static int ifn_callback_check(ifn_infer_session *session, uint32_t action, ifn_status expected,
                              uint32_t finish) {
    int32_t token = 1;
    ifn_infer_input_v1 input;
    IFN_INFER_INIT(input);
    input.kind = IFN_INPUT_TOKENS;
    input.tokens = &token;
    input.token_count = 1;
    ifn_infer_request_config_v1 cfg;
    IFN_INFER_INIT(cfg);
    if (ifn_infer_defaults(IFN_DEFAULT_REQUEST, &cfg, NULL))
        return 1;
    cfg.max_output_tokens = 2;
    cfg.output_kind = IFN_OUTPUT_RAW_TOKENS;
    ifn_infer_request *request = NULL;
    if (ifn_nano_request_create(session, &input, &cfg, &request, NULL))
        return 1;
    ifn_callback_trial trial = {action, 0};
    ifn_status status = ifn_nano_request_run(request, ifn_callback_once, &trial, NULL);
    ifn_infer_result_v1 result;
    IFN_INFER_INIT(result);
    int failed = status != expected || trial.calls != 1 ||
                 ifn_infer_request_result(request, &result, NULL) || result.status != expected ||
                 result.finish_reason != finish || result.generated_tokens != 1 ||
                 !!result.cancel_requested != (action == IFN_CALLBACK_CANCEL);
    return ifn_infer_request_close(&request, NULL) || failed;
}
#endif
