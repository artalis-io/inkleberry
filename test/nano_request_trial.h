/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_REQUEST_TRIAL_H
#define IFN_NANO_REQUEST_TRIAL_H
#include "infer/nemochonk/request.h"
#include "nano_prefix.h"
#include <stdio.h>

static uint32_t IFN_INFER_CALL ifn_collect(void *ctx, const ifn_infer_event_v1 *event) {
    if (event->kind != IFN_EVENT_TOKENS || event->token_count != 1 || event->sequence ||
        !event->tokens)
        return IFN_CALLBACK_CANCEL;
    *(int32_t *)ctx = event->tokens[0];
    return IFN_CALLBACK_STOP;
}

static int ifn_trial(ifn_infer_session *s, size_t count, bool cancel) {
    int32_t ids[] = {1, 42};
    ifn_infer_input_v1 in;
    IFN_INFER_INIT(in);
    in.kind = IFN_INPUT_TOKENS;
    in.tokens = ids;
    in.token_count = count;
    ifn_infer_request_config_v1 cfg;
    IFN_INFER_INIT(cfg);
    if (ifn_infer_defaults(IFN_DEFAULT_REQUEST, &cfg, NULL))
        return 1;
    cfg.output_kind = IFN_OUTPUT_RAW_TOKENS;
    cfg.max_output_tokens = 2;
    ifn_infer_request *r = NULL;
    ifn_status admission = ifn_nano_request_create(s, &in, &cfg, &r, NULL);
    if (admission) {
        fprintf(stderr, "request admission status %u\n", (unsigned)admission);
        return 1;
    }
    ids[0] = -1;
    uint32_t disposition = 0;
    int failed = ifn_nano_session_close(&s) != IFN_BUSY ||
                 (cancel && ifn_infer_request_cancel(r, &disposition, NULL));
    int32_t id = -1;
    ifn_status status = ifn_nano_request_run(r, ifn_collect, &id, NULL);
    ifn_infer_result_v1 result;
    IFN_INFER_INIT(result);
    const ifn_status expected_status = cancel ? IFN_CANCELLED : IFN_OK;
    const uint32_t expected_finish = cancel ? IFN_FINISH_CANCELLED_V1 : IFN_FINISH_CALLBACK_V1;
    failed |= status != expected_status || ifn_infer_request_result(r, &result, NULL) ||
              result.generated_tokens != (cancel ? 0u : 1u) ||
              result.finish_reason != expected_finish ||
              id != (cancel       ? -1
                     : count == 1 ? IFN_PREFIX_FIRST
                                  : IFN_PREFIX_SECOND) ||
              ifn_nano_request_run(r, ifn_collect, &id, NULL) != IFN_INFER_INVALID_STATE;
    if (failed)
        fprintf(stderr, "input %zu cancel %d status %u finish %u id %d\n", count, (int)cancel,
                (unsigned)status, (unsigned)result.finish_reason, (int)id);
    if (ifn_infer_request_close(&r, NULL) || r)
        failed = 1;
    return failed;
}

#endif
