/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "infer/cpu/nemochonk/executor.h"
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
    failed |= status != (cancel ? IFN_CANCELLED : IFN_OK) ||
              ifn_infer_request_result(r, &result, NULL) ||
              result.generated_tokens != (cancel ? 0u : 1u) ||
              result.finish_reason != (cancel ? IFN_FINISH_CANCELLED_V1 : IFN_FINISH_CALLBACK_V1) ||
              id != (cancel       ? -1
                     : count == 1 ? 1468
                                  : 1010) ||
              ifn_nano_request_run(r, ifn_collect, &id, NULL) != IFN_INFER_INVALID_STATE;
    if (failed)
        fprintf(stderr, "input %zu cancel %d status %u finish %u id %d\n", count, (int)cancel,
                (unsigned)status, (unsigned)result.finish_reason, (int)id);
    if (ifn_infer_request_close(&r, NULL) || r)
        failed = 1;
    return failed;
}

int main(int argc, char **argv) {
    ifn_infer_allocator a = {0};
    ifn_infer_model *m = NULL;
    ifn_infer_session *s = NULL, *other = NULL;
    if (ifn_nano_model_open(".", 0, a, UINT64_MAX, &m) != IFN_LIMIT || m ||
        ifn_nano_model_open(".", 4, a, 1, &m) != IFN_LIMIT || m ||
        ifn_nano_session_open(NULL, 1, &s) != IFN_INVALID_ARGUMENT || s ||
        ifn_nano_model_close(&m) || ifn_nano_session_close(&s))
        return 1;
    if (argc == 1)
        return 0;
    if (argc != 2 || ifn_nano_model_open(argv[1], 4, a, UINT64_MAX, &m))
        return 1;
    int failed = ifn_nano_session_open(m, 1, &s) != IFN_LIMIT || s ||
                 ifn_nano_session_open(m, UINT64_MAX, &s) ||
                 ifn_nano_session_open(m, UINT64_MAX, &other) ||
                 ifn_nano_model_close(&m) != IFN_BUSY || ifn_trial(s, 1, true);
#ifndef IFN_NANO_ADMISSION_ONLY
    failed =
        failed || ifn_trial(s, 1, false) || ifn_trial(other, 2, false) || ifn_trial(s, 1, false);
#endif
    if (ifn_nano_session_close(&other) || ifn_nano_session_close(&s) || ifn_nano_model_close(&m))
        failed = 1;
    if (!failed)
        puts("Nano executor checks passed");
    return failed;
}
