/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Private single-turn qualification consumer. Never print raw model bytes. */
#ifdef IFN_NANO_DEVICE_CHAT
#include "infer/nemochonk/device_session.h"
#include "engine/device_cuda.h"
#include "cuda_abi.h"
#else
#include "infer/cpu/nemochonk/executor.h"
#endif
#include "nemochonk/tekken.h"
#include <stdio.h>
#include <string.h>

typedef struct {
    ifn_nano_vocab *vocab;
    size_t count;
    bool eos;
} ifn_chat_events;

static uint32_t IFN_INFER_CALL ifn_reply(void *ctx, const ifn_infer_event_v1 *event) {
    ifn_chat_events *events = ctx;
    if (events->eos || event->sequence != events->count ||
        event->generated_tokens_so_far != events->count + 1 || event->kind != IFN_EVENT_TOKENS ||
        event->token_count != 1 || !event->tokens || event->tokens[0] < 0)
        return IFN_CALLBACK_CANCEL;
    uint32_t id = (uint32_t)event->tokens[0];
    events->count++;
    events->eos = id == 2;
    printf("token %u", (unsigned)id);
    if (id >= 1000) {
        const void *bytes;
        size_t length;
        if (ifn_nano_decode(events->vocab, id, &bytes, &length))
            return IFN_CALLBACK_CANCEL;
        printf(" bytes ");
        for (size_t j = 0; j < length; j++)
            printf("%02x", (unsigned)((const unsigned char *)bytes)[j]);
    }
    return puts("") < 0 || fflush(stdout) ? IFN_CALLBACK_CANCEL : IFN_CALLBACK_CONTINUE;
}

int main(int argc, char **argv) {
    bool require_eos = argc >= 4 && !strcmp(argv[3], "--until-eos");
    int next = require_eos ? 4 : 3;
    uint32_t effort = IFN_THINK_NONE;
    if (argc == next + 2 && !strcmp(argv[next], "--effort")) {
        const char *value = argv[next + 1];
        if (!strcmp(value, "low"))
            effort = IFN_THINK_LOW;
        else if (!strcmp(value, "high"))
            effort = IFN_THINK_HIGH;
        else if (!strcmp(value, "max"))
            effort = IFN_THINK_MAX;
        else
            return 1;
    } else if (argc != next)
        return 1;
    ifn_nano_vocab *v = NULL;
    ifn_tokenizer_scratch *s = NULL;
    ifn_infer_model *model = NULL;
    ifn_infer_session *session = NULL;
    ifn_infer_request *request = NULL;
    uint32_t tokens[8192];
    int32_t ids[8192];
    size_t n = 0;
    const size_t limit = require_eos ? 128 : 8;
    ifn_status status = ifn_nano_vocab_open(argv[1], NULL, &v);
    if (!status)
        status = ifn_tokenizer_scratch_create(NULL, &s);
    if (!status && effort != IFN_THINK_NONE) {
        ifn_chat_message message = {IFN_CHAT_USER, 0, argv[2], strlen(argv[2]), NULL, 0, NULL, 0};
        status = ifn_nano_conversation(v, s, &message, 1, effort, tokens, 8192 - limit, &n);
    } else if (!status)
        status = ifn_nano_prompt(v, s, argv[2], strlen(argv[2]), tokens, 8192 - limit, &n);
    ifn_tokenizer_scratch_destroy(s);
    ifn_infer_input_v1 input;
    IFN_INFER_INIT(input);
    for (size_t i = 0; !status && i < n; i++)
        ids[i] = (int32_t)tokens[i];
    input.kind = IFN_INPUT_TOKENS;
    input.tokens = ids;
    input.token_count = n;
    ifn_infer_request_config_v1 cfg;
    IFN_INFER_INIT(cfg);
    if (!status)
        status = ifn_infer_defaults(IFN_DEFAULT_REQUEST, &cfg, NULL);
    cfg.output_kind = IFN_OUTPUT_RAW_TOKENS;
    cfg.max_output_tokens = limit;
    ifn_infer_allocator allocator = {0};
    if (!status)
        status = ifn_nano_model_open(argv[1], n + limit, allocator, UINT64_MAX, &model);
#ifdef IFN_NANO_DEVICE_CHAT
    ifn_device_backend b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, NULL};
    void *stream = NULL;
    if (!status && (b.enter(b.context, 0, &scope) || b.stream_create(b.context, &stream)))
        status = IFN_GPU_ERROR;
    if (!status && (ifn_nano_device_session_open(model, UINT64_MAX, 1, &b, stream,
                                                 ifn_cuda_memset_async, &session) != IFN_LIMIT ||
                    session))
        status = IFN_FORMAT;
    if (!status)
        status = ifn_nano_device_session_open(model, UINT64_MAX, 512u << 20, &b, stream,
                                              ifn_cuda_memset_async, &session);
#else
    if (!status)
        status = ifn_nano_session_open(model, UINT64_MAX, &session);
#endif
    if (!status)
        status = ifn_nano_request_create(session, &input, &cfg, &request, NULL);
    ifn_chat_events events = {v, 0, false};
    if (!status)
        status = ifn_nano_request_run(request, ifn_reply, &events, NULL);
    ifn_infer_result_v1 result;
    IFN_INFER_INIT(result);
    if (!status)
        status = ifn_infer_request_result(request, &result, NULL);
    const uint32_t finish = events.eos ? IFN_FINISH_EOS_V1 : IFN_FINISH_OUTPUT_LIMIT_V1;
    if (!status &&
        (result.status || result.cancel_requested || result.input_tokens != n ||
         result.generated_tokens != events.count || result.finish_reason != finish ||
         !events.count || events.count > limit || (!events.eos && events.count != limit)))
        status = IFN_FORMAT;
    if (!status && require_eos && !events.eos)
        status = IFN_LIMIT;
    if (status)
        fprintf(stderr, "Nano chat status %u\n", (unsigned)status);
    int failed = ifn_infer_request_close(&request, NULL) != IFN_OK;
    failed |= ifn_nano_session_close(&session) != IFN_OK;
#ifdef IFN_NANO_DEVICE_CHAT
    if (session)
        return 1;
    if (stream && b.stream_destroy(b.context, stream))
        failed = 1;
    if (scope.device >= 0 && b.leave(b.context, &scope))
        failed = 1;
#endif
    failed |= ifn_nano_model_close(&model) != IFN_OK;
    ifn_nano_vocab_close(v);
    return status || failed;
}
