/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Private plain text qualification consumer. Never print raw model bytes. */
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
    uint32_t *reply;
    size_t capacity;
    ifn_nano_reply parser;
    ifn_stream *visible;
    ifn_status error;
} ifn_chat_events;

static ifn_status ifn_push_visible(ifn_chat_events *events, uint32_t id) {
    bool visible;
    ifn_status status = ifn_nano_reply_push(&events->parser, id, &visible);
    if (status)
        return status;
    if (visible) {
        const void *bytes;
        size_t size;
        status = ifn_nano_decode(events->vocab, id, &bytes, &size);
        if (!status)
            status = ifn_stream_push_bytes(events->visible, bytes, size);
    } else if (events->parser.done)
        status = ifn_stream_finish(events->visible, IFN_STREAM_LENGTH);
    ifn_stream_info info = IFN_STREAM_INFO_INIT;
    if (!status)
        status = ifn_stream_get_info(events->visible, &info);
    if (status)
        return status;
    if (info.finish_reason == IFN_STREAM_CALLBACK)
        return IFN_IO;
    const uint32_t expected = events->parser.done ? IFN_STREAM_LENGTH : IFN_STREAM_RUNNING;
    return info.finish_reason == expected ? IFN_OK : IFN_FORMAT;
}

static uint32_t IFN_INFER_CALL ifn_reply(void *ctx, const ifn_infer_event_v1 *event) {
    ifn_chat_events *events = ctx;
    if (events->eos || event->sequence != events->count ||
        event->generated_tokens_so_far != events->count + 1 || event->kind != IFN_EVENT_TOKENS ||
        event->token_count != 1 || !event->tokens || event->tokens[0] < 0)
        return IFN_CALLBACK_CANCEL;
    uint32_t id = (uint32_t)event->tokens[0];
    if (events->count >= events->capacity)
        return IFN_CALLBACK_CANCEL;
    events->count++;
    events->eos = id == 2;
    if (events->visible) {
        events->error = ifn_push_visible(events, id);
        return events->error ? IFN_CALLBACK_CANCEL : IFN_CALLBACK_CONTINUE;
    }
    if (events->reply) {
        events->reply[events->count - 1] = id;
        return IFN_CALLBACK_CONTINUE;
    }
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

static int ifn_visible(void *ctx, uint32_t channel, const char *bytes, size_t size) {
    (void)ctx;
    if (channel != IFN_STREAM_CONTENT)
        return 0;
    for (size_t i = 0; i < size; i++)
        if (printf("%02x", (unsigned)(unsigned char)bytes[i]) < 0)
            return 0;
    return fflush(stdout) == 0;
}

static ifn_status ifn_open_visible(ifn_stream **out) {
    ifn_stream_options options = IFN_STREAM_OPTIONS_INIT;
    options.parse_chat = 0;
    options.replace_invalid_utf8 = 0;
    return ifn_stream_create(NULL, &options, NULL, ifn_visible, NULL, out);
}

/* Vocabulary-only qualification. U+20AC spans three byte tokens.
 * No bytes may reach the sink before the third visible fragment. */
static int ifn_check_euro(void *ctx, uint32_t channel, const char *bytes, size_t n) {
    unsigned *calls = ctx;
    ++*calls;
    return *calls == 1 && channel == IFN_STREAM_CONTENT && n == 3 &&
           !memcmp(bytes, "\xe2\x82\xac", 3);
}

static int ifn_stream_trial(const char *root) {
    ifn_chat_events e = {0};
    unsigned calls = 0;
    int failed = ifn_nano_vocab_open(root, NULL, &e.vocab) || ifn_open_visible(&e.visible) ||
                 ifn_stream_reset(e.visible, ifn_check_euro, &calls);
    const uint32_t prefix[] = {34, 1065, 35, 1226, 1130};
    for (size_t i = 0; !failed && i < sizeof prefix / sizeof prefix[0]; ++i)
        failed = ifn_push_visible(&e, prefix[i]) || calls;
    if (!failed)
        failed = ifn_push_visible(&e, 1172) || calls != 1 || e.parser.done ||
                 ifn_push_visible(&e, 2) || !e.parser.done || calls != 1;
    ifn_nano_reply fresh = {0};
    e.parser = fresh;
    if (!failed)
        failed = ifn_stream_reset(e.visible, ifn_check_euro, &calls) ||
                 ifn_push_visible(&e, 1226) || ifn_push_visible(&e, 2) != IFN_FORMAT || calls != 1;
    e.parser = fresh;
    if (!failed)
        failed = ifn_stream_reset(e.visible, ifn_check_euro, &calls) ||
                 ifn_push_visible(&e, 1065) != IFN_IO || calls != 2;
    failed |= ifn_stream_destroy(&e.visible) != IFN_OK;
    ifn_nano_vocab_close(e.vocab);
    return failed;
}

static ifn_status ifn_render_answer(const ifn_chat_events *events) {
    size_t first;
    ifn_status status = ifn_nano_answer(events->reply, events->count, &first);
    if (status)
        return status;
    ifn_stream *stream = NULL;
    status = ifn_open_visible(&stream);
    if (!status)
        printf("events %zu answer bytes ", events->count);
    for (size_t i = first; !status && i + 1 < events->count; i++) {
        const void *bytes;
        size_t size;
        status = ifn_nano_decode(events->vocab, events->reply[i], &bytes, &size);
        if (!status)
            status = ifn_stream_push_bytes(stream, bytes, size);
    }
    if (!status)
        status = ifn_stream_finish(stream, IFN_STREAM_LENGTH);
    ifn_stream_info info = IFN_STREAM_INFO_INIT;
    if (!status)
        status = ifn_stream_get_info(stream, &info);
    if (!status && (info.finish_reason != IFN_STREAM_LENGTH || puts("") < 0 || fflush(stdout)))
        status = IFN_FORMAT;
    ifn_status close = ifn_stream_destroy(&stream);
    return status ? status : close;
}

/* Keep the current user text at argv[2] for the original short fixture.
 * After --effort accept a system prompt then zero or more completed turns.
 * These are normalized input spans, never preformatted marker strings. */
static ifn_chat_message ifn_turn(uint32_t role, const char *content) {
    ifn_chat_message message = {role, 0, content, strlen(content), NULL, 0, NULL, 0};
    return message;
}

int main(int argc, char **argv) {
    if (argc < 3)
        return 1;
    if (argc == 3 && !strcmp(argv[1], "--stream-check"))
        return ifn_stream_trial(argv[2]);
    ifn_chat_message conversation[1024];
    size_t turns = 0;
    bool require_eos = argc >= 4 && !strcmp(argv[3], "--until-eos");
    bool incremental = argc >= 4 && !strcmp(argv[3], "--stream");
    require_eos = require_eos || incremental;
    int next = require_eos ? 4 : 3;
    uint32_t effort = IFN_THINK_NONE;
    if (argc >= next + 2 && !strcmp(argv[next], "--effort")) {
        const char *value = argv[next + 1];
        if (!strcmp(value, "low"))
            effort = IFN_THINK_LOW;
        else if (!strcmp(value, "high"))
            effort = IFN_THINK_HIGH;
        else if (!strcmp(value, "max"))
            effort = IFN_THINK_MAX;
        else
            return 1;
        next += 2;
        if (argc > next && !strcmp(argv[next], "--system")) {
            if (argc - next < 2)
                return 1;
            conversation[turns++] = ifn_turn(IFN_CHAT_SYSTEM, argv[next + 1]);
            next += 2;
        }
        while (next < argc) {
            if (argc - next < 3 || strcmp(argv[next], "--turn") || turns > 1021)
                return 1;
            conversation[turns++] = ifn_turn(IFN_CHAT_USER, argv[next + 1]);
            conversation[turns++] = ifn_turn(IFN_CHAT_ASSISTANT, argv[next + 2]);
            next += 3;
        }
        conversation[turns++] = ifn_turn(IFN_CHAT_USER, argv[2]);
    } else if (argc != next)
        return 1;
    if (incremental && effort == IFN_THINK_NONE)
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
        status = ifn_nano_conversation(v, s, conversation, turns, effort, tokens, 8192 - limit, &n);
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
    ifn_chat_events events = {0};
    events.vocab = v;
    events.capacity = limit;
    if (!status && incremental)
        status = ifn_open_visible(&events.visible);
    else if (require_eos && effort != IFN_THINK_NONE)
        events.reply = tokens;
    if (!status)
        status = ifn_nano_request_run(request, ifn_reply, &events, NULL);
    if (events.error && (status == IFN_CANCELLED || !status))
        status = events.error;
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
    if (!status && events.reply)
        status = ifn_render_answer(&events);
    if (!status && incremental) {
        if (!events.parser.done || events.parser.count != events.count)
            status = IFN_FORMAT;
        else if (printf("\nevents %zu\n", events.count) < 0 || fflush(stdout))
            status = IFN_IO;
    }
    ifn_status close = ifn_stream_destroy(&events.visible);
    if (!status)
        status = close;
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
