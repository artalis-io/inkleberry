/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Private plain text qualification consumer. Never print raw model bytes. */
#ifdef IFN_NANO_DEVICE_CHAT
#include "infer/nemochonk/device_session.h"
#include "engine/device_cuda.h"
#include "engine/nemochonk/device_lane.h"
#include "cuda_abi.h"
#else
#include "infer/cpu/nemochonk/executor.h"
#endif
#include "infer/nemochonk/chat_request.h"
#include "infer/nemochonk/provider.h"
#include "nano_prefix.h"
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

typedef struct {
    uint64_t count, bytes, generated;
#ifdef IFN_TEST_TASK_BATCH
    char answer[32768];
#endif
} ifn_content_events;

static uint32_t IFN_INFER_CALL ifn_content(void *context, const ifn_infer_event_v1 *event) {
    ifn_content_events *e = context;
    if (event->kind != IFN_EVENT_CONTENT || event->tokens || event->token_count ||
        event->sequence != e->count || !event->generated_tokens_so_far ||
        event->generated_tokens_so_far < e->generated || !event->text.data || !event->text.bytes ||
        event->text.bytes > 4)
        return IFN_CALLBACK_CANCEL;
#ifdef IFN_TEST_TASK_BATCH
    if (event->text.bytes > sizeof e->answer - e->bytes)
        return IFN_CALLBACK_CANCEL;
    memcpy(e->answer + e->bytes, event->text.data, (size_t)event->text.bytes);
#else
    if (!ifn_visible(NULL, IFN_STREAM_CONTENT, event->text.data, (size_t)event->text.bytes))
        return IFN_CALLBACK_CANCEL;
#endif
    e->count++;
    e->bytes += event->text.bytes;
    e->generated = event->generated_tokens_so_far;
    return IFN_CALLBACK_CONTINUE;
}

static ifn_status ifn_typed_chat(const ifn_infer_api_v1 *api, ifn_infer_session *session,
                                 const ifn_chat_message *turns, size_t count, uint32_t effort,
                                 const ifn_infer_input_v1 *expected,
                                 ifn_infer_request_config_v1 cfg, ifn_infer_request **out) {
    ifn_infer_message_v1 messages[1024];
    if (count > 1024)
        return IFN_LIMIT;
    for (size_t i = 0; i < count; i++) {
        IFN_INFER_INIT(messages[i]);
        messages[i].role = turns[i].role + 1;
        messages[i].content_present = 1;
        messages[i].content = (ifn_infer_bytes){turns[i].content, turns[i].content_bytes};
    }
    ifn_infer_input_v1 chat = {0};
    IFN_INFER_INIT(chat);
    chat.kind = IFN_INPUT_CHAT;
    chat.messages = (ifn_infer_array){messages, count, sizeof *messages, 0};
    ifn_nano_chat_options_v1 options;
    IFN_INFER_INIT(options);
    options.effort = effort;
    ifn_infer_extension_v1 ext;
    IFN_INFER_INIT(ext);
    ext.id = IFN_NANO_EXT_CHAT;
    ext.version = 1;
    ext.payload = &options;
    ext.payload_bytes = sizeof options;
    cfg.output_kind = IFN_OUTPUT_TEXT;
    cfg.extensions = (ifn_infer_array){&ext, 1, sizeof ext, 0};
    cfg.max_event_bytes = 4;
    ifn_status status = api->request_create(session, &chat, &cfg, out, NULL);
    if (status)
        return status;
    ifn_infer_model *model = session->model;
    if (api->model_close(&model, NULL) != IFN_BUSY || model != session->model ||
        api->session_close(&session, NULL) != IFN_BUSY || !session)
        return IFN_FORMAT;
    memset(messages, 0, sizeof messages);
    memset(&options, 0, sizeof options);
    memset(&ext, 0, sizeof ext);
    if ((*out)->config.extensions.data || (*out)->config.extensions.count ||
        (*out)->config.stops.data || (*out)->config.stops.count)
        return IFN_FORMAT;
    if ((*out)->token_count != expected->token_count ||
        memcmp((*out)->tokens, expected->tokens, (*out)->token_count * sizeof *expected->tokens))
        return IFN_FORMAT;
    ifn_content_events events = {0};
    status = api->request_run(*out, ifn_content, &events, NULL);
    ifn_infer_result_v1 result;
    IFN_INFER_INIT(result);
    if (!status)
        status = api->request_result(*out, &result, NULL);
    if (status)
        return status;
    ifn_infer_progress_v1 progress;
    IFN_INFER_INIT(progress);
    const uint32_t finish = cfg.stops.count ? IFN_FINISH_STOP_STRING_V1 : IFN_FINISH_EOS_V1;
    if (api->request_progress(*out, &progress, NULL) ||
        progress.prompt_tokens_processed != expected->token_count ||
        progress.generated_tokens != result.generated_tokens || progress.cancel_requested ||
        result.status || result.cancel_requested || result.input_tokens != expected->token_count ||
        result.utf8_replacements || events.bytes != result.content_bytes ||
        result.reasoning_bytes || events.generated > result.generated_tokens ||
        result.generated_tokens > cfg.max_output_tokens)
        return IFN_FORMAT;
#ifdef IFN_TEST_TASK_BATCH
    /* Keep capped answers in the denominator. Never publish partial text as a hit. */
    if (!cfg.stops.count && ((result.finish_reason == IFN_FINISH_OUTPUT_LIMIT_V1 &&
                              result.generated_tokens == cfg.max_output_tokens) ||
                             (result.finish_reason == finish && !events.count)))
        return puts("incomplete\nevents 0") < 0 || fflush(stdout) ? IFN_IO : IFN_OK;
    if (events.bytes && !ifn_visible(NULL, IFN_STREAM_CONTENT, events.answer, (size_t)events.bytes))
        return IFN_IO;
#endif
    if (result.finish_reason != finish || (!cfg.stops.count && !events.count))
        return IFN_FORMAT;
    if (printf("\nevents %llu\n", (unsigned long long)result.generated_tokens) < 0 ||
        fflush(stdout))
        return IFN_IO;
    return IFN_OK;
}

static ifn_status ifn_raw_chat(ifn_infer_session *session, ifn_nano_vocab *v,
                               const ifn_infer_input_v1 *input,
                               const ifn_infer_request_config_v1 *cfg, bool incremental,
                               bool require_eos, uint32_t effort, uint32_t *tokens,
                               ifn_infer_request **out) {
    size_t limit = (size_t)cfg->max_output_tokens;
    ifn_status status = ifn_nano_request_create(session, input, cfg, out, NULL);
    ifn_infer_request *request = *out;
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
        (result.status || result.cancel_requested || result.input_tokens != input->token_count ||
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
    return status;
}

static ifn_status ifn_load_chat(const ifn_infer_api_v1 *api, const char *root,
                                ifn_infer_model **model) {
    ifn_infer_model_config_v1 cfg;
    IFN_INFER_INIT(cfg);
    ifn_status rc = api->defaults(IFN_DEFAULT_MODEL, &cfg, NULL);
    if (rc)
        return rc;
    if (!ifn_infer_equal(cfg.weight_profile, IFN_NANO_WEIGHT_PROFILE))
        return IFN_FORMAT;
    cfg.required_features = IFN_INFER_CAP_MEMORY_PLAN | IFN_INFER_CAP_TEXT_CHAT |
                            IFN_INFER_CAP_RAW_TEXT | IFN_INFER_CAP_RAW_TOKEN_IO |
                            IFN_INFER_CAP_PREFILL_PROGRESS;
    rc = api->model_create(&cfg, model, NULL);
    if (rc)
        return rc;
    ifn_infer_source_v1 source;
    IFN_INFER_INIT(source);
    source.directory = ifn_infer_text(root);
    source.format_id = ifn_infer_text(IFN_NANO_FORMAT);
    ifn_infer_memory_plan_v1 plan;
    IFN_INFER_INIT(plan);
    rc = api->model_plan(*model, &source, &plan, NULL);
    if (!rc)
        rc = api->model_load(*model, &source, NULL);
    if (rc)
        return rc;
    if (api->model_load(*model, &source, NULL) != IFN_INFER_INVALID_STATE)
        return IFN_FORMAT;
    ifn_infer_model_info_v1 info;
    IFN_INFER_INIT(info);
    rc = api->model_info(*model, &info, NULL);
    if (rc)
        return rc;
    const ifn_nano_checkpoint *checkpoint = ifn_nano_admitted(*model);
    uint64_t remaining = plan.mapped_file_bytes;
    for (size_t i = 0; i < 4; i++) {
        if (!checkpoint->maps[i].data || remaining < checkpoint->maps[i].size)
            return IFN_FORMAT;
        remaining -= checkpoint->maps[i].size;
    }
    if (remaining || info.state != IFN_HANDLE_READY ||
        info.enabled_features != cfg.required_features || info.max_stops != 8 ||
        info.max_stop_bytes != 64 ||
        !ifn_infer_equal(info.model_id, "mistralai/NemoChonk-Nano-95B-A7B-Preview") ||
        !ifn_infer_equal(info.tokenizer_id,
                         "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c") ||
        !ifn_infer_equal(info.template_id, "tekken-v15-plain") || info.fingerprint_verified ||
        info.artifact_fingerprint.bytes)
        return IFN_FORMAT;
    return IFN_OK;
}

static uint32_t IFN_INFER_CALL ifn_first_id(void *context, const ifn_infer_event_v1 *event) {
    if (event->kind != IFN_EVENT_TOKENS || event->sequence || !event->tokens ||
        event->token_count != 1 || event->generated_tokens_so_far != 1)
        return IFN_CALLBACK_CANCEL;
    *(int32_t *)context = event->tokens[0];
    return IFN_CALLBACK_CONTINUE;
}

/* Cancel before prefill, then decode one raw token through the same
 * provider table that handles the following typed conversation. */
static ifn_status ifn_raw_control(const ifn_infer_api_v1 *api, ifn_infer_session *s, bool cancel,
                                  size_t count, int32_t prediction) {
    int32_t ids[] = {1, 42, 17, 42, 2047};
    if (!count || count > sizeof ids / sizeof ids[0])
        return IFN_INVALID_ARGUMENT;
    int32_t generated = -1;
    ifn_infer_input_v1 input;
    IFN_INFER_INIT(input);
    input.kind = IFN_INPUT_TOKENS;
    input.tokens = ids;
    input.token_count = count;
    ifn_infer_request_config_v1 cfg;
    IFN_INFER_INIT(cfg);
    ifn_status rc = api->defaults(IFN_DEFAULT_REQUEST, &cfg, NULL);
    if (rc)
        return rc;
    cfg.max_output_tokens = 1;
    cfg.output_kind = IFN_OUTPUT_RAW_TOKENS;
    ifn_infer_request *request = NULL;
    rc = api->request_create(s, &input, &cfg, &request, NULL);
    if (rc)
        return rc;
    memset(ids, 0xff, sizeof ids);
    uint32_t disposition = 0;
    if (cancel &&
        (api->request_cancel(request, &disposition, NULL) || disposition != IFN_CANCEL_ACCEPTED))
        rc = IFN_FORMAT;
    ifn_infer_result_v1 result;
    IFN_INFER_INIT(result);
    const ifn_status expected = cancel ? IFN_CANCELLED : IFN_OK;
    const uint32_t reason = cancel ? IFN_FINISH_CANCELLED_V1 : IFN_FINISH_OUTPUT_LIMIT_V1;
    if (!rc && (api->request_run(request, ifn_first_id, &generated, NULL) != expected ||
                api->request_result(request, &result, NULL) || result.status != expected ||
                result.finish_reason != reason || result.generated_tokens != (cancel ? 0u : 1u) ||
                generated != (cancel ? -1 : prediction)))
        rc = IFN_FORMAT;
    ifn_status close = api->request_close(&request, NULL);
    return rc ? rc : close;
}

typedef struct {
    const unsigned char *expected;
    size_t remaining;
} ifn_literal_output;

static uint32_t IFN_INFER_CALL ifn_literal_event(void *context, const ifn_infer_event_v1 *event) {
    ifn_literal_output *out = context;
    if (event->kind != IFN_EVENT_CONTENT || event->generated_tokens_so_far != 1 ||
        !event->text.data || !event->text.bytes || event->text.bytes > out->remaining ||
        memcmp(out->expected, event->text.data, (size_t)event->text.bytes))
        return IFN_CALLBACK_CANCEL;
    out->expected += event->text.bytes;
    out->remaining -= event->text.bytes;
    return IFN_CALLBACK_CONTINUE;
}

/* Compare literal completion to feeding Mistral Common IDs to the same session. */
static ifn_status ifn_literal_control(const ifn_infer_api_v1 *api, ifn_infer_session *s) {
    const int32_t ids[] = {2599, 9056, 1398, 10188, 1460};
    ifn_infer_input_v1 input;
    IFN_INFER_INIT(input);
    input.kind = IFN_INPUT_TOKENS;
    input.tokens = ids;
    input.token_count = 5;
    ifn_infer_request_config_v1 cfg;
    IFN_INFER_INIT(cfg);
    ifn_status rc = api->defaults(IFN_DEFAULT_REQUEST, &cfg, NULL);
    if (rc)
        return rc;
    cfg.max_output_tokens = 1;
    cfg.output_kind = IFN_OUTPUT_RAW_TOKENS;
    ifn_infer_request *r = NULL;
    rc = api->request_create(s, &input, &cfg, &r, NULL);
    if (rc)
        return rc;
    int32_t id = -1;
    rc = api->request_run(r, ifn_first_id, &id, NULL);
    ifn_status close = api->request_close(&r, NULL);
    if (rc || close)
        return rc ? rc : close;
    const ifn_nano_model_owner *model = (const ifn_nano_model_owner *)s->model;
    const void *bytes;
    size_t size;
    if (id < 1000 || ifn_nano_decode(model->vocab, (uint32_t)id, &bytes, &size) || !size)
        return IFN_FORMAT;
    ifn_literal_output out = {bytes, size};
    char prompt[] = "The capital of France is";
    input.kind = IFN_INPUT_RAW_TEXT;
    input.tokens = NULL;
    input.token_count = 0;
    input.text = ifn_infer_text(prompt);
    cfg.output_kind = IFN_OUTPUT_TEXT;
    cfg.required_features = IFN_INFER_CAP_RAW_TEXT;
    cfg.max_event_bytes = 4;
    rc = api->request_create(s, &input, &cfg, &r, NULL);
    if (rc)
        return rc;
    memset(prompt, 0, sizeof prompt);
    ifn_infer_result_v1 result;
    IFN_INFER_INIT(result);
    if (r->token_count != 5 || memcmp(r->tokens, ids, sizeof ids) ||
        api->request_run(r, ifn_literal_event, &out, NULL) || out.remaining ||
        api->request_result(r, &result, NULL) || result.status || result.input_tokens != 5 ||
        result.generated_tokens != 1 || result.finish_reason != IFN_FINISH_OUTPUT_LIMIT_V1 ||
        result.content_bytes != size || result.reasoning_bytes || result.utf8_replacements)
        rc = IFN_FORMAT;
    close = api->request_close(&r, NULL);
    if (!rc && !close)
        fprintf(stderr, "literal prediction %d bytes %zu\n", (int)id, size);
    return rc ? rc : close;
}

static ifn_status ifn_prepare_chat(const ifn_infer_api_v1 *api, ifn_infer_session *s) {
    ifn_infer_session_info_v1 info;
    ifn_infer_memory_plan_v1 plan;
    IFN_INFER_INIT(info);
    IFN_INFER_INIT(plan);
    if (api->session_info(s, &info, NULL) || info.state != IFN_HANDLE_CREATED ||
        info.enabled_features || !info.context_tokens || info.max_active_runs != 1 ||
        api->session_plan(s, &plan, NULL))
        return IFN_FORMAT;
#ifdef IFN_NANO_DEVICE_CHAT
    if (!plan.owned_device_bytes || plan.owned_device_bytes != s->device_budget ||
        plan.peak_owned_device_bytes != plan.owned_device_bytes ||
        plan.unknown_fields != IFN_INFER_MEMORY_UNKNOWN_VENDOR)
        return IFN_FORMAT;
#else
    if (plan.owned_device_bytes || plan.unknown_fields != IFN_INFER_MEMORY_UNKNOWN_HOST)
        return IFN_FORMAT;
#endif
    ifn_status rc = api->session_prepare(s, NULL);
    if (rc)
        return rc;
    if (api->session_prepare(s, NULL) != IFN_INFER_INVALID_STATE ||
        api->session_info(s, &info, NULL) || info.state != IFN_HANDLE_READY ||
        info.enabled_features != IFN_NANO_MODEL_FEATURES ||
        !ifn_infer_equal(info.resolved_execution_profile, s->profile))
        return IFN_FORMAT;
    rc = ifn_raw_control(api, s, true, 1, IFN_PREFIX_FIRST);
    if (rc)
        return rc;
    rc = ifn_raw_control(api, s, false, 1, IFN_PREFIX_FIRST);
    if (!rc)
        rc = ifn_literal_control(api, s);
#ifdef IFN_NANO_DEVICE_CHAT
        /* Reproduce each private lane's decision after four-tap eviction. */
#ifdef IFN_GDP_CARRY_CONTROL
    const int32_t fifth = 1096;
#elif defined(IFN_TREE_RMS_CONTROL)
    const int32_t fifth = IFN_PREFIX_FIFTH;
#elif defined(IFN_NANO_VECTOR_TRIAL)
    /* Reproduce the joint vector trace before checking the typed answer.
     * This profile still disagrees with ordered and mixed references. */
    const int32_t fifth = 1682;
#else
    const int32_t fifth = 3980;
#endif
    if (!rc)
        rc = ifn_raw_control(api, s, false, 5, fifth);
    if (!rc)
        fprintf(stderr, "profile %s fifth %d device bytes %llu\n", s->profile, (int)fifth,
                (unsigned long long)plan.owned_device_bytes);
#endif
    return rc;
}

#ifndef IFN_NANO_DEVICE_CHAT
static int ifn_model_trial(const ifn_infer_api_v1 *api, const char *root) {
    ifn_infer_model *model = NULL;
    ifn_infer_session *first = NULL, *second = NULL;
    ifn_infer_session_info_v1 info;
    IFN_INFER_INIT(info);
    ifn_infer_session_config_v1 setup;
    IFN_INFER_INIT(setup);
    if (api->defaults(IFN_DEFAULT_SESSION, &setup, NULL))
        return 1;
    ifn_infer_session_config_v1 small = setup;
    small.max_owned_host_bytes = 2u << 20;
    /* Enough for the owner, too little for the recurrent banks. */
    int failed =
        ifn_load_chat(api, root, &model) || api->session_create(model, &small, &first, NULL) ||
        api->session_prepare(first, NULL) != IFN_OUT_OF_MEMORY ||
        api->session_info(first, &info, NULL) || info.state != IFN_HANDLE_FAILED ||
        info.enabled_features || api->session_prepare(first, NULL) != IFN_INFER_INVALID_STATE ||
        api->session_close(&first, NULL) || api->session_create(model, &setup, &first, NULL) ||
        ifn_prepare_chat(api, first) ||
        api->session_create(model, &setup, &second, NULL) != IFN_BUSY || second ||
        api->model_close(&model, NULL) != IFN_BUSY || api->session_close(&first, NULL) ||
        api->session_create(model, &setup, &second, NULL);
    failed |= api->session_close(&first, NULL) != IFN_OK;
    failed |= api->session_close(&second, NULL) != IFN_OK;
    failed |= api->model_close(&model, NULL) != IFN_OK;
    return failed;
}
#endif

static int ifn_api_trial(const ifn_infer_api_v1 *api) {
    const void *other = api;
    ifn_infer_backend_info_v1 info;
    IFN_INFER_INIT(info);
    if (ifn_nano_get_api(0, 0, &other) != IFN_INFER_ABI_MISMATCH || other ||
        ifn_nano_get_api(IFN_INFER_ABI_MAJOR, IFN_INFER_ABI_MINOR + 1, &other) !=
            IFN_INFER_ABI_MISMATCH ||
        other || api->struct_size != sizeof *api || api->abi_major != IFN_INFER_ABI_MAJOR ||
        api->abi_minor != IFN_INFER_ABI_MINOR || api->backend_info(&info, NULL) ||
        info.compiled_features != IFN_NANO_MODEL_FEATURES ||
        !ifn_infer_equal(info.backend_id, "artalis.inkleberry.nano.qualification"))
        return 1;
    other = api;
    return api->query_extension(UINT64_MAX, 1, &other, NULL) != IFN_UNSUPPORTED || other;
}

int main(int argc, char **argv) {
    const void *table = NULL;
    if (ifn_nano_get_api(IFN_INFER_ABI_MAJOR, IFN_INFER_ABI_MINOR, &table) || !table)
        return 1;
    const ifn_infer_api_v1 *api = table;
    if (argc == 2 && !strcmp(argv[1], "--api-check"))
        return ifn_api_trial(api);
    if (argc < 3)
        return 1;
    if (argc == 3 && !strcmp(argv[1], "--stream-check"))
        return ifn_stream_trial(argv[2]);
#ifndef IFN_NANO_DEVICE_CHAT
    if (argc == 3 && !strcmp(argv[1], "--model-check"))
        return ifn_model_trial(api, argv[2]);
#endif
    ifn_chat_message conversation[1024];
    size_t turns = 0;
    bool require_eos = argc >= 4 && !strcmp(argv[3], "--until-eos");
    bool incremental = argc >= 4 && !strcmp(argv[3], "--stream");
    bool prompts = argc >= 4 && !strcmp(argv[3], "--prompt-ids");
#ifdef IFN_TEST_TASK_BATCH
    enum { IFN_CASES = 504, IFN_SUITE_IDS = 32768 };
#else
    enum { IFN_CASES = 16, IFN_SUITE_IDS = 8192 };
#endif
    const char *questions[IFN_CASES] = {argv[2]};
    size_t lengths[IFN_CASES] = {0}, cases = 1;
    ifn_infer_bytes first_stop = {0};
    bool typed = argc >= 4 && !strcmp(argv[3], "--typed");
    require_eos = require_eos || incremental || typed || prompts;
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
        if (typed && argc > next && !strcmp(argv[next], "--first-stop")) {
            if (argc - next < 2 || !argv[next + 1][0] || strlen(argv[next + 1]) > 64)
                return 1;
            first_stop = ifn_infer_text(argv[next + 1]);
            next += 2;
        }
        if (argc > next && !strcmp(argv[next], "--system")) {
            if (argc - next < 2)
                return 1;
            conversation[turns++] = ifn_turn(IFN_CHAT_SYSTEM, argv[next + 1]);
            next += 2;
        }
        while (next < argc && strcmp(argv[next], "--next")) {
            if (argc - next < 3 || strcmp(argv[next], "--turn") || turns > 1021)
                return 1;
            conversation[turns++] = ifn_turn(IFN_CHAT_USER, argv[next + 1]);
            conversation[turns++] = ifn_turn(IFN_CHAT_ASSISTANT, argv[next + 2]);
            next += 3;
        }
        while (next < argc) {
            if ((!typed && !prompts) || argc - next < 2 || strcmp(argv[next], "--next") ||
                cases == sizeof questions / sizeof questions[0])
                return 1;
            questions[cases++] = argv[next + 1];
            next += 2;
        }
        conversation[turns++] = ifn_turn(IFN_CHAT_USER, argv[2]);
    } else if (argc != next)
        return 1;
    if ((incremental || typed || prompts) && effort == IFN_THINK_NONE)
        return 1;
    ifn_nano_vocab *v = NULL;
    ifn_tokenizer_scratch *s = NULL;
    ifn_infer_model *model = NULL;
    ifn_infer_session *session = NULL;
    ifn_infer_request *request = NULL;
    uint32_t tokens[IFN_SUITE_IDS];
    int32_t ids[IFN_SUITE_IDS];
    size_t n = 0;
    const size_t limit = require_eos ? 128 : 8;
    ifn_status status = ifn_nano_vocab_open(argv[1], NULL, &v);
    if (!status)
        status = ifn_tokenizer_scratch_create(NULL, &s);
    if (!status && effort != IFN_THINK_NONE) {
        /* Independent requests share a fixed prefix, never generated history.
         * Bound the entire suite by one prompt buffer and plan for its longest row. */
        size_t used = 0;
        for (size_t i = 0; !status && i < cases; ++i) {
            conversation[turns - 1] = ifn_turn(IFN_CHAT_USER, questions[i]);
            size_t remaining = IFN_SUITE_IDS - limit - used;
            if (remaining > 8192 - limit)
                remaining = 8192 - limit;
            status = ifn_nano_conversation(v, s, conversation, turns, effort, tokens + used,
                                           remaining, &lengths[i]);
            if (status)
                break;
            for (size_t j = 0; j < lengths[i]; ++j)
                ids[used + j] = (int32_t)tokens[used + j];
            used += lengths[i];
            if (lengths[i] > n)
                n = lengths[i];
        }
    } else if (!status)
        status = ifn_nano_prompt(v, s, argv[2], strlen(argv[2]), tokens, 8192 - limit, &n);
    ifn_tokenizer_scratch_destroy(s);
    if (prompts) {
        ifn_nano_vocab_close(v);
        size_t offset = 0;
        for (size_t i = 0; !status && i < cases; ++i) {
            for (size_t j = 0; j < lengths[i]; ++j)
                if (printf("%s%u", j ? " " : "", (unsigned)tokens[offset++]) < 0)
                    return 1;
            if (putchar('\n') == EOF)
                return 1;
        }
        return status || fflush(stdout);
    }
    ifn_infer_input_v1 input;
    IFN_INFER_INIT(input);
    for (size_t i = 0; !status && effort == IFN_THINK_NONE && i < n; i++)
        ids[i] = (int32_t)tokens[i];
    input.kind = IFN_INPUT_TOKENS;
    input.tokens = ids;
    input.token_count = n;
    ifn_infer_request_config_v1 cfg;
    IFN_INFER_INIT(cfg);
    if (!status)
        status = api->defaults(IFN_DEFAULT_REQUEST, &cfg, NULL);
    cfg.output_kind = IFN_OUTPUT_RAW_TOKENS;
    cfg.max_output_tokens = limit;
    ifn_infer_allocator allocator = {0};
    if (typed) {
        /* Discard the independent prompt control before model admission. */
        ifn_nano_vocab_close(v);
        v = NULL;
        if (!status)
            status = ifn_load_chat(api, argv[1], &model);
    } else if (!status)
        status = ifn_nano_model_open(argv[1], n + limit, allocator, UINT64_MAX, &model);
    ifn_infer_session_config_v1 setup;
    IFN_INFER_INIT(setup);
    if (!status)
        status = api->defaults(IFN_DEFAULT_SESSION, &setup, NULL);
    setup.context_tokens = n + limit;
    setup.max_owned_host_bytes = UINT64_MAX;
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
    if (!status && typed) {
        /* Only the requested history fits this budget. A full model-sized
         * allocation must fail even when the device has ample free memory. */
        ifn_nano_history_plan plan;
        size_t work = ifn_nano_work_bytes();
        status = ifn_nano_plan_history(n + limit, SIZE_MAX - work, &plan);
        ifn_nano_device_binding_v1 binding;
        IFN_INFER_INIT(binding);
        binding.backend = b;
        binding.stream = stream;
        binding.fill = ifn_cuda_memset_async;
        ifn_infer_extension_v1 ext;
        IFN_INFER_INIT(ext);
        ext.id = IFN_NANO_EXT_DEVICE;
        ext.version = 1;
        ext.payload_bytes = sizeof binding;
        ext.payload = &binding;
        if (!status &&
            (api->session_create(model, &setup, &session, NULL) != IFN_INVALID_ARGUMENT || session))
            status = IFN_FORMAT;
        setup.extensions = (ifn_infer_array){&ext, 1, sizeof ext, 0};
        if (!status) {
            setup.max_owned_device_bytes = plan.bytes + work - 1;
            if (api->session_create(model, &setup, &session, NULL) != IFN_LIMIT || session)
                status = IFN_FORMAT;
            setup.max_owned_device_bytes++;
#ifdef IFN_GDP_CARRY_CONTROL
            const char *other = "nano-device-ordered-v1";
#else
            const char *other = "nano-device-carry-weight-v1";
#endif
            ifn_infer_session_config_v1 mismatch = setup;
            mismatch.execution_profile = ifn_infer_text(other);
            if (!status &&
                (api->session_create(model, &mismatch, &session, NULL) != IFN_UNSUPPORTED ||
                 session))
                status = IFN_FORMAT;
        }
        if (!status)
            status = api->session_create(model, &setup, &session, NULL);
    } else if (!status)
        status = ifn_nano_device_session_open(model, UINT64_MAX, 512u << 20, &b, stream,
                                              ifn_cuda_memset_async, &session);
#else
    if (!status && typed)
        status = api->session_create(model, &setup, &session, NULL);
    else if (!status)
        status = ifn_nano_session_open(model, UINT64_MAX, &session);
#endif
    if (!status && typed &&
        (session->context_tokens != n + limit || ifn_nano_admitted(model)->config.context != 8192))
        status = IFN_FORMAT;
    if (!status && typed)
        status = ifn_prepare_chat(api, session);
    if (!status && typed) {
        size_t offset = 0;
        for (size_t i = 0; !status && i < cases; ++i) {
            conversation[turns - 1] = ifn_turn(IFN_CHAT_USER, questions[i]);
            input.tokens = ids + offset;
            input.token_count = lengths[i];
            cfg.stops = i == 0 && first_stop.bytes
                            ? (ifn_infer_array){&first_stop, 1, sizeof first_stop, 0}
                            : (ifn_infer_array){0};
            status =
                ifn_typed_chat(api, session, conversation, turns, effort, &input, cfg, &request);
            offset += lengths[i];
            if (!status && i + 1 < cases)
                status = api->request_close(&request, NULL);
        }
    } else if (!status)
        status = ifn_raw_chat(session, v, &input, &cfg, incremental, require_eos, effort, tokens,
                              &request);
    if (status)
        fprintf(stderr, "Nano chat status %u\n", (unsigned)status);
    int failed = api->request_close(&request, NULL) != IFN_OK;
    failed |= api->session_close(&session, NULL) != IFN_OK;
#ifdef IFN_NANO_DEVICE_CHAT
    if (session)
        return 1;
    if (stream && b.stream_destroy(b.context, stream))
        failed = 1;
    if (scope.device >= 0 && b.leave(b.context, &scope))
        failed = 1;
#endif
    failed |= api->model_close(&model, NULL) != IFN_OK;
    ifn_nano_vocab_close(v);
    return status || failed;
}
