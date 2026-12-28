/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "chat_request.h"
#include "extension.h"
#include <math.h>

typedef struct {
    ifn_infer_request base;
    const ifn_nano_vocab *vocab;
    ifn_nano_reply reply;
    ifn_stream *stream;
    bool has_stops;
} ifn_nano_chat_request;

static int ifn_nano_content(void *ctx, uint32_t channel, const char *data, size_t size) {
    return channel == IFN_STREAM_CONTENT &&
           ifn_infer_request_text_event(ctx, IFN_EVENT_CONTENT, data, size);
}

static int ifn_nano_push(ifn_infer_request *r, int32_t token) {
    ifn_nano_chat_request *owner = (ifn_nano_chat_request *)r;
    bool visible = false;
    ifn_status rc = ifn_nano_reply_push(&owner->reply, (uint32_t)token, &visible);
    if (!rc && visible) {
        const void *bytes;
        size_t size;
        rc = ifn_nano_decode(owner->vocab, (uint32_t)token, &bytes, &size);
        if (!rc)
            rc = ifn_stream_push_bytes(owner->stream, bytes, size);
        if (!rc && owner->has_stops) {
            ifn_stream_info info = IFN_STREAM_INFO_INIT;
            rc = ifn_stream_get_info(owner->stream, &info);
            if (!rc && info.finish_reason == IFN_STREAM_STOP)
                return 0;
        }
    }
    if (rc)
        r->callback_status = rc;
    return !r->callback_status && !r->callback_action && !ifn_infer_request_cancelled(r);
}

static ifn_status ifn_nano_finish(ifn_infer_request *r) {
    return ifn_stream_finish(((ifn_nano_chat_request *)r)->stream, IFN_STREAM_LENGTH);
}

static void ifn_nano_describe(ifn_infer_request *r) {
    ifn_stream_info info = IFN_STREAM_INFO_INIT;
    if (!ifn_stream_get_info(((ifn_nano_chat_request *)r)->stream, &info)) {
        r->result.utf8_replacements = info.utf8_replacements;
        if (!r->result.status && info.finish_reason == IFN_STREAM_STOP)
            r->result.finish_reason = IFN_FINISH_STOP_STRING_V1;
    }
}

static void ifn_nano_release_chat(ifn_infer_request *r) {
    (void)ifn_stream_destroy(&((ifn_nano_chat_request *)r)->stream);
}

static const ifn_infer_renderer ifn_nano_renderer = {ifn_nano_push, ifn_nano_finish,
                                                     ifn_nano_describe, ifn_nano_release_chat};

static ifn_status ifn_nano_message(ifn_infer_array array, size_t index, ifn_chat_message *out) {
    const unsigned char *p = (const unsigned char *)array.data + index * array.stride;
    ifn_infer_message_v1 m;
    memcpy(&m, p, sizeof m);
    if (m.hdr.struct_size > array.stride)
        return IFN_INVALID_ARGUMENT;
    ifn_status rc = ifn_infer_input(p, sizeof m);
    if (rc)
        return rc;
    if (m.role < IFN_ROLE_SYSTEM || m.role > IFN_ROLE_ASSISTANT || m.content_present != 1 ||
        !m.content.bytes || !ifn_infer_span(m.content, SIZE_MAX))
        return IFN_INVALID_ARGUMENT;
    if (m.role == IFN_ROLE_DEVELOPER || m.name.data || m.name.bytes || m.reasoning.data ||
        m.reasoning.bytes)
        return IFN_UNSUPPORTED;
    *out = (ifn_chat_message){m.role - 1, 0, m.content.data, (size_t)m.content.bytes,
                              NULL,       0, NULL,           0};
    return IFN_OK;
}

static ifn_status ifn_nano_encode_input(ifn_infer_request *r, const ifn_infer_input_v1 *in,
                                        uint32_t effort, const ifn_nano_vocab *vocab) {
    ifn_chat_message *messages = NULL;
    ifn_infer_array a = in->messages;
    ifn_status rc = IFN_OK;
    if (in->kind == IFN_INPUT_CHAT) {
        if (!a.data || !a.count || a.count > 1024 || a.reserved ||
            a.stride < sizeof(ifn_infer_message_v1) || a.count > SIZE_MAX / a.stride)
            return IFN_INVALID_ARGUMENT;
        messages = ifn_infer_alloc(&r->allocator, (size_t)a.count * sizeof *messages);
        if (!messages)
            return IFN_OUT_OF_MEMORY;
        for (size_t i = 0; !rc && i < a.count; i++)
            rc = ifn_nano_message(a, i, messages + i);
    }
    if (!rc && !vocab)
        rc = IFN_INVALID_ARGUMENT;
    size_t capacity = 0;
    if (!rc)
        rc = ifn_infer_request_reserve_tokens(r, &capacity);
    ifn_tokenizer_scratch *scratch = NULL;
    if (!rc)
        rc = ifn_tokenizer_scratch_create(&r->allocator, &scratch);
    if (!rc) {
        /* Corresponding signed and unsigned 32-bit types share storage.
         * All admitted IDs are below 262144. */
        if (messages)
            rc = ifn_nano_conversation(vocab, scratch, messages, (size_t)a.count, effort,
                                       (uint32_t *)r->tokens, capacity, &r->token_count);
        else
            rc = ifn_nano_encode(vocab, scratch, in->text.data, (size_t)in->text.bytes,
                                 (uint32_t *)r->tokens, capacity, &r->token_count);
        if (rc == IFN_BUFFER_TOO_SMALL)
            rc = IFN_INFER_CONTEXT_LIMIT;
    }
    ifn_tokenizer_scratch_destroy(scratch);
    ifn_infer_free(&r->allocator, messages);
    return rc;
}

static ifn_status ifn_nano_effort(ifn_infer_array a, uint32_t *effort) {
    ifn_nano_chat_options_v1 options;
    ifn_status rc = ifn_nano_extension(a, IFN_NANO_EXT_CHAT, &options, sizeof options);
    if (rc)
        return rc;
    if (options.reserved || (options.effort != IFN_THINK_LOW && options.effort != IFN_THINK_HIGH &&
                             options.effort != IFN_THINK_MAX))
        return IFN_INVALID_ARGUMENT;
    *effort = options.effort;
    return IFN_OK;
}

/* V1 elements may have padding and need not be aligned. The shared stream
 * checks UTF-8 and copies the spans before request creation returns. */
static ifn_status ifn_nano_stops(ifn_infer_array a, ifn_text_span *spans) {
    if (!a.count)
        return ifn_infer_no_extensions(a);
    if (!a.data || a.reserved || a.count > IFN_NANO_MAX_STOPS ||
        a.stride < sizeof(ifn_infer_bytes) || a.count > SIZE_MAX / a.stride)
        return IFN_INVALID_ARGUMENT;
    for (size_t i = 0; i < a.count; ++i) {
        ifn_infer_bytes span;
        memcpy(&span, (const unsigned char *)a.data + i * a.stride, sizeof span);
        if (!span.bytes || !ifn_infer_span(span, IFN_NANO_MAX_STOP_BYTES))
            return IFN_INVALID_ARGUMENT;
        spans[i] = (ifn_text_span){span.data, (size_t)span.bytes};
    }
    return IFN_OK;
}

static ifn_status ifn_nano_prepare_chat(ifn_infer_request *r, const ifn_infer_input_v1 *in,
                                        const ifn_infer_request_config_v1 *cfg,
                                        ifn_infer_input_limits limits) {
    ifn_status rc = ifn_infer_input(in, sizeof *in);
    if (rc)
        return rc;
    const bool literal = in->kind == IFN_INPUT_RAW_TEXT;
    if (!literal && in->kind != IFN_INPUT_CHAT)
        return IFN_UNSUPPORTED;
    if (in->reserved || in->tokens || in->token_count ||
        (!literal && (in->text.data || in->text.bytes)))
        return IFN_INVALID_ARGUMENT;
    rc = ifn_infer_input(cfg, sizeof *cfg);
    if (rc)
        return rc;
    if (cfg->output_kind != IFN_OUTPUT_TEXT)
        return IFN_UNSUPPORTED;
    if (literal && (!in->text.bytes || !ifn_infer_span(in->text, 65536) ||
                    ifn_infer_no_extensions(in->messages)))
        return IFN_INVALID_ARGUMENT;
    uint32_t effort = 0;
    rc = literal ? ifn_infer_no_extensions(cfg->extensions)
                 : ifn_nano_effort(cfg->extensions, &effort);
    ifn_text_span stops[IFN_NANO_MAX_STOPS];
    if (!rc)
        rc = ifn_nano_stops(cfg->stops, stops);
    if (rc)
        return rc;
    if (cfg->reserved || !cfg->max_output_tokens || !isfinite(cfg->top_p) || cfg->top_p <= 0 ||
        cfg->top_p > 1 || cfg->max_event_bytes < 4 || cfg->max_event_bytes > 65536)
        return IFN_INVALID_ARGUMENT;
    uint64_t feature = literal ? IFN_INFER_CAP_RAW_TEXT : IFN_INFER_CAP_TEXT_CHAT;
    if (cfg->temperature != 0 || cfg->top_k || cfg->output_flags || cfg->history_policy ||
        cfg->cache_scope.data || cfg->cache_scope.bytes || cfg->max_output_tokens > 8192 ||
        (cfg->required_features & ~(feature | IFN_INFER_CAP_PREFILL_PROGRESS)))
        return IFN_UNSUPPORTED;
    r->config = *cfg;
    r->config.stops = (ifn_infer_array){0};
    r->config.extensions = (ifn_infer_array){0};
    const ifn_nano_model_owner *model = (const ifn_nano_model_owner *)r->session->model;
    const ifn_nano_vocab *vocab = model->vocab;
    rc = ifn_nano_encode_input(r, in, effort, vocab);
    if (rc)
        return rc;
    if (r->token_count > limits.max_input)
        return IFN_INFER_CONTEXT_LIMIT;
    ifn_nano_chat_request *owner = (ifn_nano_chat_request *)r;
    owner->vocab = vocab;
    ifn_stream_options options = IFN_STREAM_OPTIONS_INIT;
    options.parse_chat = 0;
    options.stop_count = (size_t)cfg->stops.count;
    owner->has_stops = options.stop_count != 0;
    options.stops = owner->has_stops ? stops : NULL;
    rc = ifn_stream_create(NULL, &options, &r->allocator, ifn_nano_content, r, &owner->stream);
    if (!rc)
        r->renderer = &ifn_nano_renderer;
    return rc;
}

ifn_status IFN_INFER_CALL ifn_nano_chat_create(ifn_infer_session *s, const ifn_infer_input_v1 *in,
                                               const ifn_infer_request_config_v1 *cfg,
                                               ifn_infer_request **out, ifn_infer_error_v1 *error) {
    return ifn_infer_request_build(s, in, cfg, out, error,
                                   (ifn_infer_input_limits){SIZE_MAX, 262144},
                                   sizeof(ifn_nano_chat_request), ifn_nano_prepare_chat);
}

ifn_status IFN_INFER_CALL ifn_nano_provider_request(ifn_infer_session *s,
                                                    const ifn_infer_input_v1 *in,
                                                    const ifn_infer_request_config_v1 *cfg,
                                                    ifn_infer_request **out,
                                                    ifn_infer_error_v1 *error) {
    ifn_status rc = ifn_infer_input(in, sizeof *in);
    if (rc) {
        if (out)
            *out = NULL;
        return ifn_infer_error(error, rc, IFN_STAGE_VALIDATE, "invalid Nano request input");
    }
    if (in->kind == IFN_INPUT_TOKENS)
        return ifn_nano_request_create(s, in, cfg, out, error);
    if (in->kind == IFN_INPUT_CHAT || in->kind == IFN_INPUT_RAW_TEXT)
        return ifn_nano_chat_create(s, in, cfg, out, error);
    if (out)
        *out = NULL;
    return ifn_infer_error(error, IFN_UNSUPPORTED, IFN_STAGE_VALIDATE,
                           "unsupported Nano input kind");
}
