/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "infer_internal.h"
#include "mini_geometry.h"
#include <math.h>

uint32_t ifn_infer_batch_profile_kind(const ifn_infer_session *s) {
    if (!s || !s->profile)
        return 0;
    return !strcmp(s->profile, IFN_INFER_BATCH_PROFILE_MMA_V1) ? IFN_BATCH_PROFILE_MMA_V1
           : !strcmp(s->profile, IFN_INFER_BATCH_PROFILE_MMA_MTP1_V1)
               ? IFN_BATCH_PROFILE_MMA_MTP1_V1
               : 0;
}

static ifn_status ifn_infer_request_local_array_valid(ifn_infer_array a, size_t element,
                                                      size_t maximum) {
    if (a.reserved || a.count > maximum || (a.count && (!a.data || a.stride < element)) ||
        (a.count && a.count > SIZE_MAX / a.stride))
        return IFN_INVALID_ARGUMENT;
    if (!a.count && (a.data || a.stride))
        return IFN_INVALID_ARGUMENT;
    return IFN_OK;
}

ifn_status ifn_infer_request_options(ifn_infer_request *r, const ifn_infer_request_config_v1 *c,
                                     ifn_chat_options *chat) {
    ifn_status rc = ifn_infer_input(c, sizeof *c);
    if (rc)
        return rc;
    uint64_t supported = IFN_INFER_FEATURES;
    if (!r->session->model->vision_tokens)
        supported &= ~IFN_INFER_CAP_IMAGE_INPUT;
    if (!r->session->model->weights_config.with_mtp)
        supported &= ~IFN_INFER_CAP_SPECULATION;
    if (!r->session->model->verify_artifacts)
        supported &= ~IFN_INFER_CAP_ARTIFACT_VERIFY;
    if (c->required_features & ~supported)
        return IFN_UNSUPPORTED;
    if (!c->max_output_tokens || !isfinite(c->temperature) || c->temperature < 0 ||
        !isfinite(c->top_p) || c->top_p <= 0 || c->top_p > 1 || c->top_k < 0 ||
        c->top_k > IFN_INKLING_VOCAB || c->output_kind < IFN_OUTPUT_TEXT ||
        c->output_kind > IFN_OUTPUT_DISCARD || c->max_event_bytes < 4 ||
        c->max_event_bytes > 65536 || c->reserved ||
        (c->output_flags & ~IFN_INFER_OUTPUT_REASONING) || c->history_policy > 1 ||
        !ifn_infer_span(c->cache_scope, sizeof r->scope))
        return IFN_INVALID_ARGUMENT;
    rc = ifn_infer_request_local_array_valid(c->extensions, sizeof(ifn_infer_extension_v1), 16);
    if (rc)
        return rc;
    if (c->extensions.count > 2)
        return IFN_UNSUPPORTED;
    r->decode = (ifn_decode_options)IFN_DECODE_OPTIONS_INIT;
    r->decode.temperature = c->temperature;
    r->decode.top_p = c->top_p;
    r->decode.top_k = c->top_k;
    r->decode.seed = c->seed;
    *chat = (ifn_chat_options)IFN_CHAT_OPTIONS_INIT;
    chat->keep_history_thinking = c->history_policy;
    unsigned seen = 0;
    for (size_t i = 0; i < c->extensions.count; i++) {
        const unsigned char *p =
            (const unsigned char *)c->extensions.data + i * c->extensions.stride;
        ifn_infer_extension_v1 ext;
        memcpy(&ext, p, sizeof ext);
        /* Read headers/tails as bytes, including padded array elements. */
        if (ext.hdr.struct_size > c->extensions.stride)
            return IFN_INVALID_ARGUMENT;
        rc = ifn_infer_input(p, sizeof ext);
        if (rc)
            return rc;
        if (ext.id == IFN_INFER_EXT_IMAGE_INPUT) {
            if (seen & 4)
                return IFN_INVALID_ARGUMENT;
            seen |= 4;
            continue; /* Companion typed validation/copy follows token encoding. */
        }
        if (ext.id == IFN_INFER_EXT_BATCH_REQUEST) {
            if ((seen & 2) || ext.version != 1 || !ext.payload ||
                ext.payload_bytes < sizeof(ifn_infer_batch_request_v1) ||
                ext.payload_bytes > IFN_INFER_RECORD_MAX_BYTES)
                return IFN_UNSUPPORTED;
            ifn_infer_batch_request_v1 b;
            memcpy(&b, ext.payload, sizeof b);
            if (b.hdr.struct_size > ext.payload_bytes)
                return IFN_INVALID_ARGUMENT;
            rc = ifn_infer_input(ext.payload, sizeof b);
            if (rc)
                return rc;
            uint32_t kind = ifn_infer_batch_profile_kind(r->session);
            if (!kind || !ifn_infer_equal(b.execution_profile, r->session->profile))
                return IFN_UNSUPPORTED;
            r->batch_profile = kind;
            seen |= 2;
            continue;
        }
        if ((seen & 1) || ext.id != IFN_INFER_EXT_INKLING_REQUEST || ext.version != 1 ||
            ext.payload_bytes < sizeof(ifn_infer_inkling_request_v1) ||
            ext.payload_bytes > IFN_INFER_RECORD_MAX_BYTES || !ext.payload)
            return IFN_UNSUPPORTED;
        ifn_infer_inkling_request_v1 v;
        memcpy(&v, ext.payload, sizeof v);
        if (v.hdr.struct_size > ext.payload_bytes)
            return IFN_INVALID_ARGUMENT;
        rc = ifn_infer_input(ext.payload, sizeof v);
        if (rc)
            return rc;
        if (v.draft_tokens > 7 || v.adaptive > 1 || v.prompt_lookup > 1 ||
            v.thinking_effort > IFN_THINK_MAX || v.enable_thinking > 1 ||
            !isfinite(v.spec_threshold) ||
            (v.adaptive && (v.spec_threshold <= 0 || v.spec_threshold > 1)))
            return IFN_INVALID_ARGUMENT;
        if ((v.draft_tokens && !r->session->model->weights_config.with_mtp) ||
            (v.adaptive && (v.draft_tokens != 7 || !r->session->config.use_graphs)) ||
            (v.prompt_lookup && !v.adaptive))
            return IFN_UNSUPPORTED;
        seen |= 1;
        r->decode.draft_tokens = v.draft_tokens;
        r->decode.adaptive = v.adaptive;
        r->decode.prompt_lookup = v.prompt_lookup;
        if (v.adaptive)
            r->decode.spec_threshold = v.spec_threshold;
        chat->effort = v.thinking_effort;
        chat->enable_thinking = v.enable_thinking;
    }
    uint32_t selected = ifn_infer_batch_profile_kind(r->session);
    if (selected != r->batch_profile)
        return IFN_UNSUPPORTED;
    bool mtp = selected == IFN_BATCH_PROFILE_MMA_MTP1_V1;
    if (mtp && !(seen & 1))
        r->decode.draft_tokens = 1; /* Explicit profile, not inferred from occupancy. */
    if (selected &&
        (c->temperature != 0 || c->cache_scope.bytes || r->decode.draft_tokens != (mtp ? 1u : 0u) ||
         r->decode.adaptive || r->decode.prompt_lookup ||
         (c->required_features & IFN_INFER_CAP_PREFIX_CACHE) ||
         (!mtp && (c->required_features & IFN_INFER_CAP_SPECULATION))))
        return IFN_UNSUPPORTED;
    if (c->max_output_tokens >= r->session->config.context_tokens)
        return IFN_INFER_CONTEXT_LIMIT;
    r->config = *c;
    /* Borrowed configuration pointers never survive creation. */
    r->config.extensions = (ifn_infer_array){0};
    r->config.stops = (ifn_infer_array){0};
    r->config.cache_scope = (ifn_infer_bytes){0};
    r->scope_bytes = (size_t)c->cache_scope.bytes;
    if (r->scope_bytes)
        memcpy(r->scope, c->cache_scope.data, r->scope_bytes);
    return IFN_OK;
}

static ifn_status ifn_infer_request_local_encode(ifn_infer_request *r, const ifn_infer_input_v1 *in,
                                                 const ifn_chat_options *chat,
                                                 uint32_t vocabulary) {
    ifn_status rc = ifn_infer_input(in, sizeof *in);
    if (rc)
        return rc;
    if (in->reserved || !ifn_infer_span(in->text, IFN_INFER_MAX_INPUT))
        return IFN_INVALID_ARGUMENT;
    if (in->kind != IFN_INPUT_CHAT &&
        (chat->effort || chat->enable_thinking || chat->keep_history_thinking))
        return IFN_UNSUPPORTED;
    size_t capacity;
    rc = ifn_infer_request_reserve_tokens(r, &capacity);
    if (rc)
        return rc;
    if (in->kind == IFN_INPUT_TOKENS)
        return ifn_infer_request_copy_tokens(r, in, capacity, vocabulary);
    if (in->tokens || in->token_count)
        return IFN_INVALID_ARGUMENT;
    ifn_tokenizer_scratch *scratch = NULL;
    rc = ifn_tokenizer_scratch_create(&r->allocator, &scratch);
    if (rc)
        return rc;
    if (in->kind == IFN_INPUT_RAW_TEXT) {
        if (ifn_infer_no_extensions(in->messages))
            rc = IFN_INVALID_ARGUMENT;
        else
            rc = ifn_tokenizer_encode(r->session->model->tokenizer, in->text.data,
                                      (size_t)in->text.bytes, 0, scratch, r->tokens, capacity,
                                      &r->token_count);
    } else if (in->kind == IFN_INPUT_CHAT) {
        rc = ifn_infer_request_local_array_valid(in->messages, sizeof(ifn_infer_message_v1), 1024);
        if (in->text.data || in->text.bytes || !in->messages.count)
            rc = IFN_INVALID_ARGUMENT;
        ifn_chat_message *messages = NULL;
        if (!rc) {
            messages =
                ifn_infer_alloc(&r->allocator, (size_t)in->messages.count * sizeof *messages);
            if (!messages)
                rc = IFN_OUT_OF_MEMORY;
        }
        uint64_t total = 0;
        for (size_t i = 0; !rc && i < in->messages.count; i++) {
            ifn_infer_message_v1 m;
            const unsigned char *p =
                (const unsigned char *)in->messages.data + i * in->messages.stride;
            memcpy(&m, p, sizeof m);
            if (m.hdr.struct_size > in->messages.stride) {
                rc = IFN_INVALID_ARGUMENT;
                break;
            }
            rc = ifn_infer_input(p, sizeof m);
            if (rc)
                break;
            if (m.content_present > 1 || m.role < IFN_ROLE_SYSTEM || m.role > IFN_ROLE_ASSISTANT ||
                !ifn_infer_span(m.content, IFN_INFER_MAX_INPUT) ||
                !ifn_infer_span(m.reasoning, IFN_INFER_MAX_INPUT) || !ifn_infer_span(m.name, 128) ||
                (!m.content_present && (m.content.data || m.content.bytes))) {
                rc = IFN_INVALID_ARGUMENT;
                break;
            }
            total += m.content.bytes + m.reasoning.bytes + m.name.bytes;
            if (total > IFN_INFER_MAX_INPUT) {
                rc = IFN_LIMIT;
                break;
            }
            messages[i] = (ifn_chat_message){
                m.role - 1,
                0,
                m.content_present ? (m.content.data ? m.content.data : "") : NULL,
                (size_t)m.content.bytes,
                m.reasoning.data,
                (size_t)m.reasoning.bytes,
                m.name.data,
                (size_t)m.name.bytes};
        }
        if (!rc)
            rc = ifn_chat_encode(r->session->model->tokenizer, messages, (size_t)in->messages.count,
                                 chat, scratch, r->tokens, capacity, &r->token_count,
                                 &r->decode.system_prefix_tokens);
        ifn_infer_free(&r->allocator, messages);
    } else
        rc = IFN_UNSUPPORTED;
    ifn_tokenizer_scratch_destroy(scratch);
    return rc == IFN_BUFFER_TOO_SMALL ? IFN_INFER_CONTEXT_LIMIT
           : !rc && !r->token_count   ? IFN_INVALID_ARGUMENT
                                      : rc;
}

static int ifn_inkling_render_event(void *context, uint32_t channel, const char *p, size_t n) {
    uint32_t kind = channel == IFN_STREAM_REASONING ? IFN_EVENT_REASONING : IFN_EVENT_CONTENT;
    return ifn_infer_request_text_event(context, kind, p, n);
}

static int ifn_inkling_render_push(ifn_infer_request *r, int32_t token) {
    ifn_status rc = ifn_stream_push_token(r->render_state, token);
    if (rc) {
        r->callback_status = rc;
        return 0;
    }
    ifn_stream_info info = IFN_STREAM_INFO_INIT;
    rc = ifn_stream_get_info(r->render_state, &info);
    if (rc) {
        r->callback_status = rc;
        return 0;
    }
    return info.finish_reason == IFN_STREAM_RUNNING;
}

static ifn_status ifn_inkling_render_finish(ifn_infer_request *r) {
    return ifn_stream_finish(r->render_state, IFN_STREAM_LENGTH);
}

static void ifn_inkling_render_describe(ifn_infer_request *r) {
    ifn_stream_info info = IFN_STREAM_INFO_INIT;
    if (ifn_stream_get_info(r->render_state, &info) == IFN_OK) {
        r->result.utf8_replacements = info.utf8_replacements;
        if (!r->result.status && info.finish_reason == IFN_STREAM_STOP)
            r->result.finish_reason = IFN_FINISH_STOP_STRING_V1;
        if (!r->result.status && info.finish_reason == IFN_STREAM_EOS)
            r->result.finish_reason = IFN_FINISH_EOS_V1;
    }
}

static void ifn_inkling_render_release(ifn_infer_request *r) {
    ifn_stream *stream = r->render_state;
    (void)ifn_stream_destroy(&stream);
}

static const ifn_infer_renderer ifn_inkling_renderer = {
    ifn_inkling_render_push, ifn_inkling_render_finish, ifn_inkling_render_describe,
    ifn_inkling_render_release};

static ifn_status ifn_inkling_prepare_input(ifn_infer_request *r, const ifn_infer_input_v1 *input,
                                            const ifn_infer_request_config_v1 *config,
                                            ifn_infer_input_limits limits) {
    ifn_chat_options chat = {0};
    ifn_status rc = ifn_infer_request_options(r, config, &chat);
    if (!rc)
        rc = ifn_infer_request_local_encode(r, input, &chat, limits.vocabulary);
    if (!rc && r->token_count > limits.max_input)
        rc = IFN_INFER_CONTEXT_LIMIT;
    if (!rc)
        rc = ifn_infer_vision_create(r, input, config);
    ifn_text_span stops[8];
    if (!rc)
        rc = ifn_infer_request_local_array_valid(config->stops, sizeof(ifn_infer_bytes), 8);
    if (!rc && config->output_kind != IFN_OUTPUT_TEXT && config->stops.count)
        rc = IFN_UNSUPPORTED;
    for (size_t i = 0; !rc && i < config->stops.count; i++) {
        ifn_infer_bytes span;
        memcpy(&span, (const unsigned char *)config->stops.data + i * config->stops.stride,
               sizeof span);
        if (!ifn_infer_span(span, 64) || !span.bytes) {
            rc = IFN_INVALID_ARGUMENT;
            break;
        }
        stops[i] = (ifn_text_span){span.data, (size_t)span.bytes};
    }
    if (!rc && config->output_kind == IFN_OUTPUT_TEXT) {
        ifn_stream_options options = IFN_STREAM_OPTIONS_INIT;
        options.parse_chat = input->kind == IFN_INPUT_CHAT;
        options.stops = stops;
        options.stop_count = (size_t)config->stops.count;
        ifn_stream *stream = NULL;
        rc = ifn_stream_create(r->session->model->tokenizer, &options, &r->allocator,
                               ifn_inkling_render_event, r, &stream);
        if (!rc) {
            r->render_state = stream;
            r->renderer = &ifn_inkling_renderer;
        }
    }
    return rc;
}

ifn_status ifn_infer_request_create(ifn_infer_session *s, const ifn_infer_input_v1 *input,
                                    const ifn_infer_request_config_v1 *config,
                                    ifn_infer_request **out, ifn_infer_error_v1 *e) {
    return ifn_infer_request_create_bounded(s, input, config, out, e, SIZE_MAX);
}

ifn_status ifn_infer_request_create_bounded(ifn_infer_session *s, const ifn_infer_input_v1 *input,
                                            const ifn_infer_request_config_v1 *config,
                                            ifn_infer_request **out, ifn_infer_error_v1 *e,
                                            size_t max_input) {
    return ifn_infer_request_build(s, input, config, out, e,
                                   (ifn_infer_input_limits){max_input, IFN_INKLING_VOCAB},
                                   ifn_inkling_prepare_input);
}
