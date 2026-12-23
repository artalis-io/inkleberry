/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Inkling family adapter for Mini and Small. */
#include "serve_tokenizer.h"
#include <ifn_chat.h>
#include <serving/ifn_tools_inkling.h>
#include <ifn_infer_inkling.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

typedef struct {
    ifn_tokenizer *tokenizer;
    ifn_tokenizer_scratch *scratch;
} ifn_serve_codec;

typedef struct {
    ifn_tokenizer *tokenizer;
    ifn_serve_codec loop, worker;
    ifn_infer_inkling_request_v1 tuning;
    ifn_infer_extension_v1 extension;
} ifn_serve_tokenizer;

static ifn_status ifn_serve_encode(void *context, const char *text, size_t bytes, uint32_t special,
                                   int32_t *out, size_t capacity, size_t *needed) {
    ifn_serve_codec *c = context;
    return ifn_tokenizer_encode(c->tokenizer, text, bytes, special, c->scratch, out, capacity,
                                needed);
}

static ifn_status ifn_serve_decode(void *context, int32_t id, const void **out, size_t *bytes) {
    return ifn_tokenizer_decode(((ifn_serve_codec *)context)->tokenizer, id, 0, out, bytes);
}

static void ifn_serve_tokenizer_close(void *context) {
    ifn_serve_tokenizer *c = context;
    if (!c)
        return;
    ifn_tokenizer_scratch_destroy(c->loop.scratch);
    ifn_tokenizer_scratch_destroy(c->worker.scratch);
    ifn_tokenizer_close(c->tokenizer);
    free(c);
}

static ifn_status ifn_serve_tokenizer_open(const char *directory, const char *hash,
                                           ifn_serve_tokenizer **out) {
    if (out)
        *out = NULL;
    if (!out || !directory || !hash || strlen(hash) != 64)
        return IFN_INVALID_ARGUMENT;
    unsigned char expected[32];
    for (unsigned i = 0; i < 32; i++) {
        unsigned value = 0;
        for (unsigned j = 0; j < 2; j++) {
            unsigned char ch = (unsigned char)hash[2 * i + j];
            unsigned digit = ch >= '0' && ch <= '9'   ? ch - '0'
                             : ch >= 'a' && ch <= 'f' ? ch - 'a' + 10
                                                      : 99;
            if (digit > 15)
                return IFN_INVALID_ARGUMENT;
            value = 16 * value + digit;
        }
        expected[i] = (unsigned char)value;
    }
    char path[4096];
    int n = snprintf(path, sizeof path, "%s/tokenizer.json", directory);
    if (n < 0 || (size_t)n >= sizeof path)
        return IFN_LIMIT;
    ifn_serve_tokenizer *c = calloc(1, sizeof *c);
    if (!c)
        return IFN_OUT_OF_MEMORY;
    ifn_status status = ifn_tokenizer_open_verified(path, NULL, expected, &c->tokenizer);
    if (!status)
        status = ifn_tokenizer_scratch_create(NULL, &c->loop.scratch);
    if (!status)
        status = ifn_tokenizer_scratch_create(NULL, &c->worker.scratch);
    if (status) {
        ifn_serve_tokenizer_close(c);
        return status;
    }
    c->loop.tokenizer = c->worker.tokenizer = c->tokenizer;
    *out = c;
    return IFN_OK;
}

static ifn_tool_codec ifn_serve_tokenizer_codec(ifn_serve_tokenizer *c, int worker) {
    return (ifn_tool_codec){worker ? &c->worker : &c->loop, ifn_serve_encode, ifn_serve_decode};
}

static ifn_status ifn_serve_tokenizer_count(void *context, const ifn_infer_input_v1 *in,
                                            const ifn_infer_request_config_v1 *config,
                                            uint64_t *out) {
    if (out)
        *out = 0;
    ifn_serve_tokenizer *c = context;
    if (!c || !in || !config || !out)
        return IFN_INVALID_ARGUMENT;
    if (in->kind == IFN_INPUT_TOKENS) {
        *out = in->token_count;
        return IFN_OK;
    }
    size_t needed = 0;
    ifn_status status;
    if (in->kind == IFN_INPUT_RAW_TEXT) {
        if (in->text.bytes > SIZE_MAX)
            return IFN_LIMIT;
        status = ifn_tokenizer_encode(c->tokenizer, in->text.data, (size_t)in->text.bytes, 0,
                                      c->loop.scratch, NULL, 0, &needed);
    } else if (in->kind == IFN_INPUT_CHAT) {
        if (in->messages.count > 64 || in->messages.stride < sizeof(ifn_infer_message_v1))
            return IFN_LIMIT;
        ifn_chat_message messages[64];
        for (size_t i = 0; i < in->messages.count; i++) {
            const ifn_infer_message_v1 *m =
                (const void *)((const char *)in->messages.data + i * in->messages.stride);
            if (m->role < IFN_ROLE_SYSTEM || m->role > IFN_ROLE_ASSISTANT ||
                m->content.bytes > SIZE_MAX || m->name.bytes > SIZE_MAX ||
                m->reasoning.bytes > SIZE_MAX)
                return IFN_INVALID_ARGUMENT;
            messages[i] = (ifn_chat_message){
                m->role - 1,
                0,
                m->content_present ? (m->content.data ? m->content.data : "") : NULL,
                (size_t)m->content.bytes,
                m->reasoning.data,
                (size_t)m->reasoning.bytes,
                m->name.data,
                (size_t)m->name.bytes};
        }
        ifn_chat_options options = IFN_CHAT_OPTIONS_INIT;
        options.keep_history_thinking = config->history_policy;
        if (config->extensions.count &&
            (!config->extensions.data ||
             config->extensions.stride < sizeof(ifn_infer_extension_v1) ||
             config->extensions.count > SIZE_MAX / config->extensions.stride))
            return IFN_INVALID_ARGUMENT;
        for (size_t i = 0; i < config->extensions.count; i++) {
            const ifn_infer_extension_v1 *ext =
                (const void *)((const char *)config->extensions.data +
                               i * config->extensions.stride);
            if (ext->id == IFN_INFER_EXT_INKLING_REQUEST) {
                if (ext->version != 1 || !ext->payload ||
                    ext->payload_bytes < sizeof(ifn_infer_inkling_request_v1))
                    return IFN_UNSUPPORTED;
                const ifn_infer_inkling_request_v1 *p = ext->payload;
                options.effort = p->thinking_effort;
                options.enable_thinking = p->enable_thinking;
            }
        }
        uint32_t prefix = 0;
        status = ifn_chat_encode(c->tokenizer, messages, (size_t)in->messages.count, &options,
                                 c->loop.scratch, NULL, 0, &needed, &prefix);
    } else
        return IFN_UNSUPPORTED;
    if (status == IFN_BUFFER_TOO_SMALL)
        status = IFN_OK;
    if (!status)
        *out = needed;
    return status;
}

static ifn_status ifn_serve_inkling_open(const ifn_serve_options *options, const char *hash,
                                         ifn_serve_io *out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    *out = (ifn_serve_io){0};
    if (!options || !options->profile)
        return IFN_INVALID_ARGUMENT;
    ifn_serve_tokenizer *c = NULL;
    ifn_status status = ifn_serve_tokenizer_open(options->model, hash, &c);
    if (status)
        return status;
    out->context = c;
    out->close = ifn_serve_tokenizer_close;
    out->count = ifn_serve_tokenizer_count;
    out->loop = ifn_serve_tokenizer_codec(c, 0);
    if (options->tools || options->vision) {
        out->tools = ifn_inkling_tools_api();
        out->worker = ifn_serve_tokenizer_codec(c, 1);
    }
    if (options->vision)
        out->images = options->compare_images ? ifn_inkling_compare_images_api()
                      : options->latest_image ? ifn_inkling_latest_image_api()
                                              : ifn_inkling_images_api();
    const ifn_serve_profile *profile = options->profile;
    if (profile->draft_tokens) {
        IFN_INFER_INIT(c->tuning);
        IFN_INFER_INIT(c->extension);
        c->tuning.draft_tokens = profile->draft_tokens;
        c->tuning.adaptive = profile->adaptive;
        c->tuning.prompt_lookup = c->tuning.adaptive;
        c->tuning.spec_threshold = .8f;
        c->extension.id = IFN_INFER_EXT_INKLING_REQUEST;
        c->extension.version = 1;
        c->extension.payload = &c->tuning;
        c->extension.payload_bytes = sizeof c->tuning;
        out->request_extensions = (ifn_infer_array){&c->extension, 1, sizeof c->extension, 0};
    }
    return IFN_OK;
}

const ifn_serve_adapter ifn_serve_inkling = {
    .format_id = "inkling-safetensors", .max_top_k = 200058u, .open = ifn_serve_inkling_open};
