/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "infer/nemochonk/chat_request.h"
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    size_t calls, fail, live;
} ifn_chat_heap;

static void *ifn_chat_allocate(void *context, size_t size) {
    ifn_chat_heap *h = context;
    if (++h->calls == h->fail)
        return NULL;
    void *p = malloc(size);
    if (p)
        h->live++;
    return p;
}

static void ifn_chat_free(void *context, void *p) {
    ifn_chat_heap *h = context;
    if (p)
        h->live--;
    free(p);
}

typedef struct {
    const int32_t *pieces;
    size_t count;
    unsigned calls;
    uint32_t action;
    char data[32];
    size_t size;
} ifn_chat_probe;

static uint32_t IFN_INFER_CALL ifn_chat_event(void *context, const ifn_infer_event_v1 *event) {
    ifn_chat_probe *p = context;
    if (event->kind != IFN_EVENT_CONTENT || event->tokens || event->token_count ||
        event->sequence != p->calls || !event->text.data || !event->text.bytes ||
        event->text.bytes > 4 || event->text.bytes > sizeof p->data - p->size ||
        !event->generated_tokens_so_far || event->generated_tokens_so_far > p->count)
        return UINT32_MAX;
    p->calls++;
    memcpy(p->data + p->size, event->text.data, (size_t)event->text.bytes);
    p->size += (size_t)event->text.bytes;
    return p->action;
}

static ifn_status ifn_chat_script(ifn_infer_request *r, ifn_infer_generation *run) {
    ifn_chat_probe *p = r->context;
    if (run->token_count != 16 || run->tokens[14] != 25415 || p->count > run->max_output_tokens)
        return IFN_FORMAT;
    ifn_infer_request_prefilled(r, run->token_count);
    for (size_t i = 0; i < p->count; i++) {
        run->eos = p->pieces[i] == 2;
        if (!ifn_infer_request_token_event(r, p->pieces[i]) || run->eos)
            break;
    }
    return IFN_OK;
}

static int ifn_chat_test(ifn_nano_session *s, ifn_infer_input_v1 *chat,
                         ifn_infer_request_config_v1 *cfg, const int32_t *pieces, size_t n,
                         uint32_t action, ifn_status expected, uint32_t finish, const char *text,
                         uint64_t replacements) {
    ifn_infer_request *r = NULL;
    if (ifn_nano_chat_create(&s->base, chat, cfg, &r, NULL))
        return 1;
    ifn_chat_probe p = {pieces, n, 0, action, {0}, 0};
    ifn_infer_result_v1 result;
    IFN_INFER_INIT(result);
    int failed = ifn_nano_request_run(r, ifn_chat_event, &p, NULL) != expected ||
                 ifn_infer_request_result(r, &result, NULL) || result.status != expected ||
                 result.finish_reason != finish || result.input_tokens != 16 ||
                 result.generated_tokens != (action ? 1u : n) ||
                 result.utf8_replacements != replacements || result.content_bytes != strlen(text) ||
                 result.reasoning_bytes || p.size != strlen(text) || memcmp(p.data, text, p.size);
    if (failed)
        fprintf(stderr, "chat status %u finish %u bytes %zu\n", (unsigned)result.status,
                (unsigned)result.finish_reason, p.size);
    return ifn_infer_request_close(&r, NULL) || failed;
}

/* Call through the V1 slot type without registering a provider. */
static int ifn_chat_extension_checks(ifn_infer_session *s, ifn_infer_input_v1 *chat,
                                     ifn_infer_request_config_v1 cfg,
                                     ifn_nano_chat_options_v1 options) {
    ifn_infer_api_v1 api = {0};
    api.request_create = ifn_nano_provider_request;
    ifn_infer_extension_v1 ext[2];
    memcpy(ext, cfg.extensions.data, sizeof ext[0]);
    ext[0].payload = &options;
    ext[1] = ext[0];
    cfg.extensions.data = ext;
    ifn_infer_request *r = NULL;
    cfg.extensions.count = 2;
    if (api.request_create(s, chat, &cfg, &r, NULL) != IFN_UNSUPPORTED || r)
        return 1;
    cfg.extensions.count = 1;
    ext[0].version++;
    if (api.request_create(s, chat, &cfg, &r, NULL) != IFN_UNSUPPORTED || r)
        return 1;
    ext[0].version--;
    ext[0].id++;
    if (api.request_create(s, chat, &cfg, &r, NULL) != IFN_UNSUPPORTED || r)
        return 1;
    ext[0].id--;
    ext[0].payload_bytes--;
    if (api.request_create(s, chat, &cfg, &r, NULL) != IFN_INVALID_ARGUMENT || r)
        return 1;
    ext[0].payload_bytes++;
    options.hdr.struct_size++;
    if (api.request_create(s, chat, &cfg, &r, NULL) != IFN_INVALID_ARGUMENT || r)
        return 1;
    options.hdr.struct_size--;
    options.effort = IFN_THINK_NONE;
    if (api.request_create(s, chat, &cfg, &r, NULL) != IFN_INVALID_ARGUMENT || r)
        return 1;
    cfg.extensions = (ifn_infer_array){0};
    return api.request_create(s, chat, &cfg, &r, NULL) != IFN_INVALID_ARGUMENT || r;
}

static int ifn_stop_checks(ifn_nano_session *s, ifn_infer_input_v1 *chat,
                           ifn_infer_request_config_v1 cfg, bool loaded) {
    ifn_infer_request *r = NULL;
    ifn_infer_bytes entry = ifn_infer_text("AB");
    ifn_infer_array invalid[] = {{NULL, 1, sizeof entry, 0},
                                 {&entry, 0, sizeof entry, 0},
                                 {&entry, 1, sizeof entry - 1, 0},
                                 {&entry, 9, sizeof entry, 0},
                                 {&entry, 1, sizeof entry, 1}};
    for (size_t i = 0; i < sizeof invalid / sizeof invalid[0]; i++) {
        cfg.stops = invalid[i];
        if (ifn_nano_provider_request(&s->base, chat, &cfg, &r, NULL) != IFN_INVALID_ARGUMENT || r)
            return 1;
    }
    cfg.stops = (ifn_infer_array){&entry, 1, sizeof entry, 0};
    const ifn_infer_bytes bad[] = {{NULL, 1}, {"", 0}, {"x", 65}};
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        entry = bad[i];
        if (ifn_nano_provider_request(&s->base, chat, &cfg, &r, NULL) != IFN_INVALID_ARGUMENT || r)
            return 1;
    }
    if (!loaded)
        return 0;
    entry = ifn_infer_text("\xc0\x80");
    if (ifn_nano_provider_request(&s->base, chat, &cfg, &r, NULL) != IFN_FORMAT || r)
        return 1;
    entry = ifn_infer_text("AB");
    const int32_t partial[] = {1065, 2};
    const int32_t plain[] = {1065, 1066};
    const int32_t hidden[] = {34, 1065, 1066, 35, 1067, 2};
    if (ifn_chat_test(s, chat, &cfg, partial, 2, 0, IFN_OK, IFN_FINISH_EOS_V1, "A", 0) ||
        ifn_chat_test(s, chat, &cfg, plain, 2, 0, IFN_OK, IFN_FINISH_STOP_STRING_V1, "", 0) ||
        ifn_chat_test(s, chat, &cfg, hidden, 6, 0, IFN_OK, IFN_FINISH_EOS_V1, "C", 0))
        return 1;
    entry = ifn_infer_text("B");
    if (ifn_chat_test(s, chat, &cfg, plain, 2, IFN_CALLBACK_CANCEL, IFN_CANCELLED,
                      IFN_FINISH_CANCELLED_V1, "A", 0) ||
        ifn_chat_test(s, chat, &cfg, plain, 2, IFN_CALLBACK_STOP, IFN_OK, IFN_FINISH_CALLBACK_V1,
                      "A", 0))
        return 1;
    /* A pending ABC delays B until EOS rules out the earlier start. */
    ifn_infer_bytes overlap[] = {ifn_infer_text("ABC"), ifn_infer_text("B")};
    cfg.stops = (ifn_infer_array){overlap, 2, sizeof entry, 0};
    const int32_t delayed[] = {1065, 1066, 2};
    if (ifn_chat_test(s, chat, &cfg, delayed, 3, 0, IFN_OK, IFN_FINISH_STOP_STRING_V1, "A", 0))
        return 1;
    /* All eight entries are borrowed, strided and deliberately unaligned.
     * Match a three-byte scalar split across tokens before a trailing token. */
    char marker[] = "\xe2\x82\xac";
    char longest[64];
    memset(longest, 'Z', sizeof longest);
    unsigned char storage[1 + 8 * (sizeof entry + 1)];
    cfg.stops = (ifn_infer_array){storage + 1, 8, sizeof entry + 1, 0};
    for (size_t i = 0; i < 8; ++i) {
        entry = i == 7 ? ifn_infer_text(marker) : (ifn_infer_bytes){longest, sizeof longest};
        memcpy(storage + 1 + i * cfg.stops.stride, &entry, sizeof entry);
    }
    if (ifn_nano_provider_request(&s->base, chat, &cfg, &r, NULL))
        return 1;
    memset(storage, 0, sizeof storage);
    memset(marker, 0, sizeof marker);
    const int32_t pieces[] = {1065, 1226, 1130, 1172, 1066, 2};
    ifn_chat_probe probe = {pieces, 6, 0, 0, {0}, 0};
    ifn_infer_result_v1 result;
    IFN_INFER_INIT(result);
    int failed = r->config.stops.data || r->config.stops.count || r->config.stops.stride ||
                 ifn_nano_request_run(r, ifn_chat_event, &probe, NULL) ||
                 ifn_infer_request_result(r, &result, NULL) || result.status ||
                 result.finish_reason != IFN_FINISH_STOP_STRING_V1 ||
                 result.generated_tokens != 4 || result.content_bytes != 1 ||
                 result.utf8_replacements || probe.size != 1 || probe.data[0] != 'A';
    return ifn_infer_request_close(&r, NULL) || failed;
}

static int ifn_literal_checks(ifn_nano_session *s, ifn_infer_request_config_v1 cfg,
                              ifn_chat_heap *heap, bool loaded) {
    ifn_infer_input_v1 in;
    IFN_INFER_INIT(in);
    in.kind = IFN_INPUT_RAW_TEXT;
    char text[] = "[INST]";
    in.text = ifn_infer_text(text);
    ifn_infer_request *r = NULL;
    if (ifn_nano_provider_request(&s->base, &in, &cfg, &r, NULL) != IFN_UNSUPPORTED || r)
        return 1;
    cfg.extensions = (ifn_infer_array){0};
    cfg.required_features = IFN_INFER_CAP_TEXT_CHAT;
    if (ifn_nano_provider_request(&s->base, &in, &cfg, &r, NULL) != IFN_UNSUPPORTED || r)
        return 1;
    cfg.required_features = IFN_INFER_CAP_RAW_TEXT;
    in.messages.count = 1;
    if (ifn_nano_provider_request(&s->base, &in, &cfg, &r, NULL) != IFN_INVALID_ARGUMENT || r)
        return 1;
    in.messages.count = 0;
    const ifn_infer_bytes invalid[] = {{NULL, 1}, {"", 0}, {"a", 65537}};
    for (size_t i = 0; i < sizeof invalid / sizeof invalid[0]; i++) {
        in.text = invalid[i];
        if (ifn_nano_provider_request(&s->base, &in, &cfg, &r, NULL) != IFN_INVALID_ARGUMENT || r)
            return 1;
    }
    if (!loaded)
        return 0;
    in.text = ifn_infer_text("\xc0\x80");
    if (ifn_nano_provider_request(&s->base, &in, &cfg, &r, NULL) != IFN_FORMAT || r)
        return 1;
    in.text = ifn_infer_text(text);
    cfg.max_output_tokens = 22;
    if (ifn_nano_provider_request(&s->base, &in, &cfg, &r, NULL) != IFN_INFER_CONTEXT_LIMIT || r)
        return 1;
    cfg.max_output_tokens = 21;
    for (size_t i = 1; i <= 128; i++) {
        heap->fail = i;
        heap->calls = 0;
        ifn_status rc = ifn_nano_provider_request(&s->base, &in, &cfg, &r, NULL);
        heap->fail = 0;
        if (!rc)
            break;
        if (rc != IFN_OUT_OF_MEMORY || r || heap->live || s->base.children)
            return 1;
    }
    /* Mistral Common, bos=False, eos=False. No special-token recognition. */
    const int32_t expected[] = {1091, 213975, 1093};
    memset(text, 0, sizeof text);
    int failed = !r || r->token_count != 3 || memcmp(r->tokens, expected, sizeof expected);
    return ifn_infer_request_close(&r, NULL) || failed || heap->live || s->base.children;
}

static int ifn_chat_checks(ifn_nano_vocab *v, ifn_nano_session *s, ifn_chat_heap *heap) {
    ifn_infer_message_v1 message;
    IFN_INFER_INIT(message);
    message.role = IFN_ROLE_USER;
    message.content_present = 1;
    message.content = ifn_infer_text("Hi");
    ifn_infer_input_v1 chat = {0};
    IFN_INFER_INIT(chat);
    chat.kind = IFN_INPUT_CHAT;
    chat.messages = (ifn_infer_array){&message, 1, sizeof message, 0};
    ((ifn_nano_model_owner *)s->base.model)->vocab = v;
    ifn_nano_chat_options_v1 options;
    IFN_INFER_INIT(options);
    options.effort = IFN_THINK_LOW;
    ifn_infer_extension_v1 ext;
    IFN_INFER_INIT(ext);
    ext.id = IFN_NANO_EXT_CHAT;
    ext.version = 1;
    ext.payload = &options;
    ext.payload_bytes = sizeof options;
    ifn_infer_request_config_v1 cfg;
    IFN_INFER_INIT(cfg);
    if (ifn_infer_defaults(IFN_DEFAULT_REQUEST, &cfg, NULL))
        return 1;
    cfg.extensions = (ifn_infer_array){&ext, 1, sizeof ext, 0};
    cfg.max_event_bytes = 4;
    cfg.max_output_tokens = 8;
    ifn_infer_request *r = NULL;
    cfg.temperature = 1;
    if (ifn_nano_chat_create(&s->base, &chat, &cfg, &r, NULL) != IFN_UNSUPPORTED || r)
        return 1;
    cfg.temperature = 0;
    chat.messages.stride--;
    if (ifn_nano_chat_create(&s->base, &chat, &cfg, &r, NULL) != IFN_INVALID_ARGUMENT || r)
        return 1;
    chat.messages.stride++;
    if (ifn_chat_extension_checks(&s->base, &chat, cfg, options) ||
        ifn_stop_checks(s, &chat, cfg, v != NULL) || ifn_literal_checks(s, cfg, heap, v != NULL))
        return 1;
    message.role = IFN_ROLE_DEVELOPER;
    if (ifn_nano_chat_create(&s->base, &chat, &cfg, &r, NULL) != IFN_UNSUPPORTED || r)
        return 1;
    message.role = IFN_ROLE_USER;
    message.hdr.struct_size++;
    if (ifn_nano_chat_create(&s->base, &chat, &cfg, &r, NULL) != IFN_INVALID_ARGUMENT || r)
        return 1;
    message.hdr.struct_size--;
    if (!v)
        return ifn_nano_chat_create(&s->base, &chat, &cfg, &r, NULL) != IFN_INVALID_ARGUMENT || r ||
               heap->live || s->base.children;

    cfg.max_output_tokens++;
    if (ifn_nano_chat_create(&s->base, &chat, &cfg, &r, NULL) != IFN_INFER_CONTEXT_LIMIT || r)
        return 1;
    cfg.max_output_tokens--;
    for (size_t i = 1; i <= 128; i++) {
        heap->fail = i;
        heap->calls = 0;
        ifn_status rc = ifn_nano_chat_create(&s->base, &chat, &cfg, &r, NULL);
        if (!rc) {
            heap->fail = 0;
            break;
        }
        if (rc != IFN_OUT_OF_MEMORY || r || heap->live || s->base.children)
            return 1;
    }
    if (!r)
        return 1;
    /* Hold a second prepared request across sibling callback failure. */
    const int32_t answer[] = {34, 1065, 35, 1226, 1130, 1172, 2};
    const int32_t invalid[] = {34, 2};
    const int32_t partial[] = {1226, 2};
    const int32_t plain[] = {1065, 1066, 2};
    int failed =
        ifn_chat_test(s, &chat, &cfg, answer, 7, 0, IFN_OK, IFN_FINISH_EOS_V1, "\xe2\x82\xac", 0) ||
        ifn_chat_test(s, &chat, &cfg, invalid, 2, 0, IFN_FORMAT, IFN_FINISH_ERROR_V1, "", 0) ||
        ifn_chat_test(s, &chat, &cfg, partial, 2, 0, IFN_OK, IFN_FINISH_EOS_V1, "\xef\xbf\xbd",
                      1) ||
        ifn_chat_test(s, &chat, &cfg, plain, 3, IFN_CALLBACK_STOP, IFN_OK, IFN_FINISH_CALLBACK_V1,
                      "A", 0) ||
        ifn_chat_test(s, &chat, &cfg, plain, 3, IFN_CALLBACK_CANCEL, IFN_CANCELLED,
                      IFN_FINISH_CANCELLED_V1, "A", 0) ||
        ifn_chat_test(s, &chat, &cfg, plain, 3, UINT32_MAX, IFN_INVALID_ARGUMENT,
                      IFN_FINISH_ERROR_V1, "A", 0);
    cfg.max_output_tokens = 2;
    failed |=
        ifn_chat_test(s, &chat, &cfg, answer, 2, 0, IFN_OK, IFN_FINISH_OUTPUT_LIMIT_V1, "", 0);
    failed |=
        ifn_chat_test(s, &chat, &cfg, plain, 2, 0, IFN_OK, IFN_FINISH_OUTPUT_LIMIT_V1, "AB", 0);
    memset(&message, 0, sizeof message);
    memset(&options, 0, sizeof options);
    memset(&ext, 0, sizeof ext);
    failed |= r->config.extensions.data != NULL || r->config.extensions.count != 0;
    ifn_chat_probe p = {plain, 3, 0, 0, {0}, 0};
    failed |=
        ifn_nano_request_run(r, ifn_chat_event, &p, NULL) || p.size != 2 || memcmp(p.data, "AB", 2);
    return ifn_infer_request_close(&r, NULL) || failed;
}

/* Measure the pinned vocabulary through the same budgeting allocator.
 * With exactly this much space left, the vocabulary fits but the first
 * shard directory cannot. Both failures must release the whole owner. */
static int ifn_chat_budget(const char *root, const ifn_options *options) {
    ifn_chat_heap heap = {0};
    ifn_infer_allocator a = {&heap, ifn_chat_allocate, ifn_chat_free};
    ifn_infer_model *model = NULL;
    const uint64_t base = sizeof(ifn_nano_model_owner);
    if (ifn_nano_chat_model_open(root, 24, a, base - 1, &model) != IFN_LIMIT || model ||
        heap.calls || heap.live)
        return 1;
    ifn_infer_budget budget;
    ifn_options tracked;
    ifn_infer_budget_init(&budget, options, UINT64_MAX, &tracked);
    ifn_nano_vocab *v = NULL;
    if (ifn_nano_vocab_open(root, &tracked, &v))
        return 1;
    uint64_t charge = atomic_load(&budget.live);
    ifn_nano_vocab_close(v);
    if (!charge || charge > UINT64_MAX - base || atomic_load(&budget.live))
        return 1;
    if (ifn_nano_chat_model_open(root, 24, a, base + charge - 1, &model) != IFN_OUT_OF_MEMORY ||
        model || heap.live)
        return 1;
    size_t before = heap.calls;
    heap.calls = 0;
    ifn_status status = ifn_nano_chat_model_open(root, 24, a, base + charge, &model);
    int failed = !status || model || heap.calls <= before || heap.live;
    return ifn_nano_model_close(&model) || failed;
}

static int ifn_provider_controls(ifn_infer_session *session) {
    ifn_infer_request_config_v1 cfg;
    IFN_INFER_INIT(cfg);
    if (ifn_infer_defaults(IFN_DEFAULT_REQUEST, &cfg, NULL))
        return 1;
    cfg.max_output_tokens = 1;
    cfg.output_kind = IFN_OUTPUT_RAW_TOKENS;
    ifn_infer_input_v1 in;
    IFN_INFER_INIT(in);
    ifn_infer_request *r = NULL;
    in.kind = IFN_INPUT_RAW_TEXT;
    if (ifn_nano_provider_request(session, &in, &cfg, &r, NULL) != IFN_UNSUPPORTED || r)
        return 1;
    in.kind = IFN_INPUT_TOKENS;
    int32_t id = 262144;
    in.tokens = &id;
    in.token_count = 1;
    if (ifn_nano_provider_request(session, &in, &cfg, &r, NULL) != IFN_INVALID_ARGUMENT || r)
        return 1;
    id = 1;
    ifn_infer_bytes marker = ifn_infer_text("A");
    cfg.stops = (ifn_infer_array){&marker, 1, sizeof marker, 0};
    if (ifn_nano_provider_request(session, &in, &cfg, &r, NULL) != IFN_UNSUPPORTED || r)
        return 1;
    cfg.stops = (ifn_infer_array){0};
    if (ifn_nano_provider_request(session, &in, &cfg, &r, NULL))
        return 1;
    id = -1;
    int failed = r->token_count != 1 || r->tokens[0] != 1 || r->renderer;
    return ifn_infer_request_close(&r, NULL) || failed;
}

int main(int argc, char **argv) {
    ifn_chat_heap heap = {0};
    ifn_options options = IFN_OPTIONS_INIT;
    options.context = &heap;
    options.allocate = ifn_chat_allocate;
    options.release = ifn_chat_free;
    ifn_nano_model_owner model = {0};
    ifn_nano_session *s = calloc(1, sizeof *s);
    if (!s)
        return 1;
    atomic_flag_clear(&s->base.busy);
    s->base.allocator = options;
    s->base.context_tokens = 24;
    s->base.model = &model.base;
    s->base.state = IFN_HANDLE_READY;
    s->base.profile = "nano-chat-fixture";
    s->executor.generate = ifn_chat_script;
    ifn_nano_vocab *v = NULL;
    int failed =
        ifn_provider_controls(&s->base) || ifn_chat_checks(NULL, s, &heap) || argc > 2 ||
        (argc == 2 && (ifn_chat_budget(argv[1], &options) || heap.live ||
                       ifn_nano_vocab_open(argv[1], NULL, &v) || ifn_chat_checks(v, s, &heap)));
    ifn_nano_vocab_close(v);
    free(s);
    return failed || heap.live;
}
