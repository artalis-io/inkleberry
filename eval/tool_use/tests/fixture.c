/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Public SDK fixture, NOT inference, tokenizer or model-quality evidence. */
#include <ifn_infer.h>
#include <ifn_infer_inkling.h>
#include <stdlib.h>

struct ifn_tokenizer {
    int unused;
};

struct ifn_tokenizer_scratch {
    int unused;
};

struct ifn_infer_model {
    int unused;
};

struct ifn_infer_session {
    int unused;
};

struct ifn_infer_request {
    int cancelled;
    ifn_infer_result_v1 result;
};

ifn_status ifn_tokenizer_open(const char *p, const ifn_options *o, ifn_tokenizer **t) {
    (void)p;
    (void)o;
    *t = calloc(1, sizeof **t);
    return *t ? IFN_OK : IFN_OUT_OF_MEMORY;
}

void ifn_tokenizer_close(ifn_tokenizer *t) {
    free(t);
}

ifn_status ifn_tokenizer_scratch_create(const ifn_options *o, ifn_tokenizer_scratch **s) {
    (void)o;
    *s = calloc(1, sizeof **s);
    return *s ? IFN_OK : IFN_OUT_OF_MEMORY;
}

void ifn_tokenizer_scratch_destroy(ifn_tokenizer_scratch *s) {
    free(s);
}

ifn_status ifn_tokenizer_encode(const ifn_tokenizer *t, const char *p, size_t n, uint32_t special,
                                ifn_tokenizer_scratch *s, int32_t *out, size_t cap,
                                size_t *needed) {
    (void)t;
    (void)s;
    if (special)
        return IFN_UNSUPPORTED;
    *needed = n;
    if (cap < n)
        return IFN_BUFFER_TOO_SMALL;
    for (size_t i = 0; i < n; i++)
        out[i] = (unsigned char)p[i] + 1;
    return IFN_OK;
}

ifn_status ifn_tokenizer_decode(const ifn_tokenizer *t, int32_t id, uint32_t skip, const void **out,
                                size_t *n) {
    (void)t;
    (void)skip;
    static unsigned char c;
    if (id < 1 || id > 256)
        return IFN_FORMAT;
    c = (unsigned char)(id - 1);
    *out = &c;
    *n = 1;
    return IFN_OK;
}

static int ifn_tool_fixture_mode(const char *mode) {
    const char *value = getenv("IFN_TOOL_FIXTURE_MODE");
    return value && !strcmp(value, mode);
}

static ifn_status ifn_tool_fixture_defaults(uint32_t kind, void *config, ifn_infer_error_v1 *e) {
    (void)kind;
    (void)config;
    (void)e;
    return IFN_OK;
}

static ifn_status ifn_tool_fixture_model(const ifn_infer_model_config_v1 *c, ifn_infer_model **m,
                                         ifn_infer_error_v1 *e) {
    (void)e;
    if (c->weight_profile.bytes != 9 || memcmp(c->weight_profile.data, "nvfp4-mtp", 9) ||
        c->required_features != IFN_INFER_CAP_RAW_TOKEN_IO)
        return IFN_INVALID_ARGUMENT;
    *m = calloc(1, sizeof **m);
    return *m ? IFN_OK : IFN_OUT_OF_MEMORY;
}

static ifn_status ifn_tool_fixture_load(ifn_infer_model *m, const ifn_infer_source_v1 *s,
                                        ifn_infer_error_v1 *e) {
    (void)m;
    (void)s;
    (void)e;
    return IFN_OK;
}

static ifn_status ifn_tool_fixture_model_info(ifn_infer_model *m, ifn_infer_model_info_v1 *i,
                                              ifn_infer_error_v1 *e) {
    (void)m;
    (void)e;
    i->resolved_weight_profile = (ifn_infer_bytes){"nvfp4-mtp", 9};
    return IFN_OK;
}

static ifn_status ifn_tool_fixture_model_close(ifn_infer_model **m, ifn_infer_error_v1 *e) {
    (void)e;
    free(*m);
    *m = NULL;
    return IFN_OK;
}

static ifn_status ifn_tool_fixture_session(ifn_infer_model *m, const ifn_infer_session_config_v1 *c,
                                           ifn_infer_session **s, ifn_infer_error_v1 *e) {
    (void)m;
    (void)e;
    if (c->context_tokens != 32768 || c->execution_profile.bytes != 9 ||
        memcmp(c->execution_profile.data, "fp8-graph", 9))
        return IFN_INVALID_ARGUMENT;
    *s = calloc(1, sizeof **s);
    return *s ? IFN_OK : IFN_OUT_OF_MEMORY;
}

static ifn_status ifn_tool_fixture_prepare(ifn_infer_session *s, ifn_infer_error_v1 *e) {
    (void)s;
    (void)e;
    return IFN_OK;
}

static ifn_status ifn_tool_fixture_session_info(ifn_infer_session *s, ifn_infer_session_info_v1 *i,
                                                ifn_infer_error_v1 *e) {
    (void)s;
    (void)e;
    i->context_tokens = 32768;
    i->resolved_execution_profile = (ifn_infer_bytes){"fp8-graph", 9};
    return IFN_OK;
}

static ifn_status ifn_tool_fixture_session_close(ifn_infer_session **s, ifn_infer_error_v1 *e) {
    (void)e;
    free(*s);
    *s = NULL;
    return ifn_tool_fixture_mode("close") ? IFN_IO : IFN_OK;
}

static ifn_status ifn_tool_fixture_create(ifn_infer_session *s, const ifn_infer_input_v1 *in,
                                          const ifn_infer_request_config_v1 *c,
                                          ifn_infer_request **r, ifn_infer_error_v1 *e) {
    (void)s;
    (void)e;
    if (in->kind != IFN_INPUT_TOKENS || !in->token_count ||
        c->output_kind != IFN_OUTPUT_RAW_TOKENS || c->seed != 42 || c->max_output_tokens != 2048 ||
        c->temperature != 0 || c->extensions.count != 1)
        return IFN_INVALID_ARGUMENT;
    const ifn_infer_extension_v1 *ext = c->extensions.data;
    const ifn_infer_inkling_request_v1 *t = ext->payload;
    if (t->enable_thinking || t->thinking_effort || t->draft_tokens != 7 || t->adaptive != 1 ||
        t->prompt_lookup != 1)
        return IFN_INVALID_ARGUMENT;
    *r = calloc(1, sizeof **r);
    return *r ? IFN_OK : IFN_OUT_OF_MEMORY;
}

static ifn_status ifn_tool_fixture_cancel(ifn_infer_request *r, uint32_t *d,
                                          ifn_infer_error_v1 *e) {
    (void)e;
    r->cancelled = 1;
    *d = IFN_CANCEL_ACCEPTED;
    return IFN_OK;
}

static ifn_status ifn_tool_fixture_run(ifn_infer_request *r, ifn_infer_emit_fn emit, void *context,
                                       ifn_infer_error_v1 *e) {
    (void)e;
    r->result.finish_reason = IFN_FINISH_EOS_V1;
    if (r->cancelled) {
        r->result.finish_reason = IFN_FINISH_CANCELLED_V1;
        return IFN_OK;
    }
    if (ifn_tool_fixture_mode("error")) {
        r->result.status = IFN_GPU_ERROR;
        return IFN_GPU_ERROR;
    }
    int32_t ids[] = {200001, 200004, 53, 51, 200010, 200006};
    for (size_t i = 0; i < sizeof ids / sizeof *ids; i++) {
        ifn_infer_event_v1 event;
        IFN_INFER_INIT(event);
        event.kind = IFN_EVENT_TOKENS;
        event.tokens = ids + i;
        event.token_count = 1;
        r->result.generated_tokens++;
        if (emit(context, &event) != IFN_CALLBACK_CONTINUE) {
            r->result.finish_reason = IFN_FINISH_CANCELLED_V1;
            break;
        }
    }
    return IFN_OK;
}

static ifn_status ifn_tool_fixture_result(const ifn_infer_request *r, ifn_infer_result_v1 *out,
                                          ifn_infer_error_v1 *e) {
    (void)e;
    *out = r->result;
    return IFN_OK;
}

static ifn_status ifn_tool_fixture_request_close(ifn_infer_request **r, ifn_infer_error_v1 *e) {
    (void)e;
    free(*r);
    *r = NULL;
    return IFN_OK;
}

ifn_status ifn_infer_get_api(uint32_t major, uint32_t minor, const void **table) {
    static const ifn_infer_api_v1 api = {.struct_size = sizeof(ifn_infer_api_v1),
                                         .abi_major = 1,
                                         .abi_minor = 1,
                                         .defaults = ifn_tool_fixture_defaults,
                                         .model_create = ifn_tool_fixture_model,
                                         .model_load = ifn_tool_fixture_load,
                                         .model_info = ifn_tool_fixture_model_info,
                                         .model_close = ifn_tool_fixture_model_close,
                                         .session_create = ifn_tool_fixture_session,
                                         .session_prepare = ifn_tool_fixture_prepare,
                                         .session_info = ifn_tool_fixture_session_info,
                                         .session_close = ifn_tool_fixture_session_close,
                                         .request_create = ifn_tool_fixture_create,
                                         .request_run = ifn_tool_fixture_run,
                                         .request_cancel = ifn_tool_fixture_cancel,
                                         .request_result = ifn_tool_fixture_result,
                                         .request_close = ifn_tool_fixture_request_close};
    *table = NULL;
    if (major != 1 || minor > 1)
        return IFN_INFER_ABI_MISMATCH;
    *table = &api;
    return IFN_OK;
}
