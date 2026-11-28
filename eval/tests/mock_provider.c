/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Public ABI fixture only. Never inference or task-quality evidence. */
#include <ifn_infer.h>
#include <ifn_infer_inkling.h>
#include <stdlib.h>

struct ifn_infer_model {
    int value;
};

struct ifn_infer_session {
    uint64_t context;
};

struct ifn_infer_request {
    int warmup;
    ifn_infer_result_v1 result;
};

static int ifn_eval_mock_mode(const char *value) {
    const char *v = getenv("INKLEBERRY_EVAL_MOCK_MODE");
    return v && !strcmp(v, value);
}

static ifn_status ifn_eval_mock_defaults(uint32_t k, void *p, ifn_infer_error_v1 *e) {
    (void)k;
    (void)p;
    (void)e;
    return IFN_OK;
}

static ifn_status ifn_eval_mock_model(const ifn_infer_model_config_v1 *c, ifn_infer_model **m,
                                      ifn_infer_error_v1 *e) {
    (void)e;
    if (c->weight_profile.bytes != 9 || memcmp(c->weight_profile.data, "nvfp4-mtp", 9))
        return IFN_INVALID_ARGUMENT;
    *m = calloc(1, sizeof **m);
    return *m ? IFN_OK : IFN_OUT_OF_MEMORY;
}

static ifn_status ifn_eval_mock_load(ifn_infer_model *m, const ifn_infer_source_v1 *s,
                                     ifn_infer_error_v1 *e) {
    (void)m;
    (void)s;
    (void)e;
    return IFN_OK;
}

static ifn_status ifn_eval_mock_model_info(ifn_infer_model *m, ifn_infer_model_info_v1 *i,
                                           ifn_infer_error_v1 *e) {
    (void)m;
    (void)e;
    i->resolved_weight_profile = (ifn_infer_bytes){
        ifn_eval_mock_mode("profile") ? "bad" : "nvfp4-mtp", ifn_eval_mock_mode("profile") ? 3 : 9};
    return IFN_OK;
}

static ifn_status ifn_eval_mock_backend(ifn_infer_backend_info_v1 *i, ifn_infer_error_v1 *e) {
    (void)e;
    i->backend_id = (ifn_infer_bytes){"artalis.inkleberry", sizeof("artalis.inkleberry") - 1};
    i->engine_revision = (ifn_infer_bytes){"mock-not-a-GPU", 14};
    return IFN_OK;
}

static ifn_status ifn_eval_mock_model_close(ifn_infer_model **m, ifn_infer_error_v1 *e) {
    (void)e;
    free(*m);
    *m = NULL;
    return IFN_OK;
}

static ifn_status ifn_eval_mock_session(ifn_infer_model *m, const ifn_infer_session_config_v1 *c,
                                        ifn_infer_session **s, ifn_infer_error_v1 *e) {
    (void)m;
    (void)e;
    *s = calloc(1, sizeof **s);
    if (!*s)
        return IFN_OUT_OF_MEMORY;
    (*s)->context = c->context_tokens;
    return IFN_OK;
}

static ifn_status ifn_eval_mock_prepare(ifn_infer_session *s, ifn_infer_error_v1 *e) {
    (void)s;
    (void)e;
    return IFN_OK;
}

static ifn_status ifn_eval_mock_session_info(ifn_infer_session *s, ifn_infer_session_info_v1 *i,
                                             ifn_infer_error_v1 *e) {
    (void)e;
    i->context_tokens = s->context;
    i->resolved_execution_profile = (ifn_infer_bytes){"fp8-graph", 9};
    return IFN_OK;
}

static ifn_status ifn_eval_mock_session_close(ifn_infer_session **s, ifn_infer_error_v1 *e) {
    (void)e;
    free(*s);
    *s = NULL;
    return IFN_OK;
}

static ifn_status ifn_eval_mock_request(ifn_infer_session *s, const ifn_infer_input_v1 *i,
                                        const ifn_infer_request_config_v1 *c, ifn_infer_request **r,
                                        ifn_infer_error_v1 *e) {
    (void)s;
    (void)e;
    if (c->max_output_tokens != 2048 || c->seed != 42 || c->temperature != 0 ||
        c->output_kind != IFN_OUTPUT_TEXT || c->output_flags != IFN_INFER_OUTPUT_REASONING ||
        c->top_p != 0.95f || c->top_k != 0 || c->cache_scope.bytes || c->extensions.count != 1)
        return IFN_INVALID_ARGUMENT;
    const ifn_infer_extension_v1 *ext = c->extensions.data;
    const ifn_infer_inkling_request_v1 *t = ext->payload;
    if (t->draft_tokens != 7 || t->adaptive != 1 || t->prompt_lookup != 1 ||
        t->spec_threshold != 0.8f || t->enable_thinking || t->thinking_effort)
        return IFN_INVALID_ARGUMENT;
    *r = calloc(1, sizeof **r);
    if (!*r)
        return IFN_OUT_OF_MEMORY;
    const ifn_infer_message_v1 *message = i->messages.data;
    (*r)->warmup =
        message->content.bytes == 18 && !memcmp(message->content.data, "Return only READY.", 18);
    return IFN_OK;
}

static ifn_status ifn_eval_mock_run(ifn_infer_request *r, ifn_infer_emit_fn emit, void *ctx,
                                    ifn_infer_error_v1 *e) {
    (void)e;
    if (ifn_eval_mock_mode("error"))
        return IFN_GPU_ERROR;
    ifn_infer_event_v1 event;
    IFN_INFER_INIT(event);
    event.kind = IFN_EVENT_CONTENT;
    event.text = (ifn_infer_bytes){r->warmup ? "READY" : "42", r->warmup ? 5 : 2};
    if (emit(ctx, &event) != IFN_CALLBACK_CONTINUE)
        return IFN_CANCELLED;
    r->result.status = ifn_eval_mock_mode("result_error") ? IFN_GPU_ERROR : IFN_OK;
    r->result.finish_reason =
        ifn_eval_mock_mode("budget") && !r->warmup ? IFN_FINISH_OUTPUT_LIMIT_V1 : IFN_FINISH_EOS_V1;
    r->result.generated_tokens = 3;
    r->result.input_tokens = 25;
    r->result.run_ns = 100;
    return IFN_OK;
}

static ifn_status ifn_eval_mock_result(const ifn_infer_request *r, ifn_infer_result_v1 *i,
                                       ifn_infer_error_v1 *e) {
    (void)e;
    *i = r->result;
    return IFN_OK;
}

static ifn_status ifn_eval_mock_close(ifn_infer_request **r, ifn_infer_error_v1 *e) {
    (void)e;
    free(*r);
    *r = NULL;
    return ifn_eval_mock_mode("close") ? IFN_IO : IFN_OK;
}

ifn_status ifn_infer_get_api(uint32_t major, uint32_t minor, const void **table) {
    static const ifn_infer_api_v1 api = {.struct_size = sizeof(ifn_infer_api_v1),
                                         .abi_major = 1,
                                         .abi_minor = 1,
                                         .defaults = ifn_eval_mock_defaults,
                                         .backend_info = ifn_eval_mock_backend,
                                         .model_create = ifn_eval_mock_model,
                                         .model_load = ifn_eval_mock_load,
                                         .model_info = ifn_eval_mock_model_info,
                                         .model_close = ifn_eval_mock_model_close,
                                         .session_create = ifn_eval_mock_session,
                                         .session_prepare = ifn_eval_mock_prepare,
                                         .session_info = ifn_eval_mock_session_info,
                                         .session_clear_cache = ifn_eval_mock_prepare,
                                         .session_close = ifn_eval_mock_session_close,
                                         .request_create = ifn_eval_mock_request,
                                         .request_run = ifn_eval_mock_run,
                                         .request_result = ifn_eval_mock_result,
                                         .request_close = ifn_eval_mock_close};
    *table = NULL;
    if (major != 1 || minor > 1)
        return IFN_INFER_ABI_MISMATCH;
    *table = &api;
    return IFN_OK;
}
