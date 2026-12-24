/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "synthetic_provider.h"
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

#define IFN_CHECK(x)                                                                               \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "conformance:%d: %s\n", __LINE__, #x);                                 \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

typedef struct {
    size_t calls, live, fail;
    /* Only the isolated plan tests require strict reverse release. */
    bool trace, unordered;
    void *stack[8];
    size_t sizes[8], bytes;
} ifn_conformance_allocator;

static void *ifn_conformance_alloc(void *context, size_t bytes) {
    ifn_conformance_allocator *a = context;
    if (++a->calls == a->fail)
        return NULL;
    if (a->trace && (a->live >= 8 || bytes > SIZE_MAX - a->bytes))
        return NULL;
    void *p = malloc(bytes);
    if (p && a->trace) {
        a->stack[a->live] = p;
        a->sizes[a->live] = bytes;
        a->bytes += bytes;
    }
    if (p)
        ++a->live;
    return p;
}

static void ifn_conformance_free(void *context, void *p) {
    ifn_conformance_allocator *a = context;
    if (a->trace) {
        if (!a->live || a->stack[a->live - 1] != p)
            a->unordered = true;
        else
            a->bytes -= a->sizes[a->live - 1];
    }
    --a->live;
    free(p);
}

static const ifn_infer_api_v1 *const ifn_api = &ifn_synthetic_api;

typedef struct {
    ifn_infer_request *request;
    uint32_t action;
    size_t seen;
    bool invalid;
    int32_t first;
} ifn_conformance_output;

static uint32_t IFN_INFER_CALL ifn_conformance_emit(void *context, const ifn_infer_event_v1 *v) {
    ifn_conformance_output *out = context;
    ifn_infer_progress_v1 progress;
    IFN_INFER_INIT(progress);
    ifn_infer_request *borrowed = out->request;
    if (v->kind != IFN_EVENT_TOKENS || v->sequence != out->seen || v->token_count != 1 ||
        !v->tokens || out->seen > (size_t)out->first ||
        v->tokens[0] != out->first - (int32_t)out->seen ||
        ifn_api->request_progress(borrowed, &progress, NULL) ||
        progress.state != IFN_REQUEST_RUNNING || progress.prompt_tokens_processed != 2 ||
        progress.generated_tokens != out->seen + 1 ||
        ifn_api->request_close(&borrowed, NULL) != IFN_BUSY || borrowed != out->request)
        out->invalid = true;
    ++out->seen;
    return out->action;
}

typedef struct {
    char text[8];
    size_t used;
    uint32_t action;
} ifn_conformance_text;

static uint32_t IFN_INFER_CALL ifn_conformance_render(void *ctx, const ifn_infer_event_v1 *event) {
    ifn_conformance_text *out = ctx;
    if (event->kind != IFN_EVENT_CONTENT || event->text.bytes != 1 || !event->text.data ||
        event->sequence != out->used || out->used >= sizeof out->text - 1)
        return IFN_CALLBACK_CANCEL;
    out->text[out->used++] = *(const char *)event->text.data;
    return out->action;
}

static int ifn_conformance_codec(ifn_infer_session *s, ifn_conformance_allocator *a,
                                 int32_t vocabulary, const char *expected) {
    ifn_infer_input_v1 in;
    ifn_infer_request_config_v1 c;
    IFN_INFER_INIT(in);
    IFN_INFER_INIT(c);
    IFN_CHECK(!ifn_api->defaults(IFN_DEFAULT_REQUEST, &c, NULL));
    ifn_infer_request *r = NULL;
    int32_t token = vocabulary;
    in.kind = IFN_INPUT_TOKENS;
    in.tokens = &token;
    in.token_count = 1;
    IFN_CHECK(ifn_api->request_create(s, &in, &c, &r, NULL) == IFN_INVALID_ARGUMENT && !r);
    --token;
    IFN_CHECK(!ifn_api->request_create(s, &in, &c, &r, NULL));
    IFN_CHECK(!ifn_api->request_close(&r, NULL));
    char prompt = 'c', stop = 'B';
    ifn_infer_bytes span = {&stop, 1};
    IFN_INFER_INIT(in);
    in.kind = IFN_INPUT_RAW_TEXT;
    in.text = (ifn_infer_bytes){&prompt, 1};
    c.output_kind = IFN_OUTPUT_TEXT;
    c.required_features = IFN_INFER_CAP_RAW_TEXT;
    c.max_output_tokens = 7;
    c.top_k = vocabulary + 1;
    IFN_CHECK(ifn_api->request_create(s, &in, &c, &r, NULL) == IFN_INVALID_ARGUMENT && !r);
    c.top_k = vocabulary;
    const size_t live = a->live;
    for (size_t i = 1; i <= 3; i++) {
        a->fail = a->calls + i;
        IFN_CHECK(ifn_api->request_create(s, &in, &c, &r, NULL) == IFN_OUT_OF_MEMORY && !r &&
                  a->live == live);
    }
    a->fail = 0;
    for (unsigned i = 0; i < 3; i++) {
        prompt = 'c';
        stop = 'B';
        if (i)
            c.stops = (ifn_infer_array){&span, 1, sizeof span, 0};
        IFN_CHECK(!ifn_api->request_create(s, &in, &c, &r, NULL));
        prompt = 'z';
        stop = 'Z';
        ifn_conformance_text out = {.action = i == 2 ? IFN_CALLBACK_CANCEL : IFN_CALLBACK_CONTINUE};
        ifn_status status = i == 2 ? IFN_CANCELLED : IFN_OK;
        IFN_CHECK(ifn_api->request_run(r, ifn_conformance_render, &out, NULL) == status);
        ifn_infer_result_v1 result;
        IFN_INFER_INIT(result);
        uint32_t finish = i == 2 ? IFN_FINISH_CANCELLED_V1
                          : i    ? IFN_FINISH_STOP_STRING_V1
                                 : IFN_FINISH_EOS_V1;
        IFN_CHECK(!ifn_api->request_result(r, &result, NULL) && result.status == status &&
                  result.finish_reason == finish);
        size_t count = i == 2 ? 1 : strlen(expected) - (i ? 2 : 0);
        IFN_CHECK(out.used == count && !memcmp(out.text, expected, count) &&
                  result.content_bytes == count && result.generated_tokens == count + (i != 2) &&
                  result.input_tokens == 1);
        IFN_CHECK(!ifn_api->request_close(&r, NULL) && a->live == live);
    }
    return 0;
}

static int ifn_conformance_inventory(ifn_infer_model *m, ifn_infer_source_v1 src,
                                     const ifn_conformance_allocator *a) {
    const char *invalid[] = {"missing",   "duplicate",    "unknown", "transposed",
                             "truncated", "inconsistent", "overflow"};
    size_t calls = a->calls;
    for (size_t i = 0; i < sizeof invalid / sizeof *invalid; ++i) {
        src.directory = (ifn_infer_bytes){invalid[i], strlen(invalid[i])};
        ifn_infer_memory_plan_v1 plan;
        ifn_infer_model_info_v1 info;
        ifn_infer_error_v1 error;
        IFN_INFER_INIT(plan);
        IFN_INFER_INIT(info);
        IFN_INFER_INIT(error);
        IFN_CHECK(ifn_api->model_plan(m, &src, &plan, NULL) == IFN_FORMAT);
        IFN_CHECK(ifn_api->model_load(m, &src, &error) == IFN_FORMAT &&
                  error.stage == IFN_STAGE_LOAD);
        IFN_CHECK(!ifn_api->model_info(m, &info, NULL) && info.state == IFN_HANDLE_CREATED &&
                  !info.enabled_features && a->calls == calls);
    }
    return 0;
}

static int ifn_conformance_plan(ifn_infer_model_config_v1 mc, ifn_infer_session_config_v1 sc,
                                ifn_infer_source_v1 src, uint64_t model, uint64_t session) {
    IFN_CHECK(model && session && session <= UINT64_MAX - model);
    /* Independently starve the parent and child by one byte. Then exercise
     * each preparation failure and retry on the exact same pair of owners. */
    for (unsigned trial = 0; trial < 3; ++trial) {
        ifn_conformance_allocator ledger = {.trace = true};
        mc.allocator.context = &ledger;
        mc.max_owned_host_bytes = model + session - (trial == 0 ? 1u : 0u);
        sc.max_owned_host_bytes = session - (trial == 1 ? 1u : 0u);
        ifn_infer_model *m = NULL;
        ifn_infer_session *s = NULL;
        IFN_CHECK(!ifn_api->model_create(&mc, &m, NULL));
        IFN_CHECK(!ifn_api->model_load(m, &src, NULL) && ledger.bytes == model);
        IFN_CHECK(!ifn_api->session_create(m, &sc, &s, NULL));
        const size_t baseline = ledger.bytes;
        ifn_infer_error_v1 error;
        IFN_INFER_INIT(error);
        if (trial < 2) {
            size_t calls = ledger.calls;
            IFN_CHECK(ifn_api->session_prepare(s, &error) == IFN_LIMIT &&
                      error.stage == IFN_STAGE_PREPARE && ledger.calls == calls);
        } else {
            for (size_t i = 1; i <= 3; ++i) {
                ledger.fail = ledger.calls + i;
                IFN_CHECK(ifn_api->session_prepare(s, &error) == IFN_OUT_OF_MEMORY &&
                          error.stage == IFN_STAGE_PREPARE);
                ifn_infer_session_info_v1 info;
                IFN_INFER_INIT(info);
                IFN_CHECK(!ifn_api->session_info(s, &info, NULL) &&
                          info.state == IFN_HANDLE_CREATED && !info.enabled_features);
                IFN_CHECK(!ledger.unordered && ledger.live == 2 && ledger.bytes == baseline);
            }
            ledger.fail = 0;
            IFN_CHECK(!ifn_api->session_prepare(s, NULL) && ledger.bytes == model + session);
        }
        IFN_CHECK(!ifn_api->session_close(&s, NULL) && ledger.bytes == model);
        IFN_CHECK(!ifn_api->model_close(&m, NULL) && !ledger.unordered && !ledger.live &&
                  !ledger.bytes);
    }
    return 0;
}

int main(void) {
    ifn_conformance_allocator a = {0};
    ifn_conformance_allocator b = {0};
    ifn_infer_model_config_v1 mc;
    ifn_infer_session_config_v1 sc;
    ifn_infer_request_config_v1 c;
    ifn_infer_input_v1 in;
    ifn_infer_source_v1 src;
    ifn_infer_memory_plan_v1 plan;
    ifn_infer_model_info_v1 mi;
    ifn_infer_session_info_v1 si;
    ifn_infer_backend_info_v1 backend;
    IFN_INFER_INIT(mc);
    IFN_INFER_INIT(sc);
    IFN_INFER_INIT(c);
    IFN_INFER_INIT(in);
    IFN_INFER_INIT(src);
    IFN_INFER_INIT(plan);
    IFN_INFER_INIT(mi);
    IFN_INFER_INIT(si);
    IFN_INFER_INIT(backend);
    IFN_CHECK(!ifn_api->backend_info(&backend, NULL) && backend.max_prepared_sessions == 1);
    IFN_CHECK(!ifn_api->defaults(IFN_DEFAULT_MODEL, &mc, NULL));
    IFN_CHECK(!ifn_api->defaults(IFN_DEFAULT_SESSION, &sc, NULL));
    mc.max_owned_host_bytes = sc.max_owned_host_bytes = 1048576;
    mc.allocator = (ifn_infer_allocator){&a, ifn_conformance_alloc, ifn_conformance_free};
    ifn_infer_model *m = NULL, *other = NULL;
    ifn_infer_session *s = NULL, *peer = NULL;
    a.fail = 1;
    IFN_CHECK(ifn_api->model_create(&mc, &m, NULL) == IFN_OUT_OF_MEMORY && !m && !a.live);
    IFN_CHECK(!ifn_api->model_create(&mc, &m, NULL));
    IFN_CHECK(ifn_api->session_create(m, &sc, &s, NULL) == IFN_INFER_NOT_READY && !s);
    src.format_id = (ifn_infer_bytes){"synthetic", 9};
    src.directory = (ifn_infer_bytes){"zero", 4};
    IFN_CHECK(!ifn_api->model_plan(m, &src, &plan, NULL) && plan.owned_host_bytes);
    uint64_t model_bytes = plan.owned_host_bytes;
    IFN_CHECK(!ifn_conformance_inventory(m, src, &a));
    mc.allocator.context = &b;
    mc.max_owned_host_bytes = plan.owned_host_bytes - 1;
    IFN_CHECK(ifn_api->model_create(&mc, &other, NULL) == IFN_LIMIT && !other && !b.calls);
    mc.max_owned_host_bytes = 1048576;
    IFN_CHECK(!ifn_api->model_create(&mc, &other, NULL));
    IFN_CHECK(!ifn_api->model_load(m, &src, NULL));
    IFN_CHECK(!ifn_api->model_info(m, &mi, NULL) && mi.state == IFN_HANDLE_READY);
    src.directory = (ifn_infer_bytes){"one", 3};
    IFN_CHECK(ifn_api->model_load(m, &src, NULL) == IFN_INFER_INVALID_STATE);
    IFN_CHECK(!ifn_api->model_load(other, &src, NULL));
    a.fail = a.calls + 1;
    IFN_CHECK(ifn_api->session_create(m, &sc, &s, NULL) == IFN_OUT_OF_MEMORY && !s && a.live == 1);
    IFN_CHECK(!ifn_api->session_create(m, &sc, &s, NULL));
    IFN_CHECK(!ifn_api->session_create(other, &sc, &peer, NULL));
    IFN_CHECK(!ifn_api->session_plan(s, &plan, NULL) && plan.owned_host_bytes &&
              !plan.owned_device_bytes);
    IFN_CHECK(!ifn_conformance_plan(mc, sc, src, model_bytes, plan.owned_host_bytes));
    IFN_CHECK(ifn_api->model_close(&m, NULL) == IFN_BUSY && m);

    int32_t tokens[] = {262146, 6};
    in.kind = IFN_INPUT_TOKENS;
    in.tokens = tokens;
    in.token_count = 2;
    IFN_CHECK(!ifn_api->defaults(IFN_DEFAULT_REQUEST, &c, NULL));
    c.output_kind = IFN_OUTPUT_RAW_TOKENS;
    c.required_features = IFN_INFER_CAP_RAW_TOKEN_IO | IFN_INFER_CAP_PREFILL_PROGRESS;
    c.max_output_tokens = 6;
    ifn_infer_request *r = NULL;
    IFN_CHECK(ifn_api->request_create(s, &in, &c, &r, NULL) == IFN_INFER_NOT_READY && !r);
    a.fail = a.calls + 1;
    IFN_CHECK(ifn_api->session_prepare(s, NULL) == IFN_OUT_OF_MEMORY && a.live == 2);
    IFN_CHECK(!ifn_api->session_prepare(s, NULL));
    IFN_CHECK(!ifn_api->session_info(s, &si, NULL) && si.state == IFN_HANDLE_READY &&
              si.context_tokens == 8);
    IFN_CHECK(ifn_api->session_prepare(s, NULL) == IFN_INFER_INVALID_STATE);
    IFN_CHECK(ifn_api->session_prepare(peer, NULL) == IFN_BUSY && b.live == 2);
    const uint64_t prepared = ifn_synthetic_observe(s).owned;
    IFN_CHECK(prepared);
    IFN_CHECK(ifn_synthetic_check_admission(s, &in, &c));
    /* The vision placeholder is a normal token in this provider. */
    tokens[0] = 200054;
    IFN_CHECK(ifn_synthetic_check_admission(s, &in, &c));
    c.output_kind = IFN_OUTPUT_DISCARD;
    IFN_CHECK(!ifn_api->request_create(s, &in, &c, &r, NULL));
    IFN_CHECK(!ifn_api->request_run(r, NULL, NULL, NULL));
    ifn_infer_result_v1 discarded;
    IFN_INFER_INIT(discarded);
    IFN_CHECK(!ifn_api->request_result(r, &discarded, NULL) && discarded.generated_tokens == 6);
    IFN_CHECK(!ifn_api->request_close(&r, NULL));
    tokens[0] = 262146;
    c.output_kind = IFN_OUTPUT_RAW_TOKENS;
    const size_t baseline = a.live;
    for (size_t i = 1; i <= 2; ++i) {
        a.fail = a.calls + i;
        IFN_CHECK(ifn_api->request_create(s, &in, &c, &r, NULL) == IFN_OUT_OF_MEMORY && !r);
        IFN_CHECK(a.live == baseline && ifn_synthetic_observe(s).owned == prepared);
    }
    a.fail = 0;
    tokens[0] = 262147;
    IFN_CHECK(ifn_api->request_create(s, &in, &c, &r, NULL) == IFN_INVALID_ARGUMENT && !r);
    tokens[0] = -1;
    IFN_CHECK(ifn_api->request_create(s, &in, &c, &r, NULL) == IFN_INVALID_ARGUMENT && !r);
    tokens[0] = 262146;
    c.max_output_tokens = 7;
    IFN_CHECK(ifn_api->request_create(s, &in, &c, &r, NULL) == IFN_INFER_CONTEXT_LIMIT && !r);
    c.max_output_tokens = 6;
    c.output_kind = IFN_OUTPUT_TEXT;
    IFN_CHECK(ifn_api->request_create(s, &in, &c, &r, NULL) == IFN_UNSUPPORTED && !r);
    c.output_kind = IFN_OUTPUT_RAW_TOKENS;
    c.temperature = 1;
    IFN_CHECK(ifn_api->request_create(s, &in, &c, &r, NULL) == IFN_UNSUPPORTED && !r);
    c.temperature = 0;
    c.required_features |= IFN_INFER_CAP_SPECULATION;
    IFN_CHECK(ifn_api->request_create(s, &in, &c, &r, NULL) == IFN_UNSUPPORTED && !r);
    c.required_features &= ~IFN_INFER_CAP_SPECULATION;

    const struct {
        uint32_t action, limit, count, reason;
        ifn_status status;
    } cases[] = {{IFN_CALLBACK_CANCEL, 6, 1, IFN_FINISH_CANCELLED_V1, IFN_CANCELLED},
                 {IFN_CALLBACK_STOP, 6, 1, IFN_FINISH_CALLBACK_V1, IFN_OK},
                 {IFN_CALLBACK_CONTINUE, 2, 2, IFN_FINISH_OUTPUT_LIMIT_V1, IFN_OK},
                 {IFN_CALLBACK_CONTINUE, 6, 4, IFN_FINISH_EOS_V1, IFN_OK}};

    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; ++i) {
        c.max_output_tokens = cases[i].limit;
        IFN_CHECK(!ifn_api->request_create(s, &in, &c, &r, NULL));
        tokens[0] = 0;
        IFN_CHECK(ifn_api->session_close(&s, NULL) == IFN_BUSY);
        ifn_conformance_output out = {r, cases[i].action, 0, false, 3};
        IFN_CHECK(ifn_api->request_run(r, ifn_conformance_emit, &out, NULL) == cases[i].status);
        IFN_CHECK(ifn_api->request_run(r, ifn_conformance_emit, &out, NULL) ==
                  IFN_INFER_INVALID_STATE);
        IFN_CHECK(!out.invalid && out.seen == cases[i].count);
        ifn_infer_result_v1 result;
        IFN_INFER_INIT(result);
        IFN_CHECK(!ifn_api->request_result(r, &result, NULL));
        IFN_CHECK(result.status == cases[i].status && result.finish_reason == cases[i].reason &&
                  result.generated_tokens == cases[i].count && result.input_tokens == 2);
        uint32_t disposition;
        IFN_CHECK(!ifn_api->request_cancel(r, &disposition, NULL) &&
                  disposition == IFN_CANCEL_TOO_LATE);
        IFN_CHECK(!ifn_api->request_close(&r, NULL) && !r && a.live == baseline &&
                  ifn_synthetic_observe(s).owned == prepared);
        tokens[0] = 262146;
    }
    ifn_synthetic_stats stats = ifn_synthetic_observe(s);
    IFN_CHECK(stats.runs == 5 && stats.resets == 1);
    IFN_CHECK(!ifn_api->session_clear_cache(s, NULL) && ifn_synthetic_observe(s).resets == 2);

    /* A cancellation that wins before dispatch must never call the generator. */
    uint32_t disposition;
    IFN_CHECK(!ifn_api->request_create(s, &in, &c, &r, NULL));
    IFN_CHECK(!ifn_api->request_cancel(r, &disposition, NULL) &&
              disposition == IFN_CANCEL_ACCEPTED);
    ifn_conformance_output out = {r, IFN_CALLBACK_CONTINUE, 0, false, 3};
    IFN_CHECK(ifn_api->request_run(r, ifn_conformance_emit, &out, NULL) == IFN_CANCELLED &&
              !out.seen);
    IFN_CHECK(!ifn_api->request_close(&r, NULL));
    stats = ifn_synthetic_observe(s);
    IFN_CHECK(stats.runs == 5 && stats.resets == 3 && stats.owned == prepared);

    IFN_CHECK(!ifn_conformance_codec(s, &a, 262147, "CBA"));
    /* Failed reset poisons the owner. Its prepared sibling must seal without
     * touching the generator even when cancellation is already pending. */
    ifn_infer_request *sibling = NULL;
    IFN_CHECK(!ifn_api->request_create(s, &in, &c, &r, NULL));
    IFN_CHECK(!ifn_api->request_create(s, &in, &c, &sibling, NULL));
    IFN_CHECK(!ifn_api->request_cancel(sibling, &disposition, NULL) &&
              disposition == IFN_CANCEL_ACCEPTED);
    ifn_synthetic_fail_reset(s);
    ifn_infer_error_v1 error;
    IFN_INFER_INIT(error);
    out = (ifn_conformance_output){r, IFN_CALLBACK_CANCEL, 0, false, 3};
    IFN_CHECK(ifn_api->request_run(r, ifn_conformance_emit, &out, &error) == IFN_GPU_ERROR &&
              out.seen == 1 && !out.invalid && error.cleanup_status == IFN_GPU_ERROR &&
              (error.flags & IFN_INFER_ERR_CLEANUP_PENDING));
    IFN_CHECK(!ifn_api->session_info(s, &si, NULL) && si.state == IFN_HANDLE_POISONED);
    IFN_CHECK(!ifn_api->request_close(&r, NULL));
    IFN_CHECK(ifn_api->request_create(s, &in, &c, &r, NULL) == IFN_INFER_NOT_READY && !r);
    out.request = sibling;
    IFN_CHECK(ifn_api->request_run(sibling, ifn_conformance_emit, &out, &error) == IFN_GPU_ERROR &&
              (error.flags & IFN_INFER_ERR_SESSION_POISONED) && out.seen == 1);
    IFN_CHECK(!ifn_api->request_result(sibling, &discarded, NULL) &&
              discarded.status == IFN_GPU_ERROR && discarded.generated_tokens == 0 &&
              discarded.cancel_requested);
    IFN_CHECK(!ifn_api->request_close(&sibling, NULL) && ifn_synthetic_observe(s).runs == 9);

    ifn_synthetic_fail_close(s);
    ifn_infer_session *retained = s;
    IFN_CHECK(ifn_api->session_close(&s, &error) == IFN_GPU_ERROR && s == retained &&
              error.stage == IFN_STAGE_CLOSE);
    IFN_CHECK(ifn_api->model_close(&m, NULL) == IFN_BUSY && m && a.live == baseline);
    IFN_CHECK(ifn_api->session_prepare(peer, NULL) == IFN_BUSY && b.live == 2);
    IFN_CHECK(!ifn_api->session_close(&s, NULL) && !s);
    IFN_CHECK(!ifn_api->model_close(&m, NULL) && !m && !a.live);
    IFN_CHECK(!ifn_api->session_prepare(peer, NULL));
    IFN_CHECK(!ifn_api->request_create(peer, &in, &c, &r, NULL));
    /* Seed one changes this same prompt's first output from 3 to 9. */
    ifn_conformance_output next = {r, IFN_CALLBACK_CONTINUE, 0, false, 9};
    IFN_CHECK(!ifn_api->request_run(r, ifn_conformance_emit, &next, NULL));
    IFN_CHECK(!next.invalid && next.seen == 6 && out.seen == 1);
    IFN_CHECK(!ifn_api->request_close(&r, NULL));
    IFN_CHECK(ifn_synthetic_observe(peer).runs == 1 && !ifn_synthetic_observe(peer).resets);
    IFN_CHECK(!ifn_conformance_codec(peer, &b, 262148, "FEDCBA"));
    IFN_CHECK(!ifn_api->session_close(&peer, NULL) && !peer);
    IFN_CHECK(!ifn_api->model_close(&other, NULL) && !other && !b.live);

    /* Keep the first seed and vocabulary, changing only the input coefficient. */
    src.directory = (ifn_infer_bytes){"double", 6};
    IFN_CHECK(!ifn_api->model_create(&mc, &other, NULL));
    IFN_CHECK(!ifn_api->model_load(other, &src, NULL));
    IFN_CHECK(!ifn_api->session_create(other, &sc, &peer, NULL));
    IFN_CHECK(!ifn_api->session_prepare(peer, NULL));
    IFN_CHECK(!ifn_conformance_codec(peer, &b, 262147, "FEDCBA"));
    IFN_CHECK(!ifn_api->session_close(&peer, NULL) && !peer);
    IFN_CHECK(!ifn_api->model_close(&other, NULL) && !other && !b.live);
    puts("Synthetic provider: tensor roles, exact budgets, rollback, two vocabularies, text, "
         "stops, ownership, cancellation, EOS and close "
         "retry passed");
    return 0;
}
