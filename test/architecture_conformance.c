/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "infer_lifecycle.h"
#include "synthetic_executor.h"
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
} ifn_conformance_allocator;

static void *ifn_conformance_alloc(void *context, size_t bytes) {
    ifn_conformance_allocator *a = context;
    if (++a->calls == a->fail)
        return NULL;
    void *p = malloc(bytes);
    if (p)
        ++a->live;
    return p;
}

static void ifn_conformance_free(void *context, void *p) {
    ifn_conformance_allocator *a = context;
    --a->live;
    free(p);
}

static ifn_status ifn_conformance_session_close(ifn_infer_session *s, uint32_t previous) {
    (void)s;
    (void)previous;
    return IFN_OK;
}

static ifn_status ifn_conformance_model_close(ifn_infer_model *m) {
    (void)m;
    return IFN_OK;
}

typedef struct {
    ifn_infer_request *request;
    uint32_t action;
    size_t seen;
    bool invalid;
} ifn_conformance_output;

static uint32_t IFN_INFER_CALL ifn_conformance_emit(void *context, const ifn_infer_event_v1 *v) {
    ifn_conformance_output *out = context;
    ifn_infer_progress_v1 progress;
    IFN_INFER_INIT(progress);
    ifn_infer_request *borrowed = out->request;
    if (v->kind != IFN_EVENT_TOKENS || v->sequence != out->seen || v->token_count != 1 ||
        !v->tokens || out->seen >= 4 || v->tokens[0] != 3 - (int32_t)out->seen ||
        ifn_infer_request_progress(borrowed, &progress, NULL) ||
        progress.state != IFN_REQUEST_RUNNING || progress.prompt_tokens_processed != 2 ||
        progress.generated_tokens != out->seen + 1 ||
        ifn_infer_request_close(&borrowed, NULL) != IFN_BUSY || borrowed != out->request)
        out->invalid = true;
    ++out->seen;
    return out->action;
}

int main(void) {
    ifn_conformance_allocator a = {0};
    ifn_options options = IFN_OPTIONS_INIT;
    options.context = &a;
    options.allocate = ifn_conformance_alloc;
    options.release = ifn_conformance_free;
    ifn_infer_model_config_v1 mc;
    ifn_infer_session_config_v1 sc;
    ifn_infer_request_config_v1 c;
    ifn_infer_input_v1 in;
    IFN_INFER_INIT(mc);
    IFN_INFER_INIT(sc);
    IFN_INFER_INIT(c);
    IFN_INFER_INIT(in);
    mc.max_owned_host_bytes = sc.max_owned_host_bytes = 1048576;
    ifn_infer_model *m = NULL;
    ifn_infer_session *s = NULL;
    IFN_CHECK(!ifn_infer_allocate_model(&mc, &options, sizeof *m, &m));
    m->state = IFN_HANDLE_READY;
    IFN_CHECK(ifn_infer_lock(&m->busy));
    IFN_CHECK(!ifn_infer_attach_session_locked(m, &sc, sizeof *s, &s));
    s->config.context_tokens = 8;
    s->profile = "synthetic-countdown";
    s->state = IFN_HANDLE_READY;
    ifn_infer_unlock(&m->busy);
    IFN_CHECK(ifn_infer_release_model(&m, NULL, ifn_conformance_model_close) == IFN_BUSY);

    int32_t tokens[] = {262146, 6};
    in.kind = IFN_INPUT_TOKENS;
    in.tokens = tokens;
    in.token_count = 2;
    IFN_CHECK(!ifn_infer_defaults(IFN_DEFAULT_REQUEST, &c, NULL));
    c.output_kind = IFN_OUTPUT_RAW_TOKENS;
    c.required_features = IFN_INFER_CAP_RAW_TOKEN_IO | IFN_INFER_CAP_PREFILL_PROGRESS;
    c.max_output_tokens = 6;
    ifn_infer_request *r = NULL;
    IFN_CHECK(ifn_infer_request_create(s, &in, &c, &r, NULL) == IFN_INVALID_ARGUMENT && !r);
    /* The vision placeholder is a normal token in this provider. */
    tokens[0] = 200054;
    IFN_CHECK(ifn_infer_request_create(s, &in, &c, &r, NULL) == IFN_INVALID_ARGUMENT && !r);
    c.output_kind = IFN_OUTPUT_DISCARD;
    IFN_CHECK(!ifn_synthetic_create(s, &in, &c, &r));
    IFN_CHECK(!ifn_synthetic_run(r, NULL, NULL));
    ifn_infer_result_v1 discarded;
    IFN_INFER_INIT(discarded);
    IFN_CHECK(!ifn_infer_request_result(r, &discarded, NULL) && discarded.generated_tokens == 6);
    IFN_CHECK(!ifn_infer_request_close(&r, NULL));
    tokens[0] = 262146;
    c.output_kind = IFN_OUTPUT_RAW_TOKENS;
    IFN_CHECK(ifn_infer_request_create_tokens(s, &in, &c, 0, &r, NULL) == IFN_INVALID_ARGUMENT &&
              !r);
    IFN_CHECK(ifn_infer_request_create_tokens(s, &in, &c, UINT32_MAX, &r, NULL) ==
                  IFN_INVALID_ARGUMENT &&
              !r);
    const size_t baseline = a.live;
    for (size_t i = 1; i <= 2; ++i) {
        a.fail = a.calls + i;
        IFN_CHECK(ifn_synthetic_create(s, &in, &c, &r) == IFN_OUT_OF_MEMORY && !r);
        IFN_CHECK(a.live == baseline && !s->children && !atomic_load(&s->budget.live));
    }
    a.fail = 0;
    tokens[0] = 262147;
    IFN_CHECK(ifn_synthetic_create(s, &in, &c, &r) == IFN_INVALID_ARGUMENT && !r);
    tokens[0] = -1;
    IFN_CHECK(ifn_synthetic_create(s, &in, &c, &r) == IFN_INVALID_ARGUMENT && !r);
    tokens[0] = 262146;
    c.max_output_tokens = 7;
    IFN_CHECK(ifn_synthetic_create(s, &in, &c, &r) == IFN_INFER_CONTEXT_LIMIT && !r);
    c.max_output_tokens = 6;
    c.output_kind = IFN_OUTPUT_TEXT;
    IFN_CHECK(ifn_synthetic_create(s, &in, &c, &r) == IFN_UNSUPPORTED && !r);
    c.output_kind = IFN_OUTPUT_RAW_TOKENS;
    c.temperature = 1;
    IFN_CHECK(ifn_synthetic_create(s, &in, &c, &r) == IFN_UNSUPPORTED && !r);
    c.temperature = 0;
    c.required_features |= IFN_INFER_CAP_SPECULATION;
    IFN_CHECK(ifn_synthetic_create(s, &in, &c, &r) == IFN_UNSUPPORTED && !r);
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
        IFN_CHECK(!ifn_synthetic_create(s, &in, &c, &r));
        tokens[0] = 0;
        IFN_CHECK(ifn_infer_release_session(&s, NULL, ifn_conformance_session_close) == IFN_BUSY);
        ifn_conformance_output out = {r, cases[i].action, 0, false};
        IFN_CHECK(ifn_synthetic_run(r, ifn_conformance_emit, &out) == cases[i].status);
        IFN_CHECK(ifn_synthetic_run(r, ifn_conformance_emit, &out) == IFN_INFER_INVALID_STATE);
        IFN_CHECK(!out.invalid && out.seen == cases[i].count);
        ifn_infer_result_v1 result;
        IFN_INFER_INIT(result);
        IFN_CHECK(!ifn_infer_request_result(r, &result, NULL));
        IFN_CHECK(result.status == cases[i].status && result.finish_reason == cases[i].reason &&
                  result.generated_tokens == cases[i].count && result.input_tokens == 2);
        uint32_t disposition;
        IFN_CHECK(!ifn_infer_request_cancel(r, &disposition, NULL) &&
                  disposition == IFN_CANCEL_TOO_LATE);
        IFN_CHECK(!ifn_infer_request_close(&r, NULL) && !r && a.live == baseline &&
                  !atomic_load(&s->budget.live));
        tokens[0] = 262146;
    }
    IFN_CHECK(!ifn_infer_release_session(&s, NULL, ifn_conformance_session_close) && !s);
    IFN_CHECK(!ifn_infer_release_model(&m, NULL, ifn_conformance_model_close) && !m && !a.live);
    puts("Synthetic executor: vocabulary, ownership, progress, cancellation, EOS and reuse passed");
    return 0;
}
