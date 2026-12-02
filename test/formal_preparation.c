/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Real serving core + public inference facade. Only native execution is mocked. */
#include "formal_infer_fixture.h"
#include "../src/serving/core.c"

typedef struct ifn_prepare_test ifn_prepare_test;

typedef struct {
    ifn_prepare_test *test;
    ifn_infer_input_v1 input;
    ifn_infer_request_config_v1 config;
    int32_t tokens[2];
} ifn_prepare_owner;

struct ifn_prepare_test {
    ifn_serving *core;
    ifn_infer_model *model;
    ifn_infer_session *session;
    ifn_infer_api_v1 api;
    ifn_serving_id id;
    ifn_prepare_owner *owner;
    atomic_uint_fast64_t now;
    atomic_bool arrived, resume;
    unsigned mask, prepares, creates, runs, closes, bad, releases, allocations, jobs;
    bool prepared, pause, close_fail;
};

static ifn_prepare_test *ifn_prepare_current;

static void *ifn_prepare_alloc(void *context, size_t bytes) {
    ifn_prepare_test *t = context;
    void *p = malloc(bytes);
    if (p)
        t->allocations++;
    return p;
}

static void ifn_prepare_free(void *context, void *p) {
    ifn_prepare_test *t = context;
    if (p) {
        assert(t->allocations);
        t->allocations--;
        free(p);
    }
}

static uint64_t ifn_prepare_now(void *context) {
    return atomic_load(&((ifn_prepare_test *)context)->now);
}

static int ifn_prepare_notify(void *context) {
    (void)context;
    return 0;
}

static void ifn_prepare_release(void *context, void *p) {
    assert(context == p);
    ifn_prepare_owner *owner = p;
    owner->test->releases++;
    owner->test->owner = NULL;
    free(owner);
}

static ifn_status ifn_prepare_materialize(void *context, ifn_infer_error_v1 *e) {
    ifn_prepare_owner *o = context;
    ifn_prepare_test *t = o->test;
    t->prepares++;
    if (t->pause) {
        atomic_store(&t->arrived, true);
        uint64_t deadline = ifn_infer_now() + UINT64_C(5000000000);
        while (!atomic_load(&t->resume) && ifn_infer_now() < deadline)
            ifn_test_yield();
        assert(atomic_load(&t->resume));
    }
    if (t->mask & 4)
        atomic_store(&t->now, 10000);
    if (t->mask & 2) {
        e->status = IFN_LIMIT;
        return IFN_LIMIT;
    }
    o->tokens[0] = 65;
    o->tokens[1] = 66;
    o->input.tokens = o->tokens;
    o->input.token_count = 2;
    t->prepared = true;
    return IFN_OK;
}

static ifn_status ifn_prepare_create(ifn_infer_session *s, const ifn_infer_input_v1 *input,
                                     const ifn_infer_request_config_v1 *c, ifn_infer_request **out,
                                     ifn_infer_error_v1 *e) {
    ifn_prepare_test *t = ifn_prepare_current;
    t->creates++;
    if (!t->prepared)
        t->bad++;
    unsigned outcome = t->mask / 8;
    *out = NULL;
    if (outcome == 1) {
        e->status = IFN_LIMIT;
        return IFN_LIMIT;
    }
    if (outcome == 2)
        return IFN_OK; /* intentionally malformed adapter */
    ifn_status status = ifn_handle_api->request_create(s, input, c, out, e);
    if (!status && outcome == 3) {
        e->status = IFN_LIMIT;
        return IFN_LIMIT;
    }
    return status;
}

static ifn_status ifn_prepare_run(ifn_infer_request *r, ifn_infer_emit_fn emit, void *context,
                                  ifn_infer_error_v1 *e) {
    ifn_prepare_test *t = ifn_prepare_current;
    t->runs++;
    ifn_serving_job *j = &t->core->jobs[t->id.slot];
    pthread_mutex_lock(&j->gate);
    if (j->published != r || !t->prepared || t->mask / 8)
        t->bad++;
    pthread_mutex_unlock(&j->gate);
    return ifn_handle_api->request_run(r, emit, context, e);
}

static ifn_status ifn_prepare_close(ifn_infer_request **r, ifn_infer_error_v1 *e) {
    ifn_prepare_test *t = ifn_prepare_current;
    t->closes++;
    if (t->close_fail) {
        t->close_fail = false;
        return IFN_BUSY;
    }
    return ifn_handle_api->request_close(r, e);
}

static void ifn_prepare_admit(ifn_prepare_test *t) {
    t->prepared = false;
    ifn_prepare_owner *o = calloc(1, sizeof *o);
    assert(o);
    t->owner = o;
    o->test = t;
    IFN_INFER_INIT(o->input);
    o->input.kind = IFN_INPUT_TOKENS;
    IFN_INFER_INIT(o->config);
    assert(!ifn_handle_api->defaults(IFN_DEFAULT_REQUEST, &o->config, NULL));
    o->config.output_kind = IFN_OUTPUT_RAW_TOKENS;
    o->config.max_event_bytes = 8;
    o->config.max_output_tokens = 4;
    ifn_serving_envelope envelope = {&o->input,
                                     &o->config,
                                     o,
                                     ifn_prepare_release,
                                     sizeof *o,
                                     {"alice", 5},
                                     atomic_load(&t->now) + 9000,
                                     ifn_prepare_materialize};
    assert(ifn_serving_submit(t->core, &envelope, &t->id) == IFN_SERVING_OK);
    ifn_serving_id dispatched;
    assert(ifn_serving_dispatch(t->core, &dispatched) == IFN_SERVING_OK);
    assert(dispatched.generation == t->id.generation);
    t->jobs++;
    if (t->mask & 1)
        assert(ifn_serving_cancel(t->core, t->id, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
               IFN_SERVING_OK);
}

static void ifn_prepare_start(ifn_prepare_test *t, unsigned mask) {
    memset(t, 0, sizeof *t);
    atomic_init(&t->now, 1000);
    atomic_init(&t->arrived, false);
    atomic_init(&t->resume, false);
    t->mask = mask;
    ifn_prepare_current = t;
    t->model = ifn_handle_model();
    t->session = ifn_handle_session(t->model, true);
    t->api = *ifn_handle_api;
    t->api.request_create = ifn_prepare_create;
    t->api.request_run = ifn_prepare_run;
    t->api.request_close = ifn_prepare_close;
    ifn_serving_config c = {0};
    c.struct_size = sizeof c;
    c.retained = c.queued = c.per_principal = 1;
    c.ring_slots = 8;
    c.event_bytes = 8;
    c.max_envelope_bytes = 4096;
    c.queue_wait_ns = 100;
    c.allocator = (ifn_infer_allocator){t, ifn_prepare_alloc, ifn_prepare_free};
    c.now_ns = ifn_prepare_now;
    c.notify = ifn_prepare_notify;
    c.context = t;
    assert(ifn_serving_create(&c, &t->core) == IFN_SERVING_OK);
    assert(ifn_serving_worker_bind(t->core, &t->api, t->model, t->session) == IFN_SERVING_OK);
    ifn_prepare_admit(t);
}

static void ifn_prepare_end(ifn_prepare_test *t) {
    assert(!t->session->children);
    assert(ifn_serving_retire(t->core, t->id) == IFN_SERVING_OK);
    ifn_serving_poll(t->core);
    assert(t->releases == t->jobs && !t->owner);
    assert(ifn_serving_worker_unbind(t->core) == IFN_SERVING_OK);
    (void)ifn_serving_ack(t->core);
    ifn_serving_metrics m;
    assert(ifn_serving_metrics_get(t->core, &m) == IFN_SERVING_OK);
    assert(!m.queued && !m.retained && !m.active && m.admitted == t->jobs && m.retired == t->jobs);
    assert(ifn_serving_destroy(&t->core) == IFN_SERVING_OK && !t->allocations);
    assert(!ifn_handle_api->session_close(&t->session, NULL));
    assert(!ifn_handle_api->model_close(&t->model, NULL));
}

static unsigned ifn_prepare_reason(unsigned reason) {
    return reason == IFN_SERVING_REASON_NONE       ? 0
           : reason == IFN_SERVING_REASON_CANCEL   ? 1
           : reason == IFN_SERVING_REASON_DEADLINE ? 2
           : reason == IFN_SERVING_REASON_REJECTED ? 3
           : reason == IFN_SERVING_REASON_PROVIDER ? 4
           : reason == IFN_SERVING_REASON_SHUTDOWN ? 5
                                                   : 99;
}

static void ifn_prepare_export(void) {
    printf("{\"domain\":[");
    for (unsigned n = 0; n < 32; n++)
        printf("%s%u", n ? "," : "", n);
    printf("],\"rows\":[");
    for (unsigned n = 0; n < 32; n++) {
        ifn_prepare_test t;
        ifn_prepare_start(&t, n);
        assert(ifn_serving_worker_step(t.core) == IFN_SERVING_OK);
        ifn_serving_result r;
        assert(ifn_serving_result_get(t.core, t.id, &r) == IFN_SERVING_OK && r.cleanup_complete);
        printf("%s[%u,%u,%u,%u,%u,%u,%u,%u]", n ? "," : "", n, t.prepares, t.creates, t.runs,
               t.closes, t.bad, ifn_prepare_reason(r.reason), (unsigned)ifn_serving_ready(t.core));
        ifn_prepare_end(&t);
    }
    puts("]}");
}

static void *ifn_prepare_worker(void *p) {
    ifn_prepare_test *t = p;
    assert(ifn_serving_worker_step(t->core) == IFN_SERVING_OK);
    return NULL;
}

static void ifn_prepare_interruptions(void) {
    for (unsigned mode = 0; mode < 3; mode++) {
        ifn_prepare_test t;
        ifn_prepare_start(&t, 0);
        t.pause = true;
        ifn_test_thread thread;
        assert(!ifn_test_thread_create(&thread, NULL, ifn_prepare_worker, &t));
        uint64_t deadline = ifn_infer_now() + UINT64_C(5000000000);
        while (!atomic_load(&t.arrived) && ifn_infer_now() < deadline)
            ifn_test_yield();
        assert(atomic_load(&t.arrived) && t.owner && !t.releases);
        if (mode == 0)
            assert(ifn_serving_cancel(t.core, t.id, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
                   IFN_SERVING_OK);
        if (mode == 1) {
            atomic_store(&t.now, 10000);
            ifn_serving_tick(t.core);
        }
        if (mode == 2)
            ifn_serving_shutdown(t.core);
        atomic_store(&t.resume, true);
        assert(!ifn_test_thread_join(thread, NULL));
        assert(!t.creates && !t.runs && !t.closes && !t.bad && !t.releases);
        ifn_serving_result r;
        assert(ifn_serving_result_get(t.core, t.id, &r) == IFN_SERVING_OK && r.cleanup_complete);
        assert(ifn_prepare_reason(r.reason) == (mode == 0 ? 1u : mode == 1 ? 2u : 5u));
        if (mode < 2) {
            assert(ifn_serving_retire(t.core, t.id) == IFN_SERVING_OK && t.releases == 1);
            t.pause = false;
            t.mask = 0;
            ifn_prepare_admit(&t);
            assert(ifn_serving_worker_step(t.core) == IFN_SERVING_OK);
            assert(t.creates == 1 && t.runs == 1 && !t.bad);
        }
        ifn_prepare_end(&t);
    }
}

static void ifn_prepare_rejection_recovery(void) {
    const unsigned masks[] = {2, 8};
    for (unsigned n = 0; n < 2; n++) {
        ifn_prepare_test t;
        ifn_prepare_start(&t, masks[n]);
        assert(ifn_serving_worker_step(t.core) == IFN_SERVING_OK && ifn_serving_ready(t.core));
        assert(ifn_serving_retire(t.core, t.id) == IFN_SERVING_OK && t.releases == 1);
        t.mask = 0;
        ifn_prepare_admit(&t);
        assert(ifn_serving_worker_step(t.core) == IFN_SERVING_OK && t.runs == 1 && !t.bad);
        ifn_prepare_end(&t);
    }
}

static void ifn_prepare_retained_close(void) {
    ifn_prepare_test t;
    ifn_prepare_start(&t, 0);
    t.close_fail = true;
    assert(ifn_serving_worker_step(t.core) == IFN_SERVING_PROVIDER_ERROR);
    ifn_serving_result r;
    assert(ifn_serving_result_get(t.core, t.id, &r) == IFN_SERVING_OK && !r.cleanup_complete);
    assert(t.session->children == 1 && !t.releases && t.owner);
    assert(ifn_serving_retire(t.core, t.id) == IFN_SERVING_OK && !t.releases);
    assert(ifn_serving_worker_unbind(t.core) == IFN_SERVING_BUSY);
    assert(ifn_serving_worker_step(t.core) == IFN_SERVING_OK);
    assert(t.closes == 2 && !t.session->children);
    ifn_serving_poll(t.core);
    assert(t.releases == 1 && !t.owner);
    /* Already detached/retired: complete the normal owner-independent teardown. */
    assert(ifn_serving_worker_unbind(t.core) == IFN_SERVING_OK);
    (void)ifn_serving_ack(t.core);
    assert(ifn_serving_destroy(&t.core) == IFN_SERVING_OK && !t.allocations);
    assert(!ifn_handle_api->session_close(&t.session, NULL));
    assert(!ifn_handle_api->model_close(&t.model, NULL));
}

static ifn_options ifn_prepare_original;
static unsigned ifn_prepare_attempt, ifn_prepare_fail_at;

static void *ifn_prepare_fault_alloc(void *context, size_t bytes) {
    if (++ifn_prepare_attempt == ifn_prepare_fail_at)
        return NULL;
    return ifn_prepare_original.allocate(context, bytes);
}

static void ifn_prepare_copied_input(void) {
    ifn_infer_model *m = ifn_handle_model();
    ifn_infer_session *s = ifn_handle_session(m, true);
    ifn_prepare_original = s->allocator;
    s->allocator.allocate = ifn_prepare_fault_alloc;
    bool success = false;
    for (unsigned fail = 1; fail < 8 && !success; fail++) {
        ifn_infer_input_v1 input;
        ifn_infer_request_config_v1 c;
        IFN_INFER_INIT(input);
        IFN_INFER_INIT(c);
        assert(!ifn_handle_api->defaults(IFN_DEFAULT_REQUEST, &c, NULL));
        c.output_kind = IFN_OUTPUT_DISCARD;
        c.max_output_tokens = 4;
        int32_t tokens[] = {65, 66};
        input.kind = IFN_INPUT_TOKENS;
        input.tokens = tokens;
        input.token_count = 2;
        ifn_prepare_attempt = 0;
        ifn_prepare_fail_at = fail;
        uint64_t live = atomic_load(&s->budget.live);
        ifn_infer_request *r = NULL;
        ifn_status status = ifn_handle_api->request_create(s, &input, &c, &r, NULL);
        if (status) {
            assert(status == IFN_OUT_OF_MEMORY && !r && !s->children);
        } else {
            assert(fail >= 3 && r && s->children == 1 && r->tokens != tokens);
            tokens[0] = 99;
            assert(r->tokens[0] == 65 && r->tokens[1] == 66);
            ifn_prepare_fail_at = 0;
            assert(!ifn_handle_api->request_run(r, NULL, NULL, NULL));
            assert(!ifn_handle_api->request_close(&r, NULL) && !s->children);
            success = true;
        }
        assert(atomic_load(&s->budget.live) == live);
    }
    assert(success);
    s->allocator = ifn_prepare_original;
    assert(!ifn_handle_api->session_close(&s, NULL));
    assert(!ifn_handle_api->model_close(&m, NULL));
}

int main(int argc, char **argv) {
    ifn_handle_init();
    if (argc > 1 && !strcmp(argv[1], "--export"))
        ifn_prepare_export();
    else {
        ifn_prepare_interruptions();
        ifn_prepare_rejection_recovery();
        ifn_prepare_retained_close();
        ifn_prepare_copied_input();
        puts("preparation: real core/facade handoff, interruption, retained cleanup and copied "
             "input passed");
    }
    return 0;
}
