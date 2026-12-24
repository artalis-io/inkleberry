/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "formal_infer_fixture.h"
extern atomic_uint ifn_infer_mock_close_fail, ifn_infer_mock_create_fail;
extern atomic_int ifn_infer_mock_pause, ifn_infer_mock_arrived, ifn_infer_mock_resume;
static const unsigned ifn_handle_states[] = {IFN_HANDLE_CREATED, IFN_HANDLE_READY,
                                             IFN_HANDLE_FAILED, IFN_HANDLE_CLOSING,
                                             IFN_HANDLE_POISONED};

static unsigned ifn_handle_state(unsigned state) {
    for (unsigned i = 0; i < 5; i++)
        if (state == ifn_handle_states[i])
            return i;
    return 99;
}

static unsigned ifn_handle_code(ifn_status status) {
    return status == IFN_OK                    ? 0
           : status == IFN_BUSY                ? 1
           : status == IFN_GPU_ERROR           ? 2
           : status == IFN_INFER_INVALID_STATE ? 3
                                               : 99;
}

static void ifn_handle_export(void) {
    printf("{\"model_domain\":[0,1,2,3,4,5,6,7],\"session_domain\":[");
    for (unsigned n = 0; n < 16; n++)
        printf("%s%u", n ? "," : "", n);
    printf("],\"request_domain\":[0,1,2,3],\"prepare_domain\":[");
    for (unsigned n = 0; n < 40; n++)
        printf("%s%u", n ? "," : "", n);
    printf("],\"model\":[");
    for (unsigned mask = 0; mask < 8; mask++) {
        ifn_infer_model *m = ifn_handle_model();
        m->children = !!(mask & 2);
        if (mask & 1)
            atomic_flag_test_and_set(&m->busy);
        atomic_store(&ifn_infer_mock_close_fail, !!(mask & 4));
        unsigned code = ifn_handle_code(ifn_handle_api->model_close(&m, NULL));
        printf("%s[%u,%u,%u]", mask ? "," : "", mask, code, m != NULL);
        atomic_store(&ifn_infer_mock_close_fail, 0);
        if (m) {
            atomic_flag_clear(&m->busy);
            m->children = 0;
            assert(!ifn_handle_api->model_close(&m, NULL));
        }
    }
    printf("],\"session\":[");
    for (unsigned mask = 0; mask < 16; mask++) {
        ifn_infer_model *m = ifn_handle_model();
        ifn_infer_session *s = ifn_handle_session(m, true);
        s->children = !!(mask & 2);
        if (mask & 1)
            atomic_flag_test_and_set(&s->busy);
        if (mask & 4)
            atomic_flag_test_and_set(&m->busy);
        atomic_store(&ifn_infer_mock_close_fail, !!(mask & 8));
        unsigned code = ifn_handle_code(ifn_handle_api->session_close(&s, NULL));
        printf("%s[%u,%u,%u,%u]", mask ? "," : "", mask, code, s != NULL, m->children);
        atomic_store(&ifn_infer_mock_close_fail, 0);
        atomic_flag_clear(&m->busy);
        if (s) {
            atomic_flag_clear(&s->busy);
            s->children = 0;
            assert(!ifn_handle_api->session_close(&s, NULL));
        }
        m->children = 0; /* dispose isolated mutant state after exporting the decision */
        assert(!ifn_handle_api->model_close(&m, NULL));
    }
    printf("],\"request\":[");
    for (unsigned mask = 0; mask < 4; mask++) {
        ifn_infer_model *m = ifn_handle_model();
        ifn_infer_session *s = ifn_handle_session(m, true);
        ifn_infer_request *r = ifn_handle_request(s);
        if (mask & 1)
            atomic_flag_test_and_set(&s->busy);
        atomic_store(&r->running, !!(mask & 2));
        unsigned code = ifn_handle_code(ifn_handle_api->request_close(&r, NULL));
        printf("%s[%u,%u,%u,%u]", mask ? "," : "", mask, code, r != NULL, s->children);
        atomic_flag_clear(&s->busy);
        if (r) {
            atomic_store(&r->running, false);
            assert(!ifn_handle_api->request_close(&r, NULL));
        }
        s->children = 0; /* no real requests remain, including in decision mutants */
        assert(!ifn_handle_api->session_close(&s, NULL));
        m->children = 0;
        assert(!ifn_handle_api->model_close(&m, NULL));
    }
    printf("],\"prepare\":[");
    for (unsigned mask = 0; mask < 40; mask++) {
        unsigned state = mask / 8, busy = mask / 4 % 2, fault = mask % 4;
        ifn_infer_model *m = ifn_handle_model();
        ifn_infer_session *s = ifn_handle_session(m, false);
        s->state = ifn_handle_states[state];
        if (busy)
            atomic_flag_test_and_set(&s->busy);
        atomic_store(&ifn_infer_mock_create_fail, fault);
        unsigned code = ifn_handle_code(ifn_handle_api->session_prepare(s, NULL));
        printf("%s[%u,%u,%u,%u,%u]", mask ? "," : "", mask, code, ifn_handle_state(s->state),
               ifn_infer_mini_lane(s)->native != NULL, m->children);
        atomic_store(&ifn_infer_mock_create_fail, 0);
        atomic_flag_clear(&s->busy);
        assert(!ifn_handle_api->session_close(&s, NULL));
        m->children = 0;
        assert(!ifn_handle_api->model_close(&m, NULL));
    }
    puts("]}");
}

static ifn_options ifn_handle_original;
static atomic_bool ifn_handle_alloc_arrived, ifn_handle_alloc_resume;

static void *ifn_handle_allocate(void *context, size_t bytes) {
    void *p = ifn_handle_original.allocate(context, bytes);
    atomic_store(&ifn_handle_alloc_arrived, true);
    while (!atomic_load(&ifn_handle_alloc_resume))
        ifn_test_yield();
    return p;
}

typedef struct {
    ifn_infer_model *model;
    ifn_infer_session *session;
    ifn_infer_session_config_v1 config;
} ifn_handle_birth;

static void *ifn_handle_birth_worker(void *p) {
    ifn_handle_birth *b = p;
    assert(!ifn_handle_api->session_create(b->model, &b->config, &b->session, NULL));
    return NULL;
}

static void ifn_handle_staging(void) {
    ifn_infer_model *m = ifn_handle_model();
    ifn_handle_birth b = {0};
    b.model = m;
    IFN_INFER_INIT(b.config);
    assert(!ifn_handle_api->defaults(IFN_DEFAULT_SESSION, &b.config, NULL));
    ifn_handle_original = m->allocator;
    m->allocator.allocate = ifn_handle_allocate;
    ifn_test_thread thread;
    assert(!ifn_test_thread_create(&thread, NULL, ifn_handle_birth_worker, &b));
    uint64_t deadline = ifn_infer_now() + UINT64_C(5000000000);
    while (!atomic_load(&ifn_handle_alloc_arrived) && ifn_infer_now() < deadline)
        ifn_test_yield();
    assert(atomic_load(&ifn_handle_alloc_arrived) && m->children == 0);
    assert(ifn_handle_api->model_close(&m, NULL) == IFN_BUSY && m);
    atomic_store(&ifn_handle_alloc_resume, true);
    assert(!ifn_test_thread_join(thread, NULL));
    m->allocator = ifn_handle_original;
    assert(b.session && m->children == 1);
    assert(!ifn_handle_api->session_close(&b.session, NULL) && !m->children);
    assert(!ifn_handle_api->model_close(&m, NULL));
}

static void ifn_handle_saturation(void) {
    ifn_infer_model *m = ifn_handle_model();
    ifn_infer_session_config_v1 sc;
    IFN_INFER_INIT(sc);
    assert(!ifn_handle_api->defaults(IFN_DEFAULT_SESSION, &sc, NULL));
    ifn_infer_session *s = NULL;
    m->children = UINT32_MAX;
    assert(ifn_handle_api->session_create(m, &sc, &s, NULL) == IFN_INFER_NOT_READY && !s);
    assert(m->children == UINT32_MAX);
    m->children = 0;
    s = ifn_handle_session(m, false);
    uint64_t budget = s->device_budget;
    s->device_budget = 0;
    assert(ifn_handle_api->session_prepare(s, NULL) == IFN_LIMIT &&
           s->state == IFN_HANDLE_CREATED && !ifn_infer_mini_lane(s)->native);
    s->device_budget = budget;
    assert(!ifn_handle_api->session_prepare(s, NULL));
    s->children = UINT32_MAX;
    ifn_infer_request *r = NULL;
    assert(ifn_handle_api->request_create(s, NULL, NULL, &r, NULL) == IFN_INFER_NOT_READY && !r);
    assert(s->children == UINT32_MAX);
    s->children = 0;
    r = ifn_handle_request(s);
    ifn_infer_request *other = ifn_handle_request(s);
    assert(s->children == 2);
    assert(!ifn_handle_api->request_close(&r, NULL) && s->children == 1);
    assert(ifn_handle_api->session_close(&s, NULL) == IFN_BUSY && s);
    assert(!ifn_handle_api->request_close(&other, NULL) && !s->children);
    assert(!ifn_handle_api->session_close(&s, NULL));
    assert(!ifn_handle_api->model_close(&m, NULL));
}

static void ifn_handle_prepare_retry(void) {
    for (unsigned fault = 1; fault <= 3; fault++) {
        ifn_infer_model *m = ifn_handle_model();
        ifn_infer_session *s = ifn_handle_session(m, false);
        atomic_store(&ifn_infer_mock_create_fail, fault);
        assert(ifn_handle_api->session_prepare(s, NULL) == (fault == 1 ? IFN_BUSY : IFN_GPU_ERROR));
        assert(m->children == 1 && (ifn_infer_mini_lane(s)->native != NULL) == (fault == 3));
        atomic_store(&ifn_infer_mock_create_fail, 0);
        if (fault == 1) {
            assert(s->state == IFN_HANDLE_CREATED);
            assert(!ifn_handle_api->session_prepare(s, NULL) && s->state == IFN_HANDLE_READY);
        } else {
            assert(s->state == IFN_HANDLE_FAILED);
            assert(ifn_handle_api->session_prepare(s, NULL) == IFN_INFER_INVALID_STATE);
            ifn_infer_request *r = NULL;
            assert(ifn_handle_request_status(s, &r) == IFN_INFER_NOT_READY && !r);
        }
        assert(!ifn_handle_api->session_close(&s, NULL) && !s && !m->children);
        assert(!ifn_handle_api->model_close(&m, NULL));
    }
}

static void *ifn_handle_worker(void *p) {
    assert(!ifn_handle_api->request_run(p, NULL, NULL, NULL));
    return NULL;
}

static void ifn_handle_composition(void) {
    ifn_infer_model *m = ifn_handle_model();
    ifn_infer_session *s = ifn_handle_session(m, true);
    ifn_infer_request *r = ifn_handle_request(s);
    assert(m->children == 1 && s->children == 1);
    atomic_store(&ifn_infer_mock_pause, 1);
    atomic_store(&ifn_infer_mock_arrived, 0);
    atomic_store(&ifn_infer_mock_resume, 0);
    ifn_test_thread thread;
    assert(!ifn_test_thread_create(&thread, NULL, ifn_handle_worker, r));
    uint64_t deadline = ifn_infer_now() + UINT64_C(5000000000);
    while (!atomic_load(&ifn_infer_mock_arrived) && ifn_infer_now() < deadline)
        ifn_test_yield();
    assert(atomic_load(&ifn_infer_mock_arrived));
    assert(ifn_handle_api->model_close(&m, NULL) == IFN_BUSY && m);
    assert(ifn_handle_api->session_close(&s, NULL) == IFN_BUSY && s);
    assert(ifn_handle_api->request_close(&r, NULL) == IFN_BUSY && r);
    atomic_store(&ifn_infer_mock_resume, 1);
    assert(!ifn_test_thread_join(thread, NULL));
    atomic_store(&ifn_infer_mock_pause, 0);
    assert(!ifn_handle_api->request_close(&r, NULL) && !r && !s->children);
    atomic_store(&ifn_infer_mock_close_fail, 1);
    assert(ifn_handle_api->session_close(&s, NULL) == IFN_GPU_ERROR && s && m->children == 1);
    assert(s->state == IFN_HANDLE_CLOSING);
    ifn_infer_request *rejected = NULL;
    assert(ifn_handle_request_status(s, &rejected) == IFN_INFER_NOT_READY && !rejected);
    assert(ifn_handle_api->model_close(&m, NULL) == IFN_BUSY && m);
    atomic_store(&ifn_infer_mock_close_fail, 0);
    assert(!ifn_handle_api->session_close(&s, NULL) && !s && !m->children);
    atomic_store(&ifn_infer_mock_close_fail, 1);
    assert(ifn_handle_api->model_close(&m, NULL) == IFN_GPU_ERROR && m &&
           m->state == IFN_HANDLE_CLOSING);
    assert(ifn_handle_session_status(m, &s) == IFN_INFER_NOT_READY && !s);
    atomic_store(&ifn_infer_mock_close_fail, 0);
    assert(!ifn_handle_api->model_close(&m, NULL) && !m);
    assert(!ifn_handle_api->model_close(&m, NULL) && !ifn_handle_api->session_close(&s, NULL) &&
           !ifn_handle_api->request_close(&r, NULL));
}

int main(int argc, char **argv) {
    ifn_handle_init();
    if (argc > 1 && !strcmp(argv[1], "--export"))
        ifn_handle_export();
    else {
        ifn_handle_staging();
        ifn_handle_saturation();
        ifn_handle_prepare_retry();
        ifn_handle_composition();
        puts("handles: parent charges, concurrent BUSY, failed close retention and ordered retry "
             "passed");
    }
    return 0;
}
