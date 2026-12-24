/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Real provider scope policy and public ABI, native execution mocked. */
#include "infer_mini.h"
#include "platform.h"
#include <assert.h>
#include <stdio.h>
#include "../src/infer/infer_request.c"
extern atomic_uint ifn_infer_mock_prefix_fail, ifn_infer_mock_disables, ifn_infer_mock_enables,
    ifn_infer_mock_fail, ifn_infer_mock_calls;
extern atomic_int ifn_infer_mock_pause, ifn_infer_mock_arrived, ifn_infer_mock_resume;
static const unsigned char *ifn_prefix_scopes[] = {
    (const unsigned char *)"", (const unsigned char *)"a", (const unsigned char *)"b",
    (const unsigned char *)"a\0b"};
static const size_t ifn_prefix_lengths[] = {0, 1, 1, 3};
static const ifn_infer_api_v1 *ifn_prefix_api;

static unsigned ifn_prefix_owner(ifn_infer_session *s) {
    for (unsigned i = 0; i < 4; i++)
        if (ifn_infer_mini_lane(s)->cache_scope_bytes == ifn_prefix_lengths[i] &&
            !memcmp(ifn_infer_mini_lane(s)->cache_scope, ifn_prefix_scopes[i],
                    ifn_infer_mini_lane(s)->cache_scope_bytes))
            return i;
    return 99;
}

static void ifn_prefix_export(void) {
    printf("{\"scope_domain\":[0,1,2,3],\"fault_domain\":[0,1,2],\"rows\":[");
    for (unsigned old = 0; old < 4; old++)
        for (unsigned scope = 0; scope < 4; scope++)
            for (unsigned fault = 0; fault < 3; fault++) {
                ifn_infer_mini_session s = {0};
                ifn_infer_inkling_request r = {0};
                r.base.session = &s.base;
                s.cache_scope_bytes = ifn_prefix_lengths[old];
                memcpy(s.cache_scope, ifn_prefix_scopes[old], s.cache_scope_bytes);
                r.scope_bytes = ifn_prefix_lengths[scope];
                memcpy(r.scope, ifn_prefix_scopes[scope], r.scope_bytes);
                atomic_store(&ifn_infer_mock_prefix_fail, fault);
                atomic_store(&ifn_infer_mock_enables, 0);
                atomic_store(&ifn_infer_mock_disables, 0);
                ifn_status status = ifn_infer_request_local_scope_begin(&r.base);
                printf("%s[%u,%u,%u,%u,%u,%u,%u]", old || scope || fault ? "," : "", old, scope,
                       fault, status != IFN_OK, atomic_load(&ifn_infer_mock_disables),
                       atomic_load(&ifn_infer_mock_enables), ifn_prefix_owner(&s.base));
            }
    puts("]}");
    atomic_store(&ifn_infer_mock_prefix_fail, 0);
}

static ifn_infer_request *ifn_prefix_request(ifn_infer_session *s, unsigned scope) {
    ifn_infer_request_config_v1 rc;
    IFN_INFER_INIT(rc);
    assert(!ifn_prefix_api->defaults(IFN_DEFAULT_REQUEST, &rc, NULL));
    rc.output_kind = IFN_OUTPUT_DISCARD;
    rc.max_output_tokens = 4;
    rc.cache_scope = (ifn_infer_bytes){ifn_prefix_scopes[scope], ifn_prefix_lengths[scope]};
    ifn_infer_input_v1 input;
    IFN_INFER_INIT(input);
    int32_t tokens[] = {65, 66};
    input.kind = IFN_INPUT_TOKENS;
    input.tokens = tokens;
    input.token_count = 2;
    ifn_infer_request *r = NULL;
    assert(!ifn_prefix_api->request_create(s, &input, &rc, &r, NULL));
    return r;
}

static void ifn_prefix_fixture(ifn_infer_model **m, ifn_infer_session **s) {
    ifn_infer_model_config_v1 mc;
    ifn_infer_session_config_v1 sc;
    IFN_INFER_INIT(mc);
    IFN_INFER_INIT(sc);
    assert(!ifn_prefix_api->defaults(IFN_DEFAULT_MODEL, &mc, NULL));
    assert(!ifn_prefix_api->defaults(IFN_DEFAULT_SESSION, &sc, NULL));
    assert(!ifn_prefix_api->model_create(&mc, m, NULL));
    /* Isolated mock bootstrap, not evidence for artifact loading or GPU readiness. */
    assert(!ifn_gpu_weights_create(&ifn_infer_mini_owner((*m))->weights_config, &(*m)->allocator,
                                   &ifn_infer_mini_owner((*m))->weights));
    (*m)->state = IFN_HANDLE_READY;
    assert(!ifn_prefix_api->session_create(*m, &sc, s, NULL));
    assert(!ifn_prefix_api->session_prepare(*s, NULL));
}

static void ifn_prefix_run(ifn_infer_session *s, unsigned scope) {
    ifn_infer_request *r = ifn_prefix_request(s, scope);
    assert(!ifn_prefix_api->request_run(r, NULL, NULL, NULL));
    assert(ifn_prefix_owner(s) == scope);
    assert(!ifn_prefix_api->request_close(&r, NULL));
}

static void *ifn_prefix_worker(void *p) {
    ifn_status status = ifn_prefix_api->request_run(p, NULL, NULL, NULL);
    assert(status == IFN_CANCELLED);
    return NULL;
}

static void ifn_prefix_lease(void) {
    ifn_infer_model *m = NULL;
    ifn_infer_session *s = NULL;
    ifn_prefix_fixture(&m, &s);
    ifn_prefix_run(s, 1);
    ifn_infer_request *r = ifn_prefix_request(s, 1);
    atomic_store(&ifn_infer_mock_pause, 1);
    atomic_store(&ifn_infer_mock_arrived, 0);
    atomic_store(&ifn_infer_mock_resume, 0);
    ifn_test_thread thread;
    assert(!ifn_test_thread_create(&thread, NULL, ifn_prefix_worker, r));
    uint64_t deadline = ifn_infer_now() + UINT64_C(5000000000);
    while (!atomic_load(&ifn_infer_mock_arrived) && ifn_infer_now() < deadline)
        ifn_test_yield();
    assert(atomic_load(&ifn_infer_mock_arrived));
    assert(ifn_prefix_api->session_clear_cache(s, NULL) == IFN_BUSY);
    ifn_infer_request *other = NULL;
    ifn_infer_request_config_v1 rc;
    ifn_infer_input_v1 input;
    IFN_INFER_INIT(rc);
    IFN_INFER_INIT(input);
    assert(ifn_prefix_api->request_create(s, &input, &rc, &other, NULL) == IFN_BUSY && !other);
    uint32_t disposition;
    assert(!ifn_prefix_api->request_cancel(r, &disposition, NULL));
    assert(disposition == IFN_CANCEL_ACCEPTED);
    atomic_store(&ifn_infer_mock_resume, 1);
    assert(!ifn_test_thread_join(thread, NULL));
    assert(!ifn_infer_mini_lane(s)->cache_scope_bytes);
    assert(!ifn_prefix_api->request_close(&r, NULL));
    atomic_store(&ifn_infer_mock_pause, 0);
    ifn_prefix_run(s, 2);
    atomic_store(&ifn_infer_mock_prefix_fail, 1);
    assert(ifn_prefix_api->session_clear_cache(s, NULL) == IFN_GPU_ERROR);
    assert(ifn_prefix_owner(s) == 2); /* failed clear does not publish success */
    atomic_store(&ifn_infer_mock_prefix_fail, 0);
    assert(!ifn_prefix_api->session_clear_cache(s, NULL));
    assert(!ifn_infer_mini_lane(s)->cache_scope_bytes);
    assert(!ifn_prefix_api->session_close(&s, NULL));
    assert(!ifn_prefix_api->model_close(&m, NULL));
}

static void ifn_prefix_scenarios(void) {
    for (unsigned fault = 0; fault < 5; fault++) {
        ifn_infer_model *m = NULL;
        ifn_infer_session *s = NULL;
        ifn_prefix_fixture(&m, &s);
        ifn_prefix_run(s, 1);
        unsigned before = atomic_load(&ifn_infer_mock_disables);
        ifn_prefix_run(s, 1);
        assert(atomic_load(&ifn_infer_mock_disables) == before);
        ifn_prefix_run(s, 3); /* different length and embedded zero */
        ifn_prefix_run(s, 0);
        ifn_prefix_run(s, 1);
        ifn_infer_request *r = ifn_prefix_request(s, 2);
        unsigned calls = atomic_load(&ifn_infer_mock_calls);
        if (fault == 0) {
            uint32_t disposition;
            assert(!ifn_prefix_api->request_cancel(r, &disposition, NULL));
            assert(disposition == IFN_CANCEL_ACCEPTED);
        } else {
            atomic_store(&ifn_infer_mock_prefix_fail, fault == 4 ? 0 : fault == 2 ? 2 : 1);
            if (fault >= 3)
                atomic_store(&ifn_infer_mock_fail, fault == 4 ? 1 : 2); /* failed reset poisons */
        }
        ifn_infer_error_v1 error;
        IFN_INFER_INIT(error);
        ifn_status status = ifn_prefix_api->request_run(r, NULL, NULL, &error);
        assert(status == (fault ? IFN_GPU_ERROR : IFN_CANCELLED));
        assert(atomic_load(&ifn_infer_mock_calls) == calls + (fault == 4));
        assert(fault == 4 || !ifn_infer_mini_lane(s)->cache_scope_bytes);
        ifn_infer_result_v1 result;
        IFN_INFER_INIT(result);
        assert(!ifn_prefix_api->request_result(r, &result, NULL));
        assert(!!(error.flags & IFN_INFER_ERR_SESSION_POISONED) == (fault >= 3));
        assert(!ifn_prefix_api->request_close(&r, NULL));
        atomic_store(&ifn_infer_mock_prefix_fail, 0);
        atomic_store(&ifn_infer_mock_fail, 0);
        if (fault < 3) {
            ifn_prefix_run(s, 2);
            assert(!ifn_prefix_api->session_clear_cache(s, NULL));
            assert(!ifn_infer_mini_lane(s)->cache_scope_bytes);
        } else
            assert(s->state == IFN_HANDLE_POISONED);
        assert(!ifn_prefix_api->session_close(&s, NULL));
        assert(!ifn_prefix_api->model_close(&m, NULL));
    }
}

int main(int argc, char **argv) {
    const void *api = NULL;
    assert(!ifn_infer_get_api(1, 1, &api));
    ifn_prefix_api = api;
    if (argc > 1 && !strcmp(argv[1], "--export"))
        ifn_prefix_export();
    else {
        ifn_prefix_scenarios();
        ifn_prefix_lease();
        puts("prefix: scope copying, failure invalidation, pre-cancel, reset poisoning and "
             "recovery passed");
    }
    return 0;
}
