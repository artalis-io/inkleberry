/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Execute the composition root's actual worker with a public-ABI double.
 * No CUDA or model-quality claims. Failure dispositions are exported, not asserted
 * here, so compiled mutants must execute before the independent oracle rejects. */
#define dlclose ifn_startup_dlclose
#define main ifn_startup_cli_main
#include "../apps/serve/serve.c"
#undef main
#undef dlclose
extern int dlclose(void *);

int ifn_startup_dlclose(void *module) {
    fputs("IFN_TEST_DLCLOSE\n", stderr);
    return dlclose(module);
}

#define IFN_TEST_FLOW_EMBED
#include "formal_http_flow.c"

typedef struct {
    ifn_serve_host host;
    ifn_serving_test provider;
    unsigned failure, pause, arrived, calls, closes;
    bool released;
} ifn_startup_test;

static ifn_startup_test *ifn_startup_current;

static ifn_status ifn_startup_stage(unsigned stage) {
    ifn_startup_test *x = ifn_startup_current;
    x->calls |= 1u << (stage - 1);
    assert(!pthread_mutex_lock(&x->host.gate));
    if (x->pause == stage) {
        x->arrived = stage;
        assert(!pthread_cond_broadcast(&x->host.changed));
        while (!x->released)
            assert(!pthread_cond_wait(&x->host.changed, &x->host.gate));
    }
    assert(!pthread_mutex_unlock(&x->host.gate));
    return x->failure == stage ? IFN_GPU_ERROR : IFN_OK;
}

static ifn_status ifn_startup_backend(ifn_infer_backend_info_v1 *b, ifn_infer_error_v1 *e) {
    if (ifn_startup_current->pause == 8)
        (void)ifn_startup_stage(8); /* stop after handoff snapshot, inside binding */
    return ifn_serving_test_backend(b, e);
}

static ifn_status ifn_startup_defaults(uint32_t kind, void *record, ifn_infer_error_v1 *e) {
    (void)e;
    (void)record; /* caller initializes every struct before asking for defaults */
    unsigned stage = kind == IFN_DEFAULT_MODEL ? 1 : kind == IFN_DEFAULT_SESSION ? 2 : 3;
    return ifn_startup_stage(stage);
}

static ifn_status ifn_startup_model_create(const ifn_infer_model_config_v1 *c,
                                           ifn_infer_model **out, ifn_infer_error_v1 *e) {
    (void)c;
    (void)e;
    ifn_status status = ifn_startup_stage(4);
    if (!status)
        *out = &ifn_startup_current->provider.model;
    return status;
}

static ifn_status ifn_startup_load(ifn_infer_model *m, const ifn_infer_source_v1 *s,
                                   ifn_infer_error_v1 *e) {
    (void)m;
    assert(s->format_id.bytes == sizeof "fixture-format" - 1);
    assert(!memcmp(s->format_id.data, "fixture-format", s->format_id.bytes));
    (void)e;
    return ifn_startup_stage(5);
}

static ifn_status ifn_startup_session_create(ifn_infer_model *m,
                                             const ifn_infer_session_config_v1 *c,
                                             ifn_infer_session **out, ifn_infer_error_v1 *e) {
    (void)m;
    (void)c;
    (void)e;
    ifn_status status = ifn_startup_stage(6);
    if (!status)
        *out = &ifn_startup_current->provider.session;
    return status;
}

static ifn_status ifn_startup_prepare(ifn_infer_session *s, ifn_infer_error_v1 *e) {
    (void)s;
    (void)e;
    return ifn_startup_stage(7);
}

static ifn_status ifn_startup_session_close(ifn_infer_session **s, ifn_infer_error_v1 *e) {
    (void)e;
    ifn_startup_test *x = ifn_startup_current;
    x->closes = x->closes * 10 + 1;
    if (x->failure == 9)
        return IFN_GPU_ERROR;
    *s = NULL;
    return IFN_OK;
}

static ifn_status ifn_startup_model_close(ifn_infer_model **m, ifn_infer_error_v1 *e) {
    (void)e;
    ifn_startup_test *x = ifn_startup_current;
    x->closes = x->closes * 10 + 2;
    if (x->failure == 10)
        return IFN_GPU_ERROR;
    *m = NULL;
    return IFN_OK;
}

static void ifn_startup_wait(ifn_startup_test *x, unsigned stage) {
    struct timespec deadline;
    assert(!clock_gettime(CLOCK_REALTIME, &deadline));
    deadline.tv_sec += 10;
    while (stage ? x->arrived != stage : !x->host.booted)
        assert(!pthread_cond_timedwait(&x->host.changed, &x->host.gate, &deadline));
}

static void ifn_startup_case(unsigned failure, unsigned stop) {
    ifn_startup_test x = {0};
    ifn_startup_current = &x;
    x.failure = failure;
    /* Stops after an earlier failure cannot reach that callback: observe boot instead. */
    x.pause = stop == 9 ? 8 : stop <= 7 && (!failure || failure >= stop || failure > 7) ? stop : 0;
    ifn_flow_start(&x.provider);
    assert(ifn_serving_worker_unbind(x.provider.server) == IFN_SERVING_OK);
    if (failure == 8)
        x.provider.features = 0;
    ifn_infer_api_v1 api = ifn_serving_test_api;
    api.backend_info = ifn_startup_backend;
    api.defaults = ifn_startup_defaults;
    api.model_create = ifn_startup_model_create;
    api.model_load = ifn_startup_load;
    api.session_create = ifn_startup_session_create;
    api.session_prepare = ifn_startup_prepare;
    api.session_close = ifn_startup_session_close;
    api.model_close = ifn_startup_model_close;
    ifn_serve_options options = {0};
    options.context_tokens = 4096;
    x.host.api = &api;
    const ifn_serve_adapter adapter = {.format_id = "fixture-format"};
    const ifn_serve_model model = {.adapter = &adapter};
    const ifn_serve_profile profile = {.model = &model};
    options.profile = &profile;
    x.host.directory = "fixture";
    x.host.options = &options;
    x.host.http = ifn_flow_network->server;
    assert(!pthread_mutex_init(&x.host.gate, NULL));
    assert(!pthread_cond_init(&x.host.changed, NULL));
    pthread_t thread;
    assert(!pthread_create(&thread, NULL, ifn_serve_worker, &x.host));
    assert(!pthread_mutex_lock(&x.host.gate));
    if (stop == 9) {
        ifn_startup_wait(&x, 0);
        x.host.published = true;
        assert(!pthread_cond_broadcast(&x.host.changed));
    }
    ifn_startup_wait(&x, x.pause);
    if (stop) {
        x.host.stop = true;
        x.released = true;
        assert(!pthread_cond_broadcast(&x.host.changed));
    }
    ifn_startup_wait(&x, 0);
    /* stop=8 is the exact unpublished/booted boundary; stop=0 publishes HTTP. */
    x.host.published = !stop || stop == 9;
    assert(!pthread_cond_broadcast(&x.host.changed));
    struct timespec deadline;
    assert(!clock_gettime(CLOCK_REALTIME, &deadline));
    deadline.tv_sec += 10;
    while (!x.host.bound)
        assert(!pthread_cond_timedwait(&x.host.changed, &x.host.gate, &deadline));
    unsigned ready = (unsigned)ifn_serving_ready(x.provider.server);
    x.host.stop = true;
    assert(!pthread_cond_broadcast(&x.host.changed));
    assert(!pthread_mutex_unlock(&x.host.gate));
    assert(!pthread_join(thread, NULL));
    printf("[%u,%u,%u,%u,%u,%u]", failure, stop, x.calls, ready, x.closes, x.host.status != IFN_OK);
    /* Test-owned fixture destruction is not recovery of failed native resources. */
    assert(ifn_http_destroy(&x.host.http) == IFN_SERVING_OK);
    x.provider.server = NULL;
    ifn_serving_test_end(&x.provider);
    assert(!pthread_cond_destroy(&x.host.changed));
    assert(!pthread_mutex_destroy(&x.host.gate));
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "--cli"))
        return ifn_startup_cli_main(argc - 1, argv + 1);
    (void)ifn_flow_suite;
    if (argc > 1 && !strcmp(argv[1], "--late-stop")) {
        ifn_startup_case(0, 9);
        putchar('\n');
        return 0;
    }
    printf("{\"failure_domain\":[0,1,2,3,4,5,6,7,8,9,10],"
           "\"stop_domain\":[0,1,2,3,4,5,6,7,8],\"rows\":[");
    for (unsigned failure = 0; failure <= 10; failure++)
        for (unsigned stop = 0; stop <= 8; stop++) {
            if (failure || stop)
                putchar(',');
            ifn_startup_case(failure, stop);
        }
    puts("]}");
    return 0;
}
