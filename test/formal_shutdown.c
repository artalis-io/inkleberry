/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Reuse the registered two-client transport; no parallel coordinator copy.
 * Include canonical core only for exhaustive private guard-state export. */
#define IFN_TEST_FLOW_EMBED
#include "formal_http_flow.c"
#include "../src/serving/core.c"

enum { IFN_SH_STEP = 1, IFN_SH_UNBIND, IFN_SH_EXIT };

typedef struct {
    ifn_serving_test test;
    pthread_mutex_t gate;
    pthread_cond_t changed;
    pthread_t thread;
    unsigned command, completed, pause, failures, destroys, late_closes;
    bool ready, joined, timeout, deferred, transport_dead, drain, drained;
    ifn_serving_status status;
} ifn_shutdown_test;

static ifn_shutdown_test *ifn_shutdown_current;

static void *ifn_shutdown_worker(void *context) {
    ifn_shutdown_test *x = context;
    ifn_serving_test *t = &x->test;
    assert(ifn_serving_worker_bind(t->server, &ifn_serving_test_api, &t->model, &t->session) ==
           IFN_SERVING_OK);
    assert(!pthread_mutex_lock(&x->gate));
    x->ready = true;
    assert(!pthread_cond_broadcast(&x->changed));
    for (;;) {
        while (!x->command)
            assert(!pthread_cond_wait(&x->changed, &x->gate));
        unsigned command = x->command;
        x->command = 0;
        assert(!pthread_mutex_unlock(&x->gate));
        if (command == IFN_SH_EXIT)
            return NULL;
        ifn_serving_status status = command == IFN_SH_STEP ? ifn_serving_worker_step(t->server)
                                                           : ifn_serving_worker_unbind(t->server);
        assert(!pthread_mutex_lock(&x->gate));
        x->status = status;
        x->completed++;
        assert(!pthread_cond_broadcast(&x->changed));
    }
}

static void ifn_shutdown_send(ifn_shutdown_test *x, unsigned command) {
    assert(!pthread_mutex_lock(&x->gate));
    assert(!x->command);
    x->command = command;
    assert(!pthread_cond_broadcast(&x->changed));
    assert(!pthread_mutex_unlock(&x->gate));
}

static ifn_serving_status ifn_shutdown_wait(ifn_shutdown_test *x, unsigned count) {
    struct timespec deadline;
    assert(!clock_gettime(CLOCK_REALTIME, &deadline));
    deadline.tv_sec += 10;
    assert(!pthread_mutex_lock(&x->gate));
    while (x->completed < count)
        assert(!pthread_cond_timedwait(&x->changed, &x->gate, &deadline));
    ifn_serving_status status = x->status;
    assert(!pthread_mutex_unlock(&x->gate));
    return status;
}

static int ifn_shutdown_wake(ifn_transport *n) {
    (void)n;
    assert(!ifn_shutdown_current->transport_dead);
    /* Both loop and worker may wake: do not mutate non-atomic counters here. */
    return 0;
}

static uint64_t ifn_shutdown_progress(ifn_transport *n, ifn_transport_id id) {
    if (ifn_shutdown_current->drain && !ifn_shutdown_current->drained)
        return 0;
    return ifn_flow_progress(n, id);
}

static size_t ifn_shutdown_pending(ifn_transport *n, ifn_transport_id id) {
    ifn_flow_client *c = ifn_flow_lookup(n, id);
    return ifn_shutdown_current->drain && !ifn_shutdown_current->drained ? c->bytes : 0;
}

static ifn_transport_status ifn_shutdown_abort(ifn_transport *n, ifn_transport_id id) {
    if (id.slot >= 2 || !n->clients[id.slot].live ||
        n->clients[id.slot].generation != id.generation)
        return IFN_TRANSPORT_CLOSED;
    if (n->clients[id.slot].aborts)
        return IFN_TRANSPORT_OK; /* repeated abort request while close callback is pending */
    return ifn_flow_abort(n, id);
}

static void ifn_shutdown_transport_destroy(ifn_transport **p) {
    ifn_shutdown_test *x = ifn_shutdown_current;
    assert(x->joined && !x->transport_dead);
    ifn_transport *n = *p;
    assert(n->server && !n->server->running && !n->server->core);
    for (unsigned i = 0; i < 2; i++)
        if (n->clients[i].live && n->clients[i].aborts) {
            ifn_flow_close(i, 0); /* queued close, context still alive during destroy */
            x->late_closes++;
        }
    x->transport_dead = true;
    x->destroys++;
    ifn_flow_destroy(p);
}

static void ifn_shutdown_busy(ifn_shutdown_test *x) {
    ifn_http_server *s = ifn_flow_network->server, *saved = s;
    size_t live = x->test.live, bytes = x->test.bytes;
    assert(ifn_http_destroy(&s) == IFN_SERVING_BUSY && s == saved);
    assert(x->test.live == live && x->test.bytes == bytes && !x->destroys);
}

static void ifn_shutdown_finish_native(ifn_shutdown_test *x) {
    ifn_serving_test_release(&x->test, x->pause);
    assert(ifn_shutdown_wait(x, 1) == (x->failures ? IFN_SERVING_PROVIDER_ERROR : IFN_SERVING_OK));
    if (x->failures) {
        ifn_serving_result r;
        ifn_http_job *j = ifn_http_lookup(ifn_flow_network->server, ifn_flow_id(0));
        assert(j && ifn_serving_result_get(x->test.server, j->job, &r) == IFN_SERVING_OK &&
               !r.cleanup_complete);
        ifn_shutdown_send(x, IFN_SH_STEP);
        assert(ifn_shutdown_wait(x, 2) == IFN_SERVING_OK);
    }
}

static ifn_transport_status ifn_shutdown_drain_run(ifn_transport *n) {
    ifn_shutdown_test *x = ifn_shutdown_current;
    ifn_flow_request(0);
    ifn_shutdown_send(x, IFN_SH_STEP);
    assert(ifn_shutdown_wait(x, 1) == IFN_SERVING_OK);
    ifn_flow_tick();
    ifn_flow_stream(&n->clients[0], x->test.events);
    assert(ifn_shutdown_pending(n, ifn_flow_id(0)) > 0);
    ifn_http_stop(n->server);
    ifn_http_stop(n->server);
    size_t live = x->test.live;
    for (unsigned i = 0; i < 3; i++) {
        ifn_flow_tick();
        assert(!n->stopped && n->server->closing && !n->finished);
        assert(x->test.live == live && !n->clients[0].aborts);
    }
    ifn_shutdown_busy(x);
    x->drained = true;
    assert(!ifn_shutdown_pending(n, ifn_flow_id(0)));
    ifn_flow_close(0, 1);
    ifn_flow_tick();
    assert(n->stopped && !n->server->failed && n->finished == 1);
    return IFN_TRANSPORT_OK;
}

static ifn_transport_status ifn_shutdown_run(ifn_transport *n) {
    ifn_shutdown_test *x = ifn_shutdown_current;
    ifn_serving_test *t = &x->test;
    if (x->drain)
        return ifn_shutdown_drain_run(n);
    n->clients[0].blocked = true;
    n->clients[0].defer_abort = x->deferred;
    n->clients[0].expected_status = x->pause == IFN_TEST_RUN ? 503 : 200;
    n->clients[1].expected_status = 503;
    ifn_flow_request(0);
    ifn_flow_request(1);
    ifn_shutdown_send(x, IFN_SH_STEP);
    ifn_serving_test_wait(t, x->pause);
    ifn_shutdown_busy(x); /* actual run() is active: destroy has no effects */
    ifn_http_stop(n->server);
    ifn_http_stop(n->server);
    assert(!n->server->closing); /* request and loop application are distinct */
    ifn_flow_tick();
    assert(n->server->closing && !ifn_serving_ready(t->server));
    ifn_http_job *queued = ifn_http_lookup(n->server, ifn_flow_id(1));
    ifn_serving_result r;
    assert(queued && ifn_serving_result_get(t->server, queued->job, &r) == IFN_SERVING_OK);
    assert(r.reason == IFN_SERVING_REASON_SHUTDOWN && !r.native_called);
    assert(n->dispatches == 1); /* queued job never enters provider */
    ifn_flow_close(1, 1);
    ifn_flow_tick();
    assert(n->finished == 1);
    /* Fresh HTTP request after drain must be rejected, with no core admission. */
    memset(&n->clients[1], 0, sizeof n->clients[1]);
    n->clients[1].generation = 9;
    n->clients[1].live = true;
    n->clients[1].expected_status = 503;
    ifn_serving_metrics before, after;
    assert(ifn_serving_metrics_get(t->server, &before) == IFN_SERVING_OK);
    ifn_flow_request(1);
    assert(ifn_serving_metrics_get(t->server, &after) == IFN_SERVING_OK);
    assert(before.admitted == after.admitted && n->clients[1].finishing);
    ifn_flow_close(1, 1);
    ifn_serving_envelope e = ifn_serving_test_envelope(t, "late");
    ifn_serving_id id;
    assert(ifn_serving_submit(t->server, &e, &id) == IFN_SERVING_NOT_READY);
    e.release(e.owner, e.owner); /* rejection did not take ownership */
    ifn_shutdown_busy(x);
    if (x->timeout) {
        atomic_fetch_add(&t->now, n->server->config.shutdown_ns + 1);
        ifn_flow_tick();
        assert(n->stopped && n->server->failed);
        return IFN_TRANSPORT_OK; /* HTTP reports failure and retains live state */
    }
    ifn_shutdown_finish_native(x);
    ifn_flow_tick();
    if (x->deferred && n->clients[0].live)
        ifn_flow_close(0, 0);
    for (unsigned i = 0; i < 4 && !n->stopped; i++)
        ifn_flow_tick();
    /* A failed close leaves the core unhealthy for good: the loop reports
     * failure so the process is replaced, even after the retry. */
    assert(n->stopped && n->server->failed == (x->failures != 0) && n->finished == 2);
    assert(ifn_http_unusable(n->server) == (x->failures != 0));
    return IFN_TRANSPORT_OK;
}

static void ifn_shutdown_scenario(unsigned pause, unsigned failures, bool timeout, bool deferred) {
    ifn_shutdown_test x = {0};
    x.pause = pause;
    x.failures = failures;
    x.timeout = timeout;
    x.deferred = deferred;
    x.drain = pause == 0;
    ifn_shutdown_current = &x;
    assert(!pthread_mutex_init(&x.gate, NULL));
    assert(!pthread_cond_init(&x.changed, NULL));
    ifn_transport_api_v1 api = ifn_flow_api;
    api.run = ifn_shutdown_run;
    api.wake = ifn_shutdown_wake;
    api.abort_response = ifn_shutdown_abort;
    api.progress = ifn_shutdown_progress;
    api.pending = ifn_shutdown_pending;
    api.destroy = ifn_shutdown_transport_destroy;
    ifn_flow_start_with_api(&x.test, &api);
    assert(ifn_serving_worker_unbind(x.test.server) == IFN_SERVING_OK);
    x.test.pause = pause;
    x.test.close_fail = failures;
    assert(!pthread_create(&x.thread, NULL, ifn_shutdown_worker, &x));
    assert(!pthread_mutex_lock(&x.gate));
    struct timespec boot_deadline;
    assert(!clock_gettime(CLOCK_REALTIME, &boot_deadline));
    boot_deadline.tv_sec += 10;
    while (!x.ready)
        assert(!pthread_cond_timedwait(&x.changed, &x.gate, &boot_deadline));
    assert(!pthread_mutex_unlock(&x.gate));
    ifn_transport *n = ifn_flow_network;
    ifn_http_server *s = n->server;
    ifn_serving_status want = timeout || failures ? IFN_SERVING_PROVIDER_ERROR : IFN_SERVING_OK;
    assert(ifn_http_run(s) == want);
    if (timeout) {
        ifn_shutdown_busy(&x); /* loop exit is not worker cleanup */
        ifn_shutdown_busy(&x);
        assert(ifn_serving_worker_unbind(x.test.server) == IFN_SERVING_BUSY);
        ifn_shutdown_finish_native(&x);
        /* Leave deferred close queued until transport destruction. */
        /* Retry destroy can retire jobs, but bound worker still owns core lifetime. */
        assert(ifn_http_destroy(&s) == IFN_SERVING_BUSY && s);
    }
    assert(!x.destroys && n->finished == (x.drain ? 1u : 2u));
    assert(ifn_http_destroy(&s) == IFN_SERVING_BUSY && s); /* bound, idle worker */
    ifn_shutdown_send(&x, IFN_SH_UNBIND);
    assert(ifn_shutdown_wait(&x, failures ? 3 : 2) == IFN_SERVING_OK);
    ifn_shutdown_send(&x, IFN_SH_EXIT);
    assert(!pthread_join(x.thread, NULL));
    x.joined = true;
    assert(ifn_http_destroy(&s) == IFN_SERVING_OK && !s);
    assert(x.late_closes == (timeout && deferred ? 1u : 0u));
    assert(ifn_http_destroy(&s) == IFN_SERVING_OK && x.destroys == 1);
    ifn_http_stop(NULL); /* a freed non-NULL pointer is not a valid handle */
    x.test.server = NULL;
    assert(atomic_load(&x.test.runs) == 1 && atomic_load(&x.test.closes) == 1 + failures);
    ifn_serving_test_end(&x.test);
    assert(!pthread_cond_destroy(&x.changed));
    assert(!pthread_mutex_destroy(&x.gate));
    ifn_shutdown_current = NULL;
}

static void ifn_shutdown_export(void) {
    printf("{\"core_domain\":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15],\"core\":[");
    for (unsigned state = 0; state < 16; state++) {
        ifn_serving_test t;
        ifn_serving_test_init(&t);
        ifn_serving_config c = ifn_serving_test_config(&t);
        ifn_serving *s = NULL;
        assert(ifn_serving_create(&c, &s) == IFN_SERVING_OK);
        atomic_store(&s->bound, (state & 1) != 0);
        atomic_store(&s->worker_busy, (state & 2) != 0);
        s->retained = (state & 4) != 0;
        atomic_store(&s->pending, (state & 8) != 0);
        size_t live = t.live;
        ifn_serving_status status = ifn_serving_destroy(&s);
        printf("%s[%u,%u,%u]", state ? "," : "", state, status == IFN_SERVING_OK, t.live < live);
        if (s) {
            atomic_store(&s->bound, false);
            atomic_store(&s->worker_busy, false);
            atomic_store(&s->pending, false);
            s->retained = 0;
            assert(ifn_serving_destroy(&s) == IFN_SERVING_OK);
        }
        ifn_serving_test_end(&t);
    }
    printf("],\"http_domain\":[0,1,2,3],\"http\":[");
    for (unsigned state = 0; state < 4; state++) {
        ifn_serving_test t;
        ifn_flow_start(&t);
        ifn_http_server *s = ifn_flow_network->server;
        s->running = (state & 1) != 0;
        if (!(state & 2))
            assert(ifn_serving_worker_unbind(t.server) == IFN_SERVING_OK);
        size_t live = t.live;
        ifn_serving_status status = ifn_http_destroy(&s);
        printf("%s[%u,%u,%u]", state ? "," : "", state, status == IFN_SERVING_OK, t.live < live);
        if (s) {
            s->running = false;
            assert(ifn_serving_worker_unbind(t.server) == IFN_SERVING_OK);
            assert(ifn_http_destroy(&s) == IFN_SERVING_OK);
        }
        t.server = NULL;
        ifn_serving_test_end(&t);
    }
    printf("],\"unbind_domain\":[0,1,2,3],\"unbind\":[");
    for (unsigned state = 0; state < 4; state++) {
        ifn_serving_test t;
        ifn_serving_test_init(&t);
        ifn_serving_test_start(&t);
        atomic_store(&t.server->active, (state & 1) != 0);
        atomic_store(&t.server->worker_busy, (state & 2) != 0);
        ifn_serving_status status = ifn_serving_worker_unbind(t.server);
        printf("%s[%u,%u]", state ? "," : "", state, status == IFN_SERVING_OK);
        atomic_store(&t.server->active, 0);
        atomic_store(&t.server->worker_busy, false);
        assert(ifn_serving_worker_unbind(t.server) == IFN_SERVING_OK);
        ifn_serving_test_end(&t);
    }
    /* The coordinator's drain, from one admitted, not yet dispatched job. Bits:
     * 1 first stop, 2 second stop, 4 drain limit reached, 8 unusable session.
     * Outputs: admission closed, the job dispatched, the job cancelled by the
     * drain (shutdown or provider reason; a deadline is not the drain's). */
    static const char *const drain_keys[] = {"drain_close", "drain_dispatch", "drain_cancel"};
    unsigned drain[16][3];
    for (unsigned state = 0; state < 16; state++) {
        ifn_serving_test t;
        ifn_flow_start(&t);
        ifn_transport *n = ifn_flow_network;
        ifn_http_server *s = n->server;
        n->export_mode = true;
        atomic_store(&t.server->worker_busy, true); /* admit without dispatching */
        ifn_flow_request(0);
        atomic_store(&t.server->worker_busy, false);
        ifn_http_job *job = ifn_http_lookup(s, ifn_flow_id(0));
        assert(job && n->dispatches == 0);
        if (state & 1)
            ifn_http_stop(s);
        if (state & 2)
            ifn_http_stop(s);
        if (state & 8)
            atomic_store(&t.server->healthy, false);
        ifn_flow_tick();
        if (state & 4) {
            atomic_fetch_add(&t.now, s->config.shutdown_ns);
            ifn_flow_tick();
        }
        unsigned reason = atomic_load(&t.server->jobs[job->job.slot].reason);
        drain[state][0] = s->closing;
        drain[state][1] = n->dispatches != 0;
        bool drained = reason == IFN_SERVING_REASON_SHUTDOWN;
        drained |= reason == IFN_SERVING_REASON_PROVIDER;
        drain[state][2] = drained;
        /* Finish the job on this thread, then retire and tear down. */
        if (atomic_load(&t.server->active))
            (void)ifn_serving_worker_step(t.server);
        for (unsigned i = 0; i < 4; i++)
            ifn_flow_tick();
        if (n->clients[0].live)
            ifn_flow_close(0, 1);
        for (unsigned i = 0; i < 4 && job->used; i++)
            ifn_flow_tick();
        assert(!job->used);
        ifn_flow_end(&t);
    }
    for (unsigned k = 0; k < 3; k++) {
        printf("],\"%s_domain\":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15],\"%s\":[", drain_keys[k],
               drain_keys[k]);
        for (unsigned state = 0; state < 16; state++)
            printf("%s[%u,%u]", state ? "," : "", state, drain[state][k]);
    }
    printf("],\"admission_domain\":[0,1,2,3],\"admission\":[");
    for (unsigned state = 0; state < 4; state++) {
        ifn_serving_test t;
        ifn_serving_test_init(&t);
        ifn_serving_test_start(&t);
        if (!(state & 1))
            assert(ifn_serving_worker_unbind(t.server) == IFN_SERVING_OK);
        if (state & 2)
            ifn_serving_shutdown(t.server);
        ifn_serving_envelope e = ifn_serving_test_envelope(&t, "admission");
        ifn_serving_id id;
        ifn_serving_status status = ifn_serving_submit(t.server, &e, &id);
        printf("%s[%u,%u]", state ? "," : "", state, status == IFN_SERVING_OK);
        if (status == IFN_SERVING_OK)
            assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
        else
            e.release(e.owner, e.owner);
        assert(ifn_serving_worker_unbind(t.server) == IFN_SERVING_OK);
        ifn_serving_test_end(&t);
    }
    puts("]}");
}

int main(int argc, char **argv) {
    (void)ifn_flow_suite; /* same fixture is separately executed by the HTTP-flow suite */
    if (argc == 2 && !strcmp(argv[1], "--export")) {
        ifn_shutdown_export();
        return 0;
    }
    assert(argc == 1);
    ifn_shutdown_scenario(0, 0, false, false);
    ifn_shutdown_scenario(IFN_TEST_RUN, 0, false, false);
    ifn_shutdown_scenario(IFN_TEST_CLOSE, 1, false, true);
    ifn_shutdown_scenario(IFN_TEST_RUN, 0, true, true);
    puts("shutdown: admission freeze, queued cancellation, cleanup retry, deadline retention, "
         "unusable exit, worker join, BUSY/repeated destroy and callback ownership passed");
    return 0;
}
