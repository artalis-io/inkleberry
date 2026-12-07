/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Real core/public provider, barrier-controlled loop/worker schedules.
 * No private mutation in schedules; private queue observation only in export. */
#include "serving_provider.h"
#include "../src/serving/transports/keel/deadline.h"
#include "../src/serving/core.c"

static unsigned ifn_deadline_reason(unsigned reason) {
    return reason == IFN_SERVING_REASON_NONE       ? 0
           : reason == IFN_SERVING_REASON_CANCEL   ? 1
           : reason == IFN_SERVING_REASON_DEADLINE ? 2
           : reason == IFN_SERVING_REASON_PROVIDER ? 3
                                                   : 99;
}

static void ifn_deadline_stop(ifn_serving_test *t, ifn_serving_id id, unsigned cause) {
    if (!cause) {
        atomic_store(&t->now, 10000);
        ifn_serving_tick(t->server);
    } else
        (void)ifn_serving_cancel(t->server, id, IFN_SERVING_REASON_CANCEL, NULL, NULL);
}

static void ifn_deadline_schedules(void) {
    const unsigned stages[] = {IFN_TEST_CREATE, IFN_TEST_RUN, IFN_TEST_RESULT, IFN_TEST_CLOSE};
    printf("\"schedules\":[");
    for (unsigned k = 0; k < 64; k++) {
        unsigned stage = k % 4, cause = k / 4 % 2, fail = k / 8 % 2, detached = k / 16 % 2,
                 twice = k / 32;
        ifn_serving_test t;
        ifn_serving_test_init(&t);
        t.pause = stages[stage];
        t.close_fail = fail;
        ifn_serving_test_start(&t);
        ifn_serving_id id = ifn_serving_test_submit(&t, "deadline");
        ifn_serving_test_dispatch(&t, id);
        pthread_t worker = ifn_serving_test_thread(&t);
        ifn_serving_test_wait(&t, stages[stage]);
        ifn_deadline_stop(&t, id, cause);
        if (twice)
            ifn_deadline_stop(&t, id, !cause);
        if (detached)
            assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
        unsigned live = (unsigned)t.owners;
        ifn_serving_test_release(&t, stages[stage]);
        assert(!pthread_join(worker, NULL));
        ifn_serving_result r = ifn_serving_test_get(&t, id);
        ifn_serving_poll(t.server);
        unsigned retained = (unsigned)t.owners;
        if (fail)
            ifn_serving_test_step(&t); /* retry close, never rerun native generation */
        if (detached)
            ifn_serving_poll(t.server);
        else
            assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
        unsigned released = t.owners == 0;
        assert(ifn_serving_worker_unbind(t.server) == IFN_SERVING_OK);
        assert(ifn_serving_worker_bind(t.server, &ifn_serving_test_api, &t.model, &t.session) ==
               IFN_SERVING_OK);
        ifn_serving_envelope e = ifn_serving_test_envelope(&t, "replacement");
        e.deadline_ns = atomic_load(&t.now) + 9000;
        ifn_serving_id next;
        assert(ifn_serving_submit(t.server, &e, &next) == IFN_SERVING_OK);
        unsigned stale = ifn_serving_cancel(t.server, id, IFN_SERVING_REASON_DEADLINE, NULL,
                                            NULL) == IFN_SERVING_STALE;
        ifn_serving_result fresh;
        unsigned untouched =
            ifn_serving_result_get(t.server, next, &fresh) == IFN_SERVING_NOT_READY;
        assert(ifn_serving_retire(t.server, next) == IFN_SERVING_OK);
        printf("%s[%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u]", k ? "," : "", k,
               ifn_deadline_reason(r.reason), r.native_called, r.native_status == IFN_CANCELLED,
               r.cleanup_complete, live, retained, released, stale, untouched,
               atomic_load(&t.runs));
        ifn_serving_test_end(&t);
    }
    printf("]");
}

typedef struct {
    ifn_serving_test *test;
    ifn_serving_id id;
    unsigned reason;
    ifn_serving_status status;
} ifn_deadline_task;

static void *ifn_deadline_cancel_thread(void *context) {
    ifn_deadline_task *task = context;
    task->status = ifn_serving_cancel(task->test->server, task->id, task->reason, NULL, NULL);
    return NULL;
}

static void ifn_deadline_callback_races(void) {
    printf(",\"races\":[");
    for (unsigned k = 0; k < 2; k++) {
        ifn_serving_test t;
        ifn_serving_test_init(&t);
        t.pause = IFN_TEST_RUN | IFN_TEST_CANCEL | IFN_TEST_RESULT;
        ifn_serving_test_start(&t);
        ifn_serving_id id = ifn_serving_test_submit(&t, "callback");
        ifn_serving_test_dispatch(&t, id);
        pthread_t worker = ifn_serving_test_thread(&t);
        ifn_serving_test_wait(&t, IFN_TEST_RUN);
        unsigned reason = k ? IFN_SERVING_REASON_CANCEL : IFN_SERVING_REASON_DEADLINE;
        if (!k)
            atomic_store(&t.now, 10000);
        ifn_deadline_task task = {&t, id, reason, IFN_SERVING_INVALID};
        pthread_t loop;
        assert(!pthread_create(&loop, NULL, ifn_deadline_cancel_thread, &task));
        ifn_serving_test_wait(&t, IFN_TEST_CANCEL);
        ifn_serving_test_release(&t, IFN_TEST_RUN);
        ifn_serving_test_wait(&t, IFN_TEST_RESULT); /* callback cancelled; provider sealed */
        ifn_serving_test_release(&t, IFN_TEST_RESULT);
        ifn_serving_test_release(&t, IFN_TEST_CANCEL);
        assert(!pthread_join(loop, NULL) && !pthread_join(worker, NULL));
        ifn_serving_result r = ifn_serving_test_get(&t, id);
        printf("%s[%u,%u,%u,%u,%u]", k ? "," : "", k, task.status == IFN_SERVING_TOO_LATE,
               ifn_deadline_reason(r.reason), r.native_status == IFN_CANCELLED, r.cleanup_complete);
        assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
        ifn_serving_test_end(&t);
    }
    printf("]");
}

static void ifn_deadline_arithmetic(void) {
    const uint64_t times[] = {
        0, 1, 1000, UINT64_MAX - 101, UINT64_MAX - 100, UINT64_MAX - 1, UINT64_MAX};
    const uint64_t waits[] = {1, 100, UINT64_MAX};
    printf(",\"arithmetic\":[");
    for (unsigned k = 0; k < 147; k++) {
        uint64_t now = times[k / 21], wait = waits[k / 7 % 3];
        uint64_t deadlines[] = {
            0,         1, 1000, now, now ? now - 1 : 0, now < UINT64_MAX ? now + 1 : UINT64_MAX,
            UINT64_MAX};
        uint64_t deadline = deadlines[k % 7];
        ifn_serving_test t;
        ifn_serving_test_init(&t);
        atomic_store(&t.now, now);
        ifn_serving_config config = ifn_serving_test_config(&t);
        config.queue_wait_ns = wait;
        assert(ifn_serving_create(&config, &t.server) == IFN_SERVING_OK);
        assert(ifn_serving_worker_bind(t.server, &ifn_serving_test_api, &t.model, &t.session) ==
               IFN_SERVING_OK);
        ifn_serving_envelope e = ifn_serving_test_envelope(&t, "clock");
        e.deadline_ns = deadline;
        ifn_serving_id id;
        ifn_serving_status status = ifn_serving_submit(t.server, &e, &id);
        bool admitted = status == IFN_SERVING_OK;
        uint64_t queue = admitted ? t.server->jobs[id.slot].queue_deadline : 0;
        printf("%s[%u,%u,%llu]", k ? "," : "", k, admitted, (unsigned long long)queue);
        if (admitted)
            assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
        else
            e.release(e.owner, e.owner);
        ifn_serving_test_end(&t);
    }
    printf("]");
}

static void ifn_deadline_transport(void) {
    const uint64_t times[] = {0,         1, 1000, UINT64_MAX - 22, UINT64_MAX - 21, UINT64_MAX - 1,
                              UINT64_MAX};
    const uint32_t waits[] = {0, 1, 20, INT32_MAX, UINT32_MAX};
    printf(",\"transport\":[");
    for (unsigned k = 0; k < 35; k++) {
        uint64_t cutoff = 99;
        bool ok = ifn_keel_deadline_after(times[k / 5], waits[k % 5], &cutoff);
        printf("%s[%u,%llu,%u,%u,%llu]", k ? "," : "", k, (unsigned long long)times[k / 5],
               waits[k % 5], ok, (unsigned long long)cutoff);
    }
    assert(!ifn_keel_deadline_after(1, 1, NULL));
    printf("]");
}

int main(int argc, char **argv) {
    (void)argv;
    assert(argc == 1 || argc == 2);
    printf("{");
    ifn_deadline_schedules();
    ifn_deadline_callback_races();
    ifn_deadline_arithmetic();
    ifn_deadline_transport();
    puts("}");
    return 0;
}
