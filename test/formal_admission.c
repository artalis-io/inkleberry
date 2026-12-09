/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Actual core guard exports plus public-API scheduling regressions.
 * Private stack states are only guard inputs; they do not simulate native work. */
#include "serving_provider.h"
#include "../src/serving/core.c"

static unsigned ifn_admission_dispatch_code(ifn_serving_status status) {
    return status == IFN_SERVING_OK          ? 1
           : status == IFN_SERVING_NOT_READY ? 2
           : status == IFN_SERVING_BUSY      ? 3
           : status == IFN_SERVING_EMPTY     ? 4
                                             : 9;
}

static void ifn_admission_export(void) {
    printf("{\"dispatch_domain\":[");
    for (unsigned mask = 0; mask < 128; mask++)
        printf("%s%u", mask ? "," : "", mask);
    printf("],\"cancel_domain\":[0,1,2,3,4,5,6,7],\"dispatch\":[");
    for (unsigned mask = 0; mask < 128; mask++) {
        ifn_serving_test t;
        ifn_serving_test_init(&t);
        ifn_serving s = {0};
        ifn_serving_job jobs[2] = {0};
        s.jobs = jobs;
        s.config = ifn_serving_test_config(&t);
        s.config.retained = 2;
        s.queued = 1;
        atomic_init(&s.bound, !!(mask & 1));
        atomic_init(&s.healthy, !!(mask & 2));
        atomic_init(&s.draining, !!(mask & 4));
        atomic_init(&s.active, (mask & 8) ? 2 : 0);
        atomic_init(&s.worker_busy, !!(mask & 16));
        atomic_init(&jobs[1].reason,
                    mask & 64 ? IFN_SERVING_REASON_CANCEL : 0); /* independent active-guard input */
        ifn_serving_job *j = jobs;
        j->server = &s;
        j->used = true;
        j->generation = 1;
        j->phase = IFN_SERVING_QUEUED;
        j->queue_deadline = 1100;
        j->envelope.deadline_ns = 10000;
        j->admitted_at = 1000;
        atomic_init(&j->terminal, false);
        atomic_init(&j->done, false);
        atomic_init(&j->reason, 0);
        atomic_store(&t.now, mask & 32 ? 1100 : 1099);
        ifn_serving_id id;
        unsigned code = ifn_admission_dispatch_code(ifn_serving_dispatch(&s, &id));
        printf("%s[%u,%u,%u,%u]", mask ? "," : "", mask, code, s.queued,
               (unsigned)atomic_load(&j->terminal));
        ifn_serving_test_end(&t);
    }
    printf("],\"cancel\":[");
    for (unsigned mask = 0; mask < 8; mask++) {
        ifn_serving s = {0};
        ifn_serving_job j = {0};
        ifn_serving_test t;
        ifn_serving_test_init(&t);
        s.jobs = &j;
        s.config = ifn_serving_test_config(&t);
        s.config.retained = 1;
        j.used = !!(mask & 1);
        j.generation = 2;
        j.phase = mask & 4 ? IFN_SERVING_TERMINAL : IFN_SERVING_QUEUED;
        j.server = &s;
        j.admitted_at = 1000;
        atomic_init(&j.reason, 0);
        atomic_init(&j.terminal, !!(mask & 4));
        atomic_init(&j.done, !!(mask & 4));
        s.queued = j.used && !(mask & 4);
        ifn_serving_status status = ifn_serving_cancel(&s, (ifn_serving_id){0, mask & 2 ? 2 : 1},
                                                       IFN_SERVING_REASON_CANCEL, NULL, NULL);
        unsigned code = status == IFN_SERVING_OK         ? 1
                        : status == IFN_SERVING_STALE    ? 2
                        : status == IFN_SERVING_TOO_LATE ? 3
                                                         : 9;
        printf("%s[%u,%u,%u]", mask ? "," : "", mask, code, s.queued);
        ifn_serving_test_end(&t);
    }
    puts("]}");
}

static void ifn_admission_metrics(ifn_serving_test *t, unsigned queued, unsigned retained) {
    ifn_serving_metrics m;
    assert(ifn_serving_metrics_get(t->server, &m) == IFN_SERVING_OK);
    assert(m.queued == queued && m.retained == retained);
}

static void ifn_admission_fifo(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    ifn_serving_test_start(&t);
    ifn_serving_id a = ifn_serving_test_submit(&t, "alice");
    ifn_serving_id b = ifn_serving_test_submit(&t, "bob");
    assert(ifn_serving_cancel(t.server, a, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
           IFN_SERVING_OK);
    assert(ifn_serving_cancel(t.server, a, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
           IFN_SERVING_TOO_LATE);
    ifn_admission_metrics(&t, 1, 2);
    assert(ifn_serving_retire(t.server, a) == IFN_SERVING_OK);
    ifn_serving_id c = ifn_serving_test_submit(&t, "alice");
    assert(c.slot == a.slot && c.generation > b.generation);
    assert(ifn_serving_cancel(t.server, a, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
           IFN_SERVING_STALE);
    ifn_admission_metrics(&t, 2, 2);
    ifn_serving_test_dispatch(&t, b); /* generation order, not physical slot order */
    ifn_serving_test_step(&t);
    ifn_serving_test_dispatch(&t, c);
    ifn_serving_test_step(&t);
    assert(atomic_load(&t.runs) == 2 && atomic_load(&t.creates) == 2);
    assert(ifn_serving_retire(t.server, b) == IFN_SERVING_OK);
    assert(ifn_serving_retire(t.server, c) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_admission_deadlines(void) {
    for (unsigned mode = 0; mode < 4; mode++) {
        ifn_serving_test t;
        ifn_serving_test_init(&t);
        ifn_serving_test_start(&t);
        ifn_serving_envelope e = ifn_serving_test_envelope(&t, "alice");
        if (mode == 3)
            e.deadline_ns = 1005; /* total deadline wins over longer queue allowance */
        ifn_serving_id id, dispatched;
        assert(ifn_serving_submit(t.server, &e, &id) == IFN_SERVING_OK);
        if (mode == 0 || mode == 3) {
            atomic_store(&t.now, mode ? 1005 : 1100);
            assert(ifn_serving_dispatch(t.server, &dispatched) == IFN_SERVING_EMPTY);
        } else {
            atomic_store(&t.now, 1099);
            ifn_serving_test_dispatch(&t, id);
            atomic_store(&t.now, mode == 1 ? 1100 : 10000);
            ifn_serving_test_step(&t);
        }
        ifn_serving_result r = ifn_serving_test_get(&t, id);
        assert(r.cleanup_complete);
        assert(r.reason == (mode == 1 ? IFN_SERVING_REASON_NONE : IFN_SERVING_REASON_DEADLINE));
        assert(atomic_load(&t.creates) == (mode == 1 ? 1u : 0u));
        assert(atomic_load(&t.runs) == (mode == 1 ? 1u : 0u));
        ifn_serving_tick(t.server);
        ifn_serving_tick(t.server);
        ifn_admission_metrics(&t, 0, 1); /* repeated ticks cannot release queue twice */
        assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
        ifn_serving_test_end(&t);
    }
}

static void ifn_admission_cancel_handoff(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.pause = IFN_TEST_CREATE;
    ifn_serving_test_start(&t);
    ifn_serving_id a = ifn_serving_test_submit(&t, "alice");
    ifn_serving_test_dispatch(&t, a);
    pthread_t thread = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, IFN_TEST_CREATE);
    ifn_serving_id b = ifn_serving_test_submit(&t, "bob"), next;
    assert(ifn_serving_cancel(t.server, a, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
           IFN_SERVING_OK);
    /* A stopping active job keeps the core ready; the slot is merely busy. */
    assert(ifn_serving_ready(t.server));
    assert(ifn_serving_dispatch(t.server, &next) == IFN_SERVING_BUSY);
    assert(ifn_serving_cancel(t.server, b, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
           IFN_SERVING_OK);
    ifn_admission_metrics(&t, 0, 2);
    ifn_serving_id c = ifn_serving_test_submit(&t, "carol"); /* admitted while a unwinds */
    ifn_admission_metrics(&t, 1, 3);
    ifn_serving_test_release(&t, IFN_TEST_CREATE);
    assert(!pthread_join(thread, NULL));
    assert(atomic_load(&t.creates) == 1 && !atomic_load(&t.runs));
    assert(ifn_serving_test_get(&t, a).cleanup_complete);
    assert(ifn_serving_retire(t.server, a) == IFN_SERVING_OK);
    assert(ifn_serving_retire(t.server, b) == IFN_SERVING_OK);
    t.pause = 0;
    ifn_serving_test_dispatch(&t, c);
    ifn_serving_test_step(&t);
    assert(atomic_load(&t.runs) == 1);
    assert(ifn_serving_retire(t.server, c) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_admission_reject(ifn_serving_test *t, const char *principal,
                                 ifn_serving_status wanted) {
    ifn_serving_envelope e = ifn_serving_test_envelope(t, principal);
    ifn_serving_id id = {99, 99};
    size_t owners = t->owners;
    ifn_serving_metrics before, after;
    assert(ifn_serving_metrics_get(t->server, &before) == IFN_SERVING_OK);
    assert(ifn_serving_submit(t->server, &e, &id) == wanted);
    assert(!id.slot && !id.generation && t->owners == owners);
    assert(ifn_serving_metrics_get(t->server, &after) == IFN_SERVING_OK);
    assert(after.queued == before.queued && after.retained == before.retained &&
           after.admitted == before.admitted);
    e.release(e.owner, e.owner);
}

static void ifn_admission_charges(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    ifn_serving_test_start(&t);
    t.fail_at = t.allocations + 1;
    ifn_admission_reject(&t, "alice", IFN_SERVING_MEMORY);
    t.fail_at = 0;
    ifn_serving_id a = ifn_serving_test_submit(&t, "alice");
    ifn_serving_id b = ifn_serving_test_submit(&t, "alice");
    ifn_serving_id c = ifn_serving_test_submit(&t, "bob");
    ifn_admission_reject(&t, "carol", IFN_SERVING_GLOBAL_FULL);
    assert(ifn_serving_cancel(t.server, a, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
           IFN_SERVING_OK);
    ifn_admission_metrics(&t, 2, 3);
    ifn_admission_reject(&t, "alice", IFN_SERVING_PRINCIPAL_FULL);
    ifn_serving_id d = ifn_serving_test_submit(&t, "carol");
    assert(ifn_serving_cancel(t.server, c, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
           IFN_SERVING_OK);
    ifn_admission_metrics(&t, 2, 4);
    ifn_admission_reject(&t, "dave", IFN_SERVING_GLOBAL_FULL); /* retained, not queue limit */
    assert(ifn_serving_retire(t.server, a) == IFN_SERVING_OK);
    ifn_serving_id e = ifn_serving_test_submit(&t, "alice");
    ifn_admission_metrics(&t, 3, 4);
    ifn_serving_shutdown(t.server);
    ifn_serving_id ids[] = {b, c, d, e};
    for (unsigned n = 0; n < 4; n++)
        assert(ifn_serving_retire(t.server, ids[n]) == IFN_SERVING_OK);
    assert(!atomic_load(&t.creates));
    ifn_serving_test_end(&t);
}

static void ifn_admission_shutdown(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    ifn_serving_test_start(&t);
    ifn_serving_id ids[3];
    for (unsigned i = 0; i < 3; i++)
        ids[i] = ifn_serving_test_submit(&t, i ? "bob" : "alice");
    ifn_serving_shutdown(t.server);
    ifn_serving_shutdown(t.server);
    ifn_admission_metrics(&t, 0, 3);
    ifn_serving_envelope e = ifn_serving_test_envelope(&t, "carol");
    ifn_serving_id out = {99, 99};
    assert(ifn_serving_submit(t.server, &e, &out) == IFN_SERVING_NOT_READY);
    assert(!out.slot && !out.generation && t.owners == 4);
    e.release(e.owner, e.owner); /* rejected input still belongs to caller */
    assert(ifn_serving_dispatch(t.server, &out) == IFN_SERVING_NOT_READY);
    for (unsigned i = 0; i < 3; i++) {
        assert(ifn_serving_test_get(&t, ids[i]).reason == IFN_SERVING_REASON_SHUTDOWN);
        assert(ifn_serving_retire(t.server, ids[i]) == IFN_SERVING_OK);
    }
    assert(!atomic_load(&t.creates));
    ifn_serving_test_end(&t);
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "--export")) {
        ifn_admission_export();
        return 0;
    }
    ifn_admission_fifo();
    ifn_admission_deadlines();
    ifn_admission_cancel_handoff();
    ifn_admission_charges();
    ifn_admission_shutdown();
    puts("admission: FIFO reuse, stale cancellation, queue/total deadlines, creation handoff and "
         "shutdown passed");
    return 0;
}
