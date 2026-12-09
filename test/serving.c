/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "serving_provider.h"

static void ifn_serving_test_basic(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    ifn_serving_test_start(&t);
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    ifn_serving_test_dispatch(&t, id);
    size_t allocations = t.allocations;
    ifn_serving_test_step(&t);
    assert(t.allocations == allocations); /* dispatch/emission allocates no core storage */
    assert(atomic_load(&t.notices) == 1);
    assert(ifn_serving_ack(t.server));
    for (unsigned i = 0; i < t.events; i++) {
        char buffer[8];
        size_t bytes;
        uint32_t kind;
        uint64_t sequence;
        assert(ifn_serving_read(t.server, id, buffer, 1, &bytes, &kind, &sequence) ==
               IFN_SERVING_SMALL_BUFFER);
        assert(bytes == 2);
        assert(ifn_serving_read(t.server, id, buffer, sizeof buffer, &bytes, &kind, &sequence) ==
               IFN_SERVING_OK);
        assert(sequence == i && kind == (i & 1 ? IFN_EVENT_REASONING : IFN_EVENT_CONTENT));
        assert(!memcmp(buffer, "\xc3\xa9", 2));
    }
    ifn_serving_result r = ifn_serving_test_get(&t, id);
    assert(r.cleanup_complete && r.native_called && r.native_status == IFN_OK && !r.reason);
    assert(ifn_serving_cancel(t.server, id, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
           IFN_SERVING_TOO_LATE);
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    ifn_serving_id replacement = ifn_serving_test_submit(&t, "alice");
    assert(replacement.slot == id.slot && replacement.generation != id.generation);
    assert(ifn_serving_cancel(t.server, id, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
           IFN_SERVING_STALE);
    ifn_serving_test_dispatch(&t, replacement);
    ifn_serving_test_step(&t);
    assert(ifn_serving_test_get(&t, replacement).native_status == IFN_OK);
    assert(ifn_serving_retire(t.server, replacement) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_limits(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    ifn_serving_test_start(&t);
    char principal[] = "alice";
    ifn_serving_envelope initial = ifn_serving_test_envelope(&t, principal);
    ifn_serving_id a;
    assert(ifn_serving_submit(t.server, &initial, &a) == IFN_SERVING_OK);
    memset(principal, 'X', sizeof principal - 1); /* admission copied identity */
    ifn_serving_id b = ifn_serving_test_submit(&t, "alice");
    ifn_serving_envelope e = ifn_serving_test_envelope(&t, "alice");
    ifn_serving_id rejected;
    assert(ifn_serving_submit(t.server, &e, &rejected) == IFN_SERVING_PRINCIPAL_FULL);
    e.release(e.owner, e.owner);
    ifn_serving_id c = ifn_serving_test_submit(&t, "bob");
    e = ifn_serving_test_envelope(&t, "carol");
    assert(ifn_serving_submit(t.server, &e, &rejected) == IFN_SERVING_GLOBAL_FULL);
    e.release(e.owner, e.owner);
    ifn_serving_test_dispatch(&t, a);
    ifn_serving_test_step(&t);
    e = ifn_serving_test_envelope(&t, "alice");
    assert(ifn_serving_submit(t.server, &e, &rejected) == IFN_SERVING_PRINCIPAL_FULL);
    e.release(e.owner, e.owner); /* completed but draining still charged */
    assert(ifn_serving_retire(t.server, b) == IFN_SERVING_OK);
    assert(ifn_serving_retire(t.server, c) == IFN_SERVING_OK);
    assert(atomic_load(&t.creates) == 1);
    assert(ifn_serving_retire(t.server, a) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_queued_deadline(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    ifn_serving_test_start(&t);
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    atomic_store(&t.now, 1100);
    ifn_serving_tick(t.server);
    ifn_serving_result r = ifn_serving_test_get(&t, id);
    assert(r.reason == IFN_SERVING_REASON_DEADLINE && r.cleanup_complete && !r.native_called);
    assert(!atomic_load(&t.creates));
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_cancel_at(unsigned stage, bool detached, bool expired) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.pause = stage;
    ifn_serving_test_start(&t);
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    ifn_serving_test_dispatch(&t, id);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, stage);
    if (expired) {
        atomic_store(&t.now, 10000);
        ifn_serving_tick(t.server);
    } else if (detached)
        assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    else
        assert(ifn_serving_cancel(t.server, id, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
               IFN_SERVING_OK);
    assert(ifn_serving_worker_unbind(t.server) == IFN_SERVING_BUSY);
    assert(ifn_serving_destroy(&t.server) == IFN_SERVING_BUSY);
    assert(t.owners == 1); /* detach cannot free a live worker envelope */
    ifn_serving_test_release(&t, stage);
    assert(!pthread_join(worker, NULL));
    if (detached) {
        ifn_serving_poll(t.server);
        assert(!t.owners);
    } else {
        ifn_serving_result r = ifn_serving_test_get(&t, id);
        assert(r.cleanup_complete &&
               r.reason == (expired ? IFN_SERVING_REASON_DEADLINE : IFN_SERVING_REASON_CANCEL));
        assert(stage != IFN_TEST_CREATE || !r.native_called);
        assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    }
    assert(ifn_serving_ready(t.server));
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_late_cancel(unsigned stage) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.pause = stage;
    ifn_serving_test_start(&t);
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    ifn_serving_test_dispatch(&t, id);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, stage);
    uint32_t disposition;
    assert(ifn_serving_cancel(t.server, id, IFN_SERVING_REASON_CANCEL, &disposition, NULL) ==
           IFN_SERVING_TOO_LATE);
    ifn_serving_test_release(&t, stage);
    assert(!pthread_join(worker, NULL));
    ifn_serving_result r = ifn_serving_test_get(&t, id);
    assert(r.native_status == IFN_OK && !r.reason && r.native_finish == IFN_FINISH_EOS_V1);
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_provider_failures(void) {
    for (unsigned mode = 0; mode < 6; mode++) {
        ifn_serving_test t;
        ifn_serving_test_init(&t);
        if (mode == 0)
            t.create_fail = IFN_BUSY;
        if (mode == 1)
            t.run_fail = IFN_GPU_ERROR;
        if (mode == 2)
            t.result_fail = IFN_GPU_ERROR;
        if (mode == 3)
            t.bad_event = 1;
        if (mode == 4)
            atomic_store(&t.notify_fail, true);
        if (mode == 5)
            t.bad_result = 1;
        ifn_serving_test_start(&t);
        ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
        ifn_serving_test_dispatch(&t, id);
        ifn_serving_test_step(&t);
        assert(!ifn_serving_ready(t.server));
        ifn_serving_result r = ifn_serving_test_get(&t, id);
        assert(r.cleanup_complete);
        assert(r.reason == (mode == 4 ? IFN_SERVING_REASON_NOTIFY : IFN_SERVING_REASON_PROVIDER));
        assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
        ifn_serving_test_end(&t);
    }
}

static void ifn_serving_test_backpressure(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.events = 5;
    ifn_serving_test_start(&t);
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    ifn_serving_test_dispatch(&t, id);
    ifn_serving_test_step(&t);
    ifn_serving_result r = ifn_serving_test_get(&t, id);
    assert(r.cleanup_complete && r.reason == IFN_SERVING_REASON_BACKPRESSURE);
    assert(r.native_status == IFN_CANCELLED && ifn_serving_ack(t.server));
    assert(ifn_serving_ready(t.server));
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

/* A worker paused in provider close still owns the job's borrowed inputs. */
static void ifn_serving_test_retire_during_close(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.pause = IFN_TEST_CLOSE;
    ifn_serving_test_start(&t);
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    ifn_serving_test_dispatch(&t, id);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, IFN_TEST_CLOSE);
    size_t live = t.live, bytes = t.bytes;
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    ifn_serving_poll(t.server);
    assert(t.owners == 1 && t.live == live && t.bytes == bytes);
    ifn_serving_test_release(&t, IFN_TEST_CLOSE);
    assert(!pthread_join(worker, NULL));
    ifn_serving_poll(t.server);
    assert(!t.owners && t.live + 1 == live);
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_STALE);
    ifn_serving_id next = ifn_serving_test_submit(&t, "alice");
    assert(next.slot == id.slot && next.generation != id.generation);
    ifn_serving_result result;
    assert(ifn_serving_result_get(t.server, id, &result) == IFN_SERVING_STALE);
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_STALE);
    assert(ifn_serving_cancel(t.server, id, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
           IFN_SERVING_STALE);
    assert(ifn_serving_result_get(t.server, next, &result) == IFN_SERVING_NOT_READY);
    assert(ifn_serving_retire(t.server, next) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

/* Retirement must survive repeated cleanup failure without freeing live input. */
static void ifn_serving_test_detached_cleanup(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.close_fail = 2;
    ifn_serving_test_start(&t);
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    ifn_serving_test_dispatch(&t, id);
    assert(ifn_serving_worker_step(t.server) == IFN_SERVING_PROVIDER_ERROR);
    assert(!ifn_serving_test_get(&t, id).cleanup_complete);
    size_t live = t.live, bytes = t.bytes;
    for (unsigned i = 0; i < 3; i++) {
        assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
        ifn_serving_poll(t.server);
        assert(t.owners == 1 && t.live == live && t.bytes == bytes);
    }
    assert(ifn_serving_worker_step(t.server) == IFN_SERVING_PROVIDER_ERROR);
    ifn_serving_poll(t.server);
    assert(t.owners == 1 && t.live == live && t.bytes == bytes);
    assert(ifn_serving_worker_step(t.server) == IFN_SERVING_OK);
    ifn_serving_poll(t.server);
    assert(!t.owners && t.live + 1 == live);
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_STALE);
    ifn_serving_poll(t.server);
    assert(!t.owners && atomic_load(&t.runs) == 1 && atomic_load(&t.closes) == 3);
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_cleanup_retry(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.close_fail = 1;
    t.run_fail = IFN_GPU_ERROR;
    ifn_serving_test_start(&t);
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    ifn_serving_test_dispatch(&t, id);
    assert(ifn_serving_worker_step(t.server) == IFN_SERVING_PROVIDER_ERROR);
    ifn_serving_result r = ifn_serving_test_get(&t, id);
    assert(!r.cleanup_complete && r.error.provider_code == 111 &&
           r.cleanup_error.provider_code == 222);
    assert(!ifn_serving_ready(t.server));
    assert(ifn_serving_worker_unbind(t.server) == IFN_SERVING_BUSY);
    char data[8];
    size_t bytes;
    uint32_t kind;
    uint64_t sequence;
    while (ifn_serving_read(t.server, id, data, sizeof data, &bytes, &kind, &sequence) ==
           IFN_SERVING_OK) {
    }
    assert(!ifn_serving_ack(t.server));
    assert(ifn_serving_worker_step(t.server) == IFN_SERVING_OK);
    assert(ifn_serving_ack(t.server)); /* observed terminal, but cleanup publication is new */
    r = ifn_serving_test_get(&t, id);
    assert(r.cleanup_complete && r.close_status == IFN_GPU_ERROR);
    assert(atomic_load(&t.runs) == 1 && atomic_load(&t.closes) == 2);
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_allocation_failures(void) {
    for (size_t fail = 1; fail <= 3; fail++) {
        ifn_serving_test t;
        ifn_serving_test_init(&t);
        t.fail_at = fail;
        ifn_serving_config c = ifn_serving_test_config(&t);
        ifn_serving_status status = ifn_serving_create(&c, &t.server);
        if (fail < 3)
            assert(status == IFN_SERVING_MEMORY && !t.server);
        else {
            assert(status == IFN_SERVING_OK);
            assert(ifn_serving_worker_bind(t.server, &ifn_serving_test_api, &t.model, &t.session) ==
                   IFN_SERVING_OK);
            ifn_serving_envelope e = ifn_serving_test_envelope(&t, "alice");
            ifn_serving_id id;
            assert(ifn_serving_submit(t.server, &e, &id) == IFN_SERVING_MEMORY);
            e.release(e.owner, e.owner);
            t.fail_at = 0;
            id = ifn_serving_test_submit(&t, "alice");
            assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
        }
        ifn_serving_test_end(&t);
    }
}

static void ifn_serving_test_shutdown(unsigned stage) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.pause = stage;
    ifn_serving_test_start(&t);
    ifn_serving_id a = ifn_serving_test_submit(&t, "alice");
    ifn_serving_id b = ifn_serving_test_submit(&t, "bob");
    ifn_serving_test_dispatch(&t, a);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, stage);
    ifn_serving_shutdown(t.server);
    assert(!ifn_serving_ready(t.server));
    assert(ifn_serving_test_get(&t, b).reason == IFN_SERVING_REASON_SHUTDOWN);
    ifn_serving_test_release(&t, stage);
    assert(!pthread_join(worker, NULL));
    assert(atomic_load(&t.creates) == 1);
    assert(ifn_serving_retire(t.server, a) == IFN_SERVING_OK);
    assert(ifn_serving_retire(t.server, b) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_wake_race(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.pause = IFN_TEST_NOTIFY;
    ifn_serving_test_start(&t);
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    ifn_serving_test_dispatch(&t, id);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, IFN_TEST_NOTIFY);
    assert(ifn_serving_ack(t.server)); /* publication preceded a delayed notification */
    char buffer[8];
    size_t bytes;
    uint32_t kind;
    uint64_t sequence;
    assert(ifn_serving_read(t.server, id, buffer, sizeof buffer, &bytes, &kind, &sequence) ==
           IFN_SERVING_OK);
    assert(!ifn_serving_ack(t.server));
    ifn_serving_test_release(&t, IFN_TEST_NOTIFY);
    assert(!pthread_join(worker, NULL));
    assert(ifn_serving_ack(t.server));
    assert(atomic_load(&t.notices) >= 2);
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_rejected_requests(void) {
    const ifn_status failures[] = {IFN_INVALID_ARGUMENT, IFN_OUT_OF_MEMORY, IFN_UNSUPPORTED,
                                   IFN_LIMIT};
    for (size_t i = 0; i < sizeof failures / sizeof *failures; i++) {
        ifn_serving_test t;
        ifn_serving_test_init(&t);
        ifn_serving_test_start(&t);
        t.create_fail = failures[i];
        ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
        ifn_serving_test_dispatch(&t, id);
        ifn_serving_test_step(&t);
        ifn_serving_result r = ifn_serving_test_get(&t, id);
        assert(r.reason == IFN_SERVING_REASON_REJECTED && r.native_status == failures[i]);
        assert(!r.native_called && r.cleanup_complete && ifn_serving_ready(t.server));
        assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
        t.create_fail = IFN_OK;
        id = ifn_serving_test_submit(&t, "alice");
        ifn_serving_test_dispatch(&t, id);
        ifn_serving_test_step(&t);
        assert(ifn_serving_test_get(&t, id).native_status == IFN_OK);
        assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
        ifn_serving_test_end(&t);
    }
}

static void ifn_serving_test_before_native(void) {
    for (unsigned before_create = 0; before_create < 3; before_create++) {
        ifn_serving_test t;
        ifn_serving_test_init(&t);
        ifn_serving_test_start(&t);
        ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
        ifn_serving_test_dispatch(&t, id);
        if (before_create == 2)
            assert(ifn_serving_cancel(t.server, id, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
                   IFN_SERVING_OK);
        else if (before_create)
            atomic_store(&t.now, 10000);
        else
            t.create_advance = 9000;
        ifn_serving_test_step(&t);
        ifn_serving_result r = ifn_serving_test_get(&t, id);
        assert(r.reason ==
                   (before_create == 2 ? IFN_SERVING_REASON_CANCEL : IFN_SERVING_REASON_DEADLINE) &&
               !r.native_called && r.cleanup_complete);
        assert(atomic_load(&t.creates) == !before_create && !atomic_load(&t.runs));
        assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
        ifn_serving_test_end(&t);
    }
}

static void ifn_serving_test_registry_full(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    ifn_serving_test_start(&t);
    const char *principals[] = {"a", "b", "c", "d"};
    ifn_serving_id ids[4];
    for (unsigned i = 0; i < 4; i++) {
        ids[i] = ifn_serving_test_submit(&t, principals[i]);
        ifn_serving_test_dispatch(&t, ids[i]);
        ifn_serving_test_step(&t);
        assert(ifn_serving_test_get(&t, ids[i]).cleanup_complete);
    }
    ifn_serving_envelope e = ifn_serving_test_envelope(&t, "e");
    ifn_serving_id id;
    assert(ifn_serving_submit(t.server, &e, &id) == IFN_SERVING_GLOBAL_FULL);
    e.release(e.owner, e.owner);
    for (unsigned i = 0; i < 4; i++)
        assert(ifn_serving_retire(t.server, ids[i]) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_invalid(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    ifn_serving_config c = ifn_serving_test_config(&t);
    c.ring_slots = 3;
    assert(ifn_serving_create(&c, &t.server) == IFN_SERVING_INVALID);
    c = ifn_serving_test_config(&t);
    c.retained = 1025;
    assert(ifn_serving_create(&c, &t.server) == IFN_SERVING_INVALID);
    ifn_serving_test_start(&t);
    ifn_serving_envelope e = ifn_serving_test_envelope(&t, "alice");
    ifn_serving_id id;
    ((ifn_infer_request_config_v1 *)e.request)->cache_scope = (ifn_infer_bytes){"not-admitted", 12};
    assert(ifn_serving_submit(t.server, &e, &id) == IFN_SERVING_INVALID);
    ((ifn_infer_request_config_v1 *)e.request)->cache_scope = (ifn_infer_bytes){0};
    e.owned_bytes = 5000;
    assert(ifn_serving_submit(t.server, &e, &id) == IFN_SERVING_INVALID);
    e.release(e.owner, e.owner);
    assert(ifn_serving_worker_unbind(t.server) == IFN_SERVING_OK);
    t.features = 0;
    assert(ifn_serving_worker_bind(t.server, &ifn_serving_test_api, &t.model, &t.session) ==
           IFN_SERVING_PROVIDER_ERROR);
    t.features = IFN_INFER_CAP_TEXT_CHAT;
    t.session_features = 0;
    assert(ifn_serving_worker_bind(t.server, &ifn_serving_test_api, &t.model, &t.session) ==
           IFN_SERVING_PROVIDER_ERROR);
    ifn_infer_api_v1 invalid = ifn_serving_test_api;
    invalid.request_cancel = NULL;
    assert(ifn_serving_worker_bind(t.server, &invalid, &t.model, &t.session) ==
           IFN_SERVING_INVALID);
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_one_slot(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.pause = IFN_TEST_RUN;
    ifn_serving_test_start(&t);
    ifn_serving_id a = ifn_serving_test_submit(&t, "alice");
    ifn_serving_id b = ifn_serving_test_submit(&t, "bob");
    ifn_serving_test_dispatch(&t, a);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, IFN_TEST_RUN);
    ifn_serving_id unavailable;
    assert(ifn_serving_dispatch(t.server, &unavailable) == IFN_SERVING_BUSY);
    assert(ifn_serving_worker_step(t.server) == IFN_SERVING_BUSY);
    ifn_serving_test_release(&t, IFN_TEST_RUN);
    assert(!pthread_join(worker, NULL));
    ifn_serving_test_dispatch(&t, b);
    ifn_serving_test_step(&t);
    assert(atomic_load(&t.runs) == 2);
    assert(ifn_serving_retire(t.server, a) == IFN_SERVING_OK);
    assert(ifn_serving_retire(t.server, b) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

typedef struct {
    ifn_serving_test *test;
    ifn_serving_id id;
    ifn_serving_status status;
} ifn_serving_test_cancel_task;

static void *ifn_serving_test_cancel_thread(void *context) {
    ifn_serving_test_cancel_task *task = context;
    task->status =
        ifn_serving_cancel(task->test->server, task->id, IFN_SERVING_REASON_CANCEL, NULL, NULL);
    return NULL;
}

static void ifn_serving_test_cancel_close_race(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.pause = IFN_TEST_RUN | IFN_TEST_CANCEL | IFN_TEST_RESULT;
    ifn_serving_test_start(&t);
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    ifn_serving_test_dispatch(&t, id);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, IFN_TEST_RUN);
    ifn_serving_test_cancel_task task = {&t, id, IFN_SERVING_INVALID};
    pthread_t loop;
    assert(!pthread_create(&loop, NULL, ifn_serving_test_cancel_thread, &task));
    ifn_serving_test_wait(&t, IFN_TEST_CANCEL);
    ifn_serving_test_release(&t, IFN_TEST_RUN);
    ifn_serving_test_wait(&t, IFN_TEST_RESULT);
    assert(!atomic_load(&t.closes)); /* cancel owns the published pointer */
    ifn_serving_test_release(&t, IFN_TEST_RESULT);
    ifn_serving_test_release(&t, IFN_TEST_CANCEL);
    assert(!pthread_join(loop, NULL));
    assert(!pthread_join(worker, NULL));
    assert(task.status == IFN_SERVING_TOO_LATE);
    ifn_serving_result r = ifn_serving_test_get(&t, id);
    assert(r.native_status == IFN_CANCELLED && r.reason == IFN_SERVING_REASON_CANCEL &&
           r.cleanup_complete);
    assert(ifn_serving_ready(t.server));
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_control_failure(bool poisoned) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.pause = IFN_TEST_RUN;
    if (poisoned)
        t.error_flags = IFN_INFER_ERR_SESSION_POISONED;
    else
        t.cancel_fail = IFN_GPU_ERROR;
    ifn_serving_test_start(&t);
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    ifn_serving_test_dispatch(&t, id);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, IFN_TEST_RUN);
    ifn_serving_status status =
        ifn_serving_cancel(t.server, id, IFN_SERVING_REASON_CANCEL, NULL, NULL);
    assert(status == (poisoned ? IFN_SERVING_OK : IFN_SERVING_PROVIDER_ERROR));
    ifn_serving_test_release(&t, IFN_TEST_RUN);
    assert(!pthread_join(worker, NULL));
    ifn_serving_result result = ifn_serving_test_get(&t, id);
    assert(!ifn_serving_ready(t.server) && result.cleanup_complete);
    if (poisoned)
        assert(result.error.flags & IFN_INFER_ERR_SESSION_POISONED);
    else
        assert(result.cancel_status == IFN_GPU_ERROR &&
               result.cancel_error.status == IFN_GPU_ERROR);
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

/* A stopping active job leaves the server ready: new work is admitted and
 * queues behind it. Mode 0: a clean cancellation, then the queued job runs.
 * Mode 1: the cancelled run reports a poisoned session. Mode 2: a second
 * native cancel fails. Both leave the session unusable, and the queued job
 * fails as a provider fault without reaching the provider. */
static void ifn_serving_test_admit_while_cancelling(unsigned mode) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.pause = IFN_TEST_RUN;
    ifn_serving_test_start(&t);
    ifn_serving_id a = ifn_serving_test_submit(&t, "alice"), next;
    ifn_serving_test_dispatch(&t, a);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, IFN_TEST_RUN);
    assert(ifn_serving_cancel(t.server, a, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
           IFN_SERVING_OK);
    assert(ifn_serving_ready(t.server));
    ifn_serving_metrics m;
    assert(ifn_serving_metrics_get(t.server, &m) == IFN_SERVING_OK && m.ready && m.active);
    ifn_serving_id b = ifn_serving_test_submit(&t, "bob"); /* was NOT_READY */
    assert(ifn_serving_dispatch(t.server, &next) == IFN_SERVING_BUSY);
    if (mode == 1)
        t.error_flags = IFN_INFER_ERR_SESSION_POISONED;
    if (mode == 2) {
        t.cancel_fail = IFN_GPU_ERROR;
        assert(ifn_serving_cancel(t.server, a, IFN_SERVING_REASON_DEADLINE, NULL, NULL) ==
               IFN_SERVING_PROVIDER_ERROR);
        assert(!ifn_serving_ready(t.server));
    }
    ifn_serving_test_release(&t, IFN_TEST_RUN);
    assert(!pthread_join(worker, NULL));
    ifn_serving_result r = ifn_serving_test_get(&t, a);
    assert(r.cleanup_complete && r.native_called && r.native_status == IFN_CANCELLED);
    assert(r.reason == IFN_SERVING_REASON_CANCEL);
    if (!mode) {
        assert(ifn_serving_ready(t.server));
        t.error_flags = 0;
        ifn_serving_test_dispatch(&t, b);
        ifn_serving_test_step(&t);
        r = ifn_serving_test_get(&t, b);
        assert(r.cleanup_complete && !r.reason && r.native_status == IFN_OK);
        assert(atomic_load(&t.runs) == 2);
    } else {
        assert(mode != 1 || r.error.flags & IFN_INFER_ERR_SESSION_POISONED);
        assert(mode != 2 || r.cancel_status == IFN_GPU_ERROR);
        assert(!ifn_serving_ready(t.server));
        assert(ifn_serving_dispatch(t.server, &next) == IFN_SERVING_NOT_READY);
        r = ifn_serving_test_get(&t, b);
        assert(r.cleanup_complete && r.reason == IFN_SERVING_REASON_PROVIDER && !r.native_called);
        assert(atomic_load(&t.runs) == 1 && atomic_load(&t.creates) == 1);
        ifn_serving_envelope e = ifn_serving_test_envelope(&t, "carol");
        assert(ifn_serving_submit(t.server, &e, &next) == IFN_SERVING_NOT_READY);
        e.release(e.owner, e.owner);
    }
    assert(ifn_serving_retire(t.server, a) == IFN_SERVING_OK);
    assert(ifn_serving_retire(t.server, b) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_unresponsive(const char *path) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.pause = IFN_TEST_RUN;
    ifn_serving_test_start(&t);
    pid_t child = fork();
    assert(child >= 0);
    if (!child)
        for (;;)
            pause();
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    ifn_serving_test_dispatch(&t, id);
    (void)ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, IFN_TEST_RUN);
    ifn_serving_shutdown(t.server);
    assert(ifn_serving_worker_unbind(t.server) == IFN_SERVING_BUSY);
    assert(ifn_serving_destroy(&t.server) == IFN_SERVING_BUSY);
    ifn_serving_result result;
    assert(ifn_serving_result_get(t.server, id, &result) == IFN_SERVING_NOT_READY);
    FILE *f = fopen(path, "w");
    assert(f);
    fprintf(f, "[%ld,%ld]\n", (long)getpid(), (long)child);
    assert(!fclose(f));
    /* Intentionally unresponsive fake provider, only inside owned subprocess. */
    for (;;)
        pause();
}

typedef struct {
    ifn_infer_emit_fn emit;
    void *context;
} ifn_serving_test_timed;

static uint32_t ifn_serving_test_timed_emit(void *context, const ifn_infer_event_v1 *event) {
    ifn_serving_test *t = ifn_serving_test_current;
    atomic_fetch_add(&t->now, 100);
    ifn_serving_test_timed *timed = context;
    return timed->emit(timed->context, event);
}

static ifn_status ifn_serving_test_timed_run(ifn_infer_request *request, ifn_infer_emit_fn emit,
                                             void *context, ifn_infer_error_v1 *error) {
    ifn_serving_test_timed timed = {emit, context};
    return ifn_serving_test_run(request, ifn_serving_test_timed_emit, &timed, error);
}

static ifn_status ifn_serving_test_timed_result(const ifn_infer_request *request,
                                                ifn_infer_result_v1 *out,
                                                ifn_infer_error_v1 *error) {
    ifn_status status = ifn_serving_test_result(request, out, error);
    out->timing_valid = IFN_INFER_TIME_RUN | IFN_INFER_TIME_PREFILL;
    out->run_ns = 200;
    out->prefill_ns = 100;
    return status;
}

static void ifn_serving_test_metrics(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.create_advance = 200;
    ifn_serving_config config = ifn_serving_test_config(&t);
    assert(ifn_serving_create(&config, &t.server) == IFN_SERVING_OK);
    ifn_infer_api_v1 api = ifn_serving_test_api;
    api.request_run = ifn_serving_test_timed_run;
    api.request_result = ifn_serving_test_timed_result;
    assert(ifn_serving_worker_bind(t.server, &api, &t.model, &t.session) == IFN_SERVING_OK);
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    atomic_fetch_add(&t.now, 50);
    ifn_serving_test_dispatch(&t, id);
    ifn_serving_metrics metrics;
    assert(ifn_serving_metrics_get(t.server, &metrics) == IFN_SERVING_OK);
    assert(metrics.active == 1 && metrics.retained == 1 && metrics.admitted == 1);
    assert(!metrics.queued && !metrics.retired);
    ifn_serving_test_step(&t);
    ifn_serving_result result = ifn_serving_test_get(&t, id);
    assert(result.queue_ns == 50 && result.first_output && result.first_output_ns == 350);
    assert(result.run_ns == 300 && result.decode_valid && result.decode_ns == 100);
    assert(ifn_serving_metrics_get(t.server, &metrics) == IFN_SERVING_OK && !metrics.retired);
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    for (unsigned repeat = 0; repeat < 2; repeat++) {
        ifn_serving_poll(t.server);
        assert(ifn_serving_metrics_get(t.server, &metrics) == IFN_SERVING_OK);
        assert(metrics.retired == 1 && metrics.outcomes[IFN_SERVING_REASON_NONE] == 1);
        assert(metrics.input_tokens == 12 && metrics.generated_tokens == 3);
        assert(metrics.decode_tokens == 3 && metrics.decode_ns == 100);
        assert(metrics.queue_wait.sum_ns == 50 && metrics.first_output.sum_ns == 350);
        assert(metrics.run.sum_ns == 300 && metrics.run.count == 1);
        for (unsigned i = 0; i < IFN_SERVING_METRIC_BUCKETS; i++)
            assert(metrics.queue_wait.buckets[i] == 1);
    }
    assert(ifn_serving_metrics_get(NULL, &metrics) == IFN_SERVING_INVALID);
    assert(ifn_serving_metrics_get(t.server, NULL) == IFN_SERVING_INVALID);
    assert(ifn_serving_histogram_bound_ns(IFN_SERVING_METRIC_BUCKETS) == UINT64_MAX);
    ifn_serving_test_end(&t);
}

static ifn_status ifn_serving_test_huge_result(const ifn_infer_request *request,
                                               ifn_infer_result_v1 *out,
                                               ifn_infer_error_v1 *error) {
    ifn_status status = ifn_serving_test_result(request, out, error);
    out->input_tokens = out->generated_tokens = UINT64_MAX;
    out->timing_valid = IFN_INFER_TIME_RUN | IFN_INFER_TIME_PREFILL;
    out->run_ns = 1;
    out->prefill_ns = 2; /* invalid optional timing must not invent decode time */
    return status;
}

static void ifn_serving_test_metrics_saturation(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    ifn_serving_config config = ifn_serving_test_config(&t);
    assert(ifn_serving_create(&config, &t.server) == IFN_SERVING_OK);
    ifn_infer_api_v1 api = ifn_serving_test_api;
    api.request_result = ifn_serving_test_huge_result;
    assert(ifn_serving_worker_bind(t.server, &api, &t.model, &t.session) == IFN_SERVING_OK);
    for (unsigned i = 0; i < 2; i++) {
        ifn_serving_envelope e = ifn_serving_test_envelope(&t, "alice");
        ((ifn_serving_test_owner *)e.owner)->request.max_output_tokens = UINT64_MAX;
        ifn_serving_id id;
        assert(ifn_serving_submit(t.server, &e, &id) == IFN_SERVING_OK);
        ifn_serving_test_dispatch(&t, id);
        ifn_serving_test_step(&t);
        assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    }
    ifn_serving_metrics m;
    assert(ifn_serving_metrics_get(t.server, &m) == IFN_SERVING_OK);
    assert(m.input_tokens == UINT64_MAX && m.generated_tokens == UINT64_MAX);
    assert(!m.decode_ns && !m.decode_tokens && m.retired == 2);
    ifn_serving_test_end(&t);
}

static ifn_status ifn_serving_test_prepare_input(void *owner, ifn_infer_error_v1 *error) {
    (void)error;
    ifn_serving_test_owner *o = owner;
    ifn_serving_test_pause(o->test, IFN_TEST_CREATE);
    return IFN_OK;
}

static void ifn_serving_test_cancel_prepare(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.pause = IFN_TEST_CREATE;
    ifn_serving_test_start(&t);
    ifn_serving_envelope e = ifn_serving_test_envelope(&t, "prepare");
    e.prepare = ifn_serving_test_prepare_input;
    ifn_serving_id id;
    assert(ifn_serving_submit(t.server, &e, &id) == IFN_SERVING_OK);
    ifn_serving_test_dispatch(&t, id);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, IFN_TEST_CREATE);
    assert(ifn_serving_cancel(t.server, id, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
           IFN_SERVING_OK);
    ifn_serving_test_release(&t, IFN_TEST_CREATE);
    assert(!pthread_join(worker, NULL));
    ifn_serving_result r = ifn_serving_test_get(&t, id);
    assert(!r.native_called && !atomic_load(&t.creates) && r.reason == IFN_SERVING_REASON_CANCEL);
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static unsigned ifn_serving_test_retirement_count;
static ifn_serving_id ifn_serving_test_retirement_id;
static ifn_serving_result ifn_serving_test_retirement_result;

static void ifn_serving_test_retired(void *context, ifn_serving_id id,
                                     const ifn_serving_result *r) {
    ifn_serving_test *t = context;
    assert(t->owners == 1 && r->cleanup_complete);
    ifn_serving_test_retirement_count++;
    ifn_serving_test_retirement_id = id;
    ifn_serving_test_retirement_result = *r;
}

static void ifn_serving_test_retirement(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    ifn_serving_config c = ifn_serving_test_config(&t);
    c.retired = ifn_serving_test_retired;
    assert(ifn_serving_create(&c, &t.server) == IFN_SERVING_OK);
    assert(ifn_serving_worker_bind(t.server, &ifn_serving_test_api, &t.model, &t.session) ==
           IFN_SERVING_OK);
    ifn_serving_id first;
    for (unsigned i = 0; i < 2; i++) {
        ifn_serving_envelope e = ifn_serving_test_envelope(&t, "retirement");
        ifn_serving_id id;
        assert(ifn_serving_submit(t.server, &e, &id) == IFN_SERVING_OK);
        if (!i)
            first = id;
        else
            assert(id.generation != first.generation);
        ifn_serving_test_dispatch(&t, id);
        ifn_serving_test_step(&t);
        assert(ifn_serving_test_retirement_count == i);
        assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
        assert(ifn_serving_test_retirement_count == i + 1);
        assert(ifn_serving_test_retirement_id.generation == id.generation);
        assert(ifn_serving_test_retirement_result.input_tokens == 12);
        assert(ifn_serving_test_retirement_result.generated_tokens == 3);
        ifn_serving_poll(t.server);
        ifn_serving_poll(t.server);
        assert(ifn_serving_test_retirement_count == i + 1 && !t.owners);
    }
    ifn_serving_test_end(&t);
}

static void ifn_serving_test_prefix_policy(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    ifn_serving_config c = ifn_serving_test_config(&t);
    c.prefix_cache = 2;
    assert(ifn_serving_create(&c, &t.server) == IFN_SERVING_INVALID);
    c.prefix_cache = 1;
    assert(ifn_serving_create(&c, &t.server) == IFN_SERVING_OK);
    assert(ifn_serving_worker_bind(t.server, &ifn_serving_test_api, &t.model, &t.session) ==
           IFN_SERVING_PROVIDER_ERROR);
    t.features |= IFN_INFER_CAP_PREFIX_CACHE;
    assert(ifn_serving_worker_bind(t.server, &ifn_serving_test_api, &t.model, &t.session) ==
           IFN_SERVING_OK);
    char principal[] = "alice";
    ifn_serving_envelope e = ifn_serving_test_envelope(&t, principal);
    ifn_serving_id id;
    ((ifn_infer_request_config_v1 *)e.request)->cache_scope = (ifn_infer_bytes){"forged", 6};
    assert(ifn_serving_submit(t.server, &e, &id) == IFN_SERVING_INVALID);
    ((ifn_infer_request_config_v1 *)e.request)->cache_scope = (ifn_infer_bytes){0};
    ((ifn_infer_request_config_v1 *)e.request)->hdr.struct_size++;
    assert(ifn_serving_submit(t.server, &e, &id) == IFN_SERVING_INVALID);
    ((ifn_infer_request_config_v1 *)e.request)->hdr.struct_size--;
    assert(ifn_serving_submit(t.server, &e, &id) == IFN_SERVING_OK);
    memset(principal, 'X', 5);
    t.reused_tokens = 4;
    ifn_serving_test_dispatch(&t, id);
    ifn_serving_test_step(&t);
    assert(t.captured_scope_bytes == 5 && !memcmp(t.captured_scope, "alice", 5));
    assert(t.captured_required_features & IFN_INFER_CAP_PREFIX_CACHE);
    assert(!e.request->cache_scope.bytes); /* never mutate caller-owned options */
    ifn_serving_result result = ifn_serving_test_get(&t, id);
    assert(result.usage_valid && result.reused_tokens == 4 && !result.reason);
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    ifn_serving_metrics m;
    assert(ifn_serving_metrics_get(t.server, &m) == IFN_SERVING_OK);
    assert(m.prefix_cache_enabled && m.prefix_reuse_requests == 1 && m.prefix_reused_tokens == 4);
    ifn_serving_poll(t.server);
    assert(ifn_serving_metrics_get(t.server, &m) == IFN_SERVING_OK);
    assert(m.prefix_reused_tokens == 4); /* retirement accounts once */
    id = ifn_serving_test_submit(&t, "bob");
    t.reused_tokens = 0;
    ifn_serving_test_dispatch(&t, id);
    ifn_serving_test_step(&t);
    assert(t.captured_scope_bytes == 3 && !memcmp(t.captured_scope, "bob", 3));
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    id = ifn_serving_test_submit(&t, "alice");
    t.reused_tokens = 13; /* provider may not claim more reused input than it saw */
    ifn_serving_test_dispatch(&t, id);
    ifn_serving_test_step(&t);
    result = ifn_serving_test_get(&t, id);
    assert(!result.usage_valid && result.reason == IFN_SERVING_REASON_PROVIDER);
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    assert(ifn_serving_metrics_get(t.server, &m) == IFN_SERVING_OK);
    assert(m.prefix_reused_tokens == 4);
    ifn_serving_test_end(&t);
}

int main(int argc, char **argv) {
    if (argc == 3 && !strcmp(argv[1], "--unresponsive")) {
        ifn_serving_test_unresponsive(argv[2]);
        return 1;
    }
    assert(argc == 1);
    ifn_serving_test_retire_during_close();
    ifn_serving_test_detached_cleanup();
    ifn_serving_test_retirement();
    ifn_serving_test_cancel_prepare();
    ifn_serving_test_metrics();
    ifn_serving_test_metrics_saturation();
    ifn_serving_test_control_failure(false);
    ifn_serving_test_control_failure(true);
    for (unsigned mode = 0; mode < 3; mode++)
        ifn_serving_test_admit_while_cancelling(mode);
    ifn_serving_test_rejected_requests();
    ifn_serving_test_before_native();
    ifn_serving_test_registry_full();
    ifn_serving_test_invalid();
    ifn_serving_test_one_slot();
    ifn_serving_test_cancel_close_race();
    ifn_serving_test_prefix_policy();
    ifn_serving_test_basic();
    ifn_serving_test_limits();
    ifn_serving_test_queued_deadline();
    ifn_serving_test_cancel_at(IFN_TEST_CREATE, false, false);
    ifn_serving_test_cancel_at(IFN_TEST_RUN, false, false);
    ifn_serving_test_cancel_at(IFN_TEST_CREATE, true, false);
    ifn_serving_test_cancel_at(IFN_TEST_RUN, true, false);
    ifn_serving_test_cancel_at(IFN_TEST_CREATE, false, true);
    ifn_serving_test_cancel_at(IFN_TEST_RUN, false, true);
    ifn_serving_test_late_cancel(IFN_TEST_RESULT);
    ifn_serving_test_late_cancel(IFN_TEST_CLOSE);
    ifn_serving_test_provider_failures();
    ifn_serving_test_backpressure();
    ifn_serving_test_cleanup_retry();
    ifn_serving_test_allocation_failures();
    ifn_serving_test_shutdown(IFN_TEST_CREATE);
    ifn_serving_test_shutdown(IFN_TEST_RUN);
    ifn_serving_test_shutdown(IFN_TEST_CLOSE);
    ifn_serving_test_wake_race();
    puts("serving: lifecycle, ownership, bounded admission/output, cancellation, deadlines, "
         "cleanup and wake races passed");
    return 0;
}
