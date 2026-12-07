/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "serving_batch_provider.h"

static void ifn_serving_batch_start(ifn_serving_test *t, uint64_t wait) {
    ifn_serving_test_init(t);
    ifn_serving_batch_setup();
    ifn_serving_config c = ifn_serving_test_config(t);
    c.policy = IFN_SERVING_THROUGHPUT;
    strcpy(c.execution_profile, IFN_INFER_BATCH_PROFILE_MMA_V1);
    c.cohort_wait_ns = wait;
    assert(ifn_serving_create(&c, &t->server) == IFN_SERVING_OK);
    assert(ifn_serving_worker_bind(t->server, &ifn_serving_batch_provider, &t->model,
                                   &t->session) == IFN_SERVING_OK);
}

static ifn_serving_id ifn_serving_batch_submit(ifn_serving_test *t, const char *name) {
    ifn_serving_envelope e = ifn_serving_test_envelope(t, name);
    ((ifn_serving_test_owner *)e.owner)->request.extensions =
        (ifn_infer_array){&ifn_serving_batch_extension, 1, sizeof ifn_serving_batch_extension, 0};
    ifn_serving_id id;
    assert(ifn_serving_submit(t->server, &e, &id) == IFN_SERVING_OK);
    return id;
}

static void ifn_serving_batch_opaque_profile(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    ifn_serving_batch_setup();
    ifn_serving_config c = ifn_serving_test_config(&t);
    c.policy = IFN_SERVING_THROUGHPUT;
    /* The lifecycle treats this as an opaque identity, not a model enum. */
    const char profile[] = "another-provider-profile-v3";
    strcpy(c.execution_profile, profile);
    assert(ifn_serving_create(&c, &t.server) == IFN_SERVING_OK);
    assert(ifn_serving_worker_bind(t.server, &ifn_serving_batch_provider, &t.model, &t.session) ==
           IFN_SERVING_PROVIDER_ERROR);
    ifn_serving_batch_profile.execution_profile = (ifn_infer_bytes){profile, sizeof profile - 1};
    assert(ifn_serving_worker_bind(t.server, &ifn_serving_batch_provider, &t.model, &t.session) ==
           IFN_SERVING_OK);
    /* Mutating caller config cannot alter the accepted profile identity. */
    memset(c.execution_profile, 'x', sizeof c.execution_profile);
    ifn_serving_id id = ifn_serving_batch_submit(&t, "opaque");
    ifn_serving_test_dispatch(&t, id);
    ifn_serving_test_step(&t);
    assert(!ifn_serving_test_get(&t, id).reason);
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
    for (unsigned mode = 0; mode < 4; mode++) {
        c = ifn_serving_test_config(&t);
        c.policy = mode == 3 ? IFN_SERVING_LATENCY : IFN_SERVING_THROUGHPUT;
        if (mode == 1)
            memset(c.execution_profile, 'x', sizeof c.execution_profile);
        if (mode == 2)
            strcpy(c.execution_profile, "unsafe\r\nprofile");
        if (mode == 3)
            strcpy(c.execution_profile, profile);
        ifn_serving *invalid = NULL;
        assert(ifn_serving_create(&c, &invalid) == IFN_SERVING_INVALID && !invalid);
    }
}

static void ifn_serving_batch_basic(void) {
    ifn_serving_test t;
    ifn_serving_batch_start(&t, 10);
    ifn_serving_id a = ifn_serving_batch_submit(&t, "a"), tmp;
    assert(ifn_serving_dispatch(t.server, &tmp) == IFN_SERVING_EMPTY);
    ifn_serving_id b = ifn_serving_batch_submit(&t, "b");
    ifn_serving_test_dispatch(&t, a);
    ifn_serving_metrics m;
    assert(ifn_serving_metrics_get(t.server, &m) == IFN_SERVING_OK);
    assert(m.active == 2 && !m.queued);
    ifn_serving_test_step(&t);
    assert(ifn_serving_batch_runs == 1 && atomic_load(&t.creates) == 2);
    ifn_serving_id ids[] = {a, b};
    for (unsigned i = 0; i < 2; i++) {
        ifn_serving_result r = ifn_serving_test_get(&t, ids[i]);
        assert(!r.reason && r.usage_valid && r.generated_tokens == 3 && r.cleanup_complete &&
               !r.decode_valid);
        for (unsigned k = 0; k < 3; k++) {
            char data[8];
            size_t n;
            uint32_t kind;
            uint64_t seq;
            assert(ifn_serving_read(t.server, ids[i], data, sizeof data, &n, &kind, &seq) ==
                   IFN_SERVING_OK);
            assert(n == 2 && seq == k && !memcmp(data, "ok", 2));
        }
        assert(ifn_serving_retire(t.server, ids[i]) == IFN_SERVING_OK);
    }
    a = ifn_serving_batch_submit(&t, "solo");
    atomic_store(&t.now, 1011);
    ifn_serving_test_dispatch(&t, a);
    ifn_serving_test_step(&t);
    assert(ifn_serving_batch_runs == 2);
    assert(ifn_serving_retire(t.server, a) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_batch_cancel(unsigned pause) {
    ifn_serving_test t;
    ifn_serving_batch_start(&t, 0);
    ifn_serving_id a = ifn_serving_batch_submit(&t, "a"), b = ifn_serving_batch_submit(&t, "b");
    t.pause = pause;
    ifn_serving_test_dispatch(&t, a);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, pause);
    assert(ifn_serving_cancel(t.server, a, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
           IFN_SERVING_OK);
    assert(ifn_serving_ready(t.server)); /* lane cancellation is not worker failure */
    ifn_serving_test_release(&t, pause);
    assert(!pthread_join(worker, NULL));
    assert(ifn_serving_test_get(&t, a).reason == IFN_SERVING_REASON_CANCEL);
    ifn_serving_result r = ifn_serving_test_get(&t, b);
    assert(!r.reason && r.native_status == IFN_OK && r.generated_tokens == 3);
    assert(ifn_serving_retire(t.server, a) == IFN_SERVING_OK);
    assert(ifn_serving_retire(t.server, b) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_batch_slow_peer(void) {
    ifn_serving_test t;
    ifn_serving_batch_start(&t, 0);
    ifn_serving_batch_events[0] = 8;
    ifn_serving_batch_events[1] = 2;
    ifn_serving_id a = ifn_serving_batch_submit(&t, "slow"),
                   b = ifn_serving_batch_submit(&t, "fast");
    ifn_serving_test_dispatch(&t, a);
    ifn_serving_test_step(&t);
    assert(ifn_serving_test_get(&t, a).reason == IFN_SERVING_REASON_BACKPRESSURE);
    assert(!ifn_serving_test_get(&t, b).reason && ifn_serving_ready(t.server));
    assert(ifn_serving_retire(t.server, a) == IFN_SERVING_OK);
    assert(ifn_serving_retire(t.server, b) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_batch_cleanup(void) {
    ifn_serving_test t;
    ifn_serving_batch_start(&t, 0);
    ifn_serving_id a = ifn_serving_batch_submit(&t, "a"), b = ifn_serving_batch_submit(&t, "b");
    ifn_serving_test_dispatch(&t, a);
    ifn_serving_batch_retire_fail = 1;
    ifn_serving_batch_close_fail = 2;
    assert(ifn_serving_worker_step(t.server) == IFN_SERVING_PROVIDER_ERROR);
    ifn_serving_result before = ifn_serving_test_get(&t, a);
    assert(!before.cleanup_complete && !atomic_load(&t.closes));
    assert(ifn_serving_retire(t.server, a) == IFN_SERVING_OK);
    assert(ifn_serving_retire(t.server, b) == IFN_SERVING_OK);
    assert(t.owners == 2 && ifn_serving_worker_unbind(t.server) == IFN_SERVING_BUSY);
    assert(ifn_serving_worker_step(t.server) == IFN_SERVING_PROVIDER_ERROR);
    ifn_serving_result after = ifn_serving_test_get(&t, a);
    assert(!memcmp(&before, &after, sizeof before));
    assert(ifn_serving_worker_step(t.server) == IFN_SERVING_OK);
    ifn_serving_poll(t.server);
    assert(!t.owners && ifn_serving_batch_runs == 1);
    ifn_serving_test_end(&t);
}

static void ifn_serving_batch_deadline(void) {
    ifn_serving_test t;
    ifn_serving_batch_start(&t, 0);
    ifn_serving_envelope e = ifn_serving_test_envelope(&t, "expire");
    ((ifn_serving_test_owner *)e.owner)->request.extensions =
        (ifn_infer_array){&ifn_serving_batch_extension, 1, sizeof ifn_serving_batch_extension, 0};
    e.deadline_ns = 1001;
    ifn_serving_id a;
    assert(ifn_serving_submit(t.server, &e, &a) == IFN_SERVING_OK);
    ifn_serving_id b = ifn_serving_batch_submit(&t, "peer");
    t.create_advance = 2;
    ifn_serving_test_dispatch(&t, a);
    ifn_serving_test_step(&t);
    assert(ifn_serving_test_get(&t, a).reason == IFN_SERVING_REASON_DEADLINE);
    assert(!ifn_serving_test_get(&t, b).reason &&
           ifn_serving_test_get(&t, b).generated_tokens == 3);
    assert(ifn_serving_retire(t.server, a) == IFN_SERVING_OK);
    assert(ifn_serving_retire(t.server, b) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_batch_early_reuse(unsigned short_lane, bool cleanup_failure) {
    ifn_serving_test t;
    ifn_serving_batch_start(&t, 0);
    ifn_serving_batch_events[short_lane] = 1;
    ifn_serving_batch_events[1 - short_lane] = 3;
    ifn_serving_id ids[2] = {ifn_serving_batch_submit(&t, "a"), ifn_serving_batch_submit(&t, "b")};
    ifn_serving_id early = ids[short_lane], peer = ids[1 - short_lane], temporary;
    t.pause = IFN_TEST_BATCH_CONTINUE;
    ifn_serving_test_dispatch(&t, ids[0]);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, IFN_TEST_BATCH_CONTINUE);
    ifn_serving_result before = ifn_serving_test_get(&t, early), result;
    assert(before.cleanup_complete && !before.reason && before.generated_tokens == 1);
    assert(ifn_serving_result_get(t.server, peer, &result) == IFN_SERVING_NOT_READY);
    ifn_serving_metrics m;
    assert(ifn_serving_metrics_get(t.server, &m) == IFN_SERVING_OK && m.active == 1);
    assert(ifn_serving_cancel(t.server, early, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
           IFN_SERVING_TOO_LATE);
    assert(ifn_serving_retire(t.server, early) == IFN_SERVING_OK && t.owners == 1);
    ifn_serving_id next = ifn_serving_batch_submit(&t, "next");
    assert(next.slot == early.slot && next.generation != early.generation);
    assert(ifn_serving_result_get(t.server, early, &result) == IFN_SERVING_STALE);
    assert(ifn_serving_cancel(t.server, early, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
           IFN_SERVING_STALE);
    assert(ifn_serving_dispatch(t.server, &temporary) == IFN_SERVING_BUSY);
    if (cleanup_failure)
        ifn_serving_batch_close_fail = 2;
    ifn_serving_test_release(&t, IFN_TEST_BATCH_CONTINUE);
    assert(!pthread_join(worker, NULL));
    result = ifn_serving_test_get(&t, peer);
    assert(result.cleanup_complete && !result.reason && result.generated_tokens == 3);
    assert(ifn_serving_result_get(t.server, next, &result) == IFN_SERVING_NOT_READY);
    assert(atomic_load(&t.creates) == 2 && ifn_serving_batch_runs == 1);
    assert(ifn_serving_retire(t.server, peer) == IFN_SERVING_OK && t.owners == 1);
    if (cleanup_failure) {
        assert(!ifn_serving_ready(t.server));
        assert(ifn_serving_worker_unbind(t.server) == IFN_SERVING_BUSY);
        /* Retiring the peer polls the loop, which legitimately rejects queued
         * work on the unhealthy worker. Cleanup must not rewrite this NEW job. */
        ifn_serving_result queued = ifn_serving_test_get(&t, next);
        assert(queued.reason == IFN_SERVING_REASON_PROVIDER && !queued.native_called);
        assert(ifn_serving_worker_step(t.server) == IFN_SERVING_PROVIDER_ERROR);
        result = ifn_serving_test_get(&t, next);
        assert(!memcmp(&queued, &result, sizeof result));
        assert(ifn_serving_worker_step(t.server) == IFN_SERVING_OK);
        result = ifn_serving_test_get(&t, next);
        assert(!memcmp(&queued, &result, sizeof result));
    } else {
        ifn_serving_test_dispatch(&t, next);
        ifn_serving_test_step(&t);
        result = ifn_serving_test_get(&t, next);
        assert(!result.reason && result.cleanup_complete &&
               result.generated_tokens == ifn_serving_batch_events[0]);
        assert(ifn_serving_batch_runs == 2);
    }
    assert(ifn_serving_retire(t.server, next) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_serving_batch_detached_cleanup(void) {
    ifn_serving_test t;
    ifn_serving_batch_start(&t, 0);
    ifn_serving_id a = ifn_serving_batch_submit(&t, "a"), b = ifn_serving_batch_submit(&t, "b");
    ifn_serving_test_dispatch(&t, a);
    ifn_serving_batch_close_fail = 2;
    assert(ifn_serving_worker_step(t.server) == IFN_SERVING_PROVIDER_ERROR);
    ifn_serving_result before = ifn_serving_test_get(&t, a);
    assert(before.cleanup_complete && !before.reason && atomic_load(&t.closes) == 2);
    assert(!ifn_serving_test_get(&t, b).reason);
    assert(ifn_serving_retire(t.server, b) == IFN_SERVING_OK);
    ifn_serving_result after = ifn_serving_test_get(&t, a);
    assert(!memcmp(&before, &after, sizeof before));
    assert(ifn_serving_retire(t.server, a) == IFN_SERVING_OK && t.owners == 0);
    ifn_serving_metrics m;
    assert(ifn_serving_metrics_get(t.server, &m) == IFN_SERVING_OK && !m.active && !m.retained);
    assert(ifn_serving_worker_unbind(t.server) == IFN_SERVING_BUSY);
    assert(ifn_serving_worker_step(t.server) == IFN_SERVING_PROVIDER_ERROR);
    assert(ifn_serving_worker_step(t.server) == IFN_SERVING_OK);
    assert(ifn_serving_batch_runs == 1 && atomic_load(&t.closes) == 2);
    ifn_serving_test_end(&t);
}

static const ifn_infer_batch_lifecycle_api_v1 *ifn_serving_batch_bad_table;

static ifn_status ifn_serving_batch_bad_query(uint64_t id, uint32_t version, const void **out,
                                              ifn_infer_error_v1 *error) {
    if (id == IFN_INFER_EXT_BATCH_LIFECYCLE_API) {
        *out = ifn_serving_batch_bad_table;
        return *out ? IFN_OK : IFN_UNSUPPORTED;
    }
    return ifn_serving_batch_query(id, version, out, error);
}

static void ifn_serving_batch_negotiation(void) {
    for (unsigned mode = 0; mode < 8; mode++) {
        ifn_serving_test t;
        ifn_serving_test_init(&t);
        ifn_serving_batch_setup();
        ifn_serving_config c = ifn_serving_test_config(&t);
        c.policy = IFN_SERVING_THROUGHPUT;
        strcpy(c.execution_profile, IFN_INFER_BATCH_PROFILE_MMA_V1);
        assert(ifn_serving_create(&c, &t.server) == IFN_SERVING_OK);
        ifn_infer_batch_lifecycle_api_v1 bad = ifn_serving_batch_lifecycle;
        if (mode == 1)
            bad.struct_size--;
        if (mode == 2)
            bad.version++;
        if (mode == 3)
            bad.begin = NULL;
        if (mode == 4)
            bad.step = NULL;
        if (mode == 5)
            bad.retire = NULL;
        if (mode == 6)
            ifn_serving_batch_provider.struct_size = offsetof(ifn_infer_api_v1, query_extension);
        if (mode == 7)
            bad.struct_size = sizeof(uint32_t);
        ifn_serving_batch_bad_table = mode ? &bad : NULL;
        ifn_serving_batch_provider.query_extension = ifn_serving_batch_bad_query;
        assert(ifn_serving_worker_bind(t.server, &ifn_serving_batch_provider, &t.model,
                                       &t.session) == IFN_SERVING_PROVIDER_ERROR);
        assert(!ifn_serving_ready(t.server));
        ifn_serving_test_end(&t);
    }
}

static void ifn_serving_batch_owner_barrier(void) {
    ifn_serving_test t;
    ifn_serving_batch_start(&t, 0);
    ifn_serving_id a = ifn_serving_batch_submit(&t, "a"), b = ifn_serving_batch_submit(&t, "b"),
                   tmp;
    t.pause = IFN_TEST_BATCH_CLOSE;
    ifn_serving_test_dispatch(&t, a);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, IFN_TEST_BATCH_CLOSE);
    assert(ifn_serving_test_get(&t, a).cleanup_complete &&
           ifn_serving_test_get(&t, b).cleanup_complete);
    assert(ifn_serving_retire(t.server, a) == IFN_SERVING_OK);
    assert(ifn_serving_retire(t.server, b) == IFN_SERVING_OK && !t.owners);
    ifn_serving_metrics m;
    assert(ifn_serving_metrics_get(t.server, &m) == IFN_SERVING_OK && !m.active && m.ready);
    ifn_serving_id next = ifn_serving_batch_submit(&t, "next");
    assert(next.slot == a.slot && next.generation != a.generation);
    assert(ifn_serving_dispatch(t.server, &tmp) == IFN_SERVING_BUSY);
    assert(atomic_load(&t.creates) == 2 && ifn_serving_batch_owned);
    ifn_serving_test_release(&t, IFN_TEST_BATCH_CLOSE);
    assert(!pthread_join(worker, NULL));
    ifn_serving_result result;
    assert(ifn_serving_result_get(t.server, next, &result) == IFN_SERVING_NOT_READY);
    ifn_serving_test_dispatch(&t, next);
    ifn_serving_test_step(&t);
    result = ifn_serving_test_get(&t, next);
    assert(result.cleanup_complete && !result.reason && result.generated_tokens == 3);
    assert(ifn_serving_retire(t.server, next) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static ifn_status ifn_serving_batch_bad_cancel(ifn_infer_request *request, uint32_t *disposition,
                                               ifn_infer_error_v1 *error) {
    (void)request;
    (void)error;
    *disposition = 0;
    return IFN_OK;
}

static void ifn_serving_batch_bad_pending_cancel(void) {
    ifn_serving_test t;
    ifn_serving_batch_start(&t, 0);
    ifn_serving_batch_provider.request_cancel = ifn_serving_batch_bad_cancel;
    ifn_serving_id a = ifn_serving_batch_submit(&t, "a"), b = ifn_serving_batch_submit(&t, "b");
    t.pause = IFN_TEST_CREATE;
    ifn_serving_test_dispatch(&t, a);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, IFN_TEST_CREATE);
    assert(ifn_serving_cancel(t.server, a, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
           IFN_SERVING_OK);
    ifn_serving_test_release(&t, IFN_TEST_CREATE);
    assert(!pthread_join(worker, NULL));
    assert(!ifn_serving_ready(t.server) && ifn_serving_batch_runs == 0);
    assert(ifn_serving_test_get(&t, a).cancel_status == IFN_INVALID_ARGUMENT);
    assert(ifn_serving_test_get(&t, b).reason == IFN_SERVING_REASON_PROVIDER);
    assert(ifn_serving_retire(t.server, a) == IFN_SERVING_OK);
    assert(ifn_serving_retire(t.server, b) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

int main(void) {
    ifn_serving_batch_owner_barrier();
    ifn_serving_batch_bad_pending_cancel();
    ifn_serving_batch_negotiation();
    ifn_serving_batch_early_reuse(0, false);
    ifn_serving_batch_early_reuse(1, false);
    ifn_serving_batch_early_reuse(0, true);
    ifn_serving_batch_early_reuse(1, true);
    ifn_serving_batch_detached_cleanup();
    ifn_serving_batch_deadline();
    ifn_serving_batch_opaque_profile();
    ifn_serving_batch_basic();
    ifn_serving_batch_cancel(IFN_TEST_CREATE);
    ifn_serving_batch_cancel(IFN_TEST_RUN);
    ifn_serving_batch_slow_peer();
    ifn_serving_batch_cleanup();
    puts("fixed cohort: FIFO wait, two streams, solo, cancellation, slow peer and retained cleanup "
         "passed");
    return 0;
}
