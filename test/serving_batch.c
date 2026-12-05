/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "serving_batch_provider.h"

static void ifn_serving_batch_start(ifn_serving_test *t, uint64_t wait) {
    ifn_serving_test_init(t);
    ifn_serving_batch_setup();
    ifn_serving_config c = ifn_serving_test_config(t);
    c.policy = IFN_SERVING_THROUGHPUT;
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

int main(void) {
    ifn_serving_batch_deadline();
    ifn_serving_batch_basic();
    ifn_serving_batch_cancel(IFN_TEST_CREATE);
    ifn_serving_batch_cancel(IFN_TEST_RUN);
    ifn_serving_batch_slow_peer();
    ifn_serving_batch_cleanup();
    puts("fixed cohort: FIFO wait, two streams, solo, cancellation, slow peer and retained cleanup "
         "passed");
    return 0;
}
