/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "serving_batch_provider.h"
static bool ifn_serving_refill_sliced;

/* The request owns its numerical profile; joining/refilling a cohort must not
 * replace its extension with a scheduler-selected arithmetic profile. */
static ifn_status ifn_serving_refill_profile_create(ifn_infer_session *session,
                                                    const ifn_infer_input_v1 *input,
                                                    const ifn_infer_request_config_v1 *config,
                                                    ifn_infer_request **out,
                                                    ifn_infer_error_v1 *error) {
    assert(config->extensions.count == 1);
    const ifn_infer_extension_v1 *extension = config->extensions.data;
    assert(extension->id == IFN_INFER_EXT_BATCH_REQUEST);
    const ifn_infer_batch_request_v1 *profile = extension->payload;
    assert(profile->execution_profile.bytes == sizeof(IFN_INFER_BATCH_PROFILE_MMA_V1) - 1);
    assert(!memcmp(profile->execution_profile.data, IFN_INFER_BATCH_PROFILE_MMA_V1,
                   profile->execution_profile.bytes));
    return ifn_serving_batch_request_create(session, input, config, out, error);
}

static ifn_serving_id ifn_serving_refill_submit(ifn_serving_test *t, const char *name) {
    ifn_serving_envelope e = ifn_serving_test_envelope(t, name);
    ((ifn_serving_test_owner *)e.owner)->request.extensions =
        (ifn_infer_array){&ifn_serving_batch_extension, 1, sizeof ifn_serving_batch_extension, 0};
    ifn_serving_id id;
    assert(ifn_serving_submit(t->server, &e, &id) == IFN_SERVING_OK);
    return id;
}

/* The transport frees and reuses an input slot while its original peer is
 * decoding. Provider lane identity must remain independent of HTTP generations. */
static void ifn_serving_refill_reuse(unsigned lane, unsigned mode) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    ifn_serving_batch_setup();
    ifn_serving_batch_provider.request_create = ifn_serving_refill_profile_create;
    ifn_serving_config c = ifn_serving_test_config(&t);
    c.policy = IFN_SERVING_THROUGHPUT;
    strcpy(c.execution_profile, IFN_INFER_BATCH_PROFILE_MMA_V1);
    c.refill = 1;
    c.prefill_slices = ifn_serving_refill_sliced;
    c.ring_slots = 64;
    assert(ifn_serving_create(&c, &t.server) == IFN_SERVING_OK);
    assert(ifn_serving_worker_bind(t.server, &ifn_serving_batch_provider, &t.model, &t.session) ==
           IFN_SERVING_OK);
    ifn_serving_batch_events[lane] = 1;
    ifn_serving_batch_events[1 - lane] = 24;
    ifn_serving_id ids[2] = {ifn_serving_refill_submit(&t, "a"),
                             ifn_serving_refill_submit(&t, "b")};
    t.pause = IFN_TEST_BATCH_CONTINUE | IFN_TEST_BATCH_AFTER_REFILL;
    ifn_serving_test_dispatch(&t, ids[0]);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, IFN_TEST_BATCH_CONTINUE);
    assert(ifn_serving_test_get(&t, ids[lane]).cleanup_complete);
    assert(ifn_serving_retire(t.server, ids[lane]) == IFN_SERVING_OK);
    ifn_serving_id next = ifn_serving_refill_submit(&t, "next");
    assert(next.slot == ids[lane].slot && next.generation != ids[lane].generation);
    /* Old loop-side cancellation/notification IDs cannot reach the new native
     * request even while the old peer keeps the GPU owner alive. */
    unsigned cancels = atomic_load(&t.cancels);
    ifn_serving_result stale;
    assert(ifn_serving_result_get(t.server, ids[lane], &stale) == IFN_SERVING_STALE);
    assert(ifn_serving_cancel(t.server, ids[lane], IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
           IFN_SERVING_STALE);
    assert(ifn_serving_retire(t.server, ids[lane]) == IFN_SERVING_STALE);
    assert(atomic_load(&t.cancels) == cancels);
    ifn_serving_test_dispatch(&t, next);
    assert(atomic_load(&t.creates) == 2);
    ifn_serving_test_release(&t, IFN_TEST_BATCH_CONTINUE);
    ifn_serving_test_wait(&t, IFN_TEST_BATCH_AFTER_REFILL);
    assert(ifn_serving_test_get(&t, next).cleanup_complete);
    ifn_serving_metrics m;
    assert(ifn_serving_metrics_get(t.server, &m) == IFN_SERVING_OK);
    assert(m.active == 1 && m.refill_admissions[lane] == 1 && m.ready);
    assert(ifn_serving_retire(t.server, next) == IFN_SERVING_OK);
    ifn_serving_id last = ifn_serving_refill_submit(&t, "last");
    ifn_serving_test_dispatch(&t, last);
    if (mode == 1)
        ifn_serving_shutdown(t.server);
    if (mode == 2)
        atomic_store(&t.now, 1101); /* queued deadline, not peer's request deadline */
    if (mode == 3)
        assert(ifn_serving_cancel(t.server, last, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
               IFN_SERVING_OK);
    if (mode >= 4)
        ifn_serving_batch_admit_fail = mode - 3;
    if (mode == 6)
        ifn_serving_batch_close_fail = 1;
    ifn_serving_test_release(&t, IFN_TEST_BATCH_AFTER_REFILL);
    assert(!pthread_join(worker, NULL));
    if (mode == 6) {
        assert(!ifn_serving_test_get(&t, last).cleanup_complete);
        assert(ifn_serving_retire(t.server, last) == IFN_SERVING_OK);
        assert(ifn_serving_metrics_get(t.server, &m) == IFN_SERVING_OK && m.retained == 2);
        assert(ifn_serving_worker_step(t.server) == IFN_SERVING_OK);
        assert(ifn_serving_test_get(&t, last).cleanup_complete);
    }
    assert(ifn_serving_test_get(&t, last).reason == (mode == 1   ? IFN_SERVING_REASON_SHUTDOWN
                                                     : mode == 2 ? IFN_SERVING_REASON_DEADLINE
                                                     : mode == 3 ? IFN_SERVING_REASON_CANCEL
                                                     : mode >= 4 ? IFN_SERVING_REASON_PROVIDER
                                                                 : IFN_SERVING_REASON_NONE));
    assert(ifn_serving_batch_admissions == (mode >= 1 && mode <= 3 ? 1u : 2u));
    assert(ifn_serving_ready(t.server) == (mode != 1 && mode < 4));
    assert(ifn_serving_retire(t.server, last) == IFN_SERVING_OK);
    assert(ifn_serving_retire(t.server, ids[1 - lane]) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static const ifn_infer_batch_refill_api_v1 *ifn_serving_refill_bad;

static ifn_status ifn_serving_refill_query(uint64_t id, uint32_t version, const void **out,
                                           ifn_infer_error_v1 *error) {
    assert(id != IFN_INFER_EXT_BATCH_LIFECYCLE_API);
    if (id == IFN_INFER_EXT_BATCH_REFILL_API) {
        *out = ifn_serving_refill_bad;
        return *out ? IFN_OK : IFN_UNSUPPORTED;
    }
    return ifn_serving_batch_query(id, version, out, error);
}

static void ifn_serving_refill_negotiation(void) {
    for (unsigned mode = 0; mode < 8; mode++) {
        ifn_serving_test t;
        ifn_serving_test_init(&t);
        ifn_serving_batch_setup();
        ifn_serving_batch_provider.request_create = ifn_serving_refill_profile_create;
        ifn_serving_config c = ifn_serving_test_config(&t);
        c.policy = IFN_SERVING_THROUGHPUT;
        strcpy(c.execution_profile, IFN_INFER_BATCH_PROFILE_MMA_V1);
        c.refill = 1;
        c.prefill_slices = ifn_serving_refill_sliced;
        assert(ifn_serving_create(&c, &t.server) == IFN_SERVING_OK);
        ifn_infer_batch_refill_api_v1 bad = ifn_serving_batch_refill;
        if (mode == 1)
            bad.struct_size = sizeof(uint32_t);
        if (mode == 2)
            bad.version++;
        if (mode == 3)
            bad.begin = NULL;
        if (mode == 4)
            bad.step = NULL;
        if (mode == 5)
            bad.admit = NULL;
        if (mode == 6)
            bad.retire = NULL;
        ifn_serving_refill_bad = mode ? &bad : NULL;
        ifn_serving_batch_provider.query_extension = ifn_serving_refill_query;
        assert(
            ifn_serving_worker_bind(t.server, &ifn_serving_batch_provider, &t.model, &t.session) ==
            (mode == 7 ? IFN_SERVING_OK : IFN_SERVING_PROVIDER_ERROR));
        assert(!!ifn_serving_ready(t.server) == (mode == 7));
        ifn_serving_test_end(&t);
    }
}

/* A cancelled initial HTTP member must not shift provider ticket mapping onto
 * a released job. Cover both original positions and the solo owner. */
static void ifn_serving_refill_initial(unsigned cancelled) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    ifn_serving_batch_setup();
    ifn_serving_batch_provider.request_create = ifn_serving_refill_profile_create;
    ifn_serving_config c = ifn_serving_test_config(&t);
    c.policy = IFN_SERVING_THROUGHPUT;
    strcpy(c.execution_profile, IFN_INFER_BATCH_PROFILE_MMA_V1);
    c.refill = 1;
    c.prefill_slices = ifn_serving_refill_sliced;
    assert(ifn_serving_create(&c, &t.server) == IFN_SERVING_OK);
    assert(ifn_serving_worker_bind(t.server, &ifn_serving_batch_provider, &t.model, &t.session) ==
           IFN_SERVING_OK);
    ifn_serving_id a = ifn_serving_refill_submit(&t, "a");
    ifn_serving_id b = {0};
    if (cancelled < 2)
        b = ifn_serving_refill_submit(&t, "b");
    ifn_serving_test_dispatch(&t, a);
    if (cancelled < 2)
        assert(ifn_serving_cancel(t.server, cancelled ? b : a, IFN_SERVING_REASON_CANCEL, NULL,
                                  NULL) == IFN_SERVING_OK);
    ifn_serving_test_step(&t);
    assert(ifn_serving_ready(t.server));
    assert(ifn_serving_test_get(&t, a).cleanup_complete);
    assert(ifn_serving_retire(t.server, a) == IFN_SERVING_OK);
    if (cancelled < 2) {
        assert(ifn_serving_test_get(&t, b).cleanup_complete);
        assert(ifn_serving_retire(t.server, b) == IFN_SERVING_OK);
    }
    ifn_serving_test_end(&t);
}

static void ifn_serving_refill_owner_close(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    ifn_serving_batch_setup();
    ifn_serving_batch_provider.request_create = ifn_serving_refill_profile_create;
    ifn_serving_config c = ifn_serving_test_config(&t);
    c.policy = IFN_SERVING_THROUGHPUT;
    strcpy(c.execution_profile, IFN_INFER_BATCH_PROFILE_MMA_V1);
    c.refill = 1;
    c.prefill_slices = ifn_serving_refill_sliced;
    assert(ifn_serving_create(&c, &t.server) == IFN_SERVING_OK);
    assert(ifn_serving_worker_bind(t.server, &ifn_serving_batch_provider, &t.model, &t.session) ==
           IFN_SERVING_OK);
    ifn_serving_id a = ifn_serving_refill_submit(&t, "a"), tmp;
    t.pause = IFN_TEST_BATCH_CLOSE;
    ifn_serving_test_dispatch(&t, a);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, IFN_TEST_BATCH_CLOSE);
    assert(ifn_serving_retire(t.server, a) == IFN_SERVING_OK);
    ifn_serving_id next = ifn_serving_refill_submit(&t, "next");
    assert(next.slot == a.slot && next.generation != a.generation);
    assert(ifn_serving_dispatch(t.server, &tmp) == IFN_SERVING_BUSY);
    ifn_serving_metrics m;
    assert(ifn_serving_metrics_get(t.server, &m) == IFN_SERVING_OK);
    assert(!m.active && m.queued == 1 && atomic_load(&t.creates) == 1);
    ifn_serving_test_release(&t, IFN_TEST_BATCH_CLOSE);
    assert(!pthread_join(worker, NULL));
    ifn_serving_test_dispatch(&t, next);
    ifn_serving_test_step(&t);
    assert(!ifn_serving_test_get(&t, next).reason);
    assert(ifn_serving_retire(t.server, next) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static const ifn_infer_batch_prefill_api_v1 *ifn_serving_prefill_bad;

static ifn_status ifn_serving_prefill_query(uint64_t id, uint32_t version, const void **out,
                                            ifn_infer_error_v1 *error) {
    if (id == IFN_INFER_EXT_BATCH_PREFILL_API) {
        *out = ifn_serving_prefill_bad;
        return *out ? IFN_OK : IFN_UNSUPPORTED;
    }
    return ifn_serving_batch_query(id, version, out, error);
}

static void ifn_serving_prefill_negotiation(void) {
    for (unsigned mode = 0; mode < 8; mode++) {
        ifn_serving_test t;
        ifn_serving_test_init(&t);
        ifn_serving_batch_setup();
        ifn_serving_batch_provider.request_create = ifn_serving_refill_profile_create;
        ifn_serving_config c = ifn_serving_test_config(&t);
        c.policy = IFN_SERVING_THROUGHPUT;
        strcpy(c.execution_profile, IFN_INFER_BATCH_PROFILE_MMA_V1);
        c.refill = c.prefill_slices = 1;
        assert(ifn_serving_create(&c, &t.server) == IFN_SERVING_OK);
        ifn_infer_batch_prefill_api_v1 bad = ifn_serving_batch_prefill_api;
        if (mode == 1)
            bad.struct_size = sizeof(uint32_t);
        if (mode == 2)
            bad.version++;
        if (mode == 3)
            bad.begin = NULL;
        if (mode == 4)
            bad.step = NULL;
        if (mode == 5)
            bad.enqueue = NULL;
        if (mode == 6)
            bad.prefill = NULL;
        if (mode == 7)
            bad.retire = NULL;
        ifn_serving_prefill_bad = mode ? &bad : NULL;
        ifn_serving_batch_provider.query_extension = ifn_serving_prefill_query;
        assert(ifn_serving_worker_bind(t.server, &ifn_serving_batch_provider, &t.model,
                                       &t.session) == IFN_SERVING_PROVIDER_ERROR);
        assert(!ifn_serving_ready(t.server));
        ifn_serving_test_end(&t);
    }
}

static void ifn_serving_prefill_pending(unsigned mode) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    ifn_serving_batch_setup();
    ifn_serving_batch_provider.request_create = ifn_serving_refill_profile_create;
    ifn_serving_config c = ifn_serving_test_config(&t);
    c.policy = IFN_SERVING_THROUGHPUT;
    strcpy(c.execution_profile, IFN_INFER_BATCH_PROFILE_MMA_V1);
    c.prefill_slices = 1;
    assert(ifn_serving_create(&c, &t.server) == IFN_SERVING_INVALID);
    c.refill = 1;
    c.ring_slots = 64;
    assert(ifn_serving_create(&c, &t.server) == IFN_SERVING_OK);
    assert(ifn_serving_worker_bind(t.server, &ifn_serving_batch_provider, &t.model, &t.session) ==
           IFN_SERVING_OK);
    ifn_serving_id a = ifn_serving_refill_submit(&t, "a");
    ifn_serving_id b = ifn_serving_refill_submit(&t, "b");
    t.pause = IFN_TEST_PREFILL;
    ifn_serving_test_dispatch(&t, a);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, IFN_TEST_PREFILL);
    ifn_serving_metrics m;
    assert(ifn_serving_metrics_get(t.server, &m) == IFN_SERVING_OK);
    assert(m.active == 2 && !m.prefill_slices[0] && !m.prefill_slices[1]);
    ifn_serving_result pending;
    assert(ifn_serving_result_get(t.server, a, &pending) == IFN_SERVING_NOT_READY);
    if (!mode)
        assert(ifn_serving_cancel(t.server, a, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
               IFN_SERVING_OK);
    if (!mode) {
        /* Logical cancellation and caller retirement do not free an in-flight
         * prompt's owner or make its HTTP slot available. */
        assert(ifn_serving_retire(t.server, a) == IFN_SERVING_OK);
        assert(t.owners == 2);
        assert(ifn_serving_result_get(t.server, a, &pending) == IFN_SERVING_NOT_READY);
        ifn_serving_id queued = ifn_serving_refill_submit(&t, "queued");
        assert(queued.slot != a.slot && queued.slot != b.slot);
        assert(ifn_serving_cancel(t.server, queued, IFN_SERVING_REASON_CANCEL, NULL, NULL) ==
               IFN_SERVING_OK);
        assert(ifn_serving_retire(t.server, queued) == IFN_SERVING_OK && t.owners == 2);
    }
    if (mode == 1) {
        ifn_serving_shutdown(t.server);
        ifn_serving_envelope rejected = ifn_serving_test_envelope(&t, "after-shutdown");
        ifn_serving_id id;
        assert(ifn_serving_submit(t.server, &rejected, &id) == IFN_SERVING_NOT_READY);
        rejected.release(rejected.owner,
                         rejected.owner); /* unsuccessful submit retains caller ownership */
        assert(t.owners == 2 && atomic_load(&t.creates) == 2);
    }
    if (mode == 2)
        ifn_serving_batch_prefill_fail = 1;
    ifn_serving_test_release(&t, IFN_TEST_PREFILL);
    assert(!pthread_join(worker, NULL));
    assert(ifn_serving_test_get(&t, a).cleanup_complete);
    assert(ifn_serving_test_get(&t, a).reason == (!mode       ? IFN_SERVING_REASON_CANCEL
                                                  : mode == 1 ? IFN_SERVING_REASON_SHUTDOWN
                                                              : IFN_SERVING_REASON_PROVIDER));
    assert(ifn_serving_metrics_get(t.server, &m) == IFN_SERVING_OK);
    assert(!m.active && m.prefill_slices_enabled);
    if (!mode)
        assert(m.prefill_slices[0] == 1 && m.prefill_slices[1] == 3 &&
               !ifn_serving_test_get(&t, b).reason);
    assert(ifn_serving_retire(t.server, a) == IFN_SERVING_OK);
    assert(ifn_serving_retire(t.server, b) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

int main(void) {
    ifn_serving_prefill_negotiation();
    for (unsigned mode = 0; mode < 3; mode++)
        ifn_serving_prefill_pending(mode);
    ifn_serving_refill_owner_close();
    ifn_serving_refill_negotiation();
    for (unsigned pass = 0; pass < 2; pass++) {
        ifn_serving_refill_sliced = pass != 0;
        for (unsigned initial = 0; initial < 3; initial++)
            ifn_serving_refill_initial(initial);
        for (unsigned lane = 0; lane < 2; lane++) {
            for (unsigned mode = 0; mode < 7; mode++)
                ifn_serving_refill_reuse(lane, mode);
        }
    }
    puts("HTTP scheduler refill: both lanes, HTTP slot reuse, live peer and shutdown passed");
    return 0;
}
