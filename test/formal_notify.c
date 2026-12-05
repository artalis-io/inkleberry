/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Instrument only the pending exchange boundary; include the production core.
 * Export full acknowledgement guard inputs, then drive public-entry races. */
#include "serving_provider.h"
static atomic_bool *ifn_notify_pending;
typedef void (*ifn_notify_clear_fn)(void);
static ifn_notify_clear_fn ifn_notify_after_clear;
static unsigned ifn_notify_clear_acquires;

static bool ifn_notify_exchange(atomic_bool *object, bool value, memory_order order) {
    bool previous = atomic_exchange_explicit(object, value, order);
    if (object == ifn_notify_pending && !value) {
        ifn_notify_clear_acquires = order == memory_order_acquire ||
                                    order == memory_order_acq_rel || order == memory_order_seq_cst;
        if (ifn_notify_after_clear)
            ifn_notify_after_clear();
    }
    return previous;
}

/* GCC defines atomic_exchange through atomic_exchange_explicit, whereas Clang
 * uses a builtin. Preserve non-pending unsigned handoffs without bool narrowing. */
static unsigned ifn_notify_uint_exchange(atomic_uint *object, unsigned value, memory_order order) {
    return atomic_exchange_explicit(object, value, order);
}

#undef atomic_exchange_explicit
#define IFN_NOTIFY_EXCHANGE(object, value, order)                                                  \
    _Generic((object),                                                                             \
        atomic_bool *: ifn_notify_exchange,                                                        \
        atomic_uint *: ifn_notify_uint_exchange)(object, value, order)
#define atomic_exchange_explicit IFN_NOTIFY_EXCHANGE
#include "../src/serving/core.c"
#undef atomic_exchange_explicit
#undef IFN_NOTIFY_EXCHANGE
#define IFN_NOTIFY_CHECK(x)                                                                        \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "formal-notify:%d: %s\n", __LINE__, #x);                               \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

static ifn_serving_test *ifn_notify_test;
static pthread_t ifn_notify_worker;

static void ifn_notify_publish_output(void) {
    ifn_serving_test_release(ifn_notify_test, IFN_TEST_RUN);
    ifn_serving_test_wait(ifn_notify_test, IFN_TEST_NOTIFY);
}

static void ifn_notify_finish_cleanup(void) {
    ifn_serving_test_release(ifn_notify_test, IFN_TEST_CLOSE);
    assert(!pthread_join(ifn_notify_worker, NULL));
}

static int ifn_notify_export(void) {
    printf("{\"domain\":[");
    for (unsigned state = 0; state < 64; state++)
        printf("%s%u", state ? "," : "", state);
    printf("],\"rows\":[");
    unsigned all_acquire = 1;
    for (unsigned state = 0; state < 64; state++) {
        ifn_serving s = {0};
        ifn_serving_job j = {0};
        s.jobs = &j;
        s.config.retained = 1;
        atomic_init(&s.pending, true);
        j.used = (state & 1) != 0;
        j.observed = (state & 4) != 0;
        j.observed_done = (state & 16) != 0;
        atomic_init(&j.terminal, (state & 2) != 0);
        atomic_init(&j.done, (state & 8) != 0);
        atomic_init(&j.read, 0);
        atomic_init(&j.written, (state & 32) != 0);
        ifn_notify_pending = &s.pending;
        ifn_notify_clear_acquires = 0;
        unsigned decision = (unsigned)ifn_serving_ack(&s);
        all_acquire &= ifn_notify_clear_acquires;
        printf("%s[%u,%u]", state ? "," : "", state, decision);
    }
    printf("],\"clear_acquires\":%u}\n", all_acquire);
    ifn_notify_pending = NULL;
    return 0;
}

static int ifn_notify_output_race(unsigned schedule) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.pause = IFN_TEST_RUN | IFN_TEST_NOTIFY;
    ifn_serving_test_start(&t);
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    ifn_serving_test_dispatch(&t, id);
    pthread_t worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, IFN_TEST_RUN);
    ifn_notify_test = &t;
    ifn_notify_pending = &t.server->pending;
    if (schedule == 0)
        ifn_notify_publish_output(); /* publish/exchange before clear */
    if (schedule == 1)
        ifn_notify_after_clear = ifn_notify_publish_output;
    int ready = ifn_serving_ack(t.server);
    ifn_notify_after_clear = NULL;
    ifn_notify_pending = NULL;
    if (schedule < 2) {
        IFN_NOTIFY_CHECK(ready); /* publication cannot be hidden by coalescing */
    } else {
        IFN_NOTIFY_CHECK(!ready);
        ifn_notify_publish_output(); /* publication after empty scan must notify */
        IFN_NOTIFY_CHECK(atomic_load(&t.notices) == 1);
        IFN_NOTIFY_CHECK(ifn_serving_ack(t.server));
    }
    ifn_serving_test_release(&t, IFN_TEST_NOTIFY);
    IFN_NOTIFY_CHECK(!pthread_join(worker, NULL));
    IFN_NOTIFY_CHECK(ifn_serving_ack(t.server));
    IFN_NOTIFY_CHECK(atomic_load(&t.notices) == 1); /* wakes coalesce, data does not */
    char data[8];
    size_t bytes;
    uint32_t kind;
    uint64_t sequence;
    for (unsigned i = 0; i < t.events; i++) {
        IFN_NOTIFY_CHECK(ifn_serving_read(t.server, id, data, sizeof data, &bytes, &kind,
                                          &sequence) == IFN_SERVING_OK);
        IFN_NOTIFY_CHECK(sequence == i && bytes == 2 && !memcmp(data, "\xc3\xa9", 2));
        IFN_NOTIFY_CHECK(kind == (i & 1 ? IFN_EVENT_REASONING : IFN_EVENT_CONTENT));
    }
    IFN_NOTIFY_CHECK(ifn_serving_ack(t.server)); /* terminal is still unobserved */
    IFN_NOTIFY_CHECK(ifn_serving_test_get(&t, id).cleanup_complete);
    IFN_NOTIFY_CHECK(!ifn_serving_ack(t.server) && !ifn_serving_ack(t.server));
    IFN_NOTIFY_CHECK(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
    return 0;
}

static int ifn_notify_cleanup_race(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.close_fail = 1;
    ifn_serving_test_start(&t);
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    ifn_serving_test_dispatch(&t, id);
    IFN_NOTIFY_CHECK(ifn_serving_worker_step(t.server) == IFN_SERVING_PROVIDER_ERROR);
    char data[8];
    size_t bytes;
    uint32_t kind;
    uint64_t sequence;
    while (ifn_serving_read(t.server, id, data, sizeof data, &bytes, &kind, &sequence) ==
           IFN_SERVING_OK) {
    }
    IFN_NOTIFY_CHECK(!ifn_serving_test_get(&t, id).cleanup_complete);
    IFN_NOTIFY_CHECK(!ifn_serving_ack(t.server));
    t.pause = IFN_TEST_CLOSE;
    ifn_notify_worker = ifn_serving_test_thread(&t);
    ifn_serving_test_wait(&t, IFN_TEST_CLOSE);
    ifn_notify_test = &t;
    ifn_notify_pending = &t.server->pending;
    ifn_notify_after_clear = ifn_notify_finish_cleanup;
    IFN_NOTIFY_CHECK(ifn_serving_ack(t.server));
    ifn_notify_after_clear = NULL;
    ifn_notify_pending = NULL;
    IFN_NOTIFY_CHECK(ifn_serving_test_get(&t, id).cleanup_complete);
    IFN_NOTIFY_CHECK(!ifn_serving_ack(t.server));
    IFN_NOTIFY_CHECK(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
    return 0;
}

static int ifn_notify_failure(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    atomic_store(&t.notify_fail, true);
    ifn_serving_test_start(&t);
    ifn_serving_id id = ifn_serving_test_submit(&t, "alice");
    ifn_serving_test_dispatch(&t, id);
    ifn_serving_test_step(&t);
    IFN_NOTIFY_CHECK(!ifn_serving_ready(t.server));
    IFN_NOTIFY_CHECK(t.owners == 1 && ifn_serving_ack(t.server));
    IFN_NOTIFY_CHECK(ifn_serving_test_get(&t, id).cleanup_complete);
    IFN_NOTIFY_CHECK(ifn_serving_retire(t.server, id) == IFN_SERVING_OK && !t.owners);
    ifn_serving_test_end(&t);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--export"))
        return ifn_notify_export();
    IFN_NOTIFY_CHECK(argc == 1);
    for (unsigned schedule = 0; schedule < 3; schedule++)
        IFN_NOTIFY_CHECK(!ifn_notify_output_race(schedule));
    IFN_NOTIFY_CHECK(!ifn_notify_cleanup_race());
    IFN_NOTIFY_CHECK(!ifn_notify_failure());
    puts("notification publication/clear/scan, cleanup and failure regressions passed");
    return 0;
}
