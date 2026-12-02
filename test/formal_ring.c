/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Observe canonical C atomic boundaries, never substitute a ring algorithm. */
#include "serving_provider.h"
static void ifn_ring_before_store(volatile atomic_uint_fast64_t *, uint_fast64_t, memory_order);
static void ifn_ring_after_load(const volatile atomic_uint_fast64_t *, memory_order);

static uint_fast64_t ifn_ring_load64(const volatile atomic_uint_fast64_t *p, memory_order o) {
    uint_fast64_t v = atomic_load_explicit(p, o);
    ifn_ring_after_load(p, o);
    return v;
}

static unsigned ifn_ring_load32(const volatile atomic_uint *p, memory_order o) {
    return atomic_load_explicit(p, o);
}

static bool ifn_ring_load_bool(const volatile atomic_bool *p, memory_order o) {
    return atomic_load_explicit(p, o);
}

static void ifn_ring_store64(volatile atomic_uint_fast64_t *p, uint_fast64_t v, memory_order o) {
    ifn_ring_before_store(p, v, o);
    atomic_store_explicit(p, v, o);
}

static void ifn_ring_store32(volatile atomic_uint *p, unsigned v, memory_order o) {
    atomic_store_explicit(p, v, o);
}

static void ifn_ring_store_bool(volatile atomic_bool *p, bool v, memory_order o) {
    atomic_store_explicit(p, v, o);
}

#define IFN_RING_LOAD(p, o)                                                                        \
    _Generic((p),                                                                                  \
        atomic_uint_fast64_t *: ifn_ring_load64,                                                   \
        const atomic_uint_fast64_t *: ifn_ring_load64,                                             \
        atomic_uint *: ifn_ring_load32,                                                            \
        const atomic_uint *: ifn_ring_load32,                                                      \
        atomic_bool *: ifn_ring_load_bool,                                                         \
        const atomic_bool *: ifn_ring_load_bool)(p, o)
#define IFN_RING_STORE(p, v, o)                                                                    \
    _Generic((p),                                                                                  \
        atomic_uint_fast64_t *: ifn_ring_store64,                                                  \
        atomic_uint *: ifn_ring_store32,                                                           \
        atomic_bool *: ifn_ring_store_bool)(p, v, o)
#undef atomic_load_explicit
#undef atomic_store_explicit
#define atomic_load_explicit IFN_RING_LOAD
#define atomic_store_explicit IFN_RING_STORE
#include "../src/serving/core.c"
/* Keep typed aliases: GCC atomic_load/store expand through the explicit macros. */

static ifn_serving_job *ifn_ring_job;
static unsigned ifn_ring_role, ifn_ring_edges = 15, ifn_ring_order = 3, ifn_ring_seen;
static uint64_t ifn_ring_write, ifn_ring_read;
static char *ifn_ring_buffer;
static uint64_t *ifn_ring_sequence;
static uint32_t *ifn_ring_kind;

static void ifn_ring_after_load(const volatile atomic_uint_fast64_t *p, memory_order order) {
    if (!ifn_ring_job)
        return;
    unsigned bit = ifn_ring_role == 1 && p == &ifn_ring_job->read      ? 1
                   : ifn_ring_role == 2 && p == &ifn_ring_job->written ? 4
                                                                       : 0;
    ifn_ring_seen |= bit;
    if (order != memory_order_acquire)
        ifn_ring_edges &= ~bit;
}

static void ifn_ring_before_store(volatile atomic_uint_fast64_t *p, uint_fast64_t v,
                                  memory_order o) {
    (void)v;
    if (!ifn_ring_job)
        return;
    ifn_serving_job *j = ifn_ring_job;
    ifn_serving *s = j->server;
    if (ifn_ring_role == 1 && p == &j->written) {
        ifn_ring_seen |= 2;
        if (o != memory_order_release)
            ifn_ring_edges &= ~2u;
        ifn_serving_chunk *c =
            (void *)(j->ring + (ifn_ring_write & (s->config.ring_slots - 1)) * s->stride);
        if (c->sequence != ifn_ring_write || c->kind != IFN_EVENT_CONTENT || c->bytes != 2 ||
            memcmp(c + 1, "NW", 2))
            ifn_ring_order &= ~1u;
    }
    if (ifn_ring_role == 2 && p == &j->read) {
        ifn_ring_seen |= 8;
        if (o != memory_order_release)
            ifn_ring_edges &= ~8u;
        const char *want = ifn_ring_read < ifn_ring_write ? "OL" : "NW";
        uint32_t kind = ifn_ring_read < ifn_ring_write ? IFN_EVENT_REASONING : IFN_EVENT_CONTENT;
        if (memcmp(ifn_ring_buffer, want, 2) || *ifn_ring_sequence != ifn_ring_read ||
            *ifn_ring_kind != kind)
            ifn_ring_order &= ~2u;
    }
}

static void ifn_ring_start(ifn_serving_test *t, unsigned slots) {
    ifn_serving_test_init(t);
    ifn_serving_config c = ifn_serving_test_config(t);
    c.ring_slots = slots;
    assert(ifn_serving_create(&c, &t->server) == IFN_SERVING_OK);
    assert(ifn_serving_worker_bind(t->server, &ifn_serving_test_api, &t->model, &t->session) ==
           IFN_SERVING_OK);
}

static int ifn_ring_export(void) {
    unsigned row = 0;
    printf("{\"domain\":[");
    for (unsigned cap = 2; cap <= 8; cap *= 2)
        for (unsigned index = 0; index < cap + 2; index++)
            for (unsigned depth = 0; depth <= cap; depth++)
                for (unsigned small = 0; small < 2; small++)
                    printf("%s[%u,%u,%u,%u]", row++ ? "," : "", cap, index, depth, small);
    row = 0;
    printf("],\"rows\":[");
    for (unsigned cap = 2; cap <= 8; cap *= 2)
        for (unsigned index = 0; index < cap + 2; index++)
            for (unsigned depth = 0; depth <= cap; depth++)
                for (unsigned small = 0; small < 2; small++) {
                    ifn_serving_test t;
                    ifn_ring_start(&t, cap);
                    ifn_serving_id id = ifn_serving_test_submit(&t, "ring");
                    ifn_serving_job *j = &t.server->jobs[id.slot];
                    uint64_t w = index < cap    ? 2 * cap + index
                                 : index == cap ? UINT64_MAX - 1
                                                : UINT64_MAX;
                    uint64_t r = w - depth;
                    memset(j->ring, 0, t.server->stride * cap);
                    for (unsigned k = 0; k < depth; k++) {
                        ifn_serving_chunk *c =
                            (void *)(j->ring + ((r + k) & (cap - 1)) * t.server->stride);
                        *c = (ifn_serving_chunk){r + k, IFN_EVENT_REASONING, 2};
                        memcpy(c + 1, "OL", 2);
                    }
                    atomic_store(&j->written, w);
                    atomic_store(&j->read, r);
                    j->sequence = w;
                    ifn_infer_event_v1 event;
                    IFN_INFER_INIT(event);
                    char source[] = "NW";
                    event.kind = IFN_EVENT_CONTENT;
                    event.sequence = w;
                    event.text = (ifn_infer_bytes){source, 2};
                    ifn_ring_job = j;
                    ifn_ring_write = w;
                    ifn_ring_read = r;
                    ifn_ring_role = 1;
                    unsigned accepted = ifn_serving_emit(j, &event) == IFN_CALLBACK_CONTINUE;
                    memset(source, 'X', 2);
                    unsigned slot = cap;
                    if (accepted)
                        for (unsigned k = 0; k < cap; k++) {
                            ifn_serving_chunk *c = (void *)(j->ring + k * t.server->stride);
                            if (c->sequence == w && c->bytes == 2 && !memcmp(c + 1, "NW", 2))
                                slot = k;
                        }
                    char buffer[8] = "??";
                    size_t bytes = 99;
                    uint32_t kind = 99;
                    uint64_t seq = 99;
                    ifn_ring_buffer = buffer;
                    ifn_ring_sequence = &seq;
                    ifn_ring_kind = &kind;
                    ifn_ring_role = 2;
                    ifn_serving_status status = ifn_serving_read(
                        t.server, id, buffer, small ? 1 : sizeof buffer, &bytes, &kind, &seq);
                    unsigned consumed = atomic_load(&j->read) - r;
                    unsigned intact =
                        status == IFN_SERVING_OK
                            ? bytes == 2 && seq == r &&
                                  kind == (depth ? IFN_EVENT_REASONING : IFN_EVENT_CONTENT) &&
                                  !memcmp(buffer, depth ? "OL" : "NW", 2)
                            : !memcmp(buffer, "??", 2) && seq == 99 && kind == 99 &&
                                  bytes == (status == IFN_SERVING_SMALL_BUFFER ? 2 : 0);
                    printf("%s[%u,%u,%u,%u,%u,%u,%u,%u,%u]", row++ ? "," : "", cap, index, depth,
                           small, accepted, (unsigned)status, consumed, intact, slot);
                    ifn_ring_job = NULL;
                    ifn_ring_role = 0;
                    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
                    ifn_serving_poll(t.server);
                    ifn_serving_test_end(&t);
                }
    printf("],\"edges\":%u,\"order\":%u,\"seen\":%u}\n", ifn_ring_edges, ifn_ring_order,
           ifn_ring_seen);
    return 0;
}

/* A test-only blocking notifier supplies a deterministic worker/loop schedule. */
static unsigned ifn_ring_notified, ifn_ring_acknowledged;

static int ifn_ring_notify(void *context) {
    ifn_serving_test *t = context;
    struct timespec deadline;
    assert(!clock_gettime(CLOCK_REALTIME, &deadline));
    deadline.tv_sec += 10;
    assert(!pthread_mutex_lock(&t->gate));
    unsigned n = ++ifn_ring_notified;
    assert(!pthread_cond_broadcast(&t->changed));
    while (ifn_ring_acknowledged < n)
        assert(!pthread_cond_timedwait(&t->changed, &t->gate, &deadline));
    assert(!pthread_mutex_unlock(&t->gate));
    return 0;
}

static void ifn_ring_wait(ifn_serving_test *t, unsigned n) {
    struct timespec d;
    assert(!clock_gettime(CLOCK_REALTIME, &d));
    d.tv_sec += 10;
    assert(!pthread_mutex_lock(&t->gate));
    while (ifn_ring_notified < n)
        assert(!pthread_cond_timedwait(&t->changed, &t->gate, &d));
    assert(!pthread_mutex_unlock(&t->gate));
}

static void ifn_ring_ack(ifn_serving_test *t, unsigned n) {
    assert(!pthread_mutex_lock(&t->gate));
    ifn_ring_acknowledged = n;
    assert(!pthread_cond_broadcast(&t->changed));
    assert(!pthread_mutex_unlock(&t->gate));
}

static void ifn_ring_concurrent(void) {
    ifn_serving_test t;
    ifn_serving_test_init(&t);
    t.events = 32;
    ifn_serving_config c = ifn_serving_test_config(&t);
    c.ring_slots = 2;
    c.notify = ifn_ring_notify;
    assert(ifn_serving_create(&c, &t.server) == IFN_SERVING_OK);
    assert(ifn_serving_worker_bind(t.server, &ifn_serving_test_api, &t.model, &t.session) ==
           IFN_SERVING_OK);
    ifn_serving_id id = ifn_serving_test_submit(&t, "ring");
    ifn_serving_test_dispatch(&t, id);
    pthread_t worker = ifn_serving_test_thread(&t);
    for (unsigned i = 0; i < 32; i++) {
        ifn_ring_wait(&t, i + 1);
        char buffer[8];
        size_t bytes;
        uint32_t kind;
        uint64_t seq;
        assert(ifn_serving_read(t.server, id, buffer, 1, &bytes, &kind, &seq) ==
                   IFN_SERVING_SMALL_BUFFER &&
               bytes == 2);
        assert(ifn_serving_read(t.server, id, buffer, sizeof buffer, &bytes, &kind, &seq) ==
               IFN_SERVING_OK);
        assert(bytes == 2 && seq == i &&
               kind == (i & 1 ? IFN_EVENT_REASONING : IFN_EVENT_CONTENT) &&
               !memcmp(buffer, "\xc3\xa9", 2));
        assert(!ifn_serving_ack(t.server));
        ifn_ring_ack(&t, i + 1);
    }
    ifn_ring_wait(&t, 33);
    assert(ifn_serving_test_get(&t, id).cleanup_complete);
    assert(!ifn_serving_ack(t.server));
    ifn_ring_ack(&t, 33);
    assert(!pthread_join(worker, NULL));
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    ifn_serving_test_end(&t);
}

static void ifn_ring_full(void) {
    ifn_serving_test t;
    ifn_ring_start(&t, 2);
    t.events = 3;
    ifn_serving_id id = ifn_serving_test_submit(&t, "ring");
    ifn_serving_test_dispatch(&t, id);
    assert(ifn_serving_worker_step(t.server) == IFN_SERVING_OK);
    ifn_serving_result result = ifn_serving_test_get(&t, id);
    assert(result.cleanup_complete && result.reason == IFN_SERVING_REASON_BACKPRESSURE);
    for (unsigned i = 0; i < 2; i++) {
        char b[8];
        size_t n;
        uint32_t k;
        uint64_t q;
        assert(ifn_serving_read(t.server, id, b, sizeof b, &n, &k, &q) == IFN_SERVING_OK &&
               q == i && n == 2 && !memcmp(b, "\xc3\xa9", 2));
    }
    assert(ifn_serving_retire(t.server, id) == IFN_SERVING_OK);
    ifn_serving_poll(t.server);
    ifn_serving_id next = ifn_serving_test_submit(&t, "ring");
    assert(next.slot == id.slot && next.generation != id.generation);
    char b[8];
    size_t n;
    uint32_t k;
    uint64_t q;
    assert(ifn_serving_read(t.server, id, b, sizeof b, &n, &k, &q) == IFN_SERVING_STALE);
    assert(ifn_serving_read(t.server, next, b, sizeof b, &n, &k, &q) == IFN_SERVING_EMPTY);
    assert(ifn_serving_retire(t.server, next) == IFN_SERVING_OK);
    ifn_serving_poll(t.server);
    ifn_serving_test_end(&t);
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--export"))
        return ifn_ring_export();
    ifn_ring_concurrent();
    ifn_ring_full();
    puts("SPSC ring schedules passed");
    return 0;
}
