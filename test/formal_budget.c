/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Canonical allocator with a bounded test-only weak-CAS scheduling seam. */
#define _POSIX_C_SOURCE 200809L
#include "infer_internal.h"
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static pthread_mutex_t ifn_budget_cas_gate = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t ifn_budget_cas_changed = PTHREAD_COND_INITIALIZER;
static unsigned ifn_budget_arrivals;
static bool ifn_budget_race;
static _Thread_local bool ifn_budget_first;

static bool ifn_budget_cas(volatile atomic_uint_fast64_t *p, uint_fast64_t *old,
                           uint_fast64_t value, memory_order success, memory_order failure) {
    if (ifn_budget_race && ifn_budget_first) {
        ifn_budget_first = false;
        struct timespec deadline;
        assert(!clock_gettime(CLOCK_REALTIME, &deadline));
        deadline.tv_sec += 10;
        assert(!pthread_mutex_lock(&ifn_budget_cas_gate));
        ifn_budget_arrivals++;
        assert(!pthread_cond_broadcast(&ifn_budget_cas_changed));
        while (ifn_budget_arrivals < 2)
            assert(
                !pthread_cond_timedwait(&ifn_budget_cas_changed, &ifn_budget_cas_gate, &deadline));
        assert(!pthread_mutex_unlock(&ifn_budget_cas_gate));
        return false; /* one permitted spurious weak failure per actor */
    }
    return atomic_compare_exchange_weak_explicit(p, old, value, success, failure);
}

#undef atomic_compare_exchange_weak_explicit
#define atomic_compare_exchange_weak_explicit ifn_budget_cas
#include "../src/infer/infer.c"
#undef atomic_compare_exchange_weak_explicit

typedef struct {
    ifn_infer_budget *budget;
    atomic_uint calls, frees;
    uint64_t at_call, at_free;
    size_t requested;
    bool fail, block_allocate, block_free, entered, released;
    pthread_mutex_t gate;
    pthread_cond_t changed;
} ifn_budget_spy;

static void ifn_budget_pause(ifn_budget_spy *s, bool block) {
    if (!block)
        return;
    struct timespec deadline;
    assert(!clock_gettime(CLOCK_REALTIME, &deadline));
    deadline.tv_sec += 10;
    assert(!pthread_mutex_lock(&s->gate));
    s->entered = true;
    assert(!pthread_cond_broadcast(&s->changed));
    while (!s->released)
        assert(!pthread_cond_timedwait(&s->changed, &s->gate, &deadline));
    assert(!pthread_mutex_unlock(&s->gate));
}

static void *ifn_budget_allocate(void *context, size_t bytes) {
    ifn_budget_spy *s = context;
    atomic_fetch_add(&s->calls, 1);
    s->requested = bytes;
    s->at_call = atomic_load(&s->budget->live);
    ifn_budget_pause(s, s->block_allocate);
    /* Extra backing extent keeps deliberately broken header mutants memory-safe.
     * Guard exports always fail upstream, including huge requested sizes. */
    return s->fail ? NULL : malloc(bytes < 512 ? 512 : bytes);
}

static void ifn_budget_release(void *context, void *pointer) {
    ifn_budget_spy *s = context;
    s->at_free = atomic_load(&s->budget->live);
    ifn_budget_pause(s, s->block_free);
    free(pointer);
    atomic_fetch_add(&s->frees, 1);
}

static void ifn_budget_init(ifn_budget_spy *s, ifn_infer_budget *b, uint64_t limit,
                            ifn_options *out) {
    memset(s, 0, sizeof *s);
    s->budget = b;
    atomic_init(&s->calls, 0);
    atomic_init(&s->frees, 0);
    assert(!pthread_mutex_init(&s->gate, NULL));
    assert(!pthread_cond_init(&s->changed, NULL));
    ifn_options upstream = IFN_OPTIONS_INIT;
    upstream.context = s;
    upstream.allocate = ifn_budget_allocate;
    upstream.release = ifn_budget_release;
    ifn_infer_budget_init(b, &upstream, limit, out);
}

static void ifn_budget_end(ifn_budget_spy *s) {
    assert(!pthread_mutex_destroy(&s->gate));
    assert(!pthread_cond_destroy(&s->changed));
}

static void ifn_budget_wait(ifn_budget_spy *s) {
    struct timespec deadline;
    assert(!clock_gettime(CLOCK_REALTIME, &deadline));
    deadline.tv_sec += 10;
    assert(!pthread_mutex_lock(&s->gate));
    while (!s->entered)
        assert(!pthread_cond_timedwait(&s->changed, &s->gate, &deadline));
    assert(!pthread_mutex_unlock(&s->gate));
}

static void ifn_budget_resume(ifn_budget_spy *s) {
    assert(!pthread_mutex_lock(&s->gate));
    s->released = true;
    assert(!pthread_cond_broadcast(&s->changed));
    assert(!pthread_mutex_unlock(&s->gate));
}

static void ifn_budget_export(void) {
    size_t h = sizeof(ifn_infer_allocation);
    size_t payloads[] = {0, 1, h - 1, h, SIZE_MAX - h, SIZE_MAX - h + 1, SIZE_MAX};
    uint64_t currents[] = {0, h, h + 1, UINT64_MAX};
    uint64_t limits[] = {0, h, h + 1, 2 * h, UINT64_MAX};
    printf("{\"header\":%zu,\"size_max\":%zu,\"domain\":[", h, (size_t)SIZE_MAX);
    unsigned n = 0;
    for (unsigned p = 0; p < 7; p++)
        for (unsigned c = 0; c < 4; c++)
            for (unsigned l = 0; l < 5; l++)
                printf("%s[%u,%u,%u]", n++ ? "," : "", p, c, l);
    printf("],\"rows\":[");
    n = 0;
    for (unsigned p = 0; p < 7; p++)
        for (unsigned c = 0; c < 4; c++)
            for (unsigned l = 0; l < 5; l++) {
                ifn_infer_budget b;
                ifn_budget_spy s;
                ifn_options a;
                ifn_budget_init(&s, &b, limits[l], &a);
                s.fail = true;
                atomic_store(&b.live, currents[c]);
                void *ptr = ifn_infer_alloc(&a, payloads[p]);
                unsigned called = atomic_load(&s.calls);
                unsigned charge =
                    !called || (payloads[p] <= SIZE_MAX - h && s.requested == h + payloads[p] &&
                                s.at_call == currents[c] + s.requested);
                unsigned restored = atomic_load(&b.live) == currents[c] && !ptr;
                uint64_t before = atomic_load(&b.live);
                ifn_infer_free(&a, NULL);
                unsigned null_ok = atomic_load(&b.live) == before && !atomic_load(&s.frees);
                printf("%s[%u,%u,%u,%u,%u,%u,%u]", n++ ? "," : "", p, c, l, called, charge,
                       restored, null_ok);
                ifn_budget_end(&s);
            }
    printf("],\"release\":[");
    for (unsigned i = 0; i < 2; i++) {
        ifn_infer_budget b;
        ifn_budget_spy s;
        ifn_options a;
        ifn_budget_init(&s, &b, 2 * h + 8, &a);
        size_t bytes = i ? 8 : 0;
        void *ptr = ifn_infer_alloc(&a, bytes);
        unsigned charge = ptr && atomic_load(&b.live) == h + bytes && s.at_call == h + bytes &&
                          s.requested == h + bytes;
        ifn_infer_free(&a, ptr);
        unsigned held = s.at_free == h + bytes;
        unsigned refunded = atomic_load(&b.live) == 0 && atomic_load(&s.frees) == 1;
        ifn_infer_free(&a, NULL);
        printf("%s[%u,%u,%u,%u,%u]", i ? "," : "", i, charge, held, refunded,
               atomic_load(&s.frees) == 1);
        ifn_budget_end(&s);
    }
    printf("]}\n");
}

typedef struct {
    ifn_options *allocator;
    void *pointer;
    bool release;
} ifn_budget_actor;

static void *ifn_budget_work(void *context) {
    ifn_budget_actor *a = context;
    ifn_budget_first = ifn_budget_race;
    if (a->release)
        ifn_infer_free(a->allocator, a->pointer);
    else
        a->pointer = ifn_infer_alloc(a->allocator, 8);
    return NULL;
}

static void ifn_budget_contention(bool output) {
    size_t cost = sizeof(ifn_infer_allocation) + 8;
    ifn_infer_budget b;
    ifn_budget_spy s;
    ifn_options a;
    ifn_budget_init(&s, &b, cost, &a);
    ifn_budget_actor actors[2] = {{&a, NULL, false}, {&a, NULL, false}};
    pthread_t threads[2];
    ifn_budget_arrivals = 0;
    ifn_budget_race = true;
    for (unsigned i = 0; i < 2; i++)
        assert(!pthread_create(&threads[i], NULL, ifn_budget_work, &actors[i]));
    for (unsigned i = 0; i < 2; i++)
        assert(!pthread_join(threads[i], NULL));
    ifn_budget_race = false;
    unsigned owners = !!actors[0].pointer + !!actors[1].pointer;
    uint64_t live = atomic_load(&b.live);
    if (output)
        printf("{\"owners\":%u,\"calls\":%u,\"charged\":%u,", owners, atomic_load(&s.calls),
               live == cost);
    else
        assert(owners == 1 && atomic_load(&s.calls) == 1 && live == cost);
    for (unsigned i = 0; i < 2; i++)
        ifn_infer_free(&a, actors[i].pointer);
    if (output)
        printf("\"refunded\":%u}\n", atomic_load(&b.live) == 0);
    else
        assert(atomic_load(&b.live) == 0 && atomic_load(&s.frees) == 1);
    ifn_budget_end(&s);
}

static void ifn_budget_pending(bool fail, bool freeing) {
    size_t cost = sizeof(ifn_infer_allocation) + 8;
    ifn_infer_budget b;
    ifn_budget_spy s;
    ifn_options a;
    ifn_budget_init(&s, &b, cost, &a);
    ifn_budget_actor actor = {&a, NULL, freeing};
    if (freeing) {
        actor.pointer = ifn_infer_alloc(&a, 8);
        assert(actor.pointer);
    }
    s.fail = fail;
    s.block_allocate = !freeing;
    s.block_free = freeing;
    pthread_t thread;
    assert(!pthread_create(&thread, NULL, ifn_budget_work, &actor));
    ifn_budget_wait(&s);
    assert(atomic_load(&b.live) == cost);
    assert(!ifn_infer_alloc(&a, 8)); /* pending upstream storage still owns the charge */
    assert(atomic_load(&s.calls) == 1);
    ifn_budget_resume(&s);
    assert(!pthread_join(thread, NULL));
    s.block_allocate = false;
    s.block_free = false;
    s.fail = false;
    if (!freeing && !fail) {
        assert(actor.pointer);
        ifn_infer_free(&a, actor.pointer);
    }
    assert(atomic_load(&b.live) == 0);
    void *next = ifn_infer_alloc(&a, 8);
    assert(next);
    ifn_infer_free(&a, next);
    assert(atomic_load(&b.live) == 0);
    ifn_budget_end(&s);
}

static void ifn_budget_nested(unsigned mode) {
    size_t h = sizeof(ifn_infer_allocation);
    ifn_infer_budget parent, child;
    ifn_budget_spy s;
    ifn_options a, b;
    ifn_budget_init(&s, &parent, mode == 1 ? 2 * h + 7 : 2 * h + 8, &a);
    s.fail = mode == 2;
    ifn_infer_budget_init(&child, &a, h + 8, &b);
    void *ptr = ifn_infer_alloc(&b, 8);
    if (mode)
        assert(!ptr && !atomic_load(&parent.live) && !atomic_load(&child.live));
    else {
        assert(ptr && atomic_load(&parent.live) == 2 * h + 8 && atomic_load(&child.live) == h + 8);
        memset(ptr, 0x5a, 8);
        ifn_infer_free(&b, ptr);
        assert(!atomic_load(&parent.live) && !atomic_load(&child.live) &&
               atomic_load(&s.frees) == 1);
    }
    assert(atomic_load(&s.calls) == (mode == 1 ? 0u : 1u));
    ifn_budget_end(&s);
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--export")) {
        ifn_budget_export();
        return 0;
    }
    if (argc == 2 && !strcmp(argv[1], "--contention-export")) {
        ifn_budget_contention(true);
        return 0;
    }
    ifn_budget_contention(false);
    ifn_budget_pending(false, false);
    ifn_budget_pending(true, false);
    ifn_budget_pending(false, true);
    for (unsigned i = 0; i < 3; i++)
        ifn_budget_nested(i);
    puts("Budget reservation, contention, pending allocation/free and nested rollback passed");
    return 0;
}
