/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#ifndef IFN_BATCH_LANES
#define IFN_BATCH_LANES 4
#endif
static int ifn_fail_begin, ifn_fail_body, ifn_fail_end, ifn_fail_launch, ifn_fail_sync,
    ifn_fail_free;
static int ifn_null_exec;
static unsigned ifn_begins, ifn_ends, ifn_launches, ifn_frees, ifn_bodies;

static int ifn_cuda_graph_begin(void *s) {
    assert(s);
    ifn_begins++;
    return ifn_fail_begin;
}

static int ifn_cuda_graph_end_instantiate(void *s, void **out) {
    assert(s);
    ifn_ends++;
    *out = ifn_null_exec ? NULL : (void *)(uintptr_t)ifn_ends;
    return ifn_fail_end;
}

static int ifn_cuda_graph_launch(void *g, void *s) {
    assert(g && s);
    ifn_launches++;
    return ifn_fail_launch;
}

static int ifn_cuda_graph_destroy(void *g) {
    assert(g);
    ifn_frees++;
    return ifn_fail_free;
}

static int ifn_cuda_stream_sync(void *s) {
    assert(s);
    return ifn_fail_sync;
}

#include "cohort_graph.h"

static int ifn_capture(void *ctx) {
    assert(ctx);
    ifn_bodies++;
    return ifn_fail_body;
}

int main(void) {
    void *stream = (void *)(uintptr_t)1;
    ifn_cohort_graph_cache cache = {0};
    ifn_cohort_graph_key key = {0};
    key.mask = (1u << IFN_BATCH_LANES) - 1;
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
        key.rows[i] = i;
    assert(!ifn_cohort_graph_run(&cache, stream, &key, ifn_capture, stream));
    assert(!ifn_cohort_graph_run(&cache, stream, &key, ifn_capture, stream));
    assert(ifn_begins == 1 && ifn_bodies == 1 && ifn_launches == 2 && cache.captures == 1);
    key.mask = IFN_BATCH_LANES == 2 ? 1 : 5;
    assert(!ifn_cohort_graph_run(&cache, stream, &key, ifn_capture, stream));
    key.reverse = 1;
    assert(!ifn_cohort_graph_run(&cache, stream, &key, ifn_capture, stream));
    key.rows[0] = 1;
    key.rows[1] = 0;
    assert(!ifn_cohort_graph_run(&cache, stream, &key, ifn_capture, stream));
    assert(cache.count == 4);
    key.rows[1] = 1;
    assert(ifn_cohort_graph_run(&cache, stream, &key, ifn_capture, stream));
    assert(cache.count == 4);
    ifn_fail_sync = 1;
    assert(ifn_cohort_graph_close(&cache, stream));
    assert(ifn_frees == 0 && cache.count == 4 && cache.failed);
    assert(ifn_cohort_graph_run(&cache, stream, &key, ifn_capture, stream));
    ifn_fail_sync = 0;
    ifn_fail_free = 1;
    assert(ifn_cohort_graph_close(&cache, stream));
    assert(cache.count == 4 && cache.entries[0].exec && cache.failed);
    ifn_fail_free = 0;
    assert(!ifn_cohort_graph_close(&cache, stream));
    assert(cache.count == 0);
    key = (ifn_cohort_graph_key){0};
    key.mask = (1u << IFN_BATCH_LANES) - 1;
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++)
        key.rows[i] = i;
    int *faults[] = {&ifn_fail_begin, &ifn_fail_body, &ifn_fail_end, &ifn_fail_launch,
                     &ifn_null_exec};
    for (unsigned i = 0; i < sizeof faults / sizeof faults[0]; i++) {
        unsigned before = ifn_ends;
        *faults[i] = 1;
        assert(ifn_cohort_graph_run(&cache, stream, &key, ifn_capture, stream));
        assert(cache.failed && ifn_ends == before + (i != 0));
        unsigned begins = ifn_begins;
        *faults[i] = 0;
        assert(ifn_cohort_graph_run(&cache, stream, &key, ifn_capture, stream));
        assert(ifn_begins == begins);
        assert(!ifn_cohort_graph_close(&cache, stream));
    }
#if IFN_BATCH_LANES == 2
    for (unsigned reverse = 0; reverse < 2; reverse++)
        for (unsigned swap = 0; swap < 2; swap++)
            for (unsigned mask = 1; mask < 4; mask++) {
                key = (ifn_cohort_graph_key){mask, reverse, {swap, 1 - swap}};
                assert(!ifn_cohort_graph_run(&cache, stream, &key, ifn_capture, stream));
                assert(!ifn_cohort_graph_run(&cache, stream, &key, ifn_capture, stream));
            }
    assert(cache.count == 12 && cache.captures == 12 && cache.launches == 24);
    assert(!ifn_cohort_graph_close(&cache, stream));
#endif
    puts("cohort graphs: cache identity, reuse, poison and retained retirement passed");
    return 0;
}
