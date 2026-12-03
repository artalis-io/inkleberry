/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Qualification-only graph ownership. A cache belongs to one fixed set of
 * device arenas; it must retire before those arenas or the stream are freed. */
#ifndef IFN_TEST_COHORT_GRAPH_H
#define IFN_TEST_COHORT_GRAPH_H
#include <stddef.h>
#include <string.h>
#ifndef IFN_BATCH_LANES
#error "Fixed cohort width required"
#endif
#define IFN_COHORT_GRAPH_LIMIT (2u * IFN_BATCH_LANES * (1u << IFN_BATCH_LANES))

typedef struct {
    unsigned mask, reverse, rows[IFN_BATCH_LANES];
} ifn_cohort_graph_key;

typedef struct {
    void *exec;
    ifn_cohort_graph_key key;
} ifn_cohort_graph_entry;

typedef struct {
    ifn_cohort_graph_entry entries[IFN_COHORT_GRAPH_LIMIT];
    size_t count, captures, launches;
    int failed;
} ifn_cohort_graph_cache;

/* Failed preparation/launch poisons this owner. There is no eager fallback. */
static int ifn_cohort_graph_run(ifn_cohort_graph_cache *c, void *stream,
                                const ifn_cohort_graph_key *key, int (*capture)(void *),
                                void *ctx) {
    if (!c || !stream || !key || !capture || c->failed || !key->mask ||
        key->mask >= (1u << IFN_BATCH_LANES) || key->reverse > 1)
        return 1;
    unsigned seen = 0;
    for (unsigned i = 0; i < IFN_BATCH_LANES; i++) {
        if (key->rows[i] >= IFN_BATCH_LANES || (seen & (1u << key->rows[i])))
            return 1;
        seen |= 1u << key->rows[i];
    }
    size_t i = 0;
    for (; i < c->count; i++)
        if (c->entries[i].key.mask == key->mask && c->entries[i].key.reverse == key->reverse &&
            !memcmp(c->entries[i].key.rows, key->rows, sizeof key->rows))
            break;
    if (i == c->count) {
        if (c->count == IFN_COHORT_GRAPH_LIMIT || ifn_cuda_graph_begin(stream)) {
            c->failed = 1;
            return 1;
        }
        /* Always end a successfully begun capture, even if its body failed. */
        int body = capture(ctx);
        void *exec = NULL;
        int end = ifn_cuda_graph_end_instantiate(stream, &exec);
        if (exec) {
            c->entries[i] = (ifn_cohort_graph_entry){exec, *key};
            c->count++;
        }
        if (body || end || !exec) {
            c->failed = 1;
            return 1;
        }
        c->captures++;
    }
    if (ifn_cuda_graph_launch(c->entries[i].exec, stream)) {
        c->failed = 1;
        return 1;
    }
    c->launches++;
    return 0;
}

static int ifn_cohort_graph_close(ifn_cohort_graph_cache *c, void *stream) {
    /* Preserve handles and buffers if physical retirement cannot be proved. */
    if (ifn_cuda_stream_sync(stream)) {
        c->failed = 1;
        return 1;
    }
    int failed = 0;
    for (size_t i = 0; i < c->count; i++)
        if (c->entries[i].exec) {
            if (ifn_cuda_graph_destroy(c->entries[i].exec))
                failed = 1;
            else
                c->entries[i].exec = NULL;
        }
    if (!failed)
        *c = (ifn_cohort_graph_cache){0};
    else
        c->failed = 1;
    return failed;
}
#endif
