/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_ENGINE_BATCH_HISTORY_H
#define IFN_ENGINE_BATCH_HISTORY_H
#include "engine_internal.h"
#if !defined(IFN_AMALGAMATION_INTERNAL) || defined(IFN_ENABLE_CUDA)

/* Experimental NVFP4/FP8 AR history only, never a public session clone.
 * The released arena orders all visit histories before split_buf. Scratch,
 * streams, graphs, atomics, weights and allocators are not duplicated. */
#define IFN_BATCH2_FIELDS(X)                                                                       \
    X(k_cache) X(v_cache) X(k_scale) X(v_scale) X(k_ring) X(v_ring) X(attn_ring) X(mlp_ring)

typedef struct {
    size_t bytes;
#define IFN_BATCH2_OFFSETS(name) size_t name[IFN_INKLING_VISITS];
    IFN_BATCH2_FIELDS(IFN_BATCH2_OFFSETS)
#undef IFN_BATCH2_OFFSETS
} ifn_batch2_inventory;

static inline bool ifn_batch2_span(uintptr_t base, size_t capacity, const void *p, size_t bytes,
                                   size_t *offset) {
    uintptr_t address = (uintptr_t)p;
    if (!p || address < base || address - base > capacity ||
        bytes > capacity - (size_t)(address - base))
        return false;
    *offset = (size_t)(address - base);
    return true;
}

static inline bool ifn_batch2_inventory_init(const ifn_session *s, ifn_batch2_inventory *v) {
    if (!s || !v || !s->weights || s->weights->config.mode != 2 || s->weights->config.with_mtp ||
        s->config.kv_format != IFN_KV_FP8 || s->config.use_graphs || s->prefix.enabled ||
        s->use_mtp || s->verifying || !s->arena || !s->split_buf)
        return false;
    uintptr_t base = (uintptr_t)s->arena;
    size_t bytes;
    if (!ifn_batch2_span(base, s->capacity, s->split_buf, 1, &bytes) || !bytes)
        return false;
    v->bytes = bytes;
    size_t previous = 0;
    for (unsigned i = 0; i < IFN_INKLING_VISITS; i++) {
        if (s->kv_cap[i] < 1)
            return false;
        size_t cap = (size_t)s->kv_cap[i];
        size_t widths[] = {s->schedule[i].global ? 1024 : 2048,
                           s->schedule[i].global ? 1024 : 2048,
                           s->schedule[i].global ? 16 : 0,
                           s->schedule[i].global ? 16 : 0,
                           16 * IFN_INKLING_KV * 4,
                           16 * IFN_INKLING_KV * 4,
                           16 * IFN_INKLING_HIDDEN * 4,
                           16 * IFN_INKLING_HIDDEN * 4};
        unsigned field = 0;
#define IFN_BATCH2_CHECK(name)                                                                     \
    do {                                                                                           \
        size_t extent = widths[field];                                                             \
        if (field < 4 && !ifn_size_mul(extent, cap, &extent))                                      \
            return false;                                                                          \
        field++;                                                                                   \
        if (!extent) {                                                                             \
            if (s->name[i])                                                                        \
                return false;                                                                      \
            v->name[i] = SIZE_MAX;                                                                 \
        } else {                                                                                   \
            if (!ifn_batch2_span(base, bytes, s->name[i], extent, &v->name[i]) ||                  \
                !ifn_size_align(previous, 256, &previous) || v->name[i] != previous)               \
                return false;                                                                      \
            previous = v->name[i] + extent;                                                        \
        }                                                                                          \
    } while (0);
        IFN_BATCH2_FIELDS(IFN_BATCH2_CHECK)
#undef IFN_BATCH2_CHECK
    }
    return ifn_size_align(previous, 256, &previous) && previous == bytes;
}

/* The single executor binds only writable histories. Position and the pending
 * token are host-owned per lane; d_pos/d_tokens and all forward intermediates
 * are shared scratch rewritten before each launch. No history copy per step. */
static inline void ifn_batch2_bind(ifn_session *s, const ifn_batch2_inventory *v, void *base) {
    for (unsigned i = 0; i < IFN_INKLING_VISITS; i++) {
#define IFN_BATCH2_BIND(name)                                                                      \
    s->name[i] = v->name[i] == SIZE_MAX ? NULL : (void *)((unsigned char *)base + v->name[i]);
        IFN_BATCH2_FIELDS(IFN_BATCH2_BIND)
#undef IFN_BATCH2_BIND
    }
}

#undef IFN_BATCH2_FIELDS
#endif /* modular or CUDA-enabled amalgamation */
#endif
