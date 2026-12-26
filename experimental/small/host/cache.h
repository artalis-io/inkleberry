/* SPDX-License-Identifier: Apache-2.0 */
#ifndef IFN_SMALL_PERSISTENT_CACHE_H
#define IFN_SMALL_PERSISTENT_CACHE_H
#include "device.h"
#include "small/mapped.h"
#include "small/quant.h"
#include <cuda_runtime_api.h>

/* Slots never migrate between devices or encodings. Each stripe is exclusively
 * mutated by its uploader between route selection and the reduction barrier. */
typedef struct {
    uint8_t *base;
    unsigned used, capacity;
    int key[IFN_SMALL_NV_LAYERS * (IFN_SMALL_MODEL_EXPERTS / 2)];
    size_t stride;
} ifn_slot_pool;

typedef struct {
    void *work, *team;
    int gpu;
#ifdef IFN_SMALL_PAIR_ROWS
    bool pinned;
    double packing;
    bool retain_peer, scan_ahead, collect, average;
    uint16_t recent[IFN_SMALL_LAYERS][IFN_SMALL_EXPERTS];
#endif
    ifn_slot_pool pool[2];
    uint8_t live[IFN_SMALL_LAYERS][IFN_SMALL_EXPERTS], score[IFN_SMALL_LAYERS][IFN_SMALL_EXPERTS];
    uint64_t stamp[IFN_SMALL_LAYERS][IFN_SMALL_EXPERTS], clock, hits, uploads, bytes;
} ifn_stripe;

typedef struct {
    int ids[IFN_SMALL_MODEL_EXPERTS / 2];
    unsigned count;
    unsigned uses[IFN_SMALL_EXPERTS], tail[IFN_SMALL_EXPERTS];
} ifn_demand;

static unsigned ifn_victim(ifn_stripe *s, ifn_slot_pool *pool, int layer) {
    if (pool->used < pool->capacity)
        return pool->used++;
    unsigned best = pool->capacity, low = UINT32_MAX;
    uint64_t oldest = UINT64_MAX;
    for (unsigned i = 0; i < pool->capacity; i++) {
        int key = pool->key[i], l = key / IFN_SMALL_EXPERTS, e = key % IFN_SMALL_EXPERTS;
        if (l == layer)
            continue;
        unsigned rank = s->score[l][e];
#ifdef IFN_SMALL_PAIR_ROWS
        /* During a forward scan, prefer victims already consumed. The
         * 0..31 decode score still orders victims inside each class. */
        if (s->scan_ahead && l > layer)
            rank += 32;
#endif
        uint64_t age = s->stamp[l][e];
        if (rank < low || (rank == low && age < oldest)) {
            low = rank;
            oldest = age;
            best = i;
        }
    }
    return best;
}

static int ifn_upload(ifn_stripe *s, const ifn_small_mapped *m, int l, int e, bool prompt) {
    if (s->live[l][e]) {
        s->hits++;
        return 0;
    }
    ifn_slot_pool *p = &s->pool[l >= IFN_SMALL_NV_LAYERS];
    unsigned slot = ifn_victim(s, p, l);
    if (slot == p->capacity)
        return -1;
    int key = p->key[slot];
    if (key >= 0) {
        if (ifn_small_cuda_route_update(s->work, key / IFN_SMALL_EXPERTS, key % IFN_SMALL_EXPERTS, NULL))
            return -1;
        s->live[key / IFN_SMALL_EXPERTS][key % IFN_SMALL_EXPERTS] = 0;
    }
    const ifn_small_source *src = &m->expert[l][e];
    const void *parts[4];
    uint8_t *base = p->base + slot * p->stride;
    void *dst = base;
    ifn_small_descriptor desc = {.scale = {src->scale[0], src->scale[1]}, .nv = IFN_SMALL_NVFP4_LAYER(l)};
    size_t offset = 0;
    for (int i = 0; i < 4; i++) {
        desc.addresses[i] = base + offset;
        parts[i] = src->part[i];
        offset += src->bytes[i];
    }
    if (offset != p->stride)
        return -1;
    int err;
    if (!prompt)
        err = ifn_stage_upload(s->team, s->gpu, offset, parts, src->bytes, &dst);
#ifdef IFN_SMALL_PAIR_ROWS
    else if (s->pinned) {
        const void *data = NULL;
        cudaEvent_t ready = NULL;
        err = ifn_stage_pack(s->team, s->gpu, offset, parts, src->bytes, &data, &ready, &s->packing) ||
              ifn_small_cuda_scan_packed(s->work, dst, data, offset, ready);
    }
#endif
    else
        err = ifn_small_cuda_scan_overwrite(s->work, dst, offset, parts, src->bytes, 4);
    if (err || dst != base || ifn_small_cuda_route_update(s->work, l, e, &desc))
        return -1;
    p->key[slot] = IFN_SMALL_EXPERTS * l + e;
    s->live[l][e] = 1;
    s->uploads++;
    s->bytes += offset;
    return 0;
}

static int ifn_refill(ifn_stripe *s, const ifn_small_mapped *m, int l, const ifn_demand *d,
                      bool prompt) {
    int error = 0;
    for (unsigned i = 0; i < d->count; i++) {
        int e = d->ids[i];
        error = ifn_upload(s, m, l, e, prompt);
        if (error)
            break;
        s->stamp[l][e] = ++s->clock;
        if (prompt) {
            unsigned rank = d->tail[e] / 32;
#ifdef IFN_SMALL_PAIR_ROWS
            if (!s->retain_peer)
#endif
                s->score[l][e] = rank < 7 ? rank : 7;
            s->hits += d->uses[e] - 1;
        } else {
            unsigned score = s->score[l][e] + 4;
            s->score[l][e] = score > 31 ? 31 : score;
        }
    }
    if (prompt && ifn_small_cuda_scan_drain(s->work))
        return -1;
    return error;
}

static int ifn_stage_picks(ifn_stripe *s, const ifn_small_mapped *m, int l, const int *picks,
                           int count, bool prompt) {
    ifn_demand d[2] = {0};
    if (!picks)
        return -1;
#ifdef IFN_SMALL_CACHE_CAPTURE
    if (ifn_record_picks(l, picks, count, prompt))
        return -1;
#endif
    unsigned misses = 0;
    for (int i = 0; i < count; i++) {
        int e = picks[i];
        if (e < 0 || e >= IFN_SMALL_EXPERTS)
            return -1;
        int g = e & 1;
        if (!d[g].uses[e]++)
            d[g].ids[d[g].count++] = e;
        if (i >= count - 5416 * 8)
            d[g].tail[e]++;
        if (!s[g].live[l][e])
            misses |= 1u << g;
    }
#ifdef IFN_SMALL_PAIR_ROWS
    if (prompt && s->collect) {
        for (int i = count > 32 * 8 ? count - 32 * 8 : 0; i < count; ++i) {
            int e = picks[i];
            ++s[e & 1].recent[l][e];
        }
    }
#endif
#if defined(IFN_SMALL_TEST_FOUR) && !defined(IFN_SMALL_TEST_ZERO)
#error "Four-pick minimum requires the zero-cap diagnostic"
#endif
#if defined(IFN_SMALL_TEST_ZERO) && defined(IFN_SMALL_TEST_CAP)
#error "Select one diagnostic score cap"
#endif
#if (defined(IFN_SMALL_TEST_CAP) || defined(IFN_SMALL_TEST_ZERO)) && !defined(IFN_SMALL_TEST_RETAIN)
#error "Capped scores require the singleton retention experiment"
#endif
#ifdef IFN_SMALL_TEST_RETAIN
#if !defined(IFN_SMALL_RETENTION_TRACE) || defined(IFN_SMALL_PAIR_ROWS)
#error "Retention experiment requires the diagnostic singleton worker"
#endif
    /* Capture this layer only before refill overwrites the scores. Never
     * inherit a stale score from a nonresident expert. */
    uint8_t prior[IFN_SMALL_EXPERTS] = {0};
    if (prompt && count >= 128 * 8) {
        for (int e = 0; e < IFN_SMALL_EXPERTS; ++e)
            if (s[e & 1].live[l][e])
                prior[e] = s[e & 1].score[l][e] / 2;
    }
#endif
    int errors[2] = {0};
    if (misses == 3) {
#pragma omp parallel for num_threads(2)
        for (int g = 0; g < 2; g++)
            errors[g] = ifn_refill(s + g, m, l, d + g, prompt);
    } else {
        for (int g = 0; g < 2; g++)
            errors[g] = ifn_refill(s + g, m, l, d + g, prompt);
    }
    if (prompt) {
        for (int e = 0; e < IFN_SMALL_EXPERTS; e++) {
            int g = e & 1;
            unsigned n = (unsigned)sqrt(d[g].uses[e]) / 4;
            /* Seed decode independently of the prompt scan retention rank. */
            unsigned seed = 4 * n;
#ifdef IFN_SMALL_TEST_RETAIN
#ifdef IFN_SMALL_TEST_CAP
            /* An expert absent from this prompt ranks below the first nonzero
             * prompt seed (4), but can still outrank a cold zero-score slot. */
            if (!d[g].uses[e] && prior[e] > 3)
                prior[e] = 3;
#elif defined(IFN_SMALL_TEST_FOUR)
            /* S-V14: inherit credit only after four picks in this prompt. */
            if (d[g].uses[e] < 4)
                prior[e] = 0;
#elif defined(IFN_SMALL_TEST_ZERO)
            /* Keep inherited credit only for experts used by this prompt. */
            if (!d[g].uses[e])
                prior[e] = 0;
#endif
            if (prior[e] > seed)
                seed = prior[e];
#endif
#ifdef IFN_SMALL_PAIR_ROWS
            /* The current layer is eviction-ineligible during its entire scan. */
            if (s[g].retain_peer) {
                unsigned prior = s[g].score[l][e];
                seed = s[g].average ? (prior + (seed > 28 ? 28 : seed)) / 2 : prior + seed;
            }
#endif
            s[g].score[l][e] = seed > 28 ? 28 : seed;
        }
    }
    return errors[0] || errors[1];
}
#endif
