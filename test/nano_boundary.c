/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Guarded full-lane test. Retain projected rows independently of the cache
 * and replay raw attention in disjoint scratch before checking BF16 output. */
#include "cpu/nemochonk/round.h"
#include "cpu/nemochonk/sparse.h"
#include "engine/nemochonk/device_lane.h"
#include "engine/device_cuda.h"
#include "cuda_abi.h"
#include <stdio.h>
#include <stdlib.h>

enum { IFN_LENGTH = 2050, IFN_FIRST = 2047 };

typedef struct {
    float index[IFN_LENGTH * 128], keys[IFN_LENGTH * 256], values[IFN_LENGTH * 256];
} ifn_saved_rows;

typedef struct {
    ifn_sparse_work work;
    float raw[4096];
} ifn_replay;

typedef struct {
    ifn_saved_rows rows[8];
    float cache[IFN_LENGTH * 256], scores[IFN_LENGTH], logits[262144];
    float q[4096], iq[512], coeff[4], expected[4096], attended[4096];
    uint32_t ids[2048], actual[2048];
    ifn_replay replay;
    void *device;
    size_t blocks, probes, failures;
} ifn_probe;

static bool ifn_read_device(const ifn_nano_device_history *h, void *dst, const void *src,
                            size_t bytes) {
    return h->memory.copy(h->memory.context, dst, src, bytes, IFN_COPY_D2H, h->stream) ||
           h->memory.sync(h->memory.context, h->stream);
}

static bool ifn_cache_diff(const ifn_nano_device_history *h, float *tmp, const float *expected,
                           const float *src, size_t count) {
    size_t bytes = count * sizeof(float);
    return ifn_read_device(h, tmp, src, bytes) || memcmp(tmp, expected, bytes);
}

static ifn_status ifn_compare_sparse(ifn_probe *p, const ifn_nano_device_history *h,
                                     const ifn_nano_attention_scratch *a, size_t mixer) {
    size_t n = h->position + 1, count = n < 2048 ? n : 2048;
    const ifn_saved_rows *r = p->rows + mixer;
    const unsigned char *base = h->base;
    const ifn_nano_cache_layout *c = &h->plan.cache[mixer];
    const float *index = (const float *)(base + c->index.offset);
    const float *keys = (const float *)(base + c->keys.offset);
    const float *values = (const float *)(base + c->values.offset);
    ifn_replay *d = p->device;
    if (ifn_cache_diff(h, p->cache, r->index, index, n * 128) ||
        ifn_cache_diff(h, p->cache, r->keys, keys, n * 256) ||
        ifn_cache_diff(h, p->cache, r->values, values, n * 256))
        return IFN_FORMAT;
    if (ifn_read_device(h, p->q, a->q, sizeof p->q) ||
        ifn_read_device(h, p->iq, a->iq, sizeof p->iq) ||
        ifn_read_device(h, p->coeff, a->coeff, sizeof p->coeff) ||
        ifn_read_device(h, p->attended, a->attended, sizeof p->attended) ||
        ifn_read_device(h, p->actual, a->work.ids, count * sizeof(uint32_t)) ||
        ifn_checked_sparse((unsigned)n, index, a->iq, a->coeff, keys, values, a->q, &d->work,
                           d->raw, h->stream) ||
        ifn_read_device(h, &p->replay, d, sizeof p->replay))
        return IFN_GPU_ERROR;
    if (p->replay.work.invalid || ifn_nano_sparse(n, r->index, p->iq, p->coeff, r->keys, r->values,
                                                  p->q, p->scores, p->ids, p->expected))
        return IFN_FORMAT;
    double peak = 0, sum = 0;
    size_t ranks = 0, rounded = 0;
    for (size_t i = 0; i < count; i++)
        ranks += p->ids[i] != p->actual[i] || p->ids[i] != p->replay.work.ids[i];
    for (size_t i = 0; i < 4096; i++) {
        float raw = p->replay.raw[i];
        double diff = fabs((double)raw - p->expected[i]);
        if (!isfinite(diff) || !isfinite(p->attended[i]))
            return IFN_FORMAT;
        rounded += p->attended[i] != ifn_nano_round(raw);
        peak = fmax(peak, diff);
        sum += diff;
    }
    printf("visible %zu mixer %zu ranks_bad %zu max %.9g mean %.9g round_bad %zu\n", n, mixer,
           ranks, peak, sum / 4096, rounded);
    p->probes++;
    p->failures += ranks || rounded || peak > 5e-5;
    return IFN_OK;
}

static ifn_status ifn_observe(void *opaque, const ifn_nano_device_lane *lane,
                              const ifn_nano_block *block, size_t mixer) {
    ifn_probe *p = opaque;
    const ifn_nano_device_history *h = &lane->history;
    size_t pos = h->position;
    if (pos >= IFN_LENGTH || block != &lane->text->blocks[p->blocks % 40])
        return IFN_FORMAT;
    p->blocks++;
    if (block->mixer == 'M')
        return IFN_OK;
    if (mixer >= 8 || !(h->staged_rows & (1u << mixer)))
        return IFN_FORMAT;
    const ifn_nano_attention_scratch *a = &lane->work->attention;
    ifn_saved_rows *r = &p->rows[mixer];
    if (ifn_read_device(h, r->index + pos * 128, a->index, sizeof a->index) ||
        ifn_read_device(h, r->keys + pos * 256, a->key, sizeof a->key) ||
        ifn_read_device(h, r->values + pos * 256, a->value, sizeof a->value))
        return IFN_GPU_ERROR;
    return pos + 1 < IFN_FIRST ? IFN_OK : ifn_compare_sparse(p, h, a, mixer);
}

static int ifn_trial(ifn_nano_device_lane *lane, ifn_probe *p) {
    uint32_t token = 1;
    for (size_t n = 1; n <= IFN_LENGTH; n++) {
        float *out = n >= IFN_FIRST ? p->logits : NULL;
        ifn_status status =
            ifn_nano_device_step(lane, token, out, out ? 262144 : 0, NULL, NULL, ifn_observe, p);
        if (status || lane->history.position != n || p->blocks != 40 * n) {
            fprintf(stderr, "visible %zu status %u blocks %zu\n", n, (unsigned)status, p->blocks);
            return 1;
        }
        if (out) {
            uint32_t best = 0;
            for (uint32_t i = 1; i < 262144; i++)
                if (out[i] > out[best])
                    best = i;
            printf("visible %zu token %u greedy %u\n", n, token, best);
            if (best == 2 && n < IFN_LENGTH)
                return 1;
            token = best;
        } else {
            token = 1000u + (uint32_t)(n * 7919u % 261144u);
            if (n % 256 == 0)
                printf("prefill %zu\n", n);
        }
        fflush(stdout);
    }
    return p->probes != 8 * (IFN_LENGTH - IFN_FIRST + 1) || p->failures ||
           ifn_nano_device_step(lane, 1, NULL, 0, NULL, NULL, NULL, NULL) != IFN_LIMIT ||
           lane->history.position != IFN_LENGTH || ifn_nano_history_reset(&lane->history) ||
           lane->history.position;
}

int main(int argc, char **argv) {
    if (argc != 2)
        return 1;
    ifn_nano_checkpoint owner = {0};
    ifn_nano_text text = {0};
    ifn_device_backend b = ifn_cuda_device_backend();
    ifn_device_scope scope = {-1, NULL};
    void *s = NULL;
    ifn_nano_device_lane lane = {0};
    ifn_probe *p = calloc(1, sizeof *p);
#ifdef IFN_NANO_ALL_WEIGHTS
    const size_t budget = (size_t)54 << 30;
#else
    const size_t budget = 512u << 20;
#endif
    int failed = !p || ifn_nano_open(argv[1], IFN_LENGTH, NULL, &owner) ||
                 ifn_nano_bind_text(&owner, &text) || b.enter(b.context, 0, &scope) ||
                 b.stream_create(b.context, &s) ||
                 ifn_nano_device_prepare(&lane, &text, &b, s, budget, ifn_cuda_memset_async) ||
                 b.allocate(b.context, &p->device, sizeof p->replay);
    if (!failed) {
        printf("workspace %zu history %zu replay %zu\n", ifn_nano_work_bytes(), lane.history.plan.bytes,
               sizeof p->replay);
        fflush(stdout);
        failed = ifn_trial(&lane, p);
    }
    if (ifn_nano_device_close(&lane))
        return 1;
    if (p && p->device && b.release(b.context, p->device))
        failed = 1;
    if (s && b.stream_destroy(b.context, s))
        failed = 1;
    if (scope.device >= 0 && b.leave(b.context, &scope))
        failed = 1;
    ifn_nano_close(&owner);
    free(p);
    return failed;
}
