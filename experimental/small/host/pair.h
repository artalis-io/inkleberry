/* SPDX-License-Identifier: Apache-2.0 */
#ifndef IFN_SMALL_PERSISTENT_PAIR_H
#define IFN_SMALL_PERSISTENT_PAIR_H
#include "executor.h"
#include "small/cohort.h"

int ifn_small_cuda_sequence_share_dense(void *, void *);
int ifn_small_cuda_attention_pair(void *, void *, const uint8_t *const *, const float *const *, int,
                                  int, int, float *);
int ifn_small_cuda_attention_pair_resident(void *, void *, const uint8_t *const *,
                                           const float *const *, int, int, int, float *);
int ifn_small_cuda_conv_step(void *, const uint8_t *, const float *, int, int, int, float *);
int ifn_small_cuda_pair_stripe(void *, void *, int, const uint8_t *, const uint8_t *, const float *,
                               ifn_small_route *, const uint8_t *);
int ifn_small_cuda_head_rows(void *, const uint8_t *, size_t, const float *, float *, int);

typedef struct {
    double attention, select, stage, finish, conv, head;
} ifn_pair_cost;

static double ifn_now(void);

/* First member supplies the existing callback context. One execution owner,
 * two independent histories. Prompt frames and dense weights stay shared. */
typedef struct {
    ifn_executor owner;
    ifn_sequence other;
    float scores[2 * IFN_SMALL_VOCAB];
    uint64_t groups, distinct;
    ifn_pair_cost cost;
    bool local_gate, retain, study, serial, scan, restore;
    unsigned retiring_mask;
    double restore_seconds;
    uint64_t restored[2];
} ifn_pair;

static void ifn_swap_history(ifn_pair *p) {
    ifn_sequence *a = &p->owner.sequence, *b = &p->other;
    ifn_small_text_lane *lane = a->lane;
    a->lane = b->lane;
    b->lane = lane;
    for (int g = 0; g < 2; ++g) {
        void *state = a->state[g];
        a->state[g] = b->state[g];
        b->state[g] = state;
    }
}

/* Age only after 128 complete advances of the same pair. */
static bool ifn_age_pair(ifn_executor *w, int completed) {
    if (!w->stripe[0].average || !completed || completed % 128)
        return false;
    for (int g = 0; g < 2; ++g)
        for (int l = 0; l < IFN_SMALL_LAYERS; ++l)
            for (int e = g; e < IFN_SMALL_EXPERTS; e += 2)
                w->stripe[g].score[l][e] /= 2;
    return true;
}

enum { IFN_PAIR_SLOT = 32u << 20 };

static ifn_status ifn_pair_plan(bool pinned, const ifn_small_limits *limits, ifn_small_plan *plan) {
    ifn_small_requirements req = ifn_worker_requirements();
    if (pinned)
        req.pinned_staging += 4 * IFN_PAIR_SLOT;
    ifn_status rc = ifn_small_plan_striped(&req, limits, plan);
    if (rc)
        return rc;
    for (int g = 0; g < 2; ++g) {
        size_t *bytes = &plan->peak.device[g];
        if (!ifn_size_add(*bytes, plan->kv, bytes) ||
            !ifn_size_add(*bytes, plan->convolution, bytes) ||
            !ifn_size_add(*bytes, plan->attention_scratch, bytes) || *bytes > limits->device[g])
            return IFN_LIMIT;
    }
    return IFN_OK;
}

static int ifn_pair_open(ifn_pair *p, const ifn_small_mapped *model, bool pinned,
                         const ifn_options *options) {
    ifn_executor *w = &p->owner;
    ifn_small_limits limits = {10ull << 30, pinned ? 144u << 20 : 16u << 20, {0, 0}};
    for (int g = 0; g < 2; g++) {
        size_t total;
        if (cudaSetDevice(g) || cudaMemGetInfo(&limits.device[g], &total))
            return -1;
    }
    ifn_small_plan plan;
    if (ifn_pair_plan(pinned, &limits, &plan))
        return -1;
    if (ifn_prepare(w, model, options, 0))
        return -1;
    w->plan = plan;
    p->other.lane = ifn_small_text_create_post(IFN_P1_CONTEXT, "cpu-avx2-fp32-v1", IFN_SMALL_HALF);
    if (!p->other.lane)
        return -1;
    for (int g = 0; g < 2; ++g) {
        if (pinned) {
            if (ifn_stage_reserve(w->stripe[g].team, g, IFN_PAIR_SLOT))
                return -1;
            w->stripe[g].pinned = true;
        }
        void **s = &p->other.state[g];
        if (ifn_small_cuda_sequence_create_range(g, IFN_P1_CONTEXT, IFN_SMALL_HALF * g, IFN_SMALL_HALF * (g + 1), 0, s) ||
            ifn_small_cuda_sequence_share_dense(*s, w->sequence.state[g]) ||
            ifn_small_cuda_attention_post(*s))
            return -1;
    }
    return 0;
}

static int ifn_pair_close(ifn_pair *p) {
    if (!p->owner.model)
        return 0;
    for (int g = 0; g < 2; ++g)
        if (cudaSetDevice(g) || cudaDeviceSynchronize())
            return -1;
    for (int g = 0; g < 2; ++g)
        if (p->other.state[g] && ifn_small_cuda_sequence_destroy(p->other.state[g]))
            return -1;
    ifn_small_text_destroy(p->other.lane);
    return ifn_worker_close(&p->owner);
}

static ifn_status ifn_pair_attention(void *ctx, const uint8_t *const *a, const float *const *b,
                                     size_t l, size_t x, size_t y, float *out) {
    ifn_pair *p = ctx;
    int g = l >= IFN_SMALL_HALF;
    double start = ifn_now();
    int bad =
        (p->local_gate ? ifn_small_cuda_attention_pair : ifn_small_cuda_attention_pair_resident)(
            p->owner.sequence.state[g], p->other.state[g], a, b, l, x, y, out);
    p->cost.attention += ifn_now() - start;
    return bad ? IFN_GPU_ERROR : IFN_OK;
}

static ifn_status ifn_pair_moe(void *ctx, size_t l, const uint8_t *weights, const uint8_t *bias,
                               float *rows, size_t n) {
    (void)weights;
    ifn_pair *p = ctx;
    ifn_executor *w = &p->owner;
    int g = l >= IFN_SMALL_HALF, picks[16];
    ifn_stripe *s = &w->stripe[g], *peer = &w->stripe[1 - g];
    ifn_small_route routes[2];
    double start = ifn_now();
    if (n != 2 || ifn_small_cuda_pair_stripe(s->work, peer->work, l, w->router[l], bias, rows,
                                             routes, peer->live[l]))
        return IFN_GPU_ERROR;
    double routed = ifn_now();
    for (int i = 0; i < 2; ++i)
        memcpy(picks + 8 * i, routes[i].ids, sizeof routes[i].ids);
    uint64_t before = s->uploads + peer->uploads + s->hits + peer->hits;
    if (ifn_stage_picks(w->stripe, w->model, l, picks, 16, false))
        return IFN_GPU_ERROR;
    double staged = ifn_now();
    if (ifn_small_cuda_finish_stripes(s->work, peer->work, l, rows, 2, NULL, NULL, 0, NULL))
        return IFN_GPU_ERROR;
    p->cost.select += routed - start;
    p->cost.stage += staged - routed;
    p->cost.finish += ifn_now() - staged;
    p->distinct += s->uploads + peer->uploads + s->hits + peer->hits - before;
    ++p->groups;
    return IFN_OK;
}

static ifn_status ifn_conv_left(void *ctx, const uint8_t *taps, const float *input, size_t l,
                                size_t pos, size_t branch, float *out) {
    ifn_pair *p = ctx;
    double start = ifn_now();
    int bad = ifn_small_cuda_conv_step(p->owner.sequence.state[l >= IFN_SMALL_HALF], taps, input, l, pos,
                                       branch, out);
    p->cost.conv += ifn_now() - start;
    return bad ? IFN_GPU_ERROR : IFN_OK;
}

static ifn_status ifn_conv_right(void *ctx, const uint8_t *taps, const float *input, size_t l,
                                 size_t pos, size_t branch, float *out) {
    ifn_pair *p = ctx;
    double start = ifn_now();
    int bad = ifn_small_cuda_conv_step(p->other.state[l >= IFN_SMALL_HALF], taps, input, l, pos, branch, out);
    p->cost.conv += ifn_now() - start;
    return bad ? IFN_GPU_ERROR : IFN_OK;
}

static ifn_status ifn_pair_heads(void *ctx, const uint8_t *weights, size_t rows, const float *input,
                                 float *out, int count) {
    ifn_pair *p = ctx;
    double start = ifn_now();
    int bad = ifn_small_cuda_head_rows(p->owner.stripe[0].work, weights, rows, input, out, count);
    p->cost.head += ifn_now() - start;
    return bad ? IFN_GPU_ERROR : IFN_OK;
}

static ifn_status ifn_pair_step(ifn_pair *p, const int ids[2]) {
    ifn_executor *w = &p->owner;
    if (!w->ready || w->poisoned)
        return IFN_GPU_ERROR;
    const ifn_small_mapped *m = w->model;
    for (int i = 0; i < 2; ++i) {
        if (ids[i] < 0 || ids[i] >= IFN_SMALL_VOCAB)
            return IFN_INVALID_ARGUMENT;
        w->text[i] = (ifn_small_text_weights){m->embed + 2ull * IFN_SMALL_WIDTH * ids[i], m->norm,
                                              m->query, m->final, m->head};
    }
    const ifn_small_projection_ops ops = {.attention = ifn_attend,
                                          .attention_rows = ifn_attend_rows,
                                          .convolution = ifn_conv_left,
                                          .head = ifn_head};
    ifn_small_text_lane *lane = w->sequence.lane;
    w->poisoned = true;
    lane->prompt_moe = ifn_pair_moe;
    ifn_small_peer peer = {p->other.lane, ifn_pair_attention, ops};
    peer.ops.convolution = ifn_conv_right;
    ifn_status st = ifn_small_text_forward(lane, w->text, ifn_load_layer, ifn_unused_expert, &ops,
                                           NULL, p, NULL, w->final, p->scores, 2, w->scratch,
                                           w->scratch + 2, ifn_pair_heads, &peer);
    lane->prompt_moe = NULL;
    if (st)
        return IFN_GPU_ERROR;
    w->poisoned = false;
    return IFN_OK;
}

/* Only after the second complete prompt, before publishing its prediction.
 * Build a bounded shortlist before replacing any entries. Preserve traversal
 * order on ties. Even the smallest expert exceeds 16 MiB. */
static int ifn_restore_stripe(ifn_stripe *s, const ifn_small_mapped *model) {
    enum { limit = 128 };

    struct entry {
        int layer, expert, priority;
    } top[limit];

    int count = 0;
    for (int l = 0; l < IFN_SMALL_LAYERS; ++l) {
        for (int e = s->gpu; e < IFN_SMALL_EXPERTS; e += 2) {
            if (s->live[l][e] || !s->recent[l][e])
                continue;
            int rank = s->score[l][e] + 8 * s->recent[l][e];
            int i = count;
            while (i && top[i - 1].priority < rank) {
                if (i < limit)
                    top[i] = top[i - 1];
                --i;
            }
            if (i < limit) {
                top[i] = (struct entry){l, e, rank};
                if (count < limit)
                    ++count;
            }
        }
    }
    size_t left = 2ull << 30;
    int err = 0;
    for (int i = 0; i < count; ++i) {
        int l = top[i].layer, e = top[i].expert;
        size_t bytes = s->pool[l >= IFN_SMALL_NV_LAYERS].stride;
        if (bytes > left)
            continue;
        err = ifn_upload(s, model, l, e, true);
        if (err)
            break;
        left -= bytes;
        s->stamp[l][e] = ++s->clock;
    }
    return ifn_small_cuda_scan_drain(s->work) || err;
}

static ifn_status ifn_restore_pair(ifn_pair *p) {
    ifn_executor *w = &p->owner;
    w->poisoned = true;
    double start = ifn_now();
    int errors[2] = {0};
#pragma omp parallel for num_threads(2)
    for (int g = 0; g < 2; ++g) {
        uint64_t before = w->stripe[g].bytes;
        errors[g] = ifn_restore_stripe(w->stripe + g, w->model);
        p->restored[g] = w->stripe[g].bytes - before;
    }
    p->restore_seconds = ifn_now() - start;
    if (errors[0] || errors[1])
        return IFN_GPU_ERROR;
    w->poisoned = false;
    return IFN_OK;
}

static ifn_status ifn_pair_prompt(void *ctx, unsigned slot, const int *ids, size_t n, int *token) {
    ifn_pair *p = ctx;
    if (slot)
        ifn_swap_history(p);
    for (int g = 0; g < 2; ++g) {
        ifn_stripe *s = p->owner.stripe + g;
        s->collect = p->restore && n > 1;
        if (s->collect && !p->other.lane->position)
            memset(s->recent, 0, sizeof s->recent);
        p->owner.stripe[g].scan_ahead = p->scan && n > 1;
        p->owner.stripe[g].retain_peer = p->retain && n > 1 && p->other.lane->position;
    }
    ifn_status st = ifn_step(&p->owner, ids, n);
    for (int g = 0; g < 2; ++g)
        p->owner.stripe[g].scan_ahead = false;
    if (!st && p->restore && n > 1 && p->other.lane->position)
        st = ifn_restore_pair(p);
    if (slot)
        ifn_swap_history(p);
    if (!st)
        *token = ifn_small_text_greedy(p->owner.logits);
    return st;
}

static ifn_status ifn_pair_advance(void *ctx, unsigned mask, const int *ids, int *next) {
    ifn_pair *p = ctx;
    if (mask == 3 && p->serial) {
        for (unsigned i = 0; i < 2; ++i) {
            ifn_status st = ifn_pair_prompt(p, i, ids + i, 1, next + i);
            if (st)
                return st;
            memcpy(p->scores + i * IFN_SMALL_VOCAB, p->owner.logits, sizeof p->owner.logits);
        }
        return IFN_OK;
    }
    if (mask == 3) {
        ifn_status st = ifn_pair_step(p, ids);
        if (!st)
            for (int i = 0; i < 2; ++i)
                next[i] = ifn_small_text_greedy(p->scores + i * IFN_SMALL_VOCAB);
        return st;
    }
    unsigned slot = mask == 2;
    return ifn_pair_prompt(p, slot, ids + slot, 1, next + slot);
}

static ifn_status ifn_pair_reset(void *ctx, unsigned slot) {
    ifn_pair *p = ctx;
    /* Inside a resident prompt the peer always occupies other, even
     * during reverse-slot admission. Never clear the outer failure latch. */
    if (p->retiring_mask) {
        if (p->retiring_mask != (1u << slot) || !p->owner.poisoned ||
            !p->owner.sequence.lane->resident || p->other.lane->resident)
            return IFN_GPU_ERROR;
        return ifn_reset_history(&p->other) ? IFN_GPU_ERROR : IFN_OK;
    }
    if (slot)
        ifn_swap_history(p);
    int bad = ifn_retire(&p->owner);
    if (slot)
        ifn_swap_history(p);
    return bad ? IFN_GPU_ERROR : IFN_OK;
}
#endif
