/* SPDX-License-Identifier: Apache-2.0 */
#ifndef IFN_SMALL_PERSISTENT_EXECUTOR_H
#define IFN_SMALL_PERSISTENT_EXECUTOR_H
/* The private forward is called directly so callbacks can borrow the worker without global state. */
#include "text.c"
#include "cache.h"
#include "small/plan.h"
#include "small/greedy.h"
#include "internal.h"

#ifdef IFN_SMALL_WIDE_WORKER
enum { IFN_P1_PROMPT = 21800 };
#else
enum { IFN_P1_PROMPT = 8192 };
#endif
enum { IFN_P1_OUTPUT = 512, IFN_P1_CONTEXT = IFN_P1_PROMPT + IFN_P1_OUTPUT };
_Static_assert((int)IFN_P1_PROMPT <= (int)IFN_SMALL_PROMPT_ROWS &&
                   (int)IFN_P1_CONTEXT <= (int)IFN_SMALL_MAX_PROMPT,
               "worker exceeds compiled prompt or sequence bounds");

typedef struct {
    ifn_small_text_lane *lane;
    void *state[2];
    struct ifn_small_frames *frames;
} ifn_sequence;

typedef struct {
    const ifn_small_mapped *model;
    ifn_options allocator;
    ifn_stripe stripe[2];
    void *dense[2];
    uint8_t *router[IFN_SMALL_LAYERS];
    ifn_sequence sequence;
    ifn_small_route routes[IFN_P1_PROMPT];
    ifn_small_text_weights text[IFN_P1_PROMPT];
    ifn_small_frame *scratch;
    float *final, logits[IFN_SMALL_VOCAB];
    bool poisoned, ready;
    int inject_layer;
    int injected;
    ifn_small_greedy greedy;
    bool (*interrupt)(void *, size_t);
    void *request;
    int split;
#ifdef IFN_SMALL_PAIR_ROWS
    void (*stage_event)(bool);
    int (*boundary)(void *,size_t);
    void *schedule;
#endif
    void *probe;
    void (*observe)(void *, const float *, size_t);
    void (*reset_probe)(void *, bool);
    ifn_small_plan plan;
} ifn_executor;

static ifn_status ifn_load_layer(void *ctx, size_t l, const uint8_t **out) {
    ifn_executor *w = ctx;
    if (w->interrupt && w->interrupt(w->request, l)) {
        w->split = (int)l;
        return IFN_CANCELLED;
    }
#ifdef IFN_SMALL_PAIR_ROWS
    if (l && w->boundary && w->sequence.lane->resident && w->boundary(w->schedule, l))
        return IFN_GPU_ERROR;
#endif
    memcpy(out, w->model->layer[l], sizeof w->model->layer[l]);
    return IFN_OK;
}

static ifn_status ifn_unused_expert(void *ctx, size_t l, size_t e, ifn_cpu_expert_view *v) {
    (void)ctx;
    (void)l;
    (void)e;
    (void)v;
    return IFN_FORMAT;
}

static ifn_status ifn_unused_conv(void *ctx, const uint8_t *t, const float *s, size_t l, size_t p,
                                  size_t b, float *o) {
    (void)ctx;
    (void)t;
    (void)s;
    (void)l;
    (void)p;
    (void)b;
    (void)o;
    return IFN_FORMAT;
}

static ifn_status ifn_attend(void *ctx, const uint8_t *const *a, const float *const *b, size_t l,
                             size_t p, float *out) {
    ifn_executor *w = ctx;
    return ifn_small_cuda_attention_step(w->sequence.state[l >= IFN_SMALL_HALF], a, b, l, p, out) ? IFN_FORMAT
                                                                                      : IFN_OK;
}

static ifn_status ifn_attend_rows(void *ctx, const uint8_t *const *a, const float *const *b,
                                  size_t l, size_t p, float *out, size_t rows) {
    ifn_executor *w = ctx;
    return ifn_small_cuda_attention_device_rows(w->sequence.state[l >= IFN_SMALL_HALF], a, b, l, p, out, rows)
               ? IFN_FORMAT
               : IFN_OK;
}

static ifn_status ifn_head(void *ctx, const uint8_t *weights, size_t rows, const float *input,
                           float *out) {
    ifn_executor *w = ctx;
    return ifn_small_cuda_head(w->stripe[0].work, weights, rows, input, out) ? IFN_FORMAT : IFN_OK;
}

static ifn_status ifn_prompt_apply(ifn_executor *w, size_t l, const uint8_t *bias,
                                   float *rows, size_t count, const uint8_t *taps, size_t pos,
                                   ifn_small_post *post, void *state) {
    int g = l >= IFN_SMALL_HALF;
    ifn_stripe *s = w->stripe + g, *peer = w->stripe + 1 - g;
    if (ifn_small_cuda_prompt_device_routes(s->work, l, w->router[l], bias, rows, w->routes,
                                            count) ||
        ifn_small_cuda_ep_begin(s->work, peer->work, peer->live[l]))
        return IFN_FORMAT;
    const int *ids = ifn_small_cuda_ep_picks(s->work, l, count);
#ifdef IFN_SMALL_PAIR_ROWS
    if (w->stage_event)
        w->stage_event(true);
#endif
    int failed = ifn_stage_picks(w->stripe, w->model, l, ids, 8 * count, true);
#ifdef IFN_SMALL_PAIR_ROWS
    if (w->stage_event)
        w->stage_event(false);
#endif
    if (failed ||
        ifn_small_cuda_ep_join(s->work, peer->work) ||
        ifn_small_cuda_prompt_device_post(s->work, l, NULL, rows, count, post, state,
                                          pos, taps))
        return IFN_FORMAT;
    return IFN_OK;
}

static ifn_status ifn_prompt_post(void *ctx, size_t l, const uint8_t *weights, const uint8_t *bias,
                                  float *rows, size_t count, const uint8_t *taps, size_t pos) {
    (void)weights;
    ifn_executor *w = ctx;
    return ifn_prompt_apply(w, l, bias, rows, count, taps, pos, ifn_small_cuda_mlp_post,
                            w->sequence.state[l >= IFN_SMALL_HALF]);
}

static ifn_status ifn_decode_post(void *ctx, size_t l, const uint8_t *weights, const uint8_t *bias,
                                  const float *source, size_t *ids, float *coeff, float *out,
                                  int *grouped, const uint8_t *taps, size_t pos) {
    (void)weights;
    ifn_executor *w = ctx;
    int g = l >= IFN_SMALL_HALF;
    ifn_stripe *s = w->stripe + g, *peer = w->stripe + 1 - g;
    ifn_small_route route;
    if (ifn_small_cuda_solo_stripe(s->work, peer->work, l, w->router[l], bias, source, &route,
                                   peer->live[l]) ||
        ((int)l == w->inject_layer && (w->injected = 1)) ||
        ifn_stage_picks(w->stripe, w->model, l, route.ids, 8, false) ||
        ifn_small_cuda_finish_stripes(s->work, peer->work, l, out, 1, ifn_small_cuda_mlp_post,
                                      w->sequence.state[g], pos, taps))
        return IFN_FORMAT;
    for (int i = 0; i < 8; i++) {
        ids[i] = route.ids[i];
        coeff[i] = route.coefficients[i];
    }
    *grouped = 1;
    return IFN_OK;
}

static int ifn_worker_close(ifn_executor *w) {
    int failed = 0;
    w->ready = false;
    for (int g = 0; g < 2; g++) {
        void *work = w->stripe[g].work;
        if (work) {
            failed |= ifn_small_cuda_scan_drain(work);
            failed |= ifn_small_cuda_prompt_abort(work);
        }
    }
    for (int g = 0; g < 2; g++) {
        failed |= cudaSetDevice(g);
        failed |= cudaDeviceSynchronize();
    }
    failed |= ifn_small_frames_free(w->sequence.frames);
    ifn_small_text_destroy(w->sequence.lane);
    for (int g = 1; g >= 0; g--) {
        ifn_stripe *s = &w->stripe[g];
        failed |= ifn_stage_close(s->team);
        if (w->sequence.state[g])
            failed |= ifn_small_cuda_sequence_destroy(w->sequence.state[g]);
        failed |= ifn_small_cuda_dense_release(&w->dense[g]);
        if (s->work)
            failed |= ifn_small_cuda_expert_destroy(s->work);
        if (cudaSetDevice(g)) {
            failed = 1;
            continue;
        }
        for (int i = 0; i < 2; i++)
            if (s->pool[i].base)
                failed |= cudaFree(s->pool[i].base);
        for (int i = IFN_SMALL_HALF * g; i < IFN_SMALL_HALF * (g + 1); i++)
            if (w->router[i])
                failed |= cudaFree(w->router[i]);
    }
    if (w->final)
        w->allocator.release(w->allocator.context, w->final);
    if (w->scratch)
        w->allocator.release(w->allocator.context, w->scratch);
    memset(w, 0, sizeof *w);
    return failed;
}

static ifn_status ifn_evaluate_one(void *, const int *, size_t, int *);
static ifn_status ifn_reset_one(void *);

static ifn_small_requirements ifn_worker_requirements(void) {
    const size_t mib = 1u << 20;
    /* 8K qualification profile. Charge head and dense banks, prefill
     * scratch and vendor headroom separately. No second host expert copy. */
    ifn_small_requirements req = {IFN_P1_CONTEXT,
                                  8192 * mib,
                                  0,
                                  16 * mib,
                                  {{3400, 560, 8192 * mib, 7168 * mib, 1024 * mib},
                                   {3400, 640, 6144 * mib, 7168 * mib, 1024 * mib}}};
#ifdef IFN_SMALL_WIDE_WORKER
    /* Fixed two-history lab profile. The projection tile is already allocated
     * for 22016 rows. Only the resident frame bank scales with prompt length
     * here. The planner accounts for both KV histories separately. */
    const size_t extra = (IFN_P1_PROMPT - 8192u) * IFN_SMALL_WIDTH * sizeof(float);
    req.device[0].workspace += extra * (1 + IFN_SMALL_HALF / IFN_SMALL_BLOCK);
    req.device[1].workspace += extra * (1 + IFN_SMALL_BLOCKS);
    req.device[0].nvfp4_slots = req.device[1].nvfp4_slots = 3100;
    req.device[0].mxfp8_slots = 504;
    req.device[1].mxfp8_slots = 552;
    req.host_fixed = 9 * 1024 * mib;
#endif
    return req;
}

static int ifn_prepare(ifn_executor *w, const ifn_small_mapped *m, const ifn_options *options,
                       int fail) {
    const size_t mib = 1u << 20;
    const int cpu[14] = {4, 12, 28, 36, 44, 52, 60, 5, 13, 29, 37, 45, 53, 61};
    ifn_small_requirements req = ifn_worker_requirements();
    ifn_small_limits limits = {10ull << 30, 16 * mib, {0, 0}};
    if (w->ready || w->model)
        return -1;
    if (ifn_options_resolve(options, &w->allocator))
        return -1;
    w->model = m;
    w->inject_layer = -1;
    for (int g = 0; g < 2; g++) {
        size_t total;
        if (cudaSetDevice(g) || cudaMemGetInfo(&limits.device[g], &total))
            return -1;
    }
    if (ifn_small_plan_striped(&req, &limits, &w->plan))
        return -1;
    w->sequence.lane = ifn_small_text_create_post(IFN_P1_CONTEXT, "cpu-avx2-fp32-v1", IFN_SMALL_HALF);
    w->scratch =
        w->allocator.allocate(w->allocator.context, 2ull * IFN_P1_PROMPT * sizeof *w->scratch);
    if (w->scratch)
        w->final = w->allocator.allocate(w->allocator.context,
                                         IFN_P1_PROMPT * IFN_SMALL_WIDTH * sizeof(float));
    if (fail == 1 && w->scratch && !w->final)
        w->injected = 1;
    if (!w->sequence.lane || !w->scratch || !w->final)
        return -1;
    if (ifn_small_frames_create(&w->sequence.frames, IFN_P1_PROMPT))
        return -1;
    for (int g = 0; g < 2; g++) {
        ifn_stripe *s = w->stripe + g;
        s->gpu = g;
        if (ifn_small_cuda_expert_create(g, &s->work) || ifn_small_cuda_routes_enable(s->work) ||
            ifn_small_cuda_prompt_reuse(s->work, 4) ||
            ifn_small_cuda_sequence_create_range(g, IFN_P1_CONTEXT, IFN_SMALL_HALF * g, IFN_SMALL_HALF * (g + 1), 0,
                                                 &w->sequence.state[g]) ||
            ifn_small_cuda_dense_bind_constants(w->sequence.state[g], &w->dense[g]) ||
            ifn_small_cuda_attention_post(w->sequence.state[g]) ||
            ifn_stage_open(&s->team, cpu + 7 * g) || cudaSetDevice(g))
            return -1;
        if (fail == 2 + g) {
            w->injected = fail;
            return -1;
        }
        for (int i = 0; i < 2; i++) {
            ifn_slot_pool *p = s->pool + i;
            p->capacity = i ? req.device[g].mxfp8_slots : req.device[g].nvfp4_slots;
            const size_t *b = m->expert[i ? IFN_SMALL_NV_LAYERS : 0][0].bytes;
            p->stride = b[0] + b[1] + b[2] + b[3];
            memset(p->key, -1, sizeof p->key);
            if (cudaMalloc((void **)&p->base, p->capacity * p->stride))
                return -1;
        }
        for (int l = IFN_SMALL_HALF * g; l < IFN_SMALL_HALF * (g + 1); l++) {
            size_t bytes = IFN_SMALL_EXPERTS * IFN_SMALL_WIDTH * 2;
            if (cudaMalloc((void **)&w->router[l], bytes) ||
                cudaMemcpy(w->router[l], m->layer[l][22], bytes, cudaMemcpyHostToDevice))
                return -1;
        }
    }
    for (int i = 0; i < 2; i++) {
        int id = ifn_small_cuda_fixed_algorithm(w->stripe[0].work, i);
        if (id < 0 || id != ifn_small_cuda_fixed_algorithm(w->stripe[1].work, i))
            return -1;
    }
    w->greedy = (ifn_small_greedy){w,
                                   IFN_P1_PROMPT,
                                   IFN_P1_OUTPUT,
                                   IFN_P1_CONTEXT,
                                   IFN_SMALL_VOCAB,
                                   ifn_evaluate_one,
                                   ifn_reset_one,
                                   false,
                                   false};
    w->ready = true;
    return 0;
}

static ifn_status ifn_step(ifn_executor *w, const int *tokens, size_t n) {
    if (!w->ready || w->poisoned)
        return IFN_GPU_ERROR;
    ifn_small_text_lane *lane = w->sequence.lane;
    const ifn_small_projection_ops ops = {.attention = ifn_attend,
                                          .convolution = ifn_unused_conv,
                                          .head = ifn_head,
                                          .attention_rows = ifn_attend_rows};
    if (!n || n > IFN_P1_PROMPT || lane->position + n > lane->capacity || (n > 1 && lane->position))
        return IFN_LIMIT;
    for (size_t i = 0; i < n; i++) {
        if (tokens[i] < 0 || tokens[i] >= IFN_SMALL_VOCAB)
            return IFN_INVALID_ARGUMENT;
        const ifn_small_mapped *m = w->model;
        w->text[i] = (ifn_small_text_weights){m->embed + 2ull * IFN_SMALL_WIDTH * tokens[i],
                                              m->norm, m->query, m->final, m->head};
    }
    w->poisoned = true;
    if (n > 1) {
        if (ifn_small_frames_length(w->sequence.frames, n))
            return IFN_FORMAT;
        lane->resident = w->sequence.frames;
        lane->prompt_post = ifn_prompt_post;
    } else
        lane->decode_post = ifn_decode_post;
    w->split = -1;
    ifn_status st = ifn_small_text_forward(lane, w->text, ifn_load_layer, ifn_unused_expert, &ops,
                                           NULL, w, NULL, w->final, w->logits, n, w->scratch,
                                           w->scratch + n, NULL, NULL);
    lane->resident = NULL;
    lane->prompt_post = NULL;
    lane->decode_post = NULL;
    if (st == IFN_CANCELLED && w->split >= 0) {
        /* Only the load-layer boundary may interrupt a forward. Both
         * stripes have joined. Fence the remaining work before invalidating
         * the validated prefix of advanced layers on both devices. */
        for (int g = 0; g < 2; ++g)
            if (cudaSetDevice(g) || cudaDeviceSynchronize() ||
                ifn_small_sequence_abort(w->sequence.state[g], lane->position, n, w->split))
                return IFN_GPU_ERROR;
        lane->position = lane->committed = 0;
        lane->failed = false;
        w->poisoned = false;
        return IFN_CANCELLED;
    }
    if (!st)
        w->poisoned = false;
    return st;
}

static int ifn_reset_history(ifn_sequence *sequence) {
    ifn_small_text_lane *lane = sequence->lane;
    for (int g = 0; g < 2; g++) {
        if (ifn_small_sequence_reset(sequence->state[g], lane->position))
            return -1;
    }
    lane->position = lane->committed = 0;
    return 0;
}

static int ifn_retire(ifn_executor *w) {
    if (!w->ready || w->poisoned)
        return -1;
    w->poisoned = true;
    if (ifn_reset_history(&w->sequence))
        return -1;
    w->poisoned = false;
    return 0;
}

static ifn_status ifn_evaluate_one(void *ctx, const int *input, size_t n, int *id) {
    ifn_executor *w = ctx;
    ifn_status st = ifn_step(w, input, n);
    if (st)
        return IFN_GPU_ERROR;
    *id = ifn_small_text_greedy(w->logits);
    if (w->observe)
        w->observe(w->probe, w->logits, sizeof w->logits);
    return IFN_OK;
}

static ifn_status ifn_reset_one(void *ctx) {
    ifn_executor *w = ctx;
    for (int g = 0; g < 2; g++) {
        unsigned long long tc;
        if (ifn_small_cuda_maya_tc_picks(w->stripe[g].work, &tc))
            return IFN_GPU_ERROR;
    }
    if (w->reset_probe)
        w->reset_probe(w->probe, false);
    if (ifn_retire(w))
        return IFN_GPU_ERROR;
    if (w->reset_probe)
        w->reset_probe(w->probe, true);
    return IFN_OK;
}
#endif
