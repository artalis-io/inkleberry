/* SPDX-License-Identifier: Apache-2.0 */
#ifdef IFN_SMALL_PAIR_ROWS
#include "pair.h"
#include <time.h>

static double ifn_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}
#else
#include "executor.h"
#endif
#include "small/worker.h"
#ifdef IFN_SMALL_VISION
#include "vision_prefill.h"
#endif
#include <stdio.h>

struct ifn_small_worker {
#ifdef IFN_SMALL_PAIR_ROWS
    ifn_pair pair;
    ifn_small_cohort cohort;
    unsigned paired;
#else
    ifn_executor engine;
#endif
    ifn_options allocator;
    bool (*cancelled)(void *);
    void *context;
    bool teardown_failed;
#ifdef IFN_SMALL_VISION
    ifn_vision_patch_owner *encoder;
#endif
};

static ifn_executor *ifn_engine_of(ifn_small_worker *w) {
#ifdef IFN_SMALL_PAIR_ROWS
    return &w->pair.owner;
#else
    return &w->engine;
#endif
}

_Static_assert((int)IFN_P1_PROMPT == (int)IFN_SMALL_INPUT_LIMIT &&
                   (int)IFN_P1_OUTPUT == (int)IFN_SMALL_OUTPUT_LIMIT,
               "provider geometry");

ifn_status ifn_small_worker_devices(char names[IFN_SMALL_DEVICE_NAMES]) {
    int count = 0;
    if (cudaGetDeviceCount(&count) || count != 2)
        return IFN_UNSUPPORTED;
    for (int i = 0; i < 2; ++i) {
        struct cudaDeviceProp p;
        if (cudaGetDeviceProperties(&p, i) || p.major != 12 || p.minor != 0)
            return IFN_UNSUPPORTED;
        char *d = names + 41 * i;
        if (i)
            d[-1] = ',';
        memcpy(d, "GPU-", 4);
        d += 4;
        for (int j = 0; j < 16; ++j) {
            if (j == 4 || j == 6 || j == 8 || j == 10)
                *d++ = '-';
            snprintf(d, 3, "%02x", (unsigned char)p.uuid.bytes[j]);
            d += 2;
        }
    }
    return IFN_OK;
}

ifn_status ifn_small_worker_plan(ifn_small_plan *plan) {
#ifdef IFN_SMALL_PAIR_ROWS
    return ifn_execution_plan(2, true, plan);
#else
    return ifn_execution_plan(1, false, plan);
#endif
}

ifn_status ifn_small_worker_close(ifn_small_worker **ptr) {
    if (!*ptr)
        return IFN_OK;
    /* A destructive teardown may partially consume resources. Retrying
     * it or treating a NULL worker as proof of reclamation is unsafe. */
    if ((*ptr)->teardown_failed)
        return IFN_GPU_ERROR;
    ifn_options a = (*ptr)->allocator;
#ifdef IFN_SMALL_PAIR_ROWS
    if (ifn_pair_close(&(*ptr)->pair)) {
#else
    ifn_executor *w = ifn_engine_of(*ptr);
    /* Do not free buffers when device work may still refer to them. */
    for (int g = 0; g < 2; ++g)
        if (cudaSetDevice(g) || cudaDeviceSynchronize())
            return IFN_GPU_ERROR;
#ifdef IFN_SMALL_VISION
    if (ifn_vision_patch_destroy(&(*ptr)->encoder))
        return IFN_GPU_ERROR;
#endif
    if (ifn_worker_close(w)) {
#endif
        (*ptr)->teardown_failed = true;
        return IFN_GPU_ERROR;
    }
    a.release(a.context, *ptr);
    *ptr = NULL;
    return IFN_OK;
}

ifn_status ifn_small_worker_open(ifn_small_worker **ptr, const ifn_small_mapped *weights,
                                 const ifn_small_plan *plan, const ifn_options *a) {
    *ptr = a->allocate(a->context, sizeof **ptr);
    if (!*ptr)
        return IFN_OUT_OF_MEMORY;
    memset(*ptr, 0, sizeof **ptr);
    (*ptr)->allocator = *a;
    ifn_executor *w = ifn_engine_of(*ptr);
#ifdef IFN_SMALL_PAIR_ROWS
    ifn_pair *p = &(*ptr)->pair;
    ifn_status rc = ifn_pair_open(p, weights, plan, a);
    if (rc)
        return rc;
    p->scan = true;
#ifdef IFN_SMALL_PAIR_AGING
    p->retain = w->stripe[0].average = w->stripe[1].average = true;
#endif
    (*ptr)->cohort = (ifn_small_cohort){p,
                                        IFN_P1_PROMPT,
                                        IFN_P1_OUTPUT,
                                        IFN_P1_CONTEXT,
                                        IFN_SMALL_VOCAB,
                                        ifn_pair_prompt,
                                        ifn_pair_advance,
                                        ifn_pair_reset,
                                        {{0}},
                                        false,
                                        false};
#else
    ifn_status rc = ifn_prepare(w, weights, a, plan, 0);
    if (rc)
        return rc;
#endif
    /* Exercise both device stages and both prompt and scalar allocations
       before publication. No caller history or emitted output. */
    const int tokens[] = {1, 2};
    int output[2];
    ifn_small_request probe = {tokens, 2, output, 2};
    if (ifn_small_generate(&w->greedy, &probe))
        return IFN_GPU_ERROR;
    for (int g = 0; g < 2; ++g) {
        size_t free_bytes, total;
        if (cudaSetDevice(g) || cudaMemGetInfo(&free_bytes, &total))
            return IFN_GPU_ERROR;
        if (total - free_bytes > w->plan.peak.device[g])
            return IFN_LIMIT;
    }
    return IFN_OK;
}

static bool ifn_interrupted(void *ctx, size_t layer) {
    (void)layer;
    ifn_small_worker *w = ctx;
    return w->cancelled(w->context);
}

ifn_status ifn_small_worker_step(ifn_small_worker *worker, const int32_t *ids, size_t n,
                                 int32_t *out, bool (*cancelled)(void *), void *context) {
    ifn_executor *w = ifn_engine_of(worker);
    worker->cancelled = cancelled;
    worker->context = context;
    w->interrupt = ifn_interrupted;
    w->request = worker;
    ifn_status rc = ifn_step(w, ids, n);
    w->interrupt = NULL;
    w->request = NULL;
    worker->context = NULL;
    if (rc)
        return rc == IFN_CANCELLED && !w->poisoned ? IFN_CANCELLED : IFN_GPU_ERROR;
    *out = ifn_small_text_greedy(w->logits);
    return *out < 0 || *out >= IFN_SMALL_VOCAB ? IFN_GPU_ERROR : IFN_OK;
}

#ifdef IFN_SMALL_VISION
ifn_status ifn_small_worker_enable_vision(ifn_small_worker *worker, size_t cells) {
    ifn_executor *w = ifn_engine_of(worker);
    const ifn_safetensors *file = w->model->shard[IFN_SMALL_MODEL_SHARDS - 1];
    ifn_vision_patch_backend backend = ifn_vision_fp32_cuda_backend();
    ifn_status rc =
        ifn_vision_patch_create_geometry(IFN_SMALL_VISION_GEOMETRY, cells, 0, &worker->allocator,
                                         &backend, IFN_VISION_FP32, &worker->encoder);
    if (!rc)
        rc = ifn_vision_patch_prepare(worker->encoder, file);
    if (!rc)
        rc = ifn_vision_encoder_prepare(worker->encoder, file, 64);
    if (rc)
        return rc;
    size_t available, total;
    if (cudaSetDevice(0) || cudaMemGetInfo(&available, &total))
        return IFN_GPU_ERROR;
    return total - available > w->plan.peak.device[0] ? IFN_LIMIT : IFN_OK;
}

ifn_status ifn_small_worker_image(ifn_small_worker *worker, const int32_t *ids, size_t n,
                                  const ifn_vision_request_image *image, const ifn_options *staging,
                                  int32_t *out, bool (*cancelled)(void *), void *context) {
    ifn_executor *w = ifn_engine_of(worker);
    ifn_small_image_source source = {worker->encoder, cancelled, context};
    worker->cancelled = cancelled;
    worker->context = context;
    w->interrupt = ifn_interrupted;
    w->request = worker;
    ifn_status rc = ifn_small_image_prefill(w, ids, n, image, &source, staging);
    w->interrupt = NULL;
    w->request = NULL;
    worker->context = NULL;
    worker->cancelled = NULL;
    if (w->poisoned)
        return IFN_GPU_ERROR;
    if (rc)
        return rc;
    *out = ifn_small_text_greedy(w->logits);
    return *out < 0 || *out >= IFN_SMALL_VOCAB ? IFN_GPU_ERROR : IFN_OK;
}
#endif

ifn_status ifn_small_worker_retire(ifn_small_worker *worker) {
    ifn_executor *w = ifn_engine_of(worker);
    return w->sequence.lane->position ? ifn_reset_one(w) : IFN_OK;
}

#ifdef IFN_SMALL_PAIR_ROWS
#ifdef IFN_SMALL_INTERLEAVE
#include "borrow.h"

typedef struct {
    ifn_small_cohort *cohort;
    ifn_small_ticket peer;
    const ifn_small_peer_sink *sink;
    size_t layer, interval;
} ifn_small_yield;

static int ifn_yield_peer(void *ctx, size_t layer) {
    ifn_small_yield *y = ctx;
    if (layer != ++y->layer)
        return 1;
    if (!y->sink->ready(y->sink->context))
        return 0;
    /* Keep both handoffs short. Cancellation is polled even on skipped layers. */
    if (layer != IFN_SMALL_LAYERS - 1 && (layer - 1) % y->interval)
        return 0;
    /* The interrupt belongs to the suspended prompt. A borrowed token must
     * finish on its own history even if the incoming client disconnects. */
    ifn_pair *pair = y->cohort->owner;
    pair->owner.interrupt = NULL;
#ifdef IFN_SMALL_INTERLEAVE_TRACE
    double begin = ifn_now();
#endif
    int failed = ifn_borrow_decode(y->cohort, y->peer);
    pair->owner.interrupt = ifn_interrupted;
    if (failed)
        return 1;
    y->sink->emit(y->sink->context, y->cohort->lanes[y->peer.slot].token);
#ifdef IFN_SMALL_INTERLEAVE_TRACE
    fprintf(stderr, "ifn_yield %zu %.9f %.9f\n", layer, begin, ifn_now());
#endif
    return 0;
}
#endif

ifn_status ifn_small_worker_admit(ifn_small_worker *w, unsigned slot, const int32_t *ids, size_t n,
                                  size_t count, int32_t *id, const ifn_small_peer_sink *sink,
                                  bool (*cancelled)(void *), void *context) {
    ifn_small_ticket ticket;
    ifn_executor *owner = &w->pair.owner;
    if (slot >= 2 || owner->boundary || owner->schedule || owner->interrupt || !cancelled)
        return IFN_GPU_ERROR;
    w->cancelled = cancelled;
    w->context = context;
    owner->interrupt = ifn_interrupted;
    owner->request = w;
#ifdef IFN_SMALL_INTERLEAVE
    unsigned peer = 1 - slot;
    ifn_small_yield y = {
        &w->cohort, {w->cohort.lanes[peer].generation, peer}, sink, 0, IFN_SMALL_INTERLEAVE};
#ifdef IFN_SMALL_INTERLEAVE_START
    /* Tiny prompts have short layers. Avoid charging a full decode per layer. */
    if (n <= 64)
        y.interval = 8;
#endif
    if (sink && n > 1) {
        owner->schedule = &y;
        owner->boundary = ifn_yield_peer;
    }
#else
    (void)sink;
#endif
#ifdef IFN_SMALL_INTERLEAVE_TRACE
    double start = ifn_now();
#endif
    ifn_status rc = ifn_small_admit(&w->cohort, slot, ids, n, count, &ticket);
#ifdef IFN_SMALL_INTERLEAVE_TRACE
    fprintf(stderr, "ifn_admit %u %zu %.9f %.9f\n", slot, n, start, ifn_now());
#endif
    owner->interrupt = NULL;
    owner->request = NULL;
    w->context = NULL;
    w->cancelled = NULL;
#ifdef IFN_SMALL_INTERLEAVE
    owner->boundary = NULL;
    owner->schedule = NULL;
#endif
    if (rc == IFN_CANCELLED && (owner->poisoned || owner->split < 0))
        return IFN_GPU_ERROR;
    if (!rc) {
        w->paired = 0;
        *id = w->cohort.lanes[slot].token;
    }
    return rc;
}

ifn_status ifn_small_worker_tick(ifn_small_worker *w, unsigned mask, int32_t ids[2]) {
    if (mask == 3)
        ifn_age_pair(&w->pair.owner, w->paired);
    ifn_status rc = mask == 3 ? ifn_small_tick(&w->cohort) : ifn_small_tick_ready(&w->cohort, mask);
    if (!rc) {
        w->paired += mask == 3;
        for (unsigned i = 0; i < 2; ++i)
            if (mask & (1u << i))
                ids[i] = w->cohort.lanes[i].token;
    }
    return rc;
}

ifn_status ifn_small_worker_drop(ifn_small_worker *w, unsigned slot) {
    ifn_small_ticket t = {w->cohort.lanes[slot].generation, slot};
    return ifn_small_detach(&w->cohort, t, true);
}
#endif
