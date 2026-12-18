/* SPDX-License-Identifier: Apache-2.0 */
#include "executor.h"
#include "small/worker.h"
#include <stdio.h>

struct ifn_small_worker {
    ifn_executor engine;
    bool (*cancelled)(void *);
    void *context;
    bool teardown_failed;
};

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
    ifn_small_requirements req = ifn_worker_requirements();
    const ifn_small_limits limits = {SIZE_MAX, SIZE_MAX, {SIZE_MAX, SIZE_MAX}};
    return ifn_small_plan_striped(&req, &limits, plan);
}

ifn_status ifn_small_worker_close(ifn_small_worker **ptr) {
    if (!*ptr)
        return IFN_OK;
    /* A destructive teardown may partially consume resources. Retrying
     * it or treating a NULL worker as proof of reclamation is unsafe. */
    if ((*ptr)->teardown_failed)
        return IFN_GPU_ERROR;
    ifn_executor *w = &(*ptr)->engine;
    /* Do not free buffers when device work may still refer to them. */
    for (int g = 0; g < 2; ++g)
        if (cudaSetDevice(g) || cudaDeviceSynchronize())
            return IFN_GPU_ERROR;
    ifn_options a = w->allocator;
    if (ifn_worker_close(w)) {
        (*ptr)->teardown_failed = true;
        return IFN_GPU_ERROR;
    }
    a.release(a.context, *ptr);
    *ptr = NULL;
    return IFN_OK;
}

ifn_status ifn_small_worker_open(ifn_small_worker **ptr, const ifn_small_mapped *weights,
                                 const ifn_options *a) {
    *ptr = a->allocate(a->context, sizeof **ptr);
    if (!*ptr)
        return IFN_OUT_OF_MEMORY;
    memset(*ptr, 0, sizeof **ptr);
    ifn_executor *w = &(*ptr)->engine;
    if (ifn_prepare(w, weights, a, 0))
        return IFN_GPU_ERROR;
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
    ifn_executor *w = &worker->engine;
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

ifn_status ifn_small_worker_retire(ifn_small_worker *worker) {
    ifn_executor *w = &worker->engine;
    return w->sequence.lane->position ? ifn_reset_one(w) : IFN_OK;
}
