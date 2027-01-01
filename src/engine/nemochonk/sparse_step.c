/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "sparse_step.h"
#ifdef IFN_FP8_STAGE_CONTROL
#include "engine/ordered/scaled.h"
#endif

ifn_status ifn_nano_stage_row(ifn_nano_device_history *h, size_t mixer,
#ifdef IFN_FP8_STAGE_CONTROL
                              float *index, float *key, float *value, float *iq, uint8_t *scales
#else
                              const float *index, const float *key, const float *value
#endif
) {
    if (!h || !h->ready || !h->memory.copy || mixer >= 8 || !index || !key || !value)
        return IFN_INVALID_ARGUMENT;
    if (h->position >= h->plan.capacity)
        return IFN_LIMIT;
    const ifn_nano_cache_layout *c = h->plan.cache + mixer;
    unsigned char *base = h->base;
    size_t i = h->position * 128 * sizeof(float);
#ifdef IFN_FP8_STAGE_CONTROL
#ifdef IFN_PARITY_CONTROL
    if (h->params)
        i = 0;
#endif
    int failed = ifn_checked_sparse_groups(
#ifdef IFN_PARITY_CONTROL
        h->params,
#endif
        iq, index, key, value, scales, (float *)(base + c->index.offset + i),
        (float *)(base + c->keys.offset + 2 * i), (float *)(base + c->values.offset + 2 * i),
        h->stream);
#else
    const ifn_device_backend *b = &h->memory;
    int failed = b->copy(b->context, base + c->index.offset + i, index, 128 * sizeof(float),
                         IFN_COPY_D2D, h->stream) ||
                 b->copy(b->context, base + c->keys.offset + 2 * i, key, 256 * sizeof(float),
                         IFN_COPY_D2D, h->stream) ||
                 b->copy(b->context, base + c->values.offset + 2 * i, value, 256 * sizeof(float),
                         IFN_COPY_D2D, h->stream);
#endif
    if (failed) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
    h->staged_rows |= 1u << mixer;
    return IFN_OK;
}

ifn_status ifn_nano_sparse_step(ifn_nano_device_history *h, size_t mixer, const float *iq,
                                const float *weights, const float *q, ifn_sparse_work *w,
                                float *out) {
    if (!h || !h->ready || mixer >= 8 || !iq || !weights || !q || !w || !out)
        return IFN_INVALID_ARGUMENT;
    if (h->position >= h->plan.capacity)
        return IFN_LIMIT;
    const ifn_nano_cache_layout *c = h->plan.cache + mixer;
    if (!(h->staged_rows & (1u << mixer)))
        return IFN_INVALID_ARGUMENT;
    const unsigned char *base = h->base;
    const float *index = (const float *)(base + c->index.offset);
    const float *keys = (const float *)(base + c->keys.offset);
    const float *values = (const float *)(base + c->values.offset);
    int failed;
#ifdef IFN_FIXED_REPLAY_CONTROL
    if (h->control)
        failed = ifn_checked_sparse_fixed(h->control, index, iq, weights, keys, values, q, w, out,
                                          h->stream);
    else
#endif
        failed = ifn_checked_sparse((unsigned)h->position + 1, index, iq, weights, keys, values, q,
                                    w, out, h->stream);
    if (failed) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
    return IFN_OK;
}
