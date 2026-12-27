/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "sparse_step.h"

ifn_status ifn_nano_stage_row(ifn_nano_device_history *h, size_t mixer, const float *index,
                              const float *key, const float *value) {
    if (!h || !h->ready || !h->memory.copy || mixer >= 8 || !index || !key || !value)
        return IFN_INVALID_ARGUMENT;
    if (h->position >= h->plan.capacity)
        return IFN_LIMIT;
    const ifn_nano_cache_layout *c = h->plan.cache + mixer;
    const ifn_device_backend *b = &h->memory;
    unsigned char *base = h->base;
    size_t i = h->position * 128 * sizeof(float);
    if (b->copy(b->context, base + c->index.offset + i, index, 128 * sizeof(float), IFN_COPY_D2D,
                h->stream) ||
        b->copy(b->context, base + c->keys.offset + 2 * i, key, 256 * sizeof(float), IFN_COPY_D2D,
                h->stream) ||
        b->copy(b->context, base + c->values.offset + 2 * i, value, 256 * sizeof(float),
                IFN_COPY_D2D, h->stream)) {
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
    if (ifn_checked_sparse((unsigned)h->position + 1, (const float *)(base + c->index.offset), iq,
                           weights, (const float *)(base + c->keys.offset),
                           (const float *)(base + c->values.offset), q, w, out, h->stream)) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
    return IFN_OK;
}
