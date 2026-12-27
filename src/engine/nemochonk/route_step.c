/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "route_step.h"
#include "engine/ordered/checked.h"
#include "engine/ordered/experts.h"
#ifdef IFN_EXPERT_A8_CONTROL
#include "engine/ordered/scaled.h"

static int ifn_nano_expert_quantize(float *values, size_t count, uint8_t *scales, void *stream) {
#if defined(IFN_EXPERT_LOG2_CONTROL)
    return ifn_checked_log2_groups(values, count, scales, count / 32, stream);
#elif defined(IFN_EXPERT_FULL_E8M0_CONTROL)
    return ifn_checked_mxfp8_groups(values, count, scales, count / 32, stream);
#else
    return ifn_checked_fp8_groups(values, count, 32, 0, scales, count / 32, stream);
#endif
}
#endif

static ifn_status ifn_nano_expert_product(const ifn_device_backend *b, void *s,
                                          ifn_nano_route_scratch *d, const ifn_tensor_binding *w,
                                          const ifn_tensor_binding *scale, const float *x,
                                          size_t cols, float *out, size_t rows) {
    if (!w->info || !scale->info || !w->data || !scale->data ||
        w->info->bytes != sizeof d->weights || scale->info->bytes != sizeof d->scales)
        return IFN_FORMAT;
    if (b->copy(b->context, d->weights, w->data, sizeof d->weights, IFN_COPY_H2D, s) ||
        b->copy(b->context, d->scales, scale->data, sizeof d->scales, IFN_COPY_H2D, s) ||
        ifn_checked_mxfp4(d->weights, sizeof d->weights, d->scales, sizeof d->scales, x, cols, out,
                          rows, s))
        return IFN_GPU_ERROR;
    return IFN_OK;
}

ifn_status ifn_nano_route_step(const ifn_device_backend *b, void *s,
                               const ifn_nano_checkpoint *owner, const ifn_nano_block *block,
                               const float *input, ifn_nano_route_scratch *d, ifn_route_work *host,
                               bool (*cancel)(void *), void *context) {
    if (!b || !b->copy || !b->sync || !s || !owner || !block || block->ffn != 'E' || !input || !d ||
        !host)
        return IFN_INVALID_ARGUMENT;
    const ifn_nano_router *r = &block->router;
    if (!r->gate || !r->bias || !r->down)
        return IFN_INVALID_ARGUMENT;
    if (cancel && cancel(context))
        return IFN_CANCELLED;
    if (b->copy(b->context, d->gate, r->gate, sizeof d->gate, IFN_COPY_H2D, s) ||
        b->copy(b->context, d->bias, r->bias, sizeof d->bias, IFN_COPY_H2D, s) ||
        ifn_checked_bf16_logits(d->gate, sizeof d->gate, input, 3072, d->logits, 512, s) ||
        ifn_checked_sigmoid_route(d->logits, d->bias, 512, 10, 3.16f, &d->work, s) ||
        b->copy(b->context, host, &d->work, sizeof *host, IFN_COPY_D2H, s) ||
        b->sync(b->context, s))
        return IFN_GPU_ERROR;
    if (host->invalid)
        return IFN_FORMAT;
    if (b->copy(b->context, d->down, r->down, sizeof d->down, IFN_COPY_H2D, s) ||
        ifn_checked_bf16_project(d->down, sizeof d->down, input, 3072, d->latent, 768, s))
        return IFN_GPU_ERROR;
    const float *latent = d->latent;
#ifdef IFN_EXPERT_A8_CONTROL
    /* Keep the pre-conversion projection available to the observer. */
    if (b->copy(b->context, d->rounded_latent, latent, sizeof d->latent, IFN_COPY_D2D, s) ||
        ifn_nano_expert_quantize(d->rounded_latent, 768, d->activation_scales, s))
        return IFN_GPU_ERROR;
    latent = d->rounded_latent;
#endif
    for (unsigned j = 0; j < 10; j++) {
        if (cancel && cancel(context))
            return IFN_CANCELLED;
        ifn_nano_expert e;
        ifn_status status = ifn_nano_bind_expert(owner->shards, 4, block->layer, host->ids[j], &e);
        if (!status)
            status = ifn_nano_expert_product(b, s, d, &e.w1, &e.s1, latent, 768, d->hidden, 4096);
        if (!status && ifn_checked_capped_square(d->hidden, 4096, 16, s))
            status = IFN_GPU_ERROR;
#ifdef IFN_EXPERT_A8_CONTROL
        if (!status && ifn_nano_expert_quantize(d->hidden, 4096, d->activation_scales, s))
            status = IFN_GPU_ERROR;
#endif
        if (!status)
            status = ifn_nano_expert_product(b, s, d, &e.w2, &e.s2, d->hidden, 4096,
                                             d->rows + j * 768, 768);
        if (status)
            return status;
    }
    if (ifn_checked_weighted_sum(d->rows, d->work.weights, d->sum, 768, 10, s))
        return IFN_GPU_ERROR;
    return IFN_OK;
}
