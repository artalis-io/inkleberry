/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "route_step.h"
#include "engine/ordered/checked.h"
#include "engine/ordered/experts.h"
#if defined(IFN_EXPERT_GROUP_A8_CONTROL) && !defined(IFN_MX4_GROUP_CONTROL)
#error "Batched activation conversion needs grouped projections"
#endif
#if defined(IFN_EXPERT_A8_CONTROL) || defined(IFN_EXPERT_GROUP_A8_CONTROL)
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

#ifdef IFN_NANO_RESIDENT_ROUTE
static ifn_status ifn_nano_upload_expert(const ifn_device_backend *b, void *stream,
                                         const ifn_nano_expert *e, ifn_nano_expert_weights *dst) {
    const struct {
        const ifn_tensor_binding *binding;
        void *target;
        size_t bytes;
    } parts[] = {{&e->w1, dst->w1, sizeof dst->w1},
                 {&e->s1, dst->s1, sizeof dst->s1},
                 {&e->w2, dst->w2, sizeof dst->w2},
                 {&e->s2, dst->s2, sizeof dst->s2}};

    for (size_t i = 0; i < sizeof parts / sizeof *parts; ++i) {
        const ifn_tensor_binding *t = parts[i].binding;
        if (!t->data || !t->info || t->info->bytes != parts[i].bytes)
            return IFN_FORMAT;
        if (b->copy(b->context, parts[i].target, t->data, parts[i].bytes, IFN_COPY_H2D, stream))
            return IFN_GPU_ERROR;
    }
    return IFN_OK;
}

ifn_status ifn_nano_prepare_routes(const ifn_device_backend *b, void *stream,
                                   const ifn_nano_text *text, void *storage, size_t bytes,
                                   ifn_nano_route_bank *bank) {
    if (!b || !b->copy || !stream || !text || !text->owner || !storage || !bank ||
        (uintptr_t)storage % _Alignof(ifn_nano_route_source) || bytes != IFN_NANO_ROUTE_BYTES)
        return IFN_INVALID_ARGUMENT;
    ifn_nano_route_bank pending = {0};
    ifn_nano_route_source *base = storage;
    size_t slots = 0;
    for (size_t i = 0; i < sizeof text->blocks / sizeof *text->blocks; ++i) {
        const ifn_nano_block *block = &text->blocks[i];
        if (block->ffn != 'E')
            continue;
        size_t layer = block->layer;
        const ifn_nano_router *r = &block->router;
        if (layer >= sizeof pending.block / sizeof *pending.block || pending.block[layer] ||
            slots >= IFN_NANO_ROUTE_SLOTS || !r->gate || !r->bias || !r->down || !r->up || !r->norm)
            return IFN_FORMAT;
        ifn_nano_route_source *dst = base + slots++;
        if (b->copy(b->context, dst->gate, r->gate, sizeof dst->gate, IFN_COPY_H2D, stream) ||
            b->copy(b->context, dst->bias, r->bias, sizeof dst->bias, IFN_COPY_H2D, stream) ||
            b->copy(b->context, dst->down, r->down, sizeof dst->down, IFN_COPY_H2D, stream) ||
            b->copy(b->context, dst->up, r->up, sizeof dst->up, IFN_COPY_H2D, stream) ||
            b->copy(b->context, dst->norm, r->norm, sizeof dst->norm, IFN_COPY_H2D, stream))
            return IFN_GPU_ERROR;
        for (size_t id = 0; id < 512; ++id) {
            ifn_nano_expert e;
            ifn_status status = ifn_nano_bind_expert(text->owner->shards, 4, layer, id, &e);
            if (!status)
                status = ifn_nano_upload_expert(b, stream, &e, dst->experts + id);
            if (status)
                return status;
        }
        pending.block[layer] = dst;
    }
    if (slots != IFN_NANO_ROUTE_SLOTS)
        return IFN_FORMAT;
    *bank = pending;
    return IFN_OK;
}
#else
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
#endif

ifn_status ifn_nano_route_step(const ifn_device_backend *b, void *s,
                               const ifn_nano_route_source *owner, const ifn_nano_block *block,
                               const float *input, ifn_nano_route_scratch *d,
                               ifn_nano_route_status *result, bool (*cancel)(void *),
                               void *context) {
    if (!b || !b->copy || !b->sync || !s || !owner || !block || block->ffn != 'E' || !input || !d ||
        !result)
        return IFN_INVALID_ARGUMENT;
    const ifn_nano_router *r = &block->router;
    if (!r->gate || !r->bias || !r->down)
        return IFN_INVALID_ARGUMENT;
    if (cancel && cancel(context))
        return IFN_CANCELLED;
#ifdef IFN_NANO_RESIDENT_ROUTE
    const void *gate = owner->gate;
    const float *bias = owner->bias;
    const void *down = owner->down;
#else
    const void *gate = d->gate;
    const float *bias = d->bias;
    const void *down = d->down;
    if (b->copy(b->context, d->gate, r->gate, sizeof d->gate, IFN_COPY_H2D, s) ||
        b->copy(b->context, d->bias, r->bias, sizeof d->bias, IFN_COPY_H2D, s))
        return IFN_GPU_ERROR;
#endif
    if (ifn_checked_bf16_logits(gate, sizeof d->gate, input, 3072, d->logits, 512, s) ||
        ifn_checked_sigmoid_route(d->logits, bias, 512, 10, 3.16f, &d->work, s))
        return IFN_GPU_ERROR;
#ifndef IFN_MX4_INDEXED_CONTROL
    if (b->copy(b->context, result, &d->work, sizeof *result, IFN_COPY_D2H, s) ||
        b->sync(b->context, s))
        return IFN_GPU_ERROR;
    if (result->invalid)
        return IFN_FORMAT;
#endif
#ifndef IFN_NANO_RESIDENT_ROUTE
    if (b->copy(b->context, d->down, r->down, sizeof d->down, IFN_COPY_H2D, s))
        return IFN_GPU_ERROR;
#endif
    if (ifn_checked_bf16_project(down, sizeof d->down, input, 3072, d->latent, 768, s))
        return IFN_GPU_ERROR;
    const float *latent = d->latent;
#ifdef IFN_EXPERT_A8_CONTROL
    /* Keep the pre-conversion projection available to the observer. */
    if (b->copy(b->context, d->rounded_latent, latent, sizeof d->latent, IFN_COPY_D2D, s) ||
        ifn_nano_expert_quantize(d->rounded_latent, 768, d->activation_scales, s))
        return IFN_GPU_ERROR;
    latent = d->rounded_latent;
#elif defined(IFN_EXPERT_GROUP_A8_CONTROL)
    /* Grouped W1 writes to grouped[], leaving the serial hidden row free.
     * Preserve latent for observation. Resident weights keep their own scales. */
    _Static_assert(sizeof d->hidden >= sizeof d->latent && sizeof d->scales >= 10 * 4096 / 32,
                   "insufficient grouped activation storage");
    if (b->copy(b->context, d->hidden, latent, sizeof d->latent, IFN_COPY_D2D, s) ||
        ifn_nano_expert_quantize(d->hidden, 768, d->scales, s))
        return IFN_GPU_ERROR;
    latent = d->hidden;
#endif
#ifdef IFN_MX4_INDEXED_CONTROL
    /* Keep the same cancellation opportunities before submitting W1.
     * Slots stay in router order. Only the device resolves the IDs. */
    for (unsigned j = 0; j < 10; ++j)
        if (cancel && cancel(context))
            return IFN_CANCELLED;
    const uint8_t *base = (const uint8_t *)(const void *)&owner->experts;
    const size_t span = sizeof owner->experts, stride = sizeof owner->experts[0];
    const size_t w1 = offsetof(ifn_nano_expert_weights, w1);
    const size_t s1 = offsetof(ifn_nano_expert_weights, s1);
    const size_t w2 = offsetof(ifn_nano_expert_weights, w2);
    const size_t s2 = offsetof(ifn_nano_expert_weights, s2);
    const ifn_mxfp4_bank first = {base + w1, base + s1, span - w1, span - s1, stride, stride, 512};
    const ifn_mxfp4_bank second = {base + w2, base + s2, span - w2, span - s2, stride, stride, 512};
    if (ifn_checked_mxfp4_indexed(&first, &d->work, 10, latent, 768, d->grouped, 10 * 4096, 768,
                                  4096, result, s) ||
        ifn_checked_capped_square(d->grouped, 10 * 4096, 16, s) ||
        ifn_checked_mxfp4_indexed(&second, &d->work, 10, d->grouped, 10 * 4096, d->rows, 10 * 768,
                                  4096, 768, result, s))
        return IFN_GPU_ERROR;
#elif defined(IFN_MX4_GROUP_CONTROL)
    ifn_mxfp4_projection first[10], second[10];
    for (unsigned j = 0; j < 10; ++j) {
        if (cancel && cancel(context))
            return IFN_CANCELLED;
        if (result->ids[j] >= 512)
            return IFN_FORMAT;
        const ifn_nano_expert_weights *e = owner->experts + result->ids[j];
        float *mid = d->grouped + j * 4096;
        first[j] = (ifn_mxfp4_projection){e->w1, e->s1, latent, mid, sizeof e->w1, sizeof e->s1};
        second[j] = (ifn_mxfp4_projection){e->w2,        e->s2,       mid, d->rows + j * 768,
                                           sizeof e->w2, sizeof e->s2};
    }
    if (ifn_checked_mxfp4_group(first, 10, 768, 4096, s) ||
        ifn_checked_capped_square(d->grouped, 10 * 4096, 16, s) ||
#ifdef IFN_EXPERT_GROUP_A8_CONTROL
        /* Every 4096-element row begins on a fresh 32-value scale group. */
        ifn_nano_expert_quantize(d->grouped, 10 * 4096, d->scales, s) ||
#endif
        ifn_checked_mxfp4_group(second, 10, 4096, 768, s))
        return IFN_GPU_ERROR;
#else
    for (unsigned j = 0; j < 10; j++) {
        if (cancel && cancel(context))
            return IFN_CANCELLED;
#ifdef IFN_NANO_RESIDENT_ROUTE
        if (result->ids[j] >= 512)
            return IFN_FORMAT;
        const ifn_nano_expert_weights *e = owner->experts + result->ids[j];
        ifn_status status = ifn_checked_mxfp4(e->w1, sizeof e->w1, e->s1, sizeof e->s1, latent, 768,
                                              d->hidden, 4096, s)
                                ? IFN_GPU_ERROR
                                : IFN_OK;
#else
        ifn_nano_expert e;
        ifn_status status =
            ifn_nano_bind_expert(owner->shards, 4, block->layer, result->ids[j], &e);
        if (!status)
            status = ifn_nano_expert_product(b, s, d, &e.w1, &e.s1, latent, 768, d->hidden, 4096);
#endif
        if (!status && ifn_checked_capped_square(d->hidden, 4096, 16, s))
            status = IFN_GPU_ERROR;
#ifdef IFN_EXPERT_A8_CONTROL
        if (!status && ifn_nano_expert_quantize(d->hidden, 4096, d->activation_scales, s))
            status = IFN_GPU_ERROR;
#endif
#ifdef IFN_NANO_RESIDENT_ROUTE
        if (!status && ifn_checked_mxfp4(e->w2, sizeof e->w2, e->s2, sizeof e->s2, d->hidden, 4096,
                                         d->rows + j * 768, 768, s))
            status = IFN_GPU_ERROR;
#else
        if (!status)
            status = ifn_nano_expert_product(b, s, d, &e.w2, &e.s2, d->hidden, 4096,
                                             d->rows + j * 768, 768);
#endif
        if (status)
            return status;
    }
#endif
#ifndef IFN_WEIGHTED_RMS_CONTROL
    if (ifn_checked_weighted_sum(d->rows, d->work.weights, d->sum, 768, 10, s))
        return IFN_GPU_ERROR;
#endif
    return IFN_OK;
}
