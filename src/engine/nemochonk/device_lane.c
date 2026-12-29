/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "device_lane.h"
#ifdef IFN_DEVICE_GREEDY_CONTROL
#include "engine/ordered/argmax.h"
#endif
#include "engine/ordered/experts.h"
#include "engine/ordered/residual.h"
#ifdef IFN_GDP_CARRY_CONTROL
#include "engine/ordered/checked.h"
#endif
#include <math.h>
#ifdef IFN_MX8_HEAD_CONTROL
#include "engine/ordered/scaled.h"

/* Convert one tile at a time in the ordinary projection staging area.
 * Complete each validation before scratch or its status is reused. */
static ifn_status ifn_nano_prepare_head(ifn_nano_device_lane *lane, const uint8_t *weights) {
    ifn_nano_device_work *d = lane->work;
    ifn_nano_scaled_scratch *w = &d->scaled;
    ifn_nano_device_history *h = &lane->history;
    const ifn_device_backend *b = &h->memory;

    enum { IFN_TILE_VALUES = 8192 * 3072 };

    _Static_assert(IFN_TILE_VALUES <= sizeof w->source / sizeof *w->source &&
                       IFN_TILE_VALUES / 32 <= sizeof w->divisors / sizeof *w->divisors,
                   "output tile exceeds staging");
    for (size_t i = 0; i < 262144; i += 8192) {
        if (b->copy(b->context, w->source, weights + i * 6144, 2 * IFN_TILE_VALUES, IFN_COPY_H2D,
                    h->stream) ||
            ifn_checked_calibrate_mxfp8(w->source, IFN_TILE_VALUES, w->divisors,
                                        IFN_TILE_VALUES / 32, d->output[i], d->output_scales[i],
                                        &w->invalid, h->stream) ||
            b->copy(b->context, &lane->status.invalid, &w->invalid, sizeof w->invalid, IFN_COPY_D2H,
                    h->stream) ||
            b->sync(b->context, h->stream))
            return IFN_GPU_ERROR;
        if (lane->status.invalid)
            return IFN_FORMAT;
    }
    return IFN_OK;
}
#endif

ifn_status ifn_nano_device_prepare(ifn_nano_device_lane *lane, const ifn_nano_text *text,
                                   const ifn_device_backend *b, void *stream, size_t limit,
                                   int32_t (*fill)(void *, int32_t, size_t, void *)) {
    size_t capacity = text && text->owner ? text->owner->config.context : 0;
    return ifn_nano_device_prepare_sized(lane, text, capacity, b, stream, limit, fill);
}

ifn_status ifn_nano_device_prepare_sized(ifn_nano_device_lane *lane, const ifn_nano_text *text,
                                         size_t capacity, const ifn_device_backend *b, void *stream,
                                         size_t limit,
                                         int32_t (*fill)(void *, int32_t, size_t, void *)) {
    if (!lane || lane->text || lane->work || lane->history.base || !text || !text->owner ||
        !text->embedding || !text->output || !b || !b->available || !b->allocate || !b->release ||
        !b->copy || !b->sync || !stream || !fill)
        return IFN_INVALID_ARGUMENT;
    if (!capacity || capacity > text->owner->config.context || limit < ifn_nano_work_bytes())
        return IFN_LIMIT;
    ifn_nano_history_plan plan;
    ifn_status status = ifn_nano_plan_history(capacity, limit - ifn_nano_work_bytes(), &plan);
    if (status)
        return status;
    size_t available = 0;
    if (b->available(b->context, &available))
        return IFN_GPU_ERROR;
    if (available < plan.bytes + ifn_nano_work_bytes())
        return IFN_OUT_OF_MEMORY;
    status = ifn_nano_history_prepare(&lane->history, capacity, plan.bytes, b, stream, fill);
    if (status)
        return status;
    void *base = NULL;
    int code = b->allocate(b->context, &base, ifn_nano_work_bytes());
    lane->work = base;
    if (code || !base)
        return IFN_GPU_ERROR;
#ifdef IFN_MX8_HEAD_CONTROL
    status = ifn_nano_prepare_head(lane, text->output);
    if (status)
        return status;
#elif defined(IFN_NANO_RESIDENT_OUTPUT)
    if (b->copy(b->context, lane->work->output, text->output, sizeof lane->work->output,
                IFN_COPY_H2D, stream))
        return IFN_GPU_ERROR;
#endif
#ifdef IFN_NANO_RESIDENT_GDP
    size_t slot = 0;
    for (size_t i = 0; i < 40; ++i) {
        const ifn_nano_block *block = &text->blocks[i];
        if (block->mixer != 'M')
            continue;
        if (slot >= IFN_NANO_GDP_SLOTS)
            return IFN_FORMAT;
        ifn_nano_gdp_matrices *dst = ifn_nano_gdp_bank(lane->work) + slot++;
        status = ifn_nano_upload_gdp_matrices(b, stream, &block->gdp, dst, sizeof *dst);
        if (status)
            return status;
    }
    if (slot != IFN_NANO_GDP_SLOTS)
        return IFN_FORMAT;
#endif
#ifdef IFN_NANO_RESIDENT_FEED
    uint8_t *feed = (uint8_t *)(ifn_nano_gdp_bank(lane->work) + IFN_NANO_GDP_SLOTS);
    status = ifn_nano_prepare_feed(&lane->history, text, &lane->work->scaled, feed,
                                   IFN_NANO_FEED_BYTES, &lane->status.feed, &lane->status.invalid);
    if (status)
        return status;
#endif
#ifdef IFN_NANO_RESIDENT_ROUTE
    status = ifn_nano_prepare_routes(b, stream, text, feed + IFN_NANO_FEED_BYTES,
                                     IFN_NANO_ROUTE_BYTES, &lane->status.routes);
    if (status)
        return status;
#endif
#ifdef IFN_NANO_ALL_WEIGHTS
    status = ifn_nano_prepare_constants(&lane->history, text, lane->work, &lane->status.invalid);
    if (status)
        return status;
#endif
    status = ifn_nano_prepare_curve(b, stream, &lane->work->scaled);
    if (!status)
        lane->text = text;
    return status;
}

ifn_status ifn_nano_device_close(ifn_nano_device_lane *lane) {
    if (!lane)
        return IFN_INVALID_ARGUMENT;
    lane->text = NULL;
    ifn_nano_device_history *h = &lane->history;
    if (lane->work) {
        const ifn_device_backend *b = &h->memory;
        if (b->sync(b->context, h->stream) || b->release(b->context, lane->work))
            return IFN_GPU_ERROR;
        lane->work = NULL;
    }
    return ifn_nano_history_close(h);
}

static ifn_status ifn_nano_readout(ifn_nano_device_lane *l, float *logits, bool (*cancel)(void *),
                                   void *context) {
    ifn_nano_device_history *h = &l->history;
    ifn_nano_device_work *d = l->work;
    const ifn_device_backend *b = &h->memory;
#ifdef IFN_NANO_ALL_WEIGHTS
    ifn_nano_residual_scratch *readout = &ifn_nano_constants_at(d)->readout;
#else
    ifn_nano_residual_scratch *readout = &d->residual;
#endif
    ifn_status status = ifn_nano_device_read(h, &l->text->readout, readout, &d->rows, d->input);
    if (status)
        return status;
    for (size_t i = 0; i < 262144; i += 8192) {
        if (cancel && cancel(context))
            return IFN_CANCELLED;
#ifdef IFN_MX8_HEAD_CONTROL
        if (ifn_checked_mxfp8_linear(d->output[i], 8192u * 3072, d->output_scales[i],
                                     8192u * (3072 / 32), d->input, 3072, d->logits + i, 8192,
                                     h->stream))
            return IFN_GPU_ERROR;
#else
        size_t bytes = 8192u * 3072 * sizeof(uint16_t);
#ifdef IFN_NANO_RESIDENT_OUTPUT
        const void *tile = d->output[i];
#else
        if (b->copy(b->context, d->scaled.source, l->text->output + i * 6144, bytes, IFN_COPY_H2D,
                    h->stream))
            return IFN_GPU_ERROR;
        const void *tile = d->scaled.source;
#endif
        if (ifn_checked_bf16_logits(tile, bytes, d->input, 3072, d->logits + i, 8192, h->stream))
            return IFN_GPU_ERROR;
#endif
    }
#ifdef IFN_DEVICE_GREEDY_CONTROL
    if (!logits) {
        /* Layer validation consumed both status words. Reuse them only
         * after that fence. The next step clears the device word. */
        if (ifn_checked_argmax(d->logits, 262144, &d->invalid, h->stream) ||
            b->copy(b->context, &l->status.invalid, &d->invalid, sizeof d->invalid, IFN_COPY_D2H,
                    h->stream) ||
            b->sync(b->context, h->stream))
            return IFN_GPU_ERROR;
        return l->status.invalid < 262144 ? IFN_OK : IFN_FORMAT;
    }
#endif
    if (b->copy(b->context, logits, d->logits, sizeof d->logits, IFN_COPY_D2H, h->stream) ||
        b->sync(b->context, h->stream))
        return IFN_GPU_ERROR;
    for (size_t i = 0; i < 262144; ++i)
        if (!isfinite(logits[i]))
            return IFN_FORMAT;
    return IFN_OK;
}

static ifn_status ifn_nano_run_layers(ifn_nano_device_lane *l, uint32_t token,
                                      bool (*cancel)(void *), void *context,
                                      ifn_nano_device_observer observe, void *opaque) {
    ifn_nano_device_history *h = &l->history;
    ifn_nano_device_work *d = l->work;
#ifdef IFN_MX4_INDEXED_CONTROL
    /* An invalid first route may leave weights unwritten. The indexed
     * projections emit zeros and mark the token invalid before readout. */
    if (h->fill(d->experts.work.weights, 0, sizeof d->experts.work.weights, h->stream))
        return IFN_GPU_ERROR;
#endif
    if (h->fill(&d->invalid, 0, sizeof d->invalid, h->stream))
        return IFN_GPU_ERROR;
#ifdef IFN_NANO_ALL_WEIGHTS
    ifn_status status = ifn_checked_broadcast(ifn_nano_constants_at(d)->embedding[token], 3072, 3,
                                              d->rows.data, h->stream)
                            ? IFN_GPU_ERROR
                            : IFN_OK;
#else
    ifn_status status = ifn_nano_device_embed(h, l->text, token, &d->residual, &d->rows);
#endif
    size_t g = 0, s = 0;
    for (size_t i = 0; !status && i < 40; ++i) {
        if (cancel && cancel(context))
            return IFN_CANCELLED;
        const ifn_nano_block *b = l->text->blocks + i;
        size_t mixer = b->mixer == 'M' ? g++ : s++;
        status = ifn_nano_device_block(h, l->text->owner, b, mixer, d, &l->status, cancel, context);
        if (!status && observe)
            status = observe(opaque, l, b, mixer);
    }
    if (status)
        return status;
    if (g != 32 || s != 8 || h->staged_rows != 255u)
        return IFN_FORMAT;
    const ifn_state_region *next = &h->plan.bank[1 - h->position % 2];
    const unsigned char *base = h->base;
#ifdef IFN_GDP_CARRY_CONTROL
    if (ifn_checked_gdp_bank((const ifn_gdp_state *)(base + next->offset), next->bytes, &d->invalid,
                             h->stream))
        return IFN_GPU_ERROR;
#else
    if (next->bytes / sizeof(float) > UINT32_MAX)
        return IFN_LIMIT;
    if (ifn_checked_finite((const float *)(base + next->offset),
                           (unsigned)(next->bytes / sizeof(float)), &d->invalid, h->stream))
        return IFN_GPU_ERROR;
#endif
    if (h->memory.copy(h->memory.context, &l->status.invalid, &d->invalid, sizeof d->invalid,
                       IFN_COPY_D2H, h->stream) ||
        h->memory.sync(h->memory.context, h->stream))
        return IFN_GPU_ERROR;
    return l->status.invalid ? IFN_FORMAT : IFN_OK;
}

static ifn_status ifn_nano_step_impl(ifn_nano_device_lane *l, uint32_t token, float *logits,
                                     size_t count, unsigned *winner, bool (*cancel)(void *),
                                     void *context, ifn_nano_device_observer observe,
                                     void *opaque) {
    if (!l || !l->text || !l->work || !l->history.ready || token >= 262144 ||
        count != (logits ? 262144u : 0u))
        return IFN_INVALID_ARGUMENT;
    ifn_nano_device_history *h = &l->history;
    if (h->position >= h->plan.capacity)
        return IFN_LIMIT;
    if (cancel && cancel(context))
        return IFN_CANCELLED;
    ifn_status status = ifn_nano_run_layers(l, token, cancel, context, observe, opaque);
    if (!status && (logits || winner))
        status = ifn_nano_readout(l, logits, cancel, context);
    if (!status) {
        status = ifn_nano_history_finish(h, cancel, context);
        if (!status && winner)
            *winner = l->status.invalid;
        return status;
    }
    h->staged_rows = 0;
    if (h->memory.sync(h->memory.context, h->stream) || status == IFN_GPU_ERROR) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
    return status;
}

ifn_status ifn_nano_device_step(ifn_nano_device_lane *l, uint32_t token, float *logits,
                                size_t count, bool (*cancel)(void *), void *context,
                                ifn_nano_device_observer observe, void *opaque) {
    return ifn_nano_step_impl(l, token, logits, count, NULL, cancel, context, observe, opaque);
}

#ifdef IFN_DEVICE_GREEDY_CONTROL
ifn_status ifn_nano_device_greedy(ifn_nano_device_lane *l, uint32_t token, unsigned *winner,
                                  bool (*cancel)(void *), void *context) {
    return ifn_nano_step_impl(l, token, NULL, 0, winner, cancel, context, NULL, NULL);
}
#endif
