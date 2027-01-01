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
#if defined(IFN_MX8_HEAD_CONTROL) || defined(IFN_MX8_GDP_CONTROL)
#include "engine/ordered/scaled.h"

/* Convert an admitted 3072-wide matrix in the ordinary projection staging
 * area. Complete validation before scratch or its status is reused. */
static ifn_status ifn_nano_pack_rows(ifn_nano_device_lane *lane, const uint8_t *weights,
                                     size_t rows, uint8_t *packed, uint8_t *scales) {
    ifn_nano_scaled_scratch *w = &lane->work->scaled;
    ifn_nano_device_history *h = &lane->history;
    const ifn_device_backend *b = &h->memory;

    enum { IFN_TILE_VALUES = 8192 * 3072 };

    _Static_assert(IFN_TILE_VALUES <= sizeof w->source / sizeof *w->source &&
                       IFN_TILE_VALUES / 32 <= sizeof w->divisors / sizeof *w->divisors,
                   "projection tile exceeds staging");
    if (!weights || !rows || rows > 262144)
        return IFN_INVALID_ARGUMENT;
    for (size_t i = 0; i < rows; i += 8192) {
        size_t n = rows - i < 8192 ? (rows - i) * 3072 : IFN_TILE_VALUES;
        if (b->copy(b->context, w->source, weights + i * 6144, 2 * n, IFN_COPY_H2D, h->stream) ||
            ifn_checked_calibrate_mxfp8(w->source, n, w->divisors, n / 32, packed + i * 3072,
                                        scales + i * 96, &w->invalid, h->stream) ||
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

#ifdef IFN_BAND_GDP_CONTROL
#include "engine/ordered/bf16_band.h"

static ifn_status ifn_nano_append_groups(ifn_nano_device_lane *lane, const uint8_t *src,
                                         unsigned groups, unsigned first, unsigned *index,
                                         unsigned entries, unsigned *words, unsigned capacity) {
    ifn_nano_device_history *h = &lane->history;
    const ifn_device_backend *b = &h->memory;
    ifn_nano_scaled_scratch *w = &lane->work->scaled;
    if (!src || !groups || groups > sizeof w->source / (256 * sizeof(uint16_t)))
        return IFN_FORMAT;
    size_t bytes = (size_t)groups * 256 * sizeof(uint16_t);
    if (first >= entries || groups > entries - first)
        return IFN_FORMAT;
    if (b->copy(b->context, w->source, src, bytes, IFN_COPY_H2D, h->stream) ||
        ifn_checked_band_append(w->source, groups, first, index, entries, words, capacity,
                                &w->invalid, h->stream) ||
        b->copy(b->context, &lane->status.invalid, &w->invalid, sizeof w->invalid, IFN_COPY_D2H,
                h->stream) ||
        b->sync(b->context, h->stream))
        return IFN_GPU_ERROR;
    return lane->status.invalid ? IFN_FORMAT : IFN_OK;
}

static ifn_status ifn_nano_pack_gdp(ifn_nano_device_lane *lane, const ifn_nano_gdp *g,
                                    ifn_nano_gdp_matrices *d) {
    const struct {
        const uint8_t *source;
        unsigned rows;
    } parts[] = {{g->q, 3072},    {g->k, 9216},   {g->v, 4608},
                 {g->gate, 1536}, {g->decay, 24}, {g->beta, 72}};

    unsigned first = 0;
    for (size_t i = 0; i < sizeof parts / sizeof *parts; ++i) {
        ifn_status status =
            ifn_nano_append_groups(lane, parts[i].source, parts[i].rows * 12, first, d->index,
                                   IFN_NANO_GDP_GROUPS, d->words, IFN_NANO_GDP_WORDS);
        if (status)
            return status;
        first += parts[i].rows * (3072 / 256);
    }
    if (first != IFN_NANO_GDP_GROUPS || !g->out)
        return IFN_FORMAT;
#ifdef IFN_BAND_1536_CONTROL
    return ifn_nano_append_groups(lane, g->out, IFN_NANO_OUT_GROUPS, 0, d->out_index,
                                  IFN_NANO_OUT_GROUPS, d->out_words, IFN_NANO_OUT_WORDS);
#else
    ifn_nano_device_history *h = &lane->history;
    const ifn_device_backend *b = &h->memory;

    return b->copy(b->context, d->out, g->out, sizeof d->out, IFN_COPY_H2D, h->stream)
               ? IFN_GPU_ERROR
               : IFN_OK;
#endif
}
#elif defined(IFN_MX8_GDP_CONTROL)
#if !defined(IFN_NANO_RESIDENT_GDP) || !defined(IFN_NANO_VECTOR_TRIAL) ||                          \
    defined(IFN_MX8_HEAD_CONTROL)
#error "GDP packing requires a resident vector trial with BF16 head"
#endif
static ifn_status ifn_nano_pack_gdp(ifn_nano_device_lane *lane, const ifn_nano_gdp *g,
                                    ifn_nano_gdp_matrices *d) {
    const ifn_device_backend *b = &lane->history.memory;
    void *s = lane->history.stream;
    if (!g->decay || !g->beta || !g->out)
        return IFN_INVALID_ARGUMENT;

    const struct {
        const uint8_t *source;
        size_t rows;
    } parts[] = {{g->q, 3072}, {g->k, 9216}, {g->v, 4608}, {g->gate, 1536}};

    size_t row = 0;
    for (size_t i = 0; i < sizeof parts / sizeof *parts; ++i) {
        if (parts[i].rows > sizeof d->packed / 3072 - row)
            return IFN_LIMIT;
        ifn_status status = ifn_nano_pack_rows(lane, parts[i].source, parts[i].rows,
                                               d->packed + row * 3072, d->scales + row * 96);
        if (status)
            return status;
        row += parts[i].rows;
    }
    if (row != sizeof d->packed / 3072)
        return IFN_FORMAT;
    if (b->copy(b->context, d->decay, g->decay, sizeof d->decay, IFN_COPY_H2D, s) ||
        b->copy(b->context, d->beta, g->beta, sizeof d->beta, IFN_COPY_H2D, s) ||
        b->copy(b->context, d->out, g->out, sizeof d->out, IFN_COPY_H2D, s))
        return IFN_GPU_ERROR;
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
#ifdef IFN_ROUTE_FORK_CONTROL
    if (ifn_ordered_branch_open(&lane->status.route_branch, b))
        return IFN_GPU_ERROR;
#endif
    void *base = NULL;
    int code = b->allocate(b->context, &base, ifn_nano_work_bytes());
    lane->work = base;
    if (code || !base)
        return IFN_GPU_ERROR;
#ifdef IFN_BAND_HEAD_CONTROL
    for (unsigned i = 0; i < 262144; i += 8192) {
        status = ifn_nano_append_groups(lane, text->output + (size_t)i * 6144, 8192 * 12, i * 12,
                                        lane->work->output_index, IFN_NANO_HEAD_GROUPS,
                                        lane->work->output_words, IFN_NANO_HEAD_WORDS);
        if (status)
            return status;
    }
#elif defined(IFN_MX8_HEAD_CONTROL)
    status = ifn_nano_pack_rows(lane, text->output, 262144, (uint8_t *)(void *)&lane->work->output,
                                (uint8_t *)(void *)&lane->work->output_scales);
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
#if defined(IFN_MX8_GDP_CONTROL) || defined(IFN_BAND_GDP_CONTROL)
        status = ifn_nano_pack_gdp(lane, &block->gdp, dst);
#else
        status = ifn_nano_upload_gdp_matrices(b, stream, &block->gdp, dst, sizeof *dst);
#endif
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
#ifdef IFN_ROUTE_FORK_CONTROL
#ifdef IFN_PARITY_CONTROL
    lane->decode = false;
    for (unsigned i = 0; i < 2; ++i) {
        ifn_ordered_replay *p = lane->parity + i;
        if ((p->graph || p->exec) &&
            (ifn_ordered_branch_drain(&lane->status.route_branch, &h->memory, h->stream) ||
             ifn_ordered_replay_close(p)))
            return IFN_GPU_ERROR;
    }
#endif
    if (ifn_ordered_branch_close(&lane->status.route_branch, &h->memory, h->stream))
        return IFN_GPU_ERROR;
#endif
    if (lane->work) {
        const ifn_device_backend *b = &h->memory;
        if (b->sync(b->context, h->stream) || b->release(b->context, lane->work))
            return IFN_GPU_ERROR;
        lane->work = NULL;
    }
    return ifn_nano_history_close(h);
}

#ifdef IFN_DEVICE_GREEDY_CONTROL
static ifn_status ifn_nano_receive_pick(ifn_nano_device_lane *l) {
    ifn_nano_device_history *h = &l->history;
    ifn_nano_device_work *d = l->work;
    const ifn_device_backend *b = &h->memory;
    if (b->copy(b->context, &l->status.invalid, &d->invalid, sizeof d->invalid, IFN_COPY_D2H,
                h->stream) ||
        b->sync(b->context, h->stream))
        return IFN_GPU_ERROR;
    return l->status.invalid < 262144 ? IFN_OK : IFN_FORMAT;
}
#endif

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
#ifdef IFN_BAND_HEAD_CONTROL
        if (ifn_checked_band_logits(d->output_index + i * 12, 8192 * 12, d->output_words, d->input,
                                    d->logits + i, 8192, h->stream))
            return IFN_GPU_ERROR;
#elif defined(IFN_MX8_HEAD_CONTROL)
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
#ifdef IFN_STATUS_PICK_CONTROL
        /* The layer joins precede this reduction on the main stream.
         * The next step clears the status before any writer runs. */
        int code =
            ifn_checked_argmax_status(d->logits, 262144, &d->invalid, d->attention.work.ids,
                                      sizeof d->attention.work.ids / sizeof(unsigned), h->stream);
#else
        /* Layer validation consumed both status words. Reuse them only
         * after that fence. The next step clears the device word. */
#ifdef IFN_SPLIT_PICK_CONTROL
        /* All attention observers and layer validation have completed.
         * These indices are per-step scratch, separate from KV and history. */
        int code =
            ifn_checked_argmax_split(d->logits, 262144, &d->invalid, d->attention.work.ids,
                                     sizeof d->attention.work.ids / sizeof(unsigned), h->stream);
#else
        int code = ifn_checked_argmax(d->logits, 262144, &d->invalid, h->stream);
#endif
#endif
        if (code)
            return IFN_GPU_ERROR;
#ifdef IFN_PARITY_CONTROL
        if (h->params)
            return IFN_OK;
#endif
        return ifn_nano_receive_pick(l);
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
    ifn_status status =
#ifdef IFN_PARITY_CONTROL
        h->params ? (ifn_checked_capture_embed(ifn_nano_constants_at(d)->embedding[0], h->params,
                                               d->rows.data, h->stream)
                         ? IFN_GPU_ERROR
                         : IFN_OK)
        :
#endif
        ifn_checked_broadcast(ifn_nano_constants_at(d)->embedding[token], 3072, 3, d->rows.data,
                              h->stream)
            ? IFN_GPU_ERROR
            : IFN_OK;
#else
    ifn_status status = ifn_nano_device_embed(h, l->text, token, &d->residual, &d->rows);
#endif
#ifdef IFN_GDP_FUSE_CONTROL
    h->capture_conv = observe != NULL;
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
#ifndef IFN_FINITE_WRITE_CONTROL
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
#endif
    return IFN_OK;
}

static ifn_status ifn_nano_validate_layers(ifn_nano_device_lane *l) {
    ifn_nano_device_history *h = &l->history;
    ifn_nano_device_work *d = l->work;
    if (h->memory.copy(h->memory.context, &l->status.invalid, &d->invalid, sizeof d->invalid,
                       IFN_COPY_D2H, h->stream) ||
        h->memory.sync(h->memory.context, h->stream))
        return IFN_GPU_ERROR;
    return l->status.invalid ? IFN_FORMAT : IFN_OK;
}

#ifdef IFN_PARITY_CONTROL
static ifn_status ifn_nano_replay_step(ifn_nano_device_lane *l, uint32_t token,
                                       bool (*cancel)(void *), void *context) {
    ifn_nano_device_history *h = &l->history;
    ifn_ordered_replay *p = l->parity + h->position % 2;
    if (!p->exec) {
        if (ifn_checked_capture_begin(h->stream))
            return IFN_GPU_ERROR;
#ifdef IFN_FIXED_REPLAY_CONTROL
        h->control = &l->work->control;
        h->params = h->control->inputs;
#else
        h->params = l->work->logits;
#endif
        /* Never interrupt a capture between a fork and its join. No work
         * executes until dispatch, which has its own cancellation poll. */
        ifn_status status = ifn_nano_run_layers(l, token, NULL, NULL, NULL, NULL);
        if (!status)
            status = ifn_nano_readout(l, NULL, NULL, NULL);
        h->params = NULL;
#ifdef IFN_FIXED_REPLAY_CONTROL
        h->control = NULL;
#endif
        h->staged_rows = 0;
        if (ifn_checked_capture_end(p, h->stream, status != IFN_OK))
            return IFN_GPU_ERROR;
    }
    if (cancel && cancel(context))
        return IFN_CANCELLED;
#ifdef IFN_FIXED_REPLAY_CONTROL
    ifn_step_control *params = &l->work->control;
#else
    float *params = l->work->logits;
#endif
    if (ifn_checked_replay(p, params, token, (unsigned)h->position, h->stream))
        return IFN_GPU_ERROR;
    return ifn_nano_receive_pick(l);
}
#endif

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
    ifn_status status;
#ifdef IFN_PARITY_CONTROL
    if (l->decode && winner)
        status = ifn_nano_replay_step(l, token, cancel, context);
    else
#endif
    {
        status = ifn_nano_run_layers(l, token, cancel, context, observe, opaque);
        /* Full logits must remain untouched on invalid layers. A prefill-only
         * step has no readout, so its status transfer is also its final fence. */
#ifdef IFN_STATUS_PICK_CONTROL
        if (!status && !winner)
#else
        if (!status)
#endif
            status = ifn_nano_validate_layers(l);
        if (!status && (logits || winner))
            status = ifn_nano_readout(l, logits, cancel, context);
    }
    if (!status) {
#ifdef IFN_STATUS_PICK_CONTROL
        status = ifn_nano_history_publish_synced(h, cancel, context);
#else
        status = ifn_nano_history_finish(h, cancel, context);
#endif
        if (!status && winner)
            *winner = l->status.invalid;
        return status;
    }
    h->staged_rows = 0;
#ifdef IFN_ROUTE_FORK_CONTROL
    /* Cancellation can interrupt submission before the join is queued. */
    int failed = ifn_ordered_branch_drain(&l->status.route_branch, &h->memory, h->stream);
#else
    int failed = h->memory.sync(h->memory.context, h->stream);
#endif
    if (failed || status == IFN_GPU_ERROR) {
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
