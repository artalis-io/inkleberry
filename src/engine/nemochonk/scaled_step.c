/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "scaled_step.h"
#include "engine/ordered/scaled.h"
#include <math.h>
#include <string.h>

ifn_status ifn_nano_prepare_curve(const ifn_device_backend *b, void *stream,
                                  ifn_nano_scaled_scratch *w) {
    if (!b || !b->copy || !stream || !w)
        return IFN_INVALID_ARGUMENT;
    float chunk[256];
    const size_t count = sizeof w->curve / sizeof(float);
    for (size_t base = 0; base < count; base += 256) {
        size_t n = count - base < 256 ? count - base : 256;
        for (size_t j = 0; j < n; ++j) {
            uint32_t bits = (uint32_t)(base + j) << 16;
            float x;
            memcpy(&x, &bits, sizeof x);
            chunk[j] = 16 * tanhf(x / 16);
        }
        if (b->copy(b->context, w->curve + base, chunk, n * sizeof(float), IFN_COPY_H2D, stream))
            return IFN_GPU_ERROR;
    }
    return IFN_OK;
}

static ifn_status ifn_nano_pack_scaled(ifn_nano_device_history *h, const ifn_nano_scaled *m,
                                       size_t cols, size_t rows, ifn_nano_scaled_scratch *w,
                                       uint8_t *packed, uint8_t *scales, unsigned *host_invalid) {
    if (!h || !h->ready || !h->memory.copy || !h->memory.sync || !m || !m->weight || !m->scale ||
        !packed || !scales || !w || !host_invalid || !cols || cols > 12288 || cols % 32 || !rows ||
        m->cols != cols || m->rows != rows || rows > sizeof w->packed / cols)
        return IFN_INVALID_ARGUMENT;
    const ifn_device_backend *b = &h->memory;
    void *s = h->stream;
    size_t count = rows * cols, groups = count / 32;
    if (b->copy(b->context, w->source, m->weight, count * sizeof(uint16_t), IFN_COPY_H2D, s) ||
        b->copy(b->context, w->divisors, m->scale, groups * sizeof(float), IFN_COPY_H2D, s) ||
        ifn_checked_pack_mxfp8(w->source, count, w->divisors, groups, packed, scales, &w->invalid,
                               s) ||
        b->copy(b->context, host_invalid, &w->invalid, sizeof *host_invalid, IFN_COPY_D2H, s) ||
        b->sync(b->context, s)) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
    if (*host_invalid)
        return IFN_FORMAT;
    return IFN_OK;
}

static ifn_status ifn_nano_project_scaled(ifn_nano_device_history *h, const uint8_t *packed,
                                          const uint8_t *scales, const float *x, size_t cols,
                                          float *y, size_t rows, ifn_nano_scaled_scratch *w) {
#ifndef IFN_FP8_SOURCE_CONTROL
    const ifn_device_backend *b = &h->memory;
#endif
    void *s = h->stream;
    size_t count = rows * cols, groups = count / 32;
    if (
#ifndef IFN_FP8_SOURCE_CONTROL
        b->copy(b->context, w->input, x, cols * sizeof(float), IFN_COPY_D2D, s) ||
#endif
        ifn_checked_mxfp8_project(packed, count, scales, groups, w->input,
#ifdef IFN_FP8_SOURCE_CONTROL
                                  x,
#endif
                                  cols, w->activation_scales, y, rows, s)) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
    return IFN_OK;
}

#ifdef IFN_NANO_ALL_WEIGHTS
static bool ifn_nano_scaled_span(size_t cols, size_t rows, size_t capacity) {
    return cols && cols <= 12288 && cols % 32 == 0 && rows && rows <= 12288 &&
           capacity == rows * cols / 32 * 33;
}

ifn_status ifn_nano_prepare_scaled(ifn_nano_device_history *h, const ifn_nano_scaled *m,
                                   size_t cols, size_t rows, ifn_nano_scaled_scratch *w,
                                   uint8_t *dst, size_t capacity, unsigned *invalid) {
    if (!dst || !ifn_nano_scaled_span(cols, rows, capacity))
        return IFN_INVALID_ARGUMENT;
    return ifn_nano_pack_scaled(h, m, cols, rows, w, dst, dst + rows * cols, invalid);
}

ifn_status ifn_nano_apply_scaled(ifn_nano_device_history *h, const uint8_t *src, size_t capacity,
                                 const float *x, size_t cols, float *out, size_t rows,
                                 ifn_nano_scaled_scratch *w) {
    if (!h || !h->ready || !h->memory.copy || !src || !x || !out || !w ||
        !ifn_nano_scaled_span(cols, rows, capacity))
        return IFN_INVALID_ARGUMENT;
    return ifn_nano_project_scaled(h, src, src + rows * cols, x, cols, out, rows, w);
}
#endif

ifn_status ifn_nano_device_scaled(ifn_nano_device_history *h, const ifn_nano_scaled *m,
                                  const float *x, size_t cols, float *y, size_t rows,
                                  ifn_nano_scaled_scratch *w, unsigned *host_invalid) {
    if (!x || !y || !w)
        return IFN_INVALID_ARGUMENT;
    ifn_status status =
        ifn_nano_pack_scaled(h, m, cols, rows, w, w->packed, w->scales, host_invalid);
    if (status)
        return status;
    return ifn_nano_project_scaled(h, w->packed, w->scales, x, cols, y, rows, w);
}

static ifn_status ifn_nano_activate_feed(ifn_nano_device_history *h, ifn_nano_dense_scratch *d,
                                         unsigned width, ifn_nano_scaled_scratch *w) {
#ifdef IFN_FP8_CURVE_CONTROL
    int failed =
        ifn_checked_observed_groups(d->hidden, width, w->curve, sizeof w->curve / sizeof(float),
                                    w->input, w->activation_scales, h->stream);
#else
    int failed = ifn_checked_curve_square(d->hidden, width, w->curve,
                                          sizeof w->curve / sizeof(float), h->stream);
#endif
    if (failed) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
    return IFN_OK;
}

#ifdef IFN_NANO_RESIDENT_FEED
ifn_status ifn_nano_prepare_feed(ifn_nano_device_history *h, const ifn_nano_text *text,
                                 ifn_nano_scaled_scratch *w, uint8_t *dst, size_t bytes,
                                 ifn_nano_feed_bank *bank, unsigned *invalid) {
    if (!text || !dst || bytes != IFN_NANO_FEED_BYTES || !bank)
        return IFN_INVALID_ARGUMENT;
    *bank = (ifn_nano_feed_bank){0};
    for (size_t i = 0; i < sizeof text->blocks / sizeof *text->blocks; ++i) {
        const ifn_nano_block *b = &text->blocks[i];
        if (!b->ffn)
            continue;
        if ((b->ffn != '-' && b->ffn != 'E') ||
            b->layer >= sizeof bank->pair / sizeof *bank->pair || bank->pair[b->layer])
            return IFN_FORMAT;
        size_t width = b->ffn == '-' ? 12288 : 4096;
        size_t count = width * 3072, stride = count + count / 32;
        if (bytes < 2 * stride)
            return IFN_LIMIT;
        ifn_status status =
            ifn_nano_pack_scaled(h, &b->w1, 3072, width, w, dst, dst + count, invalid);
        if (!status)
            status = ifn_nano_pack_scaled(h, &b->w2, width, 3072, w, dst + stride,
                                          dst + stride + count, invalid);
        if (status)
            return status;
        bank->pair[b->layer] = dst;
        dst += 2 * stride;
        bytes -= 2 * stride;
    }
    return bytes ? IFN_FORMAT : IFN_OK;
}

#ifdef IFN_MX8_WRITE_CONTROL
ifn_status ifn_nano_feed_up(ifn_nano_device_history *h, const ifn_nano_block *b, const float *input,
                            ifn_nano_dense_scratch *d, ifn_nano_scaled_scratch *w,
                            const ifn_nano_feed_bank *bank, ifn_nano_output_matrix *result) {
    if (!result)
        return IFN_INVALID_ARGUMENT;
#else
ifn_status ifn_nano_device_feed_pair(ifn_nano_device_history *h, const ifn_nano_block *b,
                                     const float *input, ifn_nano_dense_scratch *d,
                                     ifn_nano_scaled_scratch *w, const ifn_nano_feed_bank *bank) {
#endif
    if (!h || !h->ready || !b || !input || !d || !w || !bank || !h->memory.copy ||
        (b->ffn != '-' && b->ffn != 'E') || b->layer >= sizeof bank->pair / sizeof *bank->pair ||
        !bank->pair[b->layer])
        return IFN_INVALID_ARGUMENT;
    unsigned width = b->ffn == '-' ? 12288 : 4096;
    size_t count = width * 3072;
    const uint8_t *up = bank->pair[b->layer], *down = up + count + count / 32;
    ifn_status status =
        ifn_nano_project_scaled(h, up, up + count, input, 3072, d->hidden, width, w);
    if (!status)
        status = ifn_nano_activate_feed(h, d, width, w);
    if (status)
        return status;
#ifdef IFN_MX8_WRITE_CONTROL
    *result = (ifn_nano_output_matrix){down, width};
    return IFN_OK;
}

ifn_status ifn_nano_project_write(ifn_nano_device_history *h, const ifn_nano_output_matrix *down,
                                  const float *input, float *projection, ifn_nano_scaled_scratch *w,
                                  const float *rows, const float *extra, const float *factors,

#ifdef IFN_FINITE_WRITE_CONTROL
                                  unsigned *invalid,
#endif
                                  float *out) {
    if (!h || !h->ready || !h->memory.copy || !down || !down->weights || !input || !projection ||
        !w || !rows || !factors || !out || (down->width != 4096 && down->width != 12288))
        return IFN_INVALID_ARGUMENT;
    size_t count = 3072 * down->width;
    if (
#ifndef IFN_FP8_SOURCE_CONTROL
        h->memory.copy(h->memory.context, w->input, input, down->width * sizeof(float),
                       IFN_COPY_D2D, h->stream) ||
#endif
        ifn_checked_mxfp8_write(down->weights, count, down->weights + count, count / 32, w->input,
#if defined(IFN_FP8_SOURCE_CONTROL) && !defined(IFN_FP8_CURVE_CONTROL)
                                input,
#endif
                                down->width, w->activation_scales, projection, 3072, rows, extra,
                                factors,
#ifdef IFN_FINITE_WRITE_CONTROL
                                invalid,
#endif
                                out, h->stream)) {
        h->ready = false;
        return IFN_GPU_ERROR;
    }
    return IFN_OK;
}
#else
    return ifn_nano_project_scaled(h, down, down + count, d->hidden, width, d->shared, 3072, w);
}
#endif
#else
ifn_status ifn_nano_device_dense(ifn_nano_device_history *h, const ifn_nano_block *b,
                                 const float *input, ifn_nano_dense_scratch *d,
                                 ifn_nano_scaled_scratch *w, unsigned *host_invalid) {
    if (!b || !d || (b->ffn != '-' && b->ffn != 'E'))
        return IFN_INVALID_ARGUMENT;
    unsigned width = b->ffn == '-' ? 12288 : 4096;
    ifn_status status =
        ifn_nano_device_scaled(h, &b->w1, input, 3072, d->hidden, width, w, host_invalid);
    if (!status)
        status = ifn_nano_activate_feed(h, d, width, w);
    if (status)
        return status;
    return ifn_nano_device_scaled(h, &b->w2, d->hidden, width, d->shared, 3072, w, host_invalid);
}
#endif
