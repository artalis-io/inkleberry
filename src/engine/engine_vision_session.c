/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "engine_internal.h"
#include "engine_vision_internal.h"
#include "engine_vision_session.h"
#include <math.h>
#include <stddef.h>
#include <string.h>

struct ifn_vision_attachment {
    size_t image_count;

    struct {
        ifn_vision_span span;
        size_t offset, injected;
    } images[IFN_VISION_REQUEST_IMAGES];

    bool pending;
    float *features;
};

_Static_assert(sizeof(struct ifn_vision_attachment) % _Alignof(float) == 0,
               "image attachment tail must preserve float alignment");

ifn_status ifn_vision_bf16_features(float *data, size_t count) {
    if (!data || !count)
        return IFN_INVALID_ARGUMENT;
    for (size_t i = 0; i < count; ++i) {
        uint32_t bits;
        memcpy(&bits, data + i, sizeof bits);
        if ((bits & 0x7f800000u) == 0x7f800000u)
            return IFN_FORMAT;
        bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
        if ((bits & 0x7f800000u) == 0x7f800000u)
            return IFN_FORMAT;
        memcpy(data + i, &bits, sizeof bits);
    }
    return IFN_OK;
}

ifn_status ifn_vision_session_validate(ifn_session *s, const ifn_vision_request *r,
                                       const int32_t *tokens, size_t count,
                                       const ifn_decode_options *options) {
    if (!s || !r || !r->encoder || !r->image_count || r->image_count > IFN_VISION_REQUEST_IMAGES ||
        r->encoder->profile != IFN_VISION_FP32 || r->encoder->device != s->weights->config.device)
        return IFN_INVALID_ARGUMENT;
    if (s->config.use_graphs || s->prefix.enabled || options->draft_tokens || options->adaptive)
        return IFN_UNSUPPORTED;
    if (!r->encoder->ready || !r->encoder->block_ready ||
        r->encoder->block_count != IFN_VISION_LAYERS || r->encoder->poisoned)
        return IFN_GPU_ERROR;
    size_t total = 0, cells[IFN_VISION_REQUEST_IMAGES];
    ifn_vision_span spans[IFN_VISION_REQUEST_IMAGES];
    for (size_t i = 0; i < r->image_count; i++) {
        const ifn_vision_request_image *image = &r->images[i];
        size_t floats;
        if (!image->pixels || !image->rows || !image->cols || image->span.image != i ||
            !ifn_size_mul(image->rows, image->cols, &cells[i]) ||
            !ifn_size_mul(cells[i], 4800, &floats) || image->count != floats ||
            !ifn_size_add(total, cells[i], &total) || total > r->encoder->max_tokens)
            return IFN_INVALID_ARGUMENT;
        spans[i] = image->span;
        for (size_t j = 0; j < floats; ++j)
            if (!isfinite(image->pixels[j]))
                return IFN_INVALID_ARGUMENT;
    }
    return ifn_vision_validate_spans(tokens, count, spans, r->image_count, cells, r->image_count);
}

static bool ifn_vision_session_cancel(void *context) {
    ifn_session *s = context;
    return atomic_load_explicit(&s->cancelled, memory_order_acquire) ||
           (s->request_control && s->request_control->cancelled(s->request_control->context));
}

ifn_status ifn_vision_session_begin(ifn_session *s, const ifn_vision_request *r) {
    if (!s || !r || !r->image_count || r->image_count > IFN_VISION_REQUEST_IMAGES)
        return IFN_INVALID_ARGUMENT;
    size_t total = 0, bytes, allocation;
    for (size_t i = 0; i < r->image_count; ++i)
        if (!ifn_size_add(total, r->images[i].span.count, &total))
            return IFN_LIMIT;
    if (!ifn_size_mul(total, 2304 * sizeof(float), &bytes) ||
        !ifn_size_add(sizeof(struct ifn_vision_attachment), bytes, &allocation))
        return IFN_LIMIT;
    struct ifn_vision_attachment *a = s->allocator.allocate(s->allocator.context, allocation);
    if (!a)
        return IFN_OUT_OF_MEMORY;
    memset(a, 0, sizeof *a);
    a->features = (float *)(void *)(a + 1);
    a->image_count = r->image_count;
    size_t offset = 0;
    ifn_status rc = IFN_OK;
    for (size_t i = 0; i < r->image_count && !rc; ++i) {
        const ifn_vision_request_image *image = &r->images[i];
        size_t floats = image->span.count * 2304;
        a->images[i].span = image->span;
        a->images[i].offset = offset;
        rc = ifn_vision_encoder_run(r->encoder, image->rows, image->cols, image->pixels,
                                    image->count, ifn_vision_session_cancel, s, NULL, NULL);
        if (!rc)
            rc = ifn_vision_encoder_read(r->encoder, a->features + offset, floats * sizeof(float));
        if (!rc)
            rc = ifn_vision_bf16_features(a->features + offset, floats);
        offset += floats;
    }
    if (rc != IFN_OK) {
        s->allocator.release(s->allocator.context, a);
        /* An uncertain encoder drain also stops this shared GPU executor. */
        if (r->encoder->poisoned) {
            s->status = IFN_GPU_ERROR;
            s->poisoned = true;
        }
        return rc;
    }
    s->vision = a;
    return IFN_OK;
}

void ifn_vision_session_apply(ifn_session *s, int32_t position, int32_t batch, float *device) {
    if (!s->vision || s->status != IFN_OK)
        return;
    struct ifn_vision_attachment *a = s->vision;
    if (!device || position < 0 || batch < 1 || batch > 2048) {
        s->status = IFN_FORMAT;
        return;
    }
    const ifn_weight_backend *b = &s->weights->backend;
    for (size_t i = 0; i < a->image_count && !s->status; ++i) {
        ifn_vision_span span = a->images[i].span;
        size_t block, image, count;
        ifn_status rc =
            ifn_vision_span_overlap(span, (size_t)position, (size_t)batch, &block, &image, &count);
        if (!rc && !count)
            continue;
        size_t injected = a->images[i].injected;
        if (rc || image != injected || injected > span.count || count > span.count - injected) {
            s->status = IFN_FORMAT;
            return;
        }
        a->pending = true; /* Even a failed async copy can retain its source. */
        int code = b->copy(b->context, device + block * 2304,
                           a->features + a->images[i].offset + image * 2304,
                           count * 2304 * sizeof(float), 0, s->stream);
        ifn_ar_check(s, code, "copy image embedding override");
        if (!s->status)
            a->images[i].injected += count;
    }
}

bool ifn_vision_session_complete(const ifn_session *s) {
    if (s->vision)
        for (size_t i = 0; i < s->vision->image_count; ++i)
            if (s->vision->images[i].injected != s->vision->images[i].span.count)
                return false;
    return true;
}

/* Called under the decoder lease/device scope, also on failed generation and
 * close retry. Unknown completion keeps owned host bytes alive with the session. */
void ifn_vision_session_retire(ifn_session *s) {
    if (!s->vision)
        return;
    if (s->vision->pending) {
        const ifn_weight_backend *b = &s->weights->backend;
        int code = b->sync(b->context, s->stream);
        if (code) {
            if (s->status == IFN_CANCELLED)
                s->status = IFN_OK;
            ifn_ar_check(s, code, "retire image attachment");
            s->poisoned = true;
            return;
        }
    }
    s->allocator.release(s->allocator.context, s->vision);
    s->vision = NULL;
}
