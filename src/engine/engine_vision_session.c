/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "engine_internal.h"
#include "engine_vision_internal.h"
#include "engine_vision_session.h"
#include <math.h>
#include <stddef.h>
#include <string.h>

struct ifn_vision_attachment {
    ifn_vision_span span;
    size_t injected;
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
    size_t total, floats;
    if (!s || !r || !r->encoder || !r->pixels || !r->rows || !r->cols ||
        !ifn_size_mul(r->rows, r->cols, &total) || !ifn_size_mul(total, 4800, &floats) ||
        r->count != floats || total > r->encoder->max_tokens ||
        r->encoder->profile != IFN_VISION_FP32 || r->encoder->device != s->weights->config.device ||
        r->span.image != 0)
        return IFN_INVALID_ARGUMENT;
    if (s->config.use_graphs || s->prefix.enabled || options->draft_tokens || options->adaptive)
        return IFN_UNSUPPORTED;
    if (!r->encoder->ready || !r->encoder->block_ready ||
        r->encoder->block_count != IFN_VISION_LAYERS || r->encoder->poisoned)
        return IFN_GPU_ERROR;
    for (size_t i = 0; i < floats; ++i)
        if (!isfinite(r->pixels[i]))
            return IFN_INVALID_ARGUMENT;
    return ifn_vision_validate_spans(tokens, count, &r->span, 1, &total, 1);
}

static bool ifn_vision_session_cancel(void *context) {
    ifn_session *s = context;
    return atomic_load_explicit(&s->cancelled, memory_order_acquire) ||
           (s->request_control && s->request_control->cancelled(s->request_control->context));
}

ifn_status ifn_vision_session_begin(ifn_session *s, const ifn_vision_request *r) {
    size_t bytes, allocation;
    if (!ifn_size_mul(r->span.count, 2304 * sizeof(float), &bytes) ||
        !ifn_size_add(sizeof(struct ifn_vision_attachment), bytes, &allocation))
        return IFN_LIMIT;
    struct ifn_vision_attachment *a = s->allocator.allocate(s->allocator.context, allocation);
    if (!a)
        return IFN_OUT_OF_MEMORY;
    a->features = (float *)(void *)(a + 1);
    a->span = r->span;
    a->injected = 0;
    a->pending = false;
    ifn_status rc = ifn_vision_encoder_run(r->encoder, r->rows, r->cols, r->pixels, r->count,
                                           ifn_vision_session_cancel, s, NULL, NULL);
    if (rc == IFN_OK)
        rc = ifn_vision_encoder_read(r->encoder, a->features, bytes);
    if (rc == IFN_OK)
        rc = ifn_vision_bf16_features(a->features, bytes / sizeof(float));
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
    size_t block = 0, image = 0, count = 0;
    ifn_status rc = !device || position < 0 || batch < 1 || batch > 2048
                        ? IFN_INVALID_ARGUMENT
                        : ifn_vision_span_overlap(a->span, (size_t)position, (size_t)batch, &block,
                                                  &image, &count);
    if (rc == IFN_OK && !count)
        return;
    if (rc != IFN_OK || image != a->injected || a->injected > a->span.count ||
        count > a->span.count - a->injected) {
        s->status = IFN_FORMAT;
        return;
    }
    const ifn_weight_backend *b = &s->weights->backend;
    a->pending = true; /* Even a failed async copy can retain its source. */
    int code = b->copy(b->context, device + block * 2304, a->features + image * 2304,
                       count * 2304 * sizeof(float), 0, s->stream);
    ifn_ar_check(s, code, "copy image embedding override");
    if (s->status == IFN_OK)
        a->injected += count;
}

bool ifn_vision_session_complete(const ifn_session *s) {
    return !s->vision || s->vision->injected == s->vision->span.count;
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
