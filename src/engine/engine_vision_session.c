/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "engine_internal.h"
#include "engine_vision_internal.h"
#include "engine_vision_session.h"
#include "mini_vision.h"
#include "vision_features.h"
#include <math.h>
#include <stddef.h>
#include <string.h>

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
    if (!s || !r || !r->encoder || r->encoder->projector.output_width != IFN_INKLING_HIDDEN ||
        !r->image_count || r->image_count > IFN_VISION_REQUEST_IMAGES ||
        r->encoder->profile != IFN_VISION_FP32 || r->encoder->device != s->device.ordinal)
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

typedef struct {
    ifn_session *session;
    ifn_vision_patch_owner *encoder;
} ifn_vision_mini_source;

static ifn_status ifn_vision_mini_encode(void *context, const ifn_vision_request_image *image,
                                         float *features, size_t bytes) {
    ifn_vision_mini_source *source = context;
    ifn_status rc = ifn_vision_encoder_run(source->encoder, image->rows, image->cols, image->pixels,
                                           image->count, ifn_vision_session_cancel, source->session,
                                           NULL, NULL);
    if (!rc)
        rc = ifn_vision_encoder_read(source->encoder, features, bytes);
    if (!rc)
        rc = ifn_vision_bf16_features(features, bytes / sizeof(float));
    return rc;
}

ifn_status ifn_vision_session_begin(ifn_session *s, const ifn_vision_request *r) {
    if (!s || !r || !r->encoder || r->encoder->projector.output_width != IFN_INKLING_HIDDEN ||
        s->vision)
        return IFN_INVALID_ARGUMENT;
    ifn_vision_mini_source source = {s, r->encoder};
    ifn_status rc =
        ifn_vision_features_create(IFN_MINI_VISION_GEOMETRY, r->images, r->image_count,
                                   &s->allocator, ifn_vision_mini_encode, &source, &s->vision);
    if (rc && r->encoder->poisoned) {
        s->status = IFN_GPU_ERROR;
        s->poisoned = true;
    }
    return rc;
}

typedef struct {
    ifn_session *session;
    float *device;
} ifn_vision_mini_sink;

static ifn_status ifn_vision_mini_copy(void *context, size_t offset, const float *features,
                                       size_t bytes) {
    ifn_vision_mini_sink *sink = context;
    ifn_session *s = sink->session;
    const ifn_device_backend *b = &s->device.backend;
    int code = b->copy(b->context, sink->device + offset, features, bytes, 0, s->stream);
    ifn_ar_check(s, code, "copy image embedding override");
    return s->status;
}

void ifn_vision_session_apply(ifn_session *s, int32_t position, int32_t batch, float *device) {
    if (!s->vision || s->status != IFN_OK)
        return;
    if (!device || position < 0 || batch < 1 || batch > 2048) {
        s->status = IFN_FORMAT;
        return;
    }
    ifn_vision_mini_sink sink = {s, device};
    s->status = ifn_vision_features_apply(s->vision, IFN_MINI_VISION_GEOMETRY, (size_t)position,
                                          (size_t)batch, ifn_vision_mini_copy, &sink);
}

bool ifn_vision_session_complete(const ifn_session *s) {
    return ifn_vision_features_complete(s->vision);
}

/* Called under the decoder lease/device scope, also on failed generation and
 * close retry. Unknown completion keeps owned host bytes alive with the session. */
void ifn_vision_session_retire(ifn_session *s) {
    if (!s->vision)
        return;
    if (ifn_vision_features_pending(s->vision)) {
        const ifn_device_backend *b = &s->device.backend;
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
