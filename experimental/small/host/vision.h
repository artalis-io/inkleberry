/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_SMALL_VISION_H
#define IFN_SMALL_VISION_H
#include "inkling2_small_handoff.h"
#include "vision_features.h"
#include "vision_block_layout.h"
#include "small/plan.h"
#include <math.h>
#include <string.h>

_Static_assert(IFN_SMALL_WIDTH == IFN_VISION_SMALL_WIDTH, "Small projector width");
#define IFN_SMALL_VISION_GEOMETRY ((ifn_vision_geometry){IFN_SMALL_WIDTH})

/* One synchronous singleton prompt. The attachment owns the rounded rows.
 * The decoder copies into host frames, never borrowing the source for DMA. */
typedef struct {
    struct ifn_vision_attachment *attachment;
    size_t tokens;
} ifn_small_vision;

typedef struct {
    ifn_vision_encode_fn run;
    void *context;
} ifn_small_vision_source;

static ifn_status ifn_small_vision_encode(void *ctx, const ifn_vision_request_image *image,
                                          float *out, size_t bytes) {
    ifn_small_vision_source *source = ctx;
    ifn_status rc = source->run(source->context, image, out, bytes);
    return rc ? rc : ifn_vision_bf16_features(out, bytes / sizeof(float));
}

/* All inputs are borrowed through return. Caller supplies an empty owner and
 * releases its attachment with this allocator after the synchronous step. */
static ifn_status ifn_small_vision_begin(ifn_small_vision *owner, const int32_t *tokens, size_t n,
                                         const ifn_vision_request_image *image,
                                         const ifn_options *allocator, ifn_vision_encode_fn encode,
                                         void *context) {
    if (!owner || owner->attachment || !encode || !tokens || !n ||
        n > IFN_SMALL_PILOT_PROMPT_LIMIT || !image || !image->pixels || !image->rows ||
        !image->cols)
        return IFN_INVALID_ARGUMENT;
    size_t cells, elements;
    if (!ifn_size_mul(image->rows, image->cols, &cells) || cells > IFN_VISION_SMALL_MAX_CELLS ||
        !ifn_size_mul(cells, IFN_VISION_CELL * IFN_VISION_CELL * 3, &elements))
        return IFN_LIMIT;
    if (image->count != elements ||
        ifn_vision_validate_spans(tokens, n, &image->span, 1, &cells, 1))
        return IFN_INVALID_ARGUMENT;
    for (size_t i = 0; i < n; ++i)
        if (tokens[i] < 0 || tokens[i] >= IFN_SMALL_MODEL_VOCAB)
            return IFN_INVALID_ARGUMENT;
    for (size_t i = 0; i < elements; ++i)
        if (!isfinite(image->pixels[i]))
            return IFN_FORMAT;
    ifn_small_vision_source source = {encode, context};
    ifn_status rc =
        ifn_vision_features_create(IFN_SMALL_VISION_GEOMETRY, image, 1, allocator,
                                   ifn_small_vision_encode, &source, &owner->attachment);
    if (!rc)
        owner->tokens = n;
    return rc;
}

static ifn_status ifn_small_vision_copy(void *ctx, size_t offset, const float *data, size_t bytes) {
    ifn_small_frame *frames = ctx;
    const size_t stride = sizeof frames->hidden;
    if (offset % IFN_SMALL_WIDTH || bytes % stride)
        return IFN_FORMAT;
    for (size_t i = 0; i < bytes / stride; ++i)
        memcpy(frames[offset / IFN_SMALL_WIDTH + i].hidden, data + i * IFN_SMALL_WIDTH, stride);
    return IFN_OK;
}

static ifn_status ifn_small_vision_apply(void *ctx, ifn_small_frame *frames, size_t n) {
    ifn_small_vision *owner = ctx;
    if (!owner || !owner->attachment || !frames || owner->tokens != n)
        return IFN_INVALID_ARGUMENT;
    ifn_status rc = ifn_vision_features_apply(owner->attachment, IFN_SMALL_VISION_GEOMETRY, 0, n,
                                              ifn_small_vision_copy, frames);
    if (rc)
        return rc;
    return ifn_vision_features_complete(owner->attachment) ? IFN_OK : IFN_FORMAT;
}
#endif
