/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_SMALL_VISION_PREFILL_H
#define IFN_SMALL_VISION_PREFILL_H
#ifndef IFN_SMALL_VISION
#error "Small singleton vision build only"
#endif
#include "executor.h"
#include "vision.h"
#include "engine_vision_internal.h"

typedef struct {
    ifn_vision_patch_owner *encoder;
    bool (*cancel)(void *);
    void *context;
} ifn_small_image_source;

static ifn_status ifn_small_image_encode(void *ctx, const ifn_vision_request_image *image,
                                         float *output, size_t bytes) {
    ifn_small_image_source *source = ctx;
    ifn_status rc =
        ifn_vision_encoder_run(source->encoder, image->rows, image->cols, image->pixels,
                               image->count, source->cancel, source->context, NULL, NULL);
    return rc ? rc : ifn_vision_encoder_read(source->encoder, output, bytes);
}

/* Caller holds the singleton lease across encode, prefill, decode and retirement.
 * The synchronous frame copies finish before the first layer starts. */
static ifn_status ifn_small_image_prefill(ifn_executor *worker, const int32_t *tokens, size_t count,
                                          const ifn_vision_request_image *image,
                                          ifn_small_image_source *source,
                                          const ifn_options *staging) {
    if (!worker || !worker->ready || !source || !source->encoder)
        return IFN_INVALID_ARGUMENT;
    ifn_vision_patch_owner *encoder = source->encoder;
    ifn_small_text_lane *lane = worker->sequence.lane;
    if (worker->poisoned || encoder->poisoned)
        return IFN_GPU_ERROR;
    if (lane->position || lane->failed || lane->image_rows)
        return IFN_BUSY;
    if (encoder->device != 0 || encoder->profile != IFN_VISION_FP32 ||
        encoder->projector.output_width != IFN_SMALL_WIDTH || !encoder->ready ||
        !encoder->block_ready || encoder->block_count != IFN_VISION_LAYERS)
        return IFN_INVALID_ARGUMENT;
    ifn_small_vision owner = {0};
    ifn_status rc = ifn_small_vision_begin(&owner, tokens, count, image, staging,
                                           ifn_small_image_encode, source);
    if (encoder->poisoned)
        worker->poisoned = true;
    if (rc)
        return rc;
    if (source->cancel && source->cancel(source->context))
        rc = IFN_CANCELLED;
    else {
        lane->image_context = &owner;
        lane->image_rows = ifn_small_vision_apply;
        rc = ifn_step(worker, tokens, count);
        lane->image_rows = NULL;
        lane->image_context = NULL;
        if (!rc && !ifn_vision_features_complete(owner.attachment)) {
            worker->poisoned = true;
            rc = IFN_FORMAT;
        }
    }
    staging->release(staging->context, owner.attachment);
    return rc;
}
#endif
