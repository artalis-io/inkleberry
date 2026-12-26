/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "engine_vision_encoder.h"
#include "engine_vision_internal.h"
#include <string.h>

ifn_status ifn_vision_encoder_prepare(ifn_vision_patch_owner *p, const ifn_safetensors *file,
                                      size_t query_rows) {
    return ifn_vision_blocks_prepare(p, file, query_rows, true);
}

static ifn_status ifn_vision_encoder_copy(ifn_vision_patch_owner *p, const void *device,
                                          size_t bytes) {
    if (bytes > p->block_capacity[IFN_VB_UP])
        return IFN_LIMIT;
    ifn_device_scope scope = {-1, NULL};
    ifn_status status = ifn_vision_patch_enter(p, &scope);
    if (status == IFN_OK) {
        int code = p->backend.memory.copy(p->backend.memory.context, p->host_block_stage, device,
                                          bytes, 1, p->stream);
        if (code)
            status = ifn_vision_patch_error(code);
        ifn_status sync = ifn_vision_patch_sync(p);
        if (status == IFN_OK)
            status = sync;
    }
    return ifn_vision_patch_leave(p, scope, status);
}

static ifn_status ifn_vision_encoder_emit(ifn_vision_patch_owner *p, ifn_vision_encoder_trace trace,
                                          void *context, unsigned boundary, const void *device,
                                          size_t bytes) {
    if (!trace)
        return IFN_OK;
    ifn_status status = ifn_vision_encoder_copy(p, device, bytes);
    return status == IFN_OK ? trace(context, boundary, p->host_block_stage, bytes) : status;
}

ifn_status ifn_vision_encoder_run(ifn_vision_patch_owner *p, size_t rows, size_t cols,
                                  const float *pixels, size_t count, bool (*cancel)(void *),
                                  void *context, ifn_vision_encoder_trace trace,
                                  void *trace_context) {
    if (!p)
        return IFN_INVALID_ARGUMENT;
    p->encoder_result = false;
    p->block_result = false;
    p->result = false;
    if (!p->block_ready || p->block_count != IFN_VISION_LAYERS || !p->projector.output ||
        p->poisoned)
        return IFN_GPU_ERROR;
    ifn_status status = ifn_vision_patch_run(p, rows, cols, pixels, count, cancel, context);
    if (status != IFN_OK)
        return status;
    return ifn_vision_encoder_forward(p, rows, cols, 0, p->io.normalized, cancel, context, trace,
                                      trace_context);
}

/* Same production loop, also used by diagnostic checkpoint replay. Device input
 * is borrowed until synchronous completion; callers retain exclusive ownership. */
ifn_status ifn_vision_encoder_forward(ifn_vision_patch_owner *p, size_t rows, size_t cols,
                                      size_t first_layer, const void *input, bool (*cancel)(void *),
                                      void *context, ifn_vision_encoder_trace trace,
                                      void *trace_context) {
    if (!p)
        return IFN_INVALID_ARGUMENT;
    p->encoder_result = false;
    p->block_result = false;
    size_t tokens;
    if (!input || !rows || !cols || first_layer > IFN_VISION_LAYERS ||
        !ifn_size_mul(rows, cols, &tokens) || tokens > p->max_tokens)
        return IFN_INVALID_ARGUMENT;
    if (p->poisoned || p->block_count != IFN_VISION_LAYERS || !p->projector.output)
        return IFN_GPU_ERROR;
    size_t feature_bytes;
    if (!ifn_vision_feature_bytes(ifn_vision_owner_geometry(p), tokens, p->element_bytes,
                                  &feature_bytes) ||
        feature_bytes > p->encoder_feature_capacity)
        return IFN_LIMIT;
    size_t positions = tokens * 4 + 1, bytes = positions * 1024 * p->element_bytes;
    ifn_status status =
        ifn_vision_encoder_emit(p, trace, trace_context, (unsigned)first_layer, input, bytes);
    for (size_t layer = first_layer; layer < IFN_VISION_LAYERS && status == IFN_OK; ++layer) {
        status = ifn_vision_block_forward(p, layer, rows, cols, input, bytes, cancel, context);
        p->block_result = false; /* Intermediate blocks are not published results. */
        if (status == IFN_OK)
            status = ifn_vision_encoder_emit(p, trace, trace_context, (unsigned)layer + 1,
                                             p->block.buffers[IFN_VB_OUTPUT], bytes);
        input = p->block.buffers[IFN_VB_OUTPUT];
    }
    if (status != IFN_OK)
        return status;
    /* Single image, class token at row zero; patches already cell-major in groups of four.
     * This is a reshape/view, not another shuffle or a host round trip. */
    p->projector.input = (const unsigned char *)input + 1024 * p->element_bytes;
    p->projector.tokens = (int32_t)tokens;
    status = ifn_vision_encoder_emit(p, trace, trace_context, 24, p->projector.input,
                                     tokens * 4096 * p->element_bytes);
    for (int stage = 0; stage < 3 && status == IFN_OK; ++stage) {
        if (cancel && cancel(context)) {
            status = IFN_CANCELLED;
            break;
        }
        ifn_device_scope scope = {-1, NULL};
        status = ifn_vision_patch_enter(p, &scope);
        if (status == IFN_OK) {
            int code = p->backend.projector_stage(stage, &p->projector, p->blas, p->stream);
            if (code)
                status = ifn_vision_patch_error(code);
            ifn_status sync = ifn_vision_patch_sync(p);
            if (status == IFN_OK)
                status = sync;
        }
        status = ifn_vision_patch_leave(p, scope, status);
        if (status == IFN_OK) {
            const void *buffers[] = {p->projector.hidden, p->projector.activated,
                                     p->projector.output};
            size_t length = stage == 2 ? feature_bytes : tokens * IFN_VISION_MLP * p->element_bytes;
            status = ifn_vision_encoder_emit(p, trace, trace_context, 25u + (unsigned)stage,
                                             buffers[stage], length);
        }
    }
    if (status == IFN_OK && cancel && cancel(context))
        status = IFN_CANCELLED;
    if (status == IFN_OK) {
        p->encoder_feature_bytes = feature_bytes;
        p->encoder_result = true;
    }
    return status;
}

ifn_status ifn_vision_encoder_read(ifn_vision_patch_owner *p, void *out, size_t bytes) {
    if (!p || !out || !p->encoder_result || p->poisoned || bytes != p->encoder_feature_bytes)
        return IFN_INVALID_ARGUMENT;
    ifn_status status = ifn_vision_encoder_copy(p, p->projector.output, bytes);
    if (status == IFN_OK)
        memcpy(out, p->host_block_stage, bytes);
    return status;
}
