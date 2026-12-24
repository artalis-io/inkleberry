/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "mini_vision.h"
#include "engine_vision_internal.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

ifn_status ifn_vision_blocks_prepare(ifn_vision_patch_owner *p, const ifn_safetensors *file,
                                     size_t query_rows, bool full) {
    if (!p || !file || !query_rows)
        return IFN_INVALID_ARGUMENT;
    if (!p->ready || p->poisoned || p->block_started)
        return IFN_BUSY;
    if (!p->backend.block_stage || (full && !p->backend.projector_stage))
        return IFN_UNSUPPORTED;
    ifn_vision_weights validated;
    ifn_status status = ifn_vision_bind_weights(IFN_MINI_VISION_GEOMETRY, file, &validated);
    if (status != IFN_OK)
        return status;
    static const char *const roles[] = {"ln_1.weight",
                                        "ln_1.bias",
                                        "ln_2.weight",
                                        "ln_2.bias",
                                        "ls_1.gamma",
                                        "ls_2.gamma",
                                        "self_attn.q_proj.weight",
                                        "self_attn.q_proj.bias",
                                        "self_attn.k_proj.weight",
                                        "self_attn.k_proj.bias",
                                        "self_attn.v_proj.weight",
                                        "self_attn.v_proj.bias",
                                        "self_attn.out_proj.weight",
                                        "self_attn.out_proj.bias",
                                        "mlp.c_fc.weight",
                                        "mlp.c_fc.bias",
                                        "mlp.c_proj.weight",
                                        "mlp.c_proj.bias"};
    _Static_assert(sizeof roles / sizeof roles[0] == IFN_VB_WEIGHTS, "block role count");
    const size_t layer_count = full ? IFN_VISION_LAYERS : 1;
    const size_t total = layer_count * IFN_VB_WEIGHTS + (full ? 2 : 0);
    const void *sources[IFN_VISION_LAYERS * IFN_VB_WEIGHTS + 2];
    size_t sizes[IFN_VISION_LAYERS * IFN_VB_WEIGHTS + 2];
    size_t offsets[IFN_VISION_LAYERS * IFN_VB_WEIGHTS + 2], weight_bytes = 0;
    size_t source_sizes[IFN_VISION_LAYERS * IFN_VB_WEIGHTS + 2];
    for (size_t i = 0; i < total; ++i) {
        char name[128];
        int n;
        if (i < layer_count * IFN_VB_WEIGHTS)
            n = snprintf(name, sizeof name, "model.visual.backbone.layers.%zu.%s",
                         i / IFN_VB_WEIGHTS, roles[i % IFN_VB_WEIGHTS]);
        else
            n = snprintf(name, sizeof name, "model.visual.%s.weight",
                         i == layer_count * IFN_VB_WEIGHTS ? "proj_in" : "proj_out");
        if (n < 0 || (size_t)n >= sizeof name)
            return IFN_LIMIT;
        status = ifn_safetensors_named_data(file, name, &sources[i], &sizes[i]);
        if (status != IFN_OK)
            return status;
        source_sizes[i] = sizes[i];
        if (!ifn_size_mul(sizes[i] / 2, p->element_bytes, &sizes[i]))
            return IFN_LIMIT;
        size_t aligned;
        offsets[i] = weight_bytes;
        if (!ifn_size_align(sizes[i], 256, &aligned) ||
            !ifn_size_add(weight_bytes, aligned, &weight_bytes))
            return IFN_LIMIT;
    }
    size_t frequency_offset = weight_bytes;
    if (!ifn_size_add(weight_bytes, 256, &weight_bytes))
        return IFN_LIMIT;
    size_t positions = p->max_tokens * 4 + 1;
    if (positions > (size_t)INT_MAX / 4096)
        return IFN_LIMIT;
    size_t tile = query_rows < positions ? query_rows : positions;
    size_t arena_bytes = 0, buffer_offsets[IFN_VB_BUFFERS];
    for (size_t i = 0; i < IFN_VB_BUFFERS; ++i) {
        size_t count,
            width = (i == IFN_VB_UP || i == IFN_VB_ACTIVATED || i == IFN_VB_WORK_F32) ? 4096 : 1024;
        size_t element = i == IFN_VB_WORK_F32 ? sizeof(float) : p->element_bytes;
        if (i == IFN_VB_SCORES || i == IFN_VB_PROBABILITIES) {
            if (!ifn_size_mul(tile, positions, &count))
                return IFN_LIMIT;
        } else if (!ifn_size_mul(positions, width, &count))
            return IFN_LIMIT;
        size_t aligned;
        if (!ifn_size_mul(count, element, &p->block_capacity[i]) ||
            !ifn_size_align(p->block_capacity[i], 256, &aligned))
            return IFN_LIMIT;
        buffer_offsets[i] = arena_bytes;
        if (!ifn_size_add(arena_bytes, aligned, &arena_bytes))
            return IFN_LIMIT;
    }
    size_t feature_offset = arena_bytes;
    if (full) {
        size_t aligned;
        if (!ifn_vision_feature_bytes(IFN_MINI_VISION_GEOMETRY, p->max_tokens, p->element_bytes,
                                      &p->encoder_feature_capacity) ||
            !ifn_size_align(p->encoder_feature_capacity, 256, &aligned) ||
            !ifn_size_add(arena_bytes, aligned, &arena_bytes))
            return IFN_LIMIT;
    }
    p->host_block_weights = p->allocator.allocate(p->allocator.context, weight_bytes);
    if (!p->host_block_weights)
        return IFN_OUT_OF_MEMORY;
    p->host_block_stage = p->allocator.allocate(p->allocator.context, p->block_capacity[IFN_VB_UP]);
    if (!p->host_block_stage) {
        p->allocator.release(p->allocator.context, p->host_block_weights);
        p->host_block_weights = NULL;
        return IFN_OUT_OF_MEMORY;
    }
    memset(p->host_block_weights, 0, weight_bytes);
    for (size_t i = 0; i < total; ++i) {
        status = ifn_vision_weights_copy(p, (unsigned char *)p->host_block_weights + offsets[i],
                                         sources[i], source_sizes[i]);
        if (status != IFN_OK) {
            p->allocator.release(p->allocator.context, p->host_block_stage);
            p->allocator.release(p->allocator.context, p->host_block_weights);
            p->host_block_stage = p->host_block_weights = NULL;
            return status;
        }
    }
    for (unsigned i = 0; i < 16; ++i)
        p->block_frequencies[i] = 1.0f / powf(10000.0f, (float)i / 16.0f);
    memcpy((unsigned char *)p->host_block_weights + frequency_offset, p->block_frequencies,
           sizeof p->block_frequencies);
    p->block_started = true;
    ifn_device_scope scope = {-1, NULL};
    status = ifn_vision_patch_enter(p, &scope);
    int code = 0;
    if (status == IFN_OK)
        code =
            p->backend.memory.allocate(p->backend.memory.context, &p->block_weights, weight_bytes);
    if (status == IFN_OK && !code)
        code = p->backend.memory.allocate(p->backend.memory.context, &p->block_arena, arena_bytes);
    if (status == IFN_OK && !code)
        code = p->backend.memory.copy(p->backend.memory.context, p->block_weights,
                                      p->host_block_weights, weight_bytes, 0, p->stream);
    if (code)
        status = ifn_vision_patch_error(code);
    if (scope.device >= 0) {
        ifn_status sync = ifn_vision_patch_sync(p);
        if (status == IFN_OK)
            status = sync;
    }
    if (status == IFN_OK) {
        for (size_t layer = 0; layer < layer_count; ++layer)
            for (size_t i = 0; i < IFN_VB_WEIGHTS; ++i)
                p->block_layers[layer][i] =
                    (unsigned char *)p->block_weights + offsets[layer * IFN_VB_WEIGHTS + i];
        for (size_t i = 0; i < IFN_VB_WEIGHTS; ++i)
            p->block.weights[i] = p->block_layers[0][i];
        p->block_count = layer_count;
        for (size_t i = 0; i < IFN_VB_BUFFERS; ++i)
            p->block.buffers[i] = (unsigned char *)p->block_arena + buffer_offsets[i];
        p->block.inverse_frequencies =
            (float *)((unsigned char *)p->block_weights + frequency_offset);
        p->block.tile_rows = (int32_t)tile;
        if (full) {
            p->projector.in_weight =
                (unsigned char *)p->block_weights + offsets[layer_count * IFN_VB_WEIGHTS];
            p->projector.out_weight =
                (unsigned char *)p->block_weights + offsets[layer_count * IFN_VB_WEIGHTS + 1];
            p->projector.hidden = p->block.buffers[IFN_VB_UP];
            p->projector.activated = p->block.buffers[IFN_VB_ACTIVATED];
            p->projector.output = (unsigned char *)p->block_arena + feature_offset;
        }
        p->block_ready = true;
    }
    return ifn_vision_patch_leave(p, scope, status);
}

static ifn_status ifn_vision_block_step(ifn_vision_patch_owner *p, int stage, int head, int first,
                                        int count, bool (*cancel)(void *), void *context) {
    if (cancel && cancel(context))
        return IFN_CANCELLED;
    int code = p->backend.block_stage(stage, &p->block, p->blas, p->stream, head, first, count);
    ifn_status status = code ? ifn_vision_patch_error(code) : IFN_OK;
    ifn_status sync = ifn_vision_patch_sync(p);
    return status == IFN_OK ? sync : status;
}

static ifn_status ifn_vision_block_norm(ifn_vision_patch_owner *p, bool second,
                                        bool (*cancel)(void *), void *context) {
    if (cancel && cancel(context))
        return IFN_CANCELLED;
    ifn_cuda_c_vision_patch io = p->io;
    io.rows = p->block.rows;
    io.cols = p->block.cols;
    io.norm_weight = p->block.weights[second ? IFN_VB_LN2_W : IFN_VB_LN1_W];
    io.norm_bias = p->block.weights[second ? IFN_VB_LN2_B : IFN_VB_LN1_B];
    io.embeddings = p->block.buffers[second ? IFN_VB_RESIDUAL : IFN_VB_INPUT];
    io.normalized = p->block.buffers[second ? IFN_VB_NORM2 : IFN_VB_NORM1];
    int code = p->backend.stage(3, &io, p->blas, p->stream);
    ifn_status status = code ? ifn_vision_patch_error(code) : IFN_OK;
    ifn_status sync = ifn_vision_patch_sync(p);
    return status == IFN_OK ? sync : status;
}

static ifn_status ifn_vision_block_execute(ifn_vision_patch_owner *p, size_t rows, size_t cols,
                                           const void *input, size_t bytes, bool device_input,
                                           bool (*cancel)(void *), void *context) {
    size_t tokens, positions, needed;
    if (!p || !input || !rows || !cols || !ifn_size_mul(rows, cols, &tokens) ||
        tokens > p->max_tokens || !ifn_size_mul(tokens, 4, &positions) ||
        !ifn_size_add(positions, 1, &positions) ||
        !ifn_size_mul(positions, 1024 * p->element_bytes, &needed) || bytes != needed)
        return IFN_INVALID_ARGUMENT;
    if (!p->block_ready || p->poisoned)
        return IFN_GPU_ERROR;
    p->block_result = false;
    p->encoder_result = false;
    if (cancel && cancel(context))
        return IFN_CANCELLED;
    if (!device_input) {
        memcpy(p->host_block_stage, input, bytes);
        if (p->profile == IFN_VISION_FP32) {
            const float *values = p->host_block_stage;
            for (size_t i = 0; i < bytes / sizeof(float); ++i)
                if (!isfinite(values[i]))
                    return IFN_INVALID_ARGUMENT;
        } else {
            const uint16_t *values = p->host_block_stage;
            for (size_t i = 0; i < bytes / 2; ++i)
                if ((values[i] & 0x7f80u) == 0x7f80u)
                    return IFN_INVALID_ARGUMENT;
        }
        input = p->host_block_stage;
    }
    p->block.rows = (int32_t)rows;
    p->block.cols = (int32_t)cols;
    ifn_device_scope scope = {-1, NULL};
    ifn_status status = ifn_vision_patch_enter(p, &scope);
    if (status == IFN_OK) {
        int code = p->backend.memory.copy(p->backend.memory.context, p->block.buffers[IFN_VB_INPUT],
                                          input, bytes, device_input ? 2 : 0, p->stream);
        if (code)
            status = ifn_vision_patch_error(code);
    }
    if (status == IFN_OK)
        status = ifn_vision_block_norm(p, false, cancel, context);
    for (int stage = IFN_VB_PROJECT_Q; stage <= IFN_VB_ADD_MLP && status == IFN_OK; ++stage) {
        if (stage == IFN_VB_PROJECT_UP)
            status = ifn_vision_block_norm(p, true, cancel, context);
        if (status != IFN_OK)
            break;
        if (stage == IFN_VB_ATTEND) {
            for (int head = 0; head < 16 && status == IFN_OK; ++head)
                for (size_t first = 0; first < positions && status == IFN_OK;
                     first += (size_t)p->block.tile_rows) {
                    size_t count = positions - first;
                    if (count > (size_t)p->block.tile_rows)
                        count = (size_t)p->block.tile_rows;
                    status = ifn_vision_block_step(p, stage, head, (int)first, (int)count, cancel,
                                                   context);
                }
        } else
            status = ifn_vision_block_step(p, stage, 0, 0, 0, cancel, context);
    }
    if (scope.device >= 0) {
        ifn_status sync = ifn_vision_patch_sync(p);
        if (status == IFN_OK || status == IFN_CANCELLED)
            status = sync == IFN_OK ? status : sync;
    }
    if (status == IFN_OK && cancel && cancel(context))
        status = IFN_CANCELLED;
    status = ifn_vision_patch_leave(p, scope, status);
    if (status == IFN_OK) {
        for (size_t i = 0; i <= IFN_VB_OUTPUT; ++i)
            p->block_lengths[i] = positions *
                                  ((i == IFN_VB_UP || i == IFN_VB_ACTIVATED) ? 4096 : 1024) *
                                  p->element_bytes;
        p->block_result = true;
    }
    return status;
}

ifn_status ifn_vision_block_run(ifn_vision_patch_owner *p, bool (*cancel)(void *), void *context) {
    if (!p || !p->result)
        return IFN_INVALID_ARGUMENT;
    size_t positions = (size_t)p->io.rows * p->io.cols * 4 + 1;
    return ifn_vision_block_forward(p, 0, (size_t)p->io.rows, (size_t)p->io.cols, p->io.normalized,
                                    positions * 1024 * p->element_bytes, cancel, context);
}

ifn_status ifn_vision_block_probe(ifn_vision_patch_owner *p, size_t rows, size_t cols,
                                  const void *input, size_t bytes, bool (*cancel)(void *),
                                  void *context) {
    if (p && p->block_ready)
        for (size_t i = 0; i < IFN_VB_WEIGHTS; ++i)
            p->block.weights[i] = p->block_layers[0][i];
    return ifn_vision_block_execute(p, rows, cols, input, bytes, false, cancel, context);
}

ifn_status ifn_vision_block_read(ifn_vision_patch_owner *p, unsigned buffer, void *out,
                                 size_t bytes) {
    if (!p || !out || buffer > IFN_VB_OUTPUT || !p->block_result || p->poisoned ||
        bytes != p->block_lengths[buffer])
        return IFN_INVALID_ARGUMENT;
    ifn_device_scope scope = {-1, NULL};
    ifn_status status = ifn_vision_patch_enter(p, &scope);
    if (status == IFN_OK) {
        int code = p->backend.memory.copy(p->backend.memory.context, p->host_block_stage,
                                          p->block.buffers[buffer], bytes, 1, p->stream);
        if (code)
            status = ifn_vision_patch_error(code);
        ifn_status sync = ifn_vision_patch_sync(p);
        if (status == IFN_OK)
            status = sync;
    }
    status = ifn_vision_patch_leave(p, scope, status);
    if (status == IFN_OK)
        memcpy(out, p->host_block_stage, bytes);
    return status;
}

ifn_status ifn_vision_block_frequencies(ifn_vision_patch_owner *p, float out[16]) {
    if (!p || !out || !p->block_ready || p->poisoned)
        return IFN_INVALID_ARGUMENT;
    memcpy(out, p->block_frequencies, sizeof p->block_frequencies);
    return IFN_OK;
}

ifn_status ifn_vision_block_prepare(ifn_vision_patch_owner *p, const ifn_safetensors *file,
                                    size_t rows) {
    return ifn_vision_blocks_prepare(p, file, rows, false);
}

ifn_status ifn_vision_block_forward(ifn_vision_patch_owner *p, size_t layer, size_t rows,
                                    size_t cols, const void *input, size_t bytes,
                                    bool (*cancel)(void *), void *context) {
    if (!p || layer >= p->block_count)
        return IFN_INVALID_ARGUMENT;
    for (size_t i = 0; i < IFN_VB_WEIGHTS; ++i)
        p->block.weights[i] = p->block_layers[layer][i];
    return ifn_vision_block_execute(p, rows, cols, input, bytes, true, cancel, context);
}
