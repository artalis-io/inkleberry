/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "mini_vision.h"
#include "engine_vision_internal.h"
#include <limits.h>
#include <math.h>
#include <string.h>

ifn_status ifn_vision_weights_copy(ifn_vision_patch_owner *p, void *out, const void *input,
                                   size_t bytes) {
    if (p->profile == IFN_VISION_BF16) {
        memcpy(out, input, bytes);
        return IFN_OK;
    }
    const unsigned char *src = input;
    float *dst = out;
    for (size_t i = 0; i < bytes / 2; ++i) {
        uint32_t bits = ((uint32_t)src[2 * i] | ((uint32_t)src[2 * i + 1] << 8)) << 16;
        if ((bits & 0x7f800000u) == 0x7f800000u)
            return IFN_FORMAT;
        memcpy(dst + i, &bits, sizeof bits);
    }
    return IFN_OK;
}

ifn_status ifn_vision_patch_error(int code) {
    return ifn_native_error(code == 2 || code == 10003 ? IFN_OUT_OF_MEMORY : IFN_GPU_ERROR, code,
                            "vision patch backend operation failed");
}

ifn_status ifn_vision_patch_leave(ifn_vision_patch_owner *p, ifn_device_scope scope,
                                  ifn_status status) {
    int code = scope.device >= 0 ? p->backend.memory.leave(p->backend.memory.context, &scope) : 0;
    if (code) {
        p->poisoned = true;
        if (status == IFN_OK || status == IFN_CANCELLED)
            status = ifn_vision_patch_error(code);
    }
    if (status != IFN_OK && status != IFN_CANCELLED)
        p->poisoned = true;
    return status;
}

ifn_status ifn_vision_patch_enter(ifn_vision_patch_owner *p, ifn_device_scope *scope) {
    int code = p->backend.memory.enter(p->backend.memory.context, p->device, scope);
    return code ? ifn_vision_patch_error(code) : IFN_OK;
}

ifn_status ifn_vision_patch_sync(ifn_vision_patch_owner *p) {
    int code = p->backend.memory.sync(p->backend.memory.context, p->stream);
    return code ? ifn_vision_patch_error(code) : IFN_OK;
}

ifn_status ifn_vision_patch_create(size_t tokens, int device, const ifn_options *options,
                                   const ifn_vision_patch_backend *b,
                                   ifn_vision_patch_owner **out) {
    return ifn_vision_patch_create_profile(tokens, device, options, b, IFN_VISION_BF16, out);
}

ifn_status ifn_vision_patch_create_profile(size_t tokens, int device, const ifn_options *options,
                                           const ifn_vision_patch_backend *b,
                                           ifn_vision_profile profile,
                                           ifn_vision_patch_owner **out) {
    return ifn_vision_patch_create_geometry(IFN_MINI_VISION_GEOMETRY, tokens, device, options, b,
                                            profile, out);
}

_Static_assert(IFN_INKLING_HIDDEN == IFN_VISION_MINI_WIDTH, "Mini projector width");

ifn_status ifn_vision_patch_create_geometry(ifn_vision_geometry geometry, size_t tokens, int device,
                                            const ifn_options *options,
                                            const ifn_vision_patch_backend *b,
                                            ifn_vision_profile profile,
                                            ifn_vision_patch_owner **out) {
    if (out)
        *out = NULL;
    if ((geometry.width != IFN_VISION_MINI_WIDTH &&
         (geometry.width != IFN_VISION_SMALL_WIDTH || profile != IFN_VISION_FP32 ||
          tokens > IFN_VISION_SMALL_MAX_CELLS)) ||
        !out || !tokens || tokens > (size_t)INT_MAX / (4 * 1200) || device < 0 || !b ||
        !b->memory.enter || !b->memory.leave || !b->memory.allocate || !b->memory.release ||
        !b->memory.stream_create || !b->memory.stream_destroy || !b->memory.sync ||
        !b->memory.copy || !b->blas_create || !b->blas_destroy || !b->stage ||
        (profile != IFN_VISION_BF16 && profile != IFN_VISION_FP32) || b->profile != profile)
        return IFN_INVALID_ARGUMENT;
    ifn_options a;
    ifn_status status = ifn_options_resolve(options, &a);
    if (status != IFN_OK)
        return status;
    ifn_vision_patch_owner p = {0};
    p.projector.output_width = (int32_t)geometry.width;
    p.allocator = a;
    p.backend = *b;
    p.max_tokens = tokens;
    p.device = device;
    p.profile = profile;
    p.element_bytes = profile == IFN_VISION_FP32 ? sizeof(float) : 2;
    size_t positions, sizes[5];
    if (!ifn_size_mul(tokens, 4, &positions) || !ifn_size_add(positions, 1, &positions) ||
        !ifn_size_mul(tokens, 4800 * sizeof(float), &sizes[0]) ||
        !ifn_size_mul(tokens, 4800 * p.element_bytes, &sizes[1]) ||
        !ifn_size_mul(tokens, 4 * 1024 * p.element_bytes, &sizes[2]) ||
        !ifn_size_mul(positions, 1024 * p.element_bytes, &sizes[3]))
        return IFN_LIMIT;
    sizes[4] = sizes[3];
    for (size_t i = 0; i < 5; ++i) {
        size_t aligned;
        p.offsets[i] = p.arena_bytes;
        if (!ifn_size_align(sizes[i], 256, &aligned) ||
            !ifn_size_add(p.arena_bytes, aligned, &p.arena_bytes))
            return IFN_LIMIT;
    }
    ifn_vision_patch_owner *owned = a.allocate(a.context, sizeof *owned);
    if (!owned)
        return IFN_OUT_OF_MEMORY;
    *owned = p;
    size_t staging = sizes[0] > sizes[3] ? sizes[0] : sizes[3];
    owned->host_pixels = a.allocate(a.context, staging);
    if (!owned->host_pixels) {
        a.release(a.context, owned);
        return IFN_OUT_OF_MEMORY;
    }
    *out = owned;
    return IFN_OK;
}

ifn_status ifn_vision_patch_prepare(ifn_vision_patch_owner *p, const ifn_safetensors *file) {
    if (!p || !file)
        return IFN_INVALID_ARGUMENT;
    if (p->started)
        return IFN_BUSY;
    ifn_vision_weights binding;
    ifn_status status = ifn_vision_bind_weights(ifn_vision_owner_geometry(p), file, &binding);
    if (status != IFN_OK)
        return status;
    /* Select named first-stage roles, independent of schema enumeration order. */
    static const char *const roles[] = {"model.visual.backbone.embeddings.class_embedding",
                                        "model.visual.backbone.embeddings.cls_position_embedding",
                                        "model.visual.backbone.embeddings.patch_embedding.weight",
                                        "model.visual.backbone.embeddings.position_embedding",
                                        "model.visual.backbone.ln_pre.weight",
                                        "model.visual.backbone.ln_pre.bias"};
    const void *sources[6];
    size_t sizes[6], source_sizes[6], offsets[6], total = 0;
    for (size_t i = 0; i < 6; ++i) {
        status = ifn_safetensors_named_data(file, roles[i], &sources[i], &sizes[i]);
        if (status != IFN_OK)
            return status;
        source_sizes[i] = sizes[i];
        if (!ifn_size_mul(sizes[i] / 2, p->element_bytes, &sizes[i]))
            return IFN_LIMIT;
        size_t aligned;
        offsets[i] = total;
        if (!ifn_size_align(sizes[i], 256, &aligned) || !ifn_size_add(total, aligned, &total))
            return IFN_LIMIT;
    }
    p->host_weights = p->allocator.allocate(p->allocator.context, total);
    if (!p->host_weights)
        return IFN_OUT_OF_MEMORY;
    for (size_t i = 0; i < 6; ++i) {
        status = ifn_vision_weights_copy(p, (unsigned char *)p->host_weights + offsets[i],
                                         sources[i], source_sizes[i]);
        if (status != IFN_OK) {
            p->allocator.release(p->allocator.context, p->host_weights);
            p->host_weights = NULL;
            return status;
        }
    }
    p->started = true;
    ifn_device_scope scope = {-1, NULL};
    status = ifn_vision_patch_enter(p, &scope);
    int code = 0;
    if (status == IFN_OK)
        code = p->backend.memory.stream_create(p->backend.memory.context, &p->stream);
    if (!code && status == IFN_OK)
        code = p->backend.blas_create(&p->blas, p->stream);
    if (!code && status == IFN_OK)
        code = p->backend.memory.allocate(p->backend.memory.context, &p->weights, total);
    if (!code && status == IFN_OK)
        code = p->backend.memory.allocate(p->backend.memory.context, &p->arena, p->arena_bytes);
    for (size_t i = 0; i < 6 && !code && status == IFN_OK; ++i)
        code = p->backend.memory.copy(
            p->backend.memory.context, (unsigned char *)p->weights + offsets[i],
            (unsigned char *)p->host_weights + offsets[i], sizes[i], 0, p->stream);
    if (code)
        status = ifn_vision_patch_error(code);
    /* Copies may be asynchronous even when the backend returned an error. */
    if (p->stream) {
        ifn_status sync = ifn_vision_patch_sync(p);
        if (status == IFN_OK)
            status = sync;
    }
    if (status == IFN_OK) {
        const void *w[6];
        for (size_t i = 0; i < 6; ++i)
            w[i] = (unsigned char *)p->weights + offsets[i];
        p->io.class_weight = w[0];
        p->io.class_position_weight = w[1];
        p->io.patch_weight = w[2];
        p->io.position_weight = w[3];
        p->io.norm_weight = w[4];
        p->io.norm_bias = w[5];
        p->io.pixels = (float *)((unsigned char *)p->arena + p->offsets[0]);
        p->io.packed = (unsigned char *)p->arena + p->offsets[1];
        p->io.projected = (unsigned char *)p->arena + p->offsets[2];
        p->io.embeddings = (unsigned char *)p->arena + p->offsets[3];
        p->io.normalized = (unsigned char *)p->arena + p->offsets[4];
        p->ready = true;
    }
    return ifn_vision_patch_leave(p, scope, status);
}

ifn_status ifn_vision_patch_run(ifn_vision_patch_owner *p, size_t rows, size_t cols,
                                const float *pixels, size_t count, bool (*cancel)(void *),
                                void *context) {
    size_t tokens, floats, bytes;
    if (!p || !pixels || !rows || !cols || !ifn_size_mul(rows, cols, &tokens) ||
        tokens > p->max_tokens || !ifn_size_mul(tokens, 4800, &floats) || count != floats ||
        !ifn_size_mul(floats, sizeof(float), &bytes))
        return IFN_INVALID_ARGUMENT;
    if (!p->ready || p->poisoned)
        return IFN_GPU_ERROR;
    p->result = false;
    p->encoder_result = false;
    for (size_t i = 0; i < count; ++i)
        if (!isfinite(pixels[i]))
            return IFN_INVALID_ARGUMENT;
    if (cancel && cancel(context))
        return IFN_CANCELLED;
    memcpy(p->host_pixels, pixels, bytes);
    p->io.rows = (int32_t)rows;
    p->io.cols = (int32_t)cols;
    ifn_device_scope scope = {-1, NULL};
    ifn_status status = ifn_vision_patch_enter(p, &scope);
    if (status == IFN_OK) {
        int code = p->backend.memory.copy(p->backend.memory.context, (void *)p->io.pixels,
                                          p->host_pixels, bytes, 0, p->stream);
        if (code)
            status = ifn_vision_patch_error(code);
    }
    for (int32_t stage = 0; stage < 4 && status == IFN_OK; ++stage) {
        if (cancel && cancel(context)) {
            status = IFN_CANCELLED;
            break;
        }
        int code = p->backend.stage(stage, &p->io, p->blas, p->stream);
        if (code)
            status = ifn_vision_patch_error(code);
        ifn_status sync = ifn_vision_patch_sync(p);
        if (status == IFN_OK)
            status = sync;
    }
    /* Drain failed copies and cancellation before exposing caller-owned input. */
    if (scope.device >= 0) {
        ifn_status sync = ifn_vision_patch_sync(p);
        if (status == IFN_OK || status == IFN_CANCELLED)
            status = sync == IFN_OK ? status : sync;
    }
    if (status == IFN_OK && cancel && cancel(context))
        status = IFN_CANCELLED;
    status = ifn_vision_patch_leave(p, scope, status);
    if (status == IFN_OK) {
        p->lengths[0] = tokens * 4800 * p->element_bytes;
        p->lengths[1] = tokens * 4 * 1024 * p->element_bytes;
        p->lengths[2] = p->lengths[3] = (tokens * 4 + 1) * 1024 * p->element_bytes;
        p->result = true;
    }
    return status;
}

ifn_status ifn_vision_patch_read(ifn_vision_patch_owner *p, unsigned buffer, void *out,
                                 size_t bytes) {
    if (!p || !out || buffer > 3 || !p->result || p->poisoned || bytes != p->lengths[buffer])
        return IFN_INVALID_ARGUMENT;
    const void *sources[] = {p->io.packed, p->io.projected, p->io.embeddings, p->io.normalized};
    ifn_device_scope scope = {-1, NULL};
    ifn_status status = ifn_vision_patch_enter(p, &scope);
    if (status == IFN_OK) {
        int code = p->backend.memory.copy(p->backend.memory.context, p->host_pixels,
                                          sources[buffer], bytes, 1, p->stream);
        if (code)
            status = ifn_vision_patch_error(code);
        ifn_status sync = ifn_vision_patch_sync(p);
        if (status == IFN_OK)
            status = sync;
    }
    status = ifn_vision_patch_leave(p, scope, status);
    if (status == IFN_OK)
        memcpy(out, p->host_pixels, bytes);
    return status;
}

ifn_status ifn_vision_patch_destroy(ifn_vision_patch_owner **owner) {
    if (!owner || !*owner)
        return IFN_OK;
    ifn_vision_patch_owner *p = *owner;
    ifn_device_scope scope = {-1, NULL};
    ifn_status status = ifn_vision_patch_enter(p, &scope);
    if (status == IFN_OK && p->stream)
        status = ifn_vision_patch_sync(p);
    if (status == IFN_OK) {
        void **allocations[] = {&p->arena, &p->weights, &p->block_arena, &p->block_weights};
        for (size_t i = 0; i < sizeof allocations / sizeof allocations[0]; ++i)
            if (*allocations[i]) {
                int code = p->backend.memory.release(p->backend.memory.context, *allocations[i]);
                if (!code)
                    *allocations[i] = NULL;
                else if (status == IFN_OK)
                    status = ifn_vision_patch_error(code);
            }
        if (p->blas) {
            int code = p->backend.blas_destroy(p->blas);
            if (!code)
                p->blas = NULL;
            else if (status == IFN_OK)
                status = ifn_vision_patch_error(code);
        }
        if (!p->blas && p->stream) {
            int code = p->backend.memory.stream_destroy(p->backend.memory.context, p->stream);
            if (!code)
                p->stream = NULL;
            else if (status == IFN_OK)
                status = ifn_vision_patch_error(code);
        }
    }
    status = ifn_vision_patch_leave(p, scope, status);
    if (status == IFN_OK && !p->arena && !p->weights && !p->block_arena && !p->block_weights &&
        !p->stream && !p->blas) {
        ifn_options a = p->allocator;
        if (p->host_weights)
            a.release(a.context, p->host_weights);
        if (p->host_block_weights)
            a.release(a.context, p->host_block_weights);
        if (p->host_block_stage)
            a.release(a.context, p->host_block_stage);
        a.release(a.context, p->host_pixels);
        a.release(a.context, p);
        *owner = NULL;
    }
    return status;
}
