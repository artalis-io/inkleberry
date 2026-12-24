/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_ENGINE_VISION_INTERNAL_H
#define IFN_ENGINE_VISION_INTERNAL_H
#include "engine_vision_patch.h"
#include "engine_vision_encoder.h"

struct ifn_vision_patch_owner {
    ifn_options allocator;
    ifn_vision_patch_backend backend;
    int device;
    ifn_vision_profile profile;
    size_t element_bytes;
    size_t max_tokens, arena_bytes, offsets[5], lengths[4];
    void *arena, *weights, *stream, *blas;
    void *host_weights;
    float *host_pixels;
    ifn_cuda_c_vision_patch io;
    bool started, ready, poisoned, result;
    void *block_weights, *block_arena, *host_block_weights, *host_block_stage;
    size_t block_lengths[IFN_VB_BUFFERS], block_capacity[IFN_VB_BUFFERS];
    float block_frequencies[16];
    ifn_cuda_c_vision_block block;
    bool block_started, block_ready, block_result;
    size_t block_count;
    const void *block_layers[IFN_VISION_LAYERS][IFN_VB_WEIGHTS];
    ifn_cuda_c_vision_projector projector;
    size_t encoder_feature_capacity, encoder_feature_bytes;
    bool encoder_result;
};

/* Copies original BF16 bytes, or lifts them exactly into owned FP32 storage. */
ifn_status ifn_vision_weights_copy(ifn_vision_patch_owner *, void *, const void *, size_t);
ifn_status ifn_vision_patch_error(int);
ifn_status ifn_vision_patch_leave(ifn_vision_patch_owner *, ifn_device_scope, ifn_status);
ifn_status ifn_vision_patch_enter(ifn_vision_patch_owner *, ifn_device_scope *);
ifn_status ifn_vision_patch_sync(ifn_vision_patch_owner *);

/* Shared checked preparation/forward mechanisms; no new execution owner. */
#if !defined(IFN_AMALGAMATION_INTERNAL) || defined(IFN_ENABLE_CUDA)
static inline ifn_vision_geometry ifn_vision_owner_geometry(const ifn_vision_patch_owner *p) {
    return (ifn_vision_geometry){(size_t)p->projector.output_width};
}
#endif

ifn_status ifn_vision_blocks_prepare(ifn_vision_patch_owner *, const ifn_safetensors *, size_t,
                                     bool);
ifn_status ifn_vision_block_forward(ifn_vision_patch_owner *, size_t, size_t, size_t, const void *,
                                    size_t, bool (*)(void *), void *);
/* Diagnostic checkpoint replay enters the identical full forward loop. */
ifn_status ifn_vision_encoder_forward(ifn_vision_patch_owner *, size_t, size_t, size_t,
                                      const void *, bool (*)(void *), void *,
                                      ifn_vision_encoder_trace, void *);
#endif
