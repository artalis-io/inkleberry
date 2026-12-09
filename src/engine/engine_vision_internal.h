/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_ENGINE_VISION_INTERNAL_H
#define IFN_ENGINE_VISION_INTERNAL_H
#include "engine_vision_patch.h"

struct ifn_vision_patch_owner {
    ifn_options allocator;
    ifn_vision_patch_backend backend;
    int device;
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
};

ifn_status ifn_vision_patch_error(int);
ifn_status ifn_vision_patch_leave(ifn_vision_patch_owner *, ifn_device_scope, ifn_status);
ifn_status ifn_vision_patch_enter(ifn_vision_patch_owner *, ifn_device_scope *);
ifn_status ifn_vision_patch_sync(ifn_vision_patch_owner *);
#endif
