/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Independent CUDA-side record; generated C layout is checked by abi-probe. */
#ifndef IFN_VISION_PATCH_TYPES_HPP
#define IFN_VISION_PATCH_TYPES_HPP
#include <cstdint>

struct ifn_cuda_vision_patch {
    const void *patch_weight, *position_weight, *class_weight, *class_position_weight;
    const void *norm_weight, *norm_bias;
    const float *pixels;
    void *packed, *projected, *embeddings, *normalized;
    int32_t rows, cols;
};
#endif
