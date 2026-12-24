/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_VISION_BLOCK_TYPES_HPP
#define IFN_VISION_BLOCK_TYPES_HPP
#include <cstdint>
#include "../src/model/vision_block_layout.h"

struct ifn_cuda_vision_block {
    const void *weights[IFN_VB_WEIGHTS];
    void *buffers[IFN_VB_BUFFERS];
    const float *inverse_frequencies;
    int32_t rows, cols, tile_rows;
};

struct ifn_cuda_vision_projector {
    const void *in_weight, *out_weight, *input;
    void *hidden, *activated, *output;
    int32_t tokens, output_width; // S-V1: checked projector geometry.
};
#endif
