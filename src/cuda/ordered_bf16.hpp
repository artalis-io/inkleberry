/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original checked adapter. No retained bridge modifications. */
#ifndef IFN_CHECKED_ORDERED_BF16_HPP
#define IFN_CHECKED_ORDERED_BF16_HPP
#include "../../cuda/ordered_bf16.cuh"
#ifdef IFN_BF16_OCTET_CONTROL
#include "../../cuda/spark_bf16.cuh"
#endif
#include <limits.h>

namespace ifn_cuda {
/* Borrowed device spans and non-default stream. Disjoint output. Caller
 * synchronizes and checks finite results before publication. */
static inline cudaError_t ifn_ordered_linear(const void *weights, size_t bytes, const float *input,
                                             size_t cols, float *out, size_t rows, void *stream,
                                             bool round_output = false) {
    if (!weights || !input || !out || !stream || !rows || !cols || rows > INT_MAX ||
        cols > SIZE_MAX / sizeof(float) / rows || bytes != rows * cols * sizeof(uint16_t) ||
        reinterpret_cast<uintptr_t>(weights) % alignof(uint16_t) ||
        reinterpret_cast<uintptr_t>(input) % alignof(float) ||
        reinterpret_cast<uintptr_t>(out) % alignof(float))
        return cudaErrorInvalidValue;
#ifdef IFN_BF16_OCTET_CONTROL
    if (cols % 8 == 0 && reinterpret_cast<uintptr_t>(weights) % alignof(uint4) == 0 &&
        reinterpret_cast<uintptr_t>(input) % alignof(float4) == 0) {
        unsigned block = rows <= 256 ? 32 : 128;
        unsigned grid = (unsigned)((rows + block / 32 - 1) / (block / 32));
        ifn_spark_bf16_gemv<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
            static_cast<const uint4 *>(weights), reinterpret_cast<const float4 *>(input), out, rows,
            cols, round_output);
        return cudaGetLastError();
    }
#endif
    constexpr unsigned threads = 128;
#ifdef IFN_BF16_WARP_CONTROL
    if (cols % 32 == 0) {
        constexpr unsigned warps = threads / 32;
        unsigned grid = (unsigned)((rows + warps - 1) / warps);
        ifn_ordered_bf16_warp<<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
            static_cast<const uint16_t *>(weights), input, out, rows, cols, round_output);
        return cudaGetLastError();
    }
#endif
    ifn_ordered_bf16<<<(unsigned)((rows + threads - 1) / threads), threads, 0,
                       static_cast<cudaStream_t>(stream)>>>(static_cast<const uint16_t *>(weights),
                                                            input, out, rows, cols, round_output);
    return cudaGetLastError();
}
} // namespace ifn_cuda
#endif
