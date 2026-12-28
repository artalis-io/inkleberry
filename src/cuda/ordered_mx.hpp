/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original checked adapter. No retained bridge modifications. */
#ifndef IFN_CHECKED_ORDERED_MX_HPP
#define IFN_CHECKED_ORDERED_MX_HPP
#include "../../cuda/ordered_mx.cuh"
#include <limits.h>
#include <float.h>

namespace ifn_cuda {
enum class ifn_mx_kind { ifn_e2m1, ifn_e4m3fn };

/* In-place dequantized values, one disjoint scale byte per group.
 * Reject any scale 255 after synchronization. */
template <ifn_scale_rule ifn_rule = ifn_scale_rule::ifn_clear_minimum>
static inline cudaError_t ifn_ordered_dynamic_fp8(float *values, size_t count, unsigned width,
                                                  float floor_amax, uint8_t *scales, size_t groups,
                                                  void *stream) {
    if (!values || !scales || !stream || !groups || groups > INT_MAX ||
        (width != 32 && width != 128) || count > SIZE_MAX / sizeof(float) || count % width ||
        count / width != groups || !(floor_amax >= 0 && floor_amax <= FLT_MAX) ||
        reinterpret_cast<uintptr_t>(values) % alignof(float))
        return cudaErrorInvalidValue;
    ifn_dynamic_fp8<ifn_rule><<<(unsigned)((groups + 127) / 128), 128, 0,
                      static_cast<cudaStream_t>(stream)>>>(values, width, floor_amax, scales,
                                                           groups);
    return cudaGetLastError();
}

/* Row-major packed weights and E8M0 scales. Caller supplies already
 * rounded activations, synchronizes, and rejects nonfinite outputs. */
static inline cudaError_t ifn_ordered_mx_linear(ifn_mx_kind kind, const uint8_t *weights,
                                                size_t bytes, const uint8_t *scales,
                                                size_t scale_bytes, const float *input, size_t cols,
                                                float *out, size_t rows, void *stream) {
    if (!weights || !input || !out || !scales || !stream || !rows || !cols || cols % 32 ||
        rows > INT_MAX || cols > SIZE_MAX / sizeof(float) / rows ||
        scale_bytes != rows * cols / 32 || reinterpret_cast<uintptr_t>(input) % alignof(float) ||
        reinterpret_cast<uintptr_t>(out) % alignof(float))
        return cudaErrorInvalidValue;
    constexpr unsigned threads = 128;
    unsigned blocks = (unsigned)((rows + threads - 1) / threads);
    auto s = static_cast<cudaStream_t>(stream);
    if (kind == ifn_mx_kind::ifn_e2m1 && bytes == rows * cols / 2) {
#ifdef IFN_MX4_WARP_CONTROL
        constexpr unsigned warps = threads / 32;
        unsigned grid = (unsigned)((rows + warps - 1) / warps);
        ifn_ordered_mx4_warp<<<grid, threads, 0, s>>>(weights, scales, input, out, rows, cols);
#else
        ifn_ordered_mx<true><<<blocks, threads, 0, s>>>(weights, scales, input, out, rows, cols);
#endif
    } else if (kind == ifn_mx_kind::ifn_e4m3fn && bytes == rows * cols)
        ifn_ordered_mx<false><<<blocks, threads, 0, s>>>(weights, scales, input, out, rows, cols);
    else
        return cudaErrorInvalidValue;
    return cudaGetLastError();
}
} // namespace ifn_cuda
#endif
