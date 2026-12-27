/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original checked adapter. No retained bridge modifications. */
#ifndef IFN_CHECKED_ORDERED_MX_HPP
#define IFN_CHECKED_ORDERED_MX_HPP
#include "../../cuda/ordered_mx.cuh"
#include <limits.h>

namespace ifn_cuda {
enum class ifn_mx_kind { ifn_e2m1, ifn_e4m3fn };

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
    if (kind == ifn_mx_kind::ifn_e2m1 && bytes == rows * cols / 2)
        ifn_ordered_mx<true><<<blocks, threads, 0, s>>>(weights, scales, input, out, rows, cols);
    else if (kind == ifn_mx_kind::ifn_e4m3fn && bytes == rows * cols)
        ifn_ordered_mx<false><<<blocks, threads, 0, s>>>(weights, scales, input, out, rows, cols);
    else
        return cudaErrorInvalidValue;
    return cudaGetLastError();
}
} // namespace ifn_cuda
#endif
