/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original checked adapter. No retained bridge modifications. */
#ifndef IFN_CHECKED_ORDERED_MX_HPP
#define IFN_CHECKED_ORDERED_MX_HPP
#include "../../cuda/ordered_mx.cuh"
#ifdef IFN_MX4_SUBGROUP_CONTROL
#include "../../cuda/spark_mxfp4.cuh"
#endif
#ifdef IFN_MX8_VECTOR_CONTROL
#include "../../cuda/spark_mxfp8.cuh"
#endif
#include <limits.h>
#include <float.h>

namespace ifn_cuda {
enum class ifn_mx_kind { ifn_e2m1, ifn_e4m3fn };

/* Dequantized values (in-place unless a separate source is supplied), one disjoint scale byte per group.
 * Reject any scale 255 after synchronization. */
template <ifn_scale_rule ifn_rule = ifn_scale_rule::ifn_clear_minimum>
static inline cudaError_t ifn_ordered_dynamic_fp8(float *values, size_t count, unsigned width,
                                                  float floor_amax, uint8_t *scales, size_t groups,
                                                  void *stream
#ifdef IFN_FP8_SOURCE_CONTROL
                                                  , const float *source = nullptr
#endif
                                                  ) {
    if (!values || !scales || !stream || !groups || groups > INT_MAX ||
        (width != 32 && width != 128) || count > SIZE_MAX / sizeof(float) || count % width ||
        count / width != groups || !(floor_amax >= 0 && floor_amax <= FLT_MAX) ||
        reinterpret_cast<uintptr_t>(values) % alignof(float))
        return cudaErrorInvalidValue;
#ifdef IFN_DYNAMIC_WARP_CONTROL
    constexpr unsigned lanes = 32;
#else
    constexpr unsigned lanes = 1;
#endif
#ifdef IFN_FP8_SOURCE_CONTROL
    if (source) {
        uintptr_t x = (uintptr_t)source, y = (uintptr_t)values, z = (uintptr_t)scales;
        size_t bytes = count * sizeof(float);
        if (x % alignof(float) || (x < y ? y - x : x - y) < bytes ||
            (x < z ? z - x < bytes : x - z < groups) ||
            (y < z ? z - y < bytes : y - z < groups))
            return cudaErrorInvalidValue;
    }
#endif
    constexpr unsigned per_block = 128 / lanes;
    unsigned blocks = (unsigned)((groups + per_block - 1) / per_block);
#ifdef IFN_FP8_POWER_CONTROL
    constexpr bool fast = true;
#else
    constexpr bool fast = false;
#endif
    ifn_dynamic_fp8<ifn_rule, lanes, fast><<<blocks, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        values, width, floor_amax, scales, groups
#ifdef IFN_FP8_SOURCE_CONTROL
        , source ? source : values
#endif
        );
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
    [[maybe_unused]] unsigned blocks = (unsigned)((rows + threads - 1) / threads);
#if defined(IFN_MX4_WARP_CONTROL) || defined(IFN_MX8_WARP_CONTROL)
    constexpr unsigned warps = threads / 32;
    unsigned grid = (unsigned)((rows + warps - 1) / warps);
#endif
    auto s = static_cast<cudaStream_t>(stream);
    if (kind == ifn_mx_kind::ifn_e2m1 && bytes == rows * cols / 2) {
#ifdef IFN_MX4_SUBGROUP_CONTROL
        // The vectorized image uses explicit block FMA and XOR reductions.
        // Fail closed on spans that cannot satisfy its vector loads.
        if (cols > INT_MAX || reinterpret_cast<uintptr_t>(weights) % alignof(uint4) ||
            reinterpret_cast<uintptr_t>(input) % alignof(float4))
            return cudaErrorInvalidValue;
        if (cols <= 1024)
            ifn_spark_gemv_mxfp4_ws_f32_kernel<1, 8, threads>
                <<<(unsigned)((rows + 15) / 16), threads, 0, s>>>(
                    weights, scales, input, out, (int)rows, (int)cols);
        else
            ifn_spark_gemv_mxfp4_ws_f32_kernel<1, 32, threads>
                <<<(unsigned)((rows + 3) / 4), threads, 0, s>>>(
                    weights, scales, input, out, (int)rows, (int)cols);
#elif defined(IFN_MX4_WARP_CONTROL)
        ifn_ordered_mx_warp<true><<<grid, threads, 0, s>>>(weights, scales, input, out, rows, cols);
#else
        ifn_ordered_mx<true><<<blocks, threads, 0, s>>>(weights, scales, input, out, rows, cols);
#endif
    } else if (kind == ifn_mx_kind::ifn_e4m3fn && bytes == rows * cols) {
#ifdef IFN_MX8_VECTOR_CONTROL
        if (reinterpret_cast<uintptr_t>(weights) % alignof(uint4) ||
            reinterpret_cast<uintptr_t>(input) % alignof(float4))
            return cudaErrorInvalidValue;
        ifn_spark_mxfp8_gemv<<<(unsigned)((rows + 3) / 4), threads, 0, s>>>(
            reinterpret_cast<const uint4 *>(weights), scales, reinterpret_cast<const float4 *>(input),
            out, rows, cols / 32);
#elif defined(IFN_MX8_WARP_CONTROL)
        ifn_ordered_mx_warp<false><<<grid, threads, 0, s>>>(weights, scales, input, out, rows, cols);
#else
        ifn_ordered_mx<false><<<blocks, threads, 0, s>>>(weights, scales, input, out, rows, cols);
#endif
    } else
        return cudaErrorInvalidValue;
    return cudaGetLastError();
}
} // namespace ifn_cuda
#endif
