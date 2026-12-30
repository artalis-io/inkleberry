/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original ordered MXFP8 adapters. No retained ABI changes. */
#include "../engine/ordered/scaled.h"
#include "../../cuda/ordered_scaled.cuh"
#include "ordered_mx.hpp"
#ifdef IFN_MX8_PROJECT_CONTROL
#ifndef IFN_MX8_VECTOR_CONTROL
#error "Fused writeback requires vector alignment checks"
#endif
#include "../../cuda/mxfp8_project.cuh"
#endif

extern "C" int ifn_checked_pack_mxfp8(const uint16_t *src, size_t count, const float *divisors,
                                      size_t groups, uint8_t *packed, uint8_t *scales,
                                      unsigned *invalid, void *stream) {
    if (!src || !divisors || !packed || !scales || !invalid || !stream || !groups ||
        groups > INT_MAX || count > SIZE_MAX / sizeof *src || count % 32 || count / 32 != groups)
        return cudaErrorInvalidValue;
    auto s = static_cast<cudaStream_t>(stream);
    cudaError_t status = cudaMemsetAsync(invalid, 0, sizeof *invalid, s);
    if (status != cudaSuccess)
        return status;
    ifn_cuda::ifn_pack_mxfp8<<<(unsigned)((groups + 127) / 128), 128, 0, s>>>(
        src, divisors, groups, packed, scales, invalid);
    return cudaGetLastError();
}

extern "C" int ifn_checked_calibrate_mxfp8(const uint16_t *src, size_t count, float *scratch,
                                            size_t groups, uint8_t *packed, uint8_t *scales,
                                            unsigned *invalid, void *stream) {
    if (!src || !scratch || !packed || !scales || !invalid || !stream || !groups ||
        groups > INT_MAX || count > SIZE_MAX / sizeof *src || count % 32 || count / 32 != groups ||
        reinterpret_cast<uintptr_t>(src) % alignof(uint16_t) ||
        reinterpret_cast<uintptr_t>(scratch) % alignof(float) ||
        reinterpret_cast<uintptr_t>(invalid) % alignof(unsigned))
        return cudaErrorInvalidValue;
    auto s = static_cast<cudaStream_t>(stream);
    ifn_cuda::ifn_mxfp8_divisors<<<(unsigned)((groups + 3) / 4), 128, 0, s>>>(src, groups, scratch);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;
    return ifn_checked_pack_mxfp8(src, count, scratch, groups, packed, scales, invalid, stream);
}

extern "C" int ifn_checked_mxfp8_linear(const uint8_t *packed, size_t count, const uint8_t *scales,
                                         size_t groups, const float *input, size_t cols,
                                         float *output, size_t rows, void *stream) {
    if (input == output)
        return cudaErrorInvalidValue;
    return (int)ifn_cuda::ifn_ordered_mx_linear(ifn_cuda::ifn_mx_kind::ifn_e4m3fn, packed, count,
                                                scales, groups, input, cols, output, rows, stream);
}

extern "C" int ifn_checked_mxfp8_project(const uint8_t *packed, size_t count, const uint8_t *scales,
                                         size_t groups, float *input, size_t cols,
                                         uint8_t *activation_scales, float *output, size_t rows,
                                         void *stream) {
    if (!packed || !scales || !output || !rows || rows > INT_MAX || !cols || cols % 32 ||
        cols > SIZE_MAX / sizeof(float) / rows || rows * cols != count || count / 32 != groups ||
        input == output || reinterpret_cast<uintptr_t>(output) % alignof(float))
        return cudaErrorInvalidValue;
#ifdef IFN_MX8_VECTOR_CONTROL
    if (reinterpret_cast<uintptr_t>(packed) % alignof(uint4) ||
        reinterpret_cast<uintptr_t>(input) % alignof(float4))
        return cudaErrorInvalidValue;
#endif
    auto status =
        ifn_cuda::ifn_ordered_dynamic_fp8(input, cols, 32, 0, activation_scales, cols / 32, stream);
    if (status != cudaSuccess)
        return status;
#ifdef IFN_MX8_PROJECT_CONTROL
    auto s = static_cast<cudaStream_t>(stream);
    const auto *weights = reinterpret_cast<const uint4 *>(packed);
    const auto *x = reinterpret_cast<const float4 *>(input);
#ifdef IFN_MX8_PAIR_CONTROL
    if (rows % 2 == 0)
        ifn_cuda::ifn_mxfp8_project_rows<2><<<(unsigned)((rows + 7) / 8), 128, 0, s>>>(
            weights, scales, x, output, rows, cols / 32);
    else
#endif
        ifn_cuda::ifn_mxfp8_project_rows<1><<<(unsigned)((rows + 3) / 4), 128, 0, s>>>(
            weights, scales, x, output, rows, cols / 32);
#else
    status = ifn_cuda::ifn_ordered_mx_linear(ifn_cuda::ifn_mx_kind::ifn_e4m3fn, packed, count,
                                             scales, groups, input, cols, output, rows, stream);
    if (status != cudaSuccess)
        return status;
    ifn_cuda::ifn_scaled_round<<<(unsigned)((rows + 127) / 128), 128, 0,
                                 static_cast<cudaStream_t>(stream)>>>(output, (unsigned)rows);
#endif
    return cudaGetLastError();
}

extern "C" int ifn_checked_dense_square(float *x, unsigned width, float cap, void *s) {
    if (!x || !width || width > INT_MAX || !(cap > 0 && cap <= FLT_MAX) || !s)
        return cudaErrorInvalidValue;
    ifn_cuda::ifn_dense_square<<<(width + 127) / 128, 128, 0, static_cast<cudaStream_t>(s)>>>(
        x, width, cap);
    return cudaGetLastError();
}

extern "C" int ifn_checked_fp8_groups(float *x, size_t count, unsigned width, float floor_amax,
                                      uint8_t *scales, size_t groups, void *s) {
    return (int)ifn_cuda::ifn_ordered_dynamic_fp8(x, count, width, floor_amax, scales, groups, s);
}

extern "C" int ifn_checked_mxfp8_groups(float *x, size_t count, uint8_t *scales, size_t groups,
                                        void *s) {
    return (int)ifn_cuda::ifn_ordered_dynamic_fp8<ifn_cuda::ifn_scale_rule::ifn_exact>(
        x, count, 32, 0, scales, groups, s);
}

extern "C" int ifn_checked_log2_groups(float *x, size_t count, uint8_t *scales, size_t groups,
                                       void *s) {
    return (int)ifn_cuda::ifn_ordered_dynamic_fp8<ifn_cuda::ifn_scale_rule::ifn_fp32_log2>(
        x, count, 32, 0, scales, groups, s);
}

extern "C" int ifn_checked_round_row(float *x, unsigned width, void *s) {
    if (!x || !width || width > INT_MAX || !s)
        return cudaErrorInvalidValue;
    ifn_cuda::ifn_scaled_round<<<(width + 127) / 128, 128, 0, static_cast<cudaStream_t>(s)>>>(
        x, width);
    return cudaGetLastError();
}

extern "C" int ifn_checked_curve_square(float *x, unsigned width, const float *curve, size_t count,
                                        void *s) {
    if (!x || !width || width > INT_MAX || !s || !curve || count != 0x7f80u)
        return cudaErrorInvalidValue;
    ifn_cuda::ifn_curve_square<<<(width + 127) / 128, 128, 0, static_cast<cudaStream_t>(s)>>>(
        x, width, curve);
    return cudaGetLastError();
}
