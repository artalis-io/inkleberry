/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original ordered expert launch adapters. Retained ABI unchanged. */
#include "../engine/ordered/experts.h"
#include "ordered_route.hpp"
#include "ordered_bf16.hpp"
#include "ordered_mx.hpp"
#include "ordered_expert.hpp"

extern "C" int ifn_checked_bf16_logits(const void *w, size_t bytes, const float *x, size_t cols,
                                       float *y, size_t rows, void *s) {
    return (int)ifn_cuda::ifn_ordered_linear(w, bytes, x, cols, y, rows, s);
}

extern "C" int ifn_checked_sigmoid_route(const float *x, const float *bias, unsigned n, unsigned k,
                                         float gain, ifn_route_work *out, void *s) {
    return (int)ifn_cuda::ifn_ordered_route(x, bias, n, k, gain, out, s);
}

extern "C" int ifn_checked_mxfp4(const uint8_t *w, size_t bytes, const uint8_t *scales,
                                 size_t length, const float *x, size_t cols, float *y, size_t rows,
                                 void *s) {
    return (int)ifn_cuda::ifn_ordered_mx_linear(ifn_cuda::ifn_mx_kind::ifn_e2m1, w, bytes, scales,
                                                length, x, cols, y, rows, s);
}

#ifdef IFN_MX4_GROUP_CONTROL
#ifdef IFN_MX4_SUBGROUP_CONTROL
template <class ifn_group>
static int ifn_launch_mx4_rows(ifn_group group, unsigned count, size_t cols, size_t rows,
                                void *stream) {
    auto s = static_cast<cudaStream_t>(stream);
#ifdef IFN_MX4_PAIR_CONTROL
#ifndef IFN_MX4_UNROLL_CONTROL
#error "Pairing requires unrolled matrix products"
#endif
#ifdef IFN_MX4_FOUR_CONTROL
    if (rows % 4 == 0) {
        if (cols <= 1024)
            ifn_cuda::ifn_mx4_vector_rows<8, 4><<<dim3((unsigned)((rows + 63) / 64), count), 128, 0, s>>>(
                group, rows, cols);
        else
            ifn_cuda::ifn_mx4_vector_rows<32, 4><<<dim3((unsigned)((rows + 15) / 16), count), 128, 0, s>>>(
                group, rows, cols);
        return cudaGetLastError();
    }
#endif
    if (rows % 2 == 0) {
        if (cols <= 1024)
            ifn_cuda::ifn_mx4_vector_rows<8, 2><<<dim3((unsigned)((rows + 31) / 32), count), 128, 0, s>>>(
                group, rows, cols);
        else
            ifn_cuda::ifn_mx4_vector_rows<32, 2><<<dim3((unsigned)((rows + 7) / 8), count), 128, 0, s>>>(
                group, rows, cols);
        return cudaGetLastError();
    }
#endif
    if (cols <= 1024)
        ifn_cuda::ifn_mx4_vector_rows<8><<<dim3((unsigned)((rows + 15) / 16), count), 128, 0, s>>>(
            group, rows, cols);
    else
        ifn_cuda::ifn_mx4_vector_rows<32><<<dim3((unsigned)((rows + 3) / 4), count), 128, 0, s>>>(
            group, rows, cols);
    return cudaGetLastError();
}

static bool ifn_bank_fits(size_t bytes, size_t stride, size_t matrix, unsigned entries) {
    return stride >= matrix && bytes >= matrix && entries - 1 <= (bytes - matrix) / stride;
}

extern "C" int ifn_checked_mxfp4_indexed(const ifn_mxfp4_bank *bank, const ifn_route_work *route,
                                           unsigned count, const float *input, size_t input_elements,
                                           float *output, size_t output_elements, size_t cols,
                                           size_t rows, unsigned *invalid, void *stream) {
    if (!bank || !bank->weights || !bank->scales || !bank->entries || !stream || !route ||
        !input || !output || !invalid || !count || count > sizeof route->ids / sizeof *route->ids ||
        !rows || rows > INT_MAX || !cols || cols > INT_MAX || cols % 32 ||
        cols > SIZE_MAX / sizeof(float) / rows || rows > SIZE_MAX / sizeof(float) / count ||
        cols > SIZE_MAX / sizeof(float) / count || output_elements != rows * count ||
        (input_elements != cols && input_elements != cols * count) ||
        reinterpret_cast<uintptr_t>(bank->weights) % alignof(uint4) ||
        bank->weight_stride % alignof(uint4) || reinterpret_cast<uintptr_t>(input) % alignof(float4) ||
        reinterpret_cast<uintptr_t>(output) % alignof(float) ||
        reinterpret_cast<uintptr_t>(invalid) % alignof(unsigned) ||
        reinterpret_cast<uintptr_t>(route) % alignof(ifn_route_work) ||
        !ifn_bank_fits(bank->weight_bytes, bank->weight_stride, rows * cols / 2, bank->entries) ||
        !ifn_bank_fits(bank->scale_bytes, bank->scale_stride, rows * cols / 32, bank->entries))
        return cudaErrorInvalidValue;
    ifn_cuda::ifn_mx4_indexed group = {bank->weights, bank->scales, bank->weight_stride,
                                       bank->scale_stride, bank->entries, route, input, output,
                                       input_elements == cols ? 0 : cols, rows, invalid};
    return ifn_launch_mx4_rows(group, count, cols, rows, stream);
}
#endif

extern "C" int ifn_checked_mxfp4_group(const ifn_mxfp4_projection *items, unsigned count,
                                         size_t cols, size_t rows, void *stream) {
    ifn_cuda::ifn_mx4_group group = {};
    if (!items || !stream || !count || count > sizeof group.slots / sizeof *group.slots || !rows ||
        rows > INT_MAX || !cols || cols % 32 || cols > SIZE_MAX / sizeof(float) / rows)
        return cudaErrorInvalidValue;
    for (unsigned i = 0; i < count; ++i) {
        const auto &p = items[i];
        if (!p.weights || !p.scales || !p.input || !p.output ||
            p.weight_bytes != rows * cols / 2 || p.scale_bytes != rows * cols / 32 ||
            reinterpret_cast<uintptr_t>(p.input) % alignof(float) ||
            reinterpret_cast<uintptr_t>(p.output) % alignof(float))
            return cudaErrorInvalidValue;
#ifdef IFN_MX4_SUBGROUP_CONTROL
        if (cols > INT_MAX || reinterpret_cast<uintptr_t>(p.weights) % alignof(uint4) ||
            reinterpret_cast<uintptr_t>(p.input) % alignof(float4))
            return cudaErrorInvalidValue;
#endif
        group.slots[i] = {p.weights, p.scales, p.input, p.output};
    }
#ifdef IFN_MX4_SUBGROUP_CONTROL
    return ifn_launch_mx4_rows(group, count, cols, rows, stream);
#else
    dim3 grid((unsigned)((rows + 3) / 4), count);
    ifn_cuda::ifn_mx4_group_rows<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(group, rows,
                                                                                    cols);
    return cudaGetLastError();
#endif
}
#endif

extern "C" int ifn_checked_capped_square(float *x, unsigned width, float cap, void *s) {
    return (int)ifn_cuda::ifn_ordered_capped_square(x, width, cap, s);
}

#ifdef IFN_WEIGHTED_RMS_CONTROL
#include "../../cuda/weighted_rms.cuh"

extern "C" int ifn_checked_weighted_rms(float *rows, const float *weights, float *sum,
                                        const uint16_t *gain, float *out, void *s) {
    if (!rows || !weights || !sum || !gain || !out || !s)
        return (int)cudaErrorInvalidValue;
    ifn_cuda::ifn_weighted_rms<<<1, 128, 0, static_cast<cudaStream_t>(s)>>>(
        rows, weights, sum, gain, 1e-5f, out);
    return (int)cudaGetLastError();
}
#endif

extern "C" int ifn_checked_weighted_sum(float *rows, const float *weights, float *sum,
                                        unsigned width, unsigned count, void *s) {
    return (int)ifn_cuda::ifn_ordered_reduce(rows, weights, sum, width, count, s);
}
