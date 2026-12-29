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
    auto s = static_cast<cudaStream_t>(stream);
    if (cols <= 1024)
        ifn_cuda::ifn_mx4_vector_rows<8><<<dim3((unsigned)((rows + 15) / 16), count), 128, 0, s>>>(
            group, rows, cols);
    else
        ifn_cuda::ifn_mx4_vector_rows<32><<<dim3((unsigned)((rows + 3) / 4), count), 128, 0, s>>>(
            group, rows, cols);
#else
    dim3 grid((unsigned)((rows + 3) / 4), count);
    ifn_cuda::ifn_mx4_group_rows<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(group, rows,
                                                                                    cols);
#endif
    return cudaGetLastError();
}
#endif

extern "C" int ifn_checked_capped_square(float *x, unsigned width, float cap, void *s) {
    return (int)ifn_cuda::ifn_ordered_capped_square(x, width, cap, s);
}

extern "C" int ifn_checked_weighted_sum(float *rows, const float *weights, float *sum,
                                        unsigned width, unsigned count, void *s) {
    return (int)ifn_cuda::ifn_ordered_reduce(rows, weights, sum, width, count, s);
}
