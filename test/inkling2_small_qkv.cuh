// SPDX-License-Identifier: Apache-2.0
// Small decode only. Three resident matrices, one shared input, separate row-major outputs.
#pragma once
#include "kernels_common.cuh"

namespace {
template <int B>
__global__ void ifn_small_qkv_rows(const __nv_bfloat16 *q, const __nv_bfloat16 *k,
                                    const __nv_bfloat16 *v, const float *input,
                                    float *query, float *key, float *value) {
    constexpr int cols = 4608, queries = 6144, keys = 1024;
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    // Keep the first two matrices in K,V order. All block boundaries
    // are whole rows. No concatenation, permutation or staging copy.
    const int index = row < 2 * keys ? row % keys : row - 2 * keys;
    const auto *matrix = row < keys ? k : row < 2 * keys ? v : q;
    float *out = row < keys ? key : row < 2 * keys ? value : query;
    const int stride = row < 2 * keys ? keys : queries;
    float acc[B] = {};
    // Same 32 lanes, eight consecutive FMAs and XOR reduction as the
    // shared BF16 kernel. Schedule only independent rows together.
    #pragma unroll 2
    for (int i = 0; i < cols; i += 256) {
        const int offset = i + lane * 8;
        const uint4 data = __ldg(reinterpret_cast<const uint4 *>(matrix + index * cols + offset));
        const auto *pairs = reinterpret_cast<const __nv_bfloat162 *>(&data);
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            const auto *x = reinterpret_cast<const float4 *>(input + b * cols + offset);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float4 a = __ldg(x + j);
                const float2 lo = __bfloat1622float2(pairs[2*j]);
                const float2 hi = __bfloat1622float2(pairs[2*j+1]);
                acc[b] = fmaf(lo.x, a.x, acc[b]);
                acc[b] = fmaf(lo.y, a.y, acc[b]);
                acc[b] = fmaf(hi.x, a.z, acc[b]);
                acc[b] = fmaf(hi.y, a.w, acc[b]);
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        const float sum = ifn_cuda::ifn_cuda_warp_sum(acc[b]);
        if (!lane)
            out[b * stride + index] = sum;
    }
}
} // namespace
