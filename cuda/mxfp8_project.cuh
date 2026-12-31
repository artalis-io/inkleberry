/* SPDX-License-Identifier: MIT
 * Adapted by Artalis (2026) from andginja/spark.cu src/kernels_fp8.cuh
 * 8f84f48030416ac967a8b6b0ae47247e3a1d873e. Single-vector MXFP8 GEMV.
 * Further adapted by Artalis for shared activation loads and reusable BF16 writeback.
 *
MIT License

Copyright (c) 2026 André Ginja

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#ifndef IFN_MXFP8_PROJECT_CUH
#define IFN_MXFP8_PROJECT_CUH
#include "spark_mxfp8.cuh"
#include <cuda_bf16.h>

namespace ifn_cuda {
// The checked caller only groups complete rows. Keep independent dot
// products and exactly the original FP32 reduction order per row.
template <unsigned ifn_rows>
static __device__ __forceinline__ void ifn_mxfp8_dot(const uint4 *weights, const uint8_t *scales,
                                                    const float4 *input, size_t first,
                                                    size_t groups, float (&acc)[ifn_rows]) {
    const unsigned lane = threadIdx.x & 31;
    for (size_t g = lane; g < groups; g += 32) {
        uint4 lo[ifn_rows], hi[ifn_rows];
        float scale[ifn_rows], dot[ifn_rows] = {};
#pragma unroll
        for (unsigned r = 0; r < ifn_rows; ++r) {
            const size_t index = (first + r) * groups + g;
            lo[r] = weights[2 * index];
            hi[r] = weights[2 * index + 1];
            const unsigned power = scales[index];
            scale[r] = power == 255 ? __uint_as_float(0x7fc00000u)
                                    : __uint_as_float(power ? power << 23 : 0x00400000u);
        }
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            const float4 x = input[g * 8 + j];
#pragma unroll
            for (unsigned r = 0; r < ifn_rows; ++r) {
                const uint32_t words[] = {lo[r].x, lo[r].y, lo[r].z, lo[r].w,
                                          hi[r].x, hi[r].y, hi[r].z, hi[r].w};
                const float2 a = ifn_spark_unpack_fp8x2((uint16_t)words[j]);
                const float2 b = ifn_spark_unpack_fp8x2((uint16_t)(words[j] >> 16));
                dot[r] = fmaf(a.x, x.x, dot[r]);
                dot[r] = fmaf(a.y, x.y, dot[r]);
                dot[r] = fmaf(b.x, x.z, dot[r]);
                dot[r] = fmaf(b.y, x.w, dot[r]);
            }
        }
#pragma unroll
        for (unsigned r = 0; r < ifn_rows; ++r)
            acc[r] = fmaf(dot[r], scale[r], acc[r]);
    }
#pragma unroll
    for (unsigned r = 0; r < ifn_rows; ++r) {
#pragma unroll
        for (int d = 16; d; d >>= 1)
            acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], d);
        if (!lane)
            acc[r] = __bfloat162float(__float2bfloat16_rn(acc[r]));
    }
}

template <unsigned ifn_rows>
static __global__ void ifn_mxfp8_project_rows(const uint4 *weights, const uint8_t *scales,
                                              const float4 *input, float *out, size_t rows,
                                              size_t groups) {
    const size_t first = (((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5) * ifn_rows;
    if (first >= rows)
        return;
    float acc[ifn_rows] = {};
    ifn_mxfp8_dot<ifn_rows>(weights, scales, input, first, groups, acc);
    if (!(threadIdx.x & 31)) {
#pragma unroll
        for (unsigned r = 0; r < ifn_rows; ++r)
            out[first + r] = acc[r];
    }
}
#ifdef IFN_MX8_INPUTS_CONTROL
// Artalis 2026 experimental two-input adaptation of the same MIT GEMV.
// One warp computes one output channel for two independent activations.
// Load each group and decode its bytes once. Neither sum crosses inputs.
static __global__ void ifn_mxfp8_inputs(const uint4 *weights, const uint8_t *scales,
                                        const float4 *left, const float4 *right,
                                        float *y, float *z, size_t rows, size_t groups) {
    const unsigned lane = threadIdx.x % 32;
    const size_t row = size_t(blockIdx.x) * 4 + threadIdx.x / 32;
    if (row >= rows)
        return;
    float2 acc = {};
    for (size_t g = lane; g < groups; g += 32) {
        size_t k = row * groups + g;
        uint4 lo = weights[2 * k], hi = weights[2 * k + 1];
        const uint32_t words[] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        const unsigned power = scales[k];
        float scale = power == 255 ? __uint_as_float(0x7fc00000u)
                                   : __uint_as_float(power ? power << 23 : 0x00400000u);
        float2 dot = {};
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            const float4 a = left[g * 8 + j], b = right[g * 8 + j];
            const float2 u = ifn_spark_unpack_fp8x2((uint16_t)words[j]);
            const float2 v = ifn_spark_unpack_fp8x2((uint16_t)(words[j] >> 16));
            dot.x = fmaf(u.x, a.x, dot.x);
            dot.y = fmaf(u.x, b.x, dot.y);
            dot.x = fmaf(u.y, a.y, dot.x);
            dot.y = fmaf(u.y, b.y, dot.y);
            dot.x = fmaf(v.x, a.z, dot.x);
            dot.y = fmaf(v.x, b.z, dot.y);
            dot.x = fmaf(v.y, a.w, dot.x);
            dot.y = fmaf(v.y, b.w, dot.y);
        }
        acc.x = fmaf(dot.x, scale, acc.x);
        acc.y = fmaf(dot.y, scale, acc.y);
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        acc.x += __shfl_xor_sync(0xffffffffu, acc.x, d);
        acc.y += __shfl_xor_sync(0xffffffffu, acc.y, d);
    }
    if (!lane) {
        y[row] = __bfloat162float(__float2bfloat16_rn(acc.x));
        z[row] = __bfloat162float(__float2bfloat16_rn(acc.y));
    }
}
#endif
} // namespace ifn_cuda
#endif
