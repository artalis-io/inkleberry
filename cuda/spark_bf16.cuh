/* SPDX-License-Identifier: MIT
 * Adapted by Artalis (2026) from andginja/spark.cu src/kernels_fp8.cuh
 * 8f84f48030416ac967a8b6b0ae47247e3a1d873e. Single-vector BF16 GEMV.
 * Keep FP32 activations and output contract. Use ordinary vector loads.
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
#ifndef IFN_SPARK_BF16_CUH
#define IFN_SPARK_BF16_CUH
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda/std/bit>

namespace ifn_cuda {
/* Aligned rows, eight consecutive weights per lane. The final partial
 * warp of octets contributes zero from lanes with no elements. */
static __global__ void ifn_spark_bf16_gemv(const uint4 *weights, const float4 *input,
                                           float *out, size_t rows, size_t cols, bool round_output) {
    const unsigned lane = threadIdx.x & 31;
    const size_t row = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= rows)
        return;

    const size_t k_oct = cols >> 3;
    const uint4 *w_row = weights + row * k_oct;
    float acc = 0.0f;
    for (size_t idx = lane; idx < k_oct; idx += 32) {
        const uint4 wv = w_row[idx];
        const float2 w0 = __bfloat1622float2(cuda::std::bit_cast<__nv_bfloat162>(wv.x));
        const float2 w1 = __bfloat1622float2(cuda::std::bit_cast<__nv_bfloat162>(wv.y));
        const float2 w2 = __bfloat1622float2(cuda::std::bit_cast<__nv_bfloat162>(wv.z));
        const float2 w3 = __bfloat1622float2(cuda::std::bit_cast<__nv_bfloat162>(wv.w));
        const float4 x0 = input[idx * 2];
        const float4 x1 = input[idx * 2 + 1];
        acc = fmaf(w0.x, x0.x, acc);
        acc = fmaf(w0.y, x0.y, acc);
        acc = fmaf(w1.x, x0.z, acc);
        acc = fmaf(w1.y, x0.w, acc);
        acc = fmaf(w2.x, x1.x, acc);
        acc = fmaf(w2.y, x1.y, acc);
        acc = fmaf(w3.x, x1.z, acc);
        acc = fmaf(w3.y, x1.w, acc);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_xor_sync(0xffffffffu, acc, offset);
    if (lane == 0)
        out[row] = round_output ? __bfloat162float(__float2bfloat16_rn(acc)) : acc;
}
} // namespace ifn_cuda
#endif
