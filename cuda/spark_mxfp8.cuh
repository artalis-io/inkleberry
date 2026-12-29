/* SPDX-License-Identifier: MIT
 * Adapted by Artalis (2026) from andginja/spark.cu src/kernels_fp8.cuh
 * 8f84f48030416ac967a8b6b0ae47247e3a1d873e. Single-vector MXFP8 GEMV.
 * Use ordinary vector loads, explicit E8M0 endpoints and FP32 output.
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
#ifndef IFN_SPARK_MXFP8_CUH
#define IFN_SPARK_MXFP8_CUH
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace ifn_cuda {
static __device__ __forceinline__ float2 ifn_spark_unpack_fp8x2(uint16_t packed) {
    const __half2_raw pair = __nv_cvt_fp8x2_to_halfraw2(packed, __NV_E4M3);
    return __half22float2(__half2(pair));
}

/* One warp owns a row. Each lane accumulates complete 32-value scale
 * groups. The caller owns activation conversion and output rounding. */
static __global__ void ifn_spark_mxfp8_gemv(const uint4 *weights, const uint8_t *scales,
                                            const float4 *input, float *out, size_t rows,
                                            size_t groups) {
    const size_t row = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= rows)
        return;
    const unsigned lane = threadIdx.x & 31;
    float acc = 0;
    for (size_t g = lane; g < groups; g += 32) {
        const size_t index = row * groups + g;
        const uint4 lo = weights[2 * index];
        const uint4 hi = weights[2 * index + 1];
        const unsigned power = scales[index];
        const float scale = power == 255 ? __uint_as_float(0x7fc00000u)
                                         : __uint_as_float(power ? power << 23 : 0x00400000u);
        const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        float dot = 0;
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            const float2 a = ifn_spark_unpack_fp8x2((uint16_t)words[j]);
            const float2 b = ifn_spark_unpack_fp8x2((uint16_t)(words[j] >> 16));
            const float4 x = input[g * 8 + j];
            dot = fmaf(a.x, x.x, dot);
            dot = fmaf(a.y, x.y, dot);
            dot = fmaf(b.x, x.z, dot);
            dot = fmaf(b.y, x.w, dot);
        }
        acc = fmaf(dot, scale, acc);
    }
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        acc += __shfl_xor_sync(0xffffffffu, acc, offset);
    if (!lane)
        out[row] = acc;
}
} // namespace ifn_cuda
#endif
