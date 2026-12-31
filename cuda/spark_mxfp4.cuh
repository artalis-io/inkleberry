/* SPDX-License-Identifier: MIT
 * Adapted by Artalis (2026) from andginja/spark.cu src/kernels_mxfp4.cuh
 * 8f84f48030416ac967a8b6b0ae47247e3a1d873e. Namespaced FP32 GEMV only.
 * Separate activation, checked scales, explicit tail mask and immutable lookup.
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
#ifndef IFN_SPARK_MXFP4_CUH
#define IFN_SPARK_MXFP4_CUH
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#if __CUDACC_VER_MAJOR__ >= 13 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8)
#include <cuda_fp4.h>
#define IFN_SPARK_HW_CVT 1
#else
#define IFN_SPARK_HW_CVT 0
#endif

namespace ifn_cuda {
static __device__ __constant__ const float ifn_spark_lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float ifn_spark_ue8m0_to_f32(uint8_t e) {
    // Per OCP MXFP4 / SPEC.md §4.2: e in [1..254] -> 2^(e-127); e == 0 -> 2^-127 (0x00400000)
    // Branchless fast path when e >= 1; exact subnormal for e == 0.
    uint32_t bits = (e == 0) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint4 ifn_spark_ld_nc_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float4 ifn_spark_ld_nc_f4(const float4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float4 v;
    asm volatile("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float2 ifn_spark_unpack_e2m1x2(uint8_t packed_byte) {
#if IFN_SPARK_HW_CVT && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    __half2_raw h2_raw = __nv_cvt_fp4x2_to_halfraw2(
        static_cast<__nv_fp4x2_storage_t>(packed_byte), __NV_E2M1);
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_raw));
#else
    return make_float2(ifn_spark_lut[packed_byte & 0x0Fu],
                       ifn_spark_lut[(packed_byte >> 4) & 0x0Fu]);
#endif
}

template <int M>
__device__ __forceinline__ void ifn_spark_mxfp4_dot32_ws_f32(
    uint4 w_pack,
    uint8_t scale_byte,
    const float4* __restrict__ X4_base, // points to X[0, blk * 32] as float4
    int k_quad_stride,                  // K / 4
    float (&acc)[M]) {

    const float scale = scale_byte == 255 ? __uint_as_float(0x7fc00000u)
                                          : ifn_spark_ue8m0_to_f32(scale_byte);
    const uint32_t words[4] = {w_pack.x, w_pack.y, w_pack.z, w_pack.w};

    // Reject overflow in the decoded weights even if the input is zero.
    if (scale_byte >= 253) {
        for (int j = 0; j < 32; ++j) {
            unsigned code = (words[j / 8] >> (4 * (j % 8))) & 7;
            if (code >= (scale_byte == 253 ? 6u : 4u)) {
                for (int m = 0; m < M; ++m)
                    acc[m] = __uint_as_float(0x7fc00000u);
                return;
            }
        }
    }
    float blk_dot[M];
#pragma unroll
    for (int m = 0; m < M; ++m) blk_dot[m] = 0.0f;

#pragma unroll 1
    for (int w = 0; w < 4; ++w) {
        const uint32_t word = words[w];
        // Unpack 8 E2M1 weights ONCE into registers -> reuse across all M tokens!
        const float2 w0 = ifn_spark_unpack_e2m1x2(static_cast<uint8_t>( word        & 0xFFu));
        const float2 w1 = ifn_spark_unpack_e2m1x2(static_cast<uint8_t>((word >>  8) & 0xFFu));
        const float2 w2 = ifn_spark_unpack_e2m1x2(static_cast<uint8_t>((word >> 16) & 0xFFu));
        const float2 w3 = ifn_spark_unpack_e2m1x2(static_cast<uint8_t>((word >> 24) & 0xFFu));

#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 xa = ifn_spark_ld_nc_f4(X4_base + m * k_quad_stride + 2 * w);
            const float4 xb = ifn_spark_ld_nc_f4(X4_base + m * k_quad_stride + 2 * w + 1);
            blk_dot[m] = fmaf(w0.x, xa.x, blk_dot[m]);
            blk_dot[m] = fmaf(w0.y, xa.y, blk_dot[m]);
            blk_dot[m] = fmaf(w1.x, xa.z, blk_dot[m]);
            blk_dot[m] = fmaf(w1.y, xa.w, blk_dot[m]);
            blk_dot[m] = fmaf(w2.x, xb.x, blk_dot[m]);
            blk_dot[m] = fmaf(w2.y, xb.y, blk_dot[m]);
            blk_dot[m] = fmaf(w3.x, xb.z, blk_dot[m]);
            blk_dot[m] = fmaf(w3.y, xb.w, blk_dot[m]);
        }
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
        acc[m] = fmaf(blk_dot[m], scale, acc[m]);
    }
}

template <int M, int GROUP_SIZE, int THREADS_PER_BLOCK>
__global__ void __launch_bounds__(THREADS_PER_BLOCK, 4) ifn_spark_gemv_mxfp4_ws_f32_kernel(
    const uint8_t* __restrict__ W, // [N, K/2]
    const uint8_t* __restrict__ S, // [N, K/32]
    const float* __restrict__ X,   // [M, K]
    float* __restrict__ Y,         // [M, N]
    int N,
    int K) {

    constexpr int ROWS_PER_BLOCK = THREADS_PER_BLOCK / GROUP_SIZE;
    const int tid = threadIdx.x;
    const int row = blockIdx.x * ROWS_PER_BLOCK + (tid / GROUP_SIZE);
    const int lane = tid % GROUP_SIZE;
    const unsigned active = __ballot_sync(0xffffffffu, row < N);
    if (row >= N) return;

    const int k_half = K >> 1;
    const int k_quad = K >> 2;
    const int k_blocks = K >> 5;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * k_half);
    const uint8_t* s_row = S + static_cast<size_t>(row) * k_blocks;
    const float4* x4 = reinterpret_cast<const float4*>(X);

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < k_blocks; blk += GROUP_SIZE) {
        uint4 w_pack = ifn_spark_ld_nc_u4(w_row + blk);
        uint8_t s_byte = __ldg(s_row + blk);
        ifn_spark_mxfp4_dot32_ws_f32<M>(w_pack, s_byte, x4 + blk * 8, k_quad, acc);
    }

#pragma unroll
    for (int offset = GROUP_SIZE >> 1; offset > 0; offset >>= 1) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] += __shfl_xor_sync(active, acc[m], offset, GROUP_SIZE);
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = acc[m];
            Y[static_cast<size_t>(m) * N + row] = v;
        }
    }
}

} // namespace ifn_cuda
#undef IFN_SPARK_HW_CVT
#endif
