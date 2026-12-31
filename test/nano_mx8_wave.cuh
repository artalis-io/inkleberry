/* SPDX-License-Identifier: MIT
 * Adapted by Artalis (2026) from andginja/spark.cu src/kernels_fp8.cuh
 * 8f84f48030416ac967a8b6b0ae47247e3a1d873e. Single-vector MXFP8 GEMV.
 * Further adapted by Artalis for shared activation loads and reusable BF16 writeback.
 * Test-only Artalis wave, load and staging probes.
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
#ifndef IFN_TEST_MX8_WAVE_CUH
#define IFN_TEST_MX8_WAVE_CUH
#include "cuda/ordered_mx.hpp"
#include "ordered_residual.cuh"
#include <cuda_bf16.h>

namespace ifn_cuda {
// Qualification-only read modes. Packed groups occupy 32 contiguous bytes.
// A 16-byte-aligned view may start halfway through a 32-byte sector.
static __device__ __forceinline__ void ifn_mxfp8_load(const uint4 *p, uint4 &a, uint4 &b) {
#if defined(IFN_MX8_NC8) && __CUDA_ARCH__ >= 1200
    if (!(reinterpret_cast<uintptr_t>(p) & 31)) {
        asm("ld.global.nc.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w),
              "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w) : "l"(p) : "memory");
        return;
    }
#endif
#if defined(IFN_MX8_NC4) || defined(IFN_MX8_NC8)
    asm("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "l"(p) : "memory");
    asm("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w) : "l"(p + 1) : "memory");
#else
    a = p[0];
    b = p[1];
#endif
}

// Stage before any partial CTA returns. Pad each group by one vector
// so consecutive lanes visit different shared-memory banks.
static __device__ __forceinline__ const float4 *ifn_mxfp8_stage(const float4 *x, size_t groups) {
#ifdef IFN_MX8_SHARED
    __shared__ float4 tile[128 * 9];
    if (groups == 96 || groups == 128) {
        for (unsigned i = threadIdx.x; i < groups * 8; i += blockDim.x)
            tile[i + i / 8] = x[i];
        __syncthreads();
        return tile;
    }
#endif
    return x;
}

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
            ifn_mxfp8_load(weights + 2 * index, lo[r], hi[r]);
            const unsigned power = scales[index];
            scale[r] = power == 255 ? __uint_as_float(0x7fc00000u)
                                    : __uint_as_float(power ? power << 23 : 0x00400000u);
        }
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
#ifdef IFN_MX8_SHARED
            const float4 x = input[g * ((groups == 96 || groups == 128) ? 9 : 8) + j];
#else
            const float4 x = input[g * 8 + j];
#endif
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
    input = ifn_mxfp8_stage(input, groups);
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
// Broadcast lane zero's rounded columns to the three residual streams.
static __global__ void ifn_mxfp8_write(const uint4 *weights, const uint8_t *scales,
                                          const float4 *input, size_t groups, float *projection,
                                          const float *rows, const float *extra,
                                          const float *factors,
#ifdef IFN_FINITE_WRITE_CONTROL
                                          unsigned *invalid,
#endif
                                          float *out) {
    unsigned lane = threadIdx.x % 32, first = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * IFN_MX8_ROWS;
    input = ifn_mxfp8_stage(input, groups);
    float acc[IFN_MX8_ROWS] = {};
    ifn_mxfp8_dot<IFN_MX8_ROWS>(weights, scales, input, first, groups, acc);
    unsigned i = first + lane % IFN_MX8_ROWS, j = lane / IFN_MX8_ROWS;
    float value = __shfl_sync(0xffffffffu, acc[0], 0);
#pragma unroll
    for (unsigned r = 1; r < IFN_MX8_ROWS; ++r) {
        float v = __shfl_sync(0xffffffffu, acc[r], 0);
        if (lane % IFN_MX8_ROWS == r)
            value = v;
    }
    if (lane < IFN_MX8_ROWS)
        projection[i] = value;
    if (j < 3) {
        float update = value + (extra ? extra[i] : 0);
        unsigned k = j * 3072 + i;
        out[k] = ifn_row_round(__fmaf_rn(factors[2*j], update, rows[k] * factors[2*j+1]));
#ifdef IFN_FINITE_WRITE_CONTROL
        if (invalid && !isfinite(out[k]))
            atomicOr(invalid, 1u);
#endif
    }
}

// Block boundaries coincide with matrix boundaries. Keep the existing paired
// reduction and BF16 store for each warp, including the two smaller matrices.
static __global__ void ifn_mxfp8_triplet(ifn_mxfp8_projection a, ifn_mxfp8_projection b,
                                         ifn_mxfp8_projection c, const float4 *input,
                                         size_t groups) {
    size_t first = (size_t)blockIdx.x * (IFN_MX8_THREADS / 32 * IFN_MX8_ROWS) + threadIdx.x / 32 * IFN_MX8_ROWS;
    input = ifn_mxfp8_stage(input, groups);
    if (first >= a.rows) {
        first -= a.rows;
        a = b;
        if (first >= b.rows) {
            first -= b.rows;
            a = c;
        }
    }
    float acc[IFN_MX8_ROWS] = {};
    ifn_mxfp8_dot<IFN_MX8_ROWS>(reinterpret_cast<const uint4 *>(a.packed), a.packed + a.rows * groups * 32,
                     input, first, groups, acc);
    if (!(threadIdx.x & 31)) {
#pragma unroll
        for (unsigned r = 0; r < IFN_MX8_ROWS; ++r)
            a.output[first + r] = acc[r];
    }
}
} // namespace ifn_cuda
#endif
