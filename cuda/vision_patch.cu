/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * New vision-only operations. Retained text kernels are not included or edited.
 * BF16 boundaries follow the pinned eager reference; compile without fast math. */
#include "vision_patch_types.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>

__global__ void ifn_vision_pack_kernel(const float *pixels, __nv_bfloat16 *packed, size_t count) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    size_t patch = i / 1200, k = i % 1200;
    size_t y = k / 60, x = (k / 3) % 20, channel = k % 3;
    size_t cell = patch / 4, quadrant = patch % 4;
    size_t pixel =
        ((cell * 40 + (quadrant / 2) * 20 + y) * 40 + (quadrant % 2) * 20 + x) * 3 + channel;
    packed[i] = __float2bfloat16_rn(pixels[pixel]);
}

__global__ void ifn_vision_position_kernel(ifn_cuda_vision_patch io, size_t count) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    size_t position = i / 1024, channel = i % 1024;
    auto out = static_cast<__nv_bfloat16 *>(io.embeddings);
    if (!position) {
        float a = __bfloat162float(static_cast<const __nv_bfloat16 *>(io.class_weight)[channel]);
        float b =
            __bfloat162float(static_cast<const __nv_bfloat16 *>(io.class_position_weight)[channel]);
        out[i] = __float2bfloat16_rn(a + b);
        return;
    }
    size_t patch = position - 1, cell = patch / 4, quadrant = patch % 4;
    size_t row = (cell / io.cols) * 2 + quadrant / 2;
    size_t col = (cell % io.cols) * 2 + quadrant % 2;
    float sy = ((float)row + 0.5f) * 32.0f / (float)(io.rows * 2) - 0.5f;
    float sx = ((float)col + 0.5f) * 32.0f / (float)(io.cols * 2) - 0.5f;
    int y = (int)floorf(sy), x = (int)floorf(sx);
    float dy = sy - (float)y, dx = sx - (float)x;
    auto table = static_cast<const __nv_bfloat16 *>(io.position_weight);
    float sum = 0.0f;
    for (int j = 0; j < 2; ++j) {
        for (int k = 0; k < 2; ++k) {
            int yy = max(0, min(31, y + j)), xx = max(0, min(31, x + k));
            float w = (j ? dy : 1.0f - dy) * (k ? dx : 1.0f - dx);
            sum += __bfloat162float(table[((size_t)yy * 32 + xx) * 1024 + channel]) * w;
        }
    }
    float pos = __bfloat162float(__float2bfloat16_rn(sum));
    float projection =
        __bfloat162float(static_cast<const __nv_bfloat16 *>(io.projected)[patch * 1024 + channel]);
    out[i] = __float2bfloat16_rn(projection + pos);
}

__global__ void ifn_vision_norm_kernel(ifn_cuda_vision_patch io) {
    size_t row = blockIdx.x;
    unsigned t = threadIdx.x;
    __shared__ float sums[256];
    auto x = static_cast<const __nv_bfloat16 *>(io.embeddings) + row * 1024;
    float total = 0.0f;
    for (unsigned c = t; c < 1024; c += 256)
        total += __bfloat162float(x[c]);
    sums[t] = total;
    __syncthreads();
    for (unsigned step = 128; step; step >>= 1) {
        if (t < step)
            sums[t] += sums[t + step];
        __syncthreads();
    }
    float mean = sums[0] / 1024.0f;
    __syncthreads();
    total = 0.0f;
    for (unsigned c = t; c < 1024; c += 256) {
        float d = __bfloat162float(x[c]) - mean;
        total += d * d;
    }
    sums[t] = total;
    __syncthreads();
    for (unsigned step = 128; step; step >>= 1) {
        if (t < step)
            sums[t] += sums[t + step];
        __syncthreads();
    }
    float inv = 1.0f / sqrtf(sums[0] / 1024.0f + 1.0e-5f);
    auto w = static_cast<const __nv_bfloat16 *>(io.norm_weight);
    auto b = static_cast<const __nv_bfloat16 *>(io.norm_bias);
    auto out = static_cast<__nv_bfloat16 *>(io.normalized) + row * 1024;
    for (unsigned c = t; c < 1024; c += 256) {
        float v = (__bfloat162float(x[c]) - mean) * inv;
        v = v * __bfloat162float(w[c]) + __bfloat162float(b[c]);
        out[c] = __float2bfloat16_rn(v);
    }
}

extern "C" int32_t ifn_vision_patch_stage(int32_t stage, const ifn_cuda_vision_patch *p, void *blas,
                                          void *raw_stream) {
    if (!p || p->rows <= 0 || p->cols <= 0 || stage < 0 || stage > 3)
        return 1;
    size_t patches = (size_t)p->rows * p->cols * 4;
    if (patches > (size_t)INT32_MAX / 1200)
        return 1;
    cudaStream_t stream = static_cast<cudaStream_t>(raw_stream);
    if (stage == 0) {
        size_t n = patches * 1200;
        ifn_vision_pack_kernel<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(
            p->pixels, static_cast<__nv_bfloat16 *>(p->packed), n);
    } else if (stage == 1) {
        float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t s = cublasGemmEx(
            static_cast<cublasHandle_t>(blas), CUBLAS_OP_T, CUBLAS_OP_N, 1024, (int)patches, 1200,
            &alpha, p->patch_weight, CUDA_R_16BF, 1200, p->packed, CUDA_R_16BF, 1200, &beta,
            p->projected, CUDA_R_16BF, 1024, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        return s == CUBLAS_STATUS_SUCCESS ? 0 : 10000 + (int)s;
    } else if (stage == 2) {
        size_t n = (patches + 1) * 1024;
        ifn_vision_position_kernel<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(*p, n);
    } else {
        ifn_vision_norm_kernel<<<(unsigned)(patches + 1), 256, 0, stream>>>(*p);
    }
    return (int32_t)cudaGetLastError();
}
