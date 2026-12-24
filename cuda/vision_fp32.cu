/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Explicit FP32 vision profile. Original BF16 weights are lifted exactly once;
 * activations remain FP32 through final features. TF32/fast math are forbidden.
 * Separate entry points preserve the frozen BF16 operators and text kernels. */
/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * New vision-only operations. Retained text kernels are not included or edited.
 * FP32 boundaries follow the pinned eager reference; compile without fast math. */
#include "vision_patch_types.hpp"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>

__global__ void ifn_vision_fp32_pack_kernel(const float *pixels, float *packed, size_t count) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    size_t patch = i / 1200, k = i % 1200;
    size_t y = k / 60, x = (k / 3) % 20, channel = k % 3;
    size_t cell = patch / 4, quadrant = patch % 4;
    size_t pixel =
        ((cell * 40 + (quadrant / 2) * 20 + y) * 40 + (quadrant % 2) * 20 + x) * 3 + channel;
    packed[i] = float(pixels[pixel]);
}

__global__ void ifn_vision_fp32_position_kernel(ifn_cuda_vision_patch io, size_t count) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    size_t position = i / 1024, channel = i % 1024;
    auto out = static_cast<float *>(io.embeddings);
    if (!position) {
        float a = float(static_cast<const float *>(io.class_weight)[channel]);
        float b =
            float(static_cast<const float *>(io.class_position_weight)[channel]);
        out[i] = float(a + b);
        return;
    }
    size_t patch = position - 1, cell = patch / 4, quadrant = patch % 4;
    size_t row = (cell / io.cols) * 2 + quadrant / 2;
    size_t col = (cell % io.cols) * 2 + quadrant % 2;
    float sy = ((float)row + 0.5f) * 32.0f / (float)(io.rows * 2) - 0.5f;
    float sx = ((float)col + 0.5f) * 32.0f / (float)(io.cols * 2) - 0.5f;
    int y = (int)floorf(sy), x = (int)floorf(sx);
    float dy = sy - (float)y, dx = sx - (float)x;
    auto table = static_cast<const float *>(io.position_weight);
    float sum = 0.0f;
    for (int j = 0; j < 2; ++j) {
        for (int k = 0; k < 2; ++k) {
            int yy = max(0, min(31, y + j)), xx = max(0, min(31, x + k));
            float w = (j ? dy : 1.0f - dy) * (k ? dx : 1.0f - dx);
            sum += float(table[((size_t)yy * 32 + xx) * 1024 + channel]) * w;
        }
    }
    float pos = float(float(sum));
    float projection =
        float(static_cast<const float *>(io.projected)[patch * 1024 + channel]);
    out[i] = float(projection + pos);
}

__global__ void ifn_vision_fp32_norm_kernel(ifn_cuda_vision_patch io) {
    size_t row = blockIdx.x;
    unsigned t = threadIdx.x;
    __shared__ float sums[256];
    auto x = static_cast<const float *>(io.embeddings) + row * 1024;
    float total = 0.0f;
    for (unsigned c = t; c < 1024; c += 256)
        total += float(x[c]);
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
        float d = float(x[c]) - mean;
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
    auto w = static_cast<const float *>(io.norm_weight);
    auto b = static_cast<const float *>(io.norm_bias);
    auto out = static_cast<float *>(io.normalized) + row * 1024;
    for (unsigned c = t; c < 1024; c += 256) {
        float v = (float(x[c]) - mean) * inv;
        v = v * float(w[c]) + float(b[c]);
        out[c] = float(v);
    }
}

extern "C" int32_t ifn_vision_fp32_patch_stage(int32_t stage, const ifn_cuda_vision_patch *p, void *blas,
                                          void *raw_stream) {
    if (!p || p->rows <= 0 || p->cols <= 0 || stage < 0 || stage > 3)
        return 1;
    size_t patches = (size_t)p->rows * p->cols * 4;
    if (patches > (size_t)INT32_MAX / 1200)
        return 1;
    cudaStream_t stream = static_cast<cudaStream_t>(raw_stream);
    if (stage == 0) {
        size_t n = patches * 1200;
        ifn_vision_fp32_pack_kernel<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(
            p->pixels, static_cast<float *>(p->packed), n);
    } else if (stage == 1) {
        float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t s = cublasGemmEx(
            static_cast<cublasHandle_t>(blas), CUBLAS_OP_T, CUBLAS_OP_N, 1024, (int)patches, 1200,
            &alpha, p->patch_weight, CUDA_R_32F, 1200, p->packed, CUDA_R_32F, 1200, &beta,
            p->projected, CUDA_R_32F, 1024, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT);
        return s == CUBLAS_STATUS_SUCCESS ? 0 : 10000 + (int)s;
    } else if (stage == 2) {
        size_t n = (patches + 1) * 1024;
        ifn_vision_fp32_position_kernel<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(*p, n);
    } else {
        ifn_vision_fp32_norm_kernel<<<(unsigned)(patches + 1), 256, 0, stream>>>(*p);
    }
    return (int32_t)cudaGetLastError();
}

/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * New vision-only operators. No retained text mathematics included/edited.
 * FP32 storage and accumulation; no fast math. */
#include "vision_block_types.hpp"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>

__global__ void ifn_vision_fp32_block_bias_kernel(const float *x, const float *bias,
                                             float *out, size_t count, int width) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        out[i] = float(x[i] + float(bias[i % width]));
}

__global__ void ifn_vision_fp32_block_rope_kernel(ifn_cuda_vision_block io, size_t count) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    size_t token = i / 1024, c = i % 1024, pair = (c % 64) / 2;
    size_t row = 0, col = 0;
    if (token) {
        size_t patch = token - 1, cell = patch / 4, quadrant = patch % 4;
        row = (cell / io.cols) * 2 + quadrant / 2 + 1;
        col = (cell % io.cols) * 2 + quadrant % 2 + 1;
    }
    float angle = (float)(pair < 16 ? col : row) * io.inverse_frequencies[pair % 16];
    float cosine = cosf(angle), sine = sinf(angle);
    for (int j = 0; j < 2; ++j) {
        auto x = static_cast<const float *>(io.buffers[j ? IFN_VB_K : IFN_VB_Q]);
        auto out =
            static_cast<float *>(io.buffers[j ? IFN_VB_K_ROTATED : IFN_VB_Q_ROTATED]);
        size_t other = (i & 1) ? i - 1 : i + 1;
        float rotated = float(x[other]) * ((i & 1) ? 1.0f : -1.0f);
        float a = float(x[i]) * cosine;
        float b = rotated * sine;
        out[i] = float(a + b);
    }
}

__global__ void ifn_vision_fp32_block_softmax_kernel(const float *scores,
                                                float *probability, int positions) {
    unsigned t = threadIdx.x;
    size_t row = blockIdx.x;
    __shared__ float sums[256];
    float largest = -INFINITY;
    for (int j = t; j < positions; j += 256) {
        float value = float(
            float(float(scores[row * positions + j]) * 0.125f));
        largest = fmaxf(largest, value);
    }
    sums[t] = largest;
    __syncthreads();
    for (unsigned step = 128; step; step >>= 1) {
        if (t < step)
            sums[t] = fmaxf(sums[t], sums[t + step]);
        __syncthreads();
    }
    largest = sums[0];
    __syncthreads();
    float total = 0.0f;
    for (int j = t; j < positions; j += 256) {
        float value = float(
            float(float(scores[row * positions + j]) * 0.125f));
        total += expf(value - largest);
    }
    sums[t] = total;
    __syncthreads();
    for (unsigned step = 128; step; step >>= 1) {
        if (t < step)
            sums[t] += sums[t + step];
        __syncthreads();
    }
    total = sums[0];
    for (int j = t; j < positions; j += 256) {
        float value = float(
            float(float(scores[row * positions + j]) * 0.125f));
        probability[row * positions + j] = float(expf(value - largest) / total);
    }
}

__global__ void ifn_vision_fp32_block_residual_kernel(const float *residual,
                                                 const float *x, const float *scale,
                                                 float *out, size_t count) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float scaled = float(
            float(float(x[i]) * float(scale[i % 1024])));
        out[i] = float(float(residual[i]) + scaled);
    }
}

__global__ void ifn_vision_fp32_block_gelu_kernel(const float *x, float *out,
                                             size_t count) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float value = float(x[i]);
        float c = erff(value * 0.7071067811865475244f);
        out[i] = float((0.5f * value) * (1.0f + c));
    }
}

static int32_t ifn_vision_fp32_block_linear(const ifn_cuda_vision_block *p, void *blas, void *stream,
                                       int input, int output, int weight, int bias, int in_width,
                                       int out_width, int positions) {
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t status =
        cublasGemmEx(static_cast<cublasHandle_t>(blas), CUBLAS_OP_T, CUBLAS_OP_N, out_width,
                     positions, in_width, &alpha, p->weights[weight], CUDA_R_32F, in_width,
                     p->buffers[input], CUDA_R_32F, in_width, &beta, p->buffers[IFN_VB_WORK_F32],
                     CUDA_R_32F, out_width, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT);
    if (status != CUBLAS_STATUS_SUCCESS)
        return 10000 + (int)status;
    size_t count = (size_t)positions * out_width;
    ifn_vision_fp32_block_bias_kernel<<<(unsigned)((count + 255) / 256), 256, 0,
                                   static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float *>(p->buffers[IFN_VB_WORK_F32]),
        static_cast<const float *>(p->weights[bias]),
        static_cast<float *>(p->buffers[output]), count, out_width);
    return (int32_t)cudaGetLastError();
}

extern "C" int32_t ifn_vision_fp32_block_stage(int32_t stage, const ifn_cuda_vision_block *p, void *blas,
                                          void *raw_stream, int32_t head, int32_t first,
                                          int32_t count) {
    if (!p || p->rows <= 0 || p->cols <= 0)
        return 1;
    size_t n = (size_t)p->rows * p->cols * 4 + 1;
    if (n > (size_t)INT32_MAX / 4096)
        return 1;
    int positions = (int)n;
    size_t hidden = n * 1024;
    cudaStream_t stream = static_cast<cudaStream_t>(raw_stream);
    switch (stage) {
    case IFN_VB_PROJECT_Q:
        return ifn_vision_fp32_block_linear(p, blas, raw_stream, IFN_VB_NORM1, IFN_VB_Q, IFN_VB_Q_W,
                                       IFN_VB_Q_B, 1024, 1024, positions);
    case IFN_VB_PROJECT_K:
        return ifn_vision_fp32_block_linear(p, blas, raw_stream, IFN_VB_NORM1, IFN_VB_K, IFN_VB_K_W,
                                       IFN_VB_K_B, 1024, 1024, positions);
    case IFN_VB_PROJECT_V:
        return ifn_vision_fp32_block_linear(p, blas, raw_stream, IFN_VB_NORM1, IFN_VB_V, IFN_VB_V_W,
                                       IFN_VB_V_B, 1024, 1024, positions);
    case IFN_VB_ROTATE:
        ifn_vision_fp32_block_rope_kernel<<<(unsigned)((hidden + 255) / 256), 256, 0, stream>>>(*p,
                                                                                           hidden);
        break;
    case IFN_VB_ATTEND: {
        if (head < 0 || head >= 16 || first < 0 || count <= 0 || count > p->tile_rows ||
            first > positions - count)
            return 1;
        auto q = static_cast<const float *>(p->buffers[IFN_VB_Q_ROTATED]) + head * 64 +
                 (size_t)first * 1024;
        auto k = static_cast<const float *>(p->buffers[IFN_VB_K_ROTATED]) + head * 64;
        auto v = static_cast<const float *>(p->buffers[IFN_VB_V]) + head * 64;
        auto out = static_cast<float *>(p->buffers[IFN_VB_CONTEXT]) + head * 64 +
                   (size_t)first * 1024;
        float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t status = cublasGemmEx(
            static_cast<cublasHandle_t>(blas), CUBLAS_OP_T, CUBLAS_OP_N, positions, count, 64,
            &alpha, k, CUDA_R_32F, 1024, q, CUDA_R_32F, 1024, &beta, p->buffers[IFN_VB_SCORES],
            CUDA_R_32F, positions, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT);
        if (status != CUBLAS_STATUS_SUCCESS)
            return 10000 + (int)status;
        ifn_vision_fp32_block_softmax_kernel<<<count, 256, 0, stream>>>(
            static_cast<const float *>(p->buffers[IFN_VB_SCORES]),
            static_cast<float *>(p->buffers[IFN_VB_PROBABILITIES]), positions);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess)
            return (int)e;
        status = cublasGemmEx(static_cast<cublasHandle_t>(blas), CUBLAS_OP_N, CUBLAS_OP_N, 64,
                              count, positions, &alpha, v, CUDA_R_32F, 1024,
                              p->buffers[IFN_VB_PROBABILITIES], CUDA_R_32F, positions, &beta, out,
                              CUDA_R_32F, 1024, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT);
        return status == CUBLAS_STATUS_SUCCESS ? 0 : 10000 + (int)status;
    }
    case IFN_VB_PROJECT_OUT:
        return ifn_vision_fp32_block_linear(p, blas, raw_stream, IFN_VB_CONTEXT, IFN_VB_PROJECTED,
                                       IFN_VB_O_W, IFN_VB_O_B, 1024, 1024, positions);
    case IFN_VB_ADD_ATTENTION:
        ifn_vision_fp32_block_residual_kernel<<<(unsigned)((hidden + 255) / 256), 256, 0, stream>>>(
            static_cast<const float *>(p->buffers[IFN_VB_INPUT]),
            static_cast<const float *>(p->buffers[IFN_VB_PROJECTED]),
            static_cast<const float *>(p->weights[IFN_VB_SCALE1]),
            static_cast<float *>(p->buffers[IFN_VB_RESIDUAL]), hidden);
        break;
    case IFN_VB_PROJECT_UP:
        return ifn_vision_fp32_block_linear(p, blas, raw_stream, IFN_VB_NORM2, IFN_VB_UP, IFN_VB_UP_W,
                                       IFN_VB_UP_B, 1024, 4096, positions);
    case IFN_VB_GELU:
        ifn_vision_fp32_block_gelu_kernel<<<(unsigned)((n * 4096 + 255) / 256), 256, 0, stream>>>(
            static_cast<const float *>(p->buffers[IFN_VB_UP]),
            static_cast<float *>(p->buffers[IFN_VB_ACTIVATED]), n * 4096);
        break;
    case IFN_VB_PROJECT_DOWN:
        return ifn_vision_fp32_block_linear(p, blas, raw_stream, IFN_VB_ACTIVATED, IFN_VB_DOWN,
                                       IFN_VB_DOWN_W, IFN_VB_DOWN_B, 4096, 1024, positions);
    case IFN_VB_ADD_MLP:
        ifn_vision_fp32_block_residual_kernel<<<(unsigned)((hidden + 255) / 256), 256, 0, stream>>>(
            static_cast<const float *>(p->buffers[IFN_VB_RESIDUAL]),
            static_cast<const float *>(p->buffers[IFN_VB_DOWN]),
            static_cast<const float *>(p->weights[IFN_VB_SCALE2]),
            static_cast<float *>(p->buffers[IFN_VB_OUTPUT]), hidden);
        break;
    default:
        return 1;
    }
    return (int32_t)cudaGetLastError();
}

/* Single-image merger: its caller supplies the class-skipping contiguous view.
 * These bias-free FP32 projections reuse the original exact GELU kernel above. */
extern "C" int32_t ifn_vision_fp32_projector_stage(int32_t stage, const ifn_cuda_vision_projector *p,
                                              void *blas, void *raw_stream) {
    // S-V1: validate the projector dimensions before launch.
    if (!p || p->tokens <= 0 || p->tokens > INT32_MAX / 4096 ||
        (p->output_width != IFN_VISION_MINI_WIDTH &&
         (p->output_width != IFN_VISION_SMALL_WIDTH || p->tokens > IFN_VISION_SMALL_MAX_CELLS)))
        return 1;
    if (stage == 1) {
        size_t count = (size_t)p->tokens * 4096;
        ifn_vision_fp32_block_gelu_kernel<<<(unsigned)((count + 255) / 256), 256, 0,
                                       static_cast<cudaStream_t>(raw_stream)>>>(
            static_cast<const float *>(p->hidden),
            static_cast<float *>(p->activated), count);
        return (int32_t)cudaGetLastError();
    }
    if (stage != 0 && stage != 2)
        return 1;
    float alpha = 1.0f, beta = 0.0f;
    int width = stage == 0 ? 4096 : p->output_width;
    cublasStatus_t status =
        cublasGemmEx(static_cast<cublasHandle_t>(blas), CUBLAS_OP_T, CUBLAS_OP_N, width, p->tokens,
                     4096, &alpha, stage == 0 ? p->in_weight : p->out_weight, CUDA_R_32F, 4096,
                     stage == 0 ? p->input : p->activated, CUDA_R_32F, 4096, &beta,
                     stage == 0 ? p->hidden : p->output, CUDA_R_32F, width, CUBLAS_COMPUTE_32F_PEDANTIC,
                     CUBLAS_GEMM_DEFAULT);
    return status == CUBLAS_STATUS_SUCCESS ? 0 : 10000 + (int32_t)status;
}
