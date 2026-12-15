/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Private Small numerical experiment. Preserve the checkpoint BF16 matrix.
 * Compare direct rounded BF16 operands against split residual products. */
#include <cublas_v2.h>

namespace {
#ifdef IFN_SMALL_DENSE_DIRECT
#ifdef IFN_SMALL_DENSE_K8
#error "Choose one dense prompt profile"
#endif
constexpr int ifn_dense_parts = 1;

struct ifn_small_dense_tc {
    __nv_bfloat16 operands[IFN_SMALL_ATTENTION_ROWS * 6144];
};

__global__ void ifn_dense_round(const float *input, __nv_bfloat16 *packed, int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size)
        packed[i] = __float2bfloat16_rn(input[i]);
}
#else
// Short independent accumulation chains reduce tensor-core truncation.
#ifdef IFN_SMALL_DENSE_K8
constexpr int ifn_dense_parts = 8;
#else
constexpr int ifn_dense_parts = 32;
#endif

struct ifn_small_dense_tc {
    static constexpr int elements = IFN_SMALL_ATTENTION_ROWS * 6144;
    __nv_bfloat16 operands[3 * elements];
    // Bound the partial sums to the control's largest 128-row output.
    // Wide K, V and relative projections still fit in a single pass.
    static constexpr int output_limit = elements < 128 * 6144 ? elements : 128 * 6144;
    float products[3 * output_limit * ifn_dense_parts];
};

__global__ void ifn_dense_split(const float *input, __nv_bfloat16 *packed, int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        float residual = input[i];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const auto part = __float2bfloat16_rz(residual);
            packed[j * size + i] = part;
            residual -= __bfloat162float(part);
        }
    }
}

__global__ void ifn_dense_join(const float *products, float *output, int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size)
        return;
    float sums[ifn_dense_parts];
#pragma unroll
    for (int j = 0; j < ifn_dense_parts; ++j) {
        const auto *p = products + i + j * 3 * size;
        sums[j] = p[0] + (p[size] + p[2 * size]);
    }
#pragma unroll
    for (int step = ifn_dense_parts / 2; step; step /= 2) {
#pragma unroll
        for (int j = 0; j < step; ++j)
            sums[j] += sums[j + step];
    }
    output[i] = sums[0];
}
#endif

cudaError_t ifn_dense_product(cublasHandle_t blas, cudaStream_t stream, ifn_small_dense_tc *work,
                             const __nv_bfloat16 *weights, const float *input, float *out,
                             int rows, int cols, int count) {
    if (count < 1 || count > IFN_SMALL_ATTENTION_ROWS || rows <= 0 || cols <= 0 ||
        rows > 6144 || cols > 6144 || cols % ifn_dense_parts)
        return cudaErrorInvalidValue;
    const float one = 1.f, zero = 0.f;
#ifdef IFN_SMALL_DENSE_DIRECT
    const int n = count * cols;
    ifn_dense_round<<<(n + 255) / 256, 256, 0, stream>>>(input, work->operands, n);
    const auto status = cudaGetLastError();
    if (status)
        return status;
    return cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, count, cols,
                        &one, weights, CUDA_R_16BF, cols, work->operands, CUDA_R_16BF, cols,
                        &zero, out, CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)
        == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown;
#else
    const int step = count * rows > ifn_small_dense_tc::output_limit ? 128 : count;
    for (int i = 0; i < count; i += step) {
        const int batch = count - i < step ? count - i : step;
        const int n = batch * cols, m = batch * rows;
        ifn_dense_split<<<(n + 255) / 256, 256, 0, stream>>>(input + i * cols, work->operands, n);
        cudaError_t status = cudaGetLastError();
        if (status)
            return status;
        const int chunk = cols / ifn_dense_parts;
        if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, 3 * batch, chunk,
                                      &one, weights, CUDA_R_16BF, cols, chunk,
                                      work->operands, CUDA_R_16BF, cols, chunk,
                                      &zero, work->products, CUDA_R_32F, rows, 3 * m,
                                      ifn_dense_parts, CUBLAS_COMPUTE_32F,
                                      CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            return cudaErrorUnknown;
        ifn_dense_join<<<(m + 255) / 256, 256, 0, stream>>>(work->products, out + i * rows, m);
        status = cudaGetLastError();
        if (status)
            return status;
    }
    return cudaSuccess;
#endif
}
} // namespace
