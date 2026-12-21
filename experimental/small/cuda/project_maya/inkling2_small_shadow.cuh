// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Peasant Smith and the Project Maya contributors
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Project Maya 58ad9406b09306780e809c23f8ec70463f398b73, gemm16 in
// src/ik2/ik2_main.cu. Adapted for FP32-only diagnostic comparisons.
// Include inside the Small fixture namespace. Never publish BLAS output.

// One comparison per projection, layer and device on the driver thread.
// This diagnostic intentionally synchronizes. Exclude it from throughput.
template<int K>
static cudaError_t ifn_maya_shadow(const float *w, const float *x, const float *reference,
                                   int layer, int expert, int rows, cudaStream_t stream) {
    static thread_local bool seen[ifn_small_router_layers]{};
    if (seen[layer])
        return cudaSuccess;
    constexpr int C = ifn_small_width;
    const size_t count = size_t(rows) * C;
    const size_t bytes = count * sizeof(float);
    float *result = nullptr;
    IFN_SMALL_CUDA_TRY(cudaMalloc(&result, bytes));
    cublasHandle_t handle{};
    const auto status = [&]() -> cudaError_t {
        if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS)
            return cudaErrorUnknown;
        const float one = 1.f, zero = 0.f;
        if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, C, rows, K, &one,
                         w, CUDA_R_32F, K, x, CUDA_R_32F, K, &zero, result, CUDA_R_32F, C,
                         CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
            return cudaErrorUnknown;
        IFN_SMALL_CUDA_TRY(cudaStreamSynchronize(stream));
        std::unique_ptr<float[]> a(new (std::nothrow) float[count]);
        std::unique_ptr<float[]> b(new (std::nothrow) float[count]);
        if (!a || !b)
            return cudaErrorMemoryAllocation;
        IFN_SMALL_CUDA_TRY(cudaMemcpy(a.get(), reference, bytes, cudaMemcpyDeviceToHost));
        IFN_SMALL_CUDA_TRY(cudaMemcpy(b.get(), result, bytes, cudaMemcpyDeviceToHost));
        size_t different = 0;
        double max_abs = 0, sum = 0, norm = 0;
        for (size_t i = 0; i < count; ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
                return cudaErrorInvalidValue;
            different += std::memcmp(&a[i], &b[i], sizeof(float)) != 0;
            const double d = double(a[i]) - b[i];
            max_abs = std::fmax(max_abs, std::fabs(d));
            sum += d * d;
            norm += double(a[i]) * a[i];
        }
        if (!norm)
            return cudaErrorInvalidValue;
        std::fprintf(stderr, "ifn_shadow,%d,%d,%d,%d,%zu,%zu,%.9g,%.9g\n",
                     layer, expert, K, rows, count, different, max_abs, std::sqrt(sum / norm));
        seen[layer] = true;
        return cudaSuccess;
    }();
    const auto destroyed = handle ? cublasDestroy(handle) : CUBLAS_STATUS_SUCCESS;
    const auto released = cudaFree(result);
    if (status != cudaSuccess)
        return status;
    return destroyed == CUBLAS_STATUS_SUCCESS ? released : cudaErrorUnknown;
}
