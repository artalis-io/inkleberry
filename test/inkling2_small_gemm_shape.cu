// SPDX-License-Identifier: Apache-2.0
// Standalone diagnostic for cuBLAS shape-dependent expert reductions.
// Each token has two consecutive columns (main and residual operand).
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#include <cstring>
#ifdef IFN_SMALL_FIXED_GEMM
#include "../experimental/small/cuda/inkling2_small_fixed_gemm.cuh"
#endif

#define IFN_CHECK(expr) do { if ((expr) != 0) { std::fprintf(stderr, "Failed: %s\n", #expr); return 1; } } while (0)

int main() {
    constexpr int width = 4608, tokens = 2048, limbs = 2;
    __half *weights = nullptr, *inputs = nullptr;
    float *output = nullptr;
    IFN_CHECK(cudaMalloc(&weights, width * width * sizeof(__half)));
    IFN_CHECK(cudaMalloc(&inputs, width * tokens * limbs * sizeof(__half)));
    IFN_CHECK(cudaMalloc(&output, width * tokens * limbs * sizeof(float)));
    unsigned seed = 42;
    for (auto *dst : {weights, inputs}) {
        std::vector<__half> data(width * (dst == weights ? width : tokens * limbs));
        for (auto &v : data) {
            seed = 1664525u * seed + 1013904223u;
            v = float(int(seed >> 16) - 32768) / 32768.f;
        }
        IFN_CHECK(cudaMemcpy(dst, data.data(), data.size() * sizeof(__half), cudaMemcpyHostToDevice));
    }
    const float one = 1, zero = 0;
    for (bool restricted : {false, true}) {
        cublasHandle_t handle;
        IFN_CHECK(cublasCreate(&handle));
        if (restricted)
            IFN_CHECK(cublasSetWorkspace(handle, nullptr, 0));
        for (int k : {width, width / 2}) {
            std::vector<float> prior(width * limbs), current(prior.size());
            int transitions = 0, last = 0;
            for (int n = 1; n <= tokens; ++n) {
                IFN_CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, width, n * limbs, k,
                                       &one, weights, CUDA_R_16F, k, inputs, CUDA_R_16F, k, &zero,
                                       output, CUDA_R_32F, width, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                IFN_CHECK(cudaMemcpy(current.data(), output, current.size() * sizeof(float),
                                     cudaMemcpyDeviceToHost));
                float peak = 0;
                for (size_t j = 0; j < prior.size(); ++j) {
                    if (!std::isfinite(current[j]))
                        return 2;
                    peak = std::max(peak, std::fabs(current[j] - prior[j]));
                }
                if (n > 1 && peak != 0) {
                    ++transitions;
                    last = n;
                    std::printf("workspace=%s k=%d rows=%d first_row_max_abs=%.9g\n",
                                restricted ? "zero" : "default", k, n, peak);
                }
                prior.swap(current);
            }
            std::printf("summary workspace=%s k=%d changes=%d last=%d\n",
                        restricted ? "zero" : "default", k, transitions, last);
        }
        IFN_CHECK(cublasDestroy(handle));
    }
#ifdef IFN_SMALL_FIXED_GEMM
    cublasLtHandle_t handle;
    IFN_CHECK(cublasLtCreate(&handle));
    for (int k : {width, width / 2}) {
        ifn_small_fixed_gemm plan;
        IFN_CHECK(!plan.prepare(handle, width, k));
        std::vector<float> full(width * tokens * limbs), prefix(full.size());
        for (int n = tokens; n >= 1; --n) {
            IFN_CHECK(!plan.run(handle, n * limbs, weights, inputs, output, nullptr));
            const size_t bytes = n * limbs * width * sizeof(float);
            IFN_CHECK(cudaMemcpy(prefix.data(), output, bytes, cudaMemcpyDeviceToHost));
            if (n == tokens) {
                full.swap(prefix);
                for (float v : full)
                    if (!std::isfinite(v))
                        return 2;
            } else if (std::memcmp(prefix.data(), full.data(), bytes)) {
                std::fprintf(stderr, "Fixed reduction changed at k=%d rows=%d\n", k, n);
                return 3;
            }
        }
        std::printf("summary fixed k=%d algorithm=%d matched=%d\n", k, plan.id, tokens - 1);
    }
    IFN_CHECK(cublasLtDestroy(handle));
#endif
    IFN_CHECK(cudaFree(weights));
    IFN_CHECK(cudaFree(inputs));
    IFN_CHECK(cudaFree(output));
}
