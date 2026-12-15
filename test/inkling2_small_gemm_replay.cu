// SPDX-License-Identifier: Apache-2.0
// Diagnostic only. Replay a histogram of real single-component expert
// group sizes with synthetic weights, without touching either model.
#include <cuda_fp16.h>
#include "inkling2_small_fixed_gemm.cuh"
#include <cstdio>
#include <cstring>
#include <vector>

#define IFN_CHECK(expr) do { if ((expr) != 0) { std::fprintf(stderr, "Failed: %s\n", #expr); return 1; } } while (0)

namespace {
constexpr int ifn_width = 4608, ifn_rows = 16384;

__global__ void ifn_compare(const float *ref, const float *out, int size, int *failed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size && (!isfinite(out[i]) || __float_as_uint(out[i]) != __float_as_uint(ref[i])))
        atomicExch(failed, 1);
}

struct ifn_shape {
    int rows, groups;
};
} // namespace

int main(int argc, char **argv) {
    const bool check = argc == 2 && std::strcmp(argv[1], "--check") == 0;
    if (argc != 1 && !check)
        return 2;
    std::vector<ifn_shape> shapes;
    ifn_shape shape{};
    int last = 0, rc;
    long long total = 0;
    while ((rc = std::scanf("%d%d", &shape.rows, &shape.groups)) == 2) {
        if (shape.rows <= last || shape.rows > ifn_rows || shape.groups < 1 ||
            (total += (long long)shape.rows * shape.groups) > 32768 * 48 * 8)
            return 2;
        last = shape.rows;
        shapes.push_back(shape);
    }
    if (rc != EOF || shapes.empty() || !total || total % (48 * 8))
        return 2;
    std::printf("shapes=%zu picks=%lld\n", shapes.size(), total);

    __half *weights = nullptr, *inputs = nullptr;
    float *output = nullptr, *ref = nullptr;
    int *failed = nullptr;
    IFN_CHECK(cudaMalloc(&weights, ifn_width * ifn_width * sizeof(__half)));
    IFN_CHECK(cudaMalloc(&inputs, ifn_width * ifn_rows * sizeof(__half)));
    IFN_CHECK(cudaMalloc(&output, ifn_width * ifn_rows * sizeof(float)));
    IFN_CHECK(cudaMalloc(&ref, ifn_width * ifn_rows * sizeof(float)));
    IFN_CHECK(cudaMalloc(&failed, sizeof(int)));
    unsigned seed = 8543;
    for (auto *dst : {weights, inputs}) {
        std::vector<__half> data(ifn_width * (dst == weights ? ifn_width : ifn_rows));
        for (auto &v : data) {
            seed = 1664525u * seed + 1013904223u;
            v = float(int(seed >> 16) - 32768) / 32768.f;
        }
        IFN_CHECK(cudaMemcpy(dst, data.data(), data.size() * sizeof(__half), cudaMemcpyHostToDevice));
    }
    cudaEvent_t start, stop;
    IFN_CHECK(cudaEventCreate(&start));
    IFN_CHECK(cudaEventCreate(&stop));
    cublasLtHandle_t handle;
    IFN_CHECK(cublasLtCreate(&handle));
    for (int k : {ifn_width, ifn_width / 2}) {
        ifn_small_fixed_gemm control;
        IFN_CHECK(!control.prepare(handle, ifn_width, k) || !control.matches(15));
        IFN_CHECK(!control.run(handle, ifn_rows, weights, inputs, ref, nullptr));
        for (int cols : {128, 512, 1024, 2048, 4096}) {
            ifn_small_fixed_gemm trial;
            if (!trial.prepare(handle, ifn_width, k, cols)) {
                if (check)
                    return 3;
                std::printf("k=%d cols=%d unavailable\n", k, cols);
                continue;
            }
            IFN_CHECK(cudaMemset(failed, 0, sizeof(int)));
            for (auto s : shapes) {
                IFN_CHECK(!trial.run(handle, s.rows, weights, inputs, output, nullptr));
                int size = s.rows * ifn_width;
                ifn_compare<<<size / 256, 256>>>(ref, output, size, failed);
                IFN_CHECK(cudaGetLastError());
            }
            int different = 0;
            IFN_CHECK(cudaMemcpy(&different, failed, sizeof(int), cudaMemcpyDeviceToHost));
            int tile = 0, stages = 0;
            IFN_CHECK(cublasLtMatmulAlgoConfigGetAttribute(&trial.algo, CUBLASLT_ALGO_CONFIG_TILE_ID,
                                                          &tile, sizeof(tile), nullptr));
            IFN_CHECK(cublasLtMatmulAlgoConfigGetAttribute(&trial.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID,
                                                          &stages, sizeof(stages), nullptr));
            std::printf("k=%d cols=%d id=%d tile=%d stages=%d different=%d\n",
                        k, cols, trial.id, tile, stages, different);
            if (check && cols == 1024 && !trial.matches(412))
                return 3;
            if (different) {
                if (check || cols == 128)
                    return 3;
                continue;
            }
            if (check)
                continue;
            for (int pass = 0; pass < 5; ++pass) {
                int lower = 0;
                for (int upper : {64, 512, ifn_rows}) {
                    IFN_CHECK(cudaEventRecord(start));
                    for (auto s : shapes)
                        if (s.rows > lower && s.rows <= upper)
                            for (int i = 0; i < s.groups; ++i)
                                IFN_CHECK(!trial.run(handle, s.rows, weights, inputs, output, nullptr));
                    IFN_CHECK(cudaEventRecord(stop));
                    IFN_CHECK(cudaEventSynchronize(stop));
                    float ms = 0;
                    IFN_CHECK(cudaEventElapsedTime(&ms, start, stop));
                    std::printf("%d %d %d %d %.5f\n", k, cols, pass, upper, ms);
                    lower = upper;
                }
                std::fflush(stdout);
            }
        }
    }
    IFN_CHECK(cublasLtDestroy(handle));
    IFN_CHECK(cudaEventDestroy(stop));
    IFN_CHECK(cudaEventDestroy(start));
    IFN_CHECK(cudaFree(failed));
    IFN_CHECK(cudaFree(ref));
    IFN_CHECK(cudaFree(output));
    IFN_CHECK(cudaFree(inputs));
    IFN_CHECK(cudaFree(weights));
}
