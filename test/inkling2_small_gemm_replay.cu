// SPDX-License-Identifier: Apache-2.0
// Diagnostic only. Replay a histogram of real single-component expert
// group sizes with synthetic weights, without touching either model.
#include <cuda_fp16.h>
#include "../experimental/small/cuda/inkling2_small_fixed_gemm.cuh"
#include "inkling2_small_gemm_replay.cuh"
#include <cstring>

namespace {
constexpr int ifn_width = 4608;
#ifdef IFN_SMALL_PASS_22016
constexpr int ifn_rows = 22016;
constexpr int ifn_buckets[] = {64, 128, 256, 512, 1024, 2048, 4096, ifn_rows};
#else
constexpr int ifn_rows = 16384;
constexpr int ifn_buckets[] = {64, 512, ifn_rows};
#endif

} // namespace

int main(int argc, char **argv) {
    const bool check = argc == 2 && std::strcmp(argv[1], "--check") == 0;
    if (argc != 1 && !check)
        return 2;
    std::vector<ifn_shape> shapes;
    if (ifn_shapes(shapes, ifn_rows, 48))
        return 2;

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
            auto launch = [&](int rows) {
                return trial.run(handle, rows, weights, inputs, output, nullptr);
            };
            IFN_CHECK(ifn_time_shapes(shapes, ifn_buckets, k, cols, start, stop, launch));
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
