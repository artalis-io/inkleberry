// SPDX-License-Identifier: Apache-2.0
// Diagnostic only. Replay a histogram of native four-component expert
// group sizes with synthetic weights, without touching either model.
#include <cublasLt.h>
#include <cstdint>
#include "../experimental/small/cuda/inkling2_small_nvfp4_gemm.cuh"
#include "inkling2_small_gemm_replay.cuh"
#include <cstring>

namespace {
constexpr int ifn_width = 4608;
constexpr int ifn_rows = 22016;
constexpr int ifn_buckets[] = {16, 64, 128, 256, 512, 1024, 2048, 5504};

constexpr int ifn_columns(int rows) { return (rows * 4 + 15) / 16 * 16; }

} // namespace

int main(int argc, char **argv) {
    const bool check = argc == 2 && std::strcmp(argv[1], "--check") == 0;
    if (argc != 1 && !check)
        return 2;
    std::vector<ifn_shape> shapes;
    if (ifn_shapes(shapes, ifn_rows / 4, 40))
        return 2;

    uint8_t *weights = nullptr, *inputs = nullptr, *ws = nullptr, *xs = nullptr;
    float *output = nullptr, *ref = nullptr;
    int *failed = nullptr;
    IFN_CHECK(cudaMalloc(&weights, ifn_width * ifn_width / 2));
    IFN_CHECK(cudaMalloc(&inputs, ifn_width * ifn_rows / 2));
    IFN_CHECK(cudaMalloc(&ws, ifn_width * ifn_width / 16));
    IFN_CHECK(cudaMalloc(&xs, ifn_width * ifn_rows / 16));
    IFN_CHECK(cudaMalloc(&output, ifn_width * ifn_rows * sizeof(float)));
    IFN_CHECK(cudaMalloc(&ref, ifn_width * ifn_rows * sizeof(float)));
    IFN_CHECK(cudaMalloc(&failed, sizeof(int)));
    unsigned seed = 8543;
    for (auto *dst : {weights, inputs, ws, xs}) {
        const bool scale = dst == ws || dst == xs;
        const int rows = dst == weights || dst == ws ? ifn_width : ifn_rows;
        std::vector<uint8_t> data(ifn_width * rows / (scale ? 16 : 2));
        for (auto &v : data) {
            seed = 1664525u * seed + 1013904223u;
            v = scale ? 32 + ((seed >> 24) % 40) : seed >> 24;
        }
        IFN_CHECK(cudaMemcpy(dst, data.data(), data.size(), cudaMemcpyHostToDevice));
    }
    cudaEvent_t start, stop;
    IFN_CHECK(cudaEventCreate(&start));
    IFN_CHECK(cudaEventCreate(&stop));
    cublasLtHandle_t handle;
    IFN_CHECK(cublasLtCreate(&handle));
    for (int k : {ifn_width, ifn_width / 2}) {
        ifn_small_nvfp4_gemm control;
        IFN_CHECK(!control.prepare(handle, k, ifn_width, 128, ws, xs));
        for (int cols : {128, 512, 1024, 2048, 4096, 8192, 16384}) {
            ifn_small_nvfp4_gemm trial;
            if (!trial.prepare(handle, k, ifn_width, cols, ws, xs)) {
                if (check)
                    return 3;
                std::printf("k=%d cols=%d unavailable\n", k, cols);
                continue;
            }
            IFN_CHECK(cudaMemset(failed, 0, sizeof(int)));
            for (auto s : shapes) {
                IFN_CHECK(!trial.run(handle, ifn_columns(s.rows), weights, inputs, output, nullptr));
                IFN_CHECK(!control.run(handle, ifn_columns(s.rows), weights, inputs, ref, nullptr));
                int size = ifn_columns(s.rows) * ifn_width;
                ifn_compare<<<size / 256, 256>>>(ref, output, size, failed);
                IFN_CHECK(cudaGetLastError());
            }
            int different = 0;
            IFN_CHECK(cudaMemcpy(&different, failed, sizeof(int), cudaMemcpyDeviceToHost));
            int tile = 0, stages = 0, id = 0;
            IFN_CHECK(cublasLtMatmulAlgoConfigGetAttribute(&trial.choice.algo, CUBLASLT_ALGO_CONFIG_ID,
                                                          &id, sizeof(id), nullptr));
            IFN_CHECK(cublasLtMatmulAlgoConfigGetAttribute(&trial.choice.algo, CUBLASLT_ALGO_CONFIG_TILE_ID,
                                                          &tile, sizeof(tile), nullptr));
            IFN_CHECK(cublasLtMatmulAlgoConfigGetAttribute(&trial.choice.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID,
                                                          &stages, sizeof(stages), nullptr));
            std::printf("k=%d cols=%d id=%d tile=%d stages=%d different=%d\n",
                        k, cols, id, tile, stages, different);
            if (different) {
                if (check || cols == 128)
                    return 3;
                continue;
            }
            if (check)
                continue;
            auto launch = [&](int rows) {
                return trial.run(handle, ifn_columns(rows), weights, inputs, output, nullptr);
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
    IFN_CHECK(cudaFree(ws));
    IFN_CHECK(cudaFree(xs));
}
