// SPDX-License-Identifier: Apache-2.0
// Small SM120 qualification only. Compare full matrices against the
// existing fixed cuBLASLt reduction before measuring any timings.
#include "../experimental/small/cuda/inkling2_small_cuda_projections.cu"
#include "inkling2_small_packed.cuh"
#include <vector>
#include <algorithm>
#include <cmath>

#define IFN_CHECK(expr) do { if ((expr) != 0) { std::fprintf(stderr, "Failed: %s\n", #expr); return 1; } } while (0)

template<bool Down>
static int ifn_check_packed(cublasLtHandle_t handle, const ifn_small_resident_weights *table,
                            __half *weights, const __half *x, float *y, bool timing) {
    constexpr int width = ifn_small_width;
    constexpr int k = Down ? ifn_small_intermediate : width;
    ifn_small_fixed_gemm plan;
    IFN_CHECK(!plan.prepare(handle, width, k) || plan.id != 67);
    cudaEvent_t start, end;
    IFN_CHECK(cudaEventCreate(&start));
    IFN_CHECK(cudaEventCreate(&end));
    for (int n = 1; n <= 16; ++n) {
        std::vector<float> control(width * n), result(width * 16);
        const size_t bytes = control.size() * sizeof(float);
        auto run = [&](bool packed) {
            if (packed) {
                ifn_small_packed<Down><<<width / 8, 32>>>(table, 0, x, n, y);
            } else {
                ifn_tc_unpack<Down, true><<<width * k / 2048, 256>>>(table, 0, reinterpret_cast<__half2 *>(weights));
                if (!plan.run(handle, n, weights, x, y, nullptr))
                    return false;
            }
            return cudaGetLastError() == cudaSuccess;
        };
        IFN_CHECK(!run(false));
        IFN_CHECK(cudaMemcpy(control.data(), y, bytes, cudaMemcpyDeviceToHost));
        IFN_CHECK(cudaMemset(y, 0xff, width * 16 * sizeof(float)));
        IFN_CHECK(!run(true));
        IFN_CHECK(cudaMemcpy(result.data(), y, result.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = control.size(); i < result.size(); ++i) {
            uint32_t bits;
            memcpy(&bits, &result[i], sizeof(bits));
            IFN_CHECK(bits != UINT32_MAX);
        }
        for (size_t i = 0; i < control.size(); ++i)
            if (!std::isfinite(result[i]) || memcmp(&result[i], &control[i], sizeof(float))) {
                std::fprintf(stderr, "k=%d n=%d i=%zu ref=%a packed=%a\n", k, n, i, control[i], result[i]);
                return 2;
            }
        if (!timing || (n != 1 && n != 4 && n != 8 && n != 16))
            continue;
        for (bool packed : {false, true}) {
            float samples[11];
            for (float &ms : samples) {
                IFN_CHECK(cudaEventRecord(start));
                for (int rep = 0; rep < 40; ++rep)
                    IFN_CHECK(!run(packed));
                IFN_CHECK(cudaEventRecord(end));
                IFN_CHECK(cudaEventSynchronize(end));
                IFN_CHECK(cudaEventElapsedTime(&ms, start, end));
            }
            std::sort(samples, samples + 11);
            std::printf("k=%d n=%d packed=%d us=%.2f [%.2f,%.2f]\n", k, n, packed,
                        samples[5] * 25, samples[0] * 25, samples[10] * 25);
        }
    }
    IFN_CHECK(cudaEventDestroy(start));
    IFN_CHECK(cudaEventDestroy(end));
    return 0;
}

int main(int argc, char **) {
    constexpr int width = ifn_small_width, elements = width * width;
    unsigned seed = 8543;
    auto next = [&]() { seed = 1664525u * seed + 1013904223u; return seed >> 16; };
    std::vector<uint8_t> data(elements / 2 + elements / 16);
    for (int i = 0; i < int(data.size()); ++i)
        data[i] = i < elements / 2 ? next() : next() % 127;
    std::vector<__half> inputs(width * 16);
    for (auto &v : inputs)
        v = float(int(next()) - 32768) / 32768.f;
    uint8_t *raw = nullptr;
    __half *weights = nullptr, *x = nullptr;
    float *y = nullptr;
    ifn_small_resident_weights *table = nullptr;
    IFN_CHECK(cudaMalloc(&raw, data.size()));
    IFN_CHECK(cudaMalloc(&weights, elements * sizeof(__half)));
    IFN_CHECK(cudaMalloc(&x, inputs.size() * sizeof(__half)));
    IFN_CHECK(cudaMalloc(&y, inputs.size() * sizeof(float)));
    IFN_CHECK(cudaMalloc(&table, sizeof(*table)));
    const auto *scales = raw + elements / 2;
    const ifn_small_resident_weights row{raw, scales, raw + elements / 4, scales, 1.f, 1.f, 1};
    IFN_CHECK(cudaMemcpy(table, &row, sizeof(row), cudaMemcpyHostToDevice));
    IFN_CHECK(cudaMemcpy(raw, data.data(), data.size(), cudaMemcpyHostToDevice));
    IFN_CHECK(cudaMemcpy(x, inputs.data(), inputs.size() * sizeof(__half), cudaMemcpyHostToDevice));
    cublasLtHandle_t handle;
    IFN_CHECK(cublasLtCreate(&handle));
    IFN_CHECK(ifn_check_packed<false>(handle, table, weights, x, y, argc == 1));
    IFN_CHECK(ifn_check_packed<true>(handle, table, weights, x, y, argc == 1));
    IFN_CHECK(cublasLtDestroy(handle));
    IFN_CHECK(cudaFree(table));
    IFN_CHECK(cudaFree(y));
    IFN_CHECK(cudaFree(x));
    IFN_CHECK(cudaFree(weights));
    IFN_CHECK(cudaFree(raw));
    std::puts("Packed NVFP4 agrees on both projections at 1 through 16 rows");
}
