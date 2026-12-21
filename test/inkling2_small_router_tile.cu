// SPDX-License-Identifier: Apache-2.0
// Compare all router logits, including odd tails before top-k can hide drift.
#include "../experimental/small/cuda/inkling2_small_cuda_projections.cu"
#include <cstdio>
#include <cstring>

#ifndef IFN_SMALL_ROUTER_TILE
#error "Compile the tiled prompt router for the comparison"
#endif

int main() {
    constexpr int n = ifn_small_router_experts, k = ifn_small_width, limit = IFN_SMALL_PROMPT_ROWS;
    static_assert(limit >= 8192);
    __nv_bfloat16 *weights = nullptr;
    float *inputs = nullptr, *out = nullptr;
    if (cudaMallocManaged(&weights, n * k * sizeof(*weights)) ||
        cudaMallocManaged(&inputs, limit * k * sizeof(float)) ||
        cudaMallocManaged(&out, 2 * limit * n * sizeof(float)))
        return 1;
    unsigned seed = 43;
    auto sample = [&]() {
        seed = 1664525u * seed + 1013904223u;
        return float(int(seed >> 8) - 8388608) / 8388608.f;
    };
    for (int i = 0; i < n * k; ++i)
        weights[i] = __float2bfloat16(sample() / 64.f);
    for (int i = 0; i < limit * k; ++i)
        inputs[i] = sample();
    float *trial = out + limit * n;
    for (int rows : {2, 15, 16, 17, 31, 32, 127, 128, 129, 2048, 5416, 8191, 8192, 8193, 16383, 16384}) {
        if (rows > limit)
            continue;
        if (cudaMemset(trial, 0xff, limit * n * sizeof(float)))
            return 2;
        ifn_cuda::ifn_cuda_launch_bf16_linear(weights, inputs, out, rows, n, k, nullptr);
        ifn_small_prompt_router(weights, inputs, trial, rows, nullptr);
        if (cudaGetLastError() || cudaDeviceSynchronize() ||
            std::memcmp(trial, out, rows * n * sizeof(float))) {
            std::fprintf(stderr, "Router comparison failed at %d rows\n", rows);
            return 3;
        }
        if (rows < limit && !std::isnan(trial[rows * n]))
            return 4;
    }
    return cudaFree(weights) || cudaFree(inputs) || cudaFree(out) ? 5 : 0;
}
