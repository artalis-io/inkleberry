// SPDX-License-Identifier: Apache-2.0
// Isolated single-row vocabulary partition screen. No live model allocations.
#include "kernels.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <random>
#include <vector>

constexpr int rows = ifn_cuda::IFN_CUDA_VOCAB_UNPADDED;
constexpr int width = 4608;
constexpr size_t stride = width * sizeof(__nv_bfloat16);
#define IFN_CUDA_CHECK(call) do { cudaError_t err = (call); if (err != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(err)); exit(1); } } while (0)

struct ifn_head_part {
    int gpu, start, count;
    __nv_bfloat16 *w = nullptr;
    float *x = nullptr, *y = nullptr;
    cudaStream_t stream = nullptr;
    void init(const unsigned char *p) {
        IFN_CUDA_CHECK(cudaSetDevice(gpu));
        IFN_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        IFN_CUDA_CHECK(cudaMalloc(&w, stride * count));
        IFN_CUDA_CHECK(cudaMalloc(&x, width * sizeof(float)));
        IFN_CUDA_CHECK(cudaMalloc(&y, count * sizeof(float)));
        IFN_CUDA_CHECK(cudaMemcpy(w, p + stride * start, stride * count, cudaMemcpyHostToDevice));
    }
    void submit(const float *input) {
        IFN_CUDA_CHECK(cudaSetDevice(gpu));
        IFN_CUDA_CHECK(cudaMemcpyAsync(x, input, width * sizeof(float), cudaMemcpyHostToDevice, stream));
        ifn_cuda::ifn_cuda_launch_bf16_linear(w, x, y, 1, count, width, stream);
        IFN_CUDA_CHECK(cudaGetLastError());
    }
    void read(float *output) {
        IFN_CUDA_CHECK(cudaSetDevice(gpu));
        IFN_CUDA_CHECK(cudaMemcpyAsync(output + start, y, count * sizeof(float), cudaMemcpyDeviceToHost, stream));
        IFN_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    void close() {
        IFN_CUDA_CHECK(cudaSetDevice(gpu));
        IFN_CUDA_CHECK(cudaStreamDestroy(stream));
        IFN_CUDA_CHECK(cudaFree(w));
        IFN_CUDA_CHECK(cudaFree(x));
        IFN_CUDA_CHECK(cudaFree(y));
    }
};

int main() {
    std::vector<unsigned char> weights(rows * stride);
    if (fread(weights.data(), 1, weights.size(), stdin) != weights.size() || fgetc(stdin) != EOF)
        return 2;
    constexpr int split = 100032;
    static_assert(split < rows && split % 4 == 0);
    ifn_head_part full{0, 0, rows}, a{0, 0, split}, b{1, split, rows - split};
    for (auto part : {&full, &a, &b})
        part->init(weights.data());
    std::mt19937 rng(31);
    std::vector<float> x(width), out(rows);
    std::vector<std::vector<float>> inputs(220, x), expected(220, out);
    for (int i = 0; i < 220; i++) {
        for (float &v : inputs[i])
            v = float(int(rng() % 65536) - 32768) / 8192;
        full.submit(inputs[i].data());
        full.read(expected[i].data());
    }
    for (int pass = 0; pass < 9; pass++) {
        const bool pair = pass % 2;
        std::vector<double> samples;
        for (int i = 0; i < 220; i++) {
            x = inputs[i];
            std::fill(out.begin(), out.end(), NAN);
            const auto start = std::chrono::steady_clock::now();
            if (pair) {
                a.submit(x.data());
                b.submit(x.data());
                a.read(out.data());
                b.read(out.data());
            } else {
                full.submit(x.data());
                full.read(out.data());
            }
            const auto end = std::chrono::steady_clock::now();
            if (i >= 20)
                samples.push_back(std::chrono::duration<double, std::micro>(end - start).count());
            if (!std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); }))
                return 3;
            if (memcmp(expected[i].data(), out.data(), rows * sizeof(float))) return 4;
        }
        std::sort(samples.begin(), samples.end());
        printf("%d %s %.3f %.3f %.3f\n", pass, pair ? "split" : "full",
               (samples[99]+samples[100])/2, samples[189], samples[197]);
    }
    for (auto part : {&full, &a, &b})
        part->close();
}
