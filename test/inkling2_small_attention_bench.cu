// SPDX-License-Identifier: Apache-2.0
// Qualify the private Small attention kernel without model or transfer time.
// Exercise global score scratch even when the ordinary probe caps prompts at 8K.
#ifndef IFN_SMALL_EXTENDED_PROMPT
#define IFN_SMALL_EXTENDED_PROMPT
#endif
#include "inkling2_small_cuda_attention.cu"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
void ifn_check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

struct ifn_fixture {
    unsigned seed = 127;
    std::vector<void *> buffers;

    template<class T = float> T *make(size_t count) {
        std::vector<T> host(count);
        for (auto &x : host) {
            seed = 1664525u * seed + 1013904223u;
            x = T(float(int(seed >> 16) - 32768) / 16384);
        }
        T *ptr;
        ifn_check(cudaMalloc(&ptr, count * sizeof(T)));
        buffers.push_back(ptr);
        ifn_check(cudaMemcpy(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice));
        return ptr;
    }

    ~ifn_fixture() {
        for (auto ptr : buffers)
            ifn_check(cudaFree(ptr));
    }
};
}

int main() {
#ifdef IFN_SMALL_ATTENTION_TILE
    // 21,800 positions end in 40 rows, requiring a 32 + 8 tail.
    if (ifn_small_attention_chunk(40) != 32 || ifn_small_attention_chunk(8) != 8)
        return 1;
    for (size_t n = 1; n <= IFN_SMALL_PROMPT_ROWS; ++n) {
        size_t remaining = n;
        while (remaining) {
            const size_t chunk = ifn_small_attention_chunk(remaining);
            if (!chunk || chunk > remaining || chunk > IFN_SMALL_ATTENTION_ROWS)
                return 1;
            if (chunk % 32 && (chunk != remaining || chunk != n % 32))
                return 1;
            remaining -= chunk;
        }
    }
#endif
    constexpr int rows = IFN_SMALL_ATTENTION_ROWS > 32 ? IFN_SMALL_ATTENTION_ROWS : 32;
    constexpr int capacity = 32768, rel = ifn_small_heads * ifn_small_rel;
    constexpr int width = ifn_small_q, bytes = rows * width * sizeof(float);
    ifn_fixture data;
    const auto *q = data.make(rows * width), *r = data.make(rows * rel);
    const auto *gate = data.make(rows * width), *sink = data.make(rows * ifn_small_heads);
    const auto *keys = data.make(capacity * ifn_small_kv), *values = data.make(capacity * ifn_small_kv);
    const auto *clip = data.make<__nv_bfloat16>(width + rel);
    const auto *bias = data.make<__nv_bfloat16>(ifn_small_window * ifn_small_rel);
    auto *query = data.make(rows * width), *relative = data.make(rows * rel);
    auto *scores = data.make(rows * ifn_small_heads * capacity), *out = data.make(rows * width);
    std::vector<float> expected(rows * width), actual(rows * width);
    cudaEvent_t start, stop;
    ifn_check(cudaEventCreate(&start));
    ifn_check(cudaEventCreate(&stop));
    for (bool global : {false, true}) {
        for (int end : {32, 129, 1024, 1039, 4096, 8192, 8193, 16384, 21800, 32768, 33, 1025, 8195, 21801}) {
            const int count = end == 33 ? 2 : end == 1025 ? 7 : end == 8195 ? 17 : end == 21801 ? 31 :
                              end < rows ? end : rows;
            const int pos = end - count;
            const size_t used = count * width * sizeof(float);
            auto reset = [&]() {
                // Both kernels clip the inputs in place.
                ifn_check(cudaMemcpyAsync(query, q, bytes, cudaMemcpyDeviceToDevice));
                ifn_check(cudaMemcpyAsync(relative, r, rows * rel * sizeof(float), cudaMemcpyDeviceToDevice));
            };
            reset();
            for (int i = 0; i < count; ++i)
                ifn_small_attention_state<<<ifn_small_heads, ifn_small_head>>>(
                    query + i * width, relative + i * rel, gate + i * width, sink + i * ifn_small_heads,
                    keys, values, clip, bias, capacity, pos + i, global, scores, out + i * width);
            ifn_check(cudaGetLastError());
            ifn_check(cudaMemcpy(expected.data(), out, used, cudaMemcpyDeviceToHost));
            for (int i = 0; i < count * width; ++i)
                if (!std::isfinite(expected[i]))
                    return 1;
            std::printf("%s %d", global ? "global" : "local", end);
            for (int rep = -3; rep < 12; ++rep) {
                reset();
                ifn_check(cudaMemsetAsync(out, 0xff, bytes));
                ifn_check(cudaEventRecord(start));
                ifn_check(ifn_small_prompt_attention(query, relative, gate, sink, keys, values, clip, bias,
                                                     capacity, pos, count, global, scores, out, nullptr));
                ifn_check(cudaEventRecord(stop));
                ifn_check(cudaEventSynchronize(stop));
                ifn_check(cudaMemcpy(actual.data(), out, used, cudaMemcpyDeviceToHost));
                if (std::memcmp(expected.data(), actual.data(), used)) {
                    std::fprintf(stderr, "Attention mismatch at end=%d global=%d rep=%d\n", end, global, rep);
                    return 1;
                }
                float ms;
                ifn_check(cudaEventElapsedTime(&ms, start, stop));
                if (rep >= 0)
                    std::printf(" %.6f", ms);
            }
            std::puts("");
        }
    }
    ifn_check(cudaEventDestroy(stop));
    ifn_check(cudaEventDestroy(start));
}
