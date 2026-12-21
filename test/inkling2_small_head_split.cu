// SPDX-License-Identifier: Apache-2.0
// Qualification only. Time one Small global attention row with 4+4 KV heads.
#include "../experimental/small/cuda/inkling2_small_cuda_attention.cu"
#include "inkling2_small_attention_fixture.cuh"
#include <chrono>

namespace {
constexpr int heads = ifn_small_heads, width = ifn_small_q, kv = ifn_small_kv;
constexpr int rel = heads * ifn_small_rel, capacity = 32768;
static_assert(ifn_small_kv_heads == 8 && heads == 48);

// Between layers the GPU also streams weights and expert banks. Touch
// unrelated data on both devices outside the timer to test locality.
__global__ void ifn_touch(float *scratch) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    scratch[i] += 1.0f;
}

struct ifn_side {
    int gpu;
    ifn_fixture f;
    float *query, *relative, *gate, *sink, *keys, *values, *scores, *out;
    __nv_bfloat16 *bias;

    explicit ifn_side(int device) : gpu(device) {
        ifn_check(cudaSetDevice(gpu));
        f.seed += gpu;
        query = f.make(width);
        relative = f.make(rel);
        gate = f.make(width);
        sink = f.make(heads);
        keys = f.make(capacity * kv);
        values = f.make(capacity * kv);
        scores = f.make(capacity * heads);
        out = f.make(width);
        bias = f.make<__nv_bfloat16>(ifn_small_window * ifn_small_rel);
    }

    ~ifn_side() { ifn_check(cudaSetDevice(gpu)); }

    void project(int end, int n) {
        ifn_small_decode_scores<<<dim3((end + 31) / 32, n / ifn_small_queries_per_kv),
                                  32 * ifn_small_queries_per_kv>>>(
            query, relative, keys, bias, capacity, end - 1, 0, scores);
        ifn_check(cudaGetLastError());
        ifn_small_attention_state<true, false, true><<<n, ifn_small_head>>>(
            query, relative, gate, sink, keys, values, nullptr, bias, capacity, end - 1, true, scores, out);
        ifn_check(cudaGetLastError());
        ifn_small_value_products<<<dim3(n, ifn_small_head / 32), dim3(32, 8)>>>(
            scores, values, gate, out, capacity, end - 1, true);
        ifn_check(cudaGetLastError());
    }
};

double ifn_us(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
}

void ifn_run(int owner, bool brief, bool churn) {
    ifn_side b(owner ^ 1), a(owner);
    constexpr int elements = 64 * 1024 * 1024;
    float *scratch[2]{};
    if (churn) {
        for (auto *side : {&b, &a}) {
            ifn_check(cudaSetDevice(side->gpu));
            auto **ptr = &scratch[side->gpu];
            ifn_check(cudaMalloc(ptr, elements * sizeof(float)));
            side->f.buffers.push_back(*ptr);
            ifn_check(cudaMemset(*ptr, 0, elements * sizeof(float)));
        }
    }
    auto *q = a.f.make(width), *r = a.f.make(rel);
    auto *clip = a.f.make<__nv_bfloat16>(width + rel);
    std::vector<float> expected(width), actual(width);
    ifn_check(cudaMemcpyPeer(b.bias, b.gpu, a.bias, a.gpu, ifn_small_window * ifn_small_rel * sizeof(*b.bias)));
    auto send = [&](float *dst, const float *src, int count) {
        ifn_check(cudaMemcpyPeerAsync(dst, b.gpu, src + count / 2, owner, count / 2 * sizeof(float)));
    };
    for (int end : {1024, 8192, 8193, 16384, 21800, 21801, 32768}) {
        if (brief && end != 21801)
            continue;
        int offset = (end - 1) * kv;
        // Upper-cost history copy: keep the original stride and send both halves.
        // Shift the peer view by half a KV row, then supply the final half during decode.
        auto start = std::chrono::steady_clock::now();
        for (auto *src : {a.keys, a.values})
            ifn_check(cudaMemcpyPeer(src == a.keys ? b.keys : b.values, b.gpu, src + kv / 2, owner,
                                     size_t(offset) * sizeof(float)));
        ifn_check(cudaDeviceSynchronize());
        ifn_check(cudaSetDevice(b.gpu));
        ifn_check(cudaDeviceSynchronize());
        ifn_check(cudaSetDevice(owner));
        std::printf("history %d %d %.3f\n", owner, end, ifn_us(start));
        auto reset = [&] {
            ifn_check(cudaMemcpy(a.query, q, width * sizeof(float), cudaMemcpyDeviceToDevice));
            ifn_check(cudaMemcpy(a.relative, r, rel * sizeof(float), cudaMemcpyDeviceToDevice));
            ifn_check(cudaMemset(a.out, 0xff, width * sizeof(float)));
            ifn_check(cudaDeviceSynchronize());
        };
        reset();
        ifn_check(ifn_small_prompt_attention(a.query, a.relative, a.gate, a.sink, a.keys, a.values,
                                             clip, a.bias, capacity, end - 1, 1, true, a.scores, a.out, nullptr));
        ifn_check(cudaMemcpy(expected.data(), a.out, width * sizeof(float), cudaMemcpyDeviceToHost));
        for (float v : expected)
            if (!std::isfinite(v))
                std::exit(2);
        for (int rep = brief ? 0 : -4; rep < (brief ? 1 : 24); ++rep) {
            for (int j = 0; j < 3; ++j) {
                int mode = (j + rep + 6) % 3;
                reset();
                if (mode == 2) {
                    ifn_check(cudaSetDevice(b.gpu));
                    ifn_check(cudaMemset(b.out, 0xff, width * sizeof(float)));
                    ifn_check(cudaMemset(b.keys + offset, 0xff, kv / 2 * sizeof(float)));
                    ifn_check(cudaMemset(b.values + offset, 0xff, kv / 2 * sizeof(float)));
                    ifn_check(cudaDeviceSynchronize());
                    ifn_check(cudaSetDevice(owner));
                }
                if (churn) {
                    for (int gpu : {b.gpu, owner}) {
                        ifn_check(cudaSetDevice(gpu));
                        ifn_touch<<<elements / 256, 256>>>(scratch[gpu]);
                        ifn_check(cudaGetLastError());
                    }
                    for (int gpu : {b.gpu, owner}) {
                        ifn_check(cudaSetDevice(gpu));
                        ifn_check(cudaDeviceSynchronize());
                    }
                }
                start = std::chrono::steady_clock::now();
                ifn_small_clip_one<<<dim3(heads, 2), ifn_small_head>>>(a.query, a.relative, clip, end - 1, true);
                ifn_check(cudaGetLastError());
                if (mode == 2) {
                    ifn_check(cudaStreamSynchronize(nullptr));
                    ifn_check(cudaSetDevice(b.gpu));
                    send(b.query, a.query, width);
                    send(b.relative, a.relative, rel);
                    send(b.sink, a.sink, heads);
                    send(b.gate, a.gate, width);
                    send(b.keys + offset, a.keys + offset, kv);
                    send(b.values + offset, a.values + offset, kv);
                    b.project(end, heads / 2);
                    ifn_check(cudaSetDevice(owner));
                }
                a.project(end, mode ? heads / 2 : heads);
                if (mode == 2) {
                    ifn_check(cudaSetDevice(b.gpu));
                    ifn_check(cudaStreamSynchronize(nullptr));
                    ifn_check(cudaSetDevice(owner));
                    ifn_check(cudaMemcpyPeerAsync(a.out + width / 2, owner, b.out, b.gpu,
                                                  width / 2 * sizeof(float)));
                }
                ifn_check(cudaStreamSynchronize(nullptr));
                double us = ifn_us(start);
                size_t used = (mode == 1 ? width / 2 : width) * sizeof(float);
                ifn_check(cudaMemcpy(actual.data(), a.out, used, cudaMemcpyDeviceToHost));
                if (std::memcmp(expected.data(), actual.data(), used)) {
                    std::fprintf(stderr, "Mismatch owner=%d length=%d mode=%d\n", owner, end, mode);
                    std::exit(3);
                }
                if (rep >= 0)
                    std::printf("step %d %d %d %.3f\n", owner, end, mode, us);
            }
        }
    }
}
} // namespace

int main(int argc, char **argv) {
    const bool brief = argc == 2 && !std::strcmp(argv[1], "short");
    const bool churn = argc == 2 && !std::strcmp(argv[1], "churn");
    if (argc != 1 && !brief && !churn)
        return 1;
    for (int owner : {0, 1})
        ifn_run(owner, brief, churn || brief);
}
