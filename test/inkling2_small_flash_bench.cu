// SPDX-License-Identifier: Apache-2.0
// Diagnostic only. The existing FP32 attention byte gate runs separately.
#ifndef IFN_SMALL_FLASH
#error "Build this screen with IFN_SMALL_FLASH"
#endif
#include "../experimental/small/cuda/inkling2_small_cuda_attention.cu"
#include "inkling2_small_attention_fixture.cuh"

int main() {
    constexpr int rows = IFN_SMALL_ATTENTION_ROWS, width = ifn_small_q;
    constexpr int capacity = 32768, heads = ifn_small_heads, rel = heads * ifn_small_rel;
    ifn_fixture data;
    const auto *q = data.make(rows * width), *r = data.make(rows * rel);
    const auto *gate = data.make(rows * width), *sink = data.make(rows * heads);
    auto *keys = data.make(capacity * ifn_small_kv), *values = data.make(capacity * ifn_small_kv);
    const auto *clip = data.make<__nv_bfloat16>(width + rel);
    const auto *bias = data.make<__nv_bfloat16>(ifn_small_window * ifn_small_rel);
    auto *query = data.make(rows * width), *relative = data.make(rows * rel);
    auto *scores = data.make(rows * heads * capacity), *out = data.make(rows * width);
    std::vector<float> expected(rows * width), actual(rows * width), first(rows * width);
    constexpr int suffix = 29;
    constexpr size_t saved_bytes = suffix * ifn_small_kv * sizeof(float);
    auto *saved = data.make(2 * suffix * ifn_small_kv);
    cudaEvent_t start, stop;
    ifn_check(cudaEventCreate(&start));
    ifn_check(cudaEventCreate(&stop));
    for (bool global : {false, true}) {
        for (int end : {2047, 2048, 2049, 4096, 8192, 8193, 16384, 21800, 32768, 8195, 21801, 21760}) {
            const int count = end == 8195 ? 17 : end == 21801 ? 31 : end == 21760 ? 64 : rows;
            const int pos = end - count, n = count * width;
            const size_t bytes = n * sizeof(float);
            auto reset = [&]() {
                ifn_check(cudaMemcpyAsync(query, q, bytes, cudaMemcpyDeviceToDevice));
                ifn_check(cudaMemcpyAsync(relative, r, count * rel * sizeof(float), cudaMemcpyDeviceToDevice));
                ifn_check(cudaMemsetAsync(out, 0xff, bytes));
            };
            reset();
            for (int i = 0; i < count; ++i)
                ifn_small_attention_state<<<heads, ifn_small_head>>>(
                    query + i * width, relative + i * rel, gate + i * width, sink + i * heads,
                    keys, values, clip, bias, end, pos + i, global, scores, out + i * width);
            ifn_check(cudaGetLastError());
            ifn_check(cudaMemcpy(expected.data(), out, bytes, cudaMemcpyDeviceToHost));
            for (int rep = -3; rep < 12; ++rep) {
                reset();
                ifn_check(cudaEventRecord(start));
                ifn_check(ifn_small_prompt_attention(query, relative, gate, sink, keys, values, clip, bias,
                                                     end, pos, count, global, scores, out, nullptr));
                ifn_check(cudaEventRecord(stop));
                ifn_check(cudaEventSynchronize(stop));
                ifn_check(cudaMemcpy(actual.data(), out, bytes, cudaMemcpyDeviceToHost));
                if (rep == -3) {
                    first = actual;
                    double error = 0, norm = 0, peak = 0;
                    for (int i = 0; i < n; ++i) {
                        const double diff = double(actual[i]) - expected[i];
                        if (!std::isfinite(diff))
                            return 1;
                        error += diff * diff;
                        norm += double(expected[i]) * expected[i];
                        peak = std::fmax(peak, std::fabs(diff));
                    }
                    if ((end < 2048 || count % 64) && std::memcmp(actual.data(), expected.data(), bytes))
                        return 2;
                    std::printf("%s %d %d %.9g %.9g", global ? "global" : "local", end, count,
                                std::sqrt(error / norm), peak);
                } else if (std::memcmp(first.data(), actual.data(), bytes)) {
                    return 3;
                }
                float ms;
                ifn_check(cudaEventElapsedTime(&ms, start, stop));
                if (rep >= 0)
                    std::printf(" %.6f", ms);
            }
            std::puts("");
            // Poison future K/V in the same 64-row tile as valid queries.
            if (count >= 64 && end >= 2048) {
                const int offset = (end - suffix) * ifn_small_kv;
                auto move = [&](bool restore) {
                    for (auto *bank : {keys, values}) {
                        auto *backup = saved + (bank == keys ? 0 : suffix * ifn_small_kv);
                        if (restore) {
                            ifn_check(cudaMemcpyAsync(bank + offset, backup, saved_bytes, cudaMemcpyDeviceToDevice));
                        } else {
                            ifn_check(cudaMemcpyAsync(backup, bank + offset, saved_bytes, cudaMemcpyDeviceToDevice));
                            ifn_check(cudaMemsetAsync(bank + offset, 0, saved_bytes));
                        }
                    }
                };
                move(false);
                reset();
                ifn_check(ifn_small_prompt_attention(query, relative, gate, sink, keys, values, clip, bias,
                                                     end, pos, count, global, scores, out, nullptr));
                ifn_check(cudaMemcpy(actual.data(), out, bytes, cudaMemcpyDeviceToHost));
                const size_t prefix = (count - suffix) * width * sizeof(float);
                if (std::memcmp(first.data(), actual.data(), prefix) ||
                    !std::memcmp(first.data(), actual.data(), bytes))
                    return 4;
                move(true);
                ifn_check(cudaStreamSynchronize(nullptr));
            }
        }
    }
    ifn_check(cudaEventDestroy(stop));
    ifn_check(cudaEventDestroy(start));
}
