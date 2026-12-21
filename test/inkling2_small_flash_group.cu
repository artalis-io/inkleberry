// SPDX-License-Identifier: Apache-2.0
// Check the optional 512-row issue against four original 128-row calls.
#include "../experimental/small/cuda/inkling2_small_cuda_attention.cu"
#include "inkling2_small_attention_fixture.cuh"

int main() {
    constexpr int rows = IFN_SMALL_ATTENTION_ROWS, C = ifn_small_q;
    constexpr int heads = ifn_small_heads, R = heads * ifn_small_rel;
    static_assert(rows == 512 && ifn_small_score_rows == 128);
    if (ifn_small_flash_tile(2047, rows, 8192) != 128 ||
        ifn_small_flash_tile(2048, rows - 1, 8192) != 128 ||
        ifn_small_flash_tile(2048, rows, 8191) != 128)
        return 2;
    for (int capacity : {8192, 32768}) {
        ifn_fixture data;
        auto *q = data.make(rows * C), *r = data.make(rows * R);
        auto *gate = data.make(rows * C), *sink = data.make(rows * heads);
        auto *keys = data.make(capacity * ifn_small_kv), *values = data.make(capacity * ifn_small_kv);
        auto *clip = data.make<__nv_bfloat16>(C + R);
        auto *bias = data.make<__nv_bfloat16>(ifn_small_window * ifn_small_rel);
        auto *query = data.make(rows * C), *relative = data.make(rows * R);
        auto *scores = data.make(ifn_small_score_rows * heads * capacity), *out = data.make(rows * C);
        auto *saved = data.make(ifn_small_kv);
        constexpr size_t bytes = rows * C * sizeof(float);
        std::vector<float> control(rows * C), candidate(rows * C);
        for (bool global : {false, true}) {
            for (int pos : {2048, 2177, capacity - rows}) {
                auto run = [&](int tile, float *result) {
                    ifn_check(cudaMemcpyAsync(query, q, bytes, cudaMemcpyDeviceToDevice));
                    ifn_check(cudaMemcpyAsync(relative, r, rows * R * sizeof(float), cudaMemcpyDeviceToDevice));
                    ifn_check(cudaMemsetAsync(out, 0xff, bytes));
                    for (int i = 0; i < rows; i += tile)
                        ifn_check(ifn_small_prompt_attention(query + i*C, relative + i*R, gate + i*C,
                            sink + i*heads, keys, values, clip, bias, capacity, pos+i, tile,
                            global, scores, out + i*C, nullptr));
                    ifn_check(cudaMemcpy(result, out, bytes, cudaMemcpyDeviceToHost));
                };
                const int tile = ifn_small_flash_tile(pos, rows, capacity);
                if (tile != rows) return 3;
                run(128, control.data());
                run(tile, candidate.data());
                for (float v : candidate)
                    if (!std::isfinite(v)) return 4;
                if (std::memcmp(control.data(), candidate.data(), bytes)) return 5;
                // Perturb the final query's value. Earlier outputs must remain exact.
                auto *last = values + (pos + rows - 1) * ifn_small_kv;
                ifn_check(cudaMemcpyAsync(saved, last, ifn_small_kv * sizeof(float), cudaMemcpyDeviceToDevice));
                ifn_check(cudaMemsetAsync(last, 0, ifn_small_kv * sizeof(float)));
                run(tile, candidate.data());
                if (std::memcmp(control.data(), candidate.data(), bytes - C * sizeof(float)) ||
                    !std::memcmp(control.data(), candidate.data(), bytes)) return 6;
                ifn_check(cudaMemcpyAsync(last, saved, ifn_small_kv * sizeof(float), cudaMemcpyDeviceToDevice));
                std::printf("matched and causal capacity=%d global=%d position=%d\n", capacity, global, pos);
            }
        }
    }
}
