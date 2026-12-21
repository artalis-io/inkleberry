// SPDX-License-Identifier: Apache-2.0
// Qualify the private Small attention kernel without model or transfer time.
// Exercise global score scratch even when the ordinary probe caps prompts at 8K.
#ifndef IFN_SMALL_EXTENDED_PROMPT
#define IFN_SMALL_EXTENDED_PROMPT
#endif
#include "../experimental/small/cuda/inkling2_small_cuda_attention.cu"
#include "inkling2_small_attention_fixture.cuh"
#include <algorithm>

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
            if constexpr (IFN_SMALL_ATTENTION_ROWS == 512) {
                // A wider projection must induce exactly the control's
                // sequence of 128-row score tiles and short tails.
                for (size_t i = 0; i < chunk; i += 128) {
                    const size_t left = remaining - i;
                    const size_t expected = left >= 128 ? 128 : left > 32 ? 32 : left;
                    if ((chunk - i > 128 ? 128 : chunk - i) != expected)
                        return 1;
                }
            }
            remaining -= chunk;
        }
    }
#endif
    constexpr int rows = ifn_small_score_rows > 32 ? ifn_small_score_rows : 32;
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
#ifdef IFN_SMALL_VALUE_LOOKAHEAD
    // Compare the drain and buffer reuse directly, without softmax masking
    // incorrect products. Include short tails and offset sliding windows.
    const dim3 grid(ifn_small_heads, ifn_small_head / 32);
    constexpr size_t row_bytes = width * sizeof(float);
    for (bool global : {false, true}) {
        for (int end : {1, 127, 128, 129, 255, 256, 257, 385, 1024, 1025, 21801, 32768}) {
            ifn_small_value_products<<<grid, dim3(32, 8)>>>(scores, values, gate, out, capacity, end - 1, global);
            ifn_check(cudaGetLastError());
            ifn_check(cudaMemcpy(expected.data(), out, row_bytes, cudaMemcpyDeviceToHost));
            ifn_check(cudaMemset(out, 0xff, row_bytes));
            ifn_small_pipeline_values<<<grid, dim3(32, 9)>>>(scores, values, gate, out, capacity, end - 1, global);
            ifn_check(cudaGetLastError());
            ifn_check(cudaMemcpy(actual.data(), out, row_bytes, cudaMemcpyDeviceToHost));
            if (std::memcmp(expected.data(), actual.data(), row_bytes)) {
                std::fprintf(stderr, "Value pipeline mismatch at end=%d global=%d\n", end, global);
                return 1;
            }
        }
    }
#endif
#ifdef IFN_SMALL_DECODE_CLIP
    // Exercise both sides of the limit and the zero norm directly. A
    // saturated softmax could otherwise conceal a changed query element.
    for (int end : {1024, 8192, 8193, 32768}) {
        for (int vector : {width, rel}) {
            const int size = vector / ifn_small_heads;
            for (int i = 0; i < vector; ++i)
                expected[i] = float(i % 7 - 3) * ((i / size) % 3);
            ifn_check(cudaMemcpy(vector == width ? query : relative, expected.data(),
                                 vector * sizeof(float), cudaMemcpyHostToDevice));
        }
        auto *reference_q = out, *reference_rel = out + width;
        ifn_check(cudaMemcpy(reference_q, query, width * sizeof(float), cudaMemcpyDeviceToDevice));
        ifn_check(cudaMemcpy(reference_rel, relative, rel * sizeof(float), cudaMemcpyDeviceToDevice));
        ifn_small_clip_queries<<<1, ifn_small_heads>>>(reference_q, reference_rel, clip, end - 1, true);
        ifn_check(cudaGetLastError());
        ifn_small_clip_one<<<dim3(ifn_small_heads, 2), ifn_small_head>>>(query, relative, clip, end - 1, true);
        ifn_check(cudaGetLastError());
        ifn_check(cudaMemcpy(expected.data(), out, (width + rel) * sizeof(float), cudaMemcpyDeviceToHost));
        ifn_check(cudaMemcpy(actual.data(), query, width * sizeof(float), cudaMemcpyDeviceToHost));
        ifn_check(cudaMemcpy(actual.data() + width, relative, rel * sizeof(float), cudaMemcpyDeviceToHost));
        if (std::memcmp(expected.data(), actual.data(), (width + rel) * sizeof(float))) {
            std::fprintf(stderr, "Clipped query mismatch at end=%d\n", end);
            return 1;
        }
    }
#endif
    cudaEvent_t start, stop;
    ifn_check(cudaEventCreate(&start));
    ifn_check(cudaEventCreate(&stop));
    for (bool global : {false, true}) {
        for (int end : {32, 129, 1023, 1024, 1039, 4096, 8192, 8193, 16384, 21800, 32768, 33, 1025, 8195, 21801}) {
#if defined(IFN_SMALL_BENCH_TEMPORAL) && defined(IFN_SMALL_SUFFIX_QUAD_TILE)
            constexpr int count = 4;
#elif defined(IFN_SMALL_BENCH_TEMPORAL)
            constexpr int count = 2;
#elif defined(IFN_SMALL_BENCH_SINGLE_QUERY)
            // Compare a single query with the original scalar path below,
            // including the 8192/8193 dispatch boundary and sliding heads.
            constexpr int count = 1;
#else
            const int count = end == 33 ? 2 : end == 1025 ? 7 : end == 8195 ? 17 : end == 21801 ? 31 :
                              end < rows ? end : rows;
#endif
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
#if defined(IFN_SMALL_DECODE_GQA) && (defined(IFN_SMALL_BENCH_SINGLE_QUERY) || \
    (defined(IFN_SMALL_BENCH_TEMPORAL) && defined(IFN_SMALL_SUFFIX_SCORES)))
            // Compare before softmax can mask a score error. Poison the
            // unused suffix of each head to catch tail writes as well.
            const int first = global ? 0 : std::max(0, pos + 1 - ifn_small_window);
            const int tiles = (end - first + 31) / 32;
            const size_t elements = size_t(count) * ifn_small_heads * capacity;
            std::vector<float> control(elements), grouped(elements);
            const size_t score_bytes = elements * sizeof(float);
            ifn_check(cudaMemset(scores, 0xff, score_bytes));
            ifn_small_score_tile<<<dim3(tiles, ifn_small_heads), 128>>>(
                query, relative, keys, bias, capacity, pos, count, global, scores);
            ifn_check(cudaGetLastError());
            ifn_check(cudaMemcpy(control.data(), scores, score_bytes, cudaMemcpyDeviceToHost));
            ifn_check(cudaMemset(scores, 0xff, score_bytes));
            ifn_small_decode_scores<count><<<dim3(tiles, ifn_small_kv_heads), 32 * ifn_small_queries_per_kv>>>(
                query, relative, keys, bias, capacity, pos, first, scores, global);
            ifn_check(cudaGetLastError());
            ifn_check(cudaMemcpy(grouped.data(), scores, score_bytes, cudaMemcpyDeviceToHost));
            if (std::memcmp(control.data(), grouped.data(), score_bytes)) {
                std::fprintf(stderr, "Score mismatch at end=%d global=%d\n", end, global);
                return 1;
            }
#endif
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
