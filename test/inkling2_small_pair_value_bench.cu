// SPDX-License-Identifier: Apache-2.0
// Isolate the ordered value sum with different KV banks, strides and positions.
#include "../experimental/small/cuda/inkling2_small_cuda_attention.cu"
#include "inkling2_small_attention_fixture.cuh"

int main() {
    ifn_fixture data;
    constexpr int width = 2 * ifn_small_q;
    constexpr int capacity = 32768;
    const auto *gate = data.make(width);
    auto *out = data.make(width);
    std::vector<float> expected(width), actual(width);
    ifn_small_value_lane lanes[2];
    for (int i = 0; i < 2; ++i) {
        const int stride = capacity - i;
        lanes[i] = {data.make(stride * ifn_small_heads), data.make(stride * ifn_small_kv), stride, 0};
    }
    const dim3 block(32, 8);
    cudaEvent_t start, stop;
    ifn_check(cudaEventCreate(&start));
    ifn_check(cudaEventCreate(&stop));
    for (bool global : {false, true}) {
        for (int end : {1024, 1025, 8192, 8193, 21800, 32768}) {
            lanes[0].position = end - 1;
            lanes[1].position = end == 1024 ? 1023 : end == 21800 ? 1024 : end - 2;
            for (int rep = -3; rep < 12; ++rep) {
                float elapsed[2];
                for (int j = 0; j < 2; ++j) {
                    // Alternate launch order after recording the reference.
                    const int paired = j ^ ((rep + 3) & 1);
                    ifn_check(cudaMemsetAsync(out, 0xff, width * sizeof(float)));
                    ifn_check(cudaEventRecord(start));
                    if (paired) {
                        ifn_small_pair_values<<<dim3(ifn_small_heads, ifn_small_head / 32, 2), block>>>(
                            lanes[0], lanes[1], gate, out, global);
                    } else {
                        for (int i = 0; i < 2; ++i) {
                            const auto lane = lanes[i];
                            ifn_small_value_products<<<dim3(ifn_small_heads, ifn_small_head / 32), block>>>(
                                lane.scores, lane.values, gate + i * ifn_small_q, out + i * ifn_small_q,
                                lane.capacity, lane.position, global);
                        }
                    }
                    ifn_check(cudaGetLastError());
                    ifn_check(cudaEventRecord(stop));
                    ifn_check(cudaEventSynchronize(stop));
                    ifn_check(cudaEventElapsedTime(&elapsed[paired], start, stop));
                    ifn_check(cudaMemcpy(actual.data(), out, width * sizeof(float), cudaMemcpyDeviceToHost));
                    if (rep == -3 && !paired) {
                        for (float v : actual)
                            if (!std::isfinite(v))
                                return 1;
                        expected = actual;
                    }
                    if (std::memcmp(expected.data(), actual.data(), width * sizeof(float))) {
                        std::fprintf(stderr, "Value mismatch end=%d global=%d rep=%d paired=%d\n",
                                     end, global, rep, paired);
                        return 1;
                    }
                }
                if (rep >= 0)
                    std::printf("%d %d %d %.6f %.6f\n", global, end, lanes[1].position + 1, elapsed[0], elapsed[1]);
            }
        }
    }
    ifn_check(cudaEventDestroy(stop));
    ifn_check(cudaEventDestroy(start));
}
