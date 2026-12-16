// SPDX-License-Identifier: Apache-2.0
// Standalone Small test. Match the first finite maximum or reject the row.
#include "inkling2_small_cuda_draft.cu"
#include "inkling2_small_attention_fixture.cuh"
#include <limits>

int main() {
    ifn_fixture fixture;
    float *scores = fixture.make(ifn_vocab);
    int *choice = fixture.make<int>(1);
    std::vector<float> row(ifn_vocab, -5.0f);
    auto check = [&](int expected) {
        ifn_check(cudaMemcpy(scores, row.data(), row.size() * sizeof(float), cudaMemcpyHostToDevice));
        ifn_draft_pick<<<1, 1024>>>(scores, choice);
        ifn_check(cudaGetLastError());
        int actual = -2;
        ifn_check(cudaMemcpy(&actual, choice, sizeof(actual), cudaMemcpyDeviceToHost));
        if (actual != expected) {
            std::fprintf(stderr, "expected %d, got %d\n", expected, actual);
            std::exit(2);
        }
    };
    check(0);
    row.back() = -1.0f;
    check(ifn_vocab - 1);
    row[1024] = 0.0f;
    row[1023] = -0.0f;
    check(1023);
    row[31] = row[32] = row[1055] = 3.0f;
    check(31);
    for (float value : {std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::infinity(),
                        -std::numeric_limits<float>::infinity()}) {
        row.back() = value;
        check(-1);
        row.back() = -1.0f;
        row[0] = value;
        check(-1);
        row[0] = -5.0f;
    }
    check(31);
}
