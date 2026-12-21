// SPDX-License-Identifier: Apache-2.0
// Check every finite positive E4M3 scale (including zero) and packed
// E2M1 byte against the scalar-store reference on both matrix shapes.
#include "../experimental/small/cuda/inkling2_small_cuda_projections.cu"
#include <cstdio>
#include <vector>

namespace {
constexpr int elements = ifn_small_width * ifn_small_width;

template<bool Down>
int ifn_check_unpack(const ifn_small_resident_weights *table, __half2 *out) {
    constexpr int n = Down ? elements / 2 : elements;
    std::vector<uint16_t> ref(n), actual(n);
    ifn_tc_unpack<Down, false><<<n / 4096, 256>>>(table, 0, out);
    if (cudaGetLastError() || cudaMemcpy(ref.data(), out, n * 2, cudaMemcpyDeviceToHost))
        return 2;
    if (cudaMemset(out, 0xff, n * 2))
        return 3;
    ifn_tc_unpack<Down, true><<<n / 2048, 256>>>(table, 0, out);
    if (cudaGetLastError() || cudaMemcpy(actual.data(), out, n * 2, cudaMemcpyDeviceToHost) || ref != actual)
        return 4;
    return 0;
}
} // namespace

int main() {
    std::vector<uint8_t> data(elements / 2 + elements / 16);
    for (int i = 0; i < elements / 2; ++i)
        data[i] = uint8_t(i / 8 + (i % 8) * 31);
    for (int i = 0; i < elements / 16; ++i)
        data[elements / 2 + i] = (i / 256) % 127;
    uint8_t *weights = nullptr;
    __half2 *out = nullptr;
    ifn_small_resident_weights *table = nullptr;
    if (cudaMalloc(&weights, data.size()) || cudaMalloc(&out, elements * 2) ||
        cudaMalloc(&table, sizeof(*table)))
        return 1;
    const auto *scales = weights + elements / 2;
    const ifn_small_resident_weights row{weights, scales, weights + elements / 4, scales, 1.f, 1.f, 1};
    if (cudaMemcpy(weights, data.data(), data.size(), cudaMemcpyHostToDevice) ||
        cudaMemcpy(table, &row, sizeof(row), cudaMemcpyHostToDevice))
        return 1;
    int result = ifn_check_unpack<false>(table, out);
    if (!result)
        result = ifn_check_unpack<true>(table, out);
    if (cudaFree(table) || cudaFree(out) || cudaFree(weights))
        return 5;
    if (!result)
        std::puts("NVFP4 expansions agree bitwise on both projections");
    return result;
}
