// SPDX-License-Identifier: Apache-2.0
// Check every pick index when one device owns every expert in an 8K pass.
#include "inkling2_small_cuda_projections.cu"
#include <vector>

namespace {
__global__ void ifn_count_picks(unsigned *counts) {
    atomicAdd(counts + ifn_small_pick_row(), 1u);
}
} // namespace

int main() {
    constexpr int limit = ifn_small_prompt_work::picks;
    static_assert(limit == 65536);
    std::vector<unsigned> counts(limit);
    unsigned *device = nullptr;
    if (cudaMalloc(&device, limit * sizeof(unsigned)))
        return 1;
    int result = 0;
    for (int n : {1, 32767, 32768, 32769, 65534, 65535, limit}) {
        if (cudaMemset(device, 0, limit * sizeof(unsigned))) {
            result = 2;
            break;
        }
        ifn_count_picks<<<ifn_small_pick_grid(1, n), 1>>>(device);
        if (cudaGetLastError() || cudaMemcpy(counts.data(), device, limit * sizeof(unsigned),
                                              cudaMemcpyDeviceToHost)) {
            result = 3;
            break;
        }
        for (int i = 0; i < limit; ++i)
            if (counts[i] != unsigned(i < n))
                result = 4;
    }
    return cudaFree(device) ? 5 : result;
}
