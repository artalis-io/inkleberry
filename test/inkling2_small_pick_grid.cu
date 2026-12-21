// SPDX-License-Identifier: Apache-2.0
// Check every pick index when one device owns every expert in a full pass.
#include "../experimental/small/cuda/inkling2_small_cuda_projections.cu"
#include <vector>

namespace {
constexpr int columns = 3;
__global__ void ifn_count_picks(unsigned *counts) {
    atomicAdd(counts + ifn_small_pick_row() * columns + ifn_small_pick_column(), 1u);
}
} // namespace

int main() {
    constexpr int limit = ifn_small_prompt_work::picks;
    static_assert(limit == 65536 || limit == 131072);
    std::vector<unsigned> counts(limit * columns);
    unsigned *device = nullptr;
    if (cudaMalloc(&device, counts.size() * sizeof(unsigned)))
        return 1;
    int result = 0;
    for (int n : {1, 32767, 32768, 32769, 65534, 65535, 65536, 65537, 98317, 131071, 131072}) {
        if (n > limit)
            continue;
        if (cudaMemset(device, 0, counts.size() * sizeof(unsigned))) {
            result = 2;
            break;
        }
        ifn_count_picks<<<ifn_small_pick_grid(columns, n), 1>>>(device);
        if (cudaGetLastError() || cudaMemcpy(counts.data(), device, counts.size() * sizeof(unsigned),
                                              cudaMemcpyDeviceToHost)) {
            result = 3;
            break;
        }
        for (int i = 0; i < limit * columns; ++i)
            if (counts[i] != unsigned(i < n * columns))
                result = 4;
    }
    return cudaFree(device) ? 5 : result;
}
