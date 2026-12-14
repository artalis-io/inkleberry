// SPDX-License-Identifier: Apache-2.0
// Qualification-only candidate. Reuse the private Mini fragment implementation
// in the benchmark translation unit, without exporting it from the library.
#pragma once
#include "kernels_gemv.cu"

namespace {
constexpr int ifn_small_up_warps = 9;

template<bool NVFP4, int Rows, bool Direct = false>
__global__ void __launch_bounds__(ifn_small_up_warps * 32)
ifn_small_mma_up(const float *input, float *up, const ifn_small_resident_weights *table,
                 const ifn_small_route *routes, const int *order,
                 ifn_small_resident_weights direct = {}) {
    constexpr int fmt = NVFP4 ? 0 : 1;
    constexpr int k = ifn_small_width;
    constexpr int cb = NVFP4 ? k / 2 : k, sb = NVFP4 ? k / 16 : k / 32;
    static_assert(k % (128 * ifn_small_up_warps) == 0 && Rows <= 8);
    const int first = Rows * blockIdx.y;
    if (!Direct && !order && routes->missing)
        return;
    const int pick = order ? order[first] : first;
    constexpr int top = ifn_small_router_top;
    const auto &expert = Direct ? direct : table[routes[pick / top].ids[pick % top]];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int g = lane / 4, t = lane % 4;
    const int channel = blockIdx.x * 16 + g;
    const int row = order && g < Rows ? order[first + g] / top : 0;
    float d[4] = {};
#pragma unroll
    for (int i = 0; i < k / 128; i += ifn_small_up_warps) {
        const int c = (i + warp) * 4 + t;
        ifn_cuda::MoeFrag<fmt> f;
        ifn_cuda::ifn_cuda_moe_load_w<fmt, k>(f, expert.up + channel * cb,
                                             expert.up_scales + channel * sb, c);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int pos = row * k + c * 32 + 2 * j;
            const float a = g < Rows ? input[pos] : 0.f;
            const float b = g < Rows ? input[pos + 1] : 0.f;
            if constexpr (NVFP4) {
                const __half2 pair = __floats2half2_rn(a, b);
                memcpy(&f.x[j], &pair, sizeof(pair));
            } else {
                f.x[j] = ifn_cuda::ifn_cuda_pack_bf16x2(a, b);
            }
        }
        ifn_cuda::ifn_cuda_moe_mma_frag<fmt>(f, d);
    }

    // One writer per (selection, channel), even for non-contiguous rows.
    __shared__ float partial[ifn_small_up_warps][4][32];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        partial[warp][j][lane] = d[j];
    __syncthreads();
    if (warp != 0)
        return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int r = 2 * t + (j & 1);
        if (r < Rows) {
            float sum = 0;
#pragma unroll
            for (int w = 0; w < ifn_small_up_warps; ++w)
                sum += partial[w][j][lane];
            const int slot = order ? order[first + r] : first;
            up[slot * k + channel + (j / 2) * 8] = NVFP4 ? sum * expert.up_outer : sum;
        }
    }
}
} // namespace
