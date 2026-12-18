// SPDX-License-Identifier: Apache-2.0
// Qualification-only candidate. Reuse the private Mini fragment implementation
// in the benchmark translation unit, without exporting it from the library.
#pragma once
#include "kernels_gemv.cu"

namespace {
constexpr int ifn_small_mma_warps = 9;

// Pack once per input row instead of converting it in every output block.
// Down rows are indexed by pick. In a split sweep only these slots are live.
template<bool NVFP4, int Width>
__global__ void ifn_small_pack_operand(const float *input, float *packed, const int *order) {
    static_assert(Width % 256 == 0);
    const int row = order ? order[blockIdx.y] : blockIdx.y;
    const int index = row * (Width / 2) + blockIdx.x * blockDim.x + threadIdx.x;
    const float2 pair = reinterpret_cast<const float2 *>(input)[index];
    if constexpr (NVFP4) {
        const __half2 bits = __floats2half2_rn(pair.x, pair.y);
        memcpy(packed + index, &bits, sizeof(bits));
    } else {
        const auto bits = ifn_cuda::ifn_cuda_pack_bf16x2(pair.x, pair.y);
        memcpy(packed + index, &bits, sizeof(bits));
    }
}

template<bool NVFP4, int Rows, bool Down, bool Direct = false, bool Packed = false>
__global__ void __launch_bounds__(ifn_small_mma_warps * 32)
ifn_small_mma_linear(const float *input, float *output, const ifn_small_resident_weights *table,
                 const ifn_small_route *routes, const int *order,
                 ifn_small_resident_weights direct = {}, const int2 *ranges = nullptr) {
    constexpr int fmt = NVFP4 ? 0 : 1;
    constexpr int k = Down ? ifn_small_intermediate : ifn_small_width;
    constexpr int cb = NVFP4 ? k / 2 : k, sb = NVFP4 ? k / 16 : k / 32;
    static_assert(k % (128 * ifn_small_mma_warps) == 0 && Rows <= 8);
    int first = Rows * blockIdx.y, active = Rows;
    if constexpr (Rows == 8) {
        const int2 tile = ranges[blockIdx.y];
        first = tile.x;
        active = tile.y;
    }
    if (!Direct && !order && routes->missing)
        return;
    const int pick = order ? order[first] : first;
    constexpr int top = ifn_small_router_top;
    const auto &expert = Direct ? direct : table[routes[pick / top].ids[pick % top]];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int g = lane / 4, t = lane % 4;
    const int channel = blockIdx.x * 16 + g;
    // Up reads a token row. Down reads the activation of this expert
    // selection, including the scalar grid where blockIdx.y is the slot.
    const int selection = order ? order[first + (g < active ? g : 0)] : first;
    const int row = Down ? selection : selection / top;
    const auto *codes = Down ? expert.down : expert.up;
    const auto *scales = Down ? expert.down_scales : expert.up_scales;
    float d[4] = {};
#pragma unroll
    for (int i = 0; i < k / 128; i += ifn_small_mma_warps) {
        const int c = (i + warp) * 4 + t;
        ifn_cuda::MoeFrag<fmt> f;
        ifn_cuda::ifn_cuda_moe_load_w<fmt, k>(f, codes + channel * cb,
                                             scales + channel * sb, c);
        if constexpr (Packed) {
            // Inactive columns can read the first valid row. They never store.
            const auto *x = reinterpret_cast<const uint4 *>(input + row * (k / 2)) + c * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 q = x[j];
                memcpy(f.x + j * 4, &q, sizeof(q));
            }
        } else {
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
        }
        ifn_cuda::ifn_cuda_moe_mma_frag<fmt>(f, d);
    }

    // One writer per (selection, channel), even for non-contiguous rows.
    __shared__ float partial[ifn_small_mma_warps][4][32];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        partial[warp][j][lane] = d[j];
    __syncthreads();
    if (warp != 0)
        return;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int r = 2 * t + (j & 1);
        if (r < active) {
            float sum = 0;
#pragma unroll
            for (int w = 0; w < ifn_small_mma_warps; ++w)
                sum += partial[w][j][lane];
            const int slot = order ? order[first + r] : first;
            output[slot * ifn_small_width + channel + (j / 2) * 8] =
                NVFP4 ? sum * (Down ? expert.down_outer : expert.up_outer) : sum;
        }
    }
}
} // namespace
