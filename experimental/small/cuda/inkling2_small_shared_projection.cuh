// SPDX-License-Identifier: Apache-2.0
// Small NVFP4 full tiles only. The caller packs 16 picks of one expert per tile.
// Four warps share the same four output channels. Each warp consumes a
// separate quartet of rows with the original lane assignment and FP32 order.
#if !defined(IFN_SMALL_EXPERT_CHANNELS) || defined(IFN_SMALL_MMA_UP)
#error "Use the four-channel exact reference"
#endif

template<int Steps>
__global__ void ifn_shared_projection(const ifn_small_prompt_work *p, const ifn_small_resident_weights *table,
                                      const int *order, bool down, float *output) {
    constexpr int width = 64 * Steps;
    static_assert(ifn_small_intermediate % width == 0 && ifn_small_width % width == 0);
    __shared__ float2 decoded[Steps][4][32];
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int first = blockIdx.y * 16;
    const int pick = order[first];
    const auto &expert = table[p->routes[pick / 8].ids[pick % 8]];
    const auto weights = down ? expert.down : expert.up;
    const auto scales = down ? expert.down_scales : expert.up_scales;
    const float outer = down ? expert.down_outer : expert.up_outer;
    const int cols = down ? ifn_small_intermediate : ifn_small_width;
    const int base = (4 * blockIdx.x + warp) * cols;
    const float *x[4];
    int slots[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        slots[i] = order[first + warp * 4 + i];
        x[i] = down ? p->activation + slots[i] * cols : p->input + (slots[i] / 8) * cols;
    }
    float sum[4][4] = {};
    for (int start = 2 * lane; start < cols; start += width) {
        // Each warp produces one channel for all four consumer warps.
#pragma unroll
        for (int s = 0; s < Steps; ++s) {
            const int pos = base + start + s * 64;
            const float2 pair = __half22float2(ifn_cuda::ifn_cuda_cvt_e2m1x2_to_half2(weights[pos / 2]));
            const float scale = ifn_cuda::ifn_cuda_cvt_e4m3_to_float(scales[pos / 16]);
            decoded[s][warp][lane] = make_float2((pair.x * scale) * outer, (pair.y * scale) * outer);
        }
        __syncthreads();
#pragma unroll
        for (int s = 0; s < Steps; ++s) {
            const int k = start + s * 64;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 w = decoded[s][j][lane];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sum[j][i] = fmaf(w.x, x[i][k], sum[j][i]);
                    sum[j][i] = fmaf(w.y, x[i][k+1], sum[j][i]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float result = ifn_cuda::ifn_cuda_warp_sum(sum[j][i]);
            if (!lane)
                output[slots[i] * ifn_small_width + blockIdx.x * 4 + j] = result;
        }
    }
}
