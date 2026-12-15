// SPDX-License-Identifier: Apache-2.0
// One warp consumes a 16-row activation tile and eight NVFP4 output
// channels. Keep the entire dot product in one MMA accumulator. Changing
// the group size must not change the order of the K reduction.
template<bool Down>
__global__ void ifn_small_packed(const ifn_small_resident_weights *table, int id,
                                  const __half *inputs, int rows, float *output) {
    constexpr int k = Down ? ifn_small_intermediate : ifn_small_width;
    constexpr int width = ifn_small_width;
    const auto &expert = table[id];
    const int lane = threadIdx.x;
    const int group = lane / 4, pair = lane % 4;
    const int channel = blockIdx.x * 8 + group;
    const auto *w = (Down ? expert.down : expert.up) + channel * (k / 2);
    const auto *scales = (Down ? expert.down_scales : expert.up_scales) + channel * (k / 16);
    const auto *x = reinterpret_cast<const uint32_t *>(inputs);
    const int a = (group < rows ? group : 0) * (k / 2) + pair;
    const int b = (group + 8 < rows ? group + 8 : 0) * (k / 2) + pair;
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll 16
    for (int tile = 0; tile < k / 16; ++tile) {
        const auto scale = __float2half2_rn(ifn_cuda::ifn_cuda_cvt_e4m3_to_float(scales[tile]));
        const auto low = __hmul2(ifn_cuda::ifn_cuda_cvt_e2m1x2_to_half2(w[tile * 8 + pair]), scale);
        const auto high = __hmul2(ifn_cuda::ifn_cuda_cvt_e2m1x2_to_half2(w[tile * 8 + pair + 4]), scale);
        uint32_t l, h;
        memcpy(&l, &low, sizeof(l));
        memcpy(&h, &high, sizeof(h));
        ifn_cuda::ifn_cuda_mma_m16n8k16_f32_f16(d0, d1, d2, d3,
            x[a + tile * 8], x[b + tile * 8], x[a + tile * 8 + 4], x[b + tile * 8 + 4],
            l, h, d0, d1, d2, d3);
    }
    auto *out = reinterpret_cast<float2 *>(output) + blockIdx.x * 4 + pair;
    if (group < rows)
        out[group * (width / 2)] = make_float2(d0, d1);
    if (group + 8 < rows)
        out[(group + 8) * (width / 2)] = make_float2(d2, d3);
}
