// SPDX-License-Identifier: Apache-2.0
// Pinned Small MXFP8 banks have exponent bytes 111..119. Shift by
// 12 so the smallest nonzero weight is 2^-13 and the largest is
// 448 * 16. Both the scale and the product are exact normal halves.
constexpr int ifn_mx_shift = 12;
constexpr float ifn_mx_inverse = 0x1p-12f;

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_mx_scales(const uint8_t *scales, size_t count) {
    if (!scales || !count)
        return cudaErrorInvalidValue;
    // Keep the host reduction byte-wide even for unaligned banks.
    uint8_t low = 255, high = 0;
    for (size_t i = 0; i < count; ++i) {
        low = scales[i] < low ? scales[i] : low;
        high = scales[i] > high ? scales[i] : high;
    }
    return low >= 111 && high <= 119 ? cudaSuccess : cudaErrorInvalidValue;
}

namespace {
template<bool Down>
__global__ void ifn_mx_expand(const ifn_small_resident_weights *table, int id, __half2 *out) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const auto &expert = table[id];
    const uint8_t *w = Down ? expert.down : expert.up;
    const uint8_t *scales = Down ? expert.down_scales : expert.up_scales;
    const uint2 q = reinterpret_cast<const uint2 *>(w)[row];
    const auto scale = __float2half2_rn(__uint_as_float(unsigned(scales[row / 4] + ifn_mx_shift) << 23));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_fp8x2_e4m3 pair;
        pair.__x = static_cast<uint16_t>((i < 2 ? q.x : q.y) >> (16 * (i % 2)));
        out[4 * row + i] = __hmul2(static_cast<__half2>(pair), scale);
    }
}
} // namespace
