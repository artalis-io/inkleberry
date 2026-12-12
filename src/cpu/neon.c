/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "simd.h"
#include "weight_decode.h"
#include <arm_neon.h>
#include <math.h>
#include <string.h>

ifn_status ifn_cpu_bf16_dot_neon(const uint8_t *weights, size_t bytes, const float *input,
                                 size_t count, float *out) {
    if (!weights || !input || !out || !count || bytes % 2 || bytes / 2 != count)
        return IFN_INVALID_ARGUMENT;
    const uint32x4_t exponent = vdupq_n_u32(UINT32_C(0x7f800000));
    float sum = 0.0f;
    size_t i = 0;
    for (; count - i >= 4; i += 4) {
        uint16x4_t encoded = vreinterpret_u16_u8(vld1_u8(weights + 2 * i));
        uint32x4_t bits = vshll_n_u16(encoded, 16);
        uint32x4_t invalid = vceqq_u32(vandq_u32(bits, exponent), exponent);
        if (vmaxvq_u32(invalid))
            return IFN_FORMAT;
        float32x4_t products = vmulq_f32(vreinterpretq_f32_u32(bits), vld1q_f32(input + i));
        float ordered[4];
        vst1q_f32(ordered, products);
        for (size_t j = 0; j < 4; ++j)
            sum += ordered[j];
    }
    for (; i < count; ++i) {
        float value;
        ifn_status status = ifn_cpu_decode_bf16(weights + 2 * i, &value);
        if (status)
            return status;
        sum += value * input[i];
    }
    if (!isfinite(sum))
        return IFN_FORMAT;
    *out = sum;
    return IFN_OK;
}

ifn_status ifn_cpu_decode_nvfp4_neon(const uint8_t *input, uint8_t scale, float outer, float *out) {
    if (!input || !out)
        return IFN_INVALID_ARGUMENT;
    float block = 0.0f;
    ifn_status status = ifn_cpu_nvfp4_block_scale(scale, outer, &block);
    if (status)
        return status;
    const uint8x8_t bytes = vld1_u8(input);
    const uint8x8x2_t nibbles = vzip_u8(vand_u8(bytes, vdup_n_u8(15)), vshr_n_u8(bytes, 4));
    const uint32x4_t exponent = vdupq_n_u32(UINT32_C(0x7f800000));
    float decoded[IFN_CPU_NVFP4_BLOCK];
    for (size_t i = 0; i < 2; ++i) {
        uint16x8_t halves = vmovl_u8(nibbles.val[i]);
        for (size_t j = 0; j < 2; ++j) {
            uint32x4_t codes = vmovl_u16(j ? vget_high_u16(halves) : vget_low_u16(halves));
            uint32x4_t mag = vandq_u32(codes, vdupq_n_u32(7));
            uint32x4_t high = vshlq_n_u32(vaddq_u32(vshrq_n_u32(mag, 1), vdupq_n_u32(126)), 23);
            uint32x4_t low = vshlq_n_u32(vandq_u32(mag, vdupq_n_u32(1)), 22);
            uint32x4_t half =
                vandq_u32(vceqq_u32(mag, vdupq_n_u32(1)), vdupq_n_u32(UINT32_C(0x3f000000)));
            uint32x4_t bits = vbslq_u32(vcgeq_u32(mag, vdupq_n_u32(2)), vorrq_u32(high, low), half);
            bits = vorrq_u32(bits, vshlq_n_u32(vandq_u32(codes, vdupq_n_u32(8)), 28));
            float32x4_t values =
                vmulq_n_f32(vmulq_n_f32(vreinterpretq_f32_u32(bits), block), outer);
            uint32x4_t invalid =
                vceqq_u32(vandq_u32(vreinterpretq_u32_f32(values), exponent), exponent);
            if (vmaxvq_u32(invalid))
                return IFN_FORMAT;
            vst1q_f32(decoded + i * 8 + j * 4, values);
        }
    }
    memcpy(out, decoded, sizeof decoded);
    return IFN_OK;
}
