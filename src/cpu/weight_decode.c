/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "weight_decode.h"

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <string.h>

_Static_assert(FLT_RADIX == 2 && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128 &&
                   sizeof(float) == sizeof(uint32_t),
               "The CPU reference decoder requires binary32 float");

static bool ifn_cpu_e4m3_finite(uint8_t value) {
    return (value & 0x7fu) != 0x7fu;
}

static float ifn_cpu_e4m3(uint8_t value) {
    unsigned mantissa = value & 7u;
    int exponent = (value >> 3) & 15;
    /* E4M3FN reserves just the all-ones magnitude; exponent 15 also contains
     * finite values. Subnormals use the same exponent as the least normal. */
    float magnitude =
        exponent ? ldexpf((float)(8u + mantissa), exponent - 10) : ldexpf((float)mantissa, -9);
    return value & 0x80u ? -magnitude : magnitude;
}

ifn_status ifn_cpu_nvfp4_outer_scale(float amax, float denominator, float *out) {
    if (!out)
        return IFN_INVALID_ARGUMENT;
    if (!isfinite(amax) || signbit(amax) || !isfinite(denominator) || denominator <= 0.0f)
        return IFN_FORMAT;
    float value = amax / denominator;
    if (!isfinite(value))
        return IFN_FORMAT;
    *out = value;
    return IFN_OK;
}

ifn_status ifn_cpu_nvfp4_block_scale(uint8_t scale, float outer, float *out) {
    if (!ifn_cpu_e4m3_finite(scale) || (scale & 0x80u) || !isfinite(outer) || signbit(outer))
        return IFN_FORMAT;
    *out = ifn_cpu_e4m3(scale);
    return IFN_OK;
}

ifn_status ifn_cpu_decode_nvfp4(const uint8_t input[IFN_CPU_NVFP4_BYTES], uint8_t scale,
                                float outer, float out[IFN_CPU_NVFP4_BLOCK]) {
    static const float e2m1[] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    if (!input || !out)
        return IFN_INVALID_ARGUMENT;
    float block = 0.0f;
    ifn_status status = ifn_cpu_nvfp4_block_scale(scale, outer, &block);
    if (status)
        return status;
    float decoded[IFN_CPU_NVFP4_BLOCK];
    for (unsigned i = 0; i < IFN_CPU_NVFP4_BLOCK; i++) {
        unsigned nibble = ((unsigned)input[i / 2] >> ((i % 2) * 4)) & 15u;
        float value = e2m1[nibble & 7u];
        decoded[i] = ((nibble & 8u ? -value : value) * block) * outer;
        if (!isfinite(decoded[i]))
            return IFN_FORMAT;
    }
    memcpy(out, decoded, sizeof decoded);
    return IFN_OK;
}

ifn_status ifn_cpu_decode_mxfp8(const uint8_t input[IFN_CPU_MXFP8_BLOCK], uint8_t scale,
                                float out[IFN_CPU_MXFP8_BLOCK]) {
    if (!input || !out)
        return IFN_INVALID_ARGUMENT;
    if (scale == 255u)
        return IFN_FORMAT;
    /* For nonzero E8M0 codes the exact power of two is a normal binary32
     * value. Keep code zero on ldexpf so a subnormal multiplier is never
     * interpreted as zero on a host that enables denormals-are-zero mode. */
    uint32_t scale_bits = (uint32_t)scale << 23;
    float power;
    memcpy(&power, &scale_bits, sizeof power);
    float decoded[IFN_CPU_MXFP8_BLOCK];
    for (unsigned i = 0; i < IFN_CPU_MXFP8_BLOCK; ++i) {
        uint8_t code = input[i];
        if (!ifn_cpu_e4m3_finite(code))
            return IFN_FORMAT;
        uint32_t mantissa = code & 7u;
        uint32_t exponent = (code >> 3) & 15u;
        float magnitude;
        if (exponent) {
            /* The E4M3FN exponent bias is 7, versus 127 for binary32. */
            uint32_t bits = ((exponent + 120u) << 23) | (mantissa << 20);
            memcpy(&magnitude, &bits, sizeof magnitude);
        } else {
            magnitude = (float)mantissa * (1.0f / 512.0f);
        }
        float value = code & 128u ? -magnitude : magnitude;
        decoded[i] = scale ? value * power : ldexpf(value, -127);
        if (!isfinite(decoded[i]))
            return IFN_FORMAT;
    }
    memcpy(out, decoded, sizeof decoded);
    return IFN_OK;
}

static ifn_status ifn_cpu_decode_binary32(uint32_t bits, float *out) {
    if ((bits & UINT32_C(0x7f800000)) == UINT32_C(0x7f800000))
        return IFN_FORMAT;
    memcpy(out, &bits, sizeof bits);
    return IFN_OK;
}

ifn_status ifn_cpu_decode_bf16(const uint8_t input[2], float *out) {
    if (!input || !out)
        return IFN_INVALID_ARGUMENT;
    uint32_t bits = ((uint32_t)input[0] << 16) | ((uint32_t)input[1] << 24);
    return ifn_cpu_decode_binary32(bits, out);
}

ifn_status ifn_cpu_decode_f32(const uint8_t input[4], float *out) {
    if (!input || !out)
        return IFN_INVALID_ARGUMENT;
    uint32_t bits = (uint32_t)input[0] | ((uint32_t)input[1] << 8) | ((uint32_t)input[2] << 16) |
                    ((uint32_t)input[3] << 24);
    return ifn_cpu_decode_binary32(bits, out);
}
