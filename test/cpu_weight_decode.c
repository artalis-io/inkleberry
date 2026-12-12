/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "cpu/weight_decode.h"

#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static void ifn_test_nvfp4(void) {
    /* All sixteen nibbles in checkpoint order, with E4M3FN scale 1.5 and
     * per-expert scale 2. The two zeros have distinct bit representations. */
    const uint8_t bytes[] = {0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe};
    const float expected[] = {0,     1.5f,  3,  4.5f,  6,  9,  12,  18,
                              -0.0f, -1.5f, -3, -4.5f, -6, -9, -12, -18};
    float out[IFN_CPU_NVFP4_BLOCK], outer;
    assert(ifn_cpu_nvfp4_outer_scale(448.0f, 224.0f, &outer) == IFN_OK && outer == 2);
    assert(ifn_cpu_decode_nvfp4(bytes, 0x3c, outer, out) == IFN_OK);
    assert(!memcmp(out, expected, sizeof out));
    assert(ifn_cpu_decode_nvfp4(bytes, 0x7e, FLT_MAX, out) == IFN_FORMAT);
    assert(ifn_cpu_decode_nvfp4(bytes, 0x7f, outer, out) == IFN_FORMAT);
    assert(ifn_cpu_decode_nvfp4(bytes, 0x80, outer, out) == IFN_FORMAT);
    assert(ifn_cpu_decode_nvfp4(bytes, 0x38, INFINITY, out) == IFN_FORMAT);
    assert(!memcmp(out, expected, sizeof out));
    assert(ifn_cpu_nvfp4_outer_scale(-1, 1, &outer) == IFN_FORMAT);
    assert(ifn_cpu_nvfp4_outer_scale(1, 0, &outer) == IFN_FORMAT);
    assert(ifn_cpu_nvfp4_outer_scale(FLT_MAX, 0.5f, &outer) == IFN_FORMAT);
    assert(outer == 2);
    assert(ifn_cpu_decode_nvfp4(bytes, 0x01, 1, out) == IFN_OK);
    assert(out[7] == 6.0f / 512.0f);
    assert(ifn_cpu_decode_nvfp4(bytes, 0, 1, out) == IFN_OK);
    assert(out[15] == 0 && signbit(out[15]));
}

static void ifn_test_mxfp8(void) {
    /* Fixtures straddle subnormal/normal and top finite E4M3FN encodings.
     * E8M0 128 doubles them. The 25 unspecified bytes contribute zero. */
    uint8_t bytes[IFN_CPU_MXFP8_BLOCK] = {0x01, 0x07, 0x08, 0x38, 0x80, 0x78, 0xfe};
    const float expected[IFN_CPU_MXFP8_BLOCK] = {1.0f / 256, 7.0f / 256, 1.0f / 32, 2,
                                                 -0.0f,      512,        -896};
    float out[IFN_CPU_MXFP8_BLOCK];
    assert(ifn_cpu_decode_mxfp8(bytes, 128, out) == IFN_OK);
    assert(!memcmp(out, expected, sizeof out));
    assert(ifn_cpu_decode_mxfp8(bytes, 255, out) == IFN_FORMAT);
    assert(ifn_cpu_decode_mxfp8(bytes, 254, out) == IFN_FORMAT);
    bytes[sizeof bytes - 1] = 0xff;
    assert(ifn_cpu_decode_mxfp8(bytes, 127, out) == IFN_FORMAT);
    assert(!memcmp(out, expected, sizeof out));
    bytes[sizeof bytes - 1] = 0;
    assert(ifn_cpu_decode_mxfp8(bytes, 0, out) == IFN_OK);
    assert(out[3] == FLT_MIN / 2);
    assert(out[5] == FLT_MIN * 128);
}

static void ifn_test_mxfp8_all_encodings(void) {
    for (unsigned scale = 0; scale <= UINT8_MAX; ++scale) {
        for (unsigned code = 0; code <= UINT8_MAX; ++code) {
            uint8_t input[IFN_CPU_MXFP8_BLOCK];
            memset(input, (int)code, sizeof input);
            float actual[IFN_CPU_MXFP8_BLOCK] = {23.0f};
            float expected[IFN_CPU_MXFP8_BLOCK] = {23.0f};
            ifn_status status = IFN_FORMAT;
            if (scale != UINT8_MAX && (code & 0x7fu) != 0x7fu) {
                unsigned mantissa = code & 7u;
                int exponent = (int)((code >> 3) & 15u);
                float magnitude = exponent ? ldexpf((float)(8u + mantissa), exponent - 10)
                                           : ldexpf((float)mantissa, -9);
                float value = ldexpf((code & 128u) ? -magnitude : magnitude, (int)scale - 127);
                if (isfinite(value)) {
                    status = IFN_OK;
                    for (size_t i = 0; i < IFN_CPU_MXFP8_BLOCK; ++i)
                        expected[i] = value;
                }
            }
            assert(ifn_cpu_decode_mxfp8(input, (uint8_t)scale, actual) == status);
            assert(memcmp(actual, expected, sizeof actual) == 0);
        }
    }
}

static void ifn_test_checkpoint_floats(void) {
    const uint8_t bf16[] = {0x80, 0x3f}, f32[] = {0, 0, 0x60, 0xc0};
    const uint8_t bf16_inf[] = {0x80, 0x7f}, f32_nan[] = {0, 0, 0xc0, 0x7f};
    const uint8_t bf16_negative_zero[] = {0, 0x80};
    float out;
    assert(ifn_cpu_decode_bf16(bf16, &out) == IFN_OK && out == 1);
    assert(ifn_cpu_decode_f32(f32, &out) == IFN_OK && out == -3.5f);
    assert(ifn_cpu_decode_bf16(bf16_inf, &out) == IFN_FORMAT);
    assert(ifn_cpu_decode_f32(f32_nan, &out) == IFN_FORMAT);
    assert(out == -3.5f);
    assert(ifn_cpu_decode_bf16(bf16_negative_zero, &out) == IFN_OK && out == 0 && signbit(out));
    assert(ifn_cpu_decode_f32(NULL, &out) == IFN_INVALID_ARGUMENT);
}

int main(void) {
    ifn_test_nvfp4();
    ifn_test_mxfp8();
    ifn_test_mxfp8_all_encodings();
    ifn_test_checkpoint_floats();
    puts("CPU reference weights: nibble order, all 65,536 MXFP8 encodings, checkpoint floats and "
         "finite output passed");
    return 0;
}
