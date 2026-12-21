/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "cpu/operators.h"
#if defined(IFN_INKLING_HIDDEN) || defined(IFN_SMALL_MODEL_HIDDEN)
#error "Reusable operators must compile without model geometry"
#endif
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static void ifn_test_bf16_simd(ifn_cpu_bf16_dot_fn dot) {
    enum { IFN_TEST_COLUMNS = 2331 };

    uint8_t unaligned[1 + 2 * IFN_TEST_COLUMNS];
    uint8_t *weights = unaligned + 1;
    float input[IFN_TEST_COLUMNS];
    uint32_t seed = 20801;
    for (size_t i = 0; i < IFN_TEST_COLUMNS; ++i) {
        seed = (seed * UINT32_C(1664525)) + UINT32_C(1013904223);
        /* Signed fractions with exponents both above and below one. */
        uint16_t bits = (uint16_t)(((seed >> 24) & 0x80) << 8);
        bits |= (uint16_t)(((seed >> 16) % 40 + 100) << 7);
        bits |= (uint16_t)((seed >> 8) & 0x7f);
        weights[2 * i] = (uint8_t)bits;
        weights[2 * i + 1] = (uint8_t)(bits >> 8);
        input[i] = (float)((int32_t)(seed & 0x3ff) - 512) / 512.0f;
    }
    for (size_t n = 1; n <= IFN_TEST_COLUMNS; ++n) {
        float expected, actual;
        assert(ifn_cpu_bf16_dot(weights, 2 * n, input, n, &expected) == IFN_OK);
        assert(dot(weights, 2 * n, input, n, &actual) == IFN_OK);
        assert(memcmp(&actual, &expected, sizeof actual) == 0);
    }
    for (uint32_t pattern = 0; pattern <= UINT16_MAX; pattern += 8) {
        uint8_t all_bits[16];
        const float samples[] = {0.25f, -0.125f, -0.25f, 0.125f, 0.25f, 0.125f, -0.25f, -0.125f};
        for (size_t j = 0; j < 8; ++j) {
            uint32_t bits = pattern + (uint32_t)j;
            all_bits[2 * j] = (uint8_t)bits;
            all_bits[2 * j + 1] = (uint8_t)(bits >> 8);
        }
        float expected = 13.0f, actual = 13.0f;
        assert(ifn_cpu_bf16_dot(all_bits, sizeof all_bits, samples, 8, &expected) ==
               dot(all_bits, sizeof all_bits, samples, 8, &actual));
        assert(memcmp(&actual, &expected, sizeof actual) == 0);
    }
    for (size_t i = 0; i < 17; ++i) {
        uint8_t saved[2];
        memcpy(saved, weights + 2 * i, 2);
        weights[2 * i] = 0x80;
        weights[2 * i + 1] = 0x7f;
        float actual = 13.0f;
        assert(dot(weights, 34, input, 17, &actual) == IFN_FORMAT && actual == 13.0f);
        memcpy(weights + 2 * i, saved, 2);
    }
    float actual = 13.0f;
    assert(dot(weights, 33, input, 17, &actual) == IFN_INVALID_ARGUMENT && actual == 13.0f);
    input[7] = NAN;
    assert(dot(weights, 34, input, 17, &actual) == IFN_FORMAT && actual == 13.0f);
}

static void ifn_test_nvfp4_simd(ifn_cpu_nvfp4_fn decode) {
    const float outers[] = {0.0f, FLT_TRUE_MIN, 0.125f, 1.0f, FLT_MAX, -0.0f, NAN};
    for (unsigned byte = 0; byte <= UINT8_MAX; ++byte) {
        uint8_t input[IFN_CPU_NVFP4_BYTES];
        for (size_t i = 0; i < sizeof input; ++i)
            input[i] = (uint8_t)(byte + 29u * i);
        for (unsigned scale = 0; scale <= UINT8_MAX; ++scale) {
            for (size_t i = 0; i < sizeof outers / sizeof *outers; ++i) {
                float reference[IFN_CPU_NVFP4_BLOCK], actual[IFN_CPU_NVFP4_BLOCK];
                for (size_t j = 0; j < IFN_CPU_NVFP4_BLOCK; ++j)
                    reference[j] = actual[j] = 13.0f;
                assert(ifn_cpu_decode_nvfp4(input, (uint8_t)scale, outers[i], reference) ==
                       decode(input, (uint8_t)scale, outers[i], actual));
                assert(memcmp(reference, actual, sizeof actual) == 0);
            }
        }
    }
}

/* Deliberately unrelated to either checkpoint's dimensions. */
static void ifn_test_operator_composition(ifn_cpu_bf16_dot_fn dot) {
    const uint8_t rows[] = {0, 0x3f, 0, 0x40, 0, 0xbf, 0, 0x3f, 0, 0x40, 0, 0xbf};
    const float input[] = {2.0f, 3.0f, 4.0f};
    float scores[2] = {0};
    size_t chosen[2];
    assert(ifn_cpu_linear(dot, rows, 2, input, 3, scores) == IFN_OK);
    assert(scores[0] == 5.0f && scores[1] == scores[0]);
    ifn_cpu_route_select(scores, 2, 2, chosen);
    assert(chosen[0] == 0 && chosen[1] == 1);
}

int main(void) {
#ifdef IFN_CPU_HAVE_AVX2
    if (ifn_cpu_avx2_available()) {
        ifn_test_bf16_simd(ifn_cpu_bf16_dot_avx2);
        ifn_test_operator_composition(ifn_cpu_bf16_dot_avx2);
        ifn_test_nvfp4_simd(ifn_cpu_decode_nvfp4_avx2);
        puts("AVX2 BF16 products and NVFP4 blocks agree bit-for-bit with scalar FP32");
        return 0;
    }
#endif
#ifdef IFN_CPU_HAVE_NEON
    if (ifn_cpu_neon_available()) {
        ifn_test_bf16_simd(ifn_cpu_bf16_dot_neon);
        ifn_test_operator_composition(ifn_cpu_bf16_dot_neon);
        ifn_test_nvfp4_simd(ifn_cpu_decode_nvfp4_neon);
        puts("NEON BF16 products and NVFP4 blocks agree bit-for-bit with scalar FP32");
        return 0;
    }
#endif
    ifn_test_bf16_simd(ifn_cpu_bf16_dot);
    ifn_test_operator_composition(ifn_cpu_bf16_dot);
    ifn_test_nvfp4_simd(ifn_cpu_decode_nvfp4);
    puts("SIMD plan unavailable on this build or host; scalar fixture passed");
    return 0;
}
