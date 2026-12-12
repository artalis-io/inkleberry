/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "simd.h"
#include "weight_decode.h"
#include <immintrin.h>
#include <math.h>
#include <string.h>

ifn_status ifn_cpu_bf16_dot_avx2(const uint8_t *weights, size_t bytes, const float *input,
                                 size_t count, float *out) {
    if (!weights || !input || !out || !count || bytes % 2 || bytes / 2 != count)
        return IFN_INVALID_ARGUMENT;
    const __m256i exponent = _mm256_set1_epi32(0x7f800000);
    float sum = 0.0f;
    size_t i = 0;
    for (; count - i >= 8; i += 8) {
        __m128i encoded;
        memcpy(&encoded, weights + 2 * i, sizeof encoded);
        __m256i bits = _mm256_slli_epi32(_mm256_cvtepu16_epi32(encoded), 16);
        __m256i invalid = _mm256_cmpeq_epi32(_mm256_and_si256(bits, exponent), exponent);
        if (_mm256_movemask_epi8(invalid))
            return IFN_FORMAT;
        __m256 products = _mm256_mul_ps(_mm256_castsi256_ps(bits), _mm256_loadu_ps(input + i));
        float ordered[8];
        _mm256_storeu_ps(ordered, products);
        /* Keep the same FP32 reduction order as the scalar reference. */
        for (size_t j = 0; j < 8; ++j)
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

ifn_status ifn_cpu_decode_nvfp4_avx2(const uint8_t *input, uint8_t scale, float outer, float *out) {
    if (!input || !out)
        return IFN_INVALID_ARGUMENT;
    float block = 0.0f;
    ifn_status status = ifn_cpu_nvfp4_block_scale(scale, outer, &block);
    if (status)
        return status;
    const __m256 table = _mm256_setr_ps(0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f);
    const __m128i mask = _mm_set1_epi8(15);
    const __m128i bytes = _mm_loadl_epi64((const __m128i *)(const void *)input);
    __m128i nibbles = _mm_unpacklo_epi8(_mm_and_si128(bytes, mask),
                                        _mm_and_si128(_mm_srli_epi16(bytes, 4), mask));
    const __m256i exponent = _mm256_set1_epi32(0x7f800000);
    float decoded[IFN_CPU_NVFP4_BLOCK];
    for (size_t i = 0; i < IFN_CPU_NVFP4_BLOCK; i += 8) {
        __m256i codes = _mm256_cvtepu8_epi32(nibbles);
        __m256 magnitude = _mm256_permutevar8x32_ps(table, codes);
        __m256i sign = _mm256_slli_epi32(_mm256_and_si256(codes, _mm256_set1_epi32(8)), 28);
        __m256 values = _mm256_xor_ps(magnitude, _mm256_castsi256_ps(sign));
        values = _mm256_mul_ps(_mm256_mul_ps(values, _mm256_set1_ps(block)), _mm256_set1_ps(outer));
        __m256i invalid =
            _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(values), exponent), exponent);
        if (_mm256_movemask_epi8(invalid))
            return IFN_FORMAT;
        _mm256_storeu_ps(decoded + i, values);
        nibbles = _mm_srli_si128(nibbles, 8);
    }
    memcpy(out, decoded, sizeof decoded);
    return IFN_OK;
}
