/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Small x86 qualification only. Preserve the scalar sum, vectorize independent
 * gain expansion, output products and finite checks in the second pass. */
#ifndef IFN_SMALL_FRAME_GAIN_H
#define IFN_SMALL_FRAME_GAIN_H
#include <immintrin.h>

__attribute__((target("avx512f,avx512bw")))
static ifn_status ifn_small_frame_gain(const float *input, const uint8_t *gain, size_t count, float *out) {
    if (!input || !out || count != IFN_SMALL_WIDTH)
        return IFN_INVALID_ARGUMENT;
    _Static_assert(IFN_SMALL_WIDTH % 16 == 0, "Complete gain vectors");
    float squares = 0.0f;
    for (size_t i = 0; i < count; ++i)
        squares += input[i] * input[i];
    if (!isfinite(squares))
        return IFN_FORMAT;
    const __m512 scale = _mm512_set1_ps(1.0f / sqrtf(squares / (float)count + 1e-6f));
    const __m512i exponent = _mm512_set1_epi32(0x7f800000);
    __mmask16 invalid = 0;
    for (size_t i = 0; i < count; i += 16) {
        __m512 values = _mm512_mul_ps(_mm512_loadu_ps(input + i), scale);
        if (gain) {
            __m256i bits = _mm256_loadu_si256((const __m256i *)(gain + 2*i));
            __m512i expanded = _mm512_slli_epi32(_mm512_cvtepu16_epi32(bits), 16);
            __mmask16 bad = _mm512_cmpeq_epi32_mask(_mm512_and_si512(expanded, exponent), exponent);
            invalid |= bad;
            values = _mm512_maskz_mul_ps((__mmask16)~bad, values, _mm512_castsi512_ps(expanded));
        }
        invalid |= _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(values), exponent), exponent);
        _mm512_storeu_ps(out + i, values);
    }
    return invalid ? IFN_FORMAT : IFN_OK;
}
#endif
