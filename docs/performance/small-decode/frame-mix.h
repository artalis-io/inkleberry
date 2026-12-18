/* SPDX-License-Identifier: Apache-2.0
 * Small measurement host only. Parallelize channels, preserving the
 * scalar multiplication and addition order within each channel. */
__attribute__((target("avx512f")))
static void ifn_small_frame_mix(float *out, const float *const *rows,
                                const float *scores, float total, size_t count) {
    _Static_assert(IFN_SMALL_WIDTH % 64 == 0, "Complete depth vectors");
    float weights[IFN_SMALL_BLOCKS + 1];
    for (size_t k = 0; k < count; ++k)
        weights[k] = scores[k] / total;
    for (size_t d = 0; d < IFN_SMALL_WIDTH; d += 64) {
        __m512 sum[4] = {0};
        for (size_t k = 0; k < count; ++k) {
            const __m512 w = _mm512_set1_ps(weights[k]);
            for (size_t j = 0; j < 4; ++j) {
                const __m512 x = _mm512_loadu_ps(rows[k] + d + j * 16);
                sum[j] = _mm512_add_ps(sum[j], _mm512_mul_ps(w, x));
            }
        }
        for (size_t j = 0; j < 4; ++j)
            _mm512_storeu_ps(out + d + j * 16, sum[j]);
    }
}
