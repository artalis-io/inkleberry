/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "projection.h"
#include "round.h"
#include "cpu/mxfp8_encode.h"
#include <math.h>

ifn_status ifn_nano_scaled_linear(const ifn_nano_scaled *m, const float *x, size_t cols, float *out,
                                  size_t rows, float *scratch) {
    if (!m || !m->weight || !m->scale || !x || !out || !scratch || !cols || cols % 32 || !rows ||
        m->cols != cols || m->rows != rows || rows > SIZE_MAX / sizeof(float) / cols)
        return IFN_INVALID_ARGUMENT;
    for (size_t i = 0; i < cols; i += 32) {
        uint8_t scale;
        if (ifn_cpu_dynamic_fp8(x + i, 32, 0, scratch + i, &scale))
            return IFN_FORMAT;
    }
    for (size_t r = 0; r < rows; r++) {
        float sum = 0;
        for (size_t i = 0; i < cols; i += 32) {
            size_t offset = r * cols + i;
            uint8_t values[32], scale;
            float w[32];
            if (ifn_cpu_pack_mxfp8(m->weight + 2 * offset, m->scale + 4 * (offset / 32), values,
                                   &scale) ||
                ifn_cpu_decode_mxfp8(values, scale, w))
                return IFN_FORMAT;
            for (size_t j = 0; j < 32; j++)
                sum += w[j] * scratch[i + j];
        }
        if (!isfinite(sum))
            return IFN_FORMAT;
        out[r] = ifn_nano_round(sum);
        if (!isfinite(out[r]))
            return IFN_FORMAT;
    }
    return IFN_OK;
}
