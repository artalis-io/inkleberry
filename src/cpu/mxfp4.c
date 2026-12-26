/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "mxfp4.h"
#include <float.h>
#include <math.h>
#include <string.h>

ifn_status ifn_cpu_decode_mxfp4(const uint8_t input[IFN_MXFP4_BLOCK_BYTES], uint8_t scale,
                                float out[IFN_MXFP4_BLOCK_VALUES]) {
    static const float magnitude[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    if (!input || !out)
        return IFN_INVALID_ARGUMENT;
    if (scale == 255)
        return IFN_FORMAT;
    float block[IFN_MXFP4_BLOCK_VALUES];
    for (unsigned i = 0; i < IFN_MXFP4_BLOCK_VALUES; i++) {
        unsigned code = ((unsigned)input[i / 2] >> (4 * (i % 2))) & 15u;
        double value = ldexp(magnitude[code & 7u], (int)scale - 127);
        if (value > FLT_MAX)
            return IFN_FORMAT;
        block[i] = (float)(code & 8u ? -value : value);
    }
    memcpy(out, block, sizeof block);
    return IFN_OK;
}

ifn_status ifn_cpu_mxfp4_linear(const uint8_t *weights, size_t bytes, const uint8_t *scales,
                                size_t scale_bytes, const float *input, size_t cols, float *out,
                                size_t rows) {
    if (!weights || !scales || !input || !out || !cols || !rows || cols % IFN_MXFP4_BLOCK_VALUES)
        return IFN_INVALID_ARGUMENT;
    if (rows > SIZE_MAX / cols || cols > SIZE_MAX / sizeof *input || rows > SIZE_MAX / sizeof *out)
        return IFN_LIMIT;
    size_t blocks = cols / IFN_MXFP4_BLOCK_VALUES;
    if (scale_bytes != rows * blocks || bytes != scale_bytes * IFN_MXFP4_BLOCK_BYTES)
        return IFN_FORMAT;
    for (size_t r = 0; r < rows; r++) {
        float sum = 0;
        for (size_t b = 0; b < blocks; b++) {
            float decoded[IFN_MXFP4_BLOCK_VALUES];
            size_t i = r * blocks + b;
            ifn_status status =
                ifn_cpu_decode_mxfp4(weights + i * IFN_MXFP4_BLOCK_BYTES, scales[i], decoded);
            if (status)
                return status;
            for (size_t j = 0; j < IFN_MXFP4_BLOCK_VALUES; j++)
                sum += decoded[j] * input[b * IFN_MXFP4_BLOCK_VALUES + j];
        }
        if (!isfinite(sum))
            return IFN_FORMAT;
        out[r] = sum;
    }
    return IFN_OK;
}
