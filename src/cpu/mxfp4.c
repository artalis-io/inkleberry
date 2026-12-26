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
