/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "cpu/nemochonk/projection.h"
#include <math.h>

int main(void) {
    uint8_t w[256] = {0}, s[16] = {0};
    float x[64] = {0}, out[2], tmp[64];
    ifn_nano_scaled m = {w, s, 2, 64};
    for (size_t i = 0; i < 4; i++) {
        s[4 * i + 2] = 128;
        s[4 * i + 3] = 63;
        w[64 * i] = 128;
        w[64 * i + 1] = i < 2 ? 63 : 191;
    }
    x[0] = 1.01f;
    x[32] = 2;
    s[14] = 0;
    s[15] = 59; /* 2^-9, clamps -1 to -448/512 */
    if (ifn_nano_scaled_linear(&m, x, 64, out, 2, tmp) || tmp[0] != 1 || out[0] != 3 ||
        out[1] != -2.75f)
        return 1;
    if (ifn_nano_scaled_linear(&m, x, 32, out, 2, tmp) != IFN_INVALID_ARGUMENT ||
        ifn_nano_scaled_linear(&m, x, 64, out, 1, tmp) != IFN_INVALID_ARGUMENT)
        return 1;
    s[12] = 1;
    if (ifn_nano_scaled_linear(&m, x, 64, out, 2, tmp) != IFN_FORMAT)
        return 1;
    s[12] = 0;
    x[63] = NAN;
    return ifn_nano_scaled_linear(&m, x, 64, out, 2, tmp) != IFN_FORMAT;
}
