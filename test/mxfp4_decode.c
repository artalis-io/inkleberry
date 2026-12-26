/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "cpu/mxfp4.h"
#include <float.h>
#include <math.h>
#include <string.h>

static double ifn_value(unsigned nibble, unsigned scale) {
    int exponent = (int)((nibble >> 1) & 3);
    double fraction = (nibble & 1) * 0.5;
    double x = exponent ? (1.0 + fraction) * pow(2.0, exponent - 1) : fraction;
    return (nibble & 8 ? -x : x) * pow(2.0, (int)scale - 127);
}

int main(void) {
    uint8_t packed[16];
    float actual[32];
    for (unsigned s = 0; s < 256; ++s) {
        for (unsigned byte = 0; byte < 256; ++byte) {
            memset(packed, (int)byte, sizeof packed);
            double lo = ifn_value(byte % 16, s), hi = ifn_value(byte / 16, s);
            int invalid = s == 255 || fabs(lo) > FLT_MAX || fabs(hi) > FLT_MAX;
            for (size_t i = 0; i < 32; ++i)
                actual[i] = 77;
            if (ifn_cpu_decode_mxfp4(packed, (uint8_t)s, actual) !=
                (ifn_status)(invalid ? IFN_FORMAT : IFN_OK))
                return 1;
            for (size_t i = 0; i < 32; ++i) {
                double expected = invalid ? 77 : (i % 2 ? hi : lo);
                if (actual[i] != expected || !!signbit(actual[i]) != !!signbit(expected))
                    return 1;
            }
        }
    }
    for (unsigned i = 0; i < 16; ++i)
        packed[i] = (uint8_t)i;
    if (ifn_cpu_decode_mxfp4(packed, 127, actual))
        return 1;
    for (unsigned i = 0; i < 16; ++i)
        if (actual[2 * i] != ifn_value(i, 127) || actual[2 * i + 1] != 0)
            return 1;
    uint8_t scales[2] = {127, 128};
    float x[32] = {0};
    x[2] = 1;
    if (ifn_cpu_mxfp4_linear(packed, 16, scales, 1, x, 32, actual, 1) || actual[0] != 0.5f ||
        ifn_cpu_mxfp4_linear(packed, 16, scales + 1, 1, x, 32, actual, 1) || actual[0] != 1 ||
        ifn_cpu_mxfp4_linear(packed, 16, scales, 2, x, 32, actual, 1) != IFN_FORMAT ||
        ifn_cpu_mxfp4_linear(packed, 16, scales, 1, x, 16, actual, 1) != IFN_INVALID_ARGUMENT ||
        ifn_cpu_mxfp4_linear(packed, 16, scales, 1, x, 32, actual, SIZE_MAX) != IFN_LIMIT)
        return 1;
    return 0;
}
