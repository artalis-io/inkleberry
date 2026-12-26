/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "mxfp8_encode.h"
#include <math.h>
#include <string.h>

static uint8_t ifn_cpu_e4m3fn_nearest(double magnitude) {
    if (magnitude >= 448)
        return 126;
    if (magnitude <= 0x1p-10)
        return 0;
    int exponent;
    (void)frexp(magnitude, &exponent);
    /* At and below the first normal bin the spacing is 2^-9. */
    int bin = exponent + 6;
    if (bin < 1)
        bin = 1;
    double steps = ldexp(magnitude, 10 - bin);
    unsigned whole = (unsigned)steps;
    double tail = steps - whole;
    if (tail > 0.5 || (tail == 0.5 && (whole & 1u)))
        whole++;
    return (uint8_t)(8u * (unsigned)(bin - 1) + whole);
}

ifn_status ifn_cpu_pack_mxfp8(const uint8_t input[2 * IFN_CPU_MXFP8_BLOCK],
                              const uint8_t divisor[4], uint8_t values[IFN_CPU_MXFP8_BLOCK],
                              uint8_t *scale) {
    if (!input || !divisor || !values || !scale)
        return IFN_INVALID_ARGUMENT;
    float power;
    int exponent;
    if (ifn_cpu_decode_f32(divisor, &power) || frexpf(power, &exponent) != 0.5f || exponent < -125)
        return IFN_FORMAT;
    uint8_t encoded[IFN_CPU_MXFP8_BLOCK];
    for (size_t i = 0; i < IFN_CPU_MXFP8_BLOCK; i++) {
        float x;
        if (ifn_cpu_decode_bf16(input + 2 * i, &x))
            return IFN_FORMAT;
        encoded[i] =
            (uint8_t)((signbit(x) ? 128u : 0u) | ifn_cpu_e4m3fn_nearest(fabs((double)x) / power));
    }
    memcpy(values, encoded, sizeof encoded);
    *scale = (uint8_t)(exponent + 126);
    return IFN_OK;
}
