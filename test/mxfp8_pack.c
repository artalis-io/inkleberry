/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "cpu/mxfp8_encode.h"
#include <math.h>
#include <string.h>

static void ifn_bytes(uint8_t dst[4], float x) {
    uint32_t bits;
    memcpy(&bits, &x, 4);
    for (unsigned i = 0; i < 4; i++)
        dst[i] = (uint8_t)(bits >> (8 * i));
}

static int ifn_check(unsigned raw, int exponent) {
    uint8_t input[64], divisor[4], codes[32], scale = 0;
    for (size_t i = 0; i < 32; i++) {
        input[2 * i] = (uint8_t)raw;
        input[2 * i + 1] = (uint8_t)(raw >> 8);
    }
    ifn_bytes(divisor, ldexpf(1, exponent));
    if (ifn_cpu_pack_mxfp8(input, divisor, codes, &scale) || scale != (uint8_t)(127 + exponent))
        return 1;
    /* Search all representable positive magnitudes independently. Compare
     * against adjacent midpoints to avoid distance cancellation at extremes. */
    uint32_t bits = (raw & 32767u) << 16;
    float value;
    memcpy(&value, &bits, 4);
    double target = ldexp((double)value, -exponent);
    unsigned chosen = 0;
    double previous = 0;
    for (unsigned n = 1; n <= 126; n++) {
        double x = n < 8 ? n / 512.0 : ldexp(1.0 + (n % 8) / 8.0, (int)(n / 8) - 7);
        double mid = (previous + x) / 2;
        if (target > mid || (target == mid && n % 2 == 0))
            chosen = n;
        previous = x;
    }
    for (size_t i = 0; i < 32; i++)
        if (codes[i] != (uint8_t)(chosen | ((raw >> 8) & 128u)))
            return 1;
    return 0;
}

static int ifn_dynamic(void) {
    float x[128] = {0};
    uint8_t scale = 255;
    if (ifn_cpu_dynamic_fp8(x, 32, 0, x, &scale) || scale != 0)
        return 1;
    if (ifn_cpu_dynamic_fp8(x, 32, 448, x, &scale) || scale != 127)
        return 1;
    x[0] = 1.0625f;
    x[1] = -1.1875f;
    x[2] = 0x1p-10f;
    x[127] = 448;
    if (ifn_cpu_dynamic_fp8(x, 128, 0, x, &scale) || scale != 127 || x[0] != 1 || x[1] != -1.25f ||
        x[2] != 0 || x[127] != 448)
        return 1;
    x[127] = nextafterf(448, INFINITY);
    if (ifn_cpu_dynamic_fp8(x, 128, 0, x, &scale) || scale != 128 || x[127] != 448)
        return 1;
    x[127] = NAN;
    if (ifn_cpu_dynamic_fp8(x, 128, 0, x, &scale) != IFN_FORMAT || scale != 128 || x[0] != 1)
        return 1;
    return ifn_cpu_dynamic_fp8(x, 64, 0, x, &scale) != IFN_INVALID_ARGUMENT;
}

int main(void) {
    if (ifn_dynamic())
        return 1;
    for (unsigned raw = 0; raw < 65536; raw++)
        if ((raw & 0x7f80u) != 0x7f80u && ifn_check(raw, 0))
            return 1;
    for (int e = -126; e <= 127; e++)
        if (ifn_check(0xbe80u, e))
            return 1;
    const float bad[] = {0, -1, 1.5f, INFINITY, NAN, 0x1p-127f};
    uint8_t input[64] = {0}, divisor[4], out[32] = {0}, scale = 0;
    for (size_t i = 0; i < sizeof bad / sizeof *bad; i++) {
        ifn_bytes(divisor, bad[i]);
        if (ifn_cpu_pack_mxfp8(input, divisor, out, &scale) != IFN_FORMAT)
            return 1;
    }
    ifn_bytes(divisor, 1);
    input[1] = 0x40;
    input[62] = 0x80;
    input[63] = 0x7f;
    return ifn_cpu_pack_mxfp8(input, divisor, out, &scale) != IFN_FORMAT || out[0] != 0 ||
           scale != 0;
}
