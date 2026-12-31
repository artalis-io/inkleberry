/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_ROUND_H
#define IFN_NANO_ROUND_H
#include "cpu/operators.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

/* BF16 round-to-nearest-even boundaries of the scalar reference profile. */
static inline float ifn_nano_round(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof bits);
    bits = (bits + 32767u + ((bits >> 16) & 1u)) & 0xffff0000u;
    memcpy(&x, &bits, sizeof bits);
    return x;
}

static inline ifn_status ifn_nano_project(ifn_cpu_bf16_dot_fn dot, const uint8_t *matrix,
                                          size_t rows, const float *x, size_t cols, float *y) {
    if (!matrix)
        return IFN_INVALID_ARGUMENT;
    ifn_status status = ifn_cpu_linear(dot, matrix, rows, x, cols, y);
    if (status)
        return status;
    for (size_t i = 0; i < rows; i++) {
        y[i] = ifn_nano_round(y[i]);
        if (!isfinite(y[i]))
            return IFN_FORMAT;
    }
    return IFN_OK;
}

#endif
