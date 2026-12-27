/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_ROUND_H
#define IFN_NANO_ROUND_H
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

#endif
