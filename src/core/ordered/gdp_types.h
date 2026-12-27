/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_ORDERED_GDP_TYPES_H
#define IFN_ORDERED_GDP_TYPES_H

/* Four causal taps. Each head reads one query and three key/value pairs.
 * Specialize on 128 key features and 64 value features. */
typedef struct {
    float taps[16896][4], a_log[24], bias[24], gain[1536];
} ifn_gdp_coefficients;

typedef struct {
    float projected[16896], gate[1536], decay[24], beta[72];
} ifn_gdp_input;

typedef struct {
    float history[3][16896], state[24][64][128];
#ifdef IFN_GDP_CARRY_CONTROL
    /* Private comparison only. Keep the FP32 trace above for the same
     * independent observer, but never feed that trace back to the carry. */
    double carry[24][64][128];
#endif
} ifn_gdp_state;

typedef struct {
    float conv[16896], output[1536];
} ifn_gdp_result;

#endif
