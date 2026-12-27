/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_ORDERED_SCALED_H
#define IFN_ORDERED_SCALED_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Borrow disjoint device spans through synchronization. Pack writes one
 * invalid flag, checked before publication. One F32 power per 32 weights. */
int ifn_checked_pack_mxfp8(const uint16_t *src, size_t count, const float *divisors, size_t groups,
                           uint8_t *packed, uint8_t *scales, unsigned *invalid, void *);
int ifn_checked_mxfp8_project(const uint8_t *packed, size_t count, const uint8_t *scales,
                              size_t groups, float *rounded_input, size_t cols,
                              uint8_t *activation_scales, float *output, size_t rows, void *);
int ifn_checked_fp8_groups(float *x, size_t count, unsigned width, float floor_amax,
                           uint8_t *scales, size_t groups, void *);
/* Groups of 32 with full E8M0 scale range. Code zero denotes 2^-127.
 * Reject scale 255 and nonfinite values after synchronization. */
int ifn_checked_mxfp8_groups(float *x, size_t count, uint8_t *scales, size_t groups, void *);
/* Same range, with a rounded FP32 quotient and log2 before ceil. */
int ifn_checked_log2_groups(float *x, size_t count, uint8_t *scales, size_t groups, void *);
int ifn_checked_round_row(float *x, unsigned width, void *);
int ifn_checked_curve_square(float *, unsigned width, const float *curve, size_t count, void *);
int ifn_checked_dense_square(float *, unsigned width, float cap, void *);
#ifdef __cplusplus
}
#endif
#endif
