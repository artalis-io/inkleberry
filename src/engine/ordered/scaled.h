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
/* Optional calibration only for weights without prescribed scales.
 * One scratch float per group. Zero rows use unit scale. Reject a
 * nonzero group requiring a subnormal scale and any nonfinite input
 * through the same invalid flag as the explicit-divisor packer. */
int ifn_checked_calibrate_mxfp8(const uint16_t *src, size_t count, float *scratch, size_t groups,
                                uint8_t *packed, uint8_t *scales, unsigned *invalid, void *);
/* No activation conversion or output rounding. Check finite results. */
int ifn_checked_mxfp8_linear(const uint8_t *packed, size_t count, const uint8_t *scales,
                             size_t groups, const float *input, size_t cols, float *output,
                             size_t rows, void *);
#ifdef IFN_MX8_INPUTS_CONTROL
/* Two disjoint activation rows and powers, converted in place. All device
 * spans are borrowed through synchronization, including independent outputs. */
int ifn_checked_mxfp8_inputs(const uint8_t *packed, size_t count, const uint8_t *scales,
                             size_t groups, float *left, float *right, size_t cols,
                             uint8_t *left_power, uint8_t *right_power, float *y, float *z,
                             size_t rows, void *stream);
#endif
#ifdef IFN_MX8_TRIPLET_CONTROL
/* Three host descriptors copied at launch. All device spans must be disjoint
 * and live through synchronization. Each packed matrix ends with its scales. */
typedef struct {
    const uint8_t *packed;
    size_t bytes;
    float *output;
    size_t rows;
} ifn_mxfp8_projection;

int ifn_checked_mxfp8_triplet(const ifn_mxfp8_projection views[3], float *input,
#ifdef IFN_FP8_SOURCE_CONTROL
                              const float *source,
#endif
                              size_t cols, uint8_t *powers, void *stream);
#endif
int ifn_checked_mxfp8_project(const uint8_t *packed, size_t count, const uint8_t *scales,
                              size_t groups, float *rounded_input,
#ifdef IFN_FP8_SOURCE_CONTROL
                              const float *source,
#endif
                              size_t cols, uint8_t *activation_scales, float *output, size_t rows,
                              void *);
#ifdef IFN_MX8_WRITE_CONTROL
/* Borrow disjoint device spans through stream synchronization. Convert
 * three BF16 write/retention pairs to six interleaved FP32 factors once.
 * Preserve the rounded projection and write three rows. Extra is optional. */
int ifn_checked_write_factors(const uint16_t *write, const uint16_t *keep, float *factors, void *);
#ifdef IFN_FP8_CURVE_CONTROL
/* Produce a disjoint FP8 scratch row before the joined projection.
 * A non-null curve applies the BF16 square and updates the observed row.
 * Without a curve the round trial stores BF16 in the observed row.
 * The curve-only trial consumes that row already rounded. */
int ifn_checked_observed_groups(float *observed, size_t count, const float *curve,
                                size_t curve_count, float *rounded, uint8_t *powers, void *stream);
#endif
int ifn_checked_mxfp8_write(const uint8_t *packed, size_t count, const uint8_t *scales,
                            size_t groups, float *input,
#if defined(IFN_FP8_SOURCE_CONTROL) && !defined(IFN_FP8_CURVE_CONTROL)
                            const float *source,
#endif
                            size_t cols, uint8_t *activation_scales, float *projection,
                            size_t width, const float *rows, const float *extra,
                            const float *factors,
#ifdef IFN_FINITE_WRITE_CONTROL
                            unsigned *invalid,
#endif
                            float *out, void *);
#endif
#ifdef IFN_FP8_STAGE_CONTROL
/* Borrow eight disjoint spans through synchronization. Convert 4/1/2/2
 * groups of 128 in place, emitting nine scales and copying the last
 * three rows into caller-owned unpublished slots. */
int ifn_checked_sparse_groups(
#ifdef IFN_PARITY_CONTROL
    const float *params,
#endif
    float *iq, float *index, float *key, float *value, uint8_t *scales, float *index_slot,
    float *key_slot, float *value_slot, void *stream);
#endif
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
