/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_ORDERED_EXPERTS_H
#define IFN_ORDERED_EXPERTS_H
#include "core/ordered/route_types.h"
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed device spans and stream. Check route.invalid after sync. */
int ifn_checked_bf16_logits(const void *, size_t, const float *, size_t, float *, size_t, void *);
int ifn_checked_sigmoid_route(const float *, const float *, unsigned, unsigned, float,
                              ifn_route_work *, void *);
int ifn_checked_mxfp4(const uint8_t *, size_t, const uint8_t *, size_t, const float *, size_t,
                      float *, size_t, void *);
#ifdef IFN_MX4_GROUP_CONTROL
/* Host descriptors borrowed until submission. Each device span remains
 * live until stream completion. Inputs may alias, outputs must be disjoint.
 * All projections in a launch have the same shape. */
typedef struct {
    const uint8_t *weights, *scales;
    const float *input;
    float *output;
    size_t weight_bytes, scale_bytes;
} ifn_mxfp4_projection;

int ifn_checked_mxfp4_group(const ifn_mxfp4_projection *, unsigned count, size_t cols, size_t rows,
                             void *stream);

/* Strided device spans starting at the first weight and scale byte.
 * Input is shared by all slots or contains count consecutive vectors.
 * Route and bank remain immutable through stream completion. The caller
 * clears the disjoint device error word before the token and checks it
 * after synchronization. An invalid selection never addresses the bank. */
typedef struct {
    const uint8_t *weights, *scales;
    size_t weight_bytes, scale_bytes, weight_stride, scale_stride;
    unsigned entries;
} ifn_mxfp4_bank;

int ifn_checked_mxfp4_indexed(const ifn_mxfp4_bank *, const ifn_route_work *, unsigned count,
                              const float *input, size_t input_elements, float *output,
                              size_t output_elements, size_t cols, size_t rows, unsigned *invalid,
                              void *stream);
#endif
int ifn_checked_capped_square(float *, unsigned, float, void *);
#ifdef IFN_WEIGHTED_RMS_CONTROL
/* Ten consecutive 768-wide rows. Publish both rounded rows and sum for observers. */
int ifn_checked_weighted_rms(float *, const float *, float *, const uint16_t *, float *, void *);
#endif
int ifn_checked_weighted_sum(float *, const float *, float *, unsigned, unsigned, void *);
#ifdef __cplusplus
}
#endif
#endif
