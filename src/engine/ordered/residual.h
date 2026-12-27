/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_ORDERED_RESIDUAL_H
#define IFN_ORDERED_RESIDUAL_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed device spans on one stream. Check finite outputs after sync.
 * Normalization and write may overwrite their source. Other spans must be disjoint. */
/* Accumulate into a caller-zeroed device flag. */
int ifn_checked_finite(const float *, unsigned count, unsigned *invalid, void *);
int ifn_checked_broadcast(const uint16_t *row, unsigned width, unsigned streams, float *out,
                          void *);
int ifn_checked_stream_mix(const float *rows, const uint16_t *logits, unsigned width,
                           unsigned streams, float *out, void *);
int ifn_checked_rms(const float *x, const uint16_t *gain, unsigned width, float epsilon, float *out,
                    void *);
int ifn_checked_layer_norm(const float *x, const uint16_t *gain, const uint16_t *bias,
                           unsigned width, float epsilon, float *out, void *);
int ifn_checked_stream_write(const float *rows, const float *update, const float *extra,
                             const uint16_t *write, const uint16_t *retention, unsigned width,
                             unsigned streams, float *out, void *);
#ifdef __cplusplus
}
#endif
#endif
