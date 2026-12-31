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
#ifdef IFN_MIX_RMS_CONTROL
/* Three disjoint 3072-wide input rows. Keep the rounded mix internal. */
#ifdef IFN_PREPARED_READ_CONTROL
/* Replace three resident BF16 logits with BF16 sigmoid factors exactly once.
 * Only mix_rms and mix_rms_pair consume prepared factors in this trial. */
int ifn_checked_prepare_read(uint16_t *read, unsigned count, void *stream);
/* Three 3072-wide rows, one update, three gain/retention pairs.
 * Only exact rows == out aliasing is permitted for the destination. */
int ifn_checked_prepared_write(const float *rows, const float *update, const float *factors,
                               float *out, void *stream);
#endif
int ifn_checked_mix_rms(const float *rows, const uint16_t *logits, const uint16_t *gain,
                        unsigned width, unsigned streams, float epsilon, float *out, void *);
/* Two disjoint outputs from the same three rows, with independent gates and gains. */
int ifn_checked_mix_rms_pair(const float *rows, const uint16_t *logits, const uint16_t *gain,
                             float *out, const uint16_t *other_logits, const uint16_t *other_gain,
                             float *other_out, unsigned width, unsigned n, float epsilon, void *s);
#endif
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
