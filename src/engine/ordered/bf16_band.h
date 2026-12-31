/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_ORDERED_BF16_BAND_H
#define IFN_ORDERED_BF16_BAND_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Borrow disjoint device spans until stream synchronization. Append complete
 * groups of 256 BF16 words in order, starting at first=0. Each index entry
 * holds a word offset and a raw flag. Payload capacity is in uint32_t units.
 * Check invalid after each synchronized append. Discard the whole matrix on
 * overflow, verification failure or launch error. */
int ifn_checked_band_append(const uint16_t *src, unsigned groups, unsigned first, unsigned *index,
                            unsigned entries, unsigned *words, unsigned capacity, unsigned *invalid,
                            void *stream);
/* Immutable verified append result only. Each row has 3072 columns.
 * Four rows per CTA, rounded BF16 result in FP32 storage. */
int ifn_checked_band_project(const unsigned *index, unsigned entries, const unsigned *words,
                             const float *input, float *out, unsigned rows, void *stream);
#ifdef IFN_BAND_1536_CONTROL
#ifdef IFN_BAND_WRITE_CONTROL
/* Verified 3072 by 1536 projection plus three 3072-wide residual rows.
 * Borrow disjoint spans through synchronization. Exact dest == rows is allowed. */
int ifn_checked_band_write(const unsigned *index, unsigned entries, const unsigned *words,
                           const float *input, float *update, const float *rows,
                           const float *factors, float *dest,
#ifdef IFN_FINITE_WRITE_CONTROL
                           unsigned *invalid,
#endif
                           void *stream);
#endif
/* Verified 1536-column projection, six groups per row. Same BF16 rounding. */
int ifn_checked_band_project_1536(const unsigned *index, unsigned entries, const unsigned *words,
                                  const float *input, float *out, unsigned rows, void *stream);
#endif
/* Same verified layout and extents. Keep FP32 outputs unrounded. */
int ifn_checked_band_logits(const unsigned *index, unsigned entries, const unsigned *words,
                            const float *input, float *out, unsigned rows, void *stream);
#ifdef __cplusplus
}
#endif
#endif
