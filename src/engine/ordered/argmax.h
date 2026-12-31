/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_ORDERED_ARGMAX_H
#define IFN_ORDERED_ARGMAX_H
#ifdef __cplusplus
extern "C" {
#endif
/* Borrow disjoint device spans and a stream until synchronization. Require
 * 1..INT_MAX elements. Write the first maximum, or count if any input is
 * nonfinite. Zero return indicates enqueue success only. */
int ifn_checked_argmax(const float *values, unsigned count, unsigned *index, void *stream);
/* Same contract with caller-owned, disjoint temporary indices. Require
 * at least min(256, ceil(count / 256)) entries through synchronization. */
int ifn_checked_argmax_split(const float *values, unsigned count, unsigned *index,
                             unsigned *scratch, unsigned capacity, void *stream);
#ifdef IFN_STATUS_PICK_CONTROL
/* Split selection with a borrowed input/output status word. A nonzero
 * input forces the count sentinel. The caller must clear it for reuse. */
int ifn_checked_argmax_status(const float *values, unsigned count, unsigned *status,
                              unsigned *scratch, unsigned capacity, void *stream);
#endif
#ifdef __cplusplus
}
#endif
#endif
