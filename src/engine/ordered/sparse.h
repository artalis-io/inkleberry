/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_ORDERED_SPARSE_H
#define IFN_ORDERED_SPARSE_H
#include "core/ordered/sparse_types.h"
#ifdef __cplusplus
extern "C" {
#endif
/* All spans must remain live and disjoint through synchronization.
 * Require work.invalid == 0 before publication. */
int ifn_checked_sparse(unsigned, const float *, const float *, const float *, const float *,
                       const float *, const float *, ifn_sparse_work *, float *, void *);
#ifdef IFN_FIXED_REPLAY_CONTROL
int ifn_checked_sparse_fixed(const ifn_step_control *, const float *, const float *, const float *,
                             const float *, const float *, const float *, ifn_sparse_work *,
                             float *, void *);
#endif
/* Merge work.invalid and 1..32 E8M0 scale codes into a separate sticky
 * device word on the same stream. Check the word before publication. */
int ifn_checked_sparse_status(const ifn_sparse_work *, const uint8_t *, unsigned count,
                              unsigned *invalid, void *);
#ifdef __cplusplus
}
#endif
#endif
