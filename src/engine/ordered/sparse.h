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
#ifdef __cplusplus
}
#endif
#endif
