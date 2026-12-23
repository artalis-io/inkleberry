/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_INFER_MINI_H
#define IFN_INFER_MINI_H
#include "infer_internal.h"

#if !defined(IFN_AMALGAMATION_INTERNAL) || defined(IFN_ENABLE_CUDA)
/* Only Mini's model table receives this owner. The checkpoint must survive
 * a failed upload until device cleanup succeeds, including close retries. */
typedef struct {
    ifn_infer_model base;
    ifn_inkling_checkpoint *checkpoint;
    const char *profile;
    unsigned char expected_sha256[3][32];
    char device_id[11];
} ifn_infer_mini_model;

static inline ifn_infer_mini_model *ifn_infer_mini_owner(ifn_infer_model *model) {
    return (ifn_infer_mini_model *)model;
}
#endif
#endif
