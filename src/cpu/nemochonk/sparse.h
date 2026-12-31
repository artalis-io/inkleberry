/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef IFN_NANO_SPARSE_H
#define IFN_NANO_SPARSE_H
#include "ifn_core.h"

/* One query, unpadded FP32 rows after dequantization. Caller supplies
 * visible causal rows only, including the current position. Scratch is
 * visible floats, disjoint from inputs, output and the 2048 ID buffer.
 * Only the first min(visible,2048) IDs are defined. Discard on failure. */
ifn_status ifn_nano_sparse(size_t visible, const float *index_keys, const float index_queries[512],
                           const float weights[4], const float *keys, const float *values,
                           const float queries[4096], float *scratch, uint32_t ids[2048],
                           float out[4096]);
#endif
