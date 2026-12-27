/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original sparse operator adapter. Retained ABI unchanged. */
#include "../engine/ordered/sparse.h"
#include "ordered_sparse.hpp"

extern "C" int ifn_checked_sparse(unsigned visible, const float *index, const float *iq,
                                  const float *weights, const float *keys, const float *values,
                                  const float *q, ifn_sparse_work *work, float *out, void *stream) {
    return (int)ifn_cuda::ifn_ordered_sparse(visible, index, iq, weights, keys, values, q, work,
                                             out, stream);
}
