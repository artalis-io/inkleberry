/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original checked adapters. Retained bridge unchanged. */
#ifndef IFN_CHECKED_ORDERED_EXPERT_HPP
#define IFN_CHECKED_ORDERED_EXPERT_HPP
#include "../../cuda/ordered_expert.cuh"
#include <float.h>
#include <limits.h>

namespace ifn_cuda {
/* Caller synchronizes and rejects nonfinite output before publication. */
static inline cudaError_t ifn_ordered_capped_square(float *x, unsigned width, float cap,
                                                    void *stream) {
    if (!x || !width || width > INT_MAX || !(cap > 0 && cap <= FLT_MAX) || !stream)
        return cudaErrorInvalidValue;
    ifn_capped_square<<<(width + 127) / 128, 128, 0, static_cast<cudaStream_t>(stream)>>>(x, width,
                                                                                          cap);
    return cudaGetLastError();
}

/* Disjoint spans. Rows are rounded in place. */
static inline cudaError_t ifn_ordered_reduce(float *rows, const float *weights, float *sum,
                                             unsigned width, unsigned count, void *stream) {
    if (!rows || !weights || !sum || !width || width > INT_MAX || !count ||
        count > SIZE_MAX / sizeof(float) / width || !stream)
        return cudaErrorInvalidValue;
    ifn_ordered_weighted_sum<<<(width + 127) / 128, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        rows, weights, sum, width, count);
    return cudaGetLastError();
}
} // namespace ifn_cuda
#endif
