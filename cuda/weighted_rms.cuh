/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2027 Artalis */
/* Exact weighted BF16 reduction followed by the B1 RMS tree. */
#ifndef IFN_WEIGHTED_RMS_CUH
#define IFN_WEIGHTED_RMS_CUH
#include "ordered_expert.cuh"
#include "ordered_residual.cuh"

namespace ifn_cuda {
// One 128-thread block. A null observed sum suppresses both observer writes.
// The 768-element shared row preserves the B1 tree's float4 grouping.
static __global__ void ifn_weighted_rms(float *rows, const float *weights, float *observed,
                                         const uint16_t *gain, float epsilon, float *out) {
    __shared__ __align__(16) float mixed[768];
    __shared__ float inv;
    unsigned t = threadIdx.x;
    float acc[6] = {};
#pragma unroll
    for (unsigned j = 0; j < 10; ++j) {
        float w = weights[j];
#pragma unroll
        for (unsigned k = 0; k < 6; ++k) {
            unsigned i = j*768 + k*128 + t;
            float v = ifn_expert_round(rows[i]);
            acc[k] = __fadd_rn(acc[k], __fmul_rn(w, v));
            if (observed)
                rows[i] = v;
        }
    }
#pragma unroll
    for (unsigned k = 0; k < 6; ++k) {
        unsigned i = k*128 + t;
        mixed[i] = ifn_expert_round(acc[k]);
        if (observed)
            observed[i] = mixed[i];
    }
    __syncthreads();
    float sum = ifn_tree_row<true>(mixed, 768, 0);
    if (!t)
        inv = isfinite(sum) ? 1.0f / sqrtf(sum / 768.f + epsilon)
                            : __uint_as_float(0x7fc00000u);
    __syncthreads();
#pragma unroll
    for (unsigned k = 0; k < 6; ++k) {
        unsigned i = k*128 + t;
        out[i] = ifn_row_round(mixed[i] * inv * ifn_row_weight(gain[i]));
    }
}
} // namespace ifn_cuda
#endif
