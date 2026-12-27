/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original exhaustive sparse attention control. Retained kernels unchanged. */
#ifndef IFN_ORDERED_SPARSE_CUH
#define IFN_ORDERED_SPARSE_CUH
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

namespace ifn_cuda {
struct ifn_sparse_work {
    float scores[8192], prob[16][2048], mass[16];
    uint32_t ids[2048];
    unsigned invalid;
};

static __device__ float ifn_sparse_dot(const float *a, const float *b, unsigned n) {
    float sum = 0;
    for (unsigned i = 0; i < n; i++)
        sum += a[i] * b[i];
    return sum;
}

static __global__ void ifn_index_scores(const float *index, const float *iq, const float *weights,
                                        unsigned visible, ifn_sparse_work *work) {
    unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= visible)
        return;
    float sum = 0;
    for (unsigned h = 0; h < 4; h++) {
        float d = ifn_sparse_dot(iq + h * 128, index + t * 128, 128);
        if (!isfinite(d))
            atomicOr(&work->invalid, 1u);
        sum += weights[h] * fmaxf(d, 0);
    }
    if (!isfinite(sum))
        atomicOr(&work->invalid, 1u);
    work->scores[t] = sum / sqrtf(512.0f);
}

/* Equal scores retain the smaller causal position. No pruning. */
static __global__ void ifn_index_select(unsigned visible, unsigned count, ifn_sparse_work *work) {
    for (unsigned i = 0; i < count; i++) {
        unsigned best = 0;
        for (unsigned j = 1; j < visible; j++)
            if (work->scores[j] > work->scores[best])
                best = j;
        work->ids[i] = best;
        work->scores[best] = -CUDART_INF_F;
    }
}

static __global__ void ifn_sparse_softmax(const float *keys, const float *q, unsigned count,
                                          ifn_sparse_work *work) {
    unsigned h = threadIdx.x;
    float peak = -CUDART_INF_F;
    float *prob = work->prob[h];
    for (unsigned j = 0; j < count; j++) {
        float x = ifn_sparse_dot(q + h * 256, keys + work->ids[j] * 256, 256) / 16;
        if (!isfinite(x))
            atomicOr(&work->invalid, 2u);
        prob[j] = x;
        peak = fmaxf(peak, x);
    }
    float mass = 0;
    for (unsigned j = 0; j < count; j++) {
        prob[j] = expf(prob[j] - peak);
        mass += prob[j];
    }
    work->mass[h] = mass;
}

static __global__ void ifn_sparse_values(const float *values, unsigned count, ifn_sparse_work *work,
                                         float *out) {
    unsigned h = blockIdx.x, d = threadIdx.x;
    float sum = 0;
    for (unsigned j = 0; j < count; j++)
        sum += work->prob[h][j] * values[work->ids[j] * 256 + d];
    if (!isfinite(sum))
        atomicOr(&work->invalid, 4u);
    out[h * 256 + d] = sum / work->mass[h];
}
} // namespace ifn_cuda
#endif
