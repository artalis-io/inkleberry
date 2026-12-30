/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original exhaustive sparse attention control. Retained kernels unchanged. */
#ifndef IFN_ORDERED_SPARSE_CUH
#define IFN_ORDERED_SPARSE_CUH
#ifdef IFN_SPARSE_BF16_P_CONTROL
#include <cuda_bf16.h>
#endif
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

#include "core/ordered/sparse_types.h"

#include "ordered_math.cuh"

#if defined(IFN_SPARSE_HEAD_CONTROL) && (defined(IFN_SPARSE_WIDE_CONTROL) || defined(IFN_SPARSE_BF16_P_CONTROL))
#error "Parallel heads require ordered FP32 probability arithmetic"
#endif

namespace ifn_cuda {
// Merge the sparse result and E8M0 conversion failures before either
// scratch span is reused. One warp, one sticky token status word.
static __global__ void ifn_sparse_status(const ifn_sparse_work *work, const uint8_t *scales,
                                         unsigned count, unsigned *invalid) {
    unsigned lane = threadIdx.x;
    bool bad = lane < count && scales[lane] == 255;
    if (__any_sync(0xffffffffu, bad) || work->invalid) {
        if (!lane)
            atomicOr(invalid, 1u);
    }
}

static __device__ float ifn_sparse_dot(const float *a, const float *b, unsigned n) {
    float sum = 0;
    for (unsigned i = 0; i < n; i++)
        sum += a[i] * b[i];
    return sum;
}

#ifdef IFN_INDEX_WARP_CONTROL
// One block per position. Parallelize products and heads only. The first
// lane of each warp adds in column order before the four-head reduction.
static __global__ void ifn_index_warp_scores(const float *index, const float *iq,
                                             const float *weights, ifn_sparse_work *work) {
    const unsigned t = blockIdx.x, head = threadIdx.x / 32, lane = threadIdx.x % 32;
    __shared__ float products[4][128], terms[4];
#pragma unroll
    for (unsigned j = lane; j < 128; j += 32)
        products[head][j] = iq[head * 128 + j] * index[t * 128 + j];
    __syncwarp();
    if (!lane) {
        float dot = 0;
#pragma unroll
        for (unsigned j = 0; j < 128; ++j)
            dot += products[head][j];
        if (!isfinite(dot))
            atomicOr(&work->invalid, 1u);
        terms[head] = weights[head] * fmaxf(dot, 0);
    }
    __syncthreads();
    if (!threadIdx.x) {
        float sum = 0;
#pragma unroll
        for (unsigned h = 0; h < 4; ++h)
            sum += terms[h];
        if (!isfinite(sum))
            atomicOr(&work->invalid, 1u);
        work->scores[t] = sum / sqrtf(512.0f);
    }
}
#else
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
#endif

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

#ifdef IFN_SPARSE_WIDE_CONTROL
/* Preserve index scoring, ordering and the public FP32 scratch layout.
 * One diagnostic block per head holds the selected probabilities locally. */
static __global__ void ifn_sparse_wide(const float *keys, const float *values, const float *q,
                                       unsigned count, ifn_sparse_work *work, float *out) {
    unsigned h = blockIdx.x, d = threadIdx.x;
    __shared__ double prob[2048];
    for (unsigned j = d; j < count; j += blockDim.x) {
        const float *k = keys + work->ids[j] * 256;
        double score = 0;
        for (unsigned i = 0; i < 256; ++i)
            score += (double)q[h * 256 + i] * k[i];
        if (!isfinite(score))
            atomicOr(&work->invalid, 2u);
        prob[j] = score / 16;
    }
    __syncthreads();
    if (!d) {
        double peak = prob[0], mass = 0;
        for (unsigned j = 1; j < count; ++j)
            peak = fmax(peak, prob[j]);
        for (unsigned j = 0; j < count; ++j) {
            prob[j] = exp(prob[j] - peak);
            mass += prob[j];
        }
        for (unsigned j = 0; j < count; ++j)
            prob[j] /= mass;
    }
    __syncthreads();
    double sum = 0;
    for (unsigned j = 0; j < count; ++j)
        sum += prob[j] * values[work->ids[j] * 256 + d];
    if (!isfinite((float)sum))
        atomicOr(&work->invalid, 4u);
    out[h * 256 + d] = (float)sum;
}
#else
#ifdef IFN_SPARSE_HEAD_CONTROL
/* Independent keys share one head's query. Keep every dot in original
 * column order and accumulate the denominator in selected rank order. */
static __global__ void ifn_head_softmax(const float *keys, const float *q, unsigned count,
                                        ifn_sparse_work *work) {
    unsigned h = blockIdx.x, t = threadIdx.x;
    __shared__ float scores[2048];
    __shared__ float peak;
    for (unsigned j = t; j < count; j += blockDim.x) {
        float x = ifn_sparse_dot(q + h * 256, keys + work->ids[j] * 256, 256) / 16;
        if (!isfinite(x))
            atomicOr(&work->invalid, 2u);
        scores[j] = x;
    }
    __syncthreads();
    if (!t) {
        float high = -CUDART_INF_F;
        for (unsigned j = 0; j < count; ++j)
            high = fmaxf(high, scores[j]);
        peak = high;
    }
    __syncthreads();
    for (unsigned j = t; j < count; j += blockDim.x) {
        float term = ifn_ordered_exp(scores[j] - peak);
        scores[j] = term;
        work->prob[h][j] = term;
    }
    __syncthreads();
    if (!t) {
        float mass = 0;
        for (unsigned j = 0; j < count; ++j)
            mass += scores[j];
        work->mass[h] = mass;
    }
}
#else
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
        prob[j] = ifn_ordered_exp(prob[j] - peak);
        mass += prob[j];
#ifdef IFN_SPARSE_BF16_P_CONTROL
        // Round only the numerator operand of the value product.
        // The softmax denominator retains the original FP32 exponent.
        prob[j] = __bfloat162float(__float2bfloat16_rn(prob[j]));
#endif
    }
    work->mass[h] = mass;
}

#endif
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
#endif
} // namespace ifn_cuda
#endif
