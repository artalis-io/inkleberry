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
static __device__ __forceinline__ void ifn_index_position(unsigned t, const float *index,
                                                           const float *iq, const float *weights,
                                                           ifn_sparse_work *work) {
    const unsigned head = threadIdx.x / 32, lane = threadIdx.x % 32;
    /* one position per block iteration */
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
static __global__ void ifn_index_warp_scores(const float *index, const float *iq,
                                             const float *weights, ifn_sparse_work *work) {
    ifn_index_position(blockIdx.x, index, iq, weights, work);
}
#ifdef IFN_FIXED_REPLAY_CONTROL
static __global__ void ifn_index_fixed(const float *index, const float *iq, const float *weights,
                                        ifn_sparse_work *work, const ifn_step_control *control) {
    unsigned visible = control->visible;
    for (unsigned t = blockIdx.x; t < visible; t += gridDim.x) {
        ifn_index_position(t, index, iq, weights, work);
        // All heads must finish reading terms before the block reuses them.
        if (t + gridDim.x < visible)
            __syncthreads();
    }
}
#endif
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
// One thread per selected key keeps the original column order.
static __device__ __forceinline__ void ifn_head_scores(const float *keys, const float *q,
                                                       unsigned count, ifn_sparse_work *work,
                                                       float *scores) {
    for (unsigned j = threadIdx.x; j < count; j += blockDim.x) {
        float x = ifn_sparse_dot(q, keys + work->ids[j] * 256, 256) / 16;
        if (!isfinite(x))
            atomicOr(&work->invalid, 2u);
        scores[j] = x;
    }
}

#ifdef IFN_SPARSE_FUSE_CONTROL
// Each warp transposes a tile of independent products. Lane j then owns
// key j and consumes the columns in order. The extra column avoids a
// 32-way bank conflict on the transposed read. Tail lanes still stage
// columns for valid keys and participate in both warp barriers.
template <unsigned ifn_keys>
static __device__ __forceinline__ void ifn_score_tile(const float *keys, const float *q,
                                                     unsigned count, ifn_sparse_work *work,
                                                     float *scores) {
    unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ float products[8][ifn_keys][33];
    for (unsigned base = warp * ifn_keys; base < count; base += 8 * ifn_keys) {
        float sum = 0;
        unsigned active = min(ifn_keys, count - base);
        unsigned id = lane < active ? work->ids[base + lane] : 0;
        for (unsigned col = 0; col < 256; col += 32) {
            float a = q[col + lane];
#pragma unroll 4
            for (unsigned i = 0; i < active; ++i) {
                unsigned row = __shfl_sync(0xffffffffu, id, i);
                products[warp][i][lane] = __fmul_rn(a, keys[row * 256 + col + lane]);
            }
            __syncwarp();
            if (lane < active) {
#pragma unroll
                for (unsigned k = 0; k < 32; ++k)
                    sum = __fadd_rn(sum, products[warp][lane][k]);
            }
            __syncwarp();
        }
        if (lane < active) {
            if (!isfinite(sum))
                atomicOr(&work->invalid, 2u);
            scores[base + lane] = sum / 16;
        }
    }
}

template <unsigned ifn_keys>
static __global__ void ifn_head_softmax(const float *keys, const float *q, unsigned count,
                                        ifn_sparse_work *work, const float *values, float *out
#ifdef IFN_FIXED_REPLAY_CONTROL
                                        , const ifn_step_control *control = nullptr
#endif
#ifdef IFN_SPARSE_CLOCK_CONTROL
                                        , unsigned long long *ticks
#endif
                                        ) {
    unsigned h = blockIdx.x, t = threadIdx.x;
    __shared__ float scores[ifn_keys ? 2048 : 128], peak, denominator;
#ifdef IFN_SPARSE_CLOCK_CONTROL
    auto start = clock64();
#endif
#ifdef IFN_FIXED_REPLAY_CONTROL
    if (control)
        count = min(control->visible, 2048u);
    if (ifn_keys == 0 || count <= 128)
#else
    if constexpr (ifn_keys == 0)
#endif
        ifn_head_scores(keys, q + h * 256, count, work, scores);
    else
        ifn_score_tile<ifn_keys ? ifn_keys : 32>(keys, q + h * 256, count, work, scores);
#else
/* Independent keys share one head's query. Keep every dot in original
 * column order and accumulate the denominator in selected rank order. */
static __global__ void ifn_head_softmax(const float *keys, const float *q, unsigned count,
                                        ifn_sparse_work *work) {
    unsigned h = blockIdx.x, t = threadIdx.x;
    __shared__ float scores[2048];
    __shared__ float peak;
    ifn_head_scores(keys, q + h * 256, count, work, scores);
#endif
    __syncthreads();
    if (!t) {
        float high = -CUDART_INF_F;
        for (unsigned j = 0; j < count; ++j)
            high = fmaxf(high, scores[j]);
        peak = high;
    }
    __syncthreads();
#ifdef IFN_SPARSE_CLOCK_CONTROL
    auto begin = clock64();
#endif
    for (unsigned j = t; j < count; j += blockDim.x) {
        float term = ifn_ordered_exp(scores[j] - peak);
        scores[j] = term;
        work->prob[h][j] = term;
    }
    __syncthreads();
#ifdef IFN_SPARSE_CLOCK_CONTROL
    auto end = clock64();
#endif
    if (!t) {
        float mass = 0;
        for (unsigned j = 0; j < count; ++j)
            mass += scores[j];
        work->mass[h] = mass;
#ifdef IFN_SPARSE_FUSE_CONTROL
        denominator = mass;
#endif
    }
#ifdef IFN_SPARSE_FUSE_CONTROL
    // Value accumulation is independent of the rank-ordered denominator.
    float sum = 0;
    for (unsigned j = 0; j < count; ++j)
        sum += scores[j] * values[work->ids[j] * 256 + t];
    __syncthreads();
    if (!isfinite(sum))
        atomicOr(&work->invalid, 4u);
    out[h * 256 + t] = sum / denominator;
#ifdef IFN_SPARSE_CLOCK_CONTROL
    __syncthreads();
    if (!t) {
        ticks[2*h] = end - begin;
        ticks[2*h+1] = clock64() - start;
    }
#endif
#endif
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
