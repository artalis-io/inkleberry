/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2027 Artalis */
/* Experimental FP32 tree attention on an already ranked causal selection. */
#ifndef IFN_SPARSE_TREE_CUH
#define IFN_SPARSE_TREE_CUH
#include "core/ordered/sparse_types.h"
#include "ordered_math.cuh"
#include <math_constants.h>
#include <stdint.h>

namespace ifn_cuda {
template<bool maximum>
static __device__ __forceinline__ float ifn_attention_fold(float x) {
#pragma unroll
    for (unsigned d = 16; d; d >>= 1) {
        float y = __shfl_xor_sync(0xffffffffu, x, d);
        x = maximum ? fmaxf(x, y) : x + y;
    }
    return x;
}

template<bool maximum>
static __device__ __forceinline__ float ifn_attention_block(float x, float *parts) {
    unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    x = ifn_attention_fold<maximum>(x);
    if (!lane)
        parts[warp] = x;
    __syncthreads();
    float result = ifn_attention_fold<maximum>(
        lane < 8 ? parts[lane] : (maximum ? -CUDART_INF_F : 0.f));
    __syncthreads();
    return result;
}

static __device__ __forceinline__ float4 ifn_attention_load(const float *p) {
    if (reinterpret_cast<uintptr_t>(p) % 16)
        return make_float4(p[0], p[1], p[2], p[3]);
    return *reinterpret_cast<const float4 *>(p);
}

static __device__ __forceinline__ float ifn_attention_quad(float4 x, float4 y) {
    return (x.x*y.x + x.z*y.z) + (x.y*y.y + x.w*y.w);
}

// One 256-thread block per query head. All warps read the same selection.
// The query stays live across keys. Preserve the FP32 probability scratch.
static __global__ void ifn_tree_attention(const float *keys, const float *q, unsigned count,
                                           ifn_sparse_work *work, const float *values, float *out,
                                           const ifn_step_control *control) {
    if (control)
        count = min(control->visible, 2048u);
    unsigned h = blockIdx.x, t = threadIdx.x, lane = t % 32;
    __shared__ float scores[2048], parts[8];
    float4 a = ifn_attention_load(q + h*256 + lane*4);
    float4 b = ifn_attention_load(q + h*256 + lane*4 + 128);
    float high = -CUDART_INF_F;
    for (unsigned j = t/32; j < count; j += 8) {
        const float *k = keys + work->ids[j]*256 + lane*4;
        float x = ifn_attention_quad(a, ifn_attention_load(k));
        float y = ifn_attention_quad(b, ifn_attention_load(k+128));
        float score = ifn_attention_fold<false>(x+y) / 16;
        if (!lane) {
            if (!isfinite(score))
                atomicOr(&work->invalid, 2u);
            scores[j] = score;
            high = fmaxf(high, score);
        }
    }
    float peak = ifn_attention_block<true>(high, parts);
    float mass = 0;
    for (unsigned j = t; j < count; j += 256) {
        float term = ifn_ordered_exp(scores[j] - peak);
        work->prob[h][j] = scores[j] = term;
        mass += term;
    }
    float denominator = ifn_attention_block<false>(mass, parts);
    if (!t)
        work->mass[h] = denominator;
    // Independent partial sums shorten the dependency chain for long contexts.
    float sums[8] = {};
    for (unsigned base = 0; base < count; base += 8) {
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            unsigned j = base + i;
            if (j < count)
                sums[i] += scores[j] * values[work->ids[j]*256 + t];
        }
    }
#pragma unroll
    for (unsigned step = 4; step; step >>= 1)
#pragma unroll
        for (unsigned i = 0; i < step; ++i)
            sums[i] += sums[i+step];
    float result = sums[0] / denominator;
    if (!isfinite(result))
        atomicOr(&work->invalid, 4u);
    out[h*256 + t] = result;
}
} // namespace ifn_cuda
#endif
