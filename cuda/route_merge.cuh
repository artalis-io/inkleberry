/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2027 Artalis */
/* Exact two-stage selection for a full 512-way row with ten winners. */
#ifndef IFN_ROUTE_MERGE_CUH
#define IFN_ROUTE_MERGE_CUH
#include "core/ordered/route_types.h"
#include "ordered_math.cuh"
#include <math_constants.h>

namespace ifn_cuda {
// Monotone unsigned encoding for finite FP32. Both signs of zero tie.
// Zero is reserved for exhausted entries.
static __device__ __forceinline__ unsigned ifn_route_key(float rank) {
    unsigned bits = rank == 0 ? 0u : __float_as_uint(rank);
    return bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
}

// A row outside its warp's best ten cannot be in the global best ten.
// Each warp emits a sorted list. Warp zero performs a stable 16-way
// merge, breaking ties by warp then lane (contiguous expert IDs).
static __global__ void ifn_merge_topk(const float *logits, const float *bias, float gain,
                                       ifn_route_work *work) {
    __shared__ uint2 lists[10][16];
    __shared__ float scores[512];
    const unsigned i = threadIdx.x, lane = i % 32, warp = i / 32;
    if (!i)
        work->invalid = 1;
    float x = logits[i], offset = bias[i];
    if (__syncthreads_or(!isfinite(x) || !isfinite(offset)))
        return;
    float e = ifn_ordered_exp(-fabsf(x));
    float score = (x < 0 ? e : 1.f) / (1.f + e);
    float rank = score + offset;
    scores[i] = work->scores[i] = score;
    work->ranks[i] = rank;
    unsigned key = ifn_route_key(rank);
#pragma unroll
    for (unsigned j = 0; j < 10; ++j) {
        unsigned best = __reduce_max_sync(0xffffffffu, key);
        unsigned first = __ffs(__ballot_sync(0xffffffffu, key == best)) - 1;
        if (lane == first) {
            lists[j][warp] = make_uint2(best, i);
            key = 0;
        }
    }
    __syncthreads();
    if (warp)
        return;

    unsigned cursor = 0;
    uint2 item = lane < 16 ? lists[0][lane] : make_uint2(0,0);
    float total = 0, selected = 0;
    unsigned id = 0;
#pragma unroll
    for (unsigned j = 0; j < 10; ++j) {
        unsigned best = __reduce_max_sync(0xffffffffu, item.x);
        unsigned first = __ffs(__ballot_sync(0xffffffffu, item.x == best)) - 1;
        unsigned winner = __shfl_sync(0xffffffffu, item.y, first);
        float value = scores[winner];
        total = __fadd_rn(total, value);
        if (lane == j) {
            selected = value;
            id = winner;
        }
        if (j != 9 && lane == first)
            item = lists[++cursor][lane];
    }
    if (lane < 10) {
        work->ids[lane] = id;
        work->ranks[id] = -CUDART_INF_F;
        if (total > 0)
            work->weights[lane] = gain * (selected / total);
    }
    if (!lane && total > 0)
        work->invalid = 0;
}
} // namespace ifn_cuda
#endif
