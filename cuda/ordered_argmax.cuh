/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original finite-row reduction. No retained kernel modifications. */
#ifndef IFN_ORDERED_ARGMAX_CUH
#define IFN_ORDERED_ARGMAX_CUH
#include <cuda_runtime.h>
#include <math_constants.h>

namespace ifn_cuda {
struct ifn_maximum {
    float value;
    unsigned index;
};

static __device__ void ifn_keep_first(ifn_maximum &best, float value, unsigned index) {
    if (value > best.value || (value == best.value && index < best.index))
        best = {value, index};
}

static __device__ void ifn_max_warp(ifn_maximum &best) {
#pragma unroll
    for (int step = 16; step; step >>= 1) {
        float value = __shfl_down_sync(0xffffffffu, best.value, step);
        unsigned index = __shfl_down_sync(0xffffffffu, best.index, step);
        ifn_keep_first(best, value, index);
    }
}

// One block owns the row. A nonfinite operand beats every legal score
// with an out-of-range index, regardless of which warp encounters it.
static __global__ void ifn_argmax_row(const float *values, unsigned count, unsigned *out) {
    __shared__ ifn_maximum partial[32];
    const unsigned tid = threadIdx.x;
    ifn_maximum best = {-CUDART_INF_F, count};
#pragma unroll 4
    for (unsigned i = tid; i < count; i += blockDim.x) {
        float v = values[i];
        if (isfinite(v))
            ifn_keep_first(best, v, i);
        else
            best = {CUDART_INF_F, count};
    }
    ifn_max_warp(best);
    if (!(tid % 32))
        partial[tid / 32] = best;
    __syncthreads();
    if (tid < 32) {
        best = tid < blockDim.x / 32 ? partial[tid] : ifn_maximum{-CUDART_INF_F, count};
        ifn_max_warp(best);
        if (!tid)
            *out = best.index;
    }
}
} // namespace ifn_cuda
#endif
