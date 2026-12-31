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

// A nonfinite operand beats every legal score, including across blocks.
// Its sentinel must never be dereferenced by the final reduction.
static __device__ void ifn_max_block(ifn_maximum best, unsigned count, unsigned *out) {
    __shared__ ifn_maximum partial[32];
    const unsigned tid = threadIdx.x;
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

static __device__ void ifn_max_scan(const float *values, unsigned count, unsigned first,
                                    unsigned stride, unsigned *out) {
    ifn_maximum best = {-CUDART_INF_F, count};
#pragma unroll 4
    for (unsigned i = first; i < count; i += stride) {
        float v = values[i];
        if (isfinite(v))
            ifn_keep_first(best, v, i);
        else
            best = {CUDART_INF_F, count};
    }
    ifn_max_block(best, count, out);
}

static __global__ void ifn_argmax_row(const float *values, unsigned count, unsigned *out) {
    ifn_max_scan(values, count, threadIdx.x, blockDim.x, out);
}

static __global__ void ifn_argmax_parts(const float *values, unsigned count, unsigned *out) {
    ifn_max_scan(values, count, blockIdx.x * blockDim.x + threadIdx.x,
                 gridDim.x * blockDim.x, out + blockIdx.x);
}

// Each block in the first grid owns at least one entry. Read its score
// from the unchanged row so equal scores still break by original index.
template <bool ifn_check_status>
static __global__ void ifn_argmax_finish(const float *values, unsigned count,
                                         const unsigned *ids, unsigned blocks, unsigned *out) {
    ifn_maximum best = {-CUDART_INF_F, count};
    if (threadIdx.x < blocks) {
        const unsigned id = ids[threadIdx.x];
        best = id < count ? ifn_maximum{values[id], id} : ifn_maximum{CUDART_INF_F, count};
    }
    // Only lane zero consumes the sticky status, then overwrites it after
    // reduction. A failed layer wins even when every logit is finite.
    if constexpr (ifn_check_status) {
        if (!threadIdx.x && *out)
            best = {CUDART_INF_F, count};
    }
    ifn_max_block(best, count, out);
}
} // namespace ifn_cuda
#endif
