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

extern "C" int ifn_checked_sparse_status(const ifn_sparse_work *work, const uint8_t *scales,
                                         unsigned count, unsigned *invalid, void *stream) {
    if (!work || !scales || !count || count > 32 || !invalid || !stream)
        return cudaErrorInvalidValue;
    ifn_cuda::ifn_sparse_status<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        work, scales, count, invalid);
    return (int)cudaGetLastError();
}

#ifdef IFN_PARITY_CONTROL
#include "sparse_replay.hpp"
#endif

#ifdef IFN_FIXED_REPLAY_CONTROL
namespace ifn_cuda {
// One thread per comparator. Preserve the MIT-attributed spark_select.cuh
// ordering (including padding and earlier-position ties) via its comparator.
static __global__ void ifn_select_fixed(const ifn_step_control *control, ifn_sparse_work *work) {
    __shared__ unsigned order[8192];
    unsigned n = control->visible, size = control->span;
    for (unsigned i = threadIdx.x; i < size; i += blockDim.x)
        order[i] = i;
    __syncthreads();
    for (unsigned run = 2; run <= size; run *= 2) {
        for (unsigned distance = run / 2; distance; distance /= 2) {
            for (unsigned pair = threadIdx.x; pair < size / 2; pair += blockDim.x) {
                unsigned lo = pair + (pair & ~(distance - 1)), hi = lo + distance;
                unsigned a = order[lo], b = order[hi];
                bool first = ifn_position_before(a, b, n, work->scores);
                if (first == bool(lo & run)) {
                    order[lo] = b;
                    order[hi] = a;
                }
            }
            __syncthreads();
        }
    }
    for (unsigned j = threadIdx.x; j < min(n, 2048u); j += blockDim.x) {
        unsigned id = order[j];
        work->ids[j] = id;
        work->scores[id] = -CUDART_INF_F;
    }
}
} // namespace ifn_cuda

extern "C" int ifn_checked_sparse_fixed(const ifn_step_control *control, const float *index,
                                       const float *iq, const float *weights, const float *keys,
                                       const float *values, const float *q, ifn_sparse_work *work,
                                       float *out, void *stream) {
    if (!control || !index || !iq || !weights || !keys || !values || !q || !work || !out || !stream)
        return cudaErrorInvalidValue;
    auto s = static_cast<cudaStream_t>(stream);
    auto status = cudaMemsetAsync(&work->invalid, 0, sizeof work->invalid, s);
    if (status != cudaSuccess)
        return status;
    ifn_cuda::ifn_index_fixed<<<256, 128, 0, s>>>(index, iq, weights, work, control);
    if ((status = cudaGetLastError()) != cudaSuccess)
        return status;
    ifn_cuda::ifn_select_fixed<<<1, 256, 0, s>>>(control, work);
    if ((status = cudaGetLastError()) != cudaSuccess)
        return status;
#ifdef IFN_TREE_ATTENTION_CONTROL
    ifn_cuda::ifn_tree_attention<<<16, 256, 0, s>>>(keys, q, 0, work, values, out, control);
#else
    ifn_cuda::ifn_head_softmax<32><<<16, 256, 0, s>>>(keys, q, 0, work, values, out, control);
#endif
    return cudaGetLastError();
}
#endif
