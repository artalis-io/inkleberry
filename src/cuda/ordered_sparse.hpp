/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original checked adapter. Retained bridge unchanged. */
#ifndef IFN_CHECKED_ORDERED_SPARSE_HPP
#define IFN_CHECKED_ORDERED_SPARSE_HPP
#include "../../cuda/ordered_sparse.cuh"
#ifdef IFN_TREE_ATTENTION_CONTROL
#include "../../cuda/sparse_tree.cuh"
#endif
#ifdef IFN_INDEX_BITONIC_CONTROL
#include "../../cuda/spark_select.cuh"
#endif

namespace ifn_cuda {
/* Dequantized causal rows including current. Inputs, scratch and output
 * are disjoint device spans. Require invalid == 0 after synchronization. */
static inline cudaError_t ifn_ordered_sparse(unsigned visible, const float *index, const float *iq,
                                             const float *weights, const float *keys,
                                             const float *values, const float *q,
                                             ifn_sparse_work *work, float *out, void *stream) {
    if (!visible || visible > 8192 || !index || !iq || !weights || !keys || !values || !q ||
        !work || !out || !stream)
        return cudaErrorInvalidValue;
    unsigned count = visible > 2048 ? 2048 : visible;
    auto s = static_cast<cudaStream_t>(stream);
    cudaError_t status = cudaMemsetAsync(&work->invalid, 0, sizeof work->invalid, s);
    if (status != cudaSuccess)
        return status;
#ifdef IFN_INDEX_WARP_CONTROL
    ifn_index_warp_scores<<<visible, 128, 0, s>>>(index, iq, weights, work);
#else
    ifn_index_scores<<<(visible + 127) / 128, 128, 0, s>>>(index, iq, weights, visible, work);
#endif
    status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;
#ifdef IFN_INDEX_BITONIC_CONTROL
    unsigned span = 1;
    while (span < visible)
        span *= 2;
    ifn_bitonic_indices<<<1, 256, span * sizeof(unsigned), s>>>(visible, count, span, work);
#else
    ifn_index_select<<<1, 1, 0, s>>>(visible, count, work);
#endif
    status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;
#ifdef IFN_TREE_ATTENTION_CONTROL
    ifn_tree_attention<<<16, 256, 0, s>>>(keys, q, count, work, values, out, nullptr);
#elif defined(IFN_SPARSE_FUSE_CONTROL)
    if (count <= 128)
#ifdef IFN_SPARSE_SHORT_CONTROL
        ifn_head_softmax<0><<<16, 256, 0, s>>>(keys, q, count, work, values, out);
#else
        ifn_head_softmax<16><<<16, 256, 0, s>>>(keys, q, count, work, values, out);
#endif
    else
        ifn_head_softmax<32><<<16, 256, 0, s>>>(keys, q, count, work, values, out);
#elif defined(IFN_SPARSE_WIDE_CONTROL)
    ifn_sparse_wide<<<16, 256, 0, s>>>(keys, values, q, count, work, out);
#else
#ifdef IFN_SPARSE_HEAD_CONTROL
    ifn_head_softmax<<<16, 256, 0, s>>>(keys, q, count, work);
#else
    ifn_sparse_softmax<<<1, 16, 0, s>>>(keys, q, count, work);
#endif
    status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;
    ifn_sparse_values<<<16, 256, 0, s>>>(values, count, work, out);
#endif
    return cudaGetLastError();
}
} // namespace ifn_cuda
#endif
