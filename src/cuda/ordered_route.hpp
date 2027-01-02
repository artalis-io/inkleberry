/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original checked adapter. Retained bridge unchanged. */
#ifndef IFN_CHECKED_ORDERED_ROUTE_HPP
#define IFN_CHECKED_ORDERED_ROUTE_HPP
#ifdef IFN_ROUTE_PARALLEL_CONTROL
#include "../../cuda/spark_route.cuh"
#ifdef IFN_ROUTE_MERGE_CONTROL
#include "../../cuda/route_merge.cuh"
#endif
#else
#include "../../cuda/ordered_route.cuh"
#endif
#include <float.h>

namespace ifn_cuda {
/* Disjoint borrowed device spans. Require invalid == 0 after synchronization
 * before consuming the first k indices and weights. */
static inline cudaError_t ifn_ordered_route(const float *logits, const float *bias, unsigned n,
                                            unsigned k, float gain, ifn_route_work *work,
                                            void *stream) {
    if (!logits || !bias || !work || !stream || !k || k > n || k > 10 || n > 512 ||
        !(gain > 0 && gain <= FLT_MAX))
        return cudaErrorInvalidValue;
#ifdef IFN_ROUTE_PARALLEL_CONTROL
#ifdef IFN_ROUTE_MERGE_CONTROL
    if (n == 512 && k == 10) {
        ifn_merge_topk<<<1, 512, 0, static_cast<cudaStream_t>(stream)>>>(logits, bias, gain, work);
        return cudaGetLastError();
    }
#endif
    ifn_parallel_topk<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(logits, bias, n, k, gain, work);
#else
    ifn_sigmoid_topk<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(logits, bias, n, k, gain,
                                                                     work);
#endif
    return cudaGetLastError();
}
} // namespace ifn_cuda
#endif
