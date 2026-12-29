/* SPDX-License-Identifier: MIT
 * Adapted by Artalis (2026) from andginja/spark.cu src/kernels_dsa.cuh
 * 8f84f48030416ac967a8b6b0ae47247e3a1d873e. Bitonic selection.
 * Sort position IDs against immutable scores. No candidate pruning.
 *
MIT License

Copyright (c) 2026 André Ginja

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#ifndef IFN_SPARK_SELECT_CUH
#define IFN_SPARK_SELECT_CUH
#include "core/ordered/sparse_types.h"
#include <cuda_runtime.h>
#include <math_constants.h>

namespace ifn_cuda {
/* Position IDs halve shared storage compared with packed 64-bit keys.
 * Padding always sorts last. Equal scores retain the earlier position. */
static __device__ __forceinline__ bool ifn_position_before(unsigned a, unsigned b,
                                                          unsigned visible, const float *scores) {
    if (a >= visible || b >= visible)
        return a < b;
    float x = scores[a], y = scores[b];
    return x != y ? x > y : a < b;
}

/* One block. Span is the next power of two, bounded by the score array. */
static __global__ void ifn_bitonic_indices(unsigned visible, unsigned count, unsigned span,
                                           ifn_sparse_work *work) {
    extern __shared__ unsigned ifn_positions[];
    const unsigned tid = threadIdx.x;
    for (unsigned i = tid; i < span; i += blockDim.x)
        ifn_positions[i] = i;
    __syncthreads();
    for (unsigned k = 2; k <= span; k <<= 1) {
        for (unsigned j = k >> 1; j > 0; j >>= 1) {
            for (unsigned i = tid; i < span; i += blockDim.x) {
                const unsigned other = i ^ j;
                if (other > i) {
                    const unsigned x = ifn_positions[i], y = ifn_positions[other];
                    const bool swap_needed = (i & k) == 0
                        ? ifn_position_before(y, x, visible, work->scores)
                        : ifn_position_before(x, y, visible, work->scores);
                    if (swap_needed) {
                        ifn_positions[i] = y;
                        ifn_positions[other] = x;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (unsigned i = tid; i < count; i += blockDim.x) {
        unsigned id = ifn_positions[i];
        work->ids[i] = id;
        work->scores[id] = -CUDART_INF_F;
    }
}
} // namespace ifn_cuda
#endif
