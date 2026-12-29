/* SPDX-License-Identifier: MIT
 * Adapted by Artalis (2026) from andginja/spark.cu src/kernels_moe_v10_fast.cuh
 * 8f84f48030416ac967a8b6b0ae47247e3a1d873e. Top-k selection only.
 * Keep ordered sigmoid and normalization. Remove PDL and global scratch.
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
#ifndef IFN_SPARK_ROUTE_CUH
#define IFN_SPARK_ROUTE_CUH
#include "ordered_math.cuh"
#include "core/ordered/route_types.h"
#include <math_constants.h>

namespace ifn_cuda {
/* Exactly 256 threads. Two candidates per thread. The lower index wins
 * equal FP32 ranks, including signed zeros. Zero keys denote empty slots. */
static __global__ void ifn_parallel_topk(const float *logits, const float *bias, unsigned n,
                                         unsigned count, float gain, ifn_route_work *work) {
    const unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (tid == 0)
        work->invalid = 1;
    bool invalid = false;
    auto load_pair = [&](unsigned e) -> unsigned long long {
        if (e >= n)
            return 0;
        float x = logits[e];
        if (!isfinite(x) || !isfinite(bias[e])) {
            invalid = true;
            return 0;
        }
        float t = ifn_ordered_exp(-fabsf(x));
        float score = (x < 0 ? t : 1.0f) / (1 + t);
        float key = score + bias[e];
        work->scores[e] = score;
        work->ranks[e] = key;
        const unsigned bits = key == 0 ? 0u : __float_as_uint(key);
        const unsigned ord = (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
        return (static_cast<unsigned long long>(ord) << 32) | (511 - e);
    };
    auto p0 = load_pair(tid);
    auto p1 = load_pair(tid + 256);
    if (__syncthreads_or(invalid))
        return;

    __shared__ unsigned long long s_wmax[8];
    __shared__ unsigned s_win_id;
    float total = 0;
    for (unsigned k = 0; k < count; ++k) {
        unsigned long long best = (p0 >= p1) ? p0 : p1;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const unsigned long long ov = __shfl_xor_sync(0xFFFFFFFFu, best, off);
            if (ov > best) best = ov;
        }
        if (lane == 0) s_wmax[warp] = best;
        __syncthreads();

        if (warp == 0) {
            unsigned long long wb = (lane < 8) ? s_wmax[lane] : 0ULL;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const unsigned long long ov = __shfl_xor_sync(0xFFFFFFFFu, wb, off);
                if (ov > wb) wb = ov;
            }
            if (lane == 0) {
                const int exp_id = 511 - static_cast<int>(wb & 0xFFFFFFFFULL);
                s_win_id = exp_id;
                work->ids[k] = exp_id;
                work->ranks[exp_id] = -CUDART_INF_F;
                total += work->scores[exp_id];
            }
        }
        __syncthreads();
        unsigned win = s_win_id;
        if (tid == win)
            p0 = 0;
        if (tid + 256 == win)
            p1 = 0;
    }
    if (tid == 0 && total > 0) {
        for (unsigned j = 0; j < count; ++j)
            work->weights[j] = gain * (work->scores[work->ids[j]] / total);
        work->invalid = 0;
    }
}
} // namespace ifn_cuda
#endif
