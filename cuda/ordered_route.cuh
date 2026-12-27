/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original sigmoid routing control. Retained CUDA sources unchanged. */
#ifndef IFN_ORDERED_ROUTE_CUH
#define IFN_ORDERED_ROUTE_CUH
#include <cuda_runtime.h>
#include <math_constants.h>

namespace ifn_cuda {
struct ifn_route_work {
    float scores[512], ranks[512], weights[10];
    unsigned ids[10], invalid;
};

/* Single ordered reduction. Bias changes rank only. Lower indices win ties. */
static __global__ void ifn_sigmoid_topk(const float *logits, const float *bias, unsigned n,
                                        unsigned k, float gain, ifn_route_work *work) {
    work->invalid = 1;
    for (unsigned i = 0; i < n; i++) {
        float x = logits[i];
        if (!isfinite(x) || !isfinite(bias[i]))
            return;
        float e = expf(-fabsf(x));
        work->scores[i] = (x < 0 ? e : 1.0f) / (1 + e);
        work->ranks[i] = work->scores[i] + bias[i];
    }
    float total = 0;
    for (unsigned j = 0; j < k; j++) {
        unsigned best = 0;
        for (unsigned i = 1; i < n; i++)
            if (work->ranks[i] > work->ranks[best])
                best = i;
        work->ids[j] = best;
        total += work->scores[best];
        work->ranks[best] = -CUDART_INF_F;
    }
    if (!(total > 0))
        return;
    for (unsigned j = 0; j < k; j++)
        work->weights[j] = gain * (work->scores[work->ids[j]] / total);
    work->invalid = 0;
}
} // namespace ifn_cuda
#endif
