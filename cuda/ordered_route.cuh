/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original sigmoid routing control. Retained CUDA sources unchanged. */
#ifndef IFN_ORDERED_ROUTE_CUH
#define IFN_ORDERED_ROUTE_CUH
#include <cuda_runtime.h>
#include <math_constants.h>

#include "core/ordered/route_types.h"

#include "ordered_math.cuh"

namespace ifn_cuda {
/* Single ordered reduction. Bias changes rank only. Lower indices win ties. */
static __global__ void ifn_sigmoid_topk(const float *logits, const float *bias, unsigned n,
                                        unsigned k, float gain, ifn_route_work *work) {
    work->invalid = 1;
    for (unsigned i = 0; i < n; i++) {
        float x = logits[i];
        if (!isfinite(x) || !isfinite(bias[i]))
            return;
#ifdef IFN_ROUTE_TREE_CONTROL
        work->scores[i] = __fdividef(1.0f, 1.0f + __expf(-x));
#else
        float e = ifn_ordered_exp(-fabsf(x));
        work->scores[i] = (x < 0 ? e : 1.0f) / (1 + e);
#endif
        work->ranks[i] = work->scores[i] + bias[i];
    }
#ifdef IFN_ROUTE_TREE_CONTROL
    // Reproduce the 16-lane XOR reduction with the original serial
    // selection. The checked adapter limits k to ten.
    float selected[16] = {};
#else
    float total = 0;
#endif
    for (unsigned j = 0; j < k; j++) {
        unsigned best = 0;
        for (unsigned i = 1; i < n; i++)
            if (work->ranks[i] > work->ranks[best])
                best = i;
        work->ids[j] = best;
#ifdef IFN_ROUTE_TREE_CONTROL
        selected[j] = work->scores[best];
#else
        total += work->scores[best];
#endif
        work->ranks[best] = -CUDART_INF_F;
    }
#ifdef IFN_ROUTE_TREE_CONTROL
    for (unsigned stride = 8; stride; stride >>= 1)
        for (unsigned j = 0; j < stride; ++j)
            selected[j] += selected[j + stride];
    float total = selected[0];
#endif
    if (!(total > 0))
        return;
#ifdef IFN_ROUTE_WEIGHT_CONTROL
#ifdef IFN_ROUTE_TREE_CONTROL
#error "Weight control requires ordinary rank selection"
#endif
    // Keep FP32 ranking, ties and admission. Recompute just the selected
    // unbiased probabilities in binary64 before normalizing to FP32.
    double selected[10], denominator = 0;
    for (unsigned j = 0; j < k; ++j) {
        double x = logits[work->ids[j]];
        double e = exp(-fabs(x));
        selected[j] = (x < 0 ? e : 1.0) / (1.0 + e);
        denominator += selected[j];
    }
    if (!(denominator > 0))
        return;
    for (unsigned j = 0; j < k; ++j)
        work->weights[j] = __double2float_rn(gain * (selected[j] / denominator));
#else
    for (unsigned j = 0; j < k; j++)
#ifdef IFN_ROUTE_TREE_CONTROL
        work->weights[j] = gain * __fdividef(work->scores[work->ids[j]], total);
#else
        work->weights[j] = gain * (work->scores[work->ids[j]] / total);
#endif
#endif
    work->invalid = 0;
}
} // namespace ifn_cuda
#endif
