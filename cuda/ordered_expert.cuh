/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original ordered activation and reduction controls. */
#ifndef IFN_ORDERED_EXPERT_CUH
#define IFN_ORDERED_EXPERT_CUH
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace ifn_cuda {
static __device__ float ifn_expert_round(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

static __global__ void ifn_capped_square(float *x, unsigned width, float cap) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width)
        return;
#ifdef IFN_EXPERT_F32_CONTROL
    /* Keep the accumulator through the square. Use a binary64 tanh
     * oracle before rounding to float to isolate BF16 boundaries. */
    if (!isfinite(x[i]))
        return;
    float y = fmaxf(0, cap * (float)tanh((double)(x[i] / cap)));
    x[i] = y * y;
#else
    float v = ifn_expert_round(x[i]);
    if (!isfinite(v)) {
        x[i] = v;
        return;
    }
    float y = ifn_expert_round(fmaxf(0, cap * tanhf(v / cap)));
    x[i] = ifn_expert_round(y * y);
#endif
}

/* Round each W2 output once, then reduce in selection order. */
static __global__ void ifn_ordered_weighted_sum(float *rows, const float *weights, float *sum,
                                                unsigned width, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width)
        return;
    float acc = 0;
    for (unsigned j = 0; j < count; ++j) {
        float &value = rows[(size_t)j * width + i];
        value = ifn_expert_round(value);
        acc = __fadd_rn(acc, __fmul_rn(value, weights[j]));
    }
    sum[i] = ifn_expert_round(acc);
}
} // namespace ifn_cuda
#endif
