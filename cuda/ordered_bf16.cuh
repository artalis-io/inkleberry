/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original qualification kernel. No retained device code modified. */
#ifndef IFN_ORDERED_BF16_CUH
#define IFN_ORDERED_BF16_CUH
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace ifn_cuda {
/* One sequential FP32 dot per row, matching the scalar control's column
 * order. Inputs are admitted little-endian BF16 and FP32 respectively.
 * Nonfinite results propagate for the checked consumer to reject. */
static __global__ void ifn_ordered_bf16(const uint16_t *weights, const float *input, float *out,
                                        size_t rows, size_t cols, bool round_output) {
    size_t row = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows)
        return;
    float sum = 0;
    for (size_t i = 0; i < cols; i++) {
        float value = __uint_as_float((unsigned)weights[row * cols + i] << 16);
        sum = __fadd_rn(sum, __fmul_rn(input[i], value));
    }
    out[row] = round_output ? __bfloat162float(__float2bfloat16_rn(sum)) : sum;
}
} // namespace ifn_cuda
#endif
