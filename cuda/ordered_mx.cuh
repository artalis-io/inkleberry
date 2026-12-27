/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original qualification kernels. No retained device code modified. */
#ifndef IFN_ORDERED_MX_CUH
#define IFN_ORDERED_MX_CUH
#include <cuda_runtime.h>
#include <stdint.h>

namespace ifn_cuda {
/* One E8M0 scale per 32 consecutive values. Code zero is 2^-127.
 * Reserved encodings must propagate a nonfinite row to the consumer. */
template <bool ifn_four>
static __device__ float ifn_mx_value(const uint8_t *w, size_t i, unsigned scale) {
    if (scale == 255)
        return __uint_as_float(0x7fc00000u);
    unsigned code, sign, exponent, mantissa;
    float magnitude;
    if constexpr (ifn_four) {
        code = (w[i / 2] >> (4 * (i % 2))) & 15u;
        sign = code & 8u;
        exponent = (code >> 1) & 3u;
        mantissa = code & 1u;
        magnitude = exponent ? ldexpf((float)(2 + mantissa), (int)exponent - 2) : 0.5f * mantissa;
    } else {
        code = w[i];
        if ((code & 127u) == 127u)
            return __uint_as_float(0x7fc00000u);
        sign = code & 128u;
        exponent = (code >> 3) & 15u;
        mantissa = code & 7u;
        magnitude = exponent ? ldexpf((float)(8 + mantissa), (int)exponent - 10)
                             : ldexpf((float)mantissa, -9);
    }
    return ldexpf(sign ? -magnitude : magnitude, (int)scale - 127);
}

template <bool ifn_four>
static __global__ void ifn_ordered_mx(const uint8_t *weights, const uint8_t *scales,
                                      const float *input, float *out, size_t rows, size_t cols) {
    size_t row = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows)
        return;
    float sum = 0;
    for (size_t i = 0; i < cols; i++) {
        size_t index = row * cols + i;
        float value = ifn_mx_value<ifn_four>(weights, index, scales[index / 32]);
        sum = __fadd_rn(sum, __fmul_rn(input[i], value));
    }
    out[row] = sum;
}
} // namespace ifn_cuda
#endif
