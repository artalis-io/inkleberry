/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original ordered controls. Retained device sources unchanged. */
#ifndef IFN_ORDERED_MATH_CUH
#define IFN_ORDERED_MATH_CUH
#include <cuda_runtime.h>

namespace ifn_cuda {
/* Reduce transcendental error before rounding to the FP32 operator
 * boundary. A one-ulp expf difference can flip a subsequent BF16 tie.
 * This is not a guarantee of bitwise identity with every host libm. */
static __device__ __forceinline__ float ifn_ordered_exp(float x) {
    return __double2float_rn(exp((double)x));
}
} // namespace ifn_cuda
#endif
