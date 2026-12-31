/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original scaled BF16 to MXFP8 conversion. No retained kernel changes. */
#ifndef IFN_ORDERED_SCALED_CUH
#define IFN_ORDERED_SCALED_CUH
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace ifn_cuda {
// Optional per-group divisor for weights without checkpoint scales.
// BF16 magnitude codes are ordered as unsigned integers. For a finite
// normal peak with biased exponent E, 448 = 1.75 * 2^8, so the smallest
// fitting divisor has biased exponent E-8 or E-7. The existing packer
// rejects zero divisors, including unsupported nonzero underflow groups.
static __global__ void ifn_mxfp8_divisors(const uint16_t *src, size_t groups, float *divisors) {
    size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= groups)
        return;
    unsigned lane = threadIdx.x % 32;
    unsigned peak = src[32 * i + lane] & 0x7fffu;
    for (int step = 16; step; step >>= 1)
        peak = max(peak, __shfl_xor_sync(0xffffffffu, peak, step));
    if (!lane) {
        unsigned exponent = peak >> 7;
        unsigned shift = (peak & 127u) > 96u ? 7u : 8u;
        divisors[i] = !peak ? 1.0f : exponent > shift && exponent < 255
                                          ? __uint_as_float((exponent - shift) << 23)
                                          : 0.0f;
    }
}

static __global__ void ifn_pack_mxfp8(const uint16_t *src, const float *divisors, size_t groups,
                                      uint8_t *values, uint8_t *scales, unsigned *invalid) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= groups)
        return;
    unsigned bits = __float_as_uint(divisors[i]);
    unsigned exponent = bits >> 23;
    if ((bits & 0x7fffffu) || !exponent || exponent >= 255) {
        atomicOr(invalid, 1u);
        return;
    }
    scales[i] = (uint8_t)exponent;
    for (unsigned j = 0; j < 32; ++j) {
        size_t k = 32 * i + j;
        float x = __uint_as_float((unsigned)src[k] << 16);
        if (!isfinite(x)) {
            atomicOr(invalid, 2u);
            return;
        }
        // Rescale exactly in binary64, including subnormal BF16 and extreme divisors.
        double scaled = ldexp((double)x, 127 - (int)exponent);
        uint8_t code = __nv_cvt_double_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3);
        values[k] = code;
    }
}

static __global__ void ifn_scaled_round(float *values, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        values[i] = __bfloat162float(__float2bfloat16_rn(values[i]));
}

/* Dense and shared branches use a single BF16 rounding after squaring. */
static __global__ void ifn_dense_square(float *x, unsigned width, float cap) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width || !isfinite(x[i]))
        return;
    // Evaluate tanh in binary64 before the FP32 multiply and square.
    // The CUDA float approximation can cross a BF16 rounding midpoint.
    float y = fmaxf(0, cap * (float)tanh((double)(x[i] / cap)));
    x[i] = __bfloat162float(__float2bfloat16_rn(y * y));
}

#ifndef IFN_SCALED_WIDE_CONTROL
static __device__ __forceinline__ float ifn_curve_value(float x, const float *curve) {
    unsigned bits = __float_as_uint(x);
    if ((bits & 65535u) || !isfinite(x))
        return __uint_as_float(0x7fc00000u);
    float y = (bits >> 31) ? 0.0f : curve[bits >> 16];
    return __bfloat162float(__float2bfloat16_rn(y * y));
}
#endif

/* Finite BF16 input and nonnegative half of the session activation
 * curve. A non-BF16 input is a misplaced rounding boundary. */
static __global__ void ifn_curve_square(float *x, unsigned width, const float *curve) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width)
        return;
#ifdef IFN_SCALED_WIDE_CONTROL
    unsigned bits = __float_as_uint(x[i]);
    if ((bits & 65535u) || !isfinite(x[i])) {
        x[i] = __uint_as_float(0x7fc00000u);
        return;
    }
    // Isolate intermediate rounding before the final BF16 boundary.
    (void)curve;
    double y = fmax(0., 16. * tanh((double)x[i] / 16.));
    x[i] = __bfloat162float(__float2bfloat16_rn((float)(y * y)));
#else
    x[i] = ifn_curve_value(x[i], curve);
#endif
}
} // namespace ifn_cuda
#endif
