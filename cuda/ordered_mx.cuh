/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original qualification kernels. No retained device code modified. */
#ifndef IFN_ORDERED_MX_CUH
#define IFN_ORDERED_MX_CUH
#include <cuda_runtime.h>
#ifdef IFN_FP8_CURVE_CONTROL
#include "ordered_scaled.cuh"
#endif
#include <cuda_fp8.h>
#include <stdint.h>
#if defined(IFN_MX4_GROUP_CONTROL) && defined(IFN_MX4_SUBGROUP_CONTROL)
#include "spark_mxfp4.cuh"
#include "core/ordered/route_types.h"
#endif
#if defined(IFN_MX4_WARP_CONTROL) || defined(IFN_MX8_WARP_CONTROL)
#include "ordered_math.cuh"
#endif

namespace ifn_cuda {
/* Ordered activation and cache conversion. One thread or one full warp owns a group.
 * The default reserves zero for cleared groups. Full E8M0 instead
 * clamps the minimum scale to 2^-127. Code 255 and NaNs
 * propagate invalid input or reconstruction overflow to the consumer. */
enum class ifn_scale_rule { ifn_clear_minimum, ifn_exact, ifn_fp32_log2 };
// Only build a normal power of two. Explicit RN multiply also preserves
// signed zero, gradual underflow and overflow in the non-FTZ trial.
template <bool ifn_fast>
static __device__ __forceinline__ float ifn_scale_fp8(float value, int shift) {
    if constexpr (ifn_fast) {
        if (shift >= -126 && shift <= 127)
            return __fmul_rn(value, __uint_as_float(unsigned(127 + shift) << 23));
    }
    return ldexpf(value, shift);
}

template <ifn_scale_rule ifn_rule, unsigned ifn_lanes, bool ifn_fast>
static __device__ __forceinline__ void ifn_dynamic_group(const float *src, float *group,
                                                         unsigned width, float floor_amax,
                                                         uint8_t *scale, unsigned lane) {
    float peak = floor_amax;
    bool valid = true;
    for (unsigned j = lane; j < width; j += ifn_lanes) {
        valid = valid && isfinite(src[j]);
        peak = fmaxf(peak, fabsf(src[j]));
    }
    if constexpr (ifn_lanes == 32) {
        // The group bound above is uniform within every participating warp.
        valid = __all_sync(0xffffffffu, valid);
        for (int mask = 16; mask; mask >>= 1)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, mask));
    }
    int e = 0;
    // 448 = 0.875 * 2^9. Avoid underflow when deciding the scale.
    float fraction = frexpf(peak, &e);
    e += fraction > 0.875f ? -8 : -9;
    bool zero = !peak || e <= -127;
    if constexpr (ifn_rule == ifn_scale_rule::ifn_fp32_log2) {
        // Round both the quotient and logarithm before ceil. Near an
        // integer exponent this can select a smaller scale than frexp.
        if (valid) {
            float ratio = __fdiv_rn(fmaxf(peak, 0x1p-126f), 448.0f);
            float exponent = __double2float_rn(log2((double)ratio));
            e = (int)fmaxf(-127.0f, ceilf(exponent));
        }
        zero = false;
    } else if constexpr (ifn_rule == ifn_scale_rule::ifn_exact) {
        if (zero)
            e = -127;
        zero = false;
    }
    if (valid) {
        for (unsigned j = lane; j < width; j += ifn_lanes) {
            if (zero)
                group[j] = 0;
            else {
                __nv_fp8_e4m3 code(ifn_scale_fp8<ifn_fast>(src[j], -e));
                group[j] = ifn_scale_fp8<ifn_fast>(static_cast<float>(code), e);
                valid = valid && isfinite(group[j]);
            }
        }
    }
    // A single reconstruction overflow invalidates the entire group.
    if constexpr (ifn_lanes == 32)
        valid = __all_sync(0xffffffffu, valid);
    if (!valid)
        for (unsigned j = lane; j < width; j += ifn_lanes)
            group[j] = __uint_as_float(0x7fc00000u);
    if (!lane)
        *scale = valid ? (zero ? 0 : (uint8_t)(127 + e)) : 255;
}

template <ifn_scale_rule ifn_rule, unsigned ifn_lanes, bool ifn_fast = false, bool ifn_curve = false, bool ifn_round = false>
static __global__ void ifn_dynamic_fp8(float *values, unsigned width, float floor_amax,
                                       uint8_t *scales, size_t groups
#ifdef IFN_FP8_SOURCE_CONTROL
                                       , const float *source
#ifdef IFN_FP8_CURVE_CONTROL
                                       , float *observed = nullptr, const float *curve = nullptr
#endif
#endif
                                       ) {
    static_assert(ifn_lanes == 1 || ifn_lanes == 32);
    const unsigned lane = threadIdx.x % ifn_lanes;
    size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) / ifn_lanes;
    if (i >= groups)
        return;
    float *group = values + i * width;
#ifdef IFN_FP8_SOURCE_CONTROL
    const float *src = source + i * width;
#else
    const float *src = group;
#endif
#ifdef IFN_FP8_CURVE_CONTROL
    if constexpr (ifn_curve || ifn_round) {
        static_assert(!(ifn_curve && ifn_round));
        static_assert(ifn_lanes == 32);
        // Exactly one element per lane. Retain the rounded pre-conversion
        // value for the observer even if another lane invalidates the group.
        float y = ifn_round ? __bfloat162float(__float2bfloat16_rn(src[lane]))
                            : ifn_curve_value(src[lane], curve);
        observed[i * width + lane] = y;
        src = observed + i * width;
    }
#endif
    ifn_dynamic_group<ifn_rule, ifn_lanes, ifn_fast>(src, group, width, floor_amax,
                                                      scales + i, lane);
}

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
#if defined(IFN_MX4_WARP_CONTROL) || defined(IFN_MX8_WARP_CONTROL)
/* Independent implementation of the warp-row mapping studied in
 * andginja/spark.cu 8f84f48 src/kernels_mxfp4.cuh. Parallelize only
 * decoding and multiplication. A tree reduction would change routing.
 * One complete warp owns each row, including in the partial last CTA. */
template <bool ifn_four>
static __device__ __forceinline__ void ifn_ordered_mx_row(const uint8_t *weights, const uint8_t *scales,
                                            const float *input, float *out, size_t rows,
                                            size_t cols) {
    size_t row = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows)
        return;
    unsigned lane = threadIdx.x % 32;
    float sum = 0;
    for (size_t base = 0; base < cols; base += 32) {
        size_t index = row * cols + base;
        float value = ifn_mx_value<ifn_four>(weights, index + lane, scales[index / 32]);
        float product = __fmul_rn(input[base + lane], value);
        sum = ifn_ordered_add_warp(sum, product);
    }
    if (!lane)
        out[row] = sum;
}

template <bool ifn_four>
static __global__ void ifn_ordered_mx_warp(const uint8_t *weights, const uint8_t *scales,
                                            const float *input, float *out, size_t rows,
                                            size_t cols) {
    ifn_ordered_mx_row<ifn_four>(weights, scales, input, out, rows, cols);
}
#ifdef IFN_MX4_GROUP_CONTROL
/* The second grid dimension indexes independent projections. Pass the
 * compact pointer list by value, avoiding device-side table ownership. */
struct ifn_mx4_slot {
    const uint8_t *weights, *scales;
    const float *input;
    float *output;
};
struct ifn_mx4_group {
    static constexpr bool ifn_indexed = false;
    ifn_mx4_slot slots[16];

    __device__ ifn_mx4_slot resolve(unsigned slot) const {
        return slots[slot];
    }
};
#ifdef IFN_MX4_SUBGROUP_CONTROL
struct ifn_mx4_indexed {
    static constexpr bool ifn_indexed = true;
    const uint8_t *weights, *scales;
    size_t weight_stride, scale_stride;
    unsigned entries;
    const ifn_route_work *route;
    const float *input;
    float *output;
    size_t input_stride, output_stride;
    unsigned *invalid;

    __device__ ifn_mx4_slot resolve(unsigned slot) const {
        float *dst = output + slot * output_stride;
        // The router can exit before writing any IDs. Never consume a
        // stale ID or form an offset before both checks succeed.
        unsigned id = route->invalid ? entries : route->ids[slot];
        if (id >= entries) {
            if (!blockIdx.x && !threadIdx.x)
                atomicOr(invalid, 1u);
            return {nullptr, nullptr, nullptr, dst};
        }
        return {weights + id * weight_stride, scales + id * scale_stride,
                input + slot * input_stride, dst};
    }
};
#ifdef IFN_MX4_UNROLL_CONTROL
// One vector, eight float4 loads. Keep separate 32-FMA chains and
// apply each scale once. Fall back to the attributed spark.cu helper
// for exceptional scales, including decoded weight overflow checks.
template <unsigned ifn_count>
static __device__ void ifn_mx4_dot_unrolled(const uint4 *weights, const uint8_t *scales,
                                            size_t stride, const float4 *x,
                                            float (&acc)[ifn_count]) {
    uint4 data[ifn_count];
    uint8_t scale[ifn_count];
    bool special = false;
#pragma unroll
    for (unsigned r = 0; r < ifn_count; ++r) {
        data[r] = ifn_spark_ld_nc_u4(weights + r * stride);
        scale[r] = scales[r * stride];
        special |= scale[r] >= 253;
    }
    if (special) {
#pragma unroll
        for (unsigned r = 0; r < ifn_count; ++r) {
            float one[] = {acc[r]};
            ifn_spark_mxfp4_dot32_ws_f32<1>(data[r], scale[r], x, 8, one);
            acc[r] = one[0];
        }
        return;
    }
    float sum[ifn_count] = {};
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        float4 v = ifn_spark_ld_nc_f4(x + j);
#pragma unroll
        for (unsigned r = 0; r < ifn_count; ++r) {
            const unsigned words[] = {data[r].x, data[r].y, data[r].z, data[r].w};
            unsigned half = words[j / 2] >> (16 * (j % 2));
            float2 a = ifn_spark_unpack_e2m1x2((uint8_t)half);
            float2 b = ifn_spark_unpack_e2m1x2((uint8_t)(half >> 8));
            sum[r] = __fmaf_rn(a.x, v.x, sum[r]);
            sum[r] = __fmaf_rn(a.y, v.y, sum[r]);
            sum[r] = __fmaf_rn(b.x, v.z, sum[r]);
            sum[r] = __fmaf_rn(b.y, v.w, sum[r]);
        }
    }
#pragma unroll
    for (unsigned r = 0; r < ifn_count; ++r)
        acc[r] = __fmaf_rn(sum[r], ifn_spark_ue8m0_to_f32(scale[r]), acc[r]);
}
#endif
/* Batched adaptation of André Ginja's spark.cu MXFP4 GEMV. See the
 * pinned helper in spark_mxfp4.cuh for the MIT notice and provenance.
 * Each subgroup consumes independent rows. No cross-expert reduction. */
template <unsigned ifn_width, unsigned ifn_count = 1, class ifn_group>
static __global__ void ifn_mx4_vector_rows(ifn_group group, size_t rows, size_t cols) {
    const auto item = group.resolve(blockIdx.y);
    const size_t row = (((size_t)blockIdx.x * blockDim.x + threadIdx.x) / ifn_width) * ifn_count;
    const unsigned lane = threadIdx.x % ifn_width;
    const unsigned active = __ballot_sync(0xffffffffu, row < rows);
    if (row >= rows)
        return;
    if (ifn_group::ifn_indexed && !item.weights) {
        if (!lane)
            for (unsigned r = 0; r < ifn_count; ++r)
                item.output[row + r] = 0;
        return;
    }
    const size_t blocks = cols / 32;
    const auto w = reinterpret_cast<const uint4 *>(item.weights) + row * blocks;
    const auto x = reinterpret_cast<const float4 *>(item.input);
    float acc[ifn_count] = {};
    for (size_t j = lane; j < blocks; j += ifn_width)
#ifdef IFN_MX4_UNROLL_CONTROL
        ifn_mx4_dot_unrolled<ifn_count>(w + j, item.scales + row * blocks + j, blocks,
                                         x + 8 * j, acc);
#else
        ifn_spark_mxfp4_dot32_ws_f32<1>(ifn_spark_ld_nc_u4(w + j), item.scales[row * blocks + j],
                                        x + 8 * j, (int)(cols / 4), acc);
#endif
#pragma unroll
    for (unsigned r = 0; r < ifn_count; ++r) {
#pragma unroll
        for (unsigned step = ifn_width / 2; step; step /= 2)
            acc[r] += __shfl_xor_sync(active, acc[r], step, ifn_width);
        if (!lane)
            item.output[row + r] = acc[r];
    }
}
#else
static __global__ void ifn_mx4_group_rows(ifn_mx4_group group, size_t rows, size_t cols) {
    auto item = group.slots[blockIdx.y];
    ifn_ordered_mx_row<true>(item.weights, item.scales, item.input, item.output, rows, cols);
}
#endif
#endif
#endif
} // namespace ifn_cuda
#endif
