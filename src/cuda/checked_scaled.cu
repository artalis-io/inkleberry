/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original ordered MXFP8 adapters. No retained ABI changes. */
#include "../engine/ordered/scaled.h"
#include "../../cuda/ordered_scaled.cuh"
#include "ordered_mx.hpp"
#ifdef IFN_MX8_PROJECT_CONTROL
#ifndef IFN_MX8_VECTOR_CONTROL
#error "Fused writeback requires vector alignment checks"
#endif
#include "../../cuda/mxfp8_project.cuh"
// Keep eight output rows per block and the existing lane reduction.
// The small projection stays paired even in the four-row trial.
#ifdef IFN_MX8_QUAD_CONTROL
static constexpr unsigned ifn_mx8_columns = 4;
#else
static constexpr unsigned ifn_mx8_columns = 2;
#endif
static constexpr unsigned ifn_mx8_threads = 8 * 32 / ifn_mx8_columns;
#endif

extern "C" int ifn_checked_pack_mxfp8(const uint16_t *src, size_t count, const float *divisors,
                                      size_t groups, uint8_t *packed, uint8_t *scales,
                                      unsigned *invalid, void *stream) {
    if (!src || !divisors || !packed || !scales || !invalid || !stream || !groups ||
        groups > INT_MAX || count > SIZE_MAX / sizeof *src || count % 32 || count / 32 != groups)
        return cudaErrorInvalidValue;
    auto s = static_cast<cudaStream_t>(stream);
    cudaError_t status = cudaMemsetAsync(invalid, 0, sizeof *invalid, s);
    if (status != cudaSuccess)
        return status;
    ifn_cuda::ifn_pack_mxfp8<<<(unsigned)((groups + 127) / 128), 128, 0, s>>>(
        src, divisors, groups, packed, scales, invalid);
    return cudaGetLastError();
}

extern "C" int ifn_checked_calibrate_mxfp8(const uint16_t *src, size_t count, float *scratch,
                                            size_t groups, uint8_t *packed, uint8_t *scales,
                                            unsigned *invalid, void *stream) {
    if (!src || !scratch || !packed || !scales || !invalid || !stream || !groups ||
        groups > INT_MAX || count > SIZE_MAX / sizeof *src || count % 32 || count / 32 != groups ||
        reinterpret_cast<uintptr_t>(src) % alignof(uint16_t) ||
        reinterpret_cast<uintptr_t>(scratch) % alignof(float) ||
        reinterpret_cast<uintptr_t>(invalid) % alignof(unsigned))
        return cudaErrorInvalidValue;
    auto s = static_cast<cudaStream_t>(stream);
    ifn_cuda::ifn_mxfp8_divisors<<<(unsigned)((groups + 3) / 4), 128, 0, s>>>(src, groups, scratch);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;
    return ifn_checked_pack_mxfp8(src, count, scratch, groups, packed, scales, invalid, stream);
}

extern "C" int ifn_checked_mxfp8_linear(const uint8_t *packed, size_t count, const uint8_t *scales,
                                         size_t groups, const float *input, size_t cols,
                                         float *output, size_t rows, void *stream) {
    if (input == output)
        return cudaErrorInvalidValue;
    return (int)ifn_cuda::ifn_ordered_mx_linear(ifn_cuda::ifn_mx_kind::ifn_e4m3fn, packed, count,
                                                scales, groups, input, cols, output, rows, stream);
}

#ifdef IFN_FP8_SOURCE_CONTROL
static cudaError_t ifn_prepare_activation(const float *source, float *input, size_t cols,
                                          uint8_t *powers, void *stream) {
    if (!source)
        return cudaErrorInvalidValue;
    return ifn_cuda::ifn_ordered_dynamic_fp8(input, cols, 32, 0, powers, cols / 32, stream, source);
}
#endif

extern "C" int ifn_checked_mxfp8_project(const uint8_t *packed, size_t count, const uint8_t *scales,
                                         size_t groups, float *input,
#ifdef IFN_FP8_SOURCE_CONTROL
                              const float *source,
#endif
                              size_t cols,
                                         uint8_t *activation_scales, float *output, size_t rows,
                                         void *stream) {
    if (!packed || !scales || !output || !rows || rows > INT_MAX || !cols || cols % 32 ||
        cols > SIZE_MAX / sizeof(float) / rows || rows * cols != count || count / 32 != groups ||
        input == output || reinterpret_cast<uintptr_t>(output) % alignof(float))
        return cudaErrorInvalidValue;
#ifdef IFN_MX8_VECTOR_CONTROL
    if (reinterpret_cast<uintptr_t>(packed) % alignof(uint4) ||
        reinterpret_cast<uintptr_t>(input) % alignof(float4))
        return cudaErrorInvalidValue;
#endif
#ifdef IFN_FP8_SOURCE_CONTROL
    auto status = ifn_prepare_activation(source, input, cols, activation_scales, stream);
#else
    auto status =
        ifn_cuda::ifn_ordered_dynamic_fp8(input, cols, 32, 0, activation_scales, cols / 32, stream);
#endif
    if (status != cudaSuccess)
        return status;
#ifdef IFN_MX8_PROJECT_CONTROL
    auto s = static_cast<cudaStream_t>(stream);
    const auto *weights = reinterpret_cast<const uint4 *>(packed);
    const auto *x = reinterpret_cast<const float4 *>(input);
#ifdef IFN_MX8_PAIR_CONTROL
#ifdef IFN_MX8_QUAD_CONTROL
    if ((rows == 4096 || rows == 12288) && cols == 3072)
        ifn_cuda::ifn_mxfp8_project_rows<4><<<(unsigned)(rows / 8), 64, 0, s>>>(
            weights, scales, x, output, rows, cols / 32);
    else
#endif
    if (rows % 2 == 0)
        ifn_cuda::ifn_mxfp8_project_rows<2><<<(unsigned)((rows + 7) / 8), 128, 0, s>>>(
            weights, scales, x, output, rows, cols / 32);
    else
#endif
        ifn_cuda::ifn_mxfp8_project_rows<1><<<(unsigned)((rows + 3) / 4), 128, 0, s>>>(
            weights, scales, x, output, rows, cols / 32);
#else
    status = ifn_cuda::ifn_ordered_mx_linear(ifn_cuda::ifn_mx_kind::ifn_e4m3fn, packed, count,
                                             scales, groups, input, cols, output, rows, stream);
    if (status != cudaSuccess)
        return status;
    ifn_cuda::ifn_scaled_round<<<(unsigned)((rows + 127) / 128), 128, 0,
                                 static_cast<cudaStream_t>(stream)>>>(output, (unsigned)rows);
#endif
    return cudaGetLastError();
}

extern "C" int ifn_checked_dense_square(float *x, unsigned width, float cap, void *s) {
    if (!x || !width || width > INT_MAX || !(cap > 0 && cap <= FLT_MAX) || !s)
        return cudaErrorInvalidValue;
    ifn_cuda::ifn_dense_square<<<(width + 127) / 128, 128, 0, static_cast<cudaStream_t>(s)>>>(
        x, width, cap);
    return cudaGetLastError();
}

#ifdef IFN_FP8_STAGE_CONTROL
namespace ifn_cuda {
static __global__ void ifn_sparse_groups(
#ifdef IFN_PARITY_CONTROL
    const float *params,
#endif
    float *iq, float *index, float *key, float *value,
                                         uint8_t *scales, float *index_slot, float *key_slot,
                                         float *value_slot) {
    unsigned g = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (g >= 9)
        return;
    unsigned offset = 128 * (g < 4 ? g : g < 5 ? 0 : g < 7 ? g - 5 : g - 7);
    float *row = (g < 4 ? iq : g < 5 ? index : g < 7 ? key : value) + offset;
    ifn_dynamic_group<ifn_scale_rule::ifn_clear_minimum, 32, true>(
        row, row, 128, g < 5 ? 1e-10f : 0.0f, scales + g, lane);
    if (g >= 4) {
        float *slot = (g < 5 ? index_slot : g < 7 ? key_slot : value_slot) + offset;
#ifdef IFN_PARITY_CONTROL
        if (params)
            slot += (unsigned)params[1] * (g < 5 ? 128 : 256);
#endif
#pragma unroll
        for (unsigned j = lane; j < 128; j += 32)
            slot[j] = row[j];
    }
}
} // namespace ifn_cuda

extern "C" int ifn_checked_sparse_groups(
#ifdef IFN_PARITY_CONTROL
    const float *params,
#endif
    float *iq, float *index, float *key, float *value,
                               uint8_t *scales, float *index_slot, float *key_slot,
                               float *value_slot, void *stream) {
    if (!stream)
        return cudaErrorInvalidValue;
    const void *ptr[] = {iq, index, key, value, index_slot, key_slot, value_slot, scales};
    const size_t bytes[] = {2048, 512, 1024, 1024, 512, 1024, 1024, 9};
    for (unsigned i = 0; i < 8; ++i) {
        uintptr_t x = (uintptr_t)ptr[i];
        if (!x || (i < 7 && x % alignof(float)))
            return cudaErrorInvalidValue;
        for (unsigned j = 0; j < i; ++j) {
            uintptr_t y = (uintptr_t)ptr[j];
            if (x < y ? y - x < bytes[i] : x - y < bytes[j])
                return cudaErrorInvalidValue;
        }
    }
    ifn_cuda::ifn_sparse_groups<<<3, 128, 0, static_cast<cudaStream_t>(stream)>>>(
#ifdef IFN_PARITY_CONTROL
        params,
#endif
        iq, index, key, value, scales, index_slot, key_slot, value_slot);
    return cudaGetLastError();
}
#endif

extern "C" int ifn_checked_fp8_groups(float *x, size_t count, unsigned width, float floor_amax,
                                      uint8_t *scales, size_t groups, void *s) {
    return (int)ifn_cuda::ifn_ordered_dynamic_fp8(x, count, width, floor_amax, scales, groups, s);
}

extern "C" int ifn_checked_mxfp8_groups(float *x, size_t count, uint8_t *scales, size_t groups,
                                        void *s) {
    return (int)ifn_cuda::ifn_ordered_dynamic_fp8<ifn_cuda::ifn_scale_rule::ifn_exact>(
        x, count, 32, 0, scales, groups, s);
}

extern "C" int ifn_checked_log2_groups(float *x, size_t count, uint8_t *scales, size_t groups,
                                       void *s) {
    return (int)ifn_cuda::ifn_ordered_dynamic_fp8<ifn_cuda::ifn_scale_rule::ifn_fp32_log2>(
        x, count, 32, 0, scales, groups, s);
}

extern "C" int ifn_checked_round_row(float *x, unsigned width, void *s) {
    if (!x || !width || width > INT_MAX || !s)
        return cudaErrorInvalidValue;
    ifn_cuda::ifn_scaled_round<<<(width + 127) / 128, 128, 0, static_cast<cudaStream_t>(s)>>>(
        x, width);
    return cudaGetLastError();
}

extern "C" int ifn_checked_curve_square(float *x, unsigned width, const float *curve, size_t count,
                                        void *s) {
    if (!x || !width || width > INT_MAX || !s || !curve || count != 0x7f80u)
        return cudaErrorInvalidValue;
    ifn_cuda::ifn_curve_square<<<(width + 127) / 128, 128, 0, static_cast<cudaStream_t>(s)>>>(
        x, width, curve);
    return cudaGetLastError();
}

#ifdef IFN_MX8_WRITE_CONTROL
#include "../../cuda/ordered_residual.cuh"
namespace ifn_cuda {
static __global__ void ifn_write_factors(const uint16_t *write, const uint16_t *keep, float *f) {
    unsigned i = threadIdx.x;
    if (i < 3) {
        f[2*i] = 2 * ifn_row_sigmoid(ifn_row_weight(write[i]));
        f[2*i+1] = __fmaf_rn(-0.1f, ifn_row_sigmoid(-ifn_row_weight(keep[i])), 1.0f);
    }
}

// Lane zero broadcasts each rounded projection to three residual streams.
static __global__ void ifn_mxfp8_write(const uint4 *weights, const uint8_t *scales,
                                          const float4 *input, size_t groups, float *projection,
                                          const float *rows, const float *extra,
                                          const float *factors,
#ifdef IFN_FINITE_WRITE_CONTROL
                                          unsigned *invalid,
#endif
                                          float *out) {
    constexpr unsigned n = ifn_mx8_columns;
    unsigned lane = threadIdx.x % 32, first = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * n;
    float acc[n] = {};
    ifn_mxfp8_dot<n>(weights, scales, input, first, groups, acc);
    unsigned i = first + lane % n, j = lane / n;
    float value = __shfl_sync(0xffffffffu, acc[0], 0);
#pragma unroll
    for (unsigned r = 1; r < n; ++r) {
        float v = __shfl_sync(0xffffffffu, acc[r], 0);
        if (lane % n == r)
            value = v;
    }
    if (lane < n)
        projection[i] = value;
    if (j < 3) {
        float update = value + (extra ? extra[i] : 0);
        unsigned k = j * 3072 + i;
        out[k] = ifn_row_round(__fmaf_rn(factors[2*j], update, rows[k] * factors[2*j+1]));
#ifdef IFN_FINITE_WRITE_CONTROL
        if (invalid && !isfinite(out[k]))
            atomicOr(invalid, 1u);
#endif
    }
}

} // namespace ifn_cuda

extern "C" int ifn_checked_write_factors(const uint16_t *write, const uint16_t *keep,
                                         float *factors, void *stream) {
    if (!write || !keep || !factors || !stream ||
        reinterpret_cast<uintptr_t>(write) % 2 || reinterpret_cast<uintptr_t>(keep) % 2 ||
        reinterpret_cast<uintptr_t>(factors) % alignof(float))
        return cudaErrorInvalidValue;
    ifn_cuda::ifn_write_factors<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(write, keep, factors);
    return cudaGetLastError();
}

#ifdef IFN_FP8_CURVE_CONTROL
extern "C" int ifn_checked_observed_groups(float *observed, size_t count, const float *curve,
                                          size_t curve_count, float *rounded, uint8_t *powers,
                                          void *stream) {
#ifndef IFN_FP8_ROUND_CONTROL
    if (!curve)
        return curve_count ? cudaErrorInvalidValue
                           : ifn_prepare_activation(observed, rounded, count, powers, stream);
#endif
    if (!observed || !rounded || !powers || !stream || !count || count > INT_MAX ||
        count % 32 || curve_count != (curve ? 0x7f80 : 0) ||
        ((uintptr_t)observed | (uintptr_t)curve | (uintptr_t)rounded) % alignof(float))
        return cudaErrorInvalidValue;
    uintptr_t x = (uintptr_t)observed, y = (uintptr_t)rounded;
    if ((x < y ? y - x : x - y) < count * sizeof(float))
        return cudaErrorInvalidValue;
#ifdef IFN_FP8_ROUND_CONTROL
    if (!curve) {
        ifn_cuda::ifn_dynamic_fp8<ifn_cuda::ifn_scale_rule::ifn_clear_minimum, 32, true, false, true>
            <<<(unsigned)((count + 127) / 128), 128, 0, static_cast<cudaStream_t>(stream)>>>(
                rounded, 32, 0, powers, count / 32, observed, observed);
        return cudaGetLastError();
    }
#endif
    ifn_cuda::ifn_dynamic_fp8<ifn_cuda::ifn_scale_rule::ifn_clear_minimum, 32, true, true>
        <<<(unsigned)((count + 127) / 128), 128, 0, static_cast<cudaStream_t>(stream)>>>(
            rounded, 32, 0, powers, count / 32, observed, observed, curve);
    return cudaGetLastError();
}
#endif

extern "C" int ifn_checked_mxfp8_write(const uint8_t *packed, size_t count, const uint8_t *scales,
                                       size_t groups, float *input,
#if defined(IFN_FP8_SOURCE_CONTROL) && !defined(IFN_FP8_CURVE_CONTROL)
                              const float *source,
#endif
                              size_t cols, uint8_t *powers,
                                       float *projection, size_t width, const float *rows,
                                       const float *extra, const float *factors,
#ifdef IFN_FINITE_WRITE_CONTROL
                                       unsigned *invalid,
#endif
                                       float *out,
                                       void *stream) {
#ifdef IFN_FINITE_WRITE_CONTROL
    if ((uintptr_t)invalid % alignof(unsigned))
        return cudaErrorInvalidValue;
#endif
    if (!packed || !scales || !input || !powers || !projection || !rows || !factors || !out ||
        !stream || width != 3072 || !cols || cols > INT_MAX || cols % 32 ||
        cols > SIZE_MAX / width || count != width * cols || groups != count / 32 ||
        reinterpret_cast<uintptr_t>(packed) % alignof(uint4) ||
        reinterpret_cast<uintptr_t>(input) % alignof(float4) ||
        (reinterpret_cast<uintptr_t>(projection) | reinterpret_cast<uintptr_t>(rows) |
         reinterpret_cast<uintptr_t>(extra) | reinterpret_cast<uintptr_t>(factors) |
         reinterpret_cast<uintptr_t>(out)) % alignof(float) ||
        input == projection || projection == out || rows == out)
        return cudaErrorInvalidValue;
#ifndef IFN_FP8_CURVE_CONTROL
#ifdef IFN_FP8_SOURCE_CONTROL
    auto status = ifn_prepare_activation(source, input, cols, powers, stream);
#else
    auto status = ifn_checked_fp8_groups(input, cols, 32, 0, powers, cols / 32, stream);
#endif
    if (status)
        return status;
#endif
    ifn_cuda::ifn_mxfp8_write<<<384, ifn_mx8_threads, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint4 *>(packed), scales, reinterpret_cast<const float4 *>(input),
        cols / 32, projection, rows, extra, factors,
#ifdef IFN_FINITE_WRITE_CONTROL
        invalid,
#endif
        out);
    return cudaGetLastError();
}
#endif

#ifdef IFN_MX8_TRIPLET_CONTROL
namespace ifn_cuda {
// Block boundaries coincide with matrix boundaries. Keep the existing ordered
// reduction and BF16 store for each warp, including the two smaller matrices.
static __global__ void ifn_mxfp8_triplet(ifn_mxfp8_projection a, ifn_mxfp8_projection b,
                                         ifn_mxfp8_projection c, const float4 *input,
                                         size_t groups) {
    size_t first = (size_t)blockIdx.x * 8 + threadIdx.x / 32 * ifn_mx8_columns;
    if (first >= a.rows) {
        first -= a.rows;
        a = b;
        if (first >= b.rows) {
            first -= b.rows;
            a = c;
        }
    }
    float acc[ifn_mx8_columns] = {};
    ifn_mxfp8_dot<ifn_mx8_columns>(reinterpret_cast<const uint4 *>(a.packed),
                                   a.packed + a.rows * groups * 32, input, first, groups, acc);
    if (!(threadIdx.x & 31)) {
#pragma unroll
        for (unsigned r = 0; r < ifn_mx8_columns; ++r)
            a.output[first + r] = acc[r];
    }
}
} // namespace ifn_cuda

extern "C" int ifn_checked_mxfp8_triplet(const ifn_mxfp8_projection views[3], float *input,
#ifdef IFN_FP8_SOURCE_CONTROL
                              const float *source,
#endif
                              size_t cols, uint8_t *powers, void *stream) {
    if (!views || !input || !powers || !cols || cols > INT_MAX || cols % 32 ||
        reinterpret_cast<uintptr_t>(input) % alignof(float4))
        return cudaErrorInvalidValue;
    size_t rows = 0;
    for (unsigned i = 0; i < 3; ++i) {
        const auto &v = views[i];
        if (!v.packed || !v.output || v.output == input || !v.rows || v.rows % 8 ||
            v.rows > INT_MAX - rows || v.rows > SIZE_MAX / 33 / (cols / 32) ||
            v.bytes != v.rows * (cols / 32) * 33 ||
            reinterpret_cast<uintptr_t>(v.packed) % alignof(uint4) ||
            reinterpret_cast<uintptr_t>(v.output) % alignof(float))
            return cudaErrorInvalidValue;
        rows += v.rows;
    }
#ifdef IFN_FP8_SOURCE_CONTROL
    auto status = ifn_prepare_activation(source, input, cols, powers, stream);
#else
    auto status = ifn_checked_fp8_groups(input, cols, 32, 0, powers, cols / 32, stream);
#endif
    if (status)
        return status;
    ifn_cuda::ifn_mxfp8_triplet<<<(unsigned)(rows / 8), ifn_mx8_threads, 0, static_cast<cudaStream_t>(stream)>>>(
        views[0], views[1], views[2], reinterpret_cast<const float4 *>(input), cols / 32);
    return cudaGetLastError();
}
#endif

#ifdef IFN_MX8_INPUTS_CONTROL
extern "C" int ifn_checked_mxfp8_inputs(const uint8_t *packed, size_t count, const uint8_t *scales,
                                        size_t groups, float *left, float *right, size_t cols,
                                        uint8_t *left_power, uint8_t *right_power, float *y,
                                        float *z, size_t rows, void *stream) {
    if (!packed || !scales || !left || !right || !left_power || !right_power || !y || !z ||
        !stream || !rows || rows > INT_MAX || !cols || cols % 32 ||
        cols > SIZE_MAX / sizeof(float) / rows || rows * cols != count || count / 32 != groups ||
        left == right || left_power == right_power || y == z || y == left || y == right ||
        z == left || z == right || reinterpret_cast<uintptr_t>(packed) % alignof(uint4) ||
        reinterpret_cast<uintptr_t>(left) % alignof(float4) ||
        reinterpret_cast<uintptr_t>(right) % alignof(float4) ||
        reinterpret_cast<uintptr_t>(y) % alignof(float) ||
        reinterpret_cast<uintptr_t>(z) % alignof(float))
        return cudaErrorInvalidValue;
    auto status = ifn_checked_fp8_groups(left, cols, 32, 0, left_power, cols / 32, stream);
    if (!status)
        status = ifn_checked_fp8_groups(right, cols, 32, 0, right_power, cols / 32, stream);
    if (status)
        return status;
    ifn_cuda::ifn_mxfp8_inputs<<<(unsigned)((rows + 3) / 4), 128, 0,
                                  static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint4 *>(packed), scales, reinterpret_cast<const float4 *>(left),
        reinterpret_cast<const float4 *>(right), y, z, rows, cols / 32);
    return cudaGetLastError();
}
#endif
