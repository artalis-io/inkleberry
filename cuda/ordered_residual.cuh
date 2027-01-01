/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original ordered residual controls. Retained device sources unchanged. */
#ifndef IFN_ORDERED_RESIDUAL_CUH
#define IFN_ORDERED_RESIDUAL_CUH
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "ordered_math.cuh"

namespace ifn_cuda {
static __device__ float ifn_row_weight(uint16_t code) {
    return __uint_as_float((unsigned)code << 16);
}

static __device__ float ifn_row_round(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

static __device__ float ifn_row_sigmoid(float x) {
    float e = ifn_ordered_exp(-fabsf(x));
    return (x < 0 ? e : 1.0f) / (1 + e);
}

static __global__ void ifn_broadcast_row(const uint16_t *row, unsigned width, unsigned streams,
                                         float *out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width)
        for (unsigned j = 0; j < streams; j++)
            out[(size_t)j * width + i] = ifn_row_weight(row[i]);
}

static __global__ void ifn_mix_rows(const float *rows, const uint16_t *logits, unsigned width,
                                    unsigned streams, float *out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width)
        return;
    float sum = 0;
    for (unsigned j = 0; j < streams; j++) {
        float factor = ifn_row_round(ifn_row_sigmoid(ifn_row_weight(logits[j])));
        sum = __fmaf_rn(factor, rows[(size_t)j * width + i], sum);
    }
    out[i] = ifn_row_round(sum);
}

#ifdef IFN_RESIDUAL_PACKED_CONTROL
// Diagnostic for the observed 4096-element tile, eight values per lane.
// Explicit FP32 reduction order. All 512 threads participate, even for
// masked lanes. The final barrier also permits in-place normalization.
static __global__ void ifn_rms_tile(const float *x, const uint16_t *gain, unsigned width,
                                     float epsilon, float *out) {
    __shared__ float partial[16], inverse;
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned first = threadIdx.x * 8;
    float squares[8];
    for (unsigned j = 0; j < 8; ++j) {
        float value = first + j < width ? x[first + j] : 0;
        squares[j] = value * value;
    }
    float even = (squares[0] + squares[2]) + (squares[4] + squares[6]);
    float odd = (squares[1] + squares[3]) + (squares[5] + squares[7]);
    float sum = even + odd;
    for (int mask = 16; mask; mask >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, mask);
    if (!lane)
        partial[warp] = sum;
    __syncthreads();
    if (!warp) {
        sum = partial[lane % 16];
        for (int mask = 8; mask; mask >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, mask);
        if (!lane)
            inverse = isfinite(sum) ? rsqrtf(sum / (float)width + epsilon)
                                      : __uint_as_float(0x7fc00000u);
    }
    __syncthreads();
    for (unsigned j = first; j < first + 8 && j < width; ++j)
        out[j] = ifn_row_round(x[j] * inverse * ifn_row_weight(gain[j]));
}

static __device__ float ifn_row_fast_sigmoid(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}
#endif

#ifdef IFN_NORM_QUAD_CONTROL
#if !defined(IFN_RMS_WARP_CONTROL) || defined(IFN_RESIDUAL_WIDE_CONTROL) || defined(IFN_RMS_STAGE_CONTROL)
#error "Quad staging requires ordered warp fallback and FP32 accumulation"
#endif
// Complete 64-element groups only. Four shared operands per load,
// with exactly the scalar FP32 addition chain. All threads enter.
template <bool ifn_square>
static __device__ float ifn_row_fold(const float *x, unsigned width, float center,
                                     float4 *stage) {
    for (unsigned i = threadIdx.x; i < width / 4; i += blockDim.x) {
        const float *v = x + 4 * i;
        float a = v[0] - center, b = v[1] - center, c = v[2] - center, d = v[3] - center;
        stage[i] = ifn_square ? make_float4(__fmul_rn(a, a), __fmul_rn(b, b),
                                             __fmul_rn(c, c), __fmul_rn(d, d))
                              : make_float4(a, b, c, d);
    }
    __syncthreads();
    float sum = 0;
    if (!threadIdx.x) {
        for (unsigned base = 0; base < width / 4; base += 16) {
#pragma unroll
            for (unsigned i = 0; i < 16; ++i) {
                const float4 v = stage[base + i];
                sum = __fadd_rn(sum, v.x);
                sum = __fadd_rn(sum, v.y);
                sum = __fadd_rn(sum, v.z);
                sum = __fadd_rn(sum, v.w);
            }
        }
    }
    return sum;
}
#endif

#ifdef IFN_RMS_CHUNK_CONTROL
#ifndef IFN_NORM_QUAD_CONTROL
#error "Chunked RMS requires the ordered quad fallback"
#endif
// A parallel prefix only predicts the exponent. The smaller groups
// shorten the serial replay when a partial sum crosses a power of two.
#ifdef IFN_RMS_EIGHT_CONTROL
constexpr unsigned ifn_mix_group = 8;
#elif defined(IFN_RMS_HALF_CONTROL)
constexpr unsigned ifn_mix_group = 16;
#else
constexpr unsigned ifn_mix_group = 32;
#endif
constexpr unsigned ifn_mix_threads = 4096 / ifn_mix_group;

// Within one normal binade, translation by an even number of ULPs
// preserves every ties-to-even addition. Tabulate both starting parities.
// Squares are nonnegative, so checking the end also bounds all prefixes.
template <unsigned ifn_group = 32, bool ifn_local = false, bool ifn_centered = false>
static __device__ float ifn_rms_chunks(const float *x, unsigned width, float center = 0) {
    static_assert(ifn_group == 8 || ifn_group == 16 || ifn_group == 32);
    constexpr unsigned max_groups = 3072 / ifn_group, threads = 4096 / ifn_group;
    __shared__ float squares[max_groups][ifn_group + 1], totals[threads / 32];
    __shared__ uint4 table[max_groups];
    const unsigned t = threadIdx.x, lane = t % 32, warp = t / 32;
    const unsigned groups = width / ifn_group, mask = 0x7f800000u;
    if constexpr (ifn_local) {
        // The register trial owns three vectors per thread.
        // Restore logical column order in the existing padded square table.
        static_assert(threads >= 256);
#pragma unroll
        for (unsigned k = 0; k < 12; ++k) {
            if (t >= 256)
                break;
            unsigned i = (t + (k / 4) * 256) * 4 + k % 4;
            squares[i / ifn_group][i % ifn_group] = __fmul_rn(x[k], x[k]);
        }
    } else {
        for (unsigned i = t; i < width; i += threads) {
            float v = ifn_centered ? __fsub_rn(x[i], center) : x[i];
            squares[i / ifn_group][i % ifn_group] = __fmul_rn(v, v);
        }
    }
    __syncthreads();

    float prefix = 0;
    if (t < groups) {
#pragma unroll
        for (unsigned j = 0; j < ifn_group; ++j)
            prefix += squares[t][j];
    }
    for (unsigned d = 1; d < 32; d *= 2) {
        float prior = __shfl_up_sync(0xffffffffu, prefix, d);
        if (lane >= d)
            prefix += prior;
    }
    if (lane == 31)
        totals[warp] = prefix;
    __syncthreads();
#ifdef IFN_RMS_SPAN_CONTROL
    unsigned active = __ballot_sync(0xffffffffu, t < groups);
#ifdef IFN_RMS_SEED_CONTROL
    // While the other warps compose increments,
    // start the serial fold on the spare warp. Early groups change
    // exponent frequently and the initial zero always needs replay.
    __shared__ float seed;
    constexpr unsigned seed_groups =
#ifdef IFN_RMS_LONG_SEED_CONTROL
        128 / ifn_group;
#else
        4;
#endif
    if (t == max_groups && groups >= seed_groups) {
        float sum = 0;
#pragma unroll
        for (unsigned j = 0; j < seed_groups * ifn_group; ++j)
            sum = __fadd_rn(sum, squares[j / ifn_group][j % ifn_group]);
        seed = sum;
    }
#endif
#endif
    if (t < groups) {
        for (unsigned i = 0; i < warp; ++i)
            prefix += totals[i];
        unsigned base = __float_as_uint(prefix) & mask;
        float even = __uint_as_float(base), odd = __uint_as_float(base + 1);
#pragma unroll
        for (unsigned j = 0; j < ifn_group; ++j) {
            even = __fadd_rn(even, squares[t][j]);
            odd = __fadd_rn(odd, squares[t][j]);
        }
        // Reject non-normal predictions and either simulated overflow.
        bool valid = base && base != mask && (__float_as_uint(odd) & mask) == base &&
                     (__float_as_uint(even) & mask) == base;
#ifdef IFN_RMS_SPAN_CONTROL
        // Compose adjacent translations. The right half sees the parity
        // produced by the left. Cap the increment at one full binade so
        // the final endpoint test cannot be fooled by integer wraparound.
        uint4 step = make_uint4(valid ? base : 0xffffffffu, __float_as_uint(even) - base,
                                __float_as_uint(odd) - (base + 1), 1);
        // A shuffle can compose at most one warp of adjacent groups.
#ifdef IFN_RMS_FULL_WARP_CONTROL
        constexpr unsigned span_limit = ifn_group == 16 ? 32 : 256 / ifn_group;
#else
        constexpr unsigned span_limit = 256 / ifn_group;
#endif
#pragma unroll
        for (unsigned d = 1; d < span_limit; d *= 2) {
            unsigned exponent = __shfl_down_sync(active, step.x, d);
            unsigned y = __shfl_down_sync(active, step.y, d);
            unsigned z = __shfl_down_sync(active, step.z, d);
            unsigned span = __shfl_down_sync(active, step.w, d);
            if (valid && lane + d < 32 && t + d < groups && step.w == d && exponent == base) {
                step.y = min(0x800000u, step.y + ((step.y & 1) ? z : y));
                step.z = min(0x800000u, step.z + ((step.z & 1) ? y : z));
                step.w += span;
            }
        }
        table[t] = step;
#else
        table[t] = make_uint4(valid ? base : 0xffffffffu, __float_as_uint(even) - base,
                              __float_as_uint(odd) - (base + 1), 0);
#endif
    }
    __syncthreads();
    unsigned bits = 0;
    if (!t) {
#ifdef IFN_RMS_SEED_CONTROL
        bits = groups >= seed_groups ? __float_as_uint(seed) : 0;
        unsigned first = groups >= seed_groups ? seed_groups : 0;
#else
        constexpr unsigned first = 0;
#endif
        for (unsigned i = first; i < groups; ++i) {
            uint4 entry = table[i];
            unsigned next = bits + ((bits & 1) ? entry.z : entry.y);
            if ((bits & mask) == entry.x && (next & mask) == entry.x) {
                bits = next;
#ifdef IFN_RMS_SPAN_CONTROL
                i += entry.w - 1;
#endif
            } else {
                float sum = __uint_as_float(bits);
#pragma unroll
                for (unsigned j = 0; j < ifn_group; ++j)
                    sum = __fadd_rn(sum, squares[i][j]);
                bits = __float_as_uint(sum);
            }
        }
    }
    return __uint_as_float(bits);
}
#endif

#ifdef IFN_TREE_RMS_CONTROL
// B1 only. All callers use complete warps and consume the sum on thread zero.
// A barrier after the warp reads protects scratch when LayerNorm calls twice.
static __device__ __forceinline__ float ifn_tree_block_sum(float value) {
    __shared__ float partial[32];
    unsigned lane = threadIdx.x % 32;
#pragma unroll
    for (unsigned delta = 16; delta; delta >>= 1)
        value = __fadd_rn(value, __shfl_down_sync(0xffffffffu, value, delta));
    if (!lane)
        partial[threadIdx.x / 32] = value;
    __syncthreads();
    if (threadIdx.x < 32) {
        value = lane < blockDim.x / 32 ? partial[lane] : 0.0f;
#pragma unroll
        for (unsigned delta = 16; delta; delta >>= 1)
            value = __fadd_rn(value, __shfl_down_sync(0xffffffffu, value, delta));
    }
    __syncthreads();
    return value;
}

template <bool ifn_square>
static __device__ __forceinline__ float ifn_tree_row(const float *x, unsigned width, float center) {
    float sum = 0;
    for (unsigned i = threadIdx.x * 4; i < width; i += blockDim.x * 4) {
        if (width - i >= 4 && !(reinterpret_cast<uintptr_t>(x) % alignof(float4))) {
            float4 a = *reinterpret_cast<const float4 *>(x + i);
            float terms[] = {a.x, a.y, a.z, a.w};
#pragma unroll
            for (float v : terms) {
                float d = __fsub_rn(v, center);
                sum = __fadd_rn(sum, ifn_square ? __fmul_rn(d, d) : v);
            }
        } else {
            for (unsigned j = i; j < min(i + 4, width); ++j) {
                float d = __fsub_rn(x[j], center);
                sum = __fadd_rn(sum, ifn_square ? __fmul_rn(d, d) : x[j]);
            }
        }
    }
    return ifn_tree_block_sum(sum);
}
#endif

static __global__ void ifn_rms_row(const float *x, const uint16_t *gain, unsigned width,
                                   float epsilon, float *out) {
    __shared__ float inv;
#ifdef IFN_TREE_RMS_CONTROL
    float sum = ifn_tree_row<true>(x, width, 0);
    if (!threadIdx.x)
        inv = isfinite(sum) ? 1.0f / sqrtf(sum / (float)width + epsilon)
                            : __uint_as_float(0x7fc00000u);
#elif defined(IFN_RMS_WARP_CONTROL)
#ifdef IFN_NORM_QUAD_CONTROL
    __shared__ float4 stage[3072 / 4];
    if (width <= 3072 && width % 64 == 0) {
#ifdef IFN_RMS_CHUNK_CONTROL
        bool chunks = width == 3072;
#ifdef IFN_RMS_LATENT_CONTROL
        chunks |= width == 768;
#endif
        float sum = chunks ? ifn_rms_chunks(x, width) : ifn_row_fold<true>(x, width, 0, stage);
#else
        float sum = ifn_row_fold<true>(x, width, 0, stage);
#endif
        if (!threadIdx.x)
            inv = isfinite(sum) ? 1.0f / sqrtf(sum / (float)width + epsilon)
                                : __uint_as_float(0x7fc00000u);
    } else
#elif defined(IFN_RMS_STAGE_CONTROL)
    // Stage complete rows cooperatively. Only the load and square are
    // parallel. Keep the dependent FP32 adds in ascending column order.
    __shared__ float squares[3072];
    if (width <= 3072 && width % 64 == 0) {
        for (unsigned i = threadIdx.x; i < width; i += blockDim.x)
            squares[i] = __fmul_rn(x[i], x[i]);
        __syncthreads();
        if (!threadIdx.x) {
            float sum = 0;
            for (unsigned base = 0; base < width; base += 64) {
#pragma unroll
                for (unsigned j = 0; j < 64; ++j)
                    sum = __fadd_rn(sum, squares[base + j]);
            }
            inv = isfinite(sum) ? 1.0f / sqrtf(sum / (float)width + epsilon)
                                : __uint_as_float(0x7fc00000u);
        }
    } else
#endif
    /* Coalesce reads in warp zero. Fold each complete group in the same
     * order as the scalar loop before consuming the tail. The barrier below
     * keeps in-place writes behind every input read. */
    if (threadIdx.x < 32) {
        float sum = 0;
        const unsigned end = width - width % 32;
#pragma unroll 4
        for (unsigned base = 0; base < end; base += 32) {
            float v = x[base + threadIdx.x];
            sum = ifn_ordered_add_warp(sum, __fmul_rn(v, v));
        }
        if (!threadIdx.x) {
            for (unsigned i = end; i < width; ++i)
                sum = __fadd_rn(sum, __fmul_rn(x[i], x[i]));
            inv = isfinite(sum) ? 1.0f / sqrtf(sum / (float)width + epsilon)
                                : __uint_as_float(0x7fc00000u);
        }
    }
#else
    if (!threadIdx.x) {
        float sum = 0;
#ifdef IFN_RMS_PAIRWISE_CONTROL
        // Adjacent-pair FP32 tree. Occupied bins are the set bits of
        // the prefix length. The checked adapter bounds width by INT_MAX.
        float bins[32];
        for (unsigned i = 0; i < width; ++i) {
            float term = __fmul_rn(x[i], x[i]);
            unsigned depth = 0;
            for (unsigned n = i; n & 1u; n >>= 1)
                term = __fadd_rn(bins[depth++], term);
            bins[depth] = term;
        }
        // Fold the unpaired right suffix from smallest to largest.
        for (unsigned n = width, depth = 0; n; n >>= 1, ++depth)
            if (n & 1u)
                sum = __fadd_rn(bins[depth], sum);
#else
        for (unsigned i = 0; i < width; i++)
            sum = __fadd_rn(sum, __fmul_rn(x[i], x[i]));
#endif
        inv = isfinite(sum) ? 1.0f / sqrtf(sum / (float)width + epsilon)
                            : __uint_as_float(0x7fc00000u);
    }
#endif
    __syncthreads();
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x)
        out[i] = ifn_row_round(x[i] * inv * ifn_row_weight(gain[i]));
}

#ifdef IFN_PREPARED_READ_CONTROL
static __global__ void ifn_write_rows(const float *rows, const float *update,
                                      const float *factors, float *out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    float y = update[i] + 0.0f;
#pragma unroll
    for (unsigned j = 0; j < 3; ++j) {
        unsigned k = j * 3072 + i;
        out[k] = ifn_row_round(__fmaf_rn(factors[2*j], y, rows[k] * factors[2*j+1]));
    }
}

// Called once on a freshly uploaded, unpublished three-stream read vector.
static __global__ void ifn_prepare_read(uint16_t *read) {
    unsigned i = threadIdx.x;
    if (i < 3) {
        float value = ifn_row_round(ifn_row_sigmoid(ifn_row_weight(read[i])));
        read[i] = (uint16_t)(__float_as_uint(value) >> 16);
    }
}
#endif

#ifdef IFN_MIX_RMS_CONTROL
// Stage the BF16-rounded mixture locally. Each thread consumes its own
// entries before the first block barrier in the ordered sum.
static __device__ __forceinline__ void ifn_mix_rms_body(const float *rows, const uint16_t *logits,
                                    const uint16_t *gain, float epsilon, float *out) {
    constexpr unsigned width = 3072;
    __shared__ float inv;
#ifdef IFN_MIX_REGISTER_CONTROL
    float mixed[12];
#else
    __shared__ float mixed[width];
#endif
    float factor[3];
#pragma unroll
    for (unsigned j = 0; j < 3; ++j)
#ifdef IFN_PREPARED_READ_CONTROL
        factor[j] = ifn_row_weight(logits[j]);
#else
        factor[j] = ifn_row_round(ifn_row_sigmoid(ifn_row_weight(logits[j])));
#endif
#ifdef IFN_MIX_REGISTER_CONTROL
    // With 8-column groups the extra warps participate only in the fold.
    static_assert(ifn_mix_threads >= 256);
#pragma unroll
    for (unsigned k = 0; k < 12; k += 4) {
        if (threadIdx.x >= 256)
            break;
        unsigned i = 4 * threadIdx.x + k * 256;
        float4 v = {};
#pragma unroll
        for (unsigned j = 0; j < 3; ++j) {
            const float *p = rows + j * width + i;
            float4 x = reinterpret_cast<uintptr_t>(rows) % alignof(float4)
                ? make_float4(p[0], p[1], p[2], p[3])
                : *reinterpret_cast<const float4 *>(p);
            v.x = __fmaf_rn(factor[j], x.x, v.x);
            v.y = __fmaf_rn(factor[j], x.y, v.y);
            v.z = __fmaf_rn(factor[j], x.z, v.z);
            v.w = __fmaf_rn(factor[j], x.w, v.w);
        }
        mixed[k] = ifn_row_round(v.x);
        mixed[k + 1] = ifn_row_round(v.y);
        mixed[k + 2] = ifn_row_round(v.z);
        mixed[k + 3] = ifn_row_round(v.w);
    }
#ifdef IFN_TREE_RMS_CONTROL
    static_assert(ifn_mix_threads == 256);
    float local = 0;
#pragma unroll
    for (float x : mixed)
        local = __fadd_rn(local, __fmul_rn(x, x));
    float sum = ifn_tree_block_sum(local);
#else
    float sum = ifn_rms_chunks<ifn_mix_group, true>(mixed, width);
#endif
#else
#pragma unroll 4
    for (unsigned i = threadIdx.x; i < width; i += ifn_mix_threads) {
        float value = 0;
#pragma unroll
        for (unsigned j = 0; j < 3; ++j)
            value = __fmaf_rn(factor[j], rows[j * width + i], value);
        mixed[i] = ifn_row_round(value);
    }
    float sum = ifn_rms_chunks<ifn_mix_group>(mixed, width);
#endif
    if (!threadIdx.x)
        inv = isfinite(sum) ? 1.0f / sqrtf(sum / (float)width + epsilon)
                            : __uint_as_float(0x7fc00000u);
    __syncthreads();
#ifdef IFN_MIX_REGISTER_CONTROL
#pragma unroll
    for (unsigned k = 0; k < 12; ++k) {
        if (threadIdx.x >= 256)
            break;
        unsigned i = (threadIdx.x + (k / 4) * 256) * 4 + k % 4;
        out[i] = ifn_row_round(mixed[k] * inv * ifn_row_weight(gain[i]));
    }
#else
    for (unsigned i = threadIdx.x; i < width; i += ifn_mix_threads)
        out[i] = ifn_row_round(mixed[i] * inv * ifn_row_weight(gain[i]));
#endif
}

static __global__ void ifn_mix_rms(const float *rows, const uint16_t *logits,
                                    const uint16_t *gain, float epsilon, float *out) {
    ifn_mix_rms_body(rows, logits, gain, epsilon, out);
}

// Both blocks read the same immutable rows. Each has its own shared state.
static __global__ void ifn_mix_rms_pair(const float *rows, const uint16_t *logits,
                                         const uint16_t *gain, float *out,
                                         const uint16_t *other_logits, const uint16_t *other_gain,
                                         float *other_out, float epsilon) {
    ifn_mix_rms_body(rows, blockIdx.x ? other_logits : logits, blockIdx.x ? other_gain : gain,
                     epsilon, blockIdx.x ? other_out : out);
}
#endif

static __global__ void ifn_normalize_row(const float *x, const uint16_t *gain, const uint16_t *bias,
                                         unsigned width, float epsilon, float *out) {
#ifdef IFN_RESIDUAL_WIDE_CONTROL
    using ifn_norm_acc = double;
#else
    using ifn_norm_acc = float;
#endif
    __shared__ ifn_norm_acc mean, inv;
#ifdef IFN_TREE_RMS_CONTROL
    float sum = ifn_tree_row<false>(x, width, 0);
    if (!threadIdx.x)
        mean = sum / (float)width;
    __syncthreads();
    float variance = ifn_tree_row<true>(x, width, mean);
    if (!threadIdx.x)
        inv = isfinite(variance) ? 1.0f / sqrtf(variance / (float)width + epsilon)
                                 : __uint_as_float(0x7fc00000u);
#else
#ifdef IFN_NORM_QUAD_CONTROL
    __shared__ float4 stage[3072 / 4];
    if (width <= 3072 && width % 64 == 0) {
        float sum = ifn_row_fold<false>(x, width, 0, stage);
        if (!threadIdx.x)
            mean = sum / (float)width;
        __syncthreads();
        float variance =
#ifdef IFN_RMS_VARIANCE_CONTROL
            width == 3072 ? ifn_rms_chunks<32, false, true>(x, width, mean) :
#endif
            ifn_row_fold<true>(x, width, mean, stage);
        if (!threadIdx.x)
            inv = isfinite(variance) ? 1 / sqrt(variance / (float)width + epsilon)
                                     : __uint_as_float(0x7fc00000u);
    } else
#endif
    if (!threadIdx.x) {
        ifn_norm_acc sum = 0, variance = 0;
        for (unsigned i = 0; i < width; ++i)
            sum += x[i];
        mean = sum / (ifn_norm_acc)width;
        for (unsigned i = 0; i < width; ++i) {
            ifn_norm_acc delta = x[i] - mean;
            if constexpr (sizeof(ifn_norm_acc) == sizeof(float))
                variance = __fadd_rn(variance, __fmul_rn(delta, delta));
            else
                variance += delta * delta;
        }
        inv = isfinite(variance) ? 1 / sqrt(variance / (ifn_norm_acc)width + epsilon)
                                 : __uint_as_float(0x7fc00000u);
    }
#endif
    __syncthreads();
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x)
        out[i] =
            ifn_row_round((x[i] - mean) * inv * ifn_row_weight(gain[i]) + ifn_row_weight(bias[i]));
}

#ifdef IFN_RESIDUAL_WIDE_CONTROL
static __device__ double ifn_row_wide_sigmoid(double x) {
    double e = exp(-fabs(x));
    return (x < 0 ? e : 1.0) / (1 + e);
}
#endif

static __global__ void ifn_write_rows(const float *rows, const float *update, const float *extra,
                                      const uint16_t *write, const uint16_t *retention,
                                      unsigned width, unsigned streams, float *out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width)
        return;
    float y = update[i] + (extra ? extra[i] : 0);
    for (unsigned j = 0; j < streams; j++) {
#ifdef IFN_RESIDUAL_WIDE_CONTROL
        float keep = (float)(1 - 0.1 * ifn_row_wide_sigmoid(-ifn_row_weight(retention[j])));
        float gain = (float)(2 * ifn_row_wide_sigmoid(ifn_row_weight(write[j])));
#elif defined(IFN_RESIDUAL_PACKED_CONTROL)
        float keep = __fmaf_rn(-0.1f, ifn_row_fast_sigmoid(-ifn_row_weight(retention[j])), 1.0f);
        float gain = 2 * ifn_row_fast_sigmoid(ifn_row_weight(write[j]));
#else
        float keep = __fmaf_rn(-0.1f, ifn_row_sigmoid(-ifn_row_weight(retention[j])), 1.0f);
        float gain = 2 * ifn_row_sigmoid(ifn_row_weight(write[j]));
#endif
        size_t k = (size_t)j * width + i;
        out[k] = ifn_row_round(__fmaf_rn(gain, y, rows[k] * keep));
    }
}

static __global__ void ifn_mark_nonfinite(const float *values, unsigned count, unsigned *invalid) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && !isfinite(values[i]))
        atomicOr(invalid, 1u);
}
} // namespace ifn_cuda
#endif
