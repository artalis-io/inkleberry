/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original ordered GDP qualification kernels. No retained device code modified. */
#ifndef IFN_ORDERED_GDP_CUH
#define IFN_ORDERED_GDP_CUH
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "core/ordered/gdp_types.h"

#include "ordered_math.cuh"

#if defined(IFN_FINITE_WRITE_CONTROL) && !defined(IFN_GDP_TILE_CONTROL)
#error "Inline state validation requires tiled export"
#endif
namespace ifn_cuda {
static __device__ float ifn_gdp_round(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

static __device__ float ifn_gdp_sigmoid(float x) {
    float e = ifn_ordered_exp(-fabsf(x));
    return (x < 0 ? e : 1.0f) / (1 + e);
}

static __device__ __forceinline__ float ifn_gdp_channel(
    const ifn_gdp_coefficients *w, const ifn_gdp_input *x, const ifn_gdp_state *current,
    ifn_gdp_state *next,
#ifdef IFN_FINITE_WRITE_CONTROL
    unsigned *invalid,
#endif
    unsigned i) {
#ifdef IFN_GDP_CARRY_CONTROL
    double sum = 0;
    for (unsigned j = 0; j < 3; j++)
        sum += (double)w->taps[i][j] * current->history[j][i];
    sum += (double)w->taps[i][3] * x->projected[i];
    double e = exp(-fabs(sum));
    float value = ifn_gdp_round((float)(sum * ((sum < 0 ? e : 1.) / (1. + e))));
#else
    float sum = 0;
    for (unsigned j = 0; j < 3; j++)
        sum += w->taps[i][j] * current->history[j][i];
    sum += w->taps[i][3] * x->projected[i];
    float value = ifn_gdp_round(sum * ifn_gdp_sigmoid(sum));
#endif
    next->history[0][i] = current->history[1][i];
    next->history[1][i] = current->history[2][i];
    next->history[2][i] = x->projected[i];
#ifdef IFN_FINITE_WRITE_CONTROL
    if (!isfinite(current->history[1][i]) || !isfinite(current->history[2][i]) ||
        !isfinite(x->projected[i]))
        atomicOr(invalid, 1u);
#endif
    return value;
}

static __global__ void ifn_gdp_convolve(const ifn_gdp_coefficients *w, const ifn_gdp_input *x,
                                        const ifn_gdp_state *current, ifn_gdp_state *next,
#ifdef IFN_FINITE_WRITE_CONTROL
                                        unsigned *invalid,
#endif
                                        ifn_gdp_result *result) {
    unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= 16896)
        return;
    result->conv[i] = ifn_gdp_channel(w, x, current, next,
#ifdef IFN_FINITE_WRITE_CONTROL
                                      invalid,
#endif
                                      i);
}

/* Diagnostic images widen local arithmetic. Only the carry control
 * also preserves the unrounded state between tokens. */
#if defined(IFN_GDP_CARRY_CONTROL) && !defined(IFN_GDP_WIDE_CONTROL)
#error "GDP carry diagnostic requires wide arithmetic"
#endif
#ifdef IFN_GDP_WIDE_CONTROL
using ifn_gdp_acc = double;
#else
using ifn_gdp_acc = float;
#endif

static __device__ ifn_gdp_acc ifn_gdp_gate(float x) {
    if constexpr (sizeof(ifn_gdp_acc) == sizeof(float))
        return ifn_gdp_sigmoid(x);
    double e = exp(-fabs((double)x));
    return (x < 0 ? e : 1.0) / (1 + e);
}

static __device__ ifn_gdp_acc ifn_gdp_decay(float decay, float bias, float a) {
    if constexpr (sizeof(ifn_gdp_acc) == sizeof(float)) {
        float d = decay + bias;
        return ifn_ordered_exp(
            -ifn_ordered_exp(a) *
            (fmaxf(d, 0) + __double2float_rn(log1p((double)ifn_ordered_exp(-fabsf(d))))));
    }
    double d = (double)decay + bias;
    return exp(-exp((double)a) * (fmax(d, 0.) + log1p(exp(-fabs(d)))));
}

#if defined(IFN_GDP_TREE_CONTROL) || defined(IFN_GDP_KEY_TREE_CONTROL)
#ifdef IFN_GDP_WIDE_CONTROL
#error "GDP tree controls require FP32 contractions"
#endif
static __device__ float ifn_gdp_tree(const float *a, const float *b) {
    // Isolate summation order for 128-wide FP32 contractions. Four
    // consecutive elements per partial, even and odd pairs first.
    float partial[32];
#pragma unroll
    for (unsigned lane = 0; lane < 32; ++lane) {
        const unsigned i = lane * 4;
        float even = a[i] * b[i] + a[i + 2] * b[i + 2];
        float odd = a[i + 1] * b[i + 1] + a[i + 3] * b[i + 3];
        partial[lane] = even + odd;
    }
#pragma unroll
    for (unsigned stride = 16; stride; stride >>= 1)
        for (unsigned i = 0; i < stride; ++i)
            partial[i] += partial[i + stride];
    return partial[0];
}
#endif

template <class T> static __device__ ifn_gdp_acc ifn_gdp_dot(const T *a, const T *b) {
#ifdef IFN_GDP_TREE_CONTROL
    return ifn_gdp_tree(a, b);
#else
    ifn_gdp_acc sum = 0;
    for (unsigned i = 0; i < 128; i++)
        sum += (ifn_gdp_acc)a[i] * b[i];
    return sum;
#endif
}

template <bool Key> static __device__ void ifn_gdp_unit(const float *src, ifn_gdp_acc *dst) {
#ifdef IFN_GDP_KEY_TREE_CONTROL
    float norm2 = Key ? ifn_gdp_tree(src, src) : ifn_gdp_dot(src, src);
#else
    ifn_gdp_acc norm2 = ifn_gdp_dot(src, src);
#endif
    ifn_gdp_acc inv = 1 / sqrt(norm2 + ifn_gdp_acc(1e-6));
    for (unsigned i = 0; i < 128; i++)
        dst[i] = src[i] * inv;
}

static __global__ void ifn_gdp_update(const ifn_gdp_coefficients *w, const ifn_gdp_input *x,
                                      const ifn_gdp_state *current, ifn_gdp_state *next,
#ifdef IFN_FINITE_WRITE_CONTROL
                                      unsigned *invalid,
#endif
#ifdef IFN_GDP_FUSE_CONTROL
                                      float *capture,
#endif
                                      ifn_gdp_result *result) {
    unsigned h = blockIdx.x, r = threadIdx.x;
#ifdef IFN_GDP_FUSE_CONTROL
#if !defined(IFN_GDP_PROLOGUE_CONTROL) || !defined(IFN_FINITE_WRITE_CONTROL)
#error "Fused GDP requires the tiled prologue and inline state checks"
#endif
    // Each head owns Q[128], K[3][128], V[3][64] in three disjoint
    // spans. Only an observer needs the full global convolution row.
    __shared__ float conv[704];
    for (unsigned j = r; j < 704; j += blockDim.x) {
        unsigned i = j < 128 ? h * 128 + j :
                     j < 512 ? 3072 + h * 384 + j - 128 :
                               12288 + h * 192 + j - 512;
        float v = ifn_gdp_channel(w, x, current, next, invalid, i);
        conv[j] = v;
        if (capture)
            capture[i] = v;
    }
    __syncthreads();
    // Only the two complete recurrence warps continue past this point.
    if (r >= 64)
        return;
#endif
    __shared__ ifn_gdp_acc q[128], k[3][128], beta[3], decay, u[64], inv;
#ifdef IFN_GDP_PROLOGUE_CONTROL
#if !defined(IFN_GDP_TILE_CONTROL) || defined(IFN_GDP_KEY_TREE_CONTROL)
#error "Shared query and key normalization requires identical tiled dot arithmetic"
#endif
    // Assign the four independent unit vectors to lanes 0..3. The FP32
    // tile profile uses the same ordered dot for both query and keys.
    if (r < 4) {
#ifdef IFN_GDP_FUSE_CONTROL
        const float *src = conv + 128 * r;
#else
        const float *src = r ? result->conv + 3072 + 128 * (3 * h + r - 1)
                             : result->conv + 128 * h;
#endif
        ifn_gdp_unit<false>(src, r ? k[r - 1] : q);
    } else if (r == 4) {
        decay = ifn_gdp_decay(x->decay[h], w->bias[h], w->a_log[h]);
    } else if (r < 8) {
        beta[r - 5] = ifn_gdp_gate(x->beta[3 * h + r - 5]);
    }
#else
    if (r == 0) {
        decay = ifn_gdp_decay(x->decay[h], w->bias[h], w->a_log[h]);
        ifn_gdp_unit<false>(result->conv + 128 * h, q);
    }
    if (r < 3) {
        unsigned group = 3 * h + r;
        ifn_gdp_unit<true>(result->conv + 3072 + 128 * group, k[r]);
        beta[r] = ifn_gdp_gate(x->beta[group]);
    }
#endif
    __syncthreads();
#ifdef IFN_GDP_TILE_CONTROL
#ifdef IFN_GDP_WIDE_CONTROL
#error "Tiled state requires FP32 recurrence"
#endif
    // Each half-row is transferred by the full block. Padding keeps
    // adjacent row owners on distinct banks during ordered contractions.
    __shared__ float tile[64][129];
    for (unsigned i = 0; i < 64; ++i) {
        tile[i][r] = decay * current->state[h][i][r];
        tile[i][64 + r] = decay * current->state[h][i][64 + r];
    }
    __syncthreads();
    float *row = tile[r];
#elif defined(IFN_GDP_CARRY_CONTROL)
    double *row = next->carry[h][r];
    for (unsigned i = 0; i < 128; i++)
        row[i] = decay * current->carry[h][r][i];
#else
#ifdef IFN_GDP_WIDE_CONTROL
    double row[128];
#else
    float *row = next->state[h][r];
#endif
    for (unsigned i = 0; i < 128; i++)
        row[i] = decay * current->state[h][r][i];
#endif
    for (unsigned j = 0; j < 3; j++) {
#ifdef IFN_GDP_FUSE_CONTROL
        float target = conv[512 + 64 * j + r];
#else
        float target = result->conv[12288 + (3 * h + j) * 64 + r];
#endif
        ifn_gdp_acc diff = beta[j] * (target - ifn_gdp_dot(row, k[j]));
        for (unsigned i = 0; i < 128; i++)
            row[i] += k[j][i] * diff;
    }
#ifdef IFN_GDP_WIDE_CONTROL
    for (unsigned i = 0; i < 128; i++)
        next->state[h][r][i] = (float)row[i];
#endif
    unsigned index = 64 * h + r;
    float gate = x->gate[index];
    u[r] =
        ifn_gdp_round(ifn_gdp_dot(row, q) / sqrt(ifn_gdp_acc(128))) * (gate * ifn_gdp_gate(gate));
    __syncthreads();
#ifdef IFN_GDP_TILE_CONTROL
#ifdef IFN_FINITE_WRITE_CONTROL
    bool bad = false;
#endif
    // All three corrections are visible to both exporting warps.
    for (unsigned i = 0; i < 64; ++i) {
        next->state[h][i][r] = tile[i][r];
        next->state[h][i][64 + r] = tile[i][64 + r];
#ifdef IFN_FINITE_WRITE_CONTROL
        bad |= !isfinite(tile[i][r]) | !isfinite(tile[i][64 + r]);
#endif
    }
#ifdef IFN_FINITE_WRITE_CONTROL
    if (bad)
        atomicOr(invalid, 1u);
#endif
#endif
    if (r == 0) {
        ifn_gdp_acc sum = 0;
        for (unsigned i = 0; i < 64; i++)
            sum += u[i] * u[i];
#ifdef IFN_GDP_RSQRT_CONTROL
        // Isolate only the gate's final inverse RMS. Query and key
        // normalization, recurrent state and reduction order stay fixed.
        inv = rsqrtf(sum / 64 + 1e-5f);
#else
        inv = 1 / sqrt(sum / 64 + ifn_gdp_acc(1e-5));
#endif
    }
    __syncthreads();
    result->output[index] = ifn_gdp_round(u[r] * inv * w->gain[index]);
}
#ifdef IFN_GDP_CARRY_CONTROL
static __global__ void ifn_gdp_scan(const ifn_gdp_state *bank, unsigned *invalid) {
    const ifn_gdp_state &m = bank[blockIdx.y];
    unsigned row = blockIdx.x, i = threadIdx.x;
    unsigned h = row / 64, r = row % 64;
    unsigned j = row * 128 + i;
    if (!isfinite(m.state[h][r][i]) || !isfinite(m.carry[h][r][i]) ||
        (j < 3 * 16896 && !isfinite(m.history[j / 16896][j % 16896])))
        atomicOr(invalid, 1u);
}
#endif
} // namespace ifn_cuda
#endif
