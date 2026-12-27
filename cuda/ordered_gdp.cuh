/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Original ordered GDP qualification kernels. No retained device code modified. */
#ifndef IFN_ORDERED_GDP_CUH
#define IFN_ORDERED_GDP_CUH
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace ifn_cuda {
/* Four causal taps. Each head reads one query and three key/value pairs.
 * Specialize on 128 key features and 64 value features. */
struct ifn_gdp_coefficients {
    float taps[16896][4], a_log[24], bias[24], gain[1536];
};

struct ifn_gdp_input {
    float projected[16896], gate[1536], decay[24], beta[72];
};

struct ifn_gdp_state {
    float history[3][16896], state[24][64][128];
};

struct ifn_gdp_result {
    float conv[16896], output[1536];
};

static __device__ float ifn_gdp_round(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

static __device__ float ifn_gdp_sigmoid(float x) {
    float e = expf(-fabsf(x));
    return (x < 0 ? e : 1.0f) / (1 + e);
}

static __global__ void ifn_gdp_convolve(const ifn_gdp_coefficients *w, const ifn_gdp_input *x,
                                        const ifn_gdp_state *current, ifn_gdp_state *next,
                                        ifn_gdp_result *result) {
    unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= 16896)
        return;
    float sum = 0;
    for (unsigned j = 0; j < 3; j++)
        sum += w->taps[i][j] * current->history[j][i];
    sum += w->taps[i][3] * x->projected[i];
    next->history[0][i] = current->history[1][i];
    next->history[1][i] = current->history[2][i];
    next->history[2][i] = x->projected[i];
    result->conv[i] = ifn_gdp_round(sum * ifn_gdp_sigmoid(sum));
}

static __device__ float ifn_gdp_dot(const float *a, const float *b) {
    float sum = 0;
    for (unsigned i = 0; i < 128; i++)
        sum += a[i] * b[i];
    return sum;
}

static __device__ void ifn_gdp_unit(const float *src, float *dst) {
    float inv = 1 / sqrtf(ifn_gdp_dot(src, src) + 1e-6f);
    for (unsigned i = 0; i < 128; i++)
        dst[i] = src[i] * inv;
}

static __global__ void ifn_gdp_update(const ifn_gdp_coefficients *w, const ifn_gdp_input *x,
                                      const ifn_gdp_state *current, ifn_gdp_state *next,
                                      ifn_gdp_result *result) {
    unsigned h = blockIdx.x, r = threadIdx.x;
    __shared__ float q[128], k[3][128], beta[3], decay, u[64], inv;
    if (r == 0) {
        float d = x->decay[h] + w->bias[h];
        decay = expf(-expf(w->a_log[h]) * (fmaxf(d, 0) + log1pf(expf(-fabsf(d)))));
        ifn_gdp_unit(result->conv + 128 * h, q);
    }
    if (r < 3) {
        unsigned group = 3 * h + r;
        ifn_gdp_unit(result->conv + 3072 + 128 * group, k[r]);
        beta[r] = ifn_gdp_sigmoid(x->beta[group]);
    }
    __syncthreads();
    float *row = next->state[h][r];
    for (unsigned i = 0; i < 128; i++)
        row[i] = decay * current->state[h][r][i];
    for (unsigned j = 0; j < 3; j++) {
        float target = result->conv[12288 + (3 * h + j) * 64 + r];
        float diff = beta[j] * (target - ifn_gdp_dot(row, k[j]));
        for (unsigned i = 0; i < 128; i++)
            row[i] += k[j][i] * diff;
    }
    unsigned index = 64 * h + r;
    float gate = x->gate[index];
    u[r] = ifn_gdp_round(ifn_gdp_dot(row, q) / sqrtf(128.0f)) * (gate * ifn_gdp_sigmoid(gate));
    __syncthreads();
    if (r == 0) {
        float sum = 0;
        for (unsigned i = 0; i < 64; i++)
            sum += u[i] * u[i];
        inv = 1 / sqrtf(sum / 64 + 1e-5f);
    }
    __syncthreads();
    result->output[index] = ifn_gdp_round(u[r] * inv * w->gain[index]);
}
} // namespace ifn_cuda
#endif
