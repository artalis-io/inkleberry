// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Peasant Smith and the Project Maya contributors
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Adapted for Inkleberry by Artalis. See LICENSE beside this file.
// Project Maya 58ad9406b09306780e809c23f8ec70463f398b73, src/ik2/
// ik2_main.cu (run_prefill_moe, gather_f16_16_kernel, scatter_add_rows_kernel)
// ik2_kernels.cu (decode_f16_nvfp4_kernel, swiglu_cap_f32_kernel).
// Changes: split safetensors scales, interleaved gate/up, FP32 scratch,
// ordered scatter and the reference warp reduction in place of FP16 GEMM.

#if defined(IFN_SMALL_MMA_UP) || defined(IFN_SMALL_SHARED_EXPERT)
#error "Use the exact four-row control for this comparison"
#endif
static_assert(IFN_SMALL_MAYA_ROWS >= 8 && IFN_SMALL_MAYA_ROWS % 8 == 0);

__global__ void ifn_maya_gather(const float *x, const int *idx, float *y) {
    const int row = blockIdx.x;
    const auto *src = reinterpret_cast<const float4 *>(x + (idx[row] / ifn_small_router_top) * ifn_small_width);
    auto *dst = reinterpret_cast<float4 *>(y + row * ifn_small_width);
    for (int i = threadIdx.x; i < ifn_small_width / 4; i += blockDim.x)
        dst[i] = src[i];
}

__global__ void ifn_maya_scatter(const float *y, const int *idx, float *out) {
    const int row = blockIdx.x;
    const auto *src = reinterpret_cast<const float4 *>(y + row * ifn_small_width);
    auto *dst = reinterpret_cast<float4 *>(out + idx[row] * ifn_small_width);
    for (int i = threadIdx.x; i < ifn_small_width / 4; i += blockDim.x)
        dst[i] = src[i];
}

// One group of 16 adjacent E2M1 values per scale. The Small checkpoint
// pairs adjacent nibbles and keeps the global scale outside the matrix.
__global__ void ifn_maya_unpack(const ifn_small_resident_weights *table, int id,
                                bool down, float *output) {
    const int sb = blockIdx.x * blockDim.x + threadIdx.x;
    const auto &expert = table[id];
    const auto *w = down ? expert.down : expert.up;
    const auto *s = down ? expert.down_scales : expert.up_scales;
    const float d = ifn_cuda::ifn_cuda_cvt_e4m3_to_float(s[sb]);
    const float outer = down ? expert.down_outer : expert.up_outer;
    const uint2 q = reinterpret_cast<const uint2 *>(w)[sb];
    auto *dst = reinterpret_cast<float4 *>(output + sb * 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned bits = (i < 2 ? q.x : q.y) >> (16 * (i & 1));
        const float2 a = __half22float2(ifn_cuda::ifn_cuda_cvt_e2m1x2_to_half2(bits & 255));
        const float2 b = __half22float2(ifn_cuda::ifn_cuda_cvt_e2m1x2_to_half2((bits >> 8) & 255));
        dst[i] = make_float4((a.x * d) * outer, (a.y * d) * outer,
                             (b.x * d) * outer, (b.y * d) * outer);
    }
}

// One warp owns eight input rows and four output channels. The two
// values per lane and warp tree match ifn_small_exact_expert_linear.
template<int K>
__global__ void ifn_maya_exact_mm(const float2 *__restrict__ w, const float2 *__restrict__ x,
                                  float *__restrict__ y) {
    const int col = 4 * (blockIdx.x * blockDim.y + threadIdx.y);
    const int row = 8 * blockIdx.y;
    float sum[4][8]{};
    for (int k = threadIdx.x; k < K / 2; k += 32) {
        float2 in[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            in[i] = x[(row + i) * (K / 2) + k];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 weight = w[(col + j) * (K / 2) + k];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sum[j][i] = fmaf(weight.x, in[i].x, sum[j][i]);
                sum[j][i] = fmaf(weight.y, in[i].y, sum[j][i]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float result = ifn_cuda::ifn_cuda_warp_sum(sum[j][i]);
            if (!threadIdx.x)
                y[(row + i) * ifn_small_width + col + j] = result;
        }
    }
}

__global__ void ifn_maya_swiglu(const float2 *gu, float *h) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float2 pair = gu[i];
    const float g = pair.x, u = pair.y;
    const float e = expf(-fabsf(g));
    const float sigmoid = g >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
    h[i] = (4.0f * tanhf(g / 4.0f)) * sigmoid * (25.0f * tanhf(u / 25.0f));
}

#ifdef IFN_SMALL_MAYA_SHADOW
#include "inkling2_small_shadow.cuh"
#endif

static cudaError_t ifn_maya_run_expert(ifn_small_cuda_work *work, const ifn_small_resident_weights *table,
                                       int id, const int *order, int rows, cudaStream_t stream) {
    constexpr int C = ifn_small_width, F = ifn_small_intermediate;
    static_assert(C * F % (16 * 256) == 0 && F % 256 == 0);
    const dim3 grid(C / 8, rows / 8), block(32, 2);
    // Gather and down output share scratch. The old up/activation arrays
    // are free between projections of distinct experts on this stream.
    auto *p = work->prompt;
    auto *x = p->maya_rows;
    auto *w = p->maya_weights;
    ifn_maya_gather<<<rows, 256, 0, stream>>>(p->input, order, x);
    IFN_SMALL_CUDA_TRY(cudaGetLastError());
    ifn_maya_unpack<<<C * C / (16 * 256), 256, 0, stream>>>(table, id, false, w);
    IFN_SMALL_CUDA_TRY(cudaGetLastError());
    ifn_maya_exact_mm<C><<<grid, block, 0, stream>>>(
        reinterpret_cast<float2 *>(w), reinterpret_cast<float2 *>(x), p->up);
    IFN_SMALL_CUDA_TRY(cudaGetLastError());
#ifdef IFN_SMALL_MAYA_SHADOW
    IFN_SMALL_CUDA_TRY(ifn_maya_shadow<C>(w, x, p->up, work->pending_layer, id, rows, stream));
#endif
    ifn_maya_swiglu<<<rows * F / 256, 256, 0, stream>>>(reinterpret_cast<float2 *>(p->up), p->activation);
    IFN_SMALL_CUDA_TRY(cudaGetLastError());
    ifn_maya_unpack<<<C * F / (16 * 256), 256, 0, stream>>>(table, id, true, w);
    IFN_SMALL_CUDA_TRY(cudaGetLastError());
    ifn_maya_exact_mm<F><<<grid, block, 0, stream>>>(
        reinterpret_cast<float2 *>(w), reinterpret_cast<float2 *>(p->activation), x);
    IFN_SMALL_CUDA_TRY(cudaGetLastError());
#ifdef IFN_SMALL_MAYA_SHADOW
    IFN_SMALL_CUDA_TRY(ifn_maya_shadow<F>(w, p->activation, x, work->pending_layer, id, rows, stream));
#endif
    ifn_maya_scatter<<<rows, 256, 0, stream>>>(x, order, p->output);
    return cudaGetLastError();
}
