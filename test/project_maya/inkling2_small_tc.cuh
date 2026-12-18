// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Peasant Smith and the Project Maya contributors
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Project Maya 58ad9406b09306780e809c23f8ec70463f398b73, src/ik2/
// ik2_main.cu (gemm16 and run_prefill_moe), ik2_kernels.cu
// (decode_f16_nvfp4_kernel, swiglu_cap_f32_kernel). See adjacent LICENSE.
// Adapted to interleaved Small safetensors, separate outer scales and
// rank-ordered FP32 reduction. Only multi-row prefill enters here.

__global__ void ifn_tc_gather(const float *x, const int *idx, __half2 *y) {
    const int row = blockIdx.x;
    const auto *src = reinterpret_cast<const float2 *>(x + (idx[row] / ifn_small_router_top) * ifn_small_width);
    constexpr int stride = ifn_small_width / 2;
    for (int i = threadIdx.x; i < stride; i += blockDim.x) {
        const int base = row * ifn_small_tc_limbs * stride + i;
        const float2 a = src[i];
        const __half2 hi = __float22half2_rn(a);
        y[base] = hi;
        if constexpr (ifn_small_tc_limbs == 2) {
            const float2 b = __half22float2(hi);
            y[base + stride] = __floats2half2_rn(a.x - b.x, a.y - b.y);
        }
    }
}

// A block scale times an E2M1 value fits in FP16. Apply the global
// FP32 scale after GEMM to avoid rounding each dequantized weight.
// The vector path assigns one contiguous 16-byte store per thread.
// Both halves of a 16-weight block share the same scale.
template<bool Down, bool Vector>
__global__ void ifn_tc_unpack(const ifn_small_resident_weights *table, int id, __half2 *out) {
    const int sb = blockIdx.x * blockDim.x + threadIdx.x;
    const auto &expert = table[id];
    const auto *w = Down ? expert.down : expert.up;
    const auto *scales = Down ? expert.down_scales : expert.up_scales;
    if constexpr (Vector) {
        const auto scale = __float2half2_rn(ifn_cuda::ifn_cuda_cvt_e4m3_to_float(scales[sb / 2]));
        const auto bits = reinterpret_cast<const uint32_t *>(w)[sb];
        __half2 h[4];
        ifn_cuda::ifn_cuda_cvt_e2m1x8_to_half2x4(bits, h[0], h[1], h[2], h[3]);
#pragma unroll
        for (auto &pair : h)
            pair = __hmul2(pair, scale);
        uint4 packed;
        memcpy(&packed, h, sizeof(packed));
        reinterpret_cast<uint4 *>(out)[sb] = packed;
    } else {
        const auto d = __float2half2_rn(ifn_cuda::ifn_cuda_cvt_e4m3_to_float(scales[sb]));
        const uint2 q = reinterpret_cast<const uint2 *>(w)[sb];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned bits = (i < 4 ? q.x : q.y) >> (8 * (i % 4));
            out[sb * 8 + i] = __hmul2(ifn_cuda::ifn_cuda_cvt_e2m1x2_to_half2(bits & 255), d);
        }
    }
}

template<bool Down>
__device__ float ifn_tc_outer(const ifn_small_resident_weights &expert) {
#ifdef IFN_SMALL_MX_TC
    if (!expert.nvfp4)
        return ifn_mx_inverse;
#endif
    return Down ? expert.down_outer : expert.up_outer;
}

template<bool Down>
static cudaError_t ifn_tc_expand(ifn_small_cuda_work *work, const ifn_small_resident_weights *table,
                                 int id, __half2 *out) {
    constexpr int n = ifn_small_width * (Down ? ifn_small_intermediate : ifn_small_width);
#ifdef IFN_SMALL_MX_TC
    if (work->pending_layer >= ifn_small_nvfp4_layers)
        ifn_mx_expand<Down><<<n / (8 * 256), 256, 0, work->stream>>>(table, id, out);
    else
#endif
#ifdef IFN_SMALL_VECTOR_UNPACK
        ifn_tc_unpack<Down, true><<<n / (8 * 256), 256, 0, work->stream>>>(table, id, out);
#else
        ifn_tc_unpack<Down, false><<<n / (16 * 256), 256, 0, work->stream>>>(table, id, out);
#endif
    return cudaGetLastError();
}

__global__ void ifn_tc_swiglu(const float2 *gu, __half *h, const ifn_small_resident_weights *table, int id) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int F = ifn_small_intermediate;
    const int base = (i / F) * ifn_small_tc_limbs * F + i % F;
    float2 pair = gu[base];
    if constexpr (ifn_small_tc_limbs == 2) {
        pair.x += gu[base + F].x;
        pair.y += gu[base + F].y;
    }
    const float scale = ifn_tc_outer<false>(table[id]);
    const float g = pair.x * scale, u = pair.y * scale;
    const float e = expf(-fabsf(g));
    const float sigmoid = g >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
    const float value = (4.0f * tanhf(g / 4.0f)) * sigmoid * (25.0f * tanhf(u / 25.0f));
    const __half hi = __float2half_rn(value);
    h[base] = hi;
    if constexpr (ifn_small_tc_limbs == 2)
        h[base + F] = __float2half_rn(value - __half2float(hi));
}

__global__ void ifn_tc_scatter(const float *y, const int *idx, float *out,
                               const ifn_small_resident_weights *table, int id) {
    const int row = blockIdx.x;
    const float scale = ifn_tc_outer<true>(table[id]);
    for (int i = threadIdx.x; i < ifn_small_width; i += blockDim.x) {
        const int base = row * ifn_small_tc_limbs * ifn_small_width + i;
        float value = y[base];
        if constexpr (ifn_small_tc_limbs == 2)
            value += y[base + ifn_small_width];
        out[idx[row] * ifn_small_width + i] = value * scale;
    }
}

static cudaError_t ifn_tc_gemm(ifn_small_cuda_work *work, int rows, int k) {
    auto *p = work->prompt;
#ifdef IFN_SMALL_FIXED_GEMM
#ifdef IFN_SMALL_WIDE_LT
    auto *plans = rows > 512 ? work->wide : work->fixed;
#else
    auto *plans = work->fixed;
#endif
    auto &plan = plans[k == ifn_small_intermediate];
    return plan.run(work->lt, rows * ifn_small_tc_limbs, p->tc_weights, p->tc_rows, p->up, work->stream)
               ? cudaSuccess : cudaErrorUnknown;
#else
    const float one = 1.f, zero = 0.f;
    const auto status = cublasGemmEx(work->blas, CUBLAS_OP_T, CUBLAS_OP_N,
        ifn_small_width, rows * ifn_small_tc_limbs, k, &one, p->tc_weights, CUDA_R_16F, k,
        p->tc_rows, CUDA_R_16F, k, &zero, p->up, CUDA_R_32F, ifn_small_width,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return status == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown;
#endif
}

static cudaError_t ifn_maya_tc_range(ifn_small_cuda_work *work, const ifn_small_resident_weights *table,
                                     int first, int picks) {
    constexpr int C = ifn_small_width, F = ifn_small_intermediate;
    static_assert(C * F % (16 * 256) == 0 && F % 256 == 0);
    auto *p = work->prompt;
    const auto stream = work->stream;
    const int end = first + picks;
    // The slot descriptors and permutation stay live on this stream
    // through scatter. Reuse a single matrix and operand buffer per GPU.
    while (first < end) {
        const int id = work->ids[work->order[first]];
        int stop = first + 1;
        while (stop < end && work->ids[work->order[stop]] == id)
            ++stop;
        const int n = stop - first;
        if (n > work->pending_rows)
            return cudaErrorInvalidValue;
        const int *idx = p->order + first;
        auto *w = reinterpret_cast<__half2 *>(p->tc_weights);
        ifn_tc_gather<<<n, 256, 0, stream>>>(p->input, idx, reinterpret_cast<__half2 *>(p->tc_rows));
        IFN_SMALL_CUDA_TRY(cudaGetLastError());
        IFN_SMALL_CUDA_TRY(ifn_tc_expand<false>(work, table, id, w));
        IFN_SMALL_CUDA_TRY(ifn_tc_gemm(work, n, C));
        ifn_tc_swiglu<<<n * F / 256, 256, 0, stream>>>(reinterpret_cast<float2 *>(p->up), p->tc_rows, table, id);
        IFN_SMALL_CUDA_TRY(cudaGetLastError());
        IFN_SMALL_CUDA_TRY(ifn_tc_expand<true>(work, table, id, w));
        IFN_SMALL_CUDA_TRY(ifn_tc_gemm(work, n, F));
        ifn_tc_scatter<<<n, 256, 0, stream>>>(p->up, idx, p->output, table, id);
        IFN_SMALL_CUDA_TRY(cudaGetLastError());
        first = stop;
    }
    work->tc_picks += picks;
    return cudaSuccess;
}
