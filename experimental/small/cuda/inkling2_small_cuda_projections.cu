/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Qualification transport for the Small expert projection. */
#include "kernels.hpp"
#include "../../../src/model/small/quant.h"
#include "../host/inkling2_small_handoff.h"
#include "inkling2_small_cuda_post.cuh"
#include "kernels_common.cuh"

#if defined(IFN_SMALL_MAYA_SHADOW) || defined(IFN_SMALL_MAYA_TC)
#include <cublas_v2.h>
#include <cstdio>
#include <cstring>
#include <memory>
#endif
#if defined(IFN_SMALL_PASS_22016) && (!defined(IFN_SMALL_COMPACT_TC) || defined(IFN_SMALL_MAYA_RESIDUAL))
#error "The 22016-row expert window requires compact single-component scratch"
#endif
#if (defined(IFN_SMALL_PASS_8K) || defined(IFN_SMALL_PASS_16K) || defined(IFN_SMALL_PASS_22016)) && \
    (!defined(IFN_SMALL_FIXED_GEMM) || !defined(IFN_SMALL_PROMPT_EP) || defined(IFN_SMALL_MMA_DOWN))
#error "Large windows require striped fixed-GEMM prefill without MMA down"
#endif
#if defined(IFN_SMALL_WIDE_LT) && !defined(IFN_SMALL_FIXED_GEMM)
#error "Wide tiles require fixed Small expert GEMM"
#endif
#ifdef IFN_SMALL_FIXED_GEMM
#if !defined(IFN_SMALL_MAYA_TC) || (!defined(IFN_SMALL_MAYA_RESIDUAL) && !defined(IFN_SMALL_MX_TC))
#error "Fixed Small GEMM requires residual or all-layer TC prefill"
#endif
#include "inkling2_small_fixed_gemm.cuh"
#endif
#if defined(IFN_SMALL_NVFP4X4_WIDE) && !defined(IFN_SMALL_NVFP4X4)
#error "Wide native plans require the NVFP4x4 profile"
#endif
#ifdef IFN_SMALL_NVFP4X4
#if !defined(IFN_SMALL_COMPACT_TC) || \
    (!defined(IFN_SMALL_PASS_22016) && !defined(IFN_SMALL_PASS_16K) && !defined(IFN_SMALL_PASS_8K)) || \
    defined(IFN_SMALL_MAYA_RESIDUAL) || defined(IFN_SMALL_WIDE_LT)
#error "Native NVFP4x4 requires compact 8K, 16K or 22016-row fixed FP16 control"
#endif
#include <cuda_fp4.h>
#include "inkling2_small_nvfp4_gemm.cuh"
#endif
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <new>

#if defined(IFN_SMALL_MAYA_TC) && (defined(IFN_SMALL_MAYA_ROWS) || defined(IFN_SMALL_MMA_UP) || defined(IFN_SMALL_SHARED_EXPERT) || defined(IFN_SMALL_MAYA_SHADOW))
#error "Maya TC is a separate numerical profile"
#endif

#if defined(IFN_SMALL_MAYA_RESIDUAL) && !defined(IFN_SMALL_MAYA_TC)
#error "Residual operands require the Maya TC profile"
#endif

#define IFN_SMALL_CUDA_TRY(operation)                                                              \
    do {                                                                                           \
        auto ifn_error = (operation);                                                              \
        if (ifn_error != cudaSuccess)                                                              \
            return ifn_error;                                                                      \
    } while (0)

#ifdef IFN_SMALL_SCAN_STAGE
#if !defined(IFN_SMALL_SCAN_DMA) || !defined(IFN_SMALL_SCAN_FRESH)
#error "Scan staging requires fresh slot DMA"
#endif
#include <cstring>
#endif

namespace {
#ifdef IFN_SMALL_SCAN_STAGE
#include "inkling2_small_scan_stage.cuh"
#endif
#ifdef IFN_SMALL_MAYA_RESIDUAL
constexpr int ifn_small_tc_limbs = 2;
#elif defined(IFN_SMALL_MAYA_TC)
constexpr int ifn_small_tc_limbs = 1;
#endif
constexpr int ifn_small_width = 4608;
constexpr int ifn_small_intermediate = 2304;
constexpr size_t ifn_small_projection_width = 6144;
constexpr size_t ifn_small_weight_bytes =
    sizeof(__nv_bfloat16) * ifn_small_projection_width * ifn_small_width;

constexpr int ifn_small_router_experts = 384;
constexpr int ifn_small_router_layers = 48;
constexpr int ifn_small_nvfp4_layers = 40;
constexpr int ifn_small_router_top = 8;
static_assert(ifn_small_width == IFN_SMALL_MODEL_HIDDEN &&
              ifn_small_intermediate == IFN_SMALL_MODEL_INTERMEDIATE &&
              ifn_small_projection_width == IFN_SMALL_MODEL_HEADS * IFN_SMALL_MODEL_HEAD &&
              ifn_small_router_experts == IFN_SMALL_MODEL_EXPERTS &&
              ifn_small_router_layers == IFN_SMALL_MODEL_LAYERS &&
              ifn_small_router_top == IFN_SMALL_MODEL_TOP &&
              ifn_small_nvfp4_layers == IFN_SMALL_NV_LAYERS &&
              IFN_NVFP4_BLOCK_VALUES == 16 && IFN_NVFP4_VALUES_PER_BYTE == 2 &&
              IFN_MXFP8_BLOCK_VALUES == 32, "Small projection layout mismatch");

// Exact decode in the compact TC build has at most two rows. Its
// projection grid need not inherit the long prompt's grid Y limit.
#ifdef IFN_SMALL_DECODE_COLUMNS
#if !defined(IFN_SMALL_COMPACT_TC) || !defined(IFN_SMALL_NVFP4X4)
#error "Decode columns require the compact native NVFP4x4 plan"
#endif
constexpr bool ifn_decode_columns = true;
#else
constexpr bool ifn_decode_columns = false;
#endif

// Large prompt passes can exceed grid Y's limit, so put picks on X.
constexpr bool ifn_wide_picks = IFN_SMALL_PROMPT_ROWS * ifn_small_router_top > 65536;
constexpr dim3 ifn_small_pick_grid(unsigned columns, unsigned picks) {
    if constexpr (ifn_wide_picks)
        return dim3(picks, columns);
    return picks == 65536 ? dim3(columns, 32768, 2) : dim3(columns, picks);
}

__device__ __forceinline__ int ifn_small_pick_column() {
    return ifn_wide_picks ? blockIdx.y : blockIdx.x;
}

__device__ __forceinline__ int ifn_small_pick_row() {
    if constexpr (ifn_wide_picks)
        return blockIdx.x;
    if constexpr (IFN_SMALL_PROMPT_ROWS * ifn_small_router_top == 65536)
        return blockIdx.y + blockIdx.z * gridDim.y;
    return blockIdx.y;
}

struct ifn_small_resident_weights {
    const uint8_t *up, *up_scales, *down, *down_scales;
    float up_outer, down_outer;
    int nvfp4;
};

struct ifn_small_route {
    int ids[ifn_small_router_top];
    float coefficients[ifn_small_router_top];
    unsigned missing;
};

// One executor owns these buffers from routing through ordered reduction.
struct ifn_small_prompt_work {
    static constexpr int picks = IFN_SMALL_PROMPT_ROWS * ifn_small_router_top;
    float input[IFN_SMALL_PROMPT_ROWS * ifn_small_width];
#ifdef IFN_SMALL_PACKED_DISPATCH
    ifn_small_route routes[IFN_SMALL_PROMPT_ROWS];
    float logits[IFN_SMALL_PROMPT_ROWS * ifn_small_router_experts];
#else
    float logits[IFN_SMALL_PROMPT_ROWS * ifn_small_router_experts];
    ifn_small_route routes[IFN_SMALL_PROMPT_ROWS];
#endif
    int order[picks];
#ifdef IFN_SMALL_MMA_DOWN
    int2 ranges[picks];
#endif
#ifdef IFN_SMALL_COMPACT_TC
#if !defined(IFN_SMALL_EP_SUM) || !defined(IFN_SMALL_FIXED_GEMM) || !defined(IFN_SMALL_MX_TC)
#error "Compact scratch requires all-layer fixed GEMM and per-device reduction"
#endif
    // A projection owns at most one assignment per token. Both GEMMs
    // and the subsequent peer sum reuse up on the same stream.
#ifdef IFN_SMALL_COHORT_EXPERTS
    static constexpr int decode_slots = 8 * ifn_small_router_top;
#elif defined(IFN_SMALL_SUFFIX_QUAD)
    static constexpr int decode_slots = 4 * ifn_small_router_top;
#elif defined(IFN_SMALL_PAIR_EXPERTS)
    static constexpr int decode_slots = 2 * ifn_small_router_top;
#else
    static constexpr int decode_slots = ifn_small_router_top;
#endif
    static_assert(IFN_SMALL_PROMPT_ROWS >= decode_slots);
    float up[IFN_SMALL_PROMPT_ROWS * ifn_small_tc_limbs * ifn_small_width];
    float activation[decode_slots * ifn_small_intermediate];
#else
    float up[picks * ifn_small_width];
    float activation[picks * ifn_small_intermediate];
#endif
    // Residency waves can complete out of expert order. Preserve all
    // slots until the deterministic reduction, even in compact mode.
    float output[picks * ifn_small_width];
#ifdef IFN_SMALL_MAYA_ROWS
    float maya_rows[IFN_SMALL_PROMPT_ROWS * ifn_small_width];
    float maya_weights[ifn_small_width * ifn_small_width];
#elif defined(IFN_SMALL_MAYA_TC)
#ifdef IFN_SMALL_NVFP4X4
    int native_invalid;
#endif
    alignas(16) __half tc_weights[ifn_small_width * ifn_small_width];
    __half tc_rows[IFN_SMALL_PROMPT_ROWS * ifn_small_width * ifn_small_tc_limbs];
#endif
};

#ifdef IFN_SMALL_PACKED_DISPATCH
#if !defined(IFN_SMALL_PAIR_EXPERTS) || !defined(IFN_SMALL_PROMPT_EP) || !defined(IFN_SMALL_MAYA_TC)
#error "Packed dispatch requires striped decode with exact expert projections"
#endif
// End the active rows immediately before routes. Selection writes the
// trailer in place, so both devices can consume one contiguous packet.
static_assert(offsetof(ifn_small_prompt_work, routes) == sizeof(ifn_small_prompt_work::input));
static float *ifn_small_packet_input(ifn_small_prompt_work *p, int rows) {
    return p->input + (IFN_SMALL_PROMPT_ROWS - rows) * ifn_small_width;
}
#endif

// Width eight uses one masked block for a short tail. Smaller widths
// decompose the same residency range into full powers of two.
struct ifn_small_tiles {
    int masked = 0, quads = 0, pairs = 0;
#ifdef IFN_SMALL_MAYA_ROWS
    int dense = 0;
#endif
#ifdef IFN_SMALL_SHARED_EXPERT
    int full = 0; // 16-row groups at the front of the quad range
#endif
};

struct ifn_small_cuda_work {
    uint8_t *weights = nullptr;
    uint8_t *scales = nullptr;
    float *input = nullptr;
    float *up = nullptr;
    float *activation = nullptr;
    float *output = nullptr;
    float *sum = nullptr;
    ifn_small_prompt_work *prompt = nullptr;
#ifdef IFN_SMALL_MAPPED_ROUTE
    ifn_small_route *host_route = nullptr;
    ifn_small_route *mapped_route = nullptr;
#endif
    int pending_rows = 0, pending_layer = -1;
#ifdef IFN_SMALL_PAIR_EXPERTS
    bool independent_pair = false;
#ifdef IFN_SMALL_PACKED_DISPATCH
    float *packet_input = nullptr;
#endif
#endif
    // A nonempty prefix runs while the host services cache misses. The
    // order array remains alive until the execution stream is drained.
    int early = 0;
#ifdef IFN_SMALL_PROMPT_WAVES
#ifdef IFN_SMALL_EP_SUM
    bool peer_sum = false;
#endif
#ifdef IFN_SMALL_SCAN_DMA
    cudaStream_t uploads = nullptr;
    cudaEvent_t published = nullptr;
    int queued = 0;
#ifdef IFN_SMALL_SCAN_STAGE
    ifn_small_scan_stage staging;
#endif
#endif
    bool waves = false;
    int wave_ready = 0, wave_done = 0;
#endif
    bool sampled_refill = false;
    unsigned long long busy_refills = 0;
    int order[ifn_small_prompt_work::picks];
    int ids[ifn_small_prompt_work::picks];
#ifdef IFN_SMALL_MMA_DOWN
    int2 ranges[ifn_small_prompt_work::picks];
#endif
    int reuse = 1;
    ifn_small_tiles prefix, suffix;
    unsigned long long tile_counts[8]{};
    // 0 unused, 1 missing, 2 ready, 3 read by the early projection.
    unsigned char pending_slots[ifn_small_router_experts]{};
    float *router_bias = nullptr;
    ifn_small_route *route = nullptr;
    ifn_small_resident_weights *expert_table = nullptr;
    cudaStream_t stream = nullptr;
#ifdef IFN_SMALL_MAYA_TC
#ifdef IFN_SMALL_FIXED_GEMM
    cublasLtHandle_t lt = nullptr;
    ifn_small_fixed_gemm fixed[2];
#ifdef IFN_SMALL_NVFP4X4
    ifn_small_nvfp4_gemm native[2];
#ifdef IFN_SMALL_NVFP4X4_WIDE
    ifn_small_nvfp4_gemm native_wide[2];
#endif
    bool native_ready = false;
    // cuBLASLt needs direct pointers. Mirror only successfully published slots.
    ifn_small_resident_weights native_slots[ifn_small_nvfp4_layers][ifn_small_router_experts]{};
#endif
#ifdef IFN_SMALL_WIDE_LT
    static_assert(ifn_small_tc_limbs == 1);
    ifn_small_fixed_gemm wide[2];
#endif
#else
    cublasHandle_t blas = nullptr;
#endif
    unsigned long long tc_picks = 0;
#endif
    int gpu = 0;
    uint8_t *head = nullptr;
    float *logits = nullptr;
    size_t head_rows = 0;
};

// One warp per output channel. Packing two independent channels per
// block lifts the resident-block ceiling without changing the reduction.
constexpr int ifn_small_expert_warps = 2;
static_assert(ifn_small_width % ifn_small_expert_warps == 0);

template <bool NVFP4, bool Indirect = false, bool Prompt = false, int Rows = 1, int Channels = 1>
__global__ void ifn_small_exact_expert_linear(const uint8_t *weights, const uint8_t *scales,
                                              const float *input, float *output, int cols,
                                              float outer,
                                              const ifn_small_resident_weights *table = nullptr,
                                              const ifn_small_route *route = nullptr,
                                              bool down = false, const int *order = nullptr) {
    static_assert(Rows == 1 || (Prompt && Indirect && (Rows == 2 || Rows == 4)));
    const float *x[Rows] = {input};
    float *out[Rows] = {output};
    if constexpr (Indirect) {
        if constexpr (!Prompt) {
            if (route->missing)
                return;
        }
        const int first = Rows * (Prompt && !ifn_decode_columns ? ifn_small_pick_row() : int(blockIdx.y));
        const int pick = Prompt ? order[first] : first;
        const auto &expert = table[route[pick / ifn_small_router_top].ids[pick % ifn_small_router_top]];
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
            const int slot = Prompt ? order[first + i] : first;
            x[i] = input + (down ? slot * ifn_small_intermediate
                                : (slot / ifn_small_router_top) * ifn_small_width);
            out[i] = output + slot * ifn_small_width;
        }
        weights = down ? expert.down : expert.up;
        scales = down ? expert.down_scales : expert.up_scales;
        if constexpr (NVFP4)
            outer = down ? expert.down_outer : expert.up_outer;
    }
    const int tile = Prompt && !ifn_decode_columns ? ifn_small_pick_column() : int(blockIdx.x);
    const int channel = Indirect ? tile * ifn_small_expert_warps + threadIdx.y : tile;
    static_assert(Channels == 1 || (NVFP4 && Prompt && Rows == 4 && Channels == 4));
    float sum[Channels][Rows] = {};
    if constexpr (NVFP4) {
        // Reuse activation loads across adjacent output channels. Each
        // lane still accumulates the same weight pairs in the same order.
        for (int k = 2 * threadIdx.x; k < cols; k += 64) {
#pragma unroll
            for (int j = 0; j < Channels; ++j) {
                const size_t base = size_t(channel * Channels + j) * cols;
                const float2 pair =
                    __half22float2(ifn_cuda::ifn_cuda_cvt_e2m1x2_to_half2(weights[(base + k) / 2]));
                const float scale = ifn_cuda::ifn_cuda_cvt_e4m3_to_float(scales[(base + k) / 16]);
                const float lo = (pair.x * scale) * outer, hi = (pair.y * scale) * outer;
#pragma unroll
                for (int i = 0; i < Rows; ++i) {
                    sum[j][i] = fmaf(lo, x[i][k], sum[j][i]);
                    sum[j][i] = fmaf(hi, x[i][k + 1], sum[j][i]);
                }
            }
        }
    } else {
        const size_t base = size_t(channel) * cols;
        for (int k = threadIdx.x; k < cols; k += 32) {
            const float mantissa = ifn_cuda::ifn_cuda_cvt_e4m3_to_float(weights[base + k]);
            const int exponent = int(scales[(base + k) / 32]) - 127;
            const float value = ldexpf(mantissa, exponent);
#pragma unroll
            for (int i = 0; i < Rows; ++i)
                sum[0][i] = fmaf(value, x[i][k], sum[0][i]);
        }
    }
#pragma unroll
    for (int j = 0; j < Channels; ++j) {
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
            const float total = ifn_cuda::ifn_cuda_warp_sum(sum[j][i]);
            if (!threadIdx.x)
                out[i][channel * Channels + j] = total;
        }
    }
}

__global__ void ifn_small_expert_activation(const float *up, float *activation,
                                               const ifn_small_route *route = nullptr,
                                               const int *order = nullptr) {
    if (route && route->missing)
        return;
    const int tile = order ? ifn_small_pick_column() : int(blockIdx.x);
    const int index = tile * blockDim.x + threadIdx.x;
    if (index >= ifn_small_intermediate)
        return;
    const int pick = order ? order[ifn_small_pick_row()] : int(blockIdx.y);
    up += pick * ifn_small_width;
    activation += pick * ifn_small_intermediate;
    const float gate = up[2 * index], value = up[2 * index + 1];
    const float e = expf(-fabsf(gate));
    const float sigmoid = gate >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
    activation[index] = (4.0f * tanhf(gate / 4.0f)) * sigmoid * (25.0f * tanhf(value / 25.0f));
}

#if defined(IFN_SMALL_MMA_DOWN) && !defined(IFN_SMALL_MMA_UP)
#error "IFN_SMALL_MMA_DOWN requires IFN_SMALL_MMA_UP"
#endif
#ifdef IFN_SMALL_MMA_UP
} // namespace
#include "inkling2_small_mma.cuh"
namespace {
#endif

cudaError_t ifn_small_matrix(ifn_small_cuda_work *work, const uint8_t *weights,
                             const uint8_t *scales, float outer, bool nvfp4, int cols,
                             const float *input, float *output) {
#ifdef IFN_SMALL_MMA_UP
    // A cold slot must use the same arithmetic as a resident hit.
    if (cols == ifn_small_width) {
        const ifn_small_resident_weights direct{weights, scales, nullptr, nullptr, outer, 0.f, nvfp4};
        const dim3 grid(ifn_small_width / 16);
        if (nvfp4)
            ifn_small_mma_linear<true, 1, false, true><<<grid, ifn_small_mma_warps * 32, 0, work->stream>>>(
                input, output, nullptr, nullptr, nullptr, direct);
        else
            ifn_small_mma_linear<false, 1, false, true><<<grid, ifn_small_mma_warps * 32, 0, work->stream>>>(
                input, output, nullptr, nullptr, nullptr, direct);
        return cudaGetLastError();
    }
#endif
#ifdef IFN_SMALL_MMA_DOWN
    const ifn_small_resident_weights direct{nullptr, nullptr, weights, scales, 0.f, outer, nvfp4};
    const dim3 grid(ifn_small_width / 16);
    if (nvfp4)
        ifn_small_mma_linear<true, 1, true, true><<<grid, ifn_small_mma_warps * 32, 0, work->stream>>>(
            input, output, nullptr, nullptr, nullptr, direct);
    else
        ifn_small_mma_linear<false, 1, true, true><<<grid, ifn_small_mma_warps * 32, 0, work->stream>>>(
            input, output, nullptr, nullptr, nullptr, direct);
#else
    if (nvfp4)
        ifn_small_exact_expert_linear<true>
            <<<ifn_small_width, 32, 0, work->stream>>>(weights, scales, input, output, cols, outer);
    else
        ifn_small_exact_expert_linear<false>
            <<<ifn_small_width, 32, 0, work->stream>>>(weights, scales, input, output, cols, outer);
#endif
    return cudaGetLastError();
}

cudaError_t ifn_small_upload_matrix(ifn_small_cuda_work *work, const uint8_t *weights,
                                    const uint8_t *scales, bool nvfp4, int cols) {
    const size_t count = size_t(ifn_small_width) * cols;
    IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(work->weights, weights, nvfp4 ? count / 2 : count,
                                       cudaMemcpyHostToDevice, work->stream));
    return cudaMemcpyAsync(work->scales, scales, count / (nvfp4 ? 16 : 32), cudaMemcpyHostToDevice,
                           work->stream);
}
} // namespace

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_expert_destroy(ifn_small_cuda_work *work) {
    if (!work)
        return cudaSuccess;
    cudaError_t result = cudaSetDevice(work->gpu);
    if (result == cudaSuccess && work->stream)
        result = cudaStreamSynchronize(work->stream);
#ifdef IFN_SMALL_MAPPED_ROUTE
    if (work->host_route) {
        const auto status = cudaFreeHost(work->host_route);
        if (result == cudaSuccess)
            result = status;
    }
#endif
#ifdef IFN_SMALL_SCAN_DMA
    if (work->uploads) {
        const auto drain = cudaStreamSynchronize(work->uploads);
        if (result == cudaSuccess)
            result = drain;
        const auto destroy = cudaStreamDestroy(work->uploads);
        if (result == cudaSuccess)
            result = destroy;
    }
#ifdef IFN_SMALL_SCAN_STAGE
    const auto release = work->staging.release();
    if (result == cudaSuccess)
        result = release;
#endif
    if (work->published) {
        const auto destroy = cudaEventDestroy(work->published);
        if (result == cudaSuccess)
            result = destroy;
    }
#endif
#ifdef IFN_SMALL_FIXED_GEMM
    if (work->lt && cublasLtDestroy(work->lt) != CUBLAS_STATUS_SUCCESS && result == cudaSuccess)
        result = cudaErrorUnknown;
#elif defined(IFN_SMALL_MAYA_TC)
    if (work->blas && cublasDestroy(work->blas) != CUBLAS_STATUS_SUCCESS && result == cudaSuccess)
        result = cudaErrorUnknown;
#endif
    for (void *buffer : {static_cast<void *>(work->weights), static_cast<void *>(work->scales),
                         static_cast<void *>(work->input), static_cast<void *>(work->up),
                         static_cast<void *>(work->activation), static_cast<void *>(work->output),
                         static_cast<void *>(work->sum), static_cast<void *>(work->head),
                         static_cast<void *>(work->logits), static_cast<void *>(work->router_bias),
                         static_cast<void *>(work->route), static_cast<void *>(work->prompt),
                         static_cast<void *>(work->expert_table)}) {
        if (buffer) {
            cudaError_t status = cudaFree(buffer);
            if (result == cudaSuccess)
                result = status;
        }
    }
    if (work->stream) {
        cudaError_t status = cudaStreamDestroy(work->stream);
        if (result == cudaSuccess)
            result = status;
    }
    delete work;
    return result;
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_expert_create(int gpu, ifn_small_cuda_work **out) {
    *out = nullptr;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(gpu));
    auto *work = new (std::nothrow) ifn_small_cuda_work;
    if (!work)
        return cudaErrorMemoryAllocation;
    work->gpu = gpu;
    cudaError_t status = [&] {
        IFN_SMALL_CUDA_TRY(cudaStreamCreateWithFlags(&work->stream, cudaStreamNonBlocking));
#ifdef IFN_SMALL_SCAN_DMA
        IFN_SMALL_CUDA_TRY(cudaStreamCreateWithFlags(&work->uploads, cudaStreamNonBlocking));
        IFN_SMALL_CUDA_TRY(cudaEventCreateWithFlags(&work->published, cudaEventDisableTiming));
#endif
#ifdef IFN_SMALL_FIXED_GEMM
        if (cublasLtCreate(&work->lt) ||
            !work->fixed[0].prepare(work->lt, ifn_small_width, ifn_small_width) ||
            !work->fixed[1].prepare(work->lt, ifn_small_width, ifn_small_intermediate))
            return cudaErrorNotSupported;
#ifdef IFN_SMALL_WIDE_LT
        for (int i = 0; i < 2; ++i) {
            if (!work->wide[i].prepare(work->lt, ifn_small_width, i ? ifn_small_intermediate : ifn_small_width, 1024) ||
                !work->wide[i].matches(412) || !work->fixed[i].matches(15))
                return cudaErrorNotSupported;
        }
#endif
#elif defined(IFN_SMALL_MAYA_TC)
        if (cublasCreate(&work->blas) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(work->blas, work->stream) != CUBLAS_STATUS_SUCCESS)
            return cudaErrorUnknown;
#endif
        IFN_SMALL_CUDA_TRY(cudaMalloc(&work->weights, ifn_small_weight_bytes));
        IFN_SMALL_CUDA_TRY(cudaMalloc(&work->scales, ifn_small_weight_bytes / 16));
        IFN_SMALL_CUDA_TRY(cudaMalloc(&work->input, 4 * ifn_small_width * sizeof(float)));
        constexpr size_t group_bytes = ifn_small_router_top * ifn_small_width * sizeof(float);
        static_assert(ifn_small_router_top * ifn_small_width >= ifn_small_projection_width);
        static_assert(2 * ifn_small_intermediate == ifn_small_width);
        IFN_SMALL_CUDA_TRY(cudaMalloc(&work->up, group_bytes));
        IFN_SMALL_CUDA_TRY(cudaMalloc(&work->activation, group_bytes / 2));
        IFN_SMALL_CUDA_TRY(cudaMalloc(&work->output, group_bytes));
        return cudaSuccess;
    }();
    if (status != cudaSuccess)
        ifn_small_cuda_expert_destroy(work);
    else
        *out = work;
    return status;
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_expert_run(ifn_small_cuda_work *work, const uint8_t *up, const uint8_t *up_scales,
                          float up_outer, const uint8_t *down, const uint8_t *down_scales,
                          float down_outer, int nvfp4, const float *input, float *output) {
    if (!work || !input || !output || !up || !up_scales || !down || !down_scales)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(work->gpu));
    // The pinned loader supplies checkpoint-validated matrix extents.
    cudaError_t status = [&] {
        IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(work->input, input, ifn_small_width * sizeof(float),
                                           cudaMemcpyHostToDevice, work->stream));
        IFN_SMALL_CUDA_TRY(ifn_small_upload_matrix(work, up, up_scales, nvfp4, ifn_small_width));
        IFN_SMALL_CUDA_TRY(ifn_small_matrix(work, work->weights, work->scales, up_outer, nvfp4,
                                            ifn_small_width, work->input, work->up));
        ifn_small_expert_activation<<<(ifn_small_intermediate + 127) / 128, 128, 0, work->stream>>>(
            work->up, work->activation);
        IFN_SMALL_CUDA_TRY(cudaGetLastError());
        IFN_SMALL_CUDA_TRY(
            ifn_small_upload_matrix(work, down, down_scales, nvfp4, ifn_small_intermediate));
        IFN_SMALL_CUDA_TRY(ifn_small_matrix(work, work->weights, work->scales, down_outer, nvfp4,
                                            ifn_small_intermediate, work->activation,
                                            work->output));
        return cudaMemcpyAsync(output, work->output, ifn_small_width * sizeof(float),
                               cudaMemcpyDeviceToHost, work->stream);
    }();
    cudaError_t completion = cudaStreamSynchronize(work->stream);
    return status == cudaSuccess ? completion : status;
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_expert_resident(ifn_small_cuda_work *work, const uint8_t *up,
                               const uint8_t *up_scales, float up_outer, const uint8_t *down,
                               const uint8_t *down_scales, float down_outer, int nvfp4,
                               const float *input, float *output) {
    if (!work || !input || !output || !up || !up_scales || !down || !down_scales)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(work->gpu));
    cudaError_t status = [&] {
        IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(work->input, input, ifn_small_width * sizeof(float),
                                           cudaMemcpyHostToDevice, work->stream));
        IFN_SMALL_CUDA_TRY(ifn_small_matrix(work, up, up_scales, up_outer, nvfp4, ifn_small_width,
                                            work->input, work->up));
        ifn_small_expert_activation<<<(ifn_small_intermediate + 127) / 128, 128, 0, work->stream>>>(
            work->up, work->activation);
        IFN_SMALL_CUDA_TRY(cudaGetLastError());
        IFN_SMALL_CUDA_TRY(ifn_small_matrix(work, down, down_scales, down_outer, nvfp4,
                                            ifn_small_intermediate, work->activation,
                                            work->output));
        return cudaMemcpyAsync(output, work->output, ifn_small_width * sizeof(float),
                               cudaMemcpyDeviceToHost, work->stream);
    }();
    cudaError_t completion = cudaStreamSynchronize(work->stream);
    return status == cudaSuccess ? completion : status;
}

namespace {
__global__ void ifn_small_accumulate_expert(float *sum, const float *out, float weight) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    sum[channel] += out[channel] * weight;
}
} // namespace

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_expert_group(ifn_small_cuda_work *work, const ifn_small_resident_weights *weights,
                           const float *coefficients, const float *input, float *output) {
    if (!work || !weights || !coefficients || !input || !output)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(work->gpu));
    if (!work->sum)
        IFN_SMALL_CUDA_TRY(cudaMalloc(&work->sum, ifn_small_width * sizeof(float)));
    const cudaError_t status = [&] {
        IFN_SMALL_CUDA_TRY(cudaMemsetAsync(work->sum, 0, ifn_small_width * sizeof(float), work->stream));
        IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(work->input, input, ifn_small_width * sizeof(float),
                                           cudaMemcpyHostToDevice, work->stream));
        for (int i = 0; i < 8; ++i) {
            const auto &expert = weights[i];
            IFN_SMALL_CUDA_TRY(ifn_small_matrix(work, expert.up, expert.up_scales, expert.up_outer,
                                               expert.nvfp4, ifn_small_width, work->input, work->up));
            ifn_small_expert_activation<<<(ifn_small_intermediate + 127) / 128, 128, 0, work->stream>>>(
                work->up, work->activation);
            IFN_SMALL_CUDA_TRY(cudaGetLastError());
            IFN_SMALL_CUDA_TRY(ifn_small_matrix(work, expert.down, expert.down_scales,
                                               expert.down_outer, expert.nvfp4, ifn_small_intermediate,
                                               work->activation, work->output));
            ifn_small_accumulate_expert<<<ifn_small_width / 128, 128, 0, work->stream>>>(
                work->sum, work->output, coefficients[i]);
            IFN_SMALL_CUDA_TRY(cudaGetLastError());
        }
        return cudaMemcpyAsync(output, work->sum, ifn_small_width * sizeof(float),
                               cudaMemcpyDeviceToHost, work->stream);
    }();
    const cudaError_t completion = cudaStreamSynchronize(work->stream);
    return status == cudaSuccess ? completion : status;
}

namespace {
template<bool Mirror = false>
__global__ void ifn_small_select_resident(const float *logits, const float *bias,
                                         const ifn_small_resident_weights *table,
                                         ifn_small_route *route, ifn_small_route *mirror = nullptr) {
    logits += blockIdx.x * ifn_small_router_experts;
    route += blockIdx.x;
    __shared__ float scores[ifn_small_router_experts], rank[ifn_small_router_experts];
    for (int i = threadIdx.x; i < ifn_small_router_experts; i += blockDim.x) {
        const float x = logits[i], e = expf(-fabsf(x));
        scores[i] = x >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
        rank[i] = scores[i] + bias[i];
    }
    __syncthreads();
    // One warp ranks the experts. Every lane sees each winner, so the
    // normalizer still adds exactly eight scores in the original order.
    if (threadIdx.x >= 32)
        return;
    const int lane = threadIdx.x;
    float total = 0.0f;
    int id = 0;
    for (int slot = 0; slot < ifn_small_router_top; ++slot) {
        int best = lane;
        float value = rank[best];
        for (int i = lane + 32; i < ifn_small_router_experts; i += 32) {
            if (rank[i] > value) {
                best = i;
                value = rank[i];
            }
        }
        for (int delta = 16; delta; delta /= 2) {
            const float other = __shfl_xor_sync(0xffffffffu, value, delta);
            const int index = __shfl_xor_sync(0xffffffffu, best, delta);
            if (other > value || (other == value && index < best)) {
                value = other;
                best = index;
            }
        }
        __syncwarp();
        if (lane == slot) {
            id = best;
            rank[best] = -INFINITY;
        }
        __syncwarp();
        total += scores[best];
    }
    // Scatter into ascending expert ID order, preserving the reduction.
    constexpr unsigned mask = (1u << ifn_small_router_top) - 1;
    if (lane < ifn_small_router_top) {
        int slot = 0;
        for (int i = 0; i < ifn_small_router_top; ++i)
            slot += __shfl_sync(mask, id, i) < id;
        route->ids[slot] = id;
        const float coefficient = (scores[id] / (total + 1e-20f)) * 8.0f;
        route->coefficients[slot] = coefficient;
        const unsigned missing = __reduce_or_sync(mask, table[id].up ? 0u : 1u << slot);
        if (!lane)
            route->missing = missing;
        if constexpr (Mirror) {
            mirror->ids[slot] = id;
            mirror->coefficients[slot] = coefficient;
            if (!lane)
                mirror->missing = missing;
        }
    }
}

__global__ void ifn_small_accumulate_selected(float *sum, const float *out,
                                              const ifn_small_route *route) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    route += blockIdx.y;
    sum += blockIdx.y * ifn_small_width;
    out += blockIdx.y * ifn_small_router_top * ifn_small_width;
    float value = 0.0f;
    for (int slot = 0; slot < ifn_small_router_top; ++slot)
        value += out[slot * ifn_small_width + channel] * route->coefficients[slot];
    sum[channel] = value;
}

template <bool NVFP4>
cudaError_t ifn_small_launch_selected(ifn_small_cuda_work *work,
                                      const ifn_small_resident_weights *table) {
    // All eight experts read the same input. Scratch is slot-major, with a
    // separate ordered reduction so projection scheduling cannot change the sum.
#ifndef IFN_SMALL_MMA_DOWN
    const dim3 rows(ifn_small_width / ifn_small_expert_warps, ifn_small_router_top);
    const dim3 threads(32, ifn_small_expert_warps);
#endif
    const dim3 activations((ifn_small_intermediate + 127) / 128, ifn_small_router_top);
#ifdef IFN_SMALL_MMA_UP
    ifn_small_mma_linear<NVFP4, 1, false><<<dim3(ifn_small_width / 16, ifn_small_router_top),
                                 ifn_small_mma_warps * 32, 0, work->stream>>>(
        work->input, work->up, table, work->route, nullptr);
#else
    ifn_small_exact_expert_linear<NVFP4, true><<<rows, threads, 0, work->stream>>>(
        nullptr, nullptr, work->input, work->up, ifn_small_width, 0.0f, table, work->route);
#endif
    IFN_SMALL_CUDA_TRY(cudaGetLastError());
    ifn_small_expert_activation<<<activations, 128, 0, work->stream>>>(
        work->up, work->activation, work->route);
    IFN_SMALL_CUDA_TRY(cudaGetLastError());
#ifdef IFN_SMALL_MMA_DOWN
    ifn_small_mma_linear<NVFP4, 1, true><<<dim3(ifn_small_width / 16, ifn_small_router_top),
                                         ifn_small_mma_warps * 32, 0, work->stream>>>(
        work->activation, work->output, table, work->route, nullptr);
#else
    ifn_small_exact_expert_linear<NVFP4, true><<<rows, threads, 0, work->stream>>>(
        nullptr, nullptr, work->activation, work->output, ifn_small_intermediate, 0.0f, table,
        work->route, true);
#endif
    IFN_SMALL_CUDA_TRY(cudaGetLastError());
    ifn_small_accumulate_selected<<<ifn_small_width / 128, 128, 0, work->stream>>>(
        work->sum, work->output, work->route);
    return cudaGetLastError();
}
} // namespace

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_routes_enable(ifn_small_cuda_work *work) {
    if (!work || work->expert_table)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(work->gpu));
    const auto bytes = sizeof(ifn_small_resident_weights) * ifn_small_router_layers *
                       ifn_small_router_experts;
    IFN_SMALL_CUDA_TRY(cudaMalloc(&work->expert_table, bytes));
    IFN_SMALL_CUDA_TRY(cudaMemsetAsync(work->expert_table, 0, bytes, work->stream));
    IFN_SMALL_CUDA_TRY(cudaMalloc(&work->route, sizeof(ifn_small_route)));
#ifdef IFN_SMALL_MAPPED_ROUTE
    IFN_SMALL_CUDA_TRY(cudaHostAlloc(&work->host_route, sizeof(ifn_small_route), cudaHostAllocMapped));
    IFN_SMALL_CUDA_TRY(cudaHostGetDevicePointer(&work->mapped_route, work->host_route, 0));
#endif
    IFN_SMALL_CUDA_TRY(cudaMalloc(&work->router_bias, ifn_small_router_experts * sizeof(float)));
    if (!work->sum)
        IFN_SMALL_CUDA_TRY(cudaMalloc(&work->sum, ifn_small_width * sizeof(float)));
    return cudaStreamSynchronize(work->stream);
}

#ifdef IFN_SMALL_PROMPT_WAVES
static_assert(IFN_SMALL_PROMPT_WAVES > 0);
static cudaError_t ifn_small_flush_wave(ifn_small_cuda_work *work);
#endif

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_route_update(ifn_small_cuda_work *work, int layer, int expert,
                            const ifn_small_resident_weights *weights) {
    if (!work || !work->expert_table || layer < 0 || layer >= ifn_small_router_layers ||
        expert < 0 || expert >= ifn_small_router_experts)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(work->gpu));
    auto *entry = work->expert_table + layer * ifn_small_router_experts + expert;
    const ifn_small_resident_weights empty{};
    // Eviction clears the descriptor before freeing or recycling a slot.
    // Wait for readers of that specific expert before either can happen.
    bool overlapping = work->early != 0;
#ifdef IFN_SMALL_PROMPT_WAVES
    overlapping |= work->waves;
#endif
    if (overlapping && layer == work->pending_layer && work->pending_slots[expert] == 3)
        IFN_SMALL_CUDA_TRY(cudaStreamSynchronize(work->stream));
    // The uploads use the legacy stream. Publishing on it orders the copy
    // before its descriptor without waiting for unrelated nonblocking work.
    const auto stream = overlapping ? cudaStreamLegacy : work->stream;
    IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(entry, weights ? weights : &empty, sizeof(*entry),
                                      cudaMemcpyHostToDevice, stream));
    IFN_SMALL_CUDA_TRY(cudaStreamSynchronize(stream));
#ifdef IFN_SMALL_NVFP4X4
    if (layer < ifn_small_nvfp4_layers)
        work->native_slots[layer][expert] = weights ? *weights : empty;
#endif
    // Sample exactly once per mixed window after publishing a missing
    // expert. This measures outstanding work, not elapsed PCIe overlap.
    if (work->early && !work->sampled_refill && layer == work->pending_layer && weights &&
        work->pending_slots[expert] == 1) {
        const auto status = cudaStreamQuery(work->stream);
        if (status != cudaSuccess && status != cudaErrorNotReady)
            return status;
        work->busy_refills += status == cudaErrorNotReady;
        work->sampled_refill = true;
    }
#ifdef IFN_SMALL_PROMPT_WAVES
    if (work->waves && layer == work->pending_layer) {
        auto &slot = work->pending_slots[expert];
        // Once scattered, eviction cannot invalidate this contribution.
        if (slot == 1 && weights && weights->up) {
            slot = 2;
            if (++work->wave_ready >= IFN_SMALL_PROMPT_WAVES)
                return ifn_small_flush_wave(work);
        } else if (slot == 2 && (!weights || !weights->up)) {
            slot = 1;
            --work->wave_ready;
        }
        return cudaSuccess;
    }
#endif
    if (work->pending_rows && layer == work->pending_layer && work->pending_slots[expert])
        work->pending_slots[expert] = weights && weights->up ? 2 : 1;
    return cudaSuccess;
}

static int ifn_small_route_project(ifn_small_cuda_work *work, int layer, const uint8_t *matrix,
                                   const float *bias, const float *input, ifn_small_route *route,
                                   float *logits, float *output, ifn_small_prompt_post *post,
                                   void *sequence, int position, const uint8_t *taps) {
    if (!work || work->pending_rows || !work->expert_table || !matrix || !bias || !input || !route || !output ||
        layer < 0 || layer >= ifn_small_router_layers)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(work->gpu));
    const auto *table = work->expert_table + layer * ifn_small_router_experts;
    const cudaError_t status = [&] {
        IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(work->input, input, ifn_small_width * sizeof(float),
                                           cudaMemcpyHostToDevice, work->stream));
        IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(work->router_bias, bias,
                                           ifn_small_router_experts * sizeof(float),
                                           cudaMemcpyHostToDevice, work->stream));
        ifn_cuda::ifn_cuda_launch_bf16_linear(reinterpret_cast<const __nv_bfloat16 *>(matrix),
            work->input, work->output, 1, ifn_small_router_experts, ifn_small_width, work->stream);
        IFN_SMALL_CUDA_TRY(cudaGetLastError());
        ifn_small_select_resident<<<1, 128, 0, work->stream>>>(
            work->output, work->router_bias, table, work->route);
        IFN_SMALL_CUDA_TRY(cudaGetLastError());
        if (logits)
            IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(logits, work->output,
                                               ifn_small_router_experts * sizeof(float),
                                               cudaMemcpyDeviceToHost, work->stream));
        IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(route, work->route, sizeof(*route),
                                           cudaMemcpyDeviceToHost, work->stream));
        IFN_SMALL_CUDA_TRY(cudaStreamSynchronize(work->stream));
        if (route->missing)
            return cudaSuccess;
        IFN_SMALL_CUDA_TRY(layer < ifn_small_nvfp4_layers ? ifn_small_launch_selected<true>(work, table)
                                                        : ifn_small_launch_selected<false>(work, table));
        // The slot outputs are dead after the ordered reduction.
        if (post)
            IFN_SMALL_CUDA_TRY(post(sequence, work->gpu, layer, position, taps, 1,
                                    work->sum, work->output, work->stream));
        return cudaMemcpyAsync(output, post ? work->output : work->sum, ifn_small_width * sizeof(float),
                               cudaMemcpyDeviceToHost, work->stream);
    }();
    const cudaError_t completion = cudaStreamSynchronize(work->stream);
    return status == cudaSuccess ? completion : status;
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_route_group(ifn_small_cuda_work *work, int layer, const uint8_t *matrix,
                           const float *bias, const float *input, ifn_small_route *route,
                           float *logits, float *output) {
    return ifn_small_route_project(work, layer, matrix, bias, input, route, logits, output,
                                    nullptr, nullptr, 0, nullptr);
}

namespace {
#ifdef IFN_SMALL_ROUTER_TILE
#include "inkling2_small_dense_tile.cuh"
#endif

void ifn_small_prompt_router(const __nv_bfloat16 *matrix, const float *input, float *logits,
                             int count, cudaStream_t stream) {
#ifdef IFN_SMALL_ROUTER_TILE
    static_assert(ifn_small_router_experts % 16 == 0 && ifn_small_width % 8 == 0);
    const int full = count / 16 * 16;
    if (full) {
        ifn_small_dense_tile<<<dim3(ifn_small_router_experts / 16, full / 16), 128, 0, stream>>>(
            matrix, input, logits, ifn_small_router_experts, ifn_small_width);
        input += full * ifn_small_width;
        logits += full * ifn_small_router_experts;
        count -= full;
    }
#endif
    if (count)
        ifn_cuda::ifn_cuda_launch_bf16_linear(matrix, input, logits, count,
                                             ifn_small_router_experts, ifn_small_width, stream);
}
} // namespace

static constexpr bool ifn_small_stripe_width(int count) {
#ifdef IFN_SMALL_SUFFIX_QUAD
    if (count == 4)
        return true;
#endif
    return count == 1 || count == 2;
}

// The host owns the LRU. Return all routes in one transfer, then allow
// slot updates under the stage lock before reading any weight pointers.
static int ifn_small_prompt_select(ifn_small_cuda_work *work, int layer, const uint8_t *matrix,
                             const float *bias, const float *input, ifn_small_route *routes,
                             int count, cudaMemcpyKind direction, bool stripe = false) {
    if (!work || !work->expert_table || !matrix || !bias || !input || !routes ||
        layer < 0 || layer >= ifn_small_router_layers || (stripe ? !ifn_small_stripe_width(count) : count < 2) ||
        count > IFN_SMALL_PROMPT_ROWS || work->pending_rows)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(work->gpu));
    if (!work->prompt)
        IFN_SMALL_CUDA_TRY(cudaMalloc(&work->prompt, sizeof(ifn_small_prompt_work)));
    auto *p = work->prompt;
    const auto stream = work->stream;
    float *destination = p->input;
#ifdef IFN_SMALL_PACKED_DISPATCH
    if (stripe)
        destination = ifn_small_packet_input(p, count);
#endif
    const cudaError_t status = [&] {
        IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(destination, input, count * ifn_small_width * sizeof(float),
                                           direction, stream));
        IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(work->router_bias, bias,
                                           ifn_small_router_experts * sizeof(float),
                                           cudaMemcpyHostToDevice, stream));
        ifn_small_prompt_router(reinterpret_cast<const __nv_bfloat16 *>(matrix),
                                destination, p->logits, count, stream);
        IFN_SMALL_CUDA_TRY(cudaGetLastError());
#ifdef IFN_SMALL_MAPPED_ROUTE
        if (stripe && count == 1) {
            ifn_small_select_resident<true><<<1, 128, 0, stream>>>(
                p->logits, work->router_bias, work->expert_table + layer * ifn_small_router_experts,
                p->routes, work->mapped_route);
            return cudaGetLastError();
        }
#endif
        ifn_small_select_resident<<<count, 128, 0, stream>>>(
            p->logits, work->router_bias, work->expert_table + layer * ifn_small_router_experts,
            p->routes);
        IFN_SMALL_CUDA_TRY(cudaGetLastError());
        return cudaMemcpyAsync(routes, p->routes, count * sizeof(*routes), cudaMemcpyDeviceToHost, stream);
    }();
    const auto completion = cudaStreamSynchronize(stream);
    if (status == cudaSuccess && completion == cudaSuccess) {
#ifdef IFN_SMALL_MAPPED_ROUTE
        // The stream fence publishes all fields. No host poll or change to
        // the cache owner's decision point, including on mixed routes.
        if (stripe && count == 1)
            *routes = *work->host_route;
#endif
        for (auto &slot : work->pending_slots)
            slot = 0;
        for (int row = 0; row < count; ++row)
            for (int slot = 0; slot < ifn_small_router_top; ++slot) {
                const int id = routes[row].ids[slot];
                if (id < 0 || id >= ifn_small_router_experts ||
                    (slot && id <= routes[row].ids[slot - 1]))
                    return cudaErrorInvalidValue;
                work->ids[row * ifn_small_router_top + slot] = id;
                work->pending_slots[id] = routes[row].missing & (1u << slot) ? 1 : 2;
            }
#ifdef IFN_SMALL_PACKED_DISPATCH
        work->packet_input = stripe ? destination : nullptr;
#endif
        work->pending_layer = layer;
        work->pending_rows = count;
    }
    return status == cudaSuccess ? completion : status;
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_prompt_routes(ifn_small_cuda_work *work, int layer, const uint8_t *matrix,
                             const float *bias, const float *input, ifn_small_route *routes,
                             int count) {
    return ifn_small_prompt_select(work, layer, matrix, bias, input, routes, count, cudaMemcpyHostToDevice);
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_prompt_device_routes(ifn_small_cuda_work *work, int layer, const uint8_t *matrix,
                             const float *bias, const float *input, ifn_small_route *routes,
                             int count) {
    return ifn_small_prompt_select(work, layer, matrix, bias, input, routes, count, cudaMemcpyDeviceToDevice);
}

#ifdef IFN_SMALL_MX_TC
#if !defined(IFN_SMALL_MAYA_TC) || (!defined(IFN_SMALL_MAYA_RESIDUAL) && !defined(IFN_SMALL_FIXED_GEMM))
#error "MXFP8 TC requires residual operands or fixed GEMM"
#endif
#include "inkling2_small_mx_tc.cuh"
#endif

namespace {
#ifdef IFN_SMALL_MAYA_TC
bool ifn_small_tc_prompt(const ifn_small_cuda_work *work) {
#ifdef IFN_SMALL_PAIR_EXPERTS
    if (work->independent_pair)
        return false;
#endif
#ifdef IFN_SMALL_MX_TC
    return work->pending_rows > 1;
#else
    return work->pending_rows > 1 && work->pending_layer < ifn_small_nvfp4_layers;
#endif
}
#endif

ifn_small_tiles ifn_small_pack_tiles(ifn_small_cuda_work *work, const int *order, int count,
                                     int *packed) {
    // The overlap path packs in place, so gather into bounded host scratch.
    int temp[ifn_small_prompt_work::picks];
    int end = 0;
    ifn_small_tiles tiles;
#ifdef IFN_SMALL_MMA_DOWN
    if (work->reuse == 8) {
        // Keep a short tail in one block. Each range is relative to the
        // sorted picks of this pass, independent of the other residency set.
        int2 *ranges = work->ranges + (packed - work->order);
        for (int start = 0; start < count;) {
            int stop = start + 1;
            while (stop < count && stop - start < 8 && work->ids[order[stop]] == work->ids[order[start]])
                ++stop;
            ranges[tiles.masked++] = make_int2(start, stop - start);
            start = stop;
        }
        if (order != packed)
            memcpy(packed, order, count * sizeof(int));
        return tiles;
    }
#endif
    int first_width = work->reuse;
#ifdef IFN_SMALL_SHARED_EXPERT
    if (first_width == 4 && work->pending_layer < ifn_small_nvfp4_layers)
        first_width = 16;
#endif
    // Pack full shared groups before the existing 4/2/1 tail. No eight-row launch.
#ifdef IFN_SMALL_MAYA_TC
    if (ifn_small_tc_prompt(work)) {
        if (packed != order)
            memcpy(packed, order, count * sizeof(int));
        return tiles;
    }
#endif
    int previous = 0;
#ifdef IFN_SMALL_MAYA_ROWS
    if (work->reuse == 4 && work->pending_layer < ifn_small_nvfp4_layers) {
        // Keep whole octets of large experts at the front. Irregular
        // tails and small experts still use the existing 4/2/1 packer.
        int rest = 0;
        for (int start = 0; start < count;) {
            int stop = start + 1;
            while (stop < count && work->ids[order[stop]] == work->ids[order[start]])
                ++stop;
            const int length = stop - start;
            const int bulk = length >= IFN_SMALL_MAYA_ROWS ? length - length % 8 : 0;
            for (int j = start; j < start + bulk; ++j)
                temp[tiles.dense++] = order[j];
            for (int j = start + bulk; j < stop; ++j)
                packed[rest++] = order[j];
            start = stop;
        }
        // Move tails out of the way before writing the dense prefix.
        memmove(packed + tiles.dense, packed, rest * sizeof(int));
        memcpy(packed, temp, tiles.dense * sizeof(int));
        packed += tiles.dense;
        order = packed;
        count = rest;
    }
#endif
    for (int width = first_width; width; width = width == 16 ? 4 : width / 2) {
        for (int start = 0; start < count;) {
            int stop = start + 1;
            while (stop < count && work->ids[order[stop]] == work->ids[order[start]])
                ++stop;
            const int length = stop - start;
            const int left = previous ? length % previous : length;
            for (int j = stop - left; j < stop - left % width; ++j)
                temp[end++] = order[j];
            start = stop;
        }
#ifdef IFN_SMALL_SHARED_EXPERT
        if (width == 16)
            tiles.full = end / 16;
#endif
        if (width == 4)
            tiles.quads = end / 4;
        if (width == 2)
            tiles.pairs = (end - 4 * tiles.quads) / 2;
        previous = width;
    }
    for (int i = 0; i < count; ++i)
        packed[i] = temp[i];
    return tiles;
}

template <bool NVFP4, int Rows>
cudaError_t ifn_small_prompt_linear(ifn_small_prompt_work *p, const ifn_small_resident_weights *table,
                                    const int *order, int tiles, bool down, cudaStream_t stream,
                                    const int2 *ranges = nullptr, const float *source = nullptr) {
    (void)source;
    (void)ranges;
    if (!tiles)
        return cudaSuccess;
#ifdef IFN_SMALL_MMA_UP
    if (!down) {
        ifn_small_mma_linear<NVFP4, Rows, false, false, true>
            <<<dim3(ifn_small_width / 16, tiles), ifn_small_mma_warps * 32, 0, stream>>>(
                p->activation, p->up, table, p->routes, order, {}, ranges);
        return cudaGetLastError();
    }
#endif
#ifdef IFN_SMALL_MMA_DOWN
    ifn_small_mma_linear<NVFP4, Rows, true, false, true>
        <<<dim3(ifn_small_width / 16, tiles), ifn_small_mma_warps * 32, 0, stream>>>(
            p->up, p->output, table, p->routes, order, {}, ranges);
#else
#ifdef IFN_SMALL_EXPERT_CHANNELS
    constexpr int channels = NVFP4 && Rows == 4 ? 4 : 1;
#else
    constexpr int channels = 1;
#endif
    static_assert(ifn_small_width % (channels * ifn_small_expert_warps) == 0);
    constexpr int columns = ifn_small_width / (channels * ifn_small_expert_warps);
    if (ifn_decode_columns && tiles > 65535)
        return cudaErrorInvalidValue;
    ifn_small_exact_expert_linear<NVFP4, true, true, Rows, channels>
        <<<ifn_decode_columns ? dim3(columns, tiles) : ifn_small_pick_grid(columns, tiles),
           dim3(32, ifn_small_expert_warps), 0, stream>>>(
            nullptr, nullptr, down ? p->activation : (source ? source : p->input), down ? p->output : p->up,
            down ? ifn_small_intermediate : ifn_small_width, 0.0f, table, p->routes, down, order);
#endif
    return cudaGetLastError();
}

#if defined(IFN_SMALL_SHARED_EXPERT) || defined(IFN_SMALL_SHARED_SCREEN)
#include "inkling2_small_shared_projection.cuh"
#endif

template <bool NVFP4>
cudaError_t ifn_small_project_prompt(ifn_small_prompt_work *p, const ifn_small_resident_weights *table,
                                      int first, int picks, ifn_small_tiles tiles, cudaStream_t stream, int rows,
                                      const float *source = nullptr) {
    const int *order = p->order + first;
    const auto linear = [&](bool down) {
#ifdef IFN_SMALL_MMA_DOWN
        if (tiles.masked)
            return ifn_small_prompt_linear<NVFP4, 8>(p, table, order, tiles.masked, down, stream, p->ranges + first);
#endif
        const int pairs = tiles.quads * 4;
        const int singles = pairs + tiles.pairs * 2;
        int shared = 0;
#ifdef IFN_SMALL_SHARED_EXPERT
        if (NVFP4 && tiles.full) {
            shared = 16 * tiles.full;
            ifn_shared_projection<1><<<dim3(ifn_small_width / 4, tiles.full), dim3(32, 4), 0, stream>>>(
                p, table, order, down, down ? p->output : p->up);
            IFN_SMALL_CUDA_TRY(cudaGetLastError());
        }
#endif
        IFN_SMALL_CUDA_TRY((ifn_small_prompt_linear<NVFP4, 4>(
            p, table, order + shared, tiles.quads - shared / 4, down, stream, nullptr, source)));
        IFN_SMALL_CUDA_TRY((ifn_small_prompt_linear<NVFP4, 2>(
            p, table, order + pairs, tiles.pairs, down, stream, nullptr, source)));
        return ifn_small_prompt_linear<NVFP4, 1>(
            p, table, order + singles, picks - singles, down, stream, nullptr, source);
    };
#ifdef IFN_SMALL_MMA_UP
    // Reuse activation until gate/up completes. Neither temporary aliases
    // the original inputs or the outputs retained across a split refill.
    ifn_small_pack_operand<NVFP4, ifn_small_width>
        <<<dim3(ifn_small_width / 256, rows), 128, 0, stream>>>(p->input, p->activation, nullptr);
    IFN_SMALL_CUDA_TRY(cudaGetLastError());
#else
    (void)rows;
#endif
    IFN_SMALL_CUDA_TRY(linear(false));
    const dim3 activations = ifn_small_pick_grid((ifn_small_intermediate + 127) / 128, picks);
    ifn_small_expert_activation<<<activations, 128, 0, stream>>>(p->up, p->activation, nullptr, order);
    IFN_SMALL_CUDA_TRY(cudaGetLastError());
#ifdef IFN_SMALL_MMA_DOWN
    // The full-precision up projection is dead after activation.
    ifn_small_pack_operand<NVFP4, ifn_small_intermediate>
        <<<dim3(ifn_small_intermediate / 256, picks), 128, 0, stream>>>(p->activation, p->up, order);
    IFN_SMALL_CUDA_TRY(cudaGetLastError());
#endif
    return linear(true);
}

#ifdef IFN_SMALL_MAYA_ROWS
#include "project_maya/inkling2_small_prefill.cuh"
#elif defined(IFN_SMALL_MAYA_TC)
#include "project_maya/inkling2_small_tc.cuh"
#ifdef IFN_SMALL_NVFP4X4
#include "inkling2_small_nvfp4_range.cuh"
#endif
#endif

cudaError_t ifn_small_prompt_range(ifn_small_cuda_work *work, int first, int picks) {
    const auto *table = work->expert_table + work->pending_layer * ifn_small_router_experts;
#ifdef IFN_SMALL_MAYA_TC
#ifdef IFN_SMALL_NVFP4X4
    if (ifn_small_tc_prompt(work) && work->pending_layer < ifn_small_nvfp4_layers)
        return ifn_native_range(work, first, picks);
#endif
    if (ifn_small_tc_prompt(work))
        return ifn_maya_tc_range(work, table, first, picks);
#ifdef IFN_SMALL_COMPACT_TC
    constexpr int slots = ifn_small_prompt_work::decode_slots;
    if (work->pending_rows < 1 || work->pending_rows > slots / ifn_small_router_top ||
        first < 0 || first > slots || picks < 0 || picks > slots - first)
        return cudaErrorInvalidValue;
#endif
#endif
    const auto tiles = work->early && !first ? work->prefix : work->suffix;
#ifdef IFN_SMALL_MAYA_ROWS
    const int end = first + tiles.dense;
    while (first < end) {
        const int id = work->ids[work->order[first]];
        int stop = first + 1;
        while (stop < end && work->ids[work->order[stop]] == id)
            ++stop;
        const int rows = stop - first;
        if (rows > IFN_SMALL_PROMPT_ROWS || rows % 8 || rows > picks)
            return cudaErrorInvalidValue;
        IFN_SMALL_CUDA_TRY(ifn_maya_run_expert(work, table, id, work->prompt->order + first,
                                              rows, work->stream));
        work->tile_counts[7] += rows / 8;
        picks -= rows;
        first = stop;
    }
    if (!picks)
        return cudaSuccess;
#endif
#ifdef IFN_SMALL_MMA_DOWN
    if (tiles.masked) {
        const auto *ranges = work->ranges + first;
        IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(work->prompt->ranges + first, ranges,
                                           tiles.masked * sizeof(int2), cudaMemcpyHostToDevice, work->stream));
        if (work->pending_rows > 1)
            for (int i = 0; i < tiles.masked; ++i)
                ++work->tile_counts[ranges[i].y - 1];
    } else
#endif
    if (work->pending_rows > 1) {
        work->tile_counts[0] += picks - 4 * tiles.quads - 2 * tiles.pairs;
        work->tile_counts[1] += tiles.pairs;
        work->tile_counts[3] += tiles.quads;
    }
    const float *source = nullptr;
#ifdef IFN_SMALL_PACKED_DISPATCH
    source = work->packet_input;
#endif
    return work->pending_layer < ifn_small_nvfp4_layers
        ? ifn_small_project_prompt<true>(work->prompt, table, first, picks, tiles, work->stream,
                                          work->pending_rows, source)
        : ifn_small_project_prompt<false>(work->prompt, table, first, picks, tiles, work->stream,
                                          work->pending_rows, source);
}
} // namespace

#ifdef IFN_SMALL_PROMPT_WAVES
// Dispatch complete experts as their last weight slice arrives. Each wave
// owns a distinct order slice and scatters to the original (row, rank).
static cudaError_t ifn_small_flush_wave(ifn_small_cuda_work *work) {
    const int picks = work->pending_rows * ifn_small_router_top;
    int offsets[ifn_small_router_experts]{};
    for (int i = 0; i < picks; ++i)
        if (work->pending_slots[work->ids[i]] == 2)
            ++offsets[work->ids[i]];
    int size = 0;
    for (auto &offset : offsets) {
        const int length = offset;
        offset = size;
        size += length;
    }
    const int first = work->wave_done;
    if (!size)
        return cudaSuccess;
    if (size > picks - first)
        return cudaErrorInvalidValue;
#ifdef IFN_SMALL_SCAN_DMA
    // A descriptor may already be visible. Only this stream consumes it
    // during the protected scan, after the corresponding weights arrive.
    if (work->queued) {
        IFN_SMALL_CUDA_TRY(cudaEventRecord(work->published, work->uploads));
        IFN_SMALL_CUDA_TRY(cudaStreamWaitEvent(work->stream, work->published, 0));
    }
#endif
    auto *order = work->order + first;
    for (int i = 0; i < picks; ++i) {
        const int id = work->ids[i];
        if (work->pending_slots[id] == 2)
            order[offsets[id]++] = i;
    }
    for (auto &slot : work->pending_slots)
        if (slot == 2)
            slot = 3;
    auto &tiles = work->early && !first ? work->prefix : work->suffix;
    tiles = ifn_small_pack_tiles(work, order, size, order);
    IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(work->prompt->order + first, order, size * sizeof(int),
                                       cudaMemcpyHostToDevice, work->stream));
    work->wave_ready = 0;
    work->wave_done += size;
    return ifn_small_prompt_range(work, first, size);
}
#endif

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_prompt_abort(ifn_small_cuda_work *work) {
    if (!work)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(work->gpu));
    IFN_SMALL_CUDA_TRY(cudaStreamSynchronize(work->stream));
    work->pending_rows = work->early = 0;
#ifdef IFN_SMALL_PAIR_EXPERTS
    work->independent_pair = false;
#ifdef IFN_SMALL_PACKED_DISPATCH
    work->packet_input = nullptr;
#endif
#endif
#ifdef IFN_SMALL_PROMPT_WAVES
#ifdef IFN_SMALL_EP_SUM
    work->peer_sum = false;
#endif
    work->waves = false;
    work->wave_ready = work->wave_done = 0;
#endif
    work->sampled_refill = false;
    return cudaSuccess;
}

extern "C" __attribute__((visibility("default"))) unsigned long long
ifn_small_cuda_prompt_busy_refills(const ifn_small_cuda_work *work) {
    return work ? work->busy_refills : 0;
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_prompt_reuse(ifn_small_cuda_work *work, int rows) {
    bool supported = rows == 1 || rows == 2 || rows == 4;
#ifdef IFN_SMALL_MMA_DOWN
    supported |= rows == 8;
#endif
#ifdef IFN_SMALL_MAYA_TC
    supported = rows == 4;
#endif
    if (!work || work->pending_rows || !supported)
        return cudaErrorInvalidValue;
    work->reuse = rows;
    work->prefix = work->suffix = {};
    return cudaSuccess;
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_prompt_counts(const ifn_small_cuda_work *work, unsigned long long *counts) {
    if (!work || !counts || work->pending_rows)
        return cudaErrorInvalidValue;
    counts[0] = work->tile_counts[0];
    counts[1] = work->tile_counts[1];
    counts[2] = work->tile_counts[3];
    return cudaSuccess;
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_prompt_octets(const ifn_small_cuda_work *work, unsigned long long *count) {
    if (!work || !count || work->pending_rows)
        return cudaErrorInvalidValue;
    *count = work->tile_counts[7];
    return cudaSuccess;
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_prompt_widths(const ifn_small_cuda_work *work, unsigned long long *counts) {
    if (!work || !counts || work->pending_rows)
        return cudaErrorInvalidValue;
    memcpy(counts, work->tile_counts, sizeof(work->tile_counts));
    return cudaSuccess;
}

#ifdef IFN_SMALL_MAYA_ROWS
extern "C" __attribute__((visibility("default"))) int ifn_small_cuda_dense_rows() {
    return IFN_SMALL_MAYA_ROWS;
}
#endif

#ifdef IFN_SMALL_MAYA_TC
#ifdef IFN_SMALL_FIXED_GEMM
#ifdef IFN_SMALL_WIDE_LT
extern "C" __attribute__((visibility("default"))) int ifn_small_cuda_wide_lt_version() {
    return 1;
}
#endif
extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_fixed_algorithm(const ifn_small_cuda_work *work, int index) {
    return work && (index == 0 || index == 1) ? work->fixed[index].id : -1;
}
#endif
#ifdef IFN_SMALL_NVFP4X4
extern "C" __attribute__((visibility("default"))) int ifn_small_cuda_nvfp4x4_version() {
#ifdef IFN_SMALL_NVFP4X4_WIDE
    return 2;
#else
    return 1;
#endif
}
#endif
extern "C" __attribute__((visibility("default"))) int ifn_small_cuda_maya_rows() {
    return IFN_SMALL_PROMPT_ROWS;
}
extern "C" __attribute__((visibility("default"))) int ifn_small_cuda_maya_limbs() {
    return ifn_small_tc_limbs;
}
extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_maya_tc_picks(const ifn_small_cuda_work *work, unsigned long long *picks) {
    if (!work || work->pending_rows || !picks)
        return cudaErrorInvalidValue;
#ifdef IFN_SMALL_NVFP4X4
    if (work->native_ready) {
        int invalid = 0;
        IFN_SMALL_CUDA_TRY(cudaSetDevice(work->gpu));
        IFN_SMALL_CUDA_TRY(cudaMemcpy(&invalid, &work->prompt->native_invalid, sizeof(int), cudaMemcpyDeviceToHost));
        if (invalid) return cudaErrorInvalidValue;
    }
#endif
    *picks = work->tc_picks;
    return cudaSuccess;
}
#endif

// Stable counting sort by (missing, expert). The early and late ranges
// scatter to disjoint slots. Only the final reduction reads all slots.
static int ifn_small_begin_split(ifn_small_cuda_work *work, const ifn_small_route *routes, int count) {
    int offsets[ifn_small_router_experts] = {};
    for (int row = 0; row < count; ++row)
        for (int id : routes[row].ids)
            ++offsets[id];
    int next = 0;
    for (int state : {2, 1}) {
        for (int id = 0; id < ifn_small_router_experts; ++id) {
            if (work->pending_slots[id] != state)
                continue;
            const int size = offsets[id];
            offsets[id] = next;
            next += size;
        }
        if (state == 2)
            work->early = next;
    }
    const int picks = count * ifn_small_router_top;
    if (!work->early || work->early == picks) {
        work->early = 0;
        return cudaSuccess;  // no transfer to hide or no useful work yet
    }
    for (int i = 0; i < picks; ++i) {
        const int id = routes[i / ifn_small_router_top].ids[i % ifn_small_router_top];
        work->order[offsets[id]++] = i;
        if (work->pending_slots[id] == 2)
            work->pending_slots[id] = 3;
    }
    if (count == 1) {
        // Scalar routing selects distinct experts. Keep its one-row launches
        // and clear any tile metadata retained from a previous prompt.
        work->prefix = work->suffix = {};
    } else if (work->reuse > 1) {
        work->prefix = ifn_small_pack_tiles(work, work->order, work->early, work->order);
        auto *late = work->order + work->early;
        work->suffix = ifn_small_pack_tiles(work, late, picks - work->early, late);
    }
    IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(work->prompt->order, work->order, picks * sizeof(int),
                                       cudaMemcpyHostToDevice, work->stream));
    return ifn_small_prompt_range(work, 0, work->early);
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_prompt_overlap(ifn_small_cuda_work *work, int layer, const uint8_t *matrix,
                              const float *bias, const float *input, ifn_small_route *routes,
                              int count) {
    IFN_SMALL_CUDA_TRY(ifn_small_cuda_prompt_routes(work, layer, matrix, bias, input, routes, count));
#ifdef IFN_SMALL_PROMPT_WAVES
    if (count >= 128 && work->reuse == 4) {
        int missing = 0;
        for (auto slot : work->pending_slots)
            missing += slot == 1;
        if (missing >= 2 * IFN_SMALL_PROMPT_WAVES) {
            work->waves = true;
            for (int i = 0; i < count * ifn_small_router_top; ++i)
                work->early += work->pending_slots[work->ids[i]] == 2;
            return ifn_small_flush_wave(work);
        }
    }
#endif
    return ifn_small_begin_split(work, routes, count);
}

#ifdef IFN_SMALL_PAIR_EXPERTS
#ifdef IFN_SMALL_COHORT_EXPERTS
// Independent histories use decode arithmetic even when a temporal
// prompt tile of the same width would select tensor cores.
extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_cohort_routes(ifn_small_cuda_work *work, int layer, const uint8_t *matrix,
                             const float *bias, const float *input, ifn_small_route *routes, int count) {
    if (count != 4 && count != 8)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(ifn_small_cuda_prompt_routes(work, layer, matrix, bias, input, routes, count));
    work->independent_pair = true;
    return ifn_small_begin_split(work, routes, count);
}
#endif

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_pair_routes(ifn_small_cuda_work *work, int layer, const uint8_t *matrix,
                           const float *bias, const float *input, ifn_small_route *routes) {
    IFN_SMALL_CUDA_TRY(ifn_small_cuda_prompt_routes(work, layer, matrix, bias, input, routes, 2));
    work->independent_pair = true;
    return ifn_small_begin_split(work, routes, 2);
}
#endif

// Reuse the scalar router's device input and exact selection. All-hit and
// all-miss routes keep their normal disposition. Only a mixed group opens
// a one-row window, owned until projection completion or explicit abort.
static int ifn_small_split_decode(ifn_small_cuda_work *work, int layer, const ifn_small_route *route) {
    if (!route->missing || route->missing == (1u << ifn_small_router_top) - 1)
        return cudaSuccess;
    if (!work->prompt)
        IFN_SMALL_CUDA_TRY(cudaMalloc(&work->prompt, sizeof(ifn_small_prompt_work)));
    auto *p = work->prompt;
    for (auto &slot : work->pending_slots)
        slot = 0;
    for (int i = 0; i < ifn_small_router_top; ++i) {
        const int id = route->ids[i];
        if (id < 0 || id >= ifn_small_router_experts || work->pending_slots[id])
            return cudaErrorInvalidValue;
        work->ids[i] = id;
        work->pending_slots[id] = route->missing & (1u << i) ? 1 : 2;
    }
    work->pending_layer = layer;
    work->pending_rows = 1;
    IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(p->input, work->input, ifn_small_width * sizeof(float),
                                       cudaMemcpyDeviceToDevice, work->stream));
    IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(p->routes, work->route, sizeof(*route),
                                       cudaMemcpyDeviceToDevice, work->stream));
    return ifn_small_begin_split(work, route, 1);
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_decode_overlap(ifn_small_cuda_work *work, int layer, const uint8_t *matrix,
                              const float *bias, const float *input, ifn_small_route *route,
                              float *logits, float *output) {
    IFN_SMALL_CUDA_TRY(ifn_small_cuda_route_group(work, layer, matrix, bias, input, route, logits, output));
    return ifn_small_split_decode(work, layer, route);
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_decode_post(ifn_small_cuda_work *work, int layer, const uint8_t *matrix,
                           const float *bias, const float *input, ifn_small_route *route,
                           float *logits, float *output, ifn_small_prompt_post *post,
                           void *sequence, int position, const uint8_t *taps) {
    if (!post || !sequence || !taps || position < 0)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(ifn_small_route_project(work, layer, matrix, bias, input, route, logits, output,
                                              post, sequence, position, taps));
    return ifn_small_split_decode(work, layer, route);
}

#if defined(IFN_SMALL_EP_SUM) && !defined(IFN_SMALL_PROMPT_EP)
#error "Local sums require striped prompts"
#endif
#ifdef IFN_SMALL_PROMPT_EP
#include "inkling2_small_cuda_ep.cuh"
#endif

static int ifn_small_finish_prompt(ifn_small_cuda_work *work, int layer, const int *order,
                                   float *output, int count, ifn_small_prompt_post *post,
                                   void *sequence, int position, const uint8_t *taps,
                                   cudaMemcpyKind direction = cudaMemcpyDeviceToHost) {
    if (!work || count < 1 || count != work->pending_rows || layer != work->pending_layer ||
        !output || (work->early ? order != nullptr : order == nullptr))
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(work->gpu));
    auto *p = work->prompt;
    const auto stream = work->stream;
    const cudaError_t status = [&] {
        for (auto slot : work->pending_slots)
            if (slot == 1)
                return cudaErrorInvalidValue;
        const int picks = count * ifn_small_router_top;
        if (!work->early) {
            bool seen[ifn_small_prompt_work::picks] = {};
            for (int i = 0; i < picks; ++i) {
                if (order[i] < 0 || order[i] >= picks || seen[order[i]])
                    return cudaErrorInvalidValue;
                seen[order[i]] = true;
            }
        }
#ifdef IFN_SMALL_PROMPT_WAVES
        if (work->waves) {
            IFN_SMALL_CUDA_TRY(ifn_small_flush_wave(work));
            if (work->wave_done != picks)
                return cudaErrorInvalidValue;
        } else
#endif
        {
            if (!work->early) {
                const int *packed = order;
                if (work->reuse > 1) {
                    work->suffix = ifn_small_pack_tiles(work, order, picks, work->order);
                    packed = work->order;
                }
                IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(p->order, packed, picks * sizeof(int),
                                                   cudaMemcpyHostToDevice, stream));
            }
#ifdef IFN_SMALL_DECODE_PEER
            if (work->early < picks)
#endif
                IFN_SMALL_CUDA_TRY(ifn_small_prompt_range(work, work->early, picks - work->early));
        }
#ifdef IFN_SMALL_EP_SUM
        if (work->peer_sum)
            ifn_small_ep_reduce<<<dim3(ifn_small_width / 128, count), 128, 0, stream>>>(
                p->input, p->output, p->routes, work->gpu, p->up);
        else
#endif
            ifn_small_accumulate_selected<<<dim3(ifn_small_width / 128, count), 128, 0, stream>>>(
                p->input, p->output, p->routes);
        IFN_SMALL_CUDA_TRY(cudaGetLastError());
        // The per-pick output is dead after accumulation. Reuse its first
        // count rows for the ordered sequence convolution.
        if (post)
            IFN_SMALL_CUDA_TRY(post(sequence, work->gpu, layer, position, taps, count,
                                    p->input, p->output, stream));
        return cudaMemcpyAsync(output, post ? p->output : p->input, count * ifn_small_width * sizeof(float),
                               direction, stream);
    }();
    const auto completion = ifn_small_cuda_prompt_abort(work);
    return status == cudaSuccess ? completion : status;
}

#ifdef IFN_SMALL_JOIN_FINISH
// Keep the peer borrowed until the owner's ordered reduction, optional
// convolution and result copy retire. On error the caller drains owner
// then peer just as for separate join and project calls.
extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_finish_stripes(ifn_small_cuda_work *owner, ifn_small_cuda_work *peer,
                              int layer, float *output, int count, ifn_small_prompt_post *post,
                              void *sequence, int position, const uint8_t *taps) {
    if (!owner || !peer || !owner->independent_pair || !peer->independent_pair ||
        !ifn_small_stripe_width(count) || owner->pending_rows != count ||
        owner->pending_layer != layer || !output)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(ifn_small_join_stripes(owner, peer, true));
    IFN_SMALL_CUDA_TRY(ifn_small_finish_prompt(owner, layer, nullptr, output, count, post,
                                             sequence, position, taps));
    return ifn_small_cuda_prompt_abort(peer);
}
#endif

#ifdef IFN_SMALL_CAPTURE_MOE
// Qualification only. After the post callback and stream drain the input
// scratch still holds the ordered expert sum before convolution.
extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_prompt_sum(ifn_small_cuda_work *work, float *result, int rows) {
    if (!work || !work->prompt || work->pending_rows || !result || rows < 1 || rows > IFN_SMALL_PROMPT_ROWS)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(work->gpu));
    return cudaMemcpy(result, work->prompt->input, rows * ifn_small_width * sizeof(float), cudaMemcpyDeviceToHost);
}
#endif

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_prompt_project(ifn_small_cuda_work *work, int layer, const int *order,
                              float *output, int count) {
    return ifn_small_finish_prompt(work, layer, order, output, count, nullptr, nullptr, 0, nullptr);
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_prompt_project_post(ifn_small_cuda_work *work, int layer, const int *order,
                                   float *output, int count, ifn_small_prompt_post *post,
                                   void *sequence, int position, const uint8_t *taps) {
    if (!post)
        return cudaErrorInvalidValue;
    return ifn_small_finish_prompt(work, layer, order, output, count, post, sequence, position, taps);
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_prompt_device_post(ifn_small_cuda_work *work, int layer, const int *order,
                                   float *output, int count, ifn_small_prompt_post *post,
                                   void *sequence, int position, const uint8_t *taps) {
    if (!post)
        return cudaErrorInvalidValue;
    return ifn_small_finish_prompt(work, layer, order, output, count, post, sequence, position, taps,
                                   cudaMemcpyDeviceToDevice);
}

static int ifn_small_prepare_head(ifn_small_cuda_work *work, const uint8_t *weights, size_t rows) {
    // A prepared executor cannot switch between full and partitioned heads.
    if (work->head && work->head_rows != rows)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(work->gpu));
    if (!work->head) {
        uint8_t *head = nullptr;
        float *logits = nullptr;
        cudaError_t status = [&] {
            IFN_SMALL_CUDA_TRY(cudaMalloc(&head, rows * ifn_small_width * 2));
            IFN_SMALL_CUDA_TRY(cudaMalloc(&logits, 4 * rows * sizeof(float)));
            return cudaMemcpy(head, weights, rows * ifn_small_width * 2, cudaMemcpyHostToDevice);
        }();
        if (status != cudaSuccess) {
            cudaFree(head);
            cudaFree(logits);
            return status;
        }
        work->head = head;
        work->logits = logits;
        work->head_rows = rows;
    }
    return cudaSuccess;
}

static cudaError_t ifn_small_submit_head(ifn_small_cuda_work *work, const float *input, int count) {
    IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(work->input, input, count * ifn_small_width * sizeof(float),
                                      cudaMemcpyHostToDevice, work->stream));
    ifn_cuda::ifn_cuda_launch_bf16_linear(reinterpret_cast<const __nv_bfloat16 *>(work->head),
                                          work->input, work->logits, count, int(work->head_rows),
                                          ifn_small_width, work->stream);
    return cudaGetLastError();
}

// One scalar step owns both streams exclusively. Submit both halves before
// either pageable readback. The original host buffer preserves vocabulary order.
extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_split_head(ifn_small_cuda_work *first, ifn_small_cuda_work *second,
                          const uint8_t *weights, size_t rows, const float *input, float *output) {
    constexpr size_t cut = 100032;
    static_assert(cut < ifn_cuda::IFN_CUDA_VOCAB_UNPADDED && cut % 4 == 0);
    if (!first || !second || first->gpu != 0 || second->gpu != 1 || !weights ||
        !input || !output || rows != ifn_cuda::IFN_CUDA_VOCAB_UNPADDED)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(ifn_small_prepare_head(first, weights, cut));
    IFN_SMALL_CUDA_TRY(ifn_small_prepare_head(second, weights + cut * ifn_small_width * 2, rows - cut));
    auto status = cudaSuccess;
    for (auto *work : {first, second}) {
        status = cudaSetDevice(work->gpu);
        if (status == cudaSuccess)
            status = ifn_small_submit_head(work, input, 1);
        if (status != cudaSuccess)
            break;
    }
    // Drain both streams on partial submission and copy failures.
    for (auto *work : {first, second}) {
        auto result = cudaSetDevice(work->gpu);
        if (result == cudaSuccess) {
            if (status == cudaSuccess)
                result = cudaMemcpyAsync(output + (work == first ? 0 : cut), work->logits,
                                         work->head_rows * sizeof(float), cudaMemcpyDeviceToHost,
                                         work->stream);
            const auto drain = cudaStreamSynchronize(work->stream);
            if (result == cudaSuccess)
                result = drain;
        }
        if (status == cudaSuccess)
            status = result;
    }
    return status;
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_head_rows(ifn_small_cuda_work *work, const uint8_t *weights, size_t rows,
                         const float *input, float *output, int count) {
    if (count < 1 || count > 4 || !work || !weights || !input || !output ||
        rows != ifn_cuda::IFN_CUDA_VOCAB_UNPADDED)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(ifn_small_prepare_head(work, weights, rows));
    cudaError_t status = [&] {
        IFN_SMALL_CUDA_TRY(ifn_small_submit_head(work, input, count));
        return cudaMemcpyAsync(output, work->logits, count * rows * sizeof(float), cudaMemcpyDeviceToHost,
                               work->stream);
    }();
    cudaError_t completion = cudaStreamSynchronize(work->stream);
    return status == cudaSuccess ? completion : status;
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_head(ifn_small_cuda_work *work, const uint8_t *weights, size_t rows,
                    const float *input, float *output) {
    return ifn_small_cuda_head_rows(work, weights, rows, input, output, 1);
}

namespace {
int ifn_small_cuda_linear_run(ifn_small_cuda_work *work, const uint8_t *weights, size_t rows,
                      const float *input, size_t cols, float *output, bool resident) {
    if (!work || !weights || !input || !output || !rows || !cols || cols % 8 ||
        rows > ifn_small_projection_width || cols > ifn_small_projection_width ||
        sizeof(__nv_bfloat16) * cols * rows > ifn_small_weight_bytes)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(work->gpu));
    cudaError_t status = [&] {
        if (!resident)
            IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(work->weights, weights,
                                               rows * cols * sizeof(__nv_bfloat16),
                                               cudaMemcpyHostToDevice, work->stream));
        const auto *matrix = reinterpret_cast<const __nv_bfloat16 *>(resident ? weights : work->weights);
        IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(work->input, input, cols * sizeof(float),
                                           cudaMemcpyHostToDevice, work->stream));
        ifn_cuda::ifn_cuda_launch_bf16_linear(
            matrix, work->input, work->output, 1,
            int(rows), int(cols), work->stream);
        IFN_SMALL_CUDA_TRY(cudaGetLastError());
        return cudaMemcpyAsync(output, work->output, rows * sizeof(float), cudaMemcpyDeviceToHost,
                               work->stream);
    }();
    cudaError_t completion = cudaStreamSynchronize(work->stream);
    return status == cudaSuccess ? completion : status;
}

} // namespace

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_linear(ifn_small_cuda_work *work, const uint8_t *weights, size_t rows,
                      const float *input, size_t cols, float *output) {
    return ifn_small_cuda_linear_run(work, weights, rows, input, cols, output, false);
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_linear_resident(ifn_small_cuda_work *work, const uint8_t *weights, size_t rows,
                               const float *input, size_t cols, float *output) {
    return ifn_small_cuda_linear_run(work, weights, rows, input, cols, output, true);
}

// Host cache allocations can supply either stage of a split decoder.
extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_source_create(int gpu, size_t bytes, void **out) {
    if (!out || !bytes)
        return cudaErrorInvalidValue;
    *out = nullptr;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(gpu));
    return cudaHostAlloc(out, bytes, cudaHostAllocPortable);
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_source_destroy(int gpu, void *memory) {
    if (!memory)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(gpu));
    return cudaFreeHost(memory);
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_cache_info(int gpu, size_t *free_bytes) {
    size_t total = 0;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(gpu));
    return cudaMemGetInfo(free_bytes, &total);
}

extern "C" __attribute__((visibility("default"))) int ifn_small_cuda_cache_free(int gpu,
                                                                                void *memory) {
    IFN_SMALL_CUDA_TRY(cudaSetDevice(gpu));
    return cudaFree(memory);
}

static cudaError_t ifn_small_copy_chunks(uint8_t *memory, const void *const *chunks,
                                         const size_t *sizes, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        IFN_SMALL_CUDA_TRY(cudaMemcpy(memory, chunks[i], sizes[i], cudaMemcpyHostToDevice));
        memory += sizes[i];
    }
    return cudaSuccess;
}

static cudaError_t ifn_small_validate_chunks(size_t bytes, const void *const *chunks,
                                              const size_t *sizes, size_t count) {
    if (!chunks || !sizes || count != 4)
        return cudaErrorInvalidValue;
    for (size_t i = 0; i < count; ++i) {
        if (!chunks[i] || !sizes[i] || sizes[i] > bytes)
            return cudaErrorInvalidValue;
        bytes -= sizes[i];
    }
    if (bytes)
        return cudaErrorInvalidValue;
    return cudaSuccess;
}

#ifdef IFN_SMALL_SCAN_DMA
// One uploader owns the stripe. RAM views and retired destinations are
// held through drain even when the speculative producer yields early.
extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_scan_drain(ifn_small_cuda_work *work) {
    if (!work)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(work->gpu));
    if (work->queued) {
        IFN_SMALL_CUDA_TRY(cudaStreamSynchronize(work->uploads));
        work->queued = 0;
    }
    return cudaSuccess;
}

static int ifn_small_scan_begin(ifn_small_cuda_work *work) {
    IFN_SMALL_CUDA_TRY(cudaSetDevice(work->gpu));
    if (work->queued == IFN_SMALL_PROMPT_WAVES)
        IFN_SMALL_CUDA_TRY(ifn_small_cuda_scan_drain(work));
    ++work->queued;
    return cudaSuccess;
}

#ifdef IFN_SMALL_PERSISTENT_SCAN
// Reuse the scan stream and queued count. A missing-expert wave may start
// inside route_update, before the final layer drain. Its publication fence
// must cover every upload. The slot event protects only host buffer reuse.
extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_scan_packed(ifn_small_cuda_work *work, void *target, const void *data,
                           size_t bytes, cudaEvent_t ready) {
    if (!work || !target || !data || !bytes || !ready)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(ifn_small_scan_begin(work));
    IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(target, data, bytes, cudaMemcpyHostToDevice, work->uploads));
    return cudaEventRecord(ready, work->uploads);
}
#endif

#ifdef IFN_SMALL_SCAN_STAGE
// A null input requests a fresh cache slot. Recycled slots stay owned
// by the caller on error. Drain even if event publication itself fails.
extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_scan_staged(ifn_small_cuda_work *work, size_t bytes, const void *const *chunks,
                            const size_t *sizes, size_t count, void **target) {
    if (!work || !target || bytes > ifn_small_scan_stage::capacity)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(ifn_small_validate_chunks(bytes, chunks, sizes, count));
    IFN_SMALL_CUDA_TRY(ifn_small_scan_begin(work));
    void *slot = *target;
    if (!slot)
        IFN_SMALL_CUDA_TRY(cudaMalloc(&slot, bytes));
    const auto status = work->staging.upload(work->uploads, slot, bytes, chunks, sizes);
    if (status != cudaSuccess) {
        const int drain = ifn_small_cuda_scan_drain(work);
        if (!*target)
            cudaFree(slot);
        return drain == cudaSuccess ? status : drain;
    }
    *target = slot;
    return cudaSuccess;
}
#endif

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_scan_overwrite(ifn_small_cuda_work *work, void *memory, size_t bytes,
                              const void *const *chunks, const size_t *sizes, size_t count) {
    if (!work)
        return cudaErrorInvalidValue;
    if (!memory)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(ifn_small_validate_chunks(bytes, chunks, sizes, count));
    IFN_SMALL_CUDA_TRY(ifn_small_scan_begin(work));
    auto *dst = static_cast<uint8_t *>(memory);
    for (size_t i = 0; i < count; ++i) {
        const auto status = cudaMemcpyAsync(dst, chunks[i], sizes[i], cudaMemcpyHostToDevice, work->uploads);
        if (status != cudaSuccess) {
            IFN_SMALL_CUDA_TRY(ifn_small_cuda_scan_drain(work));
            return status;
        }
        dst += sizes[i];
    }
    return cudaSuccess;
}

#ifdef IFN_SMALL_SCAN_FRESH
// Fresh allocations retain cache_free ownership. The uploader holds the
// source views until scan_drain, just as it does for a retired slot.
extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_scan_upload(ifn_small_cuda_work *work, size_t bytes, const void *const *chunks,
                           const size_t *sizes, size_t count, void **out) {
    if (!work || !out || !bytes)
        return cudaErrorInvalidValue;
    *out = nullptr;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(work->gpu));
    void *slot = nullptr;
    IFN_SMALL_CUDA_TRY(cudaMalloc(&slot, bytes));
    const int status = ifn_small_cuda_scan_overwrite(work, slot, bytes, chunks, sizes, count);
    if (status != cudaSuccess) {
        cudaFree(slot);
        return status;
    }
    *out = slot;
    return cudaSuccess;
}
#endif
#endif

// Only the stage owner can overwrite a retired, unlinked allocation.
// On any failure the owner frees it without publishing a new descriptor.
extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_cache_overwrite(int gpu, void *memory, size_t bytes, const void *const *chunks,
                               const size_t *sizes, size_t count) {
    if (!memory)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(ifn_small_validate_chunks(bytes, chunks, sizes, count));
    IFN_SMALL_CUDA_TRY(cudaSetDevice(gpu));
    return ifn_small_copy_chunks(static_cast<uint8_t *>(memory), chunks, sizes, count);
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_cache_upload(int gpu, const void *const *chunks, const size_t *sizes, size_t count,
                            void **out) {
    *out = nullptr;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(gpu));
    size_t bytes = 0;
    for (size_t i = 0; i < count; ++i)
        bytes += sizes[i];
    uint8_t *memory = nullptr;
    IFN_SMALL_CUDA_TRY(cudaMalloc(&memory, bytes));
    const cudaError_t status = ifn_small_copy_chunks(memory, chunks, sizes, count);
    if (status != cudaSuccess) {
        cudaFree(memory);
        return status;
    }
    *out = memory;
    return cudaSuccess;
}
