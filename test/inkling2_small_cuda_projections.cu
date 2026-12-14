/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Qualification transport for the Small expert projection. */
#include "kernels.hpp"
#include "kernels_common.cuh"

#include <cmath>
#include <initializer_list>
#include <new>

namespace {
constexpr int ifn_small_width = 4608;
constexpr int ifn_small_intermediate = 2304;
constexpr size_t ifn_small_projection_width = 6144;
constexpr size_t ifn_small_weight_bytes =
    sizeof(__nv_bfloat16) * ifn_small_projection_width * ifn_small_width;

constexpr int ifn_small_router_experts = 384;
constexpr int ifn_small_router_layers = 48;
constexpr int ifn_small_nvfp4_layers = 40;
constexpr int ifn_small_router_top = 8;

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

struct ifn_small_cuda_work {
    uint8_t *weights = nullptr;
    uint8_t *scales = nullptr;
    float *input = nullptr;
    float *up = nullptr;
    float *activation = nullptr;
    float *output = nullptr;
    float *sum = nullptr;
    float *router_bias = nullptr;
    ifn_small_route *route = nullptr;
    ifn_small_resident_weights *expert_table = nullptr;
    cudaStream_t stream = nullptr;
    int gpu = 0;
    uint8_t *head = nullptr;
    float *logits = nullptr;
};

template <bool NVFP4, bool Indirect = false>
__global__ void ifn_small_exact_expert_linear(const uint8_t *weights, const uint8_t *scales,
                                              const float *input, float *output, int cols,
                                              float outer,
                                              const ifn_small_resident_weights *table = nullptr,
                                              const ifn_small_route *route = nullptr,
                                              bool down = false) {
    if constexpr (Indirect) {
        if (route->missing)
            return;
        const auto &expert = table[route->ids[blockIdx.y]];
        if (down)
            input += blockIdx.y * ifn_small_intermediate;
        output += blockIdx.y * ifn_small_width;
        weights = down ? expert.down : expert.up;
        scales = down ? expert.down_scales : expert.up_scales;
        if constexpr (NVFP4)
            outer = down ? expert.down_outer : expert.up_outer;
    }
    const size_t base = size_t(blockIdx.x) * cols;
    float sum = 0.0f;
    if constexpr (NVFP4) {
        for (int k = 2 * threadIdx.x; k < cols; k += 64) {
            const float2 pair =
                __half22float2(ifn_cuda::ifn_cuda_cvt_e2m1x2_to_half2(weights[(base + k) / 2]));
            const float scale = ifn_cuda::ifn_cuda_cvt_e4m3_to_float(scales[(base + k) / 16]);
            sum = fmaf((pair.x * scale) * outer, input[k], sum);
            sum = fmaf((pair.y * scale) * outer, input[k + 1], sum);
        }
    } else {
        for (int k = threadIdx.x; k < cols; k += 32) {
            const float mantissa = ifn_cuda::ifn_cuda_cvt_e4m3_to_float(weights[base + k]);
            const int exponent = int(scales[(base + k) / 32]) - 127;
            sum = fmaf(ldexpf(mantissa, exponent), input[k], sum);
        }
    }
    sum = ifn_cuda::ifn_cuda_warp_sum(sum);
    if (!threadIdx.x)
        output[blockIdx.x] = sum;
}

__global__ void ifn_small_expert_activation(const float *up, float *activation,
                                               const ifn_small_route *route = nullptr) {
    if (route && route->missing)
        return;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= ifn_small_intermediate)
        return;
    up += blockIdx.y * ifn_small_width;
    activation += blockIdx.y * ifn_small_intermediate;
    const float gate = up[2 * index], value = up[2 * index + 1];
    const float e = expf(-fabsf(gate));
    const float sigmoid = gate >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
    activation[index] = (4.0f * tanhf(gate / 4.0f)) * sigmoid * (25.0f * tanhf(value / 25.0f));
}

#define IFN_SMALL_CUDA_TRY(operation)                                                              \
    do {                                                                                           \
        auto ifn_error = (operation);                                                              \
        if (ifn_error != cudaSuccess)                                                              \
            return ifn_error;                                                                      \
    } while (0)

cudaError_t ifn_small_matrix(ifn_small_cuda_work *work, const uint8_t *weights,
                             const uint8_t *scales, float outer, bool nvfp4, int cols,
                             const float *input, float *output) {
    if (nvfp4)
        ifn_small_exact_expert_linear<true>
            <<<ifn_small_width, 32, 0, work->stream>>>(weights, scales, input, output, cols, outer);
    else
        ifn_small_exact_expert_linear<false>
            <<<ifn_small_width, 32, 0, work->stream>>>(weights, scales, input, output, cols, outer);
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
    for (void *buffer : {static_cast<void *>(work->weights), static_cast<void *>(work->scales),
                         static_cast<void *>(work->input), static_cast<void *>(work->up),
                         static_cast<void *>(work->activation), static_cast<void *>(work->output),
                         static_cast<void *>(work->sum), static_cast<void *>(work->head),
                         static_cast<void *>(work->logits), static_cast<void *>(work->router_bias),
                         static_cast<void *>(work->route), static_cast<void *>(work->expert_table)}) {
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
__global__ void ifn_small_select_resident(const float *logits, const float *bias,
                                         const ifn_small_resident_weights *table,
                                         ifn_small_route *route) {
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
        route->coefficients[slot] = (scores[id] / (total + 1e-20f)) * 8.0f;
        const unsigned missing = __reduce_or_sync(mask, table[id].up ? 0u : 1u << slot);
        if (!lane)
            route->missing = missing;
    }
}

__global__ void ifn_small_accumulate_selected(float *sum, const float *out,
                                              const ifn_small_route *route) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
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
    const dim3 rows(ifn_small_width, ifn_small_router_top);
    const dim3 activations((ifn_small_intermediate + 127) / 128, ifn_small_router_top);
    ifn_small_exact_expert_linear<NVFP4, true><<<rows, 32, 0, work->stream>>>(
        nullptr, nullptr, work->input, work->up, ifn_small_width, 0.0f, table, work->route);
    IFN_SMALL_CUDA_TRY(cudaGetLastError());
    ifn_small_expert_activation<<<activations, 128, 0, work->stream>>>(
        work->up, work->activation, work->route);
    IFN_SMALL_CUDA_TRY(cudaGetLastError());
    ifn_small_exact_expert_linear<NVFP4, true><<<rows, 32, 0, work->stream>>>(
        nullptr, nullptr, work->activation, work->output, ifn_small_intermediate, 0.0f, table,
        work->route, true);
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
    IFN_SMALL_CUDA_TRY(cudaMalloc(&work->router_bias, ifn_small_router_experts * sizeof(float)));
    if (!work->sum)
        IFN_SMALL_CUDA_TRY(cudaMalloc(&work->sum, ifn_small_width * sizeof(float)));
    return cudaStreamSynchronize(work->stream);
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_route_update(ifn_small_cuda_work *work, int layer, int expert,
                            const ifn_small_resident_weights *weights) {
    if (!work || !work->expert_table || layer < 0 || layer >= ifn_small_router_layers ||
        expert < 0 || expert >= ifn_small_router_experts)
        return cudaErrorInvalidValue;
    IFN_SMALL_CUDA_TRY(cudaSetDevice(work->gpu));
    auto *entry = work->expert_table + layer * ifn_small_router_experts + expert;
    const ifn_small_resident_weights empty{};
    IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(entry, weights ? weights : &empty, sizeof(*entry),
                                      cudaMemcpyHostToDevice, work->stream));
    return cudaStreamSynchronize(work->stream);
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_route_group(ifn_small_cuda_work *work, int layer, const uint8_t *matrix,
                           const float *bias, const float *input, ifn_small_route *route,
                           float *logits, float *output) {
    if (!work || !work->expert_table || !matrix || !bias || !input || !route || !output ||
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
        return cudaMemcpyAsync(output, work->sum, ifn_small_width * sizeof(float),
                               cudaMemcpyDeviceToHost, work->stream);
    }();
    const cudaError_t completion = cudaStreamSynchronize(work->stream);
    return status == cudaSuccess ? completion : status;
}

extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_head_rows(ifn_small_cuda_work *work, const uint8_t *weights, size_t rows,
                         const float *input, float *output, int count) {
    if (count < 1 || count > 4 || !work || !weights || !input || !output ||
        rows != ifn_cuda::IFN_CUDA_VOCAB_UNPADDED)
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
    }
    cudaError_t status = [&] {
        IFN_SMALL_CUDA_TRY(cudaMemcpyAsync(work->input, input, count * ifn_small_width * sizeof(float),
                                           cudaMemcpyHostToDevice, work->stream));
        ifn_cuda::ifn_cuda_launch_bf16_linear(reinterpret_cast<const __nv_bfloat16 *>(work->head),
                                              work->input, work->logits, count, int(rows),
                                              ifn_small_width, work->stream);
        IFN_SMALL_CUDA_TRY(cudaGetLastError());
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

// Only the stage owner can overwrite a retired, unlinked allocation.
// On any failure the owner frees it without publishing a new descriptor.
extern "C" __attribute__((visibility("default"))) int
ifn_small_cuda_cache_overwrite(int gpu, void *memory, size_t bytes, const void *const *chunks,
                               const size_t *sizes, size_t count) {
    if (!memory || !chunks || !sizes || count != 4)
        return cudaErrorInvalidValue;
    for (size_t i = 0; i < count; ++i) {
        if (!chunks[i] || !sizes[i] || sizes[i] > bytes)
            return cudaErrorInvalidValue;
        bytes -= sizes[i];
    }
    if (bytes)
        return cudaErrorInvalidValue;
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
