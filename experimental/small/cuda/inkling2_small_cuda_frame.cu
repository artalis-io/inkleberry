/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Small frame arithmetic for shadow and resident prompt probes. */
#include "../host/inkling2_small_handoff.h"
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>

namespace {
constexpr int ifn_width = IFN_SMALL_WIDTH;
static_assert(ifn_width % 256 == 0);
constexpr int ifn_depth = IFN_SMALL_BLOCKS + 1;

// A warp owns 32 independent rows. Transpose once so every serial FP32
// reduction below reads consecutive addresses at each channel.
__global__ void ifn_frame_pack(const ifn_small_frame *frames, const float *attention,
                                float *state, int rows, int archived, bool boundary) {
    __shared__ float tile[32][33];
    int row = blockIdx.y * 32 + threadIdx.y;
    const unsigned depth = blockIdx.z;
    const int channel = blockIdx.x * 32 + threadIdx.x;
    for (int i = 0; i < 32; i += 8) {
        float value = 0;
        if (row + i < rows) {
            const auto &frame = frames[row + i];
            if (depth < unsigned(archived))
                value = frame.normalized_blocks[depth][channel];
            else if (attention && depth == gridDim.z - 1) {
                value = attention[(row + i) * ifn_width + channel];
                if (!boundary)
                    value += frame.hidden[channel];
            } else
                value = frame.hidden[channel];
        }
        tile[threadIdx.y + i][threadIdx.x] = value;
    }
    __syncthreads();
    row = blockIdx.y * 32 + threadIdx.x;
    if (row < rows)
        for (int i = 0; i < 32; i += 8) {
            const int d = blockIdx.x * 32 + threadIdx.y + i;
            state[(depth * ifn_width + d) * rows + row] = tile[threadIdx.x][threadIdx.y + i];
        }
}

__global__ void ifn_frame_rms(const float *input, float *scales, int rows) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows)
        return;
    const auto *x = input + blockIdx.y * ifn_width * rows + r;
    float sum = 0;
    for (int d = 0; d < ifn_width; ++d) {
        const float v = x[d * rows];
        sum += v * v;
    }
    scales[blockIdx.y * rows + r] = 1.f / sqrtf(sum / float(ifn_width) + 1e-6f);
}

__global__ void ifn_frame_scores(const float *state, const float *scales, const float *query,
                                  float *scores, int rows, int archived) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows)
        return;
    const int depth = blockIdx.y;
    const auto *x = state + depth * ifn_width * rows + r;
    const float scale = depth < archived ? 1.f : scales[(depth - archived) * rows + r];
    float sum = 0;
    for (int d = 0; d < ifn_width; ++d)
        sum += query[blockIdx.z * ifn_width + d] * (x[d * rows] * scale);
    scores[(blockIdx.z * gridDim.y + depth) * rows + r] = sum * (1.f / sqrtf(float(ifn_width)));
}

#if defined(IFN_SMALL_VECTOR_FRAME) && !defined(IFN_SMALL_SHORT_FRAME)
#error "Vector frame reads require the short-frame implementation"
#endif
#ifdef IFN_SMALL_SHORT_FRAME
constexpr int ifn_short_rows = 128;

// For short windows, one block forms the products for a single row.
// The final sum must follow the host channel order, including rounding.
template<bool score>
__global__ void ifn_frame_short(const float *state, const float *scales, const float *query,
                                float *output, int rows, int archived) {
#ifdef IFN_SMALL_VECTOR_FRAME
    __shared__ __align__(16) float products[ifn_width];
#else
    __shared__ float products[ifn_width];
#endif
    const int row = blockIdx.x, depth = blockIdx.y;
    const auto *x = state + depth * ifn_width * rows + row;
    const float scale = score && depth >= archived ? scales[(depth - archived) * rows + row] : 1.f;
    for (int d = threadIdx.x; d < ifn_width; d += blockDim.x) {
        const float v = x[d * rows];
        products[d] = score ? query[blockIdx.z * ifn_width + d] * (v * scale) : v * v;
    }
    __syncthreads();
    if (threadIdx.x != 0)
        return;
    float sum = 0.f;
#ifdef IFN_SMALL_VECTOR_FRAME
    // Fetch four shared products together. Keep each FP32 add in channel order.
    static_assert(ifn_width % 4 == 0);
#pragma unroll 128
    for (int d = 0; d < ifn_width; d += 4) {
        float4 v;
        asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" :
                     "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) :
                     "r"(unsigned(__cvta_generic_to_shared(products + d))) : "memory");
        sum += v.x;
        sum += v.y;
        sum += v.z;
        sum += v.w;
    }
#else
#pragma unroll 32
    for (int d = 0; d < ifn_width; ++d)
        sum += products[d];
#endif
    output[(blockIdx.z * gridDim.y + depth) * rows + row] =
        score ? sum * (1.f / sqrtf(float(ifn_width))) : 1.f / sqrtf(sum / float(ifn_width) + 1e-6f);
}
#endif

static void ifn_frame_norm(const float *input, float *scales, int rows, int groups) {
#ifdef IFN_SMALL_SHORT_FRAME
    if (rows <= ifn_short_rows) {
        ifn_frame_short<false><<<dim3(rows, groups), 256>>>(input, nullptr, nullptr, scales, rows, 0);
        return;
    }
#endif
    ifn_frame_rms<<<dim3((rows + 31) / 32, groups), 32>>>(input, scales, rows);
}

__global__ void ifn_frame_mix(const float *state, const float *scales, const float *scores,
                               float *mixed, int rows, int archived, int count) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= rows * ifn_width)
        return;
    const int r = j % rows;
    float sum = 0;
    for (int i = 0; i < count; ++i) {
        const float scale = i < archived ? 1.f : scales[(i - archived) * rows + r];
        const float weight = scores[(blockIdx.y * count + i) * rows + r];
        sum += weight * (state[i * rows * ifn_width + j] * scale);
    }
    mixed[blockIdx.y * rows * ifn_width + j] = sum;
}

__global__ void ifn_frame_finish(const float *mixed, const float *scales, const uint16_t *gain,
                                  float *output, int rows) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= rows * ifn_width)
        return;
    const int r = j / ifn_width, d = j % ifn_width, b = blockIdx.y;
    const float g = __uint_as_float(unsigned(gain[b * ifn_width + d]) << 16);
    output[b * rows * ifn_width + j] = (mixed[(b * ifn_width + d) * rows + r] * scales[b * rows + r]) * g;
}

// Export the next raw hidden row and, at block boundaries, the new archive.
__global__ void ifn_frame_export(const float *state, const float *norm, float *output,
                                  int rows, bool boundary) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = j / ifn_width, d = j % ifn_width;
    output[j] = state[(boundary * ifn_width + d) * rows + r];
    if (boundary)
        output[rows * ifn_width + j] = state[d * rows + r] * norm[r];
}

// The CPU oracle uses host libm. Transfer scalar scores only, keeping
// the channel vectors on device through both normalizations.
void ifn_frame_softmax(float *scores, int rows, int count, int branches) {
    for (int b = 0; b < branches; ++b)
        for (int r = 0; r < rows; ++r) {
            float *x = scores + b * count * rows + r;
            float peak = -INFINITY, sum = 0;
            for (int i = 0; i < count; ++i)
                peak = fmaxf(peak, x[i * rows]);
            for (int i = 0; i < count; ++i) {
                x[i * rows] = expf(x[i * rows] - peak);
                sum += x[i * rows];
            }
            for (int i = 0; i < count; ++i)
                x[i * rows] /= sum;
        }
}
} // namespace

#define IFN_FRAME_TRY(op) do { cudaError_t e = (op); if (e != cudaSuccess) return e; } while (0)

static cudaError_t ifn_frame_project(int rows, int count, int archived, int branches,
    const float *state, float *mixed, float *result, const float *q, const uint16_t *gain,
    float *scores, float *norm, float *final_norm, float *host) {
    const int size = rows * ifn_width, n = rows * branches * count;
    if (q) {
        ifn_frame_norm(state + archived * size, norm, rows, count - archived);
#ifdef IFN_SMALL_SHORT_FRAME
        if (rows <= ifn_short_rows)
            ifn_frame_short<true><<<dim3(rows, count, branches), 256>>>(
                state, norm, q, scores, rows, archived);
        else
#endif
            ifn_frame_scores<<<dim3((rows + 31) / 32, count, branches), 32>>>(
                state, norm, q, scores, rows, archived);
        IFN_FRAME_TRY(cudaMemcpy(host, scores, n * sizeof(float), cudaMemcpyDeviceToHost));
        ifn_frame_softmax(host, rows, count, branches);
        IFN_FRAME_TRY(cudaMemcpy(scores, host, n * sizeof(float), cudaMemcpyHostToDevice));
        ifn_frame_mix<<<dim3(size / 256, branches), 256>>>(state, norm, scores, mixed, rows, archived, count);
    }
    const float *input = q ? mixed : state;
    ifn_frame_norm(input, final_norm, rows, branches);
    ifn_frame_finish<<<dim3(size / 256, branches), 256>>>(input, final_norm, gain, result, rows);
    IFN_FRAME_TRY(cudaGetLastError());
    return cudaSuccess;
}

#ifdef IFN_SMALL_RESIDENT_FRAMES
#include "inkling2_small_resident.cuh"
#endif

extern "C" int ifn_small_cuda_frame_probe(int layer, int rows, const ifn_small_frame *frames,
    const float *attention, const uint8_t *const *weights, float *output) {
    if (layer < 0 || layer >= IFN_SMALL_LAYERS || rows < 1 || rows > IFN_SMALL_PROMPT_ROWS ||
        !frames || !weights || !output)
        return cudaErrorInvalidValue;
    const int archived = (layer + IFN_SMALL_BLOCK - 1) / IFN_SMALL_BLOCK;
    const bool boundary = attention && layer % IFN_SMALL_BLOCK == 0;
    const int count = archived + 1 + boundary;
    const int branches = !attention && weights[12] ? 3 : 1;
    const auto *query = weights[attention ? 19 : 14];
    const int size = rows * ifn_width;
    const int n = rows * branches * count;
    if (count > ifn_depth || (!query && count != 1))
        return cudaErrorInvalidValue;
    auto host = std::unique_ptr<float[]>(new (std::nothrow) float[n]);
    if (!host)
        return cudaErrorMemoryAllocation;
    IFN_FRAME_TRY(cudaSetDevice(layer >= IFN_SMALL_HALF));
    ifn_small_frame *source = nullptr;
    float *buffer = nullptr;
    IFN_FRAME_TRY(cudaMalloc(&source, rows * sizeof(*source)));
    auto status = [&]() -> cudaError_t {
        IFN_FRAME_TRY(cudaMalloc(&buffer, sizeof(float) * ((count + 2 * branches + 2) * size +
            2 * branches * ifn_width + n + 5 * rows)));
        auto *state = buffer;
        auto *mixed = state + count * size;
        auto *result = mixed + (branches + 1) * size;
        auto *post = result + branches * size;
        auto *q = post + size;
        auto *gain = reinterpret_cast<uint16_t *>(q + branches * ifn_width);
        auto *scores = q + 2 * branches * ifn_width;
        auto *norm = scores + n;
        auto *final_norm = norm + 2 * rows;
        IFN_FRAME_TRY(cudaMemcpy(source, frames, rows * sizeof(*source), cudaMemcpyHostToDevice));
        if (attention)
            IFN_FRAME_TRY(cudaMemcpy(post, attention, size * sizeof(float), cudaMemcpyHostToDevice));
        if (query)
            IFN_FRAME_TRY(cudaMemcpy(q, query, branches * ifn_width * sizeof(float), cudaMemcpyHostToDevice));
        for (int i = 0; i < branches; ++i)
            IFN_FRAME_TRY(cudaMemcpy(gain + i * ifn_width, weights[attention ? 20 : 15 + i],
                                     ifn_width * sizeof(uint16_t), cudaMemcpyHostToDevice));
        IFN_FRAME_TRY(cudaStreamSynchronize(nullptr));
        const auto start = std::chrono::steady_clock::now();
        ifn_frame_pack<<<dim3(ifn_width / 32, (rows + 31) / 32, count), dim3(32, 8)>>>(
            source, attention ? post : nullptr, state, rows, archived, boundary);
        IFN_FRAME_TRY(ifn_frame_project(rows, count, archived, branches, state, mixed, result,
            query ? q : nullptr, gain, scores, norm, final_norm, host.get()));
        IFN_FRAME_TRY(cudaStreamSynchronize(nullptr));
        const auto elapsed = std::chrono::steady_clock::now() - start;
        IFN_FRAME_TRY(cudaMemcpy(output, result, branches * size * sizeof(float), cudaMemcpyDeviceToHost));
        if (attention) {
            ifn_frame_export<<<size / 256, 256>>>(state + archived * size, norm, mixed, rows, boundary);
            IFN_FRAME_TRY(cudaGetLastError());
            IFN_FRAME_TRY(cudaMemcpy(output + size, mixed, (1 + boundary) * size * sizeof(float),
                                     cudaMemcpyDeviceToHost));
        }
        fprintf(stderr, "frame,%d,%d,%d,%d,%.9f\n", layer, int(attention != nullptr), rows,
                branches, std::chrono::duration<double>(elapsed).count());
        return cudaSuccess;
    }();
    const auto release = cudaFree(buffer);
    const auto cleanup = cudaFree(source);
    if (status != cudaSuccess)
        fprintf(stderr, "Small CUDA frame shadow failed: %s\n", cudaGetErrorString(status));
    return status != cudaSuccess ? status : release != cudaSuccess ? release : cleanup;
}
